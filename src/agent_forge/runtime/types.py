"""Shared data contracts for every runtime layer.

This module is the single source of truth for the types that cross layer
boundaries. It has no dependency on any other agent_forge module, so every
layer (llm, harness, gates, loop, graph, audit) can import it freely.
"""
from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- #
# Defects and gate verdicts
# --------------------------------------------------------------------------- #


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


class Defect(BaseModel):
    """A machine-readable work order emitted by a gate."""

    code: str  # stable identifier, e.g. "CITATION_MISSING"
    location: str = ""  # file path, JSON pointer, claim id, tool name...
    message: str = ""  # human-readable explanation
    remediation_action: str = ""  # concrete instruction for the next attempt
    severity: Severity = Severity.ERROR


class Decision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"  # hard stop: action/completion is forbidden, not repairable
    REPAIR = "repair"  # fixable: hand the defects to the next attempt


_STRICTNESS = {Decision.ALLOW: 0, Decision.REPAIR: 1, Decision.DENY: 2}


class GateVerdict(BaseModel):
    decision: Decision = Decision.ALLOW
    gate: str = ""
    reason: str = ""
    defects: list[Defect] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        return self.decision == Decision.ALLOW

    @classmethod
    def allow(cls, gate: str = "", reason: str = "", **metadata: Any) -> GateVerdict:
        return cls(decision=Decision.ALLOW, gate=gate, reason=reason, metadata=metadata)

    @classmethod
    def deny(cls, gate: str = "", reason: str = "", defects: list[Defect] | None = None) -> GateVerdict:
        return cls(decision=Decision.DENY, gate=gate, reason=reason, defects=defects or [])

    @classmethod
    def repair(cls, gate: str = "", reason: str = "", defects: list[Defect] | None = None) -> GateVerdict:
        return cls(decision=Decision.REPAIR, gate=gate, reason=reason, defects=defects or [])

    @classmethod
    def merge(cls, verdicts: list[GateVerdict]) -> GateVerdict:
        """Combine verdicts: strictest decision wins (deny > repair > allow), defects concatenate."""
        if not verdicts:
            return cls.allow(gate="(none)")
        worst = max(verdicts, key=lambda v: _STRICTNESS[v.decision])
        defects = [d for v in verdicts for d in v.defects]
        reasons = "; ".join(f"{v.gate}: {v.reason}" for v in verdicts if v.reason and not v.allowed)
        return cls(
            decision=worst.decision,
            gate=",".join(v.gate for v in verdicts if v.gate),
            reason=reasons,
            defects=defects,
            metadata={"verdicts": [v.model_dump(mode="json") for v in verdicts]},
        )


class HookEvent(str, Enum):
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    PRE_STOP = "PreStop"
    ON_ERROR = "OnError"


class HookContext(BaseModel):
    """Payload handed to every gate. Serialised as JSON on stdin for command gates."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    event: HookEvent
    run_id: str = ""
    node_id: str = ""
    attempt: int = 1
    workspace: str = ""  # absolute path of the run's workspace directory
    workflow_dir: str = ""  # absolute path of the workflow pack (contract, evals)
    tool_name: str | None = None  # PreToolUse / PostToolUse
    tool_input: dict[str, Any] = Field(default_factory=dict)
    tool_output: Any = None  # PostToolUse
    artifacts: dict[str, str] = Field(default_factory=dict)  # PreStop: name -> path relative to workspace
    output: Any = None  # PreStop: the worker's structured output (JSON-able)
    error: str | None = None  # OnError
    extra: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Contract (contract.yaml) and workflow graph (workflow.yaml)
# --------------------------------------------------------------------------- #


class InputSpec(BaseModel):
    type: Literal["string", "number", "integer", "boolean", "array", "object"] = "string"
    required: bool = True
    description: str = ""
    default: Any = None


class OutputSpec(BaseModel):
    name: str
    path: str  # relative to workspace
    description: str = ""
    json_schema: str | None = None  # optional path (relative to workflow dir) to a JSON Schema file


class GateSpec(BaseModel):
    """One gate bound to a hook event.

    type=builtin : target is the name of a gate in gates.BUILTIN_GATES
    type=python  : target is "relative/file.py:function" (resolved against the workflow dir)
                   or "package.module:function"
    type=command : target is a shell command; HookContext JSON on stdin, verdict JSON on stdout.
                   Exit 0 = use stdout verdict (empty stdout = allow); exit 2 = deny (stderr is the reason);
                   any other exit code = gate error, treated as deny (fail closed).
    """

    name: str
    type: Literal["builtin", "python", "command"] = "builtin"
    target: str = ""
    matcher: str | None = None  # regex on tool_name (tool events) or node_id (PreStop/OnError); None = always
    timeout_s: float = 60.0
    config: dict[str, Any] = Field(default_factory=dict)


class ApprovalSpec(BaseModel):
    required: bool = False  # require human approval before the run is final
    high_consequence_tools: list[str] = Field(default_factory=list)  # tools that pause for approval


class MemorySpec(BaseModel):
    """What a workflow may read from and propose to the cross-run memory store. Default: nothing.

    Scopes are symbolic: "global", "workflow" (this workflow only) and "corpus" (this exact corpus:
    entries stop applying the moment a corpus file changes).
    """

    model_config = ConfigDict(extra="forbid")

    read: list[Literal["global", "workflow", "corpus"]] = Field(default_factory=list)
    write: list[Literal["global", "workflow", "corpus"]] = Field(default_factory=list)
    max_proposals: int = 20  # per run
    ttl_days: int | None = 90  # default lifetime of an entry; None = until retired


class Contract(BaseModel):
    """Declarative definition of a workflow's boundaries. Loaded from contract.yaml."""

    name: str
    version: str = "0.1.0"
    description: str = ""
    inputs: dict[str, InputSpec] = Field(default_factory=dict)
    required_outputs: list[OutputSpec] = Field(default_factory=list)
    # "<kind>:<glob>" patterns; kinds: tool, write, read, network. e.g. "tool:shell", "write:../*", "network:*"
    forbidden_actions: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)  # empty = all registered tools not forbidden
    max_attempts: int = 3
    tool_budget: int = 50  # max tool calls per run, cumulative across resumes
    cost_cap_usd: float = 1.0
    timeout_s: float = 600.0
    # globs relative to the workflow dir that workers must never modify
    immutable_paths: list[str] = Field(
        default_factory=lambda: ["contract.yaml", "workflow.yaml", "policy.yaml", "evals/**", "workers/**", "schemas/**"]
    )
    gates: dict[HookEvent, list[GateSpec]] = Field(default_factory=dict)
    definition_of_done: list[str] = Field(default_factory=list)
    approval: ApprovalSpec = Field(default_factory=ApprovalSpec)
    # How many times `resume` may hand BLOCKED/EXHAUSTED nodes a fresh set of attempts. Crash-resume
    # (continuing an interrupted loop) is not counted. A human can raise it per resume (--max-resumes).
    max_resumes: int = 3
    # Fail-closed default: a node for which no PreStop gate matches is denied ("nothing decided it is
    # done"). Set true only for packs that deliberately ship an ungated node.
    allow_ungated_nodes: bool = False
    memory: MemorySpec = Field(default_factory=MemorySpec)


class DelegationBrief(BaseModel):
    """What a node is asked to do, stated so that a worker with no other context can do it.

    The runtime hands it to the worker (``ctx.extra["brief"]``), records it in the trace and prints
    it in the approval package, so the task a node was given is part of the audit record.
    """

    model_config = ConfigDict(extra="forbid")

    objective: str  # the one thing this node must achieve
    deliverable: str = ""  # what it hands back, and in what form
    done_when: list[str] = Field(default_factory=list)  # checkable conditions for "finished"
    constraints: list[str] = Field(default_factory=list)  # rules it must keep while working
    out_of_scope: list[str] = Field(default_factory=list)  # what it must not do or decide


class ReviewFinding(BaseModel):
    """One problem a reviewer found in another node's accepted output. Packs may add fields."""

    model_config = ConfigDict(extra="allow")

    target_node: str  # the reviewed node that must fix it
    location: str = ""  # where in that node's output, e.g. "claims/C2"
    severity: Literal["blocking", "advisory"] = "blocking"  # blocking sends the work back; advisory is only shown
    problem: str
    evidence: str = ""  # verbatim text that shows the problem (a pack gate should check it)
    remedy: str = ""  # what the author must change


class ReviewReport(BaseModel):
    """Output of a ``kind: review`` node. Packs may extend it with their own fields."""

    model_config = ConfigDict(extra="allow")

    findings: list[ReviewFinding] = Field(default_factory=list)
    summary: str = ""


class NodeSpec(BaseModel):
    """A node in workflow.yaml."""

    id: str
    worker: str  # "workers/discover.py:run" relative to the workflow dir, or "pkg.module:func"
    depends_on: list[str] = Field(default_factory=list)
    # bounded = repair loop + PreStop gates; script = run once; review = a bounded node that inspects the
    # accepted output of other nodes with nothing else in its context and can send that work back.
    kind: Literal["bounded", "script", "review"] = "bounded"
    brief: DelegationBrief | None = None  # the task statement handed to the worker
    reviews: list[str] = Field(default_factory=list)  # kind=review: the nodes whose output it inspects
    max_review_rounds: int = 1  # kind=review: how many times blocking findings may send work back
    # A human must approve this node's accepted output before any node that depends on it runs.
    checkpoint: bool = False
    role: str = "worker"  # model role from models.yaml
    output_schema: str | None = None  # name of a model in agent_forge.runtime.types or "file.py:Model"
    max_attempts: int | None = None  # overrides contract.max_attempts
    artifacts: dict[str, str] = Field(default_factory=dict)  # name -> workspace-relative path this node writes
    # run-input keys this node reads; None = all. Narrowing it lets an unrelated input change skip this node.
    input_keys: list[str] | None = None


class WorkflowSpec(BaseModel):
    name: str
    nodes: list[NodeSpec]
    final_node: str | None = None  # node whose output is the run's result (default: last node)


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class LLMResponse(BaseModel):
    text: str = ""
    parsed: Any = None  # validated pydantic instance (response_model) or dict (json_schema); None for free text
    model: str = ""
    role: str = ""
    usage: Usage = Field(default_factory=Usage)  # summed over all attempts, including malformed-JSON retries
    attempts: int = 1


Message = dict[str, Any]  # OpenAI chat format: {"role": "system"|"user"|"assistant", "content": "..."}


@runtime_checkable
class LLM(Protocol):
    async def complete(
        self,
        role: str,
        messages: list[Message],
        *,
        response_model: type[BaseModel] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        node_id: str = "",
    ) -> LLMResponse: ...


# --------------------------------------------------------------------------- #
# Budget
# --------------------------------------------------------------------------- #


class BudgetExceeded(RuntimeError):
    def __init__(self, kind: str, used: float, limit: float):
        super().__init__(f"{kind} budget exceeded: {used:g} > {limit:g}")
        self.kind, self.used, self.limit = kind, used, limit


class Budget:
    """Thread-safe run-wide budget shared by the LLM client (cost) and the harness (tool calls)."""

    def __init__(self, cost_cap_usd: float = float("inf"), tool_budget: float = float("inf")):
        self.cost_cap_usd = cost_cap_usd
        self.tool_budget = tool_budget
        self.cost_usd = 0.0
        self.tool_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def check_cost(self) -> None:
        """Raise before an LLM call if the cap is already reached."""
        if self.cost_usd >= self.cost_cap_usd:
            raise BudgetExceeded("cost_usd", self.cost_usd, self.cost_cap_usd)

    def record_usage(self, usage: Usage) -> None:
        """Record usage after an LLM call. Raises if the cap is now exceeded."""
        with self._lock:
            self.cost_usd += usage.cost_usd
            self.prompt_tokens += usage.prompt_tokens
            self.completion_tokens += usage.completion_tokens
            over = self.cost_usd > self.cost_cap_usd
        if over:
            raise BudgetExceeded("cost_usd", self.cost_usd, self.cost_cap_usd)

    def record_tool_call(self) -> None:
        """Count a tool call. Raises (without counting) if the budget is spent."""
        with self._lock:
            if self.tool_calls + 1 > self.tool_budget:
                raise BudgetExceeded("tool_calls", self.tool_calls + 1, self.tool_budget)
            self.tool_calls += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "cost_usd": round(self.cost_usd, 6),
            "cost_cap_usd": self.cost_cap_usd,
            "tool_calls": self.tool_calls,
            "tool_budget": self.tool_budget,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore counters from a snapshot (crash-resume). Missing or null values count as zero."""
        self.cost_usd = float(snap.get("cost_usd") or 0.0)
        self.tool_calls = int(snap.get("tool_calls") or 0)
        self.prompt_tokens = int(snap.get("prompt_tokens") or 0)
        self.completion_tokens = int(snap.get("completion_tokens") or 0)


# --------------------------------------------------------------------------- #
# Tools / harness
# --------------------------------------------------------------------------- #


class ToolResult(BaseModel):
    ok: bool
    output: Any = None
    error: str | None = None
    verdict: GateVerdict | None = None  # set when a gate denied / flagged the call


@runtime_checkable
class Tracer(Protocol):
    def emit(self, kind: str, **data: Any) -> None: ...


class NullTracer:
    def emit(self, kind: str, **data: Any) -> None:
        return None


@runtime_checkable
class Gates(Protocol):
    async def run(self, ctx: HookContext) -> GateVerdict: ...


@runtime_checkable
class ToolHarness(Protocol):
    workspace: Path

    async def call_tool(
        self, name: str, args: dict[str, Any], *, node_id: str = "", attempt: int = 1
    ) -> ToolResult: ...

    def verify_integrity(self) -> list[Defect]: ...


# --------------------------------------------------------------------------- #
# Loop
# --------------------------------------------------------------------------- #


class TerminalState(str, Enum):
    ACCEPTED = "ACCEPTED"  # all PreStop gates allowed the artifact
    BLOCKED = "BLOCKED"  # hard deny, stall, budget exhausted, integrity violation, awaiting human
    EXHAUSTED = "EXHAUSTED"  # max_attempts used up while defects remained


class AttemptRecord(BaseModel):
    attempt: int
    decision: Decision
    defects: list[Defect] = Field(default_factory=list)
    checkpoint: str | None = None  # git commit sha if checkpointed
    kept: bool = False  # keep/discard outcome
    error: str | None = None
    cost_usd: float = 0.0


class LoopResult(BaseModel):
    state: TerminalState
    node_id: str = ""
    output: Any = None  # the accepted (or best) worker output, JSON-able
    attempts: list[AttemptRecord] = Field(default_factory=list)
    defects: list[Defect] = Field(default_factory=list)  # unresolved defects at termination
    reason: str = ""  # e.g. "accepted", "stalled:CITATION_MISSING", "max_attempts", "budget:cost_usd"


@dataclass
class WorkerContext:
    """Everything a worker may touch. Workers are `async def run(ctx: WorkerContext) -> BaseModel | dict`."""

    run_id: str
    node_id: str
    attempt: int
    inputs: dict[str, Any]  # run inputs under "inputs"; upstream node outputs keyed by node id
    workspace: Path
    llm: LLM
    harness: ToolHarness
    contract: Contract
    role: str = "worker"
    defects: list[Defect] = field(default_factory=list)  # defects from the previous attempt (empty on attempt 1)
    previous_output: Any = None  # previous attempt's output (JSON-able), None on attempt 1
    tracer: Tracer = field(default_factory=NullTracer)
    extra: dict[str, Any] = field(default_factory=dict)


Worker = Callable[[WorkerContext], Awaitable[Any]]


# --------------------------------------------------------------------------- #
# Typed edge payloads (used by the bundled verified_brief workflow; reusable)
# --------------------------------------------------------------------------- #


class Source(BaseModel):
    id: str  # stable id, e.g. "S1"
    title: str = ""
    url: str = ""  # URL or corpus-relative path
    excerpt: str = ""  # verbatim text retrieved from the source
    retrieved_at: str = ""


class Claim(BaseModel):
    id: str  # e.g. "C1"
    text: str
    source_ids: list[str] = Field(default_factory=list)
    quote: str = ""  # verbatim supporting span; must appear in a cited source's excerpt
    stance: Literal["supports", "contradicts", "neutral"] = "supports"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class EvidencePacket(BaseModel):
    question: str
    branch: str = ""  # "discover" | "challenge" | ...
    claims: list[Claim] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)  # what could not be established


class DraftArtifact(BaseModel):
    title: str
    body_markdown: str  # cites claims inline as [C1], [C2]...
    claims: list[Claim] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)  # unresolved contradictions / gaps, stated honestly
