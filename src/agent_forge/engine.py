"""Engine: wires every runtime layer into one call.

    result = await run_workflow("verified_brief", {"question": "..."})

contract -> policy -> manifest -> budget -> LLM adapter -> gates -> harness -> graph of
bounded loops -> approval package. All state lands in runs/<run_id>/.
"""
from __future__ import annotations

import asyncio
import importlib
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent_forge.runtime import team as TEAM
from agent_forge.runtime import types as T
from agent_forge.runtime.audit import build_approval_package
from agent_forge.runtime.contracts import (
    ContractError,
    build_manifest,
    discover_workflows,
    effective_cost_cap,
    load_contract,
    load_policy,
    load_workflow,
    resolve_callable,
    validate_inputs,
    verify_manifest,
)
from agent_forge.runtime.corpus import CorpusIndex
from agent_forge.runtime.gates import GateRunner
from agent_forge.runtime.graph import Graph, GraphError, GraphNode, GraphRunner, NodeOutcome
from agent_forge.runtime.harness import Harness, register_builtin_tools
from agent_forge.runtime.host import HostInputRequired, HostLLM, pending_requests
from agent_forge.runtime.llm import LLMClient, MockProvider, load_models_config
from agent_forge.runtime.loop import run_bounded_loop, serialise_output
from agent_forge.runtime.memory import (
    DecisionLog,
    MemoryStore,
    Proposals,
    corpus_fingerprint,
    default_memory_root,
    register_memory_tools,
    settle_run_memory,
)
from agent_forge.runtime.state import RunStore, now_iso, read_state, stable_hash

LOOP_KEYS = (
    "status", "loop_state", "attempts", "best_output_attempt", "reason", "role", "escalated",
    "defects", "max_attempts", "loop_input_hash", "round_start",
)
FINAL_STATUSES = {"ACCEPTED", "APPROVED", "REJECTED", "AWAITING_APPROVAL"}
DECIDED_STATUSES = {"APPROVED", "REJECTED"}
AWAITING_CHECKPOINT = "AWAITING_CHECKPOINT"
REJECTED_DIR = "rejected"  # workspace/rejected/<node>/...: artifacts of nodes that did not pass
CONFIG_KEYS = ("corpus_dir", "policy_path", "models_path", "profile", "tool_budget")


class _CountingHarness:
    """Transparent harness proxy that counts the tool calls one attempt makes."""

    def __init__(self, inner: Any):
        self._inner, self.calls = inner, 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def call_tool(self, name: str, args: dict[str, Any], **kwargs: Any) -> Any:
        self.calls += 1
        return await self._inner.call_tool(name, args, **kwargs)


class EngineError(RuntimeError):
    pass


@dataclass
class RunResult:
    run_id: str
    status: str  # ACCEPTED | AWAITING_APPROVAL | AWAITING_CHECKPOINT | AWAITING_MODEL | BLOCKED | EXHAUSTED | FAILED
    run_dir: Path
    output: Any = None  # the final node's output
    final_node: str = ""
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    executed: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    approval_package: Path | None = None
    reason: str = ""
    defects: list[dict[str, Any]] = field(default_factory=list)  # run-level defects (integrity, final check)
    pending: list[dict[str, Any]] = field(default_factory=list)  # host mode: model requests awaiting an answer
    memory: dict[str, Any] = field(default_factory=dict)  # what became of this run's memory proposals

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "status": self.status, "run_dir": str(self.run_dir),
            "final_node": self.final_node, "output": self.output, "nodes": self.nodes,
            "budget": self.budget, "executed": self.executed, "reused": self.reused,
            "skipped": self.skipped, "reason": self.reason, "defects": self.defects,
            "pending": self.pending, "memory": self.memory,
            "approval_package": str(self.approval_package) if self.approval_package else None,
        }


def default_runs_root() -> Path:
    return Path(os.environ.get("AGENT_FORGE_RUNS", "runs")).resolve()


def resolve_workflow_dir(workflow: str | Path) -> Path:
    """Accept a workflow name (packaged, ./workflows, $AGENT_FORGE_WORKFLOWS) or a directory path."""
    p = Path(workflow)
    if p.is_dir() and (p / "contract.yaml").exists():
        return p.resolve()
    found = discover_workflows()
    if str(workflow) in found:
        return Path(found[str(workflow)]).resolve()
    raise EngineError(f"unknown workflow {workflow!r}; available: {', '.join(sorted(found)) or '(none)'}")


def _resolve_model(ref: str | None, workflow_dir: Path) -> type[BaseModel] | None:
    if not ref:
        return None
    if ":" not in ref and hasattr(T, ref):
        return getattr(T, ref)
    if ":" in ref:
        obj = resolve_callable(ref, workflow_dir)
    else:
        mod, _, name = ref.rpartition(".")
        obj = getattr(importlib.import_module(mod), name)
    if not (isinstance(obj, type) and issubclass(obj, BaseModel)):
        raise EngineError(f"output_schema {ref!r} is not a pydantic model")
    return obj


def _retry_candidates(state: dict[str, Any]) -> list[str]:
    """Nodes that ended without passing: a resume with retry_blocked gives them fresh attempts."""
    out = []
    for node_id, rec in (state.get("nodes") or {}).items():
        failed_loop = rec.get("loop_state") in ("BLOCKED", "EXHAUSTED")
        failed_script = rec.get("kind") == "script" and rec.get("status") in ("BLOCKED", "FAILED")
        unresolved_review = rec.get("review_state") == "UNRESOLVED"
        if failed_loop or failed_script or unresolved_review:
            out.append(node_id)
    return out


def _grant_retry(store: RunStore, node_ids: list[str]) -> None:
    """Open a new round for nodes that ended BLOCKED/EXHAUSTED: fresh max_attempts, history kept.

    The attempt list is never cleared: the loop continues the numbering after ``round_start``,
    so earlier attempts (and their output files) stay in the audit record.
    """
    state = store.load_state()
    for node_id in node_ids:
        rec = state.get("nodes", {}).get(node_id) or {}
        if rec.get("loop_state") in ("BLOCKED", "EXHAUSTED"):
            rec.update(status="RUNNING", loop_state="RUNNING", reason="",
                       round_start=len(rec.get("attempts") or []), rounds=int(rec.get("rounds") or 1) + 1)
        elif rec.get("kind") == "script":
            rec.update(status="RUNNING", reason="", script_input_hash="")
        if rec.get("review_state") == "UNRESOLVED":
            rec.update(review_rounds=0, review_state="")  # a human-granted retry allows the rework rounds again
    store.save_state(state)


def _force_fresh(store: RunStore, node_ids: set[str]) -> None:
    """--force: make a bounded node's stored verdict stale so the worker and gates really run again."""
    state = store.load_state()
    touched = False
    for node_id in node_ids:
        rec = state.get("nodes", {}).get(node_id)
        if rec and (rec.get("loop_input_hash") or rec.get("script_input_hash")):
            rec["loop_input_hash"] = "forced"
            rec["script_input_hash"] = ""
            touched = True
    if touched:
        store.save_state(state)


def _deliverable_paths(spec: T.WorkflowSpec, contract: T.Contract) -> dict[str, list[str]]:
    """node id -> workspace paths that are that node's deliverables (moved aside if it does not pass).

    A node's declared artifacts, plus - for the final node - every contract required output that
    no other node declares.
    """
    final_node = spec.final_node or spec.nodes[-1].id
    declared_elsewhere = {p for n in spec.nodes if n.id != final_node for p in n.artifacts.values()}
    out: dict[str, list[str]] = {}
    for n in spec.nodes:
        paths = list(dict.fromkeys(n.artifacts.values()))
        if n.id == final_node:
            paths += [o.path for o in contract.required_outputs if o.path not in declared_elsewhere and o.path not in paths]
        out[n.id] = paths
    return out


def _quarantine(store: RunStore, tracer: Any, node_id: str, paths: list[str], why: str) -> list[str]:
    """Move a node's deliverables to ``workspace/rejected/<node>/`` so a deliverable path never
    holds an artifact that did not pass its gates. Returns the paths moved."""
    ws = store.workspace
    moved: list[str] = []
    for rel in paths:
        src = ws / rel
        try:
            if not os.path.lexists(src) or not src.resolve().is_relative_to(ws.resolve()):
                continue
            dest = ws / REJECTED_DIR / node_id / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(dest):
                if dest.is_dir() and not dest.is_symlink():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            shutil.move(str(src), str(dest))
            moved.append(rel)
        except OSError:
            continue
    if moved:
        store.checkpoint(f"{node_id}: rejected artifacts moved aside ({why})",
                         [*moved, f"{REJECTED_DIR}/{node_id}"])
        tracer.emit("node.artifacts_rejected", node_id=node_id, reason=why, moved=moved,
                    to=f"{REJECTED_DIR}/{node_id}")
    return moved


def _final_output_defects(store: RunStore, contract: T.Contract) -> list[T.Defect]:
    """Run-level definition of done: every required output exists in the workspace and is not empty."""
    defects: list[T.Defect] = []
    ws = store.workspace.resolve()
    for o in contract.required_outputs:
        path = ws / o.path
        try:
            ok_file = path.is_file() and path.resolve().is_relative_to(ws)
            empty = ok_file and (path.stat().st_size == 0
                                 or (path.stat().st_size < 65536 and not path.read_bytes().strip()))
        except OSError:
            ok_file, empty = False, False
        if not ok_file:
            defects.append(T.Defect(code="OUTPUT_MISSING", location=o.path,
                                    message=f"required output '{o.name}' ({o.path}) does not exist in the workspace",
                                    remediation_action=f"The workflow must write '{o.path}' before it can be accepted."))
        elif empty:
            defects.append(T.Defect(code="OUTPUT_EMPTY", location=o.path,
                                    message=f"required output '{o.name}' ({o.path}) is empty",
                                    remediation_action=f"Write the real content to '{o.path}'."))
    return defects


def _path_str(p: Any) -> str | None:
    return str(Path(p).resolve()) if p else None


async def run_workflow(
    workflow: str | Path,
    inputs: dict[str, Any] | None = None,
    *,
    runs_root: Path | None = None,
    run_id: str | None = None,
    resume: bool = False,
    retry_blocked: bool = True,
    force: set[str] | None = None,
    models_path: Path | None = None,
    policy_path: Path | None = None,
    profile: str | None = None,
    llm: T.LLM | None = None,
    provider: Any = None,
    approved_tools: list[str] | None = None,
    corpus_dir: Path | None = None,
    max_parallel: int = 8,
    accept_pack_change: bool = False,
    max_resumes: int | None = None,
    tool_budget: int | None = None,
    host: bool | None = None,
    separate_agents: bool | None = None,
    manager: str | None = None,
    memory_root: Path | None = None,
    use_memory: bool = True,
) -> RunResult:
    """Run (or resume) a workflow pack end to end and return its terminal RunResult.

    resume=True re-opens `run_id`: nodes that already passed with unchanged inputs are reused,
    a node interrupted mid-loop continues at its next attempt, and (retry_blocked) nodes that
    ended BLOCKED/EXHAUSTED get a fresh round of attempts - at most ``max_resumes`` times per run
    (default: the contract's ``max_resumes``). Attempt history is cumulative, never overwritten.

    A resume uses the corpus, policy, models file and profile the run started with unless they are
    passed again (an override is traced). If the pack changed since the run started, resume is
    refused unless ``accept_pack_change`` is set; then every node is evaluated again.

    Budgets: cost and tool calls are cumulative over the whole run (``tool_budget`` raises the tool
    budget explicitly); ``contract.timeout_s`` applies to each invocation.
    """
    workflow_dir = resolve_workflow_dir(workflow)
    runs_root = Path(runs_root) if runs_root else default_runs_root()

    prior: dict[str, Any] = {}
    overrides: dict[str, Any] = {}
    if resume:
        if not run_id:
            raise EngineError("resume requires a run_id")
        if not (runs_root / run_id / "state.json").is_file():
            raise EngineError(f"no such run: {runs_root / run_id}")
        prior = read_state(runs_root / run_id)
        if prior.get("status") in DECIDED_STATUSES:
            raise EngineError(f"run {run_id} already has a human decision ({prior['status']}); start a new run")
        saved = prior.get("config") or {}
        given = {"corpus_dir": _path_str(corpus_dir), "policy_path": _path_str(policy_path),
                 "models_path": _path_str(models_path), "profile": profile, "tool_budget": tool_budget}
        overrides = {k: {"was": saved.get(k), "now": v} for k, v in given.items()
                     if v is not None and saved.get(k) is not None and saved.get(k) != v}
        corpus_dir = corpus_dir if corpus_dir is not None else (Path(saved["corpus_dir"]) if saved.get("corpus_dir") else None)
        policy_path = policy_path if policy_path is not None else (Path(saved["policy_path"]) if saved.get("policy_path") else None)
        models_path = models_path if models_path is not None else (Path(saved["models_path"]) if saved.get("models_path") else None)
        profile = profile if profile is not None else saved.get("profile")
        tool_budget = tool_budget if tool_budget is not None else saved.get("tool_budget")
        host = host if host is not None else bool(saved.get("host"))
        separate_agents = separate_agents if separate_agents is not None else bool(saved.get("separate_agents"))
        manager = manager if manager is not None else saved.get("manager")
        memory_root = memory_root if memory_root is not None else (Path(saved["memory_root"]) if saved.get("memory_root") else None)
    elif run_id and (runs_root / run_id / "state.json").exists():
        raise EngineError(f"run {run_id!r} already exists under {runs_root}; resume it or choose another run id")

    policy = load_policy(policy_path)
    contract = load_contract(workflow_dir, policy=policy)
    spec = load_workflow(workflow_dir)
    unknown = sorted(set(force or ()) - {n.id for n in spec.nodes})
    if unknown:
        raise EngineError(f"cannot force unknown node(s): {', '.join(unknown)}; "
                          f"nodes: {', '.join(n.id for n in spec.nodes)}")
    if resume and inputs is None:
        inputs = prior.get("inputs") or {}
    inputs = validate_inputs(contract, inputs or {})
    manifest = build_manifest(workflow_dir, contract)
    if tool_budget is not None and int(tool_budget) < 0:
        raise EngineError(f"tool_budget must be >= 0, got {tool_budget}")

    if resume:
        store = RunStore.open(runs_root, run_id)
    else:
        store = RunStore.create(runs_root, run_id)
    state = store.load_state()
    tracer = store.tracer

    retry_nodes: list[str] = []
    if resume:
        stored = state.get("manifest")
        if stored and stored != manifest:
            changed = sorted(k for k in set(stored) | set(manifest) if stored.get(k) != manifest.get(k))
            tracer.emit("run.manifest_changed", changed=changed, accepted=bool(accept_pack_change))
            if not accept_pack_change:
                store.stamp()
                raise EngineError(
                    f"the workflow pack changed since run {run_id} started ({', '.join(changed)}): its recorded gate "
                    "verdicts no longer describe this pack. Start a new run, or resume with accept_pack_change "
                    "(--accept-pack-change) to evaluate every node again under the changed pack.")
        if retry_blocked:
            retry_nodes = _retry_candidates(state)
            limit = contract.max_resumes if max_resumes is None else int(max_resumes)
            used = int(state.get("retry_count") or 0)
            if retry_nodes and used >= limit:
                tracer.emit("run.retry_refused", nodes=retry_nodes, retry_count=used, max_resumes=limit)
                store.stamp()
                raise EngineError(
                    f"run {run_id} has used {used} of {limit} retry resume(s) (max_resumes); "
                    f"{', '.join(retry_nodes)} did not pass. Start a new run, or raise the limit explicitly "
                    "(max_resumes / --max-resumes).")

    budget = T.Budget(
        cost_cap_usd=effective_cost_cap(contract, policy),
        tool_budget=int(tool_budget) if tool_budget is not None else contract.tool_budget,
    )
    if resume:
        # Spend and tool calls are cumulative over the run: a resume does not hand out a new budget.
        budget.restore(state.get("budget") or {})
        if retry_nodes:
            _grant_retry(store, retry_nodes)
            tracer.emit("run.retry", nodes=retry_nodes, retry_count=int(state.get("retry_count") or 0) + 1)
        if overrides:
            tracer.emit("run.config_override", overrides=overrides)
    if force:
        _force_fresh(store, set(force))

    config = {"corpus_dir": _path_str(corpus_dir), "policy_path": _path_str(policy_path),
              "models_path": _path_str(models_path), "profile": profile,
              "tool_budget": int(tool_budget) if tool_budget is not None else None, "host": bool(host),
              "separate_agents": bool(separate_agents) and bool(host), "manager": (manager or "") if separate_agents else "",
              "memory_root": _path_str(memory_root)}
    store.update_state(
        status="RUNNING", reason="", workflow=contract.name, workflow_version=contract.version,
        workflow_dir=str(workflow_dir), inputs=inputs, manifest=manifest, started_at=now_iso(),
        approved_tools=sorted(set(approved_tools or []) | set(state.get("approved_tools") or [])),
        config=config, policy_hash=stable_hash(policy.model_dump(mode="json")),
        resume_count=int(state.get("resume_count") or 0) + (1 if resume else 0),
        retry_count=int(state.get("retry_count") or 0) + (1 if retry_nodes else 0),
    )
    if resume and state.get("policy_hash") and state["policy_hash"] != stable_hash(policy.model_dump(mode="json")):
        tracer.emit("run.policy_changed", note="the effective policy differs from the one this run started with")

    try:
        return await _run(
            store=store, state=state, workflow_dir=workflow_dir, contract=contract, spec=spec, policy=policy,
            manifest=manifest, budget=budget, inputs=inputs, resume=resume, retry_blocked=retry_blocked,
            force=force, models_path=models_path, profile=profile, llm=llm, provider=provider,
            corpus_dir=corpus_dir, max_parallel=max_parallel, host=bool(host),
            memory_root=(memory_root or default_memory_root(runs_root)) if use_memory else None,
        )
    except Exception as exc:
        # An engine failure must not leave the run "RUNNING" forever. (BaseExceptions such as
        # KeyboardInterrupt / CancelledError / a simulated crash propagate with the state untouched:
        # that run really is interrupted and `resume` continues it.)
        tracer.emit("run.error", error=f"{type(exc).__name__}: {exc}")
        store.update_state(status="FAILED", reason=f"engine error: {type(exc).__name__}: {exc}",
                           budget=budget.snapshot(), finished_at=now_iso())
        raise


async def _run(
    *, store: RunStore, state: dict[str, Any], workflow_dir: Path, contract: T.Contract, spec: T.WorkflowSpec,
    policy: Any, manifest: dict[str, str], budget: T.Budget, inputs: dict[str, Any], resume: bool,
    retry_blocked: bool, force: set[str] | None, models_path: Path | None, profile: str | None,
    llm: T.LLM | None, provider: Any, corpus_dir: Path | None, max_parallel: int, host: bool = False,
    memory_root: Path | None = None,
) -> RunResult:
    tracer = store.tracer
    approved = store.load_state()["approved_tools"]
    tracer.emit("run.start", workflow=contract.name, version=contract.version, resume=resume,
                inputs=policy.redact(inputs))
    tracer.emit("contract.loaded", name=contract.name, version=contract.version,
                max_attempts=contract.max_attempts, tool_budget=budget.tool_budget,
                cost_cap_usd=budget.cost_cap_usd, manifest_hash=stable_hash(manifest),
                gates={e.value: [g.name for g in gs] for e, gs in contract.gates.items()})

    host_llm: HostLLM | None = None
    if llm is None and host:
        # Host mode: the assistant driving this run is the model. A model call pauses the run with a
        # request file; the answer is read back on resume. Gates, budgets and the loop are unchanged.
        llm = host_llm = HostLLM(store, tracer)
        tracer.emit("run.host_mode", note="model calls are answered by the host assistant, not a provider")
        if (store.load_state().get("config") or {}).get("separate_agents"):
            tracer.emit("run.separate_agents", manager=(store.load_state().get("config") or {}).get("manager") or "",
                        note="each node must be answered by a different named agent; the names are declared by the "
                             "manager and cannot be verified by this process")
    if llm is None:
        cfg = load_models_config(models_path)
        mock_provider = None
        if provider is None and (workflow_dir / "mock.py").exists():
            # Offline mode: a pack may ship mock.py:responder, a deterministic stand-in model. It answers
            # ONLY for roles routed to mock/ models; a role routed to a real model always calls that model.
            roles = sorted({n.role for n in spec.nodes} | {"orchestrator"})
            mock_roles = [r for r in roles if str(cfg.resolve_role(r, profile)[1].model).startswith("mock/")]
            if mock_roles:
                mock_provider = MockProvider(resolve_callable("mock.py:responder", workflow_dir))
                tracer.emit("run.offline", note="using the workflow's deterministic mock responder",
                            roles=mock_roles, real_roles=[r for r in roles if r not in mock_roles])
        llm = LLMClient(cfg, budget=budget, tracer=tracer, provider=provider, profile=profile,
                        mock_provider=mock_provider)
        role_models = {r: str(cfg.resolve_role(r, profile)[1].model) for r in {n.role for n in spec.nodes}}
    elif host_llm is not None:
        role_models = {n.role: "host assistant" for n in spec.nodes}
    else:
        role_models = {}
    # A reviewer runs under another role than the authors (the workflow loader enforces that). Whether
    # that role is also another *model* depends on the models file: record it, so a reader of the
    # approval package knows if "independent" meant a second model or only a second, clean context.
    by_id = {n.id: n for n in spec.nodes}
    review_info: dict[str, Any] = {}
    for n in spec.nodes:
        if n.kind != "review":
            continue
        mine = role_models.get(n.role)
        authors = {t: {"role": by_id[t].role, "model": role_models.get(by_id[t].role)} for t in n.reviews}
        distinct = None if not mine else all(a["model"] and a["model"] != mine for a in authors.values())
        review_info[n.id] = {"role": n.role, "model": mine, "authors": authors, "distinct_model": distinct,
                             "max_review_rounds": n.max_review_rounds}
        tracer.emit("review.independence", node_id=n.id, role=n.role, model=mine, authors=authors,
                    distinct_model=distinct)
    for n in spec.nodes:
        if n.brief:
            tracer.emit("node.brief", node_id=n.id, brief=n.brief.model_dump(mode="json"))
    gates = GateRunner(contract, workflow_dir=workflow_dir, policy=policy, tracer=tracer, manifest=manifest,
                       extra={"corpus_dir": str(Path(corpus_dir).resolve() if corpus_dir else workflow_dir / "corpus")})
    harness = Harness(workspace=store.workspace, workflow_dir=workflow_dir, contract=contract, policy=policy,
                      gates=gates, budget=budget, tracer=tracer, run_id=store.run_id, manifest=manifest,
                      approved_tools=approved)
    register_builtin_tools(harness, corpus_dir=corpus_dir)
    # Decisions (per run) and memory (across runs). A workflow reads or proposes memory only as far as
    # its contract's `memory` section allows; proposals are committed only if this run is accepted.
    corpus_path = Path(corpus_dir).resolve() if corpus_dir else workflow_dir / "corpus"
    fingerprint = corpus_fingerprint(CorpusIndex(corpus_path).refresh().documents) if corpus_path.is_dir() else ""
    scopes = {"global": "global", "workflow": f"workflow:{contract.name}"}
    if fingerprint:
        scopes["corpus"] = f"corpus:{fingerprint}"
    wants_memory = bool(contract.memory.read or contract.memory.write)
    mem_store = MemoryStore(memory_root) if (memory_root is not None and wants_memory) else None
    proposals = Proposals(store.run_dir)
    if (proposals.outcome() or {}).get("status") == "discarded":
        proposals.done_path.unlink(missing_ok=True)  # a resumed run gets to propose again
    register_memory_tools(harness, decisions=DecisionLog(store.run_dir), proposals=proposals, store=mem_store,
                          spec=contract.memory, scopes=scopes, conditions={"corpus_fingerprint": fingerprint},
                          tracer=tracer)
    store.update_state(memory={"root": str(mem_store.root) if mem_store else None, "scopes": scopes,
                               "corpus_fingerprint": fingerprint}, reviews=review_info)
    # A node may not overwrite another node's declared artifacts (ARTIFACT_NOT_OWNED).
    harness.register_artifact_owners({n.id: list(n.artifacts.values()) for n in spec.nodes if n.artifacts})
    store.init_git()

    multi = len(spec.nodes) > 1
    unscoped = [n.id for n in spec.nodes if n.kind != "script" and not n.artifacts]
    # Bounded nodes that declare no artifacts checkpoint/discard the whole workspace, which is unsafe
    # next to a sibling running in parallel: serialise such workflows instead of risking lost work.
    serial_lock = asyncio.Lock() if (multi and unscoped) else None
    if serial_lock:
        tracer.emit("run.serialised", reason="bounded nodes without declared artifacts", nodes=unscoped)
    version = stable_hash({"manifest": manifest, "contract": contract.model_dump(mode="json")})[:16]
    deliverables = _deliverable_paths(spec, contract)
    node_info: dict[str, dict[str, Any]] = {}

    def reject(node_id: str, why: str) -> None:
        _quarantine(store, tracer, node_id, deliverables.get(node_id, []), why)

    def make_fn(node: T.NodeSpec):
        raw_worker = resolve_callable(node.worker, workflow_dir)
        node_harness = harness.for_node(node.id)

        brief = node.brief.model_dump(mode="json") if node.brief else None
        gated_by = [d for d in node.depends_on if by_id[d].checkpoint]

        async def worker(ctx: T.WorkerContext) -> Any:
            counted = _CountingHarness(ctx.harness)
            ctx.harness = counted
            ctx.extra.setdefault("brief", brief)
            try:
                raw = await raw_worker(ctx)
                if node.kind == "review":
                    # A reviewer may only name nodes it reviews and must say what is wrong. Anything
                    # else is not a review: the attempt fails and the loop asks for a repair.
                    shaped, bad = serialise_output(raw)
                    problems = [bad.message] if bad is not None else TEAM.review_problems(shaped, node)
                    if problems:
                        raise ValueError("review output is not usable: " + "; ".join(problems[:6]))
                return raw
            except HostInputRequired:
                # The attempt will be replayed from its checkpoint once the host answers: give back the
                # tool calls it made, so waiting for the model never eats the tool budget.
                with budget._lock:
                    budget.tool_calls = max(0, budget.tool_calls - counted.calls)
                raise
            except SystemExit as exc:  # sys.exit() in a worker is a worker failure, not a run verdict
                raise RuntimeError(f"worker called sys.exit({exc.code!r})") from exc

        async def run_script(node_inputs: dict[str, Any]) -> NodeOutcome:
            """A script node gets exactly one attempt: worker, integrity, PreStop gates. No repair loop."""
            key = stable_hash({"inputs": node_inputs, "version": version})
            rec = store.get_node(node.id) or {}
            if (not retry_blocked and rec.get("kind") == "script" and rec.get("script_input_hash") == key
                    and rec.get("status") in ("BLOCKED", "FAILED")):
                info = {"status": rec["status"], "reason": rec.get("reason", ""), "defects": rec.get("defects", []),
                        "attempts": 1}
                node_info[node.id] = info
                tracer.emit("script.reused", node_id=node.id, status=rec["status"])
                return NodeOutcome(status="blocked" if rec["status"] == "BLOCKED" else "failed",
                                   output=None, detail=info)

            def done(status: str, reason: str, defects: list[T.Defect], output: Any) -> NodeOutcome:
                info = {"status": status, "reason": reason, "attempts": 1,
                        "defects": [d.model_dump(mode="json") for d in defects]}
                node_info[node.id] = info
                store.set_node(node.id, kind="script", status=status, reason=reason, defects=info["defects"],
                               script_input_hash=key)
                tracer.emit("script.terminal", node_id=node.id, state=status, reason=reason,
                            defects=[d.code for d in defects])
                if status != "ACCEPTED":
                    reject(node.id, reason)
                    return NodeOutcome(status="blocked" if status == "BLOCKED" else "failed", output=output, detail=info)
                store.checkpoint(f"{node.id}: script", sorted(set(node.artifacts.values())) if multi else None)
                return NodeOutcome(status="ok", output=output)

            ctx = T.WorkerContext(
                run_id=store.run_id, node_id=node.id, attempt=1, inputs=node_inputs,
                workspace=store.workspace, llm=llm, harness=node_harness, contract=contract,
                role=node.role, tracer=tracer,
            )
            try:
                raw = await worker(ctx)
            except T.BudgetExceeded as exc:
                return done("BLOCKED", f"budget:{exc.kind}", [T.Defect(
                    code="BUDGET_EXCEEDED", location=exc.kind, message=str(exc),
                    remediation_action="Raise the budget in the contract or reduce the work.")], None)
            except Exception as exc:  # noqa: BLE001 - one attempt, no repair: a raising script node failed
                return done("FAILED", f"{type(exc).__name__}: {exc}", [T.Defect(
                    code="WORKER_ERROR", location=node.id, message=str(exc) or type(exc).__name__,
                    remediation_action="Fix the cause of the exception and produce the required output.")], None)
            out, bad = serialise_output(raw) if raw is not None else (None, None)
            if bad is not None:
                return done("FAILED", "worker output invalid", [bad], None)
            integrity = harness.verify_integrity()
            if integrity:
                return done("BLOCKED", "integrity", list(integrity), out)
            verdict = await gates.run(T.HookContext(
                event=T.HookEvent.PRE_STOP, run_id=store.run_id, node_id=node.id, attempt=1,
                workspace=str(store.workspace), workflow_dir=str(workflow_dir), output=out,
                artifacts=dict(node.artifacts),
                extra={"run_inputs": node_inputs.get("inputs", {}),
                       "upstream": {k: v for k, v in node_inputs.items() if k != "inputs"}},
            ))
            if verdict.decision == T.Decision.ALLOW:
                return done("ACCEPTED", "script", [], out)
            if verdict.decision == T.Decision.DENY:
                return done("BLOCKED", f"denied:{verdict.reason or verdict.gate or 'gate'}", list(verdict.defects), out)
            return done("FAILED", "gates asked for a repair, but a script node gets one attempt",
                        list(verdict.defects), out)

        async def fn(node_inputs: dict[str, Any]) -> NodeOutcome:
            try:
                for dep in gated_by:
                    approved, why = TEAM.checkpoint_status(store.load_state(), dep)
                    if not approved:
                        # Nothing downstream of a checkpoint runs until a human approved exactly this output.
                        info = {"status": AWAITING_CHECKPOINT, "checkpoint": dep, "defects": [],
                                "reason": f"waiting for a human decision on checkpoint '{dep}' ({why})",
                                "attempts": len((store.get_node(node.id) or {}).get("attempts") or [])}
                        node_info[node.id] = info
                        tracer.emit("checkpoint.waiting", node_id=node.id, checkpoint=dep, why=why)
                        return NodeOutcome(status="blocked", output=None, detail=info)
                if node.kind == "script":
                    return await run_script(node_inputs)
                if serial_lock:
                    await serial_lock.acquire()
                try:
                    res = await run_bounded_loop(
                        worker, node=node, contract=contract, inputs=node_inputs, llm=llm, harness=node_harness,
                        gates=gates, store=store, budget=budget, tracer=tracer, workflow_dir=workflow_dir,
                        scope_to_artifacts=multi and bool(node.artifacts), version=version,
                        context_extra={"brief": brief,
                                       # which look this is for a reviewer: 1 on the first pass, 2 after one rework, ...
                                       "review_round": int((store.get_node(node.id) or {}).get("review_rounds") or 0) + 1},
                    )
                finally:
                    if serial_lock:
                        serial_lock.release()
                info = {"status": res.state.value, "reason": res.reason, "attempts": len(res.attempts),
                        "defects": [d.model_dump(mode="json") for d in res.defects]}
                node_info[node.id] = info
                if res.state.value != "ACCEPTED":
                    reject(node.id, f"{res.state.value}: {res.reason}")
                elif node.kind == "review":
                    # The reviewer's own gates passed, so its findings stand. Blocking ones mean the
                    # reviewed work is not done: nothing downstream runs on it (the engine decides
                    # below whether the authors get another round).
                    blocking, advisory = TEAM.split_findings(res.output)
                    count = sum(len(v) for v in blocking.values())
                    rec = store.get_node(node.id) or {}
                    history = list(rec.get("review_history") or [])
                    key = stable_hash(res.output)
                    if not history or history[-1].get("output_hash") != key:
                        history.append({"at": now_iso(), "output_hash": key, "attempt": len(res.attempts),
                                        "rounds_used": int(rec.get("review_rounds") or 0),
                                        "blocking": blocking, "advisory": advisory})
                        store.set_node(node.id, review_history=history)
                        tracer.emit("review.verdict", node_id=node.id, blocking=count, advisory=len(advisory),
                                    targets=sorted(blocking), rounds_used=int(rec.get("review_rounds") or 0))
                    if blocking:
                        info.update(status=TEAM.CHANGES_REQUESTED, blocking=blocking,
                                    reason=f"{count} blocking finding(s) on {', '.join(sorted(blocking))}")
                        return NodeOutcome(status="blocked", output=res.output, detail=info)
                    store.set_node(node.id, review_state="PASSED")
                status = {"ACCEPTED": "ok", "BLOCKED": "blocked", "EXHAUSTED": "failed"}[res.state.value]
                return NodeOutcome(status=status, output=res.output, detail=info)
            except HostInputRequired as pause:
                # Not a failure and not an attempt: drop the half-done attempt's files and wait.
                scoped = multi and bool(node.artifacts)
                store.discard_changes(sorted(set(node.artifacts.values())) if scoped else None)
                rec = store.get_node(node.id) or {}
                info = {"status": "AWAITING_MODEL", "reason": f"waiting for host answer {pause.request_id}",
                        "defects": rec.get("defects", []), "attempts": len(rec.get("attempts") or []),
                        "request_id": pause.request_id}
                node_info[node.id] = info
                return NodeOutcome(status="blocked", output=None, detail=info)
            except Exception:
                reject(node.id, "node raised an exception")
                raise
            finally:
                store.update_state(budget=budget.snapshot())

        return fn

    graph = Graph()
    try:
        for node in spec.nodes:
            graph.add(GraphNode(
                id=node.id, fn=make_fn(node), depends_on=list(node.depends_on),
                output_model=_resolve_model(node.output_schema, workflow_dir),
                version=version, input_keys=node.input_keys,
            ))
        graph.validate()
    except (ContractError, EngineError, GraphError) as exc:
        store.update_state(status="FAILED", reason=f"{type(exc).__name__}: {exc}", finished_at=now_iso())
        tracer.emit("run.end", status="FAILED", reason=str(exc), **budget.snapshot())
        store.stamp()
        if isinstance(exc, GraphError):
            raise EngineError(str(exc)) from exc
        raise

    reason = ""
    timed_out = False
    runner = GraphRunner(store, tracer, max_parallel=max_parallel)
    decision_log = DecisionLog(store.run_dir)

    def plan_rework(gres: Any) -> set[str]:
        """After a graph pass: for every reviewer that asked for changes, either send the work back
        (returns the nodes to run again) or, once its rounds are used up, let the findings block."""
        again: set[str] = set()
        for n in spec.nodes:
            oc = gres.outcomes.get(n.id)
            if n.kind != "review" or oc is None or oc.detail.get("status") != TEAM.CHANGES_REQUESTED:
                continue
            blocking: dict[str, list[dict[str, Any]]] = oc.detail.get("blocking") or {}
            used = int((store.get_node(n.id) or {}).get("review_rounds") or 0)
            count = sum(len(v) for v in blocking.values())
            if used >= n.max_review_rounds:
                defects = [d for t, fs in blocking.items() for d in TEAM.findings_to_defects(fs, n.id)]
                node_info[n.id].update(
                    status="BLOCKED", defects=[d.model_dump(mode="json") for d in defects],
                    reason=f"review: {count} blocking finding(s) unresolved after {used} rework round(s)")
                store.set_node(n.id, review_state="UNRESOLVED")
                tracer.emit("review.unresolved", node_id=n.id, blocking=count, rounds_used=used,
                            targets=sorted(blocking))
                continue
            for target, findings in blocking.items():
                TEAM.reopen_for_rework(store, target, findings, reviewer=n.id, round_no=used + 1)
                listed = "; ".join(f"{f.get('location') or target}: {str(f.get('problem'))[:160]}" for f in findings[:8])
                decision_log.append(
                    "rejected", f"reviewer {n.id} sent the accepted output of {target} back: {listed}",
                    node_id=target, attempt=len((store.get_node(target) or {}).get("attempts") or []),
                    source="review", data={"reviewer": n.id, "round": used + 1, "findings": findings[:30]})
                again.add(target)
            store.set_node(n.id, review_rounds=used + 1, review_state="REWORK")
            tracer.emit("review.rework", node_id=n.id, round=used + 1, max_rounds=n.max_review_rounds,
                        targets=sorted(blocking), blocking=count)
        return again

    async def run_graph() -> Any:
        forced, ran, res = force, [], None
        while True:
            res = await runner.run(graph, inputs, force=forced)
            ran += [x for x in res.executed if x not in ran]
            forced = plan_rework(res)
            if not forced:
                res.executed = ran
                res.reused = [x for x in res.reused if x not in ran]
                return res

    try:
        gres = await asyncio.wait_for(run_graph(), timeout=contract.timeout_s)
        outcomes, executed, reused, skipped = gres.outcomes, gres.executed, gres.reused, gres.skipped
        gstatus = gres.status
    except TimeoutError:
        timed_out = True
        gstatus, outcomes, reused, skipped = "blocked", {}, [], []
        reason = f"timeout after {contract.timeout_s:g}s"
        executed = [k for k, v in node_info.items() if v.get("status") != "INTERRUPTED"]
        # Nodes cut off mid-flight: drop their half-written files and move what they had aside, so no
        # deliverable path holds work that never passed a gate. Their loop record stays RUNNING: resume
        # continues at the next attempt.
        for n in spec.nodes:
            rec = store.get_node(n.id) or {}
            if n.id in node_info or rec.get("graph_status") == "ok":
                continue  # finished (or reused) before the deadline
            if rec.get("graph_status") == "running":
                scoped = multi and bool(n.artifacts)
                store.discard_changes(sorted(set(n.artifacts.values())) if scoped else None)
                reject(n.id, reason)
                store.set_node(n.id, graph_status="blocked", finished_at=now_iso())
            node_info[n.id] = {"status": "INTERRUPTED", "reason": reason, "defects": [],
                               "attempts": len(rec.get("attempts") or [])}

    final_node = spec.final_node or spec.nodes[-1].id
    nodes: dict[str, dict[str, Any]] = {}
    for n in spec.nodes:
        rec = store.get_node(n.id) or {}
        oc = outcomes.get(n.id)
        info = dict(node_info.get(n.id) or {})
        if not info:  # reused or skipped this time: report from the persisted record
            info = {"status": rec.get("loop_state") or rec.get("status")
                    or ("ACCEPTED" if rec.get("graph_status") == "ok" else ""),
                    "reason": rec.get("reason", ""), "defects": rec.get("defects", []),
                    "attempts": len(rec.get("attempts") or [])}
        info["graph_status"] = oc.status if oc else rec.get("graph_status", "")
        if oc and oc.status == "skipped":
            info["status"], info["reason"] = "SKIPPED", f"upstream {oc.detail.get('blocked_by', '')} did not pass"
        if oc and oc.status == "failed" and not info.get("status"):
            info["status"], info["reason"] = "FAILED", str(oc.detail.get("error") or oc.detail.get("code") or "")
        nodes[n.id] = info

    final_ok = bool(outcomes.get(final_node)) and outcomes[final_node].status == "ok"
    integrity = verify_manifest(workflow_dir, manifest)
    run_defects: list[T.Defect] = list(integrity)
    if integrity:
        status, reason = "BLOCKED", "integrity: immutable workflow files changed during the run"
        for n in spec.nodes:  # verdicts reached while the evaluator was being modified are not trusted
            reject(n.id, "integrity")
    elif any(i.get("status") == "AWAITING_MODEL" for i in nodes.values()):
        waiting = sorted(i["request_id"] for i in nodes.values() if i.get("status") == "AWAITING_MODEL")
        status, reason = "AWAITING_MODEL", "waiting for the host model to answer: " + ", ".join(waiting)
    elif any(i.get("status") == AWAITING_CHECKPOINT for i in nodes.values()):
        waiting_on = sorted({str(i["checkpoint"]) for i in nodes.values() if i.get("status") == AWAITING_CHECKPOINT})
        status = AWAITING_CHECKPOINT
        reason = "waiting for a human decision on checkpoint(s): " + ", ".join(waiting_on)
    elif gstatus == "ok" and final_ok:
        # Run-level definition of done, whatever the node kinds: every required output is really there.
        missing = _final_output_defects(store, contract)
        if missing:
            run_defects += missing
            status = "BLOCKED"
            reason = "required output(s) missing or empty: " + ", ".join(d.location for d in missing)
            tracer.emit("run.final_check", decision="deny", defects=[d.code for d in missing],
                        locations=[d.location for d in missing])
        else:
            tracer.emit("run.final_check", decision="allow", outputs=[o.path for o in contract.required_outputs])
            status = "AWAITING_APPROVAL" if contract.approval.required else "ACCEPTED"
    elif gstatus == "blocked":
        status = "BLOCKED"
    elif any(i.get("status") == "EXHAUSTED" for i in nodes.values()):
        status = "EXHAUSTED"
    else:
        status = "FAILED"
    pending_checkpoints = sorted({str(i["checkpoint"]) for i in nodes.values()
                                  if i.get("status") == AWAITING_CHECKPOINT}) if status == AWAITING_CHECKPOINT else []
    if not reason and status not in ("ACCEPTED", "AWAITING_APPROVAL"):
        reason = "; ".join(f"{k}: {v.get('status')} ({v.get('reason')})" for k, v in nodes.items()
                           if v.get("status") not in ("ACCEPTED", "SKIPPED", ""))
    if harness.pending_approvals:
        reason = (reason + "; " if reason else "") + "tools awaiting approval: " + ", ".join(
            sorted({str(p.get("tool") or p.get("tool_name") or p) for p in harness.pending_approvals}))

    output = store.load_node_output(final_node) if final_ok else (
        outcomes[final_node].output if outcomes.get(final_node) else None)
    # Commit whatever is in the workspace, so "the workspace at HEAD" is exactly what this run ended with
    # and a later edit shows up as a dirty tree (`agent-forge approve` refuses that).
    workspace_head = store.checkpoint(f"run end: {status}", None)
    result = RunResult(
        run_id=store.run_id, status=status, run_dir=store.run_dir, output=output, final_node=final_node,
        nodes=nodes, budget=budget.snapshot(), executed=executed, reused=reused, skipped=skipped, reason=reason,
        defects=[d.model_dump(mode="json") for d in run_defects],
    )
    result_dict = result.to_dict()
    result_dict["integrity_defects"] = [d.model_dump(mode="json") for d in integrity]
    result_dict["workspace_head"] = workspace_head
    result_dict["timed_out"] = timed_out
    result_dict["graph_mermaid"] = graph.to_mermaid({k: v.get("graph_status", "") for k, v in nodes.items()})
    store.update_state(status=status, reason=reason, budget=budget.snapshot(), final_node=final_node,
                       finished_at=now_iso(), node_summary=nodes, workspace_head=workspace_head,
                       run_defects=result.defects, pending_checkpoints=pending_checkpoints,
                       host_pending=list(host_llm.raised) if host_llm and status == "AWAITING_MODEL" else [])
    result.pending = pending_requests(store) if status == "AWAITING_MODEL" else []
    result.memory = settle_run_memory(store.run_dir, store.load_state(), status, tracer)
    result.approval_package = build_approval_package(
        store, contract=contract, workflow=spec, result=result_dict, manifest=manifest,
        redact_patterns=policy.redact_patterns,
    )
    tracer.emit("run.end", status=status, reason=reason, **budget.snapshot())
    store.stamp()  # anchor the trace (event count + head hash) so a cut-off tail is detectable
    return result


async def resume_run(run_id: str, *, runs_root: Path | None = None, **kwargs: Any) -> RunResult:
    """Resume a crashed, blocked or exhausted run from its on-disk state."""
    runs_root = Path(runs_root) if runs_root else default_runs_root()
    if not (runs_root / run_id / "state.json").is_file():
        raise EngineError(f"no such run: {runs_root / run_id}")
    workflow_dir = read_state(runs_root / run_id).get("workflow_dir")
    if not workflow_dir:
        raise EngineError(f"run {run_id} has no recorded workflow_dir")
    return await run_workflow(workflow_dir, None, runs_root=runs_root, run_id=run_id, resume=True, **kwargs)


def list_runs(runs_root: Path | None = None) -> list[dict[str, Any]]:
    """Runs under ``runs_root``, most recently updated first. Read-only: nothing is created."""
    runs_root = Path(runs_root) if runs_root else default_runs_root()
    out = []
    if runs_root.is_dir():
        for d in runs_root.iterdir():
            if not (d / "state.json").is_file():
                continue
            try:
                s = read_state(d)
            except (OSError, ValueError):  # a corrupt run must not hide the others
                continue
            if not isinstance(s, dict):
                continue
            out.append({"run_id": d.name, "status": s.get("status"),
                        "workflow": s.get("workflow"), "updated_at": s.get("updated_at"),
                        "cost_usd": (s.get("budget") or {}).get("cost_usd")})
    out.sort(key=lambda r: (str(r.get("updated_at") or ""), r["run_id"]), reverse=True)
    return out
