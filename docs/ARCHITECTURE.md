# agent-forge architecture and interface contract

Reliability lives in deterministic scaffolding around the model, not in the model.
The stack: **Prompts -> Runtime -> Loops -> Graphs -> Gates -> Owned product.**

This file is the binding interface contract between modules. `runtime/types.py`
and `runtime/state.py` are already written and are the source of truth for shared
types; do not change them without flagging it in your report (additive changes
only, and only if unavoidable).

## Layout

```
agent-forge/
  pyproject.toml  models.yaml  policy.yaml  Dockerfile  README.md
  src/agent_forge/
    cli.py                 # `agent-forge run|resume|list|inspect|approve|validate|verify-trace|init`
    mcp_server.py          # MCP server exposing workflows as tools
    engine.py              # wires all layers: run_workflow(), resume_run()
    runtime/
      types.py   (DONE)    # shared pydantic models + Protocols
      state.py   (DONE)    # RunStore, FileTracer (hash-chained trace.jsonl), git checkpoints
      llm.py               # Layer 1: model-agnostic adapter
      contracts.py         # Layer 2: contract/workflow/policy loading + immutability manifest
      harness.py           # Layer 3a: sandboxed tool registry + permission boundary
      gates.py             # Layer 3b: hook gates (PreToolUse/PostToolUse/PreStop/OnError)
      loop.py              # Layer 4: bounded repair loop
      graph.py             # Layer 5: async DAG runner + selective invalidation
      audit.py             # Layer 6: trace summaries + approval_package.md
    workflows/verified_brief/   # bundled workflow pack (contract.yaml, workflow.yaml, evals/, workers/, corpus/)
  tests/unit/  tests/regression/
  runs/<run_id>/{state.json, trace.jsonl, workspace/, nodes/, approval_package.md}
```

All I/O-bound runtime APIs are `async`. Python >= 3.11, pydantic v2. Imports:
`from agent_forge.runtime.types import ...`. Every module must be importable with
only the core deps (pydantic, pyyaml, jsonschema); `litellm` and `mcp` are optional
extras and must be imported lazily with a clear error message when missing.

## Layer 1 - `runtime/llm.py`

```python
class ModelsConfig(BaseModel)            # parsed models.yaml
def load_models_config(path: Path | None = None) -> ModelsConfig
    # search order: explicit path, $AGENT_FORGE_MODELS, ./models.yaml, packaged default

class LLMClient:                          # implements types.LLM
    def __init__(self, config: ModelsConfig, *, budget: Budget | None = None,
                 tracer: Tracer | None = None, provider: Provider | None = None)
    async def complete(self, role, messages, *, response_model=None, json_schema=None,
                       temperature=None, max_tokens=None, node_id="") -> LLMResponse

class Provider(Protocol):                 # one raw chat completion, no retries/parsing
    async def chat(self, *, model: str, messages: list[Message], params: dict) -> ProviderResult
class LiteLLMProvider(Provider)           # lazy `import litellm`; litellm.acompletion
class MockProvider(Provider)              # deterministic offline provider for tests/demos
```

`models.yaml` maps roles (`orchestrator`, `worker`, `verifier`, plus any custom role)
to `{model, temperature, max_tokens, api_base?, api_key_env?, fallbacks: [...], extra: {...}}`,
with named `profiles` (e.g. `anthropic`, `openai`, `gemini`, `local-ollama`, `openrouter`, `mock`)
selectable by `$AGENT_FORGE_PROFILE` or `default_profile`. Unknown role falls back to `worker`.

Behaviour: structured output via `response_model` (pydantic) or raw `json_schema`; request
native JSON-schema response_format where the model supports it and fall back to
prompt-injected schema; tolerant JSON extraction (code fences, surrounding prose); on
malformed/invalid JSON re-prompt with the validation error (default 2 repair retries);
transient-error retry with backoff; model fallbacks; `budget.check_cost()` before and
`budget.record_usage()` after each call; emit tracer events `llm.call` (role, model,
node_id, tokens, cost_usd, attempts, ok). Never log API keys.

`MockProvider(responder)`: `responder` is `Callable[[str model, list[Message], dict params], str | dict]`
or a list of scripted replies; dict replies are JSON-encoded. Reports small deterministic
token counts and a configurable cost per call so budget tests work offline.

## Layer 2 - `runtime/contracts.py`

```python
def load_contract(workflow_dir: Path) -> Contract          # contract.yaml, validated, clear errors
def load_workflow(workflow_dir: Path) -> WorkflowSpec       # workflow.yaml; validate ids, deps, no cycles
class Policy(BaseModel)                                     # global policy.yaml (see below)
def load_policy(path: Path | None = None) -> Policy
def validate_inputs(contract: Contract, inputs: dict) -> dict   # apply defaults, type-check, raise ContractError
def build_manifest(workflow_dir: Path, contract: Contract) -> dict[str, str]   # relpath -> sha256 of immutable files
def verify_manifest(workflow_dir: Path, manifest: dict[str, str]) -> list[Defect]  # code IMMUTABLE_MODIFIED / IMMUTABLE_DELETED
def is_action_forbidden(contract: Contract, policy: Policy, kind: str, target: str) -> str | None  # returns matching pattern
def discover_workflows(extra_dirs: list[Path] | None = None) -> dict[str, Path]  # packaged + ./workflows + $AGENT_FORGE_WORKFLOWS
def resolve_callable(ref: str, base_dir: Path) -> Callable   # "rel/file.py:func" or "pkg.mod:func"
class ContractError(ValueError)
```

`policy.yaml` (organisation-wide, overrides nothing in a contract but adds to it):
`forbidden_actions` (same `<kind>:<glob>` grammar), `network_allowlist` (host globs),
`max_file_bytes`, `max_cost_cap_usd` (hard ceiling on any contract's cost cap),
`require_approval_for` (tool globs), `redact_patterns` (regexes scrubbed from traces).

## Layer 3a - `runtime/harness.py`

```python
class Tool(BaseModel/dataclass): name, description, input_schema (JSON Schema), fn (async callable), writes: bool, network: bool
class Harness:                             # implements types.ToolHarness
    def __init__(self, *, workspace: Path, workflow_dir: Path, contract: Contract, policy: Policy,
                 gates: Gates, budget: Budget, tracer: Tracer, run_id: str = "",
                 manifest: dict[str, str] | None = None)
    def register(self, tool: Tool) -> None
    def tool_specs(self) -> list[dict]     # OpenAI-style function specs for allowed tools
    async def call_tool(self, name, args, *, node_id="", attempt=1) -> ToolResult
    def verify_integrity(self) -> list[Defect]   # immutable files unchanged vs manifest
    def resolve_path(self, rel: str, *, write: bool) -> Path  # raises PermissionError outside boundary
```

`call_tool` pipeline (every step traced as `tool.requested`, `gate.verdict`, `tool.result`):
1. tool exists and is allowed by contract (`allowed_tools`, `forbidden_actions` `tool:*`) and policy
2. args validate against `input_schema`
3. `budget.record_tool_call()` (BudgetExceeded -> ToolResult(ok=False) with defect `TOOL_BUDGET_EXCEEDED`)
4. PreToolUse gates -> on deny/repair return `ToolResult(ok=False, verdict=...)` WITHOUT executing
5. execute with timeout; exceptions -> OnError gates, `ToolResult(ok=False, error=...)` (never raise to the worker)
6. PostToolUse gates -> on deny/repair mark `ok=False` and attach verdict (output still included)

Built-in tools (narrow and typed, no shell): `read_file`, `write_file`, `list_dir`,
`search_corpus` (keyword search over a read-only corpus dir of .md/.txt files, returns
`[{id, title, path, excerpt}]`), `fetch_url` (HTTP GET, honours `network_allowlist`
and `network:*` forbids, size-capped; off unless allowed). Path rules: reads allowed in
workspace and read-only in workflow_dir; writes only inside workspace; symlink/`..`
escapes rejected after `resolve()`; immutable paths never writable.

## Layer 3b - `runtime/gates.py`

```python
class GateRunner:                          # implements types.Gates
    def __init__(self, contract: Contract, *, workflow_dir: Path, policy: Policy | None = None,
                 tracer: Tracer | None = None, extra_gates: dict[HookEvent, list[GateSpec]] | None = None)
    async def run(self, ctx: HookContext) -> GateVerdict     # runs all matching gates, GateVerdict.merge
BUILTIN_GATES: dict[str, Callable]         # name -> gate fn
def gate(name) -> decorator                # register a builtin
```

A python gate is `def/async def gate(ctx: HookContext, config: dict) -> GateVerdict | dict`.
Command gates follow the `GateSpec` docstring in types.py (JSON on stdin, verdict JSON
on stdout, exit 2 = deny, other non-zero or timeout or bad JSON = deny, fail closed).
A gate that raises is a deny with defect `GATE_ERROR` (fail closed). Every verdict is
traced as `gate.verdict` (event, gate, decision, defect codes, node_id, attempt).

Built-ins to ship: `required_outputs_exist`, `json_schema_valid` (output or file against a
schema), `forbid_paths`, `max_file_size`, `no_secrets` (regex scan for key-like strings),
`no_placeholder_text` (TODO/lorem/"as an AI"), `immutable_untouched` (manifest check),
`command_succeeds` (run a linter/test command inside the workspace; non-zero = repair
with stderr tail as the defect message).

## Layer 4 - `runtime/loop.py`

```python
async def run_bounded_loop(
    worker: Worker, *, node: NodeSpec, contract: Contract, inputs: dict[str, Any],
    llm: LLM, harness: ToolHarness, gates: Gates, store: RunStore, budget: Budget,
    tracer: Tracer | None = None, workflow_dir: Path | None = None,
    escalate_role: str | None = "orchestrator",
) -> LoopResult
```

generate -> evaluate -> checkpoint -> keep/discard, state externalised via `store`:
- per attempt: build `WorkerContext` (attempt n gets the previous attempt's `defects`
  and `previous_output`), call worker, serialise output (pydantic -> `model_dump(mode="json")`),
  run `harness.verify_integrity()` then PreStop gates with
  `HookContext(event=PRE_STOP, output=..., artifacts=node.artifacts, ...)`.
- ALLOW -> `store.checkpoint(...)`, `kept=True`, terminal **ACCEPTED**.
- REPAIR -> keep the attempt only if it has strictly fewer error defects than the best so
  far (checkpoint it), else `store.discard_changes()`; pass the specific defect list and
  previous output to the next attempt.
- DENY, integrity violation, `BudgetExceeded` -> terminal **BLOCKED** (reason says why).
- attempts > max_attempts (node override, else contract) -> terminal **EXHAUSTED**, returning
  the best kept output and its unresolved defects.
- stall detector: if the identical set of error defect codes repeats on two consecutive
  attempts, escalate once (re-run with `role=escalate_role` if set and different from the
  current role); if it repeats again, or no escalation is available -> **BLOCKED**
  with `reason="stalled:<codes>"`.
- worker exception -> OnError gates via `gates.run`, counted as a failed attempt with defect
  `WORKER_ERROR` (message = exception text) and retried within the same bounds.
- after every attempt persist `store.set_node(node.id, status=..., attempts=[...], ...)` so a
  crashed run resumes at the next attempt number rather than restarting (idempotent resume:
  an already-terminal node record returns its stored LoopResult without calling the worker).
- trace events: `loop.attempt.start`, `loop.attempt.end`, `loop.checkpoint`, `loop.discard`,
  `loop.escalate`, `loop.terminal`.

## Layer 5 - `runtime/graph.py`

```python
@dataclass
class GraphNode: id: str; fn: Callable[[dict[str, Any]], Awaitable[NodeOutcome]]; depends_on: list[str];
                 output_model: type[BaseModel] | None = None; version: str = "1"
@dataclass
class NodeOutcome: status: Literal["ok","failed","blocked","skipped"]; output: Any = None; detail: dict = {}
class Graph:  add(node), validate() (unknown deps, cycles -> GraphError), topological_layers()
class GraphRunner:
    def __init__(self, store: RunStore, tracer: Tracer | None = None, max_parallel: int = 8)
    async def run(self, graph: Graph, inputs: dict[str, Any], *, force: set[str] | None = None) -> GraphResult
    def stale_nodes(self, graph: Graph, inputs: dict[str, Any]) -> set[str]
@dataclass
class GraphResult: status: Literal["ok","failed","blocked"]; outcomes: dict[str, NodeOutcome]; executed: list[str]; reused: list[str]
```

- node `fn` receives `{"inputs": run_inputs, "<dep_id>": dep_output, ...}`.
- parallel fan-out/fan-in: all ready nodes run concurrently (`asyncio`, bounded by `max_parallel`).
- typed edges: a node's output is validated against `output_model` before it is handed
  downstream; validation failure = node `failed` with detail, downstream `skipped`.
- selective invalidation: each node's `input_hash = stable_hash({version, run inputs it sees,
  dep output hashes})`; a node whose stored record has status ok and the same `input_hash`
  is reused (not re-run) and its persisted output loaded from `store.load_node_output`.
  Changing one upstream input re-runs only that node and its transitive dependents; an
  upstream re-run that produces an identical output (same output hash) does NOT invalidate
  downstream (early cutoff).
- failure isolation: a failed/blocked node skips only its transitive dependents; independent
  branches still complete. Overall status: blocked if any blocked, else failed if any failed.
- crash-resume: persist each node via `store.set_node(id, status, input_hash, output_hash, ...)`
  and `store.save_node_output` as soon as it finishes.
- trace events: `graph.start`, `node.start`, `node.reused`, `node.end`, `node.skipped`, `graph.end`.

## Layer 6 - `runtime/audit.py`

```python
def summarize_trace(events: list[dict]) -> TraceSummary      # tokens, cost, tool calls, gate verdict counts, per-node
def build_approval_package(store: RunStore, *, contract: Contract, workflow: WorkflowSpec | None,
                           result: dict, manifest: dict[str, str] | None = None) -> Path
def decision_blockers(store: RunStore, decision: Literal["approved","rejected"]) -> list[dict]
def record_decision(store: RunStore, decision: Literal["approved","rejected"], reviewer: str, note: str = "",
                    overrides: list[str] | None = None) -> dict
def redact(obj: Any, patterns: list[str]) -> Any
```

`approval_package.md` contains: run id/status/timestamps, contract name+version and
definition of done, final artifact(s) inline, claims with traceable citations (claim ->
quote -> source), git diff/stat of the workspace between first and last checkpoint, table of
every gate with its final verdict, unresolved defects and caveats, cost/token/tool totals vs
budgets, trace integrity result (`verify_trace`), immutable-file manifest hashes, and an
explicit decision block (how to approve/reject via CLI). `record_decision` writes
`decision.json`, updates state (`status` APPROVED/REJECTED) and emits `approval.decision`.

## Team harness - `runtime/team.py`

Delegation briefs, review nodes and checkpoints sit on top of layers 4 to 6; the graph layer is
unchanged. A review node is a bounded node whose accepted output may carry blocking findings: the
node then reports `blocked` to the graph (nothing downstream runs), and the engine re-opens the
reviewed nodes with the findings as defects (`reopen_for_rework`) and runs the graph again, at most
`max_review_rounds` times. The loop marks such a round with `rework` in the node record: the output
the reviewer objected to no longer counts as the best attempt, and the findings are handed to every
gate of the round. A checkpoint is a guard in front of every dependent node: it checks that
`state.checkpoints[node]` holds an approval for the node's current `output_hash`. Trace events:
`node.brief`, `review.independence`, `review.verdict`, `review.rework`, `review.unresolved`,
`checkpoint.waiting`, `checkpoint.decision`. See [TEAM.md](TEAM.md).

## Trace event vocabulary (trace.jsonl)

`run.start`, `contract.loaded`, `llm.call`, `tool.requested`, `tool.result`, `gate.verdict`,
`loop.*`, `node.*`, `graph.*`, `approval.requested`, `approval.decision`, `run.end`.
Common fields where applicable: `node_id`, `attempt`, `cost_usd`, `decision`.

## Run statuses (state.json `status`)

`RUNNING`, `ACCEPTED`, `BLOCKED`, `EXHAUSTED`, `FAILED`, `AWAITING_APPROVAL`, `APPROVED`, `REJECTED`.

## Implementation notes (where the code refines this contract)

- Node records in `state.json` are shared by two layers: the graph writes `graph_status`,
  `input_hash`, `output_hash`, `graph_detail`, `finished_at`; the loop writes `status`/`loop_state`,
  `attempts`, `defects`, `reason`, `role`, `escalated`, `loop_input_hash`.
- In multi-node workflows the engine scopes each node's git checkpoint/discard to the paths it
  declares under `artifacts`, so parallel branches cannot commit or wipe each other's files.
  If any bounded node declares no artifacts the engine serialises bounded nodes instead.
- `NodeSpec.input_keys` narrows which run inputs a node reads (and is hashed on).
- A workflow pack may ship `mock.py:responder`; the engine installs it as the provider for
  `mock/` models only (`LLMClient(mock_provider=...)`). A role routed to a real model always
  calls that model; `run.offline` lists the offline and the real roles.
- `contract.yaml` and `workflow.yaml` reject unknown keys (typos cannot silently drop a boundary).

## Hardening after the independent reviews (docs/reviews/)

What the code guarantees beyond the contract above. Each item has a regression test in
`tests/unit/test_review_fixes.py`.

**What ACCEPTED means.** Every node passed its PreStop gates and, at run level, every
`required_outputs` file exists and is non-empty (`run.final_check`). A `script` node gets one
attempt: worker, integrity check, PreStop gates; `repair` -> node FAILED, `deny` -> BLOCKED.
`GateRunner.run` denies a PreStop for which no gate matches the node (`NO_PRESTOP_GATE`)
unless `contract.allow_ungated_nodes`. A gate verdict needs an explicit `decision`; `{}` and
`sys.exit()` in a gate are `GATE_ERROR` denies.

**Deliverable paths hold only accepted artifacts.** When a node ends BLOCKED / EXHAUSTED /
FAILED, raises, or is cut off by the run timeout, the engine moves its declared artifacts
(for the final node also the contract's required outputs) to `workspace/rejected/<node>/`,
commits that, and emits `node.artifacts_rejected`. The run ends with one whole-workspace
commit; `state.workspace_head` records it.

**Loop record key and rounds.** `loop_input_hash = hash(node inputs + version)` where
`version = hash(manifest + contract)`. A changed pack, changed inputs or `--force` make the
record stale: the loop starts a new *round* (nothing carried over). `resume` with
`retry_blocked` opens a new round for BLOCKED/EXHAUSTED nodes (last defects and output are the
work order; stall detection and escalation start over). In both cases `attempts` in the node
record is cumulative, `round_start` marks where the current round begins, attempt numbers and
`attempts/<node>/<n>.json` continue and are never overwritten. `WorkerContext.attempt` is that
cumulative number.

**Resume.**
- state.json `config` stores `corpus_dir`, `policy_path`, `models_path`, `profile`,
  `tool_budget`; a resume defaults to them, an explicit value overrides (`run.config_override`).
- A manifest that differs from the stored one refuses the resume (`EngineError`,
  `run.manifest_changed accepted=false`) unless `accept_pack_change=True`.
- `retry_count` counts resumes that granted fresh attempts; at `contract.max_resumes`
  (default 3, override `max_resumes=`) the resume is refused (`run.retry_refused`).
- `Budget` is restored whole: cost AND tool calls are cumulative per run. `tool_budget=` raises
  the limit and is remembered. The budget snapshot is persisted with every attempt.
- Decided runs (APPROVED/REJECTED) are refused by the engine itself.
- `run_workflow` without `resume=True` refuses an existing `run_id`; an unknown `force` node is
  refused before a run directory exists.
- An `Exception` escaping the engine marks the run FAILED (`run.error`); a `BaseException`
  (Ctrl-C, cancellation, kill) leaves it RUNNING and resumable. `sys.exit()` in a worker is
  converted to a worker error (a failed attempt).

**Trace anchor.** `RunStore.save_state` stamps `trace_anchor = {events, head}` (count and hash
of the last trace line). `verify_trace(path, anchor)` / `RunStore.verify_trace()` fail when the
trace does not reach that event with that hash (tail truncated or rewritten). The engine stamps
after `run.end`, `record_decision` after `approval.decision`.

**Human decisions.** `audit.decision_blockers(store, decision)` lists why a decision should
not be recorded: `NOT_AWAITING_APPROVAL`, `ALREADY_DECIDED`, `NO_PACKAGE`, `TRACE_INVALID`,
`PACKAGE_MODIFIED`, `WORKSPACE_DIRTY`, `WORKSPACE_MOVED`, each marked overridable or not. The
CLI refuses while any is present; `--override` waives the overridable ones and
`record_decision(..., overrides=[...])` stores them. History is kept in `decision.json`.

**Harness.** `Harness.register_artifact_owners({node: [paths]})` + `Harness.for_node(id)`
(a `NodeHarness` view the engine hands to each worker): a writing tool call on a path that is
another node's declared artifact is refused with `ARTIFACT_NOT_OWNED`. A write that a
PostToolUse gate refuses is undone (`tool.write_reverted`). Forbid patterns and the
`forbid_paths` gate match case-insensitively. Text/size gates skip dangling symlinks.

**Pack code loading.** `resolve_callable` keys a file module on its content hash plus a
stat fingerprint of the pack's `*.py` files and compiles the source itself (no bytecode
cache), so a long-lived process never runs stale code for a file whose new hash the manifest
already pins. Modules a pack imports by plain name (`import common`) are the pack's concern.

**MCP.** `resume_run` passes `retry_blocked=False` and only resumes packs the server exposes:
fresh attempts and approval are human CLI actions. `get_artifact` returns `run_status` and
`verified`. A crash in pack code (even `sys.exit`) is a FAILED verdict, not a dead server.

Additional trace events: `run.manifest_changed`, `run.retry`, `run.retry_refused`,
`run.config_override`, `run.policy_changed`, `run.final_check`, `run.error`, `loop.new_round`,
`script.terminal`, `script.reused`, `node.artifacts_rejected`, `tool.write_reverted`.
Node status values in summaries additionally include `INTERRUPTED` (cut off by the timeout).
