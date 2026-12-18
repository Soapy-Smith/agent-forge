# agent-forge

A model-agnostic, file-system-backed agent runtime. You own the harness, the loops, the
graph and the gates; the model is a swappable part.

The thesis: **reliability does not live inside the model, it lives in the deterministic
scaffolding around it.** A model may propose an action or declare itself done. Code decides
whether that is true.

```
Prompts -> Runtime -> Loops -> Graphs -> Gates -> Owned product
```

## Install

```bash
uv tool install ".[all]"        # or: pipx install ".[all]"   /   pip install -e ".[all,dev]"
docker build -t agent-forge .   # container alternative
```

Extras: `llm` (LiteLLM, for real providers), `mcp` (MCP server), `all`, `dev`. The core
runs with neither.

## 60-second quickstart (offline, no API key)

The default model profile is `mock`: a deterministic stand-in shipped with the workflow
pack, so everything below runs with no network and no cost.

```bash
agent-forge workflows
agent-forge run verified_brief --input question="What was Northwind Robotics revenue in FY2025?"
agent-forge list
agent-forge inspect <run_id> --trace
agent-forge verify-trace <run_id>
```

The run prints per-node attempts and verdicts and leaves `brief.md` and `evidence.json` under
`runs/<run_id>/workspace/` and `approval_package.md` under `runs/<run_id>/`. `agent-forge list`
prints run ids in full (most recently updated first). The bundled corpus is fictional sample data.

### Switch to a real model

```bash
export ANTHROPIC_API_KEY=...            # or OPENAI_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY
export AGENT_FORGE_PROFILE=anthropic    # openai | gemini | openrouter | local-ollama | mixed
agent-forge models                      # shows routing and whether each key is set (never the key)
```

`models.yaml` maps roles (`orchestrator`, `worker`, `verifier`, or your own) to models per
profile. `api_key_env` is the *name* of an environment variable; a value that is not a
variable name is rejected without being echoed. `mixed` routes planning to a frontier model, worker loops to a cheap one and
verification to a different vendor. Override one role with `AGENT_FORGE_MODEL_<ROLE>`.
Model line-ups change often; edit the identifiers, no code changes. A pack's offline `mock.py`
responder only ever answers for roles routed to `mock/...` models: a role routed to a real model
always calls that model, and the trace's `run.offline` event lists which roles were offline.

### Or use it with an assistant instead of an API (host mode)

No key at all: the assistant you are talking to is the model, and agent-forge still enforces the
contract, budgets and gates.

```bash
agent-forge-mcp --host-mode                              # as an MCP server for Claude Code / Desktop / Cursor
agent-forge run verified_brief --host -i question="..."  # or from a shell: pauses with model requests
agent-forge answer <run_id> <request_id> answer.json     # submit an answer; the run continues through the gates
```

A run pauses with status `AWAITING_MODEL` (exit code 5) and hands over the exact prompt and reply
schema; a rejected answer comes back as a repair request with the gate's defect list. Attempts are
still counted by the runtime. See [docs/HOST_MODE.md](docs/HOST_MODE.md).

## Memory and decision records

Every run keeps a decision record (what was confirmed, rejected or left unverified, attempt by
attempt), and a repair attempt is told what earlier attempts already lost. Across runs, a pack can
remember lessons, but only as proposals: they are committed when the run is accepted or approved,
and dropped when it is not. Each entry carries the run it came from, an expiry date, and the
conditions under which it still applies. `agent-forge memory list|show|retire|prune` inspects the
store; `--no-memory` switches it off. See [docs/MEMORY.md](docs/MEMORY.md).

## Team harness

A node can carry a delegation brief (objective, deliverable, what finished means, what is out of
scope). A `kind: review` node inspects other nodes' accepted output with nothing else in its context
and under a different model role; a blocking finding sends the work back into the author's repair
loop, bounded by `max_review_rounds`. A reviewer can only stop work, never accept it, and its own
output is gated first so an invented objection goes nowhere. `checkpoint: true` pauses the run until
a human approves a node's output (`agent-forge checkpoint <run> --reviewer NAME`), bound to that
exact output. See [docs/TEAM.md](docs/TEAM.md).

## Code changes

The `code_change` pack turns a task and a repository into a tested patch. The model only proposes
file contents: it has no tool that runs anything and never sees a way to change the check command.
The gate applies the change to a throwaway copy, refuses edits to existing tests and build
configuration, and runs the repository's own tests in a sandbox (scrubbed environment, resource
limits, no network where the machine allows it). A reviewer that sees only the task and the patch
can send it back. Your repository is never modified: the result is `change.patch` and a report, and
the run always ends waiting for your approval. See
[the pack README](src/agent_forge/workflows/code_change/README.md).

```bash
agent-forge run code_change -i task="..." -i repo=/path/to/repo      # add --host to be the model yourself
agent-forge eval code_change                                         # 12 labelled cases
```

## Learning loop

Runs feed back in three ways, none of which changes a pack. Memory entries are measured: a run
reports whether a recalled lesson made a difference, and lessons that never help are retired.
`agent-forge replay <run>` feeds a past host-mode run's recorded answers to today's gates and says
whether any decision is now stricter or looser, which turns real runs into a regression suite for
gate changes. `agent-forge learn` reports first-attempt pass rates and the defects behind repairs.
See [docs/LEARNING.md](docs/LEARNING.md).

## Factory layer

`agent-forge factory` runs a queue of jobs through the packs unattended. Before a line starts, each
pack's eval suite must still catch its known bad cases (the canary). The line stops itself after
too many failures or at its cost cap and waits for a person. It never approves, never retries on its
own, and lists everything that needs a human in an inbox. See [docs/FACTORY.md](docs/FACTORY.md).

## Project layer

`agent-forge project` manages a whole project. A goal and its requirements become a plan that a gate
checks (every requirement served, every task traced and checkable) and a person approves. The plan
runs milestone by milestone as gated tasks: cited briefs, tested code changes, and documents checked
against acceptance criteria. Status is computed from run records, so "done" only ever means the
gates passed and the required people signed. When a requirement changes, exactly the affected work
is run again and the sign-offs that covered it are withdrawn. See [docs/PROJECT.md](docs/PROJECT.md).

### A team of separate agents, and research

In host mode, `--separate-agents` makes each role's answer come from a different named agent: the
manager hands out work orders written by the runtime and answers for no role
([docs/TEAM.md](docs/TEAM.md)). The `research` pack is the team's R&D worker: findings from outside
sources, each with its page, dates and a short quote, opened again by a second agent before they are
passed on ([docs/RESEARCH.md](docs/RESEARCH.md)).

A document can be put before a **round table** of up to three critics with different lenses: their
objections must quote the text, they can send it back a capped number of times, and what is left
goes to the owner. The `ideas` pack lets R&D **propose new ideas** for a project; a challenger
argues against each, and only the owner adopts one (`agent-forge project adopt`). What a good idea
is gets decided first: a separate step sets weights for impact, evidence, feasibility, novelty and
testability from the project's goal before any idea exists (or the owner gives them), the challenger
scores each idea against a written rubric, and code computes the weighted score and applies a bar.

### Bundled packs

| Pack | What it produces | Decided by |
| --- | --- | --- |
| `verified_brief` | A brief in which every statement is tied to a verbatim quote of your documents | Code (quotes, figures), a clean-context reviewer |
| `deliverable` | A document written against acceptance criteria, optionally read by a round table of critics | Code (form criteria), a reviewer (judged criteria), capped rounds |
| `code_change` | A patch that passes the repository's tests in a sandbox | The tests, a reviewer, and your approval |
| `research` | Findings from outside sources with page, dates and a short quote | Code (form), a second agent that re-opens every source |
| `ideas` | Ranked R&D proposals, each with the strongest objection to it | Code (complete, traced, testable, not already planned; weighted score), a challenger, then the owner |
| `project_plan` | A plan: milestones and tasks traced to requirements | The plan gate, then your approval |
| `hello_gate` | A one-node smoke test | A single gate |

Each pack ships an evaluation suite of scripted faults (`agent-forge eval <pack>`): good work must be
accepted and each kind of bad work stopped. The gates of every pack prove form and grounding. None
proves that content is true or that an idea is good; each pack's README says what it cannot check.

### Use your own documents

```bash
agent-forge run verified_brief --source report.pdf --source notes.docx -i question="..."
agent-forge ingest ./documents --out ./corpus      # or convert once and reuse with --corpus-dir
```

`ingest` turns PDF, DOCX, HTML, Markdown and text into a corpus: it removes page headers and
footers, joins wrapped lines so sentences stay whole, and warns about pages with no text layer
(scans), because text that was never extracted cannot be searched or quoted. Workers then search
the corpus by passage (`search_passages`, `read_passage`, `corpus_outline`), not by whole
document, and every run records which documents and how many passages reached the model. The
approval package shows that coverage, including documents that were never retrieved.

### Measure it

```bash
agent-forge eval verified_brief                       # the pack's suite, under the active profile
agent-forge eval verified_brief --profile anthropic --baseline eval_reports/<earlier>/report.json
```

`eval` runs a fixed set of cases end to end and reports how many ended the way they should,
false accepts (bad work let through), false rejects (good work blocked), repairs that
recovered, and cost, tokens and tool calls per correctly accepted result. Cases that script a
misbehaving model run under the mock profile only; the others measure the real model. Exit
code 6 means a case ended the wrong way or the suite regressed against the baseline. A suite is
a `suite.yaml` (see `workflows/verified_brief/eval_suite/`); run it whenever the model, a tool,
a gate or the graph changes.

## The layers and what each guarantees

| Layer | Module | Guarantee |
|---|---|---|
| 1 Model adapter | `runtime/llm.py` | One interface for every provider. Structured output validated against a schema; malformed JSON is re-prompted with the exact error; transient errors back off, then fall back; every call is costed against the run budget. |
| 2 Contracts | `runtime/contracts.py` | `contract.yaml` declares inputs, required outputs, forbidden actions, budgets and gates. Contract, evals and workers are hashed into a manifest; any change during a run blocks it, and `resume` refuses a pack that changed since the run started (unless `--accept-pack-change`, which evaluates every node again). Forbid patterns match case-insensitively. |
| 3 Harness | `runtime/harness.py` | Workers get narrow typed tools, never a shell. Writes only inside the run workspace; `..`, absolute and symlink escapes are refused; network is off unless allow-listed. A node cannot overwrite another node's declared artifacts (`ARTIFACT_NOT_OWNED`); a write that a `PostToolUse` gate refuses is undone. |
| 3 Gates | `runtime/gates.py` | `PreToolUse`, `PostToolUse`, `PreStop`, `OnError` hooks return `allow` / `deny` / `repair` with machine-readable defects. Gates fail closed: an exception, `sys.exit()`, timeout, a verdict without an explicit `decision`, or a node that no `PreStop` gate matches is a deny. |
| 4 Bounded loop | `runtime/loop.py` | generate, evaluate, checkpoint, keep or discard. Each retry receives the specific defect list and the previous output. Ends only in `ACCEPTED`, `BLOCKED` or `EXHAUSTED`; a repeated defect set escalates once, then halts. Attempts are numbered cumulatively over the run and never overwritten; spend is persisted with every attempt. |
| 5 Graph | `runtime/graph.py` | Async DAG with typed edges, parallel fan-out and fan-in, failure isolation, and selective invalidation with early cutoff: only stale nodes re-run. |
| 6 Audit | `runtime/audit.py`, `runtime/state.py` | Append-only, hash-chained `trace.jsonl`, anchored in `state.json` (event count + head hash) so a cut-off tail is detected as well as an edit; `approval_package.md` with the artifact, claim-to-source table, diffs, gate verdicts, unresolved defects and cost. |
| 7 Distribution | `cli.py`, `mcp_server.py` | The same verified workflows as a CLI and as MCP tools. |

`engine.py` wires them: `await run_workflow("verified_brief", {"question": "..."})`.

## Anatomy of a run

```
runs/<run_id>/
  state.json             status, inputs, budget, manifest, run configuration, trace anchor,
                         per-node records (every attempt, defects, hashes)
  trace.jsonl            every contract load, model call, tool request, gate verdict, checkpoint
  workspace/             the only place workers can write; a git repo with one commit per kept
                         attempt and a final commit when the run ends
  workspace/rejected/<node>/   artifacts of a node that did not pass (see below)
  nodes/<node>.json      typed edge payloads handed downstream
  attempts/<node>/<n>.json   the output of every attempt that produced one, kept or discarded;
                         numbered cumulatively over the run, never overwritten
  approval_package.md / .json, decision.json
```

Nothing about a run lives only in a prompt. Kill the process and `agent-forge resume <run_id>`
reuses finished nodes and continues an interrupted loop at its next attempt.

What `ACCEPTED` means: every node passed its `PreStop` gates (script nodes included: they get
one attempt and no repair), **and** every `required_outputs` file exists and is non-empty in
the workspace. A deliverable path only ever holds an accepted artifact: when a node ends
`BLOCKED`/`EXHAUSTED`/`FAILED` or is cut off by the timeout, its artifacts are moved to
`workspace/rejected/<node>/`.

**Resume rules.**
- A resume uses the corpus, policy file, models file and profile the run started with; passing
  one again overrides it (traced as `run.config_override`).
- `BLOCKED`/`EXHAUSTED` nodes get a fresh round of `max_attempts`, at most `max_resumes` times
  per run (contract field, default 3; `--max-resumes N` raises it for one run). After that,
  start a new run. `--no-retry-blocked` only continues interrupted work.
- Budgets are per run, not per invocation: cost and tool calls are cumulative across resumes.
  `--tool-budget N` raises the tool budget explicitly. `timeout_s` applies to each invocation
  and is cooperative (it cannot interrupt a worker blocked in synchronous code).
- If the pack changed since the run started, resume is refused; `--accept-pack-change`
  evaluates every node again under the changed pack.
- `--force NODE` runs that node's worker and gates again even though it passed.

Run statuses: `RUNNING`, `ACCEPTED`, `AWAITING_APPROVAL`, `AWAITING_CHECKPOINT`, `AWAITING_MODEL`, `APPROVED`, `REJECTED`,
`BLOCKED`, `EXHAUSTED`, `FAILED`. CLI exit codes: 0 accepted or awaiting approval, 5 waiting for the host model, 6 an `eval` case ended the wrong way, 7 waiting at a checkpoint, 8 a factory line stopped itself,
2 blocked, 3 exhausted, 4 failed, 1 usage or configuration error (including a refused resume
or approval), 130 interrupted with Ctrl-C (the run stays `RUNNING` and can be resumed). A
worker that calls `sys.exit()` is a failed attempt, never exit code 0.

## Writing a workflow pack

A pack is a directory: the sellable, distributable unit. `agent-forge init my_pack`
scaffolds one that validates and runs under the mock profile.

```
my_pack/
  contract.yaml     boundaries and definition of done
  workflow.yaml     nodes and dependencies
  workers/*.py      async def run(ctx: WorkerContext) -> BaseModel | dict
  evals/*.py        deterministic gates (immutable during a run)
  mock.py           optional: responder(model, messages, params) for offline runs
  corpus/           optional read-only material, exposed as corpus:<path>
```

Packs are discovered from the installed package, `./workflows/`, and each directory in
`$AGENT_FORGE_WORKFLOWS`; or pass a path to `run`.

**contract.yaml** fields: `name`, `version`, `description`, `inputs`, `required_outputs`,
`forbidden_actions` (`<kind>:<glob>` with kinds `tool`, `write`, `read`, `network`),
`allowed_tools`, `max_attempts`, `tool_budget`, `cost_cap_usd`, `timeout_s`,
`immutable_paths`, `gates` (per hook event), `definition_of_done`, `approval`, `max_resumes`,
`allow_ungated_nodes`. Unknown keys are rejected, in `workflow.yaml` too. See `src/agent_forge/workflows/verified_brief/contract.yaml` for a full example.

**workflow.yaml** nodes: `id`, `worker`, `depends_on`, `kind` (`bounded`: repair loop;
`script`: one attempt, same `PreStop` gates, no repair), `role`, `output_schema`,
`max_attempts`, `artifacts`, `input_keys`. Declare `artifacts` for every node that writes
files: the engine scopes each node's checkpoint and discard to them so parallel branches stay
isolated, and only the declaring node may write them (`agent-forge validate` warns if you do
not). `validate` also fails when a `PreStop`/`OnError` matcher matches no node or a node has
no `PreStop` gate (the runtime would deny it; `allow_ungated_nodes: true` opts out), and
warns when only built-in gates judge a bounded node.

**Worker**: reads `ctx.inputs` (run inputs under `"inputs"`, upstream outputs by node id),
calls `ctx.llm.complete(role=ctx.role, messages=..., response_model=Model)` and
`ctx.harness.call_tool(name, args)`. On a retry, `ctx.defects` and `ctx.previous_output`
hold the work order. `ctx.attempt` counts attempts over the whole run (it keeps counting
across resumes), so do not test for `ctx.attempt == 1`; test for `ctx.defects`.

**Gate** (python): `def gate(ctx: HookContext, config: dict) -> GateVerdict` (or a dict with
an explicit `decision`; a dict without one is a gate error, i.e. a deny). A gate may
also be a command: it receives the hook context as JSON on stdin and prints a verdict;
exit 0 uses the verdict (empty output allows), exit 2 denies, anything else denies.
A defect is a work order: `{code, location, message, remediation_action, severity}`.
`agent-forge gates` lists the built-ins (`required_outputs_exist`, `json_schema_valid`,
`forbid_paths`, `max_file_size`, `no_secrets`, `no_placeholder_text`,
`immutable_untouched`, `command_succeeds`).

**policy.yaml** adds organisation-wide limits on top of every contract: forbidden actions,
network allow-list (empty means no network), file and cost ceilings, tools that always
need approval, and redaction patterns for the trace.

### The bundled pack: verified_brief

`discover` (supporting evidence) and `challenge` (counter-evidence) run in parallel and
each emit an `EvidencePacket`; `synthesize` merges them into a `DraftArtifact`.

The model never writes the brief's prose. Evidence claims must be extractive: a claim may
shorten its quote but may not add a word, a figure or a negation, and the quote must be whole
sentences found verbatim in the corpus file. The synthesize model only picks a title and
which claims to use; the body and caveats are rendered by code, and the gate renders them
again and compares. Counter-evidence and conflicting figures are surfaced in a dedicated
section. When the corpus has no evidence the brief says so.

**What the gate cannot prove.** Shortening a quote can change its meaning by omission, and
the check that the challenge branch reported all counter-evidence is a heuristic over what
retrieval found. Those are the reviewer's job: the approval package prints each claim next
to its quote and source. Set `approval.required: true` wherever an omitted qualifier would
matter. Full detail, defect codes and limits are in the pack's own README.

Point the pack at your own material with `--corpus-dir`. To move to another domain (code
audit, competitive intelligence), keep the runtime and swap the contract, evals and workers.
The same eval runs standalone in CI: `python evals/verify_claims.py runs/<id>/workspace`.

Both independent reviews, with every finding and its resolution, are in `docs/reviews/`.

## CLI

`run`, `resume`, `list`, `workflows`, `inspect`, `approve`, `checkpoint`, `verify-trace`, `validate`,
`models`, `gates`, `init`, `ingest`, `eval`, `replay`, `learn`, `memory`, `version`; for host mode
`pending`, `handoff`, `answer`; `factory init|add|run|status|inbox|restart|retry`; and
`project init|plan|run|status|signoff|change|proposals|adopt|decline`. Every command has `--help`. Useful `run` options:
`--input key=value`, `--inputs-file`, `--profile`, `--corpus-dir`, `--source FILE`, `--host`,
`--separate-agents`, `--manager NAME`, `--force NODE`, `--approve-tool NAME`, `--tool-budget N`, `--json`. `resume` adds `--no-retry-blocked`,
`--accept-pack-change` and `--max-resumes N`. `AGENT_FORGE_RUNS` sets the runs directory.
`verify-trace` checks the hash chain and the anchor in `state.json`.

## MCP server

`agent-forge-mcp` (stdio by default; `--transport http --port 8765` for HTTP) exposes one
tool per discovered workflow (`run_verified_brief`, with its input schema generated from
the contract) plus `list_workflows`, `describe_workflow`, `run_workflow`, `get_run`,
`list_runs`, `get_artifact`, `get_approval_package`, `resume_run`, `verify_trace`.
A run that is not accepted returns its status and defects rather than an error, so the
calling agent sees the verdict. `get_artifact` marks each file `verified` (true only for a run
that passed, outside `rejected/`, unchanged since the run ended).

Two things are deliberately not available to the calling model: approval, and fresh attempts.
`resume_run` only continues an interrupted run (and only for packs the server exposes, never
with a changed pack); nodes that ended `BLOCKED`/`EXHAUSTED` keep that verdict. Granting them
another round is a human action: `agent-forge resume <run_id>`. Otherwise a model could loop a
gate until it passes.

Claude Code:

```bash
claude mcp add agent-forge -- agent-forge-mcp --runs-root /abs/path/runs
```

Claude Desktop (`claude_desktop_config.json`) and Cursor (`.cursor/mcp.json`):

```json
{ "mcpServers": { "agent-forge": { "command": "agent-forge-mcp", "args": ["--runs-root", "/abs/path/runs"] } } }
```

Client configuration formats change; check your client's current MCP documentation.

## Human approval

Set `approval.required: true` in a contract and accepted runs stop at `AWAITING_APPROVAL`.
Review `approval_package.md`, then:

```bash
agent-forge approve <run_id> --reviewer dana
agent-forge approve <run_id> --reviewer dana --reject --note "revenue figure unreconciled"
```

`approve` records a decision only for a run that is `AWAITING_APPROVAL`, and only while the
audit trace verifies, `approval_package.md` is unmodified and the workspace is exactly what
the run ended with (no file changed after the gates passed). `--override` waives the waivable
checks - deciding on an `ACCEPTED` run, replacing an earlier decision, an edited package, a
changed workspace - and the waived checks are stored with the decision; a broken trace and a
run that never passed its gates cannot be overridden. Earlier decisions stay in
`decision.json` under `history`. The decision records the hash of the package the reviewer saw
and the workspace commit.
Tools named in `approval.high_consequence_tools` or matched by `policy.require_approval_for`
are held, not executed, until passed with `--approve-tool`.

## Security model and its limits

What is enforced: path sandboxing for every tool call, per-node artifact ownership, no shell
tool, network off by default, deterministic gates that fail closed, immutability of the
contract and evals (within a run and across resumes), per-run budgets and retry limits, and a
tamper-evident trace.

What is not: workers and python gates are trusted code running in-process. A malicious
pack can do anything Python can; the manifest check will detect and block tampering with
the pack after the fact, but it is not an OS sandbox. Run packs you did not write inside
the Docker image with only `runs/` mounted writable. `fetch_url` has a small DNS-rebinding
window between check and connect. The trace hash chain detects edits, and the anchor in `state.json` detects a
removed tail; neither prevents someone with disk access from rewriting `trace.jsonl` and
`state.json` together (events written after the last state write, at most a crash's worth,
are chain-checked but not anchored).

## Tests

```bash
pytest -q                          # unit tests per layer + offline regression suite
python tests/regression_suite.py   # regression only
```

The regression suite covers normal execution, missing evidence, contradictory sources,
hallucinated quotes (repaired, and stopped when never repaired), malformed JSON, tool
failure, tampering with evals, cost and tool budgets, crash-resume idempotency, selective
invalidation and the approval flow. The MCP round trip (a real stdio session) is in
`tests/unit/test_mcp_server.py`; `tests/unit/test_review_fixes.py` holds one regression test
per finding of the independent reviews in `docs/reviews/`.

Every bundled pack also has its own unit tests and an evaluation suite of scripted faults, run by
the test suite (`tests/unit/test_project.py::test_bundled_suites` and the per-pack test files).

**Review status.** The independent reviews in `docs/reviews/` cover the runtime up to the
evidence and evaluation work. The team harness, code changes, learning loop, factory, project
layer, separate agents, research, round table and ideas were tested by their author (unit tests,
fault suites, live host-mode runs) and have not had an independent review.

Design reference: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
