# Independent review A: cli.py, mcp_server.py, engine.py, README.md

The security boundary of the MCP server held up under a real stdio session, but I found 2 critical and 8 major defects, mostly in the engine's resume, status and audit paths. No project file was edited; all scratch is under `/tmp/review_a/`.

Reviewed versions (unchanged at the end of the review):
- `cli.py` sha256 `0ebbe135…`
- `mcp_server.py` sha256 `e9dcf80f…`
- `engine.py` sha256 `240584a6…`
- `README.md` sha256 `618b9e97…`

The tree changed while I worked: `src/agent_forge/workflows/hello_gate/` and `docs/WORKFLOW_AUTHORING.md` appeared at 09:56, written by someone else. My test runs left only `__pycache__` and `.pytest_cache` by-products in the project.

Baseline: `pytest -q` gave 376 passed; `python tests/regression_suite.py` gave 13 passed.

## Findings verified by running

### Critical

**C1. Resume after a pack change keeps old gate verdicts under the new manifest** — `engine.py:165-176`, `runtime/loop.py:187-199`
- **What is wrong:** on resume the engine only emits `run.manifest_changed`, then stores the new manifest. The graph marks nodes stale, but `run_bounded_loop` sees a terminal record with the same `loop_input_hash` (which excludes the manifest) and returns `loop.reused`.
- **Repro:** copy the pack to `/tmp/review_a/packs/vb`, run with `--run-id manif1` (ACCEPTED), replace `evals/verify_claims.py:gate` with one that always denies, then `agent-forge resume manif1`.
- **Observed:** ACCEPTED, exit 0; trace shows `loop.reused` for all three nodes. `approval_package.md` lists the new gate's sha (`c57c9943…`). A fresh run of the same pack gives `BLOCKED (denied:verify_evidence: new gate says no)`.
- **Fix:** include the manifest in the loop key, and refuse a changed manifest unless explicitly accepted:
  ```python
  # loop.py
  input_hash = stable_hash({"inputs": inputs, "version": version})  # pass version from engine
  # engine.py, on resume
  if stored and stored != manifest and not allow_manifest_change:
      raise EngineError("workflow pack changed since this run started: ...; start a new run or pass --accept-pack-change")
  ```

**C2. A final node of `kind: script` is ACCEPTED with no PreStop gate and a missing required output** — `engine.py:227-243, 305-310`
- **Repro:** scaffold pack, set `kind: script`, worker returns without writing. `agent-forge validate packs/scriptok` says `valid`; `agent-forge run packs/scriptok -i topic=x`.
- **Observed:** `run so1 ACCEPTED`, `output note: …/note.md (missing)`, exit 0. Over MCP this would be `ok: true` with "Every gate passed".
- **Fix:** run the contract's PreStop gates once at run level before mapping to ACCEPTED (at minimum `required_outputs_exist`), and make `validate` error when the final node is a script node while required outputs or PreStop gates are declared.

### Major

**M1. `--force NODE` does nothing for bounded nodes** — `engine.py:128`, `cli.py:452,492`, `loop.py:193`
- **Repro:** `agent-forge resume <accepted run> --force discover`.
- **Observed:** trace shows `node.start discover`, `loop.reused discover`, `node.end`; no `loop.attempt.start`. The summary shows only the other two nodes as reused, implying discover re-ran.
- **Fix:** for forced nodes, drop the loop keys before running (`for k in LOOP_KEYS: rec.pop(k)` in `_reset_unfinished(store, also=force)`).

**M2. A worker raising `SystemExit` gives CLI exit 0 and kills the MCP server** — `graph.py:480`, `engine.py:280-286`, `cli.py:114`, `mcp_server.py:333`
- **Repro (CLI):** worker with `sys.exit(0)`; `agent-forge run packs/sysexit -i topic=x --run-id sysexit1`.
- **Observed:** exit 0, no summary, `state.status` stays `RUNNING`, no approval package.
- **Repro (MCP):** `run_sysexit` over stdio. The call never returns and the server process exits with code 0.
- **Fix:** in `engine.make_fn.fn`:
  ```python
  except (SystemExit, KeyboardInterrupt) as exc:
      raise RuntimeError(f"worker raised {type(exc).__name__}({exc})") from exc
  ```
  Also wrap the run in `run_workflow` with `except BaseException: store.update_state(status="FAILED", reason=...); raise`.

**M3. Exceptions outside `ContractError`/`EngineError` leave the run `RUNNING` forever** — `engine.py:274-281`
- **Repro:** `agent-forge run verified_brief -i question=x --force nosuch`.
- **Observed:** `error: GraphError: cannot force unknown node(s): nosuch`, exit 1; `agent-forge list` shows the run as `RUNNING`; `approve --reject` then says "no approval package yet".
- **Fix:** validate `force` against `spec.nodes` before `RunStore.create`; add `GraphError` to the `except` at 274; apply the M2 catch-all.

**M4. `corpus_dir` (and `--policy`, `--models`, `--profile`) are not persisted, so resume silently uses different ones** — `engine.py:178-182, 205-209`
- **Repro:** `agent-forge run verified_brief -i question=… --corpus-dir /tmp/review_a/corpusX_typo --run-id cx2` gives BLOCKED (CORPUS_MISSING). Then `agent-forge resume cx2`.
- **Observed:** ACCEPTED, exit 0, with a brief citing the bundled sample corpus (`02_fy2025_press_release.md`, …).
- **Fix:** store `corpus_dir`, `policy_path`, `models_path` and `profile` in `state.json` on first run; `resume_run` defaults to them and traces any override.

**M5. `AGENT_FORGE_CORPUS_DIR` is process-global, so concurrent runs verify against each other's corpus** — `engine.py:206-209`
- **Repro:** `asyncio.gather` of two `engine.run_workflow` calls, one with `corpus_dir=corpusX` and one default (`/tmp/review_a/t_conc.py`).
- **Observed:** whichever starts first is `BLOCKED (stalled:EVIDENCE_INSUFFICIENT,SOURCE_FABRICATED)`; each run alone is ACCEPTED.
- **Scope:** the MCP server never passes `corpus_dir`, so two MCP runs do not collide; it does pop any `AGENT_FORGE_CORPUS_DIR` the operator set. Library and test use is affected.
- **Fix:** stop touching `os.environ`; pass the corpus through the hook context, which the gate already reads first (`verify_claims.py:262`): `GateRunner(..., extra={"corpus_dir": str(corpus)})` merged into `HookContext.extra`.

**M6. The offline mock answers for real-model roles, and the trace records the real model name** — `engine.py:193-199`, `llm.py:744-746`
- **What is wrong:** only the `worker` role is checked; an explicit provider then serves every role.
- **Repro:** `AGENT_FORGE_PROFILE=anthropic AGENT_FORGE_MODEL_WORKER=mock/worker agent-forge run verified_brief -i question=…` with no API key.
- **Observed:** ACCEPTED, exit 0; `llm.call` events show `orchestrator → anthropic/claude-opus-5-5` and `verifier → anthropic/claude-sonnet-5-5`.
- **Fix:** install the pack responder as the mock provider only (`LLMClient(..., mock_provider=MockProvider(responder))`, used in `_provider_for` only when `model.startswith("mock/")`).

**M7. Truncating the tail of `trace.jsonl` is not detected, and `approve` accepts it** — `state.py:91-112`, `cli.py:802,823`
- **Repro:** keep the first 20 of 60 trace lines; `agent-forge verify-trace trunc1`.
- **Observed:** `ok trunc1: 20 events, chain intact`, exit 0; `agent-forge approve trunc1 --reviewer dana` gives APPROVED. An edited middle line is caught (exit 1).
- **Inaccuracy:** the `verify-trace` help says "Exits 1 if it was edited, truncated or reordered".
- **Fix:** record `trace_events` and `trace_head_sha256` in `state.json` and `approval_package.json` at `run.end`; make `verify_trace` require the chain to reach that anchor.

**M8. `approve` does not notice artifacts changed after the gates passed** — `cli.py:797-807`, `audit.py:670-714`
- **Repro:** append a line to `runs/ap1/workspace/brief.md` on an AWAITING_APPROVAL run; `agent-forge approve ap1 --reviewer dana`.
- **Observed:** APPROVED, no warning, `package_unmodified: True`, while `git status` shows ` M brief.md`.
- **Related:** an edited `approval_package.md` only prints a warning and still approves with exit 0.
- **Fix:** refuse (or require `--force`) when `git status --porcelain` in the workspace is non-empty or `package_unmodified is False`.

**M9. Repeated resume makes the bounded loop unbounded, and MCP `resume_run` hands that to the calling model** — `engine.py:166-176`, `mcp_server.py:300-313`
- **Repro:** `/tmp/review_a/t_svc.py`: EXHAUSTED run of a pack with `max_attempts: 3`, `tool_budget: 10`, then three `resume_run` calls.
- **Observed:** 12 worker attempts and 12 tool calls in the trace; `state.json` still shows 3 attempts, because the earlier records and `attempts/<node>/<n>.json` are overwritten. The only cumulative limit is cost, which is 0 for mock and local models.
- **Fix:** keep a `resume_count` and cumulative attempts in state and append rather than clear; have MCP `resume_run` pass `retry_blocked=False`, or cap retries per run, leaving fresh attempts to the human CLI.

### Minor

- **m1. `approve` accepts more than "awaiting approval"** (`cli.py:799`).
  - It approves an `ACCEPTED` run whose contract needs no approval.
  - It re-approves an `APPROVED` run (dana, then bob).
  - It flips `REJECTED` to `APPROVED` (eve rejected, mallory approved). History is kept in `decision.json`.
  - `--reject` on a `BLOCKED` run makes it `REJECTED`, after which `resume` refuses it.
  - Fix: allow approve only from `AWAITING_APPROVAL`; require `--override` for a second decision.
- **m2. Spend is lost on a hard crash** (`engine.py:260-261`): the budget is written only when a node function returns. With `os._exit(9)` in attempt 2, the trace has 2 `llm.call` events and `state.budget == {}`. Fix: `store.update_state(budget=budget.snapshot())` in `loop.persist()` or after each LLM call.
- **m3. Timeout reporting** (`engine.py:284-286`): the run is BLOCKED with exit 2, which is correct. The node shows `RUNNING` with 0 attempts, and `executed`/`reused` are empty. The half-written `note.md` stays in the workspace and is printed as `output note:` without "(missing)"; `get_artifact` would serve it. Fix: on timeout call `store.discard_changes()` and map in-flight nodes to `TIMEOUT`.
- **m4. Reusing a `run_id` without `resume=True` at engine level merges into the old run** (`engine.py:158`, `state.py:144`). A second workflow under `run_id='dup'` left nodes `[discover, challenge, synthesize, write]` and mixed files in the workspace. The CLI guards this (`cli.py:465`); the library does not. Fix: `RunStore.create` raises if `state.json` exists.
- **m5. `list_runs` writes while reading** (`engine.py:361`): `RunStore(d)` created `nodes/` and `workspace/` in a bare run dir and re-reads each whole trace. Fix: read `state.json` directly.
- **m6. `list` is not "newest first"** (`engine.py:357`): it sorts by directory name, so custom ids sort alphabetically. It also prints `state.run_id` rather than the directory name. Fix: sort by `updated_at`, show `d.name`.
- **m7. `agent-forge list` truncates run ids at 80 columns** (`20261217-095845-0826…`), which breaks the README quickstart step `inspect <run_id>` (`cli.py:548-555`). Fix: `table.add_column("run id", no_wrap=True, overflow="fold")`, or drop the milliseconds from `updated`.
- **m8. MCP `resume_run` runs packs the server does not expose** (`mcp_server.py:306-313`): it trusts `state.workflow_dir`, so a run created by CLI from `/tmp/review_a/packs/slow` in the same runs root was executed. Fix: require `Path(workflow_dir).resolve() in self.discover().values()`.
- **m9. `redirect_stdout` is not safe across overlapping runs** (`mcp_server.py:327-328`): after run A ends while B runs, `sys.stdout` is the real stdout again, and after both it stays stderr. No frame corruption occurred, because mcp 2.3 diverts fd 1 itself. Fix: reference-count the redirect, or remove it and the unreachable 1.x branch (`pyproject` requires `mcp>=2.0`).
- **m10. `models` prints a misconfigured secret** (`cli.py:988,1012`): with `api_key_env: sk-ant-SECRETVALUE…` and `api_base: https://user:hunter2@…` both were printed. Environment values are never printed. Fix: reject `api_key_env` not matching `^[A-Za-z_][A-Za-z0-9_]*$`; mask userinfo in `api_base`.
- **m11. `workflow.yaml` ignores unknown node keys:** `bogus: 1` validates as `valid`, so a typo such as `depend_on` would be silently dropped. `contract.yaml` does reject unknown keys.

### Nits
- `get_artifact` with a NUL byte or a 5000-character path returns an error with an empty message (unhandled `ValueError`/`OSError`, `mcp_server.py:418`).
- The directory listing shows a symlink that resolves into `.git`; reading it is refused.
- The Ctrl-C message prints the literal `<run_id>` (`cli.py:122`); exit 130 is undocumented.
- `init` hints do not quote paths with spaces.
- `inspect` on a never-started run shows `$unlimited` budgets.

## By reading only (not reproduced)
- `timeout_s` is cooperative: a worker blocking in sync code, or a python gate running in `asyncio.to_thread`, is not interrupted by `asyncio.wait_for` (`engine.py:281`).
- `engine.resume_run` itself has no guard against resuming `APPROVED`/`REJECTED` runs; only the CLI and MCP wrappers do.
- Any non-anticipated engine exception in MCP `_execute` returns a FAILED verdict while `state.json` stays `RUNNING` (`mcp_server.py:333-341`); same root cause as M3.
- `tool_name_for` can collide (`a-b` and `a_b`).
- Dockerfile: `WORKDIR /work` after `USER forge`, plus `VOLUME`, may leave `/work/runs` root-owned and unwritable without a bind mount. Docker was not available to test.

## README inaccuracies
1. **Line 37-38:** `brief.md` and `evidence.json` are under `runs/<run_id>/workspace/`, not `runs/<run_id>/`.
2. **Line 32-34:** the quickstart `list` then `inspect <run_id>` fails at 80 columns (m7).
3. **Line 150:** `--force NODE` does not re-run a bounded node (M1).
4. **Line 76:** `attempts/<node>/<n>.json` is not "every attempt"; files are overwritten on resume retries, and attempts with no output write none.
5. **Line 80-82:** resume does not restore `--corpus-dir`, `--policy`, `--models` or `--profile` (M4).
6. **Line 58:** "any change during a run blocks it" holds within one invocation only; across resume a changed pack is accepted (C1).
7. **Line 63, 194, 201:** "tamper-evident trace" does not cover tail truncation (M7).
8. **Line 85-86:** exit codes omit 130; exit 0 can also mean a worker called `sys.exit(0)` (M2).
9. **Line 112, 159:** `kind: script` is ungated, so ACCEPTED does not always mean gates passed (C2).
10. **Line 211-214:** "the MCP round trip" is not in the regression suite; it lives in `tests/unit/test_mcp_server.py`.

Not run: `uv tool install`, `docker build`, `claude mcp add`.

## Checked and found correct
- **Exit codes:** 0 for ACCEPTED and AWAITING_APPROVAL, 2 BLOCKED, 3 EXHAUSTED, 4 FAILED, 1 for usage errors, bad inputs, unknown run or workflow, bad profile, and missing policy/models/inputs file. No tracebacks without `--debug`.
- **Input coercion:** integer and `key=value` errors are clear; undeclared keys get a "did you mean"; validation happens before a run directory is created.
- **`init`:** scaffold validates (also `--strict`), runs (repair then accept), and its own pytest passes; bad names and non-empty targets are refused.
- **`approve`:** refuses BLOCKED and RUNNING runs, a missing package, an empty reviewer, and a trace edited mid-file.
- **`models`:** never printed an environment key value (table and `--json`); all six documented profiles load; `AGENT_FORGE_MODEL_<ROLE>` works.
- **MCP run_id handling:** `../x`, `..`, `.`, empty, `a/b`, `/etc`, `id/../id`, trailing newline, backslash, and `%2e%2e` were refused on all five run-id tools.
- **MCP `get_artifact`:** refused `..`, absolute paths, `~`, drive letters, absolute and relative symlinks, a symlinked directory, `.git`, and a symlink into `.git`. Default cap 100 kB, maximum 1 MB enforced; binary content withheld.
- **MCP stdio:** stdout carried only JSON-RPC frames with a printing worker, two overlapping runs, and a subprocess writing to fd 1.
- **MCP reporting:** EXHAUSTED returns `ok: false` with defects and no error; workflow names only, paths refused; bad inputs rejected before a run directory exists; no approve or reject tool.
- **HTTP transport:** binds 127.0.0.1 by default (unreachable from the non-loopback address); foreign `Host` gives 421, foreign `Origin` 403; `--host 0.0.0.0` warns.
- **Resume:** an interrupted run continues and is accepted; `--no-retry-blocked` keeps EXHAUSTED; token counts are cumulative and the tool budget resets as documented; SIGINT exits 130 with state on disk.
- **Approval-held tools:** `high_consequence_tools` blocks, and `--approve-tool` on resume releases it.

Scratch scripts and run directories are in `/tmp/review_a/` (`t_engine.py`, `t_conc.py`, `t_svc.py`, `t_mcp1.py`, `t_mcp2.py`, `mcp_raw.py`, `packs/`, `mcp_packs/`, `runs*/`).
