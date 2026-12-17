"""Regression tests for the findings of the independent reviews (docs/reviews/).

One test (or a small group) per finding; the test name carries the finding id:
C1-C2, M1-M9, m1-m11 from review A, and (a)-(h) forwarded from review B.
Everything runs offline against throwaway packs.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_forge import engine
from agent_forge.cli import app, validate_pack
from agent_forge.engine import EngineError, list_runs, resume_run, run_workflow
from agent_forge.mcp_server import ForgeService, ServiceError
from agent_forge.runtime.contracts import (
    ContractError,
    Policy,
    is_action_forbidden,
    load_workflow,
    resolve_callable,
)
from agent_forge.runtime.gates import GateRunner
from agent_forge.runtime.harness import Harness, register_builtin_tools
from agent_forge.runtime.llm import (
    LiteLLMProvider,
    LLMClient,
    MockProvider,
    ModelsConfigError,
    load_models_config,
)
from agent_forge.runtime.state import RunStore, read_trace, verify_trace
from agent_forge.runtime.types import Budget, Contract, Decision, GateSpec, HookContext, HookEvent, NullTracer

runner = CliRunner()

CONTRACT = """\
name: {name}
version: 1.0.0
description: Throwaway pack for the review regression tests.
inputs:
  text: {{type: string, required: true}}
  mode: {{type: string, required: false, default: ok}}
required_outputs:
  - {{name: out, path: out.txt}}
allowed_tools: [read_file, write_file, list_dir]
max_attempts: {max_attempts}
max_resumes: {max_resumes}
tool_budget: {tool_budget}
cost_cap_usd: 0.1
timeout_s: {timeout_s}
gates:
  PreStop:
    - {{name: verdict, type: python, target: "evals/gate.py:check"}}
definition_of_done:
  - out.txt exists
approval:
  required: {approval}
"""

WORKFLOW = """\
name: {name}
nodes:
  - id: write
    worker: workers/work.py:run
    kind: {kind}
    artifacts: {{out: out.txt}}
final_node: write
"""

WORKER = '''\
import asyncio
import sys


class Crash(BaseException):
    """Stands in for a killed process: nothing may catch it."""


async def run(ctx):
    inputs = ctx.inputs["inputs"]
    mode = inputs["mode"]
    if mode == "sysexit":
        sys.exit(0)
    if mode == "nowrite":
        return {"mode": mode}
    if mode == "llm":
        await ctx.llm.complete(ctx.role, [{"role": "user", "content": "say something"}], node_id=ctx.node_id)
        if ctx.attempt == 2:
            raise Crash("killed in attempt 2")
    res = await ctx.harness.call_tool("write_file", {"path": "out.txt", "content": inputs["text"] + f" v{ctx.attempt}"})
    if not res.ok:
        raise RuntimeError(res.error)
    if mode == "slow":
        await asyncio.sleep(5)
    return {"mode": mode, "text": inputs["text"]}
'''

GATE = '''\
from pathlib import Path

from agent_forge.runtime.types import Defect, GateVerdict


def check(ctx, config):
    mode = (ctx.output or {}).get("mode", "ok")
    if (Path(ctx.workflow_dir) / "block.flag").exists() or mode == "deny":
        return GateVerdict.deny(reason="held", defects=[Defect(code="HELD", location="out.txt", message="held",
                                                               remediation_action="Remove the hold.")])
    if mode in ("exhaust", "llm"):
        return GateVerdict.repair(reason="never good enough", defects=[Defect(
            code=f"BAD_{ctx.attempt}", location="out.txt", message="wrong", remediation_action="Try again.")])
    return GateVerdict.allow()
'''


def make_pack(parent: Path, name: str = "tiny", *, kind: str = "bounded", approval: bool = False,
              max_attempts: int = 2, max_resumes: int = 3, tool_budget: int = 50, timeout_s: float = 60,
              gate: str = GATE, worker: str = WORKER) -> Path:
    pack = parent / name
    (pack / "workers").mkdir(parents=True)
    (pack / "evals").mkdir()
    (pack / "contract.yaml").write_text(CONTRACT.format(
        name=name, approval=str(approval).lower(), max_attempts=max_attempts, max_resumes=max_resumes,
        tool_budget=tool_budget, timeout_s=timeout_s))
    (pack / "workflow.yaml").write_text(WORKFLOW.format(name=name, kind=kind))
    (pack / "workers" / "work.py").write_text(worker)
    (pack / "evals" / "gate.py").write_text(gate)
    return pack


@pytest.fixture(autouse=True)
def hermetic(tmp_path, monkeypatch):
    for var in ("AGENT_FORGE_RUNS", "AGENT_FORGE_WORKFLOWS", "AGENT_FORGE_PROFILE", "AGENT_FORGE_MODELS",
                "AGENT_FORGE_POLICY", "AGENT_FORGE_CORPUS_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def pack(tmp_path) -> Path:
    return make_pack(tmp_path / "packs")


@pytest.fixture
def runs(tmp_path) -> Path:
    return tmp_path / "runs"


def invoke(*args: Any):
    return runner.invoke(app, [str(a) for a in args])


def state_of(runs: Path, run_id: str) -> dict[str, Any]:
    return json.loads((runs / run_id / "state.json").read_text())


def kinds(runs: Path, run_id: str) -> list[str]:
    return [e["kind"] for e in read_trace(runs / run_id / "trace.jsonl")]


def events(runs: Path, run_id: str, kind: str) -> list[dict[str, Any]]:
    return [e for e in read_trace(runs / run_id / "trace.jsonl") if e["kind"] == kind]


# --------------------------------------------------------------------------- #
# C1 - a changed pack must not inherit verdicts reached under the old gates
# --------------------------------------------------------------------------- #


async def test_C1_resume_refuses_a_changed_pack_and_reevaluates_when_accepted(pack, runs):
    r = await run_workflow(pack, {"text": "x"}, runs_root=runs, run_id="r1")
    assert r.status == "ACCEPTED"
    # a stricter gate is installed after the run was accepted
    (pack / "evals" / "gate.py").write_text(GATE.replace('or mode == "deny"', "or True"))
    with pytest.raises(EngineError, match="pack changed"):
        await resume_run("r1", runs_root=runs)
    assert state_of(runs, "r1")["status"] == "ACCEPTED", "a refused resume must not touch the run"
    changed = events(runs, "r1", "run.manifest_changed")
    assert changed and changed[-1]["changed"] == ["evals/gate.py"] and changed[-1]["accepted"] is False

    r2 = await resume_run("r1", runs_root=runs, accept_pack_change=True)
    assert r2.status == "BLOCKED", "the node must be judged again by the gate that is in the pack now"
    assert "loop.reused" not in kinds(runs, "r1")
    assert r2.nodes["write"]["defects"][0]["code"] == "HELD"


def test_C1_cli_flag_accept_pack_change(pack, runs):
    assert invoke("run", pack, "-i", "text=x", "--runs-root", runs, "--run-id", "r1", "-q").exit_code == 0
    (pack / "evals" / "gate.py").write_text(GATE + "\n# edited\n")
    refused = invoke("resume", "r1", "--runs-root", runs, "-q")
    assert refused.exit_code == 1 and "--accept-pack-change" in refused.stderr.replace("\n", " ")
    assert invoke("resume", "r1", "--runs-root", runs, "-q", "--accept-pack-change").exit_code == 0


# --------------------------------------------------------------------------- #
# C2 - script nodes are gated; required outputs are checked at run level
# --------------------------------------------------------------------------- #


async def test_C2_script_node_runs_prestop_gates_once(tmp_path, runs):
    pack = make_pack(tmp_path / "packs", kind="script")
    ok = await run_workflow(pack, {"text": "x"}, runs_root=runs)
    assert ok.status == "ACCEPTED" and (ok.run_dir / "workspace/out.txt").is_file()
    assert [e["decision"] for e in events(runs, ok.run_id, "gate.verdict")] == ["allow"]

    denied = await run_workflow(pack, {"text": "x", "mode": "deny"}, runs_root=runs)
    assert denied.status == "BLOCKED" and denied.nodes["write"]["defects"][0]["code"] == "HELD"

    repair = await run_workflow(pack, {"text": "x", "mode": "exhaust"}, runs_root=runs)
    assert repair.status == "FAILED" and "one attempt" in repair.nodes["write"]["reason"]
    assert len(events(runs, repair.run_id, "gate.verdict")) == 1, "a script node is never retried"


async def test_C2_missing_required_output_is_never_accepted(tmp_path, runs):
    # the pack's own gate does not look at files at all; the run-level check still does
    for kind in ("script", "bounded"):
        pack = make_pack(tmp_path / "packs", f"p_{kind}", kind=kind)
        r = await run_workflow(pack, {"text": "x", "mode": "nowrite"}, runs_root=runs)
        assert r.status == "BLOCKED", kind
        assert "out.txt" in r.reason and r.defects[0]["code"] == "OUTPUT_MISSING"
        assert events(runs, r.run_id, "run.final_check")[-1]["decision"] == "deny"


def test_C2_exit_code_for_missing_output_is_not_zero(tmp_path, runs):
    pack = make_pack(tmp_path / "packs", kind="script")
    result = invoke("run", pack, "-i", "text=x", "-i", "mode=nowrite", "--runs-root", runs, "-q")
    assert result.exit_code == 2 and "BLOCKED" in result.stdout


def test_C2_a_validate_flags_ungated_nodes_and_dead_matchers(tmp_path):
    pack = make_pack(tmp_path / "packs")
    assert validate_pack(pack)[0] == []
    contract = (pack / "contract.yaml").read_text()
    # (a) a matcher that matches no node silently disabled the gate
    (pack / "contract.yaml").write_text(contract.replace(
        'target: "evals/gate.py:check"}', 'target: "evals/gate.py:check", matcher: "^wirte$"}'))
    errors, _, _ = validate_pack(pack)
    assert any("matches none of the workflow's nodes" in e for e in errors)
    assert any("no PreStop gate matches it" in e for e in errors)
    # no PreStop gates at all
    head, _, tail = contract.partition("gates:\n")
    (pack / "contract.yaml").write_text(head + "definition_of_done:" + tail.split("definition_of_done:", 1)[1])
    errors, _, _ = validate_pack(pack)
    assert any("no PreStop gates" in e for e in errors)
    # an explicit opt-out turns the errors into warnings
    (pack / "contract.yaml").write_text((pack / "contract.yaml").read_text() + "allow_ungated_nodes: true\n")
    errors, warnings, _ = validate_pack(pack)
    assert errors == [] and any("no PreStop gates" in w for w in warnings)


def test_a_validate_warns_when_only_builtin_gates_judge_a_bounded_node(tmp_path):
    pack = make_pack(tmp_path / "packs")
    (pack / "contract.yaml").write_text((pack / "contract.yaml").read_text().replace(
        '{name: verdict, type: python, target: "evals/gate.py:check"}',
        "{name: outputs, type: builtin, target: required_outputs_exist}"))
    errors, warnings, _ = validate_pack(pack)
    assert errors == [] and any("only built-in PreStop gates" in w for w in warnings)


async def test_a_runtime_denies_a_node_no_prestop_gate_matches(tmp_path, runs):
    pack = make_pack(tmp_path / "packs")
    (pack / "contract.yaml").write_text((pack / "contract.yaml").read_text().replace(
        'target: "evals/gate.py:check"}', 'target: "evals/gate.py:check", matcher: "^nobody$"}'))
    r = await run_workflow(pack, {"text": "x"}, runs_root=runs)
    assert r.status == "BLOCKED" and r.nodes["write"]["defects"][0]["code"] == "NO_PRESTOP_GATE"


# --------------------------------------------------------------------------- #
# M1 - --force really runs the node again
# --------------------------------------------------------------------------- #


async def test_M1_force_reruns_worker_and_gates(pack, runs):
    await run_workflow(pack, {"text": "x"}, runs_root=runs, run_id="r1")
    before = len(events(runs, "r1", "loop.attempt.start"))
    r = await resume_run("r1", runs_root=runs, force={"write"})
    assert r.status == "ACCEPTED" and r.executed == ["write"]
    assert len(events(runs, "r1", "loop.attempt.start")) == before + 1
    assert (r.run_dir / "workspace/out.txt").read_text() == "x v2", "attempt numbering continues; nothing is overwritten"
    assert sorted(p.name for p in (r.run_dir / "attempts/write").iterdir()) == ["1.json", "2.json"]


# --------------------------------------------------------------------------- #
# M2 / M3 - no path leaves a run RUNNING or reports success by accident
# --------------------------------------------------------------------------- #


def test_M2_worker_sys_exit_is_a_failed_attempt_not_exit_code_0(pack, runs):
    result = invoke("run", pack, "-i", "text=x", "-i", "mode=sysexit", "--runs-root", runs, "--run-id", "r1", "-q")
    assert result.exit_code != 0, "exit 0 means ACCEPTED"
    st = state_of(runs, "r1")
    assert st["status"] in ("BLOCKED", "EXHAUSTED") and (runs / "r1" / "approval_package.md").is_file()
    assert "sys.exit" in json.dumps(st["nodes"]["write"]["attempts"])


async def test_M2_mcp_survives_sys_exit_in_a_worker(pack, runs):
    svc = ForgeService(runs_root=runs, workflows_dirs=[pack.parent])
    out = await svc.run_workflow("tiny", {"text": "x", "mode": "sysexit"})
    assert out["ok"] is False and out["status"] in ("BLOCKED", "EXHAUSTED")


async def test_M3_unknown_force_node_is_refused_before_a_run_exists(pack, runs):
    with pytest.raises(EngineError, match="unknown node"):
        await run_workflow(pack, {"text": "x"}, runs_root=runs, run_id="r1", force={"nosuch"})
    assert not (runs / "r1").exists()
    result = invoke("run", pack, "-i", "text=x", "--runs-root", runs, "--force", "nosuch")
    assert result.exit_code == 1 and list_runs(runs) == []


async def test_M3_an_engine_exception_marks_the_run_failed(pack, runs, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(engine, "register_builtin_tools", boom)
    with pytest.raises(RuntimeError):
        await run_workflow(pack, {"text": "x"}, runs_root=runs, run_id="r1")
    st = state_of(runs, "r1")
    assert st["status"] == "FAILED" and "disk on fire" in st["reason"]


# --------------------------------------------------------------------------- #
# M4 / M5 - a run keeps its own configuration
# --------------------------------------------------------------------------- #

CORPUS_GATE = '''\
from pathlib import Path

from agent_forge.runtime.types import GateVerdict


def check(ctx, config):
    seen = Path(ctx.workspace) / "corpus_seen.txt"
    seen.write_text(seen.read_text() + ctx.extra["corpus_dir"] + "\\n" if seen.exists() else ctx.extra["corpus_dir"] + "\\n")
    if (Path(ctx.workflow_dir) / "block.flag").exists():
        return GateVerdict.deny(reason="held")
    return GateVerdict.allow()
'''


async def test_M4_resume_uses_the_corpus_the_run_started_with(tmp_path, runs):
    pack = make_pack(tmp_path / "packs", gate=CORPUS_GATE)
    corpus = tmp_path / "my_corpus"
    corpus.mkdir()
    (pack / "block.flag").write_text("hold")
    r = await run_workflow(pack, {"text": "x"}, runs_root=runs, run_id="r1", corpus_dir=corpus, profile="mock")
    assert r.status == "BLOCKED"
    assert state_of(runs, "r1")["config"]["corpus_dir"] == str(corpus.resolve())
    (pack / "block.flag").unlink()
    r2 = await resume_run("r1", runs_root=runs)  # no corpus_dir given
    assert r2.status == "ACCEPTED"
    seen = (r2.run_dir / "workspace/corpus_seen.txt").read_text().split()
    assert set(seen) == {str(corpus.resolve())}, "the resumed attempt must be checked against the same corpus"
    # an explicit override is allowed, and traced
    other = tmp_path / "other_corpus"
    other.mkdir()
    await resume_run("r1", runs_root=runs, corpus_dir=other, force={"write"})
    assert events(runs, "r1", "run.config_override")[-1]["overrides"]["corpus_dir"]["now"] == str(other.resolve())


async def test_M5_concurrent_runs_do_not_share_a_corpus(tmp_path, runs):
    pack = make_pack(tmp_path / "packs", gate=CORPUS_GATE)
    a_dir, b_dir = tmp_path / "corpus_a", tmp_path / "corpus_b"
    a_dir.mkdir()
    b_dir.mkdir()
    a, b = await asyncio.gather(
        run_workflow(pack, {"text": "a"}, runs_root=runs, run_id="a", corpus_dir=a_dir),
        run_workflow(pack, {"text": "b"}, runs_root=runs, run_id="b", corpus_dir=b_dir),
    )
    assert (a.run_dir / "workspace/corpus_seen.txt").read_text().strip() == str(a_dir.resolve())
    assert (b.run_dir / "workspace/corpus_seen.txt").read_text().strip() == str(b_dir.resolve())
    assert "AGENT_FORGE_CORPUS_DIR" not in os.environ


# --------------------------------------------------------------------------- #
# M6 - the pack's mock responder answers only for mock/ models
# --------------------------------------------------------------------------- #


def test_M6_mock_provider_is_only_used_for_mock_models():
    cfg = load_models_config(None)
    mine = MockProvider(lambda model, messages, params: {"x": 1})
    client = LLMClient(cfg, mock_provider=mine, profile="mock")
    assert client._provider_for("mock/worker") is mine
    assert isinstance(client._provider_for("anthropic/claude-x"), LiteLLMProvider)


async def test_M6_engine_reports_which_roles_are_offline(pack, runs, monkeypatch):
    (pack / "mock.py").write_text("def responder(model, messages, params):\n    return {'ok': True}\n")
    monkeypatch.setenv("AGENT_FORGE_MODEL_ORCHESTRATOR", "anthropic/claude-x")
    await run_workflow(pack, {"text": "x"}, runs_root=runs, run_id="r1")
    offline = events(runs, "r1", "run.offline")[0]
    assert offline["roles"] == ["worker"] and offline["real_roles"] == ["orchestrator"]


# --------------------------------------------------------------------------- #
# M7 - a cut-off trace tail is detected
# --------------------------------------------------------------------------- #


def test_M7_trace_tail_truncation_is_detected(tmp_path, runs):
    gated = make_pack(tmp_path / "packs", approval=True)
    assert invoke("run", gated, "-i", "text=x", "--runs-root", runs, "--run-id", "r1", "-q").exit_code == 0
    assert invoke("verify-trace", "r1", "--runs-root", runs).exit_code == 0
    trace = runs / "r1" / "trace.jsonl"
    lines = trace.read_text().splitlines(keepends=True)
    trace.write_text("".join(lines[:-3]))
    assert verify_trace(trace)[0], "the hash chain alone cannot see a missing tail"
    result = invoke("verify-trace", "r1", "--runs-root", runs)
    assert result.exit_code == 1 and "truncated" in result.stderr
    refused = invoke("approve", "r1", "--runs-root", runs, "--reviewer", "dana", "--override")
    assert refused.exit_code == 1 and "integrity" in refused.stderr and "cannot be overridden" in refused.stderr


def test_M7_anchor_covers_the_decision_event(tmp_path, runs):
    gated = make_pack(tmp_path / "packs", approval=True)
    invoke("run", gated, "-i", "text=x", "--runs-root", runs, "--run-id", "r1", "-q")
    assert invoke("approve", "r1", "--runs-root", runs, "--reviewer", "dana").exit_code == 0
    trace = runs / "r1" / "trace.jsonl"
    lines = trace.read_text().splitlines(keepends=True)
    assert '"approval.decision"' in lines[-1]
    trace.write_text("".join(lines[:-1]))  # someone removes the record of the approval
    assert invoke("verify-trace", "r1", "--runs-root", runs).exit_code == 1


# --------------------------------------------------------------------------- #
# M8 / m1 - what may be approved
# --------------------------------------------------------------------------- #


def test_M8_approve_refuses_a_workspace_changed_after_the_gates_passed(tmp_path, runs):
    gated = make_pack(tmp_path / "packs", approval=True)
    invoke("run", gated, "-i", "text=x", "--runs-root", runs, "--run-id", "r1", "-q")
    out = runs / "r1" / "workspace" / "out.txt"
    out.write_text(out.read_text() + "\nedited after the gates passed\n")
    refused = invoke("approve", "r1", "--runs-root", runs, "--reviewer", "dana")
    assert refused.exit_code == 1 and "out.txt" in refused.stderr and "--override" in refused.stderr
    assert state_of(runs, "r1")["status"] == "AWAITING_APPROVAL"
    forced = invoke("approve", "r1", "--runs-root", runs, "--reviewer", "dana", "--override", "--json")
    assert forced.exit_code == 0
    record = json.loads(forced.stdout)
    assert record["overrides"] == ["WORKSPACE_DIRTY"] and record["workspace_dirty"] is True


def test_M8_approve_refuses_an_edited_package(tmp_path, runs):
    gated = make_pack(tmp_path / "packs", approval=True)
    invoke("run", gated, "-i", "text=x", "--runs-root", runs, "--run-id", "r1", "-q")
    pkg = runs / "r1" / "approval_package.md"
    pkg.write_text(pkg.read_text() + "\nlooks great, trust me\n")
    refused = invoke("approve", "r1", "--runs-root", runs, "--reviewer", "dana")
    assert refused.exit_code == 1 and "edited after it was generated" in refused.stderr.replace("\n", " ")


def test_m1_decisions_only_on_awaiting_approval_and_second_decisions_need_override(tmp_path, runs):
    plain = make_pack(tmp_path / "packs", "plain")
    gated = make_pack(tmp_path / "packs", "gated", approval=True)
    invoke("run", plain, "-i", "text=x", "--runs-root", runs, "--run-id", "acc", "-q")
    refused = invoke("approve", "acc", "--runs-root", runs, "--reviewer", "dana")
    assert refused.exit_code == 1 and "does not require approval" in refused.stderr.replace("\n", " ")
    assert invoke("approve", "acc", "--runs-root", runs, "--reviewer", "dana", "--override").exit_code == 0

    invoke("run", gated, "-i", "text=x", "--runs-root", runs, "--run-id", "g1", "-q")
    assert invoke("approve", "g1", "--runs-root", runs, "--reviewer", "eve", "--reject", "--note", "no").exit_code == 0
    again = invoke("approve", "g1", "--runs-root", runs, "--reviewer", "mallory")
    assert again.exit_code == 1 and "already REJECTED by eve" in again.stderr.replace("\n", " ")
    assert state_of(runs, "g1")["status"] == "REJECTED"
    assert invoke("approve", "g1", "--runs-root", runs, "--reviewer", "dana", "--override").exit_code == 0
    decision = json.loads((runs / "g1" / "decision.json").read_text())
    assert decision["decision"] == "approved" and decision["overrides"] == ["ALREADY_DECIDED"]
    assert [(h["decision"], h["reviewer"]) for h in decision["history"]] == [("rejected", "eve")]


# --------------------------------------------------------------------------- #
# M9 - resume is bounded and never erases history
# --------------------------------------------------------------------------- #


async def test_M9_retry_history_is_cumulative_and_capped(tmp_path, runs):
    pack = make_pack(tmp_path / "packs", max_attempts=2, max_resumes=2, tool_budget=5)
    r = await run_workflow(pack, {"text": "x", "mode": "exhaust"}, runs_root=runs, run_id="r1")
    assert r.status == "EXHAUSTED" and r.nodes["write"]["attempts"] == 2
    r = await resume_run("r1", runs_root=runs)
    assert r.status == "EXHAUSTED" and r.nodes["write"]["attempts"] == 4
    rec = state_of(runs, "r1")["nodes"]["write"]
    assert [a["attempt"] for a in rec["attempts"]] == [1, 2, 3, 4] and rec["round_start"] == 2
    assert sorted(p.name for p in (runs / "r1/attempts/write").iterdir()) == ["1.json", "2.json", "3.json", "4.json"]
    assert r.budget["tool_calls"] == 4, "tool calls are cumulative across resumes"

    # third round: the tool budget (5) runs out, because a resume does not hand out a new one
    r = await resume_run("r1", runs_root=runs)
    assert r.status == "EXHAUSTED" and r.budget["tool_calls"] == 5
    assert "tool_calls budget exceeded" in json.dumps(state_of(runs, "r1")["nodes"]["write"]["attempts"][-1])
    # ... and the retry limit (max_resumes: 2) is now used up
    with pytest.raises(EngineError, match="max_resumes"):
        await resume_run("r1", runs_root=runs)
    st = state_of(runs, "r1")
    assert st["retry_count"] == 2 and st["status"] == "EXHAUSTED"
    assert events(runs, "r1", "run.retry_refused")
    # a human can raise both limits explicitly
    r = await resume_run("r1", runs_root=runs, max_resumes=3, tool_budget=20)
    assert r.status == "EXHAUSTED" and r.budget["tool_budget"] == 20 and r.budget["tool_calls"] == 7
    assert [a["attempt"] for a in state_of(runs, "r1")["nodes"]["write"]["attempts"]] == list(range(1, 9))
    # the raised budget is remembered for later resumes of this run
    assert state_of(runs, "r1")["config"]["tool_budget"] == 20


async def test_M9_mcp_resume_never_grants_fresh_attempts(tmp_path, runs):
    pack = make_pack(tmp_path / "packs")
    svc = ForgeService(runs_root=runs, workflows_dirs=[pack.parent])
    out = await svc.run_workflow("tiny", {"text": "x", "mode": "exhaust"})
    assert out["status"] == "EXHAUSTED"
    attempts = len(events(runs, out["run_id"], "loop.attempt.start"))
    for _ in range(3):
        again = await svc.resume_run(out["run_id"])
        assert again["status"] == "EXHAUSTED" and again["ok"] is False
    assert len(events(runs, out["run_id"], "loop.attempt.start")) == attempts
    assert state_of(runs, out["run_id"])["retry_count"] == 0


# --------------------------------------------------------------------------- #
# m2 - m11
# --------------------------------------------------------------------------- #


async def test_m2_spend_is_persisted_with_every_attempt(tmp_path, runs):
    pack = make_pack(tmp_path / "packs", max_attempts=3)
    with pytest.raises(BaseException, match="killed in attempt 2"):
        await run_workflow(pack, {"text": "x", "mode": "llm"}, runs_root=runs, run_id="r1")
    st = state_of(runs, "r1")
    assert st["status"] == "RUNNING", "a killed process leaves the run resumable"
    assert st["budget"]["prompt_tokens"] > 0 and st["budget"]["tool_calls"] == 1


async def test_m3_f_timeout_and_rejected_artifacts_are_moved_aside(tmp_path, runs):
    slow = make_pack(tmp_path / "packs", "slow", timeout_s=1.0)
    r = await run_workflow(slow, {"text": "x", "mode": "slow"}, runs_root=runs, run_id="t1")
    assert r.status == "BLOCKED" and "timeout" in r.reason
    assert r.nodes["write"]["status"] == "INTERRUPTED" and r.executed == []
    assert not (r.run_dir / "workspace/out.txt").exists(), "a half-finished attempt must not sit at the deliverable path"
    assert RunStore.open(runs, "t1").dirty_paths() == []

    pack = make_pack(tmp_path / "packs", "ex")
    r = await run_workflow(pack, {"text": "x", "mode": "exhaust"}, runs_root=runs, run_id="e1")
    assert r.status == "EXHAUSTED"
    ws = r.run_dir / "workspace"
    assert not (ws / "out.txt").exists() and (ws / "rejected/write/out.txt").read_text().startswith("x v")
    moved = events(runs, "e1", "node.artifacts_rejected")
    assert moved and moved[-1]["moved"] == ["out.txt"]
    svc = ForgeService(runs_root=runs, workflows_dirs=[pack.parent])
    art = await svc.get_artifact("e1", "rejected/write/out.txt")
    assert art["verified"] is False and art["run_status"] == "EXHAUSTED" and "note" in art
    with pytest.raises(ServiceError):
        await svc.get_artifact("e1", "out.txt")
    good = await run_workflow(pack, {"text": "x"}, runs_root=runs, run_id="ok1")
    assert (await svc.get_artifact("ok1", "out.txt"))["verified"] is True and good.status == "ACCEPTED"
    (good.run_dir / "workspace/out.txt").write_text("edited after the gates passed")
    edited = await svc.get_artifact("ok1", "out.txt")
    assert edited["verified"] is False and "changed after" in edited["note"]


async def test_m4_an_existing_run_id_is_not_reused_without_resume(pack, runs):
    await run_workflow(pack, {"text": "x"}, runs_root=runs, run_id="dup")
    with pytest.raises(EngineError, match="already exists"):
        await run_workflow(pack, {"text": "y"}, runs_root=runs, run_id="dup")
    assert state_of(runs, "dup")["inputs"]["text"] == "x"


def test_m5_m6_list_runs_is_read_only_and_ordered_by_last_update(runs):
    for name, stamp in (("zzz-old", "2026-01-01T00:00:00"), ("aaa-new", "2026-06-01T00:00:00")):
        (runs / name).mkdir(parents=True)
        (runs / name / "state.json").write_text(json.dumps(
            {"run_id": "something-else", "status": "ACCEPTED", "updated_at": stamp}))
    (runs / "corrupt").mkdir()
    (runs / "corrupt" / "state.json").write_text("{not json")
    listed = list_runs(runs)
    assert [r["run_id"] for r in listed] == ["aaa-new", "zzz-old"], "directory names, newest update first"
    assert sorted(p.name for p in (runs / "zzz-old").iterdir()) == ["state.json"], "listing must not create anything"


def test_m7_list_never_shortens_run_ids(pack, runs, monkeypatch):
    run_id = "20261217-095845-082652"
    invoke("run", pack, "-i", "text=x", "--runs-root", runs, "--run-id", run_id, "-q")
    monkeypatch.setenv("COLUMNS", "60")
    result = invoke("list", "--runs-root", runs)
    assert run_id in result.stdout


async def test_m8_mcp_resume_refuses_packs_the_server_does_not_expose(tmp_path, runs):
    exposed = make_pack(tmp_path / "exposed", "tiny")
    foreign = make_pack(tmp_path / "elsewhere", "foreign")
    (foreign / "block.flag").write_text("x")
    await run_workflow(foreign, {"text": "x"}, runs_root=runs, run_id="f1")
    svc = ForgeService(runs_root=runs, workflows_dirs=[exposed.parent])
    with pytest.raises(ServiceError, match="does not expose"):
        await svc.resume_run("f1")


async def test_m9_overlapping_runs_restore_stdout_correctly(tmp_path, runs):
    svc = ForgeService(runs_root=runs, protect_stdout=True)
    real = sys.stdout
    with svc._stdout_guard():
        with svc._stdout_guard():
            assert sys.stdout is sys.stderr
        assert sys.stdout is sys.stderr, "the first run to finish must not expose stdout to the one still running"
    assert sys.stdout is real


def test_m10_models_never_echo_a_misplaced_key(tmp_path):
    bad = tmp_path / "models.yaml"
    bad.write_text("default_profile: p\nprofiles:\n  p:\n    roles:\n"
                   "      worker: {model: anthropic/claude-x, api_key_env: sk-ant-SECRETVALUE123456}\n")
    result = invoke("models", "--models", bad)
    assert result.exit_code == 1 and "SECRETVALUE" not in result.output and "NAME of an environment variable" in result.output
    with pytest.raises(ModelsConfigError) as exc:
        load_models_config(bad)
    assert "SECRETVALUE" not in str(exc.value)
    ok = tmp_path / "ok.yaml"
    ok.write_text("default_profile: p\nprofiles:\n  p:\n    roles:\n"
                  "      worker: {model: anthropic/claude-x, api_base: 'https://user:hunter2@proxy.example/v1'}\n")
    shown = invoke("models", "--models", ok, "--json")
    assert shown.exit_code == 0 and "hunter2" not in shown.stdout and "***@proxy.example" in shown.stdout


def test_m11_workflow_yaml_rejects_unknown_keys(pack):
    wf = pack / "workflow.yaml"
    wf.write_text(wf.read_text().replace("    kind: bounded\n", "    kind: bounded\n    depend_on: [x]\n"))
    with pytest.raises(ContractError, match=r"unknown field 'nodes.0.depend_on'.*depends_on"):
        load_workflow(pack)
    assert any("depend_on" in e for e in validate_pack(pack)[0])


# --------------------------------------------------------------------------- #
# nits
# --------------------------------------------------------------------------- #


async def test_nit_get_artifact_bad_paths_get_a_real_error_message(pack, runs):
    r = await run_workflow(pack, {"text": "x"}, runs_root=runs)
    svc = ForgeService(runs_root=runs, workflows_dirs=[pack.parent])
    for bad in ("a\x00b", "x" * 5000):
        with pytest.raises(ServiceError, match="workspace-relative"):
            await svc.get_artifact(r.run_id, bad)
    os.symlink(".git/config", r.run_dir / "workspace" / "gitlink")
    listing = await svc.get_artifact(r.run_id, "")
    assert [f["path"] for f in listing["files"]] == ["out.txt"]


def test_nit_init_quotes_paths_with_spaces(tmp_path):
    result = invoke("init", "p2", "--dir", tmp_path / "dir with space")
    assert result.exit_code == 0 and "'" in result.stdout.split("next:")[1]
    readme = (tmp_path / "dir with space" / "p2" / "README.md").read_text()
    assert "agent-forge validate '" in readme


def test_nit_scaffold_still_validates_strictly_and_runs(tmp_path, runs):
    assert invoke("init", "fresh", "--dir", tmp_path / "wf").exit_code == 0
    assert invoke("validate", tmp_path / "wf" / "fresh", "--strict").exit_code == 0
    assert invoke("run", tmp_path / "wf" / "fresh", "-i", "topic=x", "--runs-root", runs, "-q").exit_code == 0


# --------------------------------------------------------------------------- #
# (b) (c) (d) (e) (g) (h) - findings forwarded from review B
# --------------------------------------------------------------------------- #

B_GATES = '''\
import sys


def empty(ctx, config):
    return {}


def exits(ctx, config):
    sys.exit(0)
'''


@pytest.mark.parametrize("fn", ["empty", "exits"])
async def test_b_a_gate_that_does_not_decide_fails_closed(tmp_path, fn):
    wf = tmp_path / "pack"
    wf.mkdir()
    (wf / "g.py").write_text(B_GATES)
    contract = Contract(name="t", gates={HookEvent.PRE_STOP: [GateSpec(name="g", type="python", target=f"g.py:{fn}")]})
    verdict = await GateRunner(contract, workflow_dir=wf).run(
        HookContext(event=HookEvent.PRE_STOP, node_id="n", workspace=str(tmp_path), workflow_dir=str(wf)))
    assert verdict.decision == Decision.DENY and verdict.defects[0].code == "GATE_ERROR"


def make_harness(tmp_path, contract: Contract, policy: Policy | None = None) -> Harness:
    ws, wf = tmp_path / "ws", tmp_path / "wf"
    ws.mkdir(parents=True, exist_ok=True)
    wf.mkdir(parents=True, exist_ok=True)
    policy = policy or Policy()
    gates = GateRunner(contract, workflow_dir=wf, policy=policy)
    harness = Harness(workspace=ws, workflow_dir=wf, contract=contract, policy=policy, gates=gates,
                      budget=Budget(), tracer=NullTracer(), manifest={})
    register_builtin_tools(harness)
    return harness


async def test_c_a_node_cannot_overwrite_another_nodes_artifact(tmp_path):
    harness = make_harness(tmp_path, Contract(name="t"))
    write = {"path": "evidence/challenge.json", "content": "{}"}
    assert (await harness.call_tool("write_file", write, node_id="synthesize")).ok, "no map registered: unchanged"
    harness.register_artifact_owners({"challenge": ["evidence/challenge.json"], "synthesize": ["brief.md"]})
    refused = await harness.for_node("synthesize").call_tool("write_file", {**write, "content": "tampered"})
    assert not refused.ok and refused.verdict.defects[0].code == "ARTIFACT_NOT_OWNED"
    assert (harness.workspace / "evidence/challenge.json").read_text() == "{}"
    # path tricks and case do not help; the owner and undeclared paths still work
    for sneaky in ("./evidence/../evidence/challenge.json", "evidence/CHALLENGE.json"):
        res = await harness.for_node("synthesize").call_tool("write_file", {"path": sneaky, "content": "x"})
        assert not res.ok and res.verdict.defects[0].code == "ARTIFACT_NOT_OWNED", sneaky
    assert (await harness.for_node("challenge").call_tool("write_file", write)).ok
    assert (await harness.for_node("synthesize").call_tool("write_file", {"path": "notes.md", "content": "x"})).ok
    # the node-bound view ignores a node_id the worker passes itself
    spoof = await harness.for_node("synthesize").call_tool("write_file", write, node_id="challenge")
    assert not spoof.ok


async def test_d_an_oversized_write_never_stays_on_disk(tmp_path):
    size_gate = GateSpec(name="size", target="max_file_size", matcher="^write_file$", config={"max_bytes": 10})
    big = {"path": "big.txt", "content": "x" * 50}
    # bound to PreToolUse the gate refuses before anything is written
    pre = make_harness(tmp_path / "pre", Contract(name="t", gates={HookEvent.PRE_TOOL_USE: [size_gate]}))
    res = await pre.call_tool("write_file", big)
    assert not res.ok and res.verdict.defects[0].code == "FILE_TOO_LARGE" and not (pre.workspace / "big.txt").exists()
    # bound to PostToolUse (the file is already written when the gate runs) the write is undone
    post = make_harness(tmp_path / "post", Contract(name="t", gates={HookEvent.POST_TOOL_USE: [size_gate]}))
    res = await post.call_tool("write_file", big)
    assert not res.ok and "reverted" in res.error and not (post.workspace / "big.txt").exists()
    assert (await post.call_tool("write_file", {"path": "big.txt", "content": "small"})).ok
    res = await post.call_tool("write_file", big)
    assert not res.ok and (post.workspace / "big.txt").read_text() == "small", "the previous content is restored"


async def test_e_dangling_symlinks_do_not_break_the_gates(tmp_path):
    contract = Contract(name="t", gates={HookEvent.POST_TOOL_USE: [
        GateSpec(name="size", target="max_file_size", config={"max_bytes": 1000}),
        GateSpec(name="secrets", target="no_secrets", config={"paths": ["**"]}),
        GateSpec(name="placeholders", target="no_placeholder_text", config={"paths": ["**"]}),
    ]})
    harness = make_harness(tmp_path, contract)
    os.symlink("does-not-exist", harness.workspace / "dangling")
    res = await harness.call_tool("write_file", {"path": "a.txt", "content": "fine"})
    assert res.ok, res.error


async def test_g_forbid_patterns_ignore_case(tmp_path):
    contract = Contract(name="t", forbidden_actions=["write:*.py"])
    assert is_action_forbidden(contract, Policy(), "write", "x.PY") == "write:*.py"
    harness = make_harness(tmp_path, contract)
    res = await harness.call_tool("write_file", {"path": "evil.PY", "content": "print(1)"})
    assert not res.ok and not (harness.workspace / "evil.PY").exists()
    gate = GateSpec(name="fp", target="forbid_paths", config={"patterns": ["secrets/**", "*.pem"]})
    guarded = make_harness(tmp_path / "g", Contract(name="t", gates={HookEvent.PRE_TOOL_USE: [gate]}))
    for path in ("Secrets/a.txt", "KEY.PEM"):
        res = await guarded.call_tool("write_file", {"path": path, "content": "x"})
        assert not res.ok and res.verdict.defects[0].code == "FORBIDDEN_PATH", path


def test_h_changed_pack_code_is_reloaded_in_a_long_lived_process(tmp_path):
    pack = tmp_path / "pack"
    (pack / "workers").mkdir(parents=True)
    (pack / "workers" / "helper_mod_h.py").write_text("VALUE = 1\n")
    (pack / "workers" / "work.py").write_text("import helper_mod_h\n\n\ndef run():\n    return helper_mod_h.VALUE, 'a'\n")
    first = resolve_callable("workers/work.py:run", pack)
    assert first() == (1, "a") and resolve_callable("workers/work.py:run", pack) is first, "unchanged: cached"
    # same size, same second: only the content differs
    (pack / "workers" / "work.py").write_text("import helper_mod_h\n\n\ndef run():\n    return helper_mod_h.VALUE, 'b'\n")
    assert resolve_callable("workers/work.py:run", pack)()[1] == "b"
    sys.modules.pop("helper_mod_h", None)
