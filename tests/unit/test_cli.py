"""CLI tests: every command, driven through typer's CliRunner against throwaway packs. Fully offline."""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agent_forge import cli
from agent_forge.cli import app

runner = CliRunner()

CONTRACT = """\
name: {name}
version: 1.2.3
description: Tiny throwaway pack used by the CLI tests.
inputs:
  text: {{type: string, required: true, description: Text to write.}}
  count: {{type: integer, required: false, default: 1, description: Repeat count.}}
  mode: {{type: string, required: false, default: ok}}
  flag: {{type: boolean, required: false, default: false}}
  ratio: {{type: number, required: false}}
  tags: {{type: array, required: false}}
  meta: {{type: object, required: false}}
required_outputs:
  - {{name: out, path: out.txt, description: The written text.}}
allowed_tools: [read_file, write_file, list_dir]
max_attempts: 2
tool_budget: 10
cost_cap_usd: 0.1
timeout_s: 60
gates:
  PreStop:
    - {{name: outputs_exist, type: builtin, target: required_outputs_exist}}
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
    artifacts: {{out: out.txt}}
    output_schema: workers/work.py:Out
final_node: write
"""

WORKER = '''\
from pydantic import BaseModel


class Out(BaseModel):
    text: str
    mode: str = "ok"
    count: int = 1
    flag: bool = False
    tags: list | None = None


async def run(ctx):
    inputs = ctx.inputs["inputs"]
    res = await ctx.harness.call_tool(
        "write_file", {"path": "out.txt", "content": inputs["text"] * inputs["count"]},
        node_id=ctx.node_id, attempt=ctx.attempt,
    )
    if not res.ok:
        raise RuntimeError(res.error)
    if inputs["mode"] == "fail":  # violates the typed edge (Out.text is required) -> node failed
        return {"mode": "fail"}
    return {"text": inputs["text"], "mode": inputs["mode"], "count": inputs["count"], "flag": inputs["flag"],
            "tags": inputs.get("tags")}
'''

GATE = '''\
from pathlib import Path

from agent_forge.runtime.types import Defect, GateVerdict


def check(ctx, config):
    mode = (ctx.output or {}).get("mode", "ok")
    if (Path(ctx.workflow_dir) / "block.flag").exists():
        return GateVerdict.deny(reason="block.flag present", defects=[Defect(
            code="HELD", location="block.flag", message="a human placed a hold", remediation_action="Remove block.flag.")])
    if mode == "deny":
        return GateVerdict.deny(reason="policy says no", defects=[Defect(
            code="FORBIDDEN_CONTENT", location="out.txt", message="not allowed", remediation_action="Do not do this.")])
    if mode == "exhaust":
        return GateVerdict.repair(reason="never good enough", defects=[Defect(
            code=f"BAD_{ctx.attempt}", location="out.txt", message=f"attempt {ctx.attempt} is wrong",
            remediation_action="Try again.")])
    if mode == "fixable" and ctx.attempt == 1:
        return GateVerdict.repair(reason="first try", defects=[Defect(
            code="FIRST_TRY", location="out.txt", message="needs one more pass", remediation_action="Try again.")])
    return GateVerdict.allow()
'''


def make_pack(parent: Path, name: str = "tiny", *, approval: bool = False) -> Path:
    pack = parent / name
    (pack / "workers").mkdir(parents=True)
    (pack / "evals").mkdir()
    (pack / "contract.yaml").write_text(CONTRACT.format(name=name, approval=str(approval).lower()))
    (pack / "workflow.yaml").write_text(WORKFLOW.format(name=name))
    (pack / "workers" / "work.py").write_text(WORKER)
    (pack / "evals" / "gate.py").write_text(GATE)
    return pack


@pytest.fixture(autouse=True)
def hermetic(tmp_path, monkeypatch):
    """Run every test in an empty cwd with no agent-forge environment: packaged defaults, mock profile."""
    for var in ("AGENT_FORGE_RUNS", "AGENT_FORGE_WORKFLOWS", "AGENT_FORGE_PROFILE", "AGENT_FORGE_MODELS",
                "AGENT_FORGE_POLICY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def pack(tmp_path) -> Path:
    return make_pack(tmp_path / "packs")


def invoke(*args: str):
    return runner.invoke(app, [str(a) for a in args])


def run_json(pack: Path, *args: str, runs: str = "runs"):
    result = invoke("run", pack, "--runs-root", runs, "--json", *args)
    return result, (json.loads(result.stdout) if result.stdout.strip().startswith("{") else None)


# --------------------------------------------------------------------------- #
# input coercion
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "type_name", "expected"),
    [
        ("hello", "string", "hello"),
        ("42", "string", "42"),
        ("42", "integer", 42),
        (" 7 ", "integer", 7),
        ("0.5", "number", 0.5),
        ("3", "number", 3.0),
        ("true", "boolean", True),
        ("No", "boolean", False),
        ("a, b,c", "array", ["a", "b", "c"]),
        ('[1, "x"]', "array", [1, "x"]),
        ('{"k": [1]}', "object", {"k": [1]}),
    ],
)
def test_coerce_value(raw, type_name, expected):
    assert cli.coerce_value(raw, type_name) == expected


@pytest.mark.parametrize(("raw", "type_name"), [("x", "integer"), ("1.5", "integer"), ("maybe", "boolean"),
                                               ("nope", "number"), ("[1", "array"), ("[1]", "object")])
def test_coerce_value_rejects(raw, type_name):
    with pytest.raises(cli.CliError, match=type_name):
        cli.coerce_value(raw, type_name, "k")


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #


def test_run_accepted_prints_summary_and_artifact(pack, tmp_path):
    result = invoke("run", pack, "--input", "text=ab", "--input", "count=3", "-i", "flag=yes")
    assert result.exit_code == 0, result.output
    assert "ACCEPTED" in result.stdout
    run_dirs = list((tmp_path / "runs").iterdir())  # default runs root is ./runs
    assert len(run_dirs) == 1
    artifact = run_dirs[0] / "workspace" / "out.txt"
    assert artifact.read_text() == "ababab"  # count was coerced to an integer
    assert f"artifact: {artifact}" in result.stdout
    assert f"approval package: {run_dirs[0] / 'approval_package.md'}" in result.stdout
    assert "tool calls 1 / 10" in result.stdout
    # live progress goes to stderr, the summary to stdout
    assert "write: started" in result.stderr and "write: started" not in result.stdout


def test_run_json_is_the_run_result(pack):
    result, data = run_json(pack, "--input", "text=hi", "--input", 'tags=["a","b"]', "--input", "flag=true")
    assert result.exit_code == 0, result.output
    assert data["status"] == "ACCEPTED"
    assert data["final_node"] == "write"
    assert data["output"] == {"text": "hi", "mode": "ok", "count": 1, "flag": True, "tags": ["a", "b"]}
    assert data["nodes"]["write"]["status"] == "ACCEPTED" and data["nodes"]["write"]["attempts"] == 1
    assert data["budget"]["tool_calls"] == 1
    assert Path(data["approval_package"]).is_file()
    assert result.stderr == ""  # --json: nothing but the JSON document


def test_run_inputs_file_with_override(pack, tmp_path):
    (tmp_path / "in.yaml").write_text(yaml.safe_dump({"text": "from-file", "count": 2}))
    _, data = run_json(pack, "--inputs-file", tmp_path / "in.yaml", "--input", "count=1")
    assert data["output"]["text"] == "from-file" and data["output"]["count"] == 1
    (tmp_path / "in.json").write_text(json.dumps({"text": "json"}))
    _, data = run_json(pack, "--inputs-file", tmp_path / "in.json")
    assert data["output"]["text"] == "json"


def test_run_repair_then_accept_reports_attempts(pack):
    result = invoke("run", pack, "-i", "text=x", "-i", "mode=fixable")
    assert result.exit_code == 0
    assert "attempt 1 -> repair - defects: FIRST_TRY" in result.stderr
    assert "attempt 2 -> allow" in result.stderr
    assert re.search(r"write\s+ACCEPTED\s+2\b", result.stdout)


@pytest.mark.parametrize(
    ("mode", "status", "code", "defect"),
    [("deny", "BLOCKED", 2, "FORBIDDEN_CONTENT"), ("exhaust", "EXHAUSTED", 3, "BAD_"), ("fail", "FAILED", 4, None)],
)
def test_run_exit_codes_follow_the_verdict(pack, mode, status, code, defect):
    result, data = run_json(pack, "-i", "text=x", "-i", f"mode={mode}")
    assert result.exit_code == code, result.output
    assert data["status"] == status
    if defect:
        assert any(d["code"].startswith(defect) for d in data["nodes"]["write"]["defects"])
    human = invoke("run", pack, "-i", "text=x", "-i", f"mode={mode}", "--quiet")
    assert human.exit_code == code
    assert status in human.stdout and "agent-forge inspect" in human.stdout
    assert "artifact:" not in human.stdout  # never advertise an artifact that did not pass its gates


def test_run_usage_and_config_errors_exit_1(pack, tmp_path):
    unknown = invoke("run", "no_such_workflow", "-i", "text=x")
    assert unknown.exit_code == 1 and "unknown workflow" in unknown.stderr
    assert "Traceback" not in unknown.output

    typo = invoke("run", pack, "-i", "txt=x")
    assert typo.exit_code == 1
    assert "did you mean 'text'" in typo.stderr and "required (string) but missing" in typo.stderr
    assert not (tmp_path / "runs").exists()  # a rejected input set leaves no run directory behind

    assert invoke("run", pack, "-i", "text=x", "-i", "count=many").exit_code == 1
    assert invoke("run", pack, "-i", "no-equals-sign").exit_code == 1
    assert invoke("run", pack, "-i", "text=x", "--profile", "nope").exit_code == 1
    assert invoke("run", pack, "-i", "text=x", "--run-id", "../evil").exit_code == 1
    assert invoke("run").exit_code == 1  # click's usage error is remapped: 2 is reserved for BLOCKED
    assert invoke("frobnicate").exit_code == 1
    assert not (tmp_path / "runs").exists()


def test_run_id_is_respected_and_not_reused(pack, tmp_path):
    assert invoke("run", pack, "-i", "text=x", "--run-id", "my-run").exit_code == 0
    assert (tmp_path / "runs" / "my-run" / "state.json").is_file()
    again = invoke("run", pack, "-i", "text=x", "--run-id", "my-run")
    assert again.exit_code == 1 and "already exists" in again.stderr


def test_debug_flag_lets_the_exception_through(pack):
    result = invoke("--debug", "run", "no_such_workflow")
    assert result.exit_code == 1
    assert type(result.exception).__name__ == "EngineError"


def test_runs_root_env_and_workflow_discovery_by_name(pack, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FORGE_RUNS", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("AGENT_FORGE_WORKFLOWS", str(pack.parent))
    result = invoke("run", "tiny", "-i", "text=x", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["run_dir"].startswith(str(tmp_path / "elsewhere"))
    listed = invoke("list", "--json")
    assert [r["workflow"] for r in json.loads(listed.stdout)] == ["tiny"]


# --------------------------------------------------------------------------- #
# resume / approve
# --------------------------------------------------------------------------- #


def test_resume_retries_a_blocked_run_and_reuses_state(pack):
    (pack / "block.flag").write_text("hold")
    result, data = run_json(pack, "-i", "text=x")
    assert result.exit_code == 2 and data["status"] == "BLOCKED"
    run_id = data["run_id"]

    still = invoke("resume", run_id, "--runs-root", "runs", "--no-retry-blocked", "--json")
    assert still.exit_code == 2  # the stored BLOCKED verdict stands when retries are not granted

    (pack / "block.flag").unlink()
    resumed = invoke("resume", run_id, "--runs-root", "runs")
    assert resumed.exit_code == 0, resumed.output
    assert "ACCEPTED" in resumed.stdout
    assert invoke("resume", "nope", "--runs-root", "runs").exit_code == 1


def test_approval_flow(tmp_path):
    gated = make_pack(tmp_path / "packs", "gated", approval=True)
    result, data = run_json(gated, "-i", "text=x")
    assert result.exit_code == 0 and data["status"] == "AWAITING_APPROVAL"
    run_id = data["run_id"]
    human = invoke("run", gated, "-i", "text=x", "--runs-root", "runs", "-q")
    assert "agent-forge approve" in human.stdout

    assert invoke("approve", run_id, "--runs-root", "runs").exit_code == 1  # --reviewer is required
    ok = invoke("approve", run_id, "--runs-root", "runs", "--reviewer", "alice", "--note", "checked sources")
    assert ok.exit_code == 0, ok.output
    assert "APPROVED by alice" in ok.stdout
    decision = json.loads((tmp_path / "runs" / run_id / "decision.json").read_text())
    assert decision["decision"] == "approved" and decision["reviewer"] == "alice"
    assert decision["note"] == "checked sources" and decision["package_unmodified"] is True
    state = json.loads(invoke("inspect", run_id, "--runs-root", "runs", "--json").stdout)
    assert state["status"] == "APPROVED" and state["decision"]["reviewer"] == "alice"
    # a decided run is final: resuming it would overwrite a human decision
    resumed = invoke("resume", run_id, "--runs-root", "runs")
    assert resumed.exit_code == 1 and "human decision" in resumed.stderr


def test_failed_runs_can_be_neither_approved_nor_rejected(pack, tmp_path):
    _, data = run_json(pack, "-i", "text=x", "-i", "mode=deny")
    run_id = data["run_id"]
    refused = invoke("approve", run_id, "--runs-root", "runs", "--reviewer", "bob")
    assert refused.exit_code == 1 and "BLOCKED" in refused.stderr
    # there is nothing to decide on a run that never passed its gates: rejecting it would only make it
    # unresumable. Not even --override records a decision.
    for extra in ([], ["--override"]):
        rejected = invoke("approve", run_id, "--runs-root", "runs", "--reviewer", "bob", "--reject", *extra)
        assert rejected.exit_code == 1 and "BLOCKED" in rejected.stderr
    assert json.loads((tmp_path / "runs" / run_id / "state.json").read_text())["status"] == "BLOCKED"
    assert not (tmp_path / "runs" / run_id / "decision.json").exists()


def test_approve_refuses_a_tampered_trace(tmp_path):
    gated = make_pack(tmp_path / "packs", "gated", approval=True)
    _, data = run_json(gated, "-i", "text=x")
    trace = tmp_path / "runs" / data["run_id"] / "trace.jsonl"
    trace.write_text(trace.read_text().replace('"decision":"allow"', '"decision":"ALLOW"', 1))
    result = invoke("approve", data["run_id"], "--runs-root", "runs", "--reviewer", "alice")
    assert result.exit_code == 1 and "integrity" in result.stderr


# --------------------------------------------------------------------------- #
# list / inspect / verify-trace
# --------------------------------------------------------------------------- #


def test_list_inspect_and_verify_trace(pack, tmp_path):
    empty = invoke("list", "--runs-root", "runs")
    assert empty.exit_code == 0 and "no runs" in empty.stdout
    _, ok = run_json(pack, "-i", "text=x")
    _, bad = run_json(pack, "-i", "text=x", "-i", "mode=exhaust")

    listed = invoke("list", "--runs-root", "runs")
    assert ok["run_id"] in listed.stdout and bad["run_id"] in listed.stdout
    assert "EXHAUSTED" in listed.stdout and "ACCEPTED" in listed.stdout
    assert len(json.loads(invoke("list", "--runs-root", "runs", "--json", "-n", "1").stdout)) == 1

    shown = invoke("inspect", bad["run_id"], "--runs-root", "runs", "--node", "write")
    assert shown.exit_code == 0, shown.output
    for needle in ("EXHAUSTED", "attempt 1: repair", "attempt 2: repair", "BAD_1", "BAD_2", "fix: Try again.",
                   "hash chain intact", "gate verdicts:", "unresolved defects"):
        assert needle in shown.stdout, needle

    snap = json.loads(invoke("inspect", ok["run_id"], "--runs-root", "runs", "--json", "--trace").stdout)
    assert snap["status"] == "ACCEPTED" and snap["inputs"]["text"] == "x"
    assert snap["trace"]["ok"] is True and snap["trace"]["tool_calls"] == 1
    assert snap["nodes"]["write"]["attempt_count"] == 1
    assert snap["artifacts"][0]["exists"] is True
    assert {"run.start", "run.end", "gate.verdict"} <= {e["kind"] for e in snap["events"]}

    dumped = invoke("inspect", ok["run_id"], "--runs-root", "runs", "--trace", "--node", "write")
    assert "loop.terminal" in dumped.stdout and "run.start" not in dumped.stdout  # --node filters the dump
    mermaid = invoke("inspect", bad["run_id"], "--runs-root", "runs", "--mermaid")
    assert mermaid.stdout.startswith("flowchart TD") and "write" in mermaid.stdout

    assert invoke("inspect", ok["run_id"], "--runs-root", "runs", "--node", "ghost").exit_code == 1
    assert invoke("inspect", "missing-run", "--runs-root", "runs").exit_code == 1

    verified = invoke("verify-trace", ok["run_id"], "--runs-root", "runs")
    assert verified.exit_code == 0 and "chain intact" in verified.stdout
    trace = tmp_path / "runs" / ok["run_id"] / "trace.jsonl"
    lines = trace.read_text().splitlines()
    trace.write_text("\n".join(lines[:3] + lines[4:]) + "\n")  # drop one event
    broken = invoke("verify-trace", ok["run_id"], "--runs-root", "runs")
    assert broken.exit_code == 1 and "FAILED" in broken.stderr
    assert "BROKEN" in invoke("inspect", ok["run_id"], "--runs-root", "runs").stdout


# --------------------------------------------------------------------------- #
# workflows / validate / models / gates / version
# --------------------------------------------------------------------------- #


def test_workflows_lists_packs(pack):
    none = invoke("workflows", "--json")
    assert "tiny" not in [p["name"] for p in json.loads(none.stdout)]
    text = invoke("workflows", "--workflows-dir", pack.parent)
    assert text.exit_code == 0
    for needle in ("tiny v1.2.3", "Tiny throwaway pack", "input  text: string (required) - Text to write.",
                   "input  count: integer (default 1)", "graph  write", "max_attempts 2"):
        assert needle in text.stdout, needle
    data = json.loads(invoke("workflows", "--workflows-dir", pack.parent, "--json").stdout)
    tiny = next(p for p in data if p["name"] == "tiny")
    assert tiny["inputs"]["text"]["required"] is True and tiny["inputs"]["count"]["required"] is False
    assert tiny["nodes"] == [{"id": "write", "kind": "bounded", "role": "worker", "depends_on": []}]
    assert tiny["definition_of_done"] == ["out.txt exists"]


def test_validate_good_and_broken_packs(pack, tmp_path):
    good = invoke("validate", pack)
    assert good.exit_code == 0, good.output
    assert "valid" in good.stdout

    broken = make_pack(tmp_path / "packs", "broken")
    (broken / "workflow.yaml").write_text(WORKFLOW.format(name="broken").replace("work.py:run", "work.py:missing"))
    contract = (broken / "contract.yaml").read_text()
    (broken / "contract.yaml").write_text(
        contract.replace("target: required_outputs_exist", "target: no_such_gate")
        .replace("evals/gate.py:check", "evals/nope.py:check"))
    result = invoke("validate", broken, "--json")
    assert result.exit_code == 1
    report = json.loads(result.stdout)
    assert report["ok"] is False
    joined = "\n".join(report["errors"])
    assert "has no attribute 'missing'" in joined and "unknown builtin gate 'no_such_gate'" in joined
    assert "evals/nope.py" in joined

    (broken / "contract.yaml").write_text(contract.replace("max_attempts: 2", "max_attempts: 0"))
    bad_contract = invoke("validate", broken)
    assert bad_contract.exit_code == 1 and "max_attempts" in bad_contract.stdout
    assert invoke("validate", "no_such_pack").exit_code == 1


def test_validate_warns_about_bounded_nodes_without_artifacts(tmp_path):
    multi = make_pack(tmp_path / "packs", "multi")
    (multi / "workflow.yaml").write_text(textwrap.dedent("""\
        name: multi
        nodes:
          - id: first
            worker: workers/work.py:run
          - id: second
            worker: workers/work.py:run
            depends_on: [first]
            artifacts: {out: out.txt}
        final_node: second
    """))
    result = invoke("validate", multi)
    assert result.exit_code == 0, result.output
    assert "warning" in result.stdout and "first declare no `artifacts`" in result.stdout
    assert "one at a time" in result.stdout
    assert invoke("validate", multi, "--strict").exit_code == 1


def test_models_never_prints_key_values(monkeypatch):
    secret = "sk-ant-THIS-MUST-NEVER-BE-PRINTED"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    default = invoke("models")
    assert default.exit_code == 0 and "active profile: mock" in default.stdout
    shown = invoke("models", "--profile", "anthropic")
    assert shown.exit_code == 0, shown.output
    assert secret not in shown.output and "ANTHROPIC_API_KEY" in shown.stdout
    data = json.loads(invoke("models", "--profile", "anthropic", "--json").stdout)
    assert data["active_profile"] == "anthropic"
    assert {r["api_key"] for r in data["roles"]} == {"set"}
    assert secret not in json.dumps(data)
    unset = json.loads(invoke("models", "--profile", "openai", "--json").stdout)
    assert {r["api_key"] for r in unset["roles"]} == {"NOT SET"}
    assert invoke("models", "--profile", "nope").exit_code == 1


def test_gates_and_version():
    listed = invoke("gates")
    assert listed.exit_code == 0
    for name in ("required_outputs_exist", "no_secrets", "command_succeeds", "json_schema_valid"):
        assert name in listed.stdout
    rows = json.loads(invoke("gates", "--json").stdout)
    assert all(r["summary"] for r in rows)
    assert invoke("version").stdout.startswith("agent-forge ")
    assert invoke("--version").stdout.startswith("agent-forge ")


# --------------------------------------------------------------------------- #
# init
# --------------------------------------------------------------------------- #


def test_init_scaffold_validates_and_runs_offline(tmp_path):
    created = invoke("init", "demo", "--dir", "packs")
    assert created.exit_code == 0, created.output
    target = tmp_path / "packs" / "demo"
    for rel in ("contract.yaml", "workflow.yaml", "workers/work.py", "evals/check.py", "mock.py", "README.md",
                "tests/test_pack.py"):
        assert (target / rel).is_file(), rel

    report = json.loads(invoke("validate", target, "--strict", "--json").stdout)
    assert report == {"workflow": str(target), "path": str(target), "ok": True, "errors": [], "warnings": []}

    result, data = run_json(target, "-i", "topic=release checklists")
    assert result.exit_code == 0, result.output
    assert data["status"] == "ACCEPTED"
    assert data["nodes"]["write"]["attempts"] == 2  # the thin first draft is rejected, the repair accepted
    note = (Path(data["run_dir"]) / "workspace" / "note.md").read_text()
    assert "release checklists" in note and "## Next steps" in note

    again = invoke("init", "demo", "--dir", "packs")
    assert again.exit_code == 1 and "already exists" in again.stderr
    assert invoke("init", "demo", "--dir", "packs", "--force").exit_code == 0
    assert invoke("init", "Bad-Name", "--dir", "packs").exit_code == 1


def test_init_default_directory_is_discovered_by_name(tmp_path):
    assert invoke("init", "hello").exit_code == 0  # ./workflows is on the discovery path
    assert (tmp_path / "workflows" / "hello" / "contract.yaml").is_file()
    result = invoke("run", "hello", "-i", "topic=x", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "ACCEPTED"


# --------------------------------------------------------------------------- #
# progress formatting
# --------------------------------------------------------------------------- #


def test_format_trace_event():
    fmt = cli.format_trace_event
    assert fmt({"kind": "node.start", "node_id": "a"}).endswith("a: started")
    line = fmt({"kind": "loop.attempt.end", "node_id": "a", "attempt": 2, "decision": "repair", "defects": ["X", "X", "Y"]})
    assert "attempt 2 -> repair - defects: X, Y" in line
    assert "reused" in fmt({"kind": "node.reused", "node_id": "a"})
    assert fmt({"kind": "node.end", "node_id": "a", "status": "ok"}) is None
    assert "failed" in fmt({"kind": "node.end", "node_id": "a", "status": "failed"})
    assert fmt({"kind": "llm.call"}) is None


def test_trace_tail_follows_appended_events(tmp_path):
    from rich.console import Console

    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"kind": "node.start", "node_id": "old"}) + "\n")
    sink = (tmp_path / "sink.txt").open("w")
    tail = cli.TraceTail(path, Console(file=sink, width=120), interval=0.01).start()
    with path.open("a") as f:
        f.write(json.dumps({"kind": "node.start", "node_id": "fresh"}) + "\n")
        f.write('{"kind": "node.start", "node_id": "partial"')  # no newline yet: must not be printed
    tail.stop()
    sink.close()
    text = (tmp_path / "sink.txt").read_text()
    assert "fresh: started" in text and "old" not in text and "partial" not in text
