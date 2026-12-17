from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from agent_forge.runtime.contracts import Policy, build_manifest
from agent_forge.runtime.gates import BUILTIN_GATES, GateRunner, coerce_verdict, gate
from agent_forge.runtime.types import (
    Contract,
    Decision,
    Defect,
    Gates,
    GateSpec,
    GateVerdict,
    HookContext,
    HookEvent,
    OutputSpec,
)

PY = sys.executable


class RecordingTracer:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def emit(self, kind: str, **data: Any) -> None:
        self.events.append({"kind": kind, **data})


@pytest.fixture
def env(tmp_path):
    ws = tmp_path / "workspace"
    wf = tmp_path / "pack"
    ws.mkdir()
    wf.mkdir()
    return ws, wf


def make_runner(env, specs: dict[HookEvent, list[GateSpec]], **kw) -> tuple[GateRunner, RecordingTracer]:
    _, wf = env
    tracer = RecordingTracer()
    contract = kw.pop("contract", None) or Contract(name="t", gates=specs)
    return GateRunner(contract, workflow_dir=wf, tracer=tracer, **kw), tracer


def make_ctx(env, event: HookEvent = HookEvent.PRE_STOP, **kw) -> HookContext:
    ws, wf = env
    return HookContext(event=event, run_id="r1", node_id=kw.pop("node_id", "draft"), attempt=kw.pop("attempt", 2),
                       workspace=str(ws), workflow_dir=str(wf), **kw)


def script(env, name: str, body: str) -> str:
    """Write a fake gate script into the workflow dir and return the command that runs it."""
    path = env[1] / name
    path.write_text(body, encoding="utf-8")
    return f'"{PY}" "{path}"'


async def run_builtin(env, name: str, config: dict | None = None, event: HookEvent = HookEvent.PRE_STOP, **ctx_kw):
    runner_kw = {k: ctx_kw.pop(k) for k in ("manifest", "policy", "contract") if k in ctx_kw}
    runner, _ = make_runner(env, {event: [GateSpec(name=name, config=config or {})]}, **runner_kw)
    return await runner.run(make_ctx(env, event, **ctx_kw))


def codes(verdict: GateVerdict) -> list[str]:
    return [d.code for d in verdict.defects]


# ---- runner basics --------------------------------------------------------- #


async def test_runner_satisfies_protocol_and_allows_tool_events_without_gates(env):
    runner, tracer = make_runner(env, {})
    assert isinstance(runner, Gates)
    verdict = await runner.run(make_ctx(env, HookEvent.PRE_TOOL_USE, tool_name="write_file"))
    assert verdict.allowed and tracer.events == []


async def test_prestop_with_no_matching_gate_is_denied_unless_the_contract_opts_out(env):
    # no PreStop gate at all, and a PreStop gate whose matcher misses the node: both fail closed
    for specs in ({}, {HookEvent.PRE_STOP: [GateSpec(name="g", target="no_secrets", matcher="^other$")]}):
        runner, tracer = make_runner(env, specs)
        verdict = await runner.run(make_ctx(env, node_id="draft"))
        assert verdict.decision == Decision.DENY and codes(verdict) == ["NO_PRESTOP_GATE"]
        assert tracer.events[-1]["decision"] == "deny" and tracer.events[-1]["gate"] == "runtime"
    runner, _ = make_runner(env, {}, contract=Contract(name="t", allow_ungated_nodes=True))
    assert (await runner.run(make_ctx(env))).allowed


async def test_contract_and_extra_gates_all_run_and_merge(env):
    calls: list[str] = []

    @gate("_t_allow")
    def _allow(ctx, config):
        calls.append("allow")
        return GateVerdict.allow()

    @gate("_t_repair")
    def _repair(ctx, config):
        calls.append("repair")
        return GateVerdict.repair(reason="fix it", defects=[Defect(code="X1", location="a")])

    @gate("_t_deny")
    def _deny(ctx, config):
        calls.append("deny")
        return {"decision": "deny", "reason": "never", "defects": [{"code": "X2"}]}

    try:
        runner, tracer = make_runner(
            env,
            {HookEvent.PRE_STOP: [GateSpec(name="a", target="_t_allow"), GateSpec(name="b", target="_t_repair")]},
            extra_gates={HookEvent.PRE_STOP: [GateSpec(name="c", target="_t_deny")]},
        )
        verdict = await runner.run(make_ctx(env))
    finally:
        for n in ("_t_allow", "_t_repair", "_t_deny"):
            BUILTIN_GATES.pop(n)
    assert calls == ["allow", "repair", "deny"]  # a deny does not short-circuit: the worker gets every defect
    assert verdict.decision == Decision.DENY and codes(verdict) == ["X1", "X2"]
    assert verdict.gate == "a,b,c"
    traced = [e for e in tracer.events if e["kind"] == "gate.verdict"]
    assert [(e["gate"], e["decision"], e["defect_codes"]) for e in traced] == [
        ("a", "allow", []), ("b", "repair", ["X1"]), ("c", "deny", ["X2"])]
    assert all(e["event"] == "PreStop" and e["node_id"] == "draft" and e["attempt"] == 2 and e["tool_name"] is None
               for e in traced)


async def test_only_gates_for_the_event_run(env):
    runner, tracer = make_runner(env, {HookEvent.PRE_TOOL_USE: [GateSpec(name="g", target="no_secrets")]})
    assert (await runner.run(make_ctx(env, HookEvent.ON_ERROR))).allowed
    assert tracer.events == []


async def test_matcher_filters_on_tool_name_with_search_semantics(env):
    spec = {"type": "command", "target": "exit 2"}
    runner, tracer = make_runner(env, {HookEvent.PRE_TOOL_USE: [
        GateSpec(name="writes", matcher="write", **spec),          # unanchored: matches write_file and overwrite
        GateSpec(name="exact", matcher="^fetch_url$", **spec),
        GateSpec(name="alt", matcher="read_file|list_dir", **spec),
    ]})

    async def gates_hit(tool: str) -> list[str]:
        tracer.events.clear()
        await runner.run(make_ctx(env, HookEvent.PRE_TOOL_USE, tool_name=tool))
        return [e["gate"] for e in tracer.events]

    assert await gates_hit("write_file") == ["writes"]
    assert await gates_hit("overwrite") == ["writes"]
    assert await gates_hit("fetch_url") == ["exact"]
    assert await gates_hit("fetch_url_v2") == []
    assert await gates_hit("list_dir") == ["alt"]
    assert await gates_hit("search_corpus") == []


async def test_matcher_uses_node_id_for_prestop_and_onerror(env):
    specs = [GateSpec(name="only_draft", matcher="^draft$", type="command", target="exit 2"),
             GateSpec(name="star", matcher="*", type="command", target="true")]
    runner, _ = make_runner(env, {HookEvent.PRE_STOP: specs, HookEvent.ON_ERROR: specs})
    for event in (HookEvent.PRE_STOP, HookEvent.ON_ERROR):
        assert (await runner.run(make_ctx(env, event, node_id="draft"))).decision == Decision.DENY
        assert (await runner.run(make_ctx(env, event, node_id="discover", tool_name="draft"))).allowed


async def test_invalid_matcher_fails_closed(env):
    runner, _ = make_runner(env, {HookEvent.PRE_STOP: [GateSpec(name="bad", matcher="([", type="command", target="true")]})
    verdict = await runner.run(make_ctx(env))
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]


async def test_unknown_builtin_fails_closed(env):
    verdict = await run_builtin(env, "does_not_exist")
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]
    assert "unknown builtin gate" in verdict.defects[0].message


# ---- command gates --------------------------------------------------------- #


async def run_command(env, command: str, timeout_s: float = 20.0, event=HookEvent.PRE_TOOL_USE, **ctx_kw) -> GateVerdict:
    runner, _ = make_runner(env, {event: [GateSpec(name="cmd", type="command", target=command, timeout_s=timeout_s,
                                                  config={"level": "strict"})]})
    return await runner.run(make_ctx(env, event, **ctx_kw))


async def test_command_gate_exit0_with_json_verdict(env):
    cmd = script(env, "repair.py", """
import json
print(json.dumps({"decision": "repair", "reason": "two problems", "defects": [
    {"code": "CITATION_MISSING", "location": "C2", "message": "no source", "remediation_action": "cite S1"},
    {"code": "STYLE", "severity": "warning"}]}))
""")
    verdict = await run_command(env, cmd)
    assert verdict.decision == Decision.REPAIR and verdict.gate == "cmd"
    assert codes(verdict) == ["CITATION_MISSING", "STYLE"]
    assert verdict.defects[0].remediation_action == "cite S1" and verdict.defects[1].severity.value == "warning"


async def test_command_gate_exit0_empty_stdout_allows(env):
    assert (await run_command(env, "true")).allowed


async def test_command_gate_exit0_tolerates_log_lines_before_final_json(env):
    cmd = script(env, "noisy.py", "print('checking...')\nprint('{\"decision\": \"deny\", \"reason\": \"nope\"}')\n")
    verdict = await run_command(env, cmd)
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_DENIED"]


async def test_command_gate_exit2_denies_with_stderr_reason(env):
    cmd = script(env, "deny.py", "import sys\nsys.stderr.write('writes to /etc are blocked\\n')\nsys.exit(2)\n")
    verdict = await run_command(env, cmd)
    assert verdict.decision == Decision.DENY
    assert "writes to /etc are blocked" in verdict.reason
    assert codes(verdict) == ["GATE_DENIED"] and "writes to /etc" in verdict.defects[0].message


async def test_command_gate_exit2_wins_over_allow_json_and_keeps_defects(env):
    cmd = script(env, "deny2.py", """
import json, sys
print(json.dumps({"decision": "allow", "defects": [{"code": "POLICY_7"}]}))
sys.exit(2)
""")
    verdict = await run_command(env, cmd)
    assert verdict.decision == Decision.DENY and codes(verdict) == ["POLICY_7"]


async def test_command_gate_exit1_fails_closed(env):
    cmd = script(env, "crash.py", "import sys\nprint('{\"decision\": \"allow\"}')\nsys.stderr.write('Traceback: boom')\nsys.exit(1)\n")
    verdict = await run_command(env, cmd)
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]
    assert "status 1" in verdict.defects[0].message and "boom" in verdict.defects[0].message


async def test_command_gate_missing_binary_fails_closed(env):
    verdict = await run_command(env, "definitely-not-a-real-binary-xyz --check")
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]


async def test_command_gate_timeout_fails_closed_and_kills_the_process(env):
    marker = env[0] / "survived.txt"
    cmd = script(env, "slow.py", f"import time\ntime.sleep(1.5)\nopen({str(marker)!r}, 'w').write('x')\n")
    started = time.monotonic()
    verdict = await run_command(env, cmd, timeout_s=0.4)
    assert time.monotonic() - started < 1.4
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]
    assert "timed out" in verdict.defects[0].message
    await asyncio.sleep(1.8)
    assert not marker.exists()  # the process group was killed, not abandoned


@pytest.mark.parametrize("stdout", ["all good!", "{not json", "[1, 2]", '"allow"', '{"decision": "maybe"}',
                                    '{"decision": "repair", "defects": "lots"}'])
async def test_command_gate_garbage_stdout_fails_closed(env, stdout):
    cmd = script(env, "garbage.py", f"print({stdout!r})\n")
    verdict = await run_command(env, cmd)
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]


async def test_command_gate_receives_context_on_stdin_env_and_cwd(env):
    ws, wf = env
    cmd = script(env, "echo.py", """
import json, os, sys
ctx = json.load(sys.stdin)
seen = {"ctx": ctx, "cwd": os.getcwd(), "wf": os.environ["AGENT_FORGE_WORKFLOW_DIR"],
        "event": os.environ["AGENT_FORGE_EVENT"], "gate": os.environ["AGENT_FORGE_GATE"]}
print(json.dumps({"decision": "allow", "metadata": seen}))
""")
    verdict = await run_command(env, cmd, tool_name="write_file", tool_input={"path": "a.md", "content": "hi"})
    seen = verdict.metadata["verdicts"][0]["metadata"]
    assert Path(seen["cwd"]).resolve() == ws.resolve()
    assert Path(seen["wf"]).resolve() == wf.resolve()
    assert seen["event"] == "PreToolUse" and seen["gate"] == "cmd"
    ctx = seen["ctx"]
    assert ctx["event"] == "PreToolUse" and ctx["hook_event_name"] == "PreToolUse"
    assert ctx["tool_name"] == "write_file" and ctx["tool_input"] == {"path": "a.md", "content": "hi"}
    assert ctx["run_id"] == "r1" and ctx["node_id"] == "draft" and ctx["attempt"] == 2
    assert ctx["config"] == {"level": "strict"}


@pytest.mark.parametrize(
    ("payload", "decision"),
    [
        ({"decision": "block", "reason": "claude-style block"}, Decision.DENY),
        ({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                 "permissionDecisionReason": "destructive"}}, Decision.DENY),
        ({"hookSpecificOutput": {"permissionDecision": "ask"}}, Decision.DENY),
        ({"hookSpecificOutput": {"permissionDecision": "allow"}}, Decision.ALLOW),
        ({"continue": False, "stopReason": "halt"}, Decision.DENY),
        ({"continue": True}, Decision.ALLOW),
        ({"decision": "repair", "defects": [{"code": "A"}]}, Decision.REPAIR),
    ],
)
def test_coerce_verdict_understands_claude_code_hook_output(payload, decision):
    assert coerce_verdict(payload, "g").decision == decision


@pytest.mark.parametrize("payload", [{}, {"defects": [{"code": "A"}]}, {"reason": "looks fine"}])
def test_a_verdict_without_an_explicit_decision_is_not_a_verdict(payload):
    with pytest.raises(ValueError, match="no 'decision'"):
        coerce_verdict(payload, "g")


# ---- python gates ---------------------------------------------------------- #


PY_GATES = '''
import asyncio
from agent_forge.runtime.types import GateVerdict, Defect

def sync_gate(ctx, config):
    if ctx.output.get("ok"):
        return GateVerdict.allow()
    return GateVerdict.repair(reason="sync says fix", defects=[Defect(code=config.get("code", "SYNC"), location=ctx.node_id)])

async def async_gate(ctx, config):
    await asyncio.sleep(0)
    return GateVerdict.deny(reason="async says no")

def dict_gate(ctx, config):
    return {"decision": "repair", "reason": "dict", "defects": [{"code": "DICT", "remediation_action": "do the thing"}]}

def raising_gate(ctx, config):
    raise RuntimeError("evaluator exploded")

def none_gate(ctx, config):
    pass

def slow_gate(ctx, config):
    import time
    time.sleep(2)
    return GateVerdict.allow()
'''


async def run_python(env, func: str, config: dict | None = None, timeout_s: float = 20.0, **ctx_kw) -> GateVerdict:
    evals = env[1] / "evals"
    evals.mkdir(exist_ok=True)
    (evals / "checks.py").write_text(PY_GATES, encoding="utf-8")
    runner, _ = make_runner(env, {HookEvent.PRE_STOP: [
        GateSpec(name="py", type="python", target=f"evals/checks.py:{func}", config=config or {}, timeout_s=timeout_s)]})
    return await runner.run(make_ctx(env, **ctx_kw))


async def test_python_gate_sync(env):
    assert (await run_python(env, "sync_gate", output={"ok": True})).allowed
    verdict = await run_python(env, "sync_gate", {"code": "CUSTOM"}, output={"ok": False})
    assert verdict.decision == Decision.REPAIR and codes(verdict) == ["CUSTOM"] and verdict.defects[0].location == "draft"


async def test_python_gate_async(env):
    verdict = await run_python(env, "async_gate")
    assert verdict.decision == Decision.DENY and "async says no" in verdict.reason
    assert codes(verdict) == ["GATE_DENIED"]  # a deny without defects still yields a work order


async def test_python_gate_dict_return(env):
    verdict = await run_python(env, "dict_gate")
    assert verdict.decision == Decision.REPAIR and codes(verdict) == ["DICT"]
    assert verdict.defects[0].remediation_action == "do the thing"


async def test_python_gate_package_reference(env):
    runner, _ = make_runner(env, {HookEvent.PRE_STOP: [
        GateSpec(name="pkg", type="python", target="agent_forge.runtime.gates:no_placeholder_text")]})
    verdict = await runner.run(make_ctx(env, output={"body": "TODO write this"}))
    assert verdict.decision == Decision.REPAIR and codes(verdict) == ["PLACEHOLDER_TEXT"]


async def test_raising_python_gate_fails_closed(env):
    verdict = await run_python(env, "raising_gate")
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]
    assert "evaluator exploded" in verdict.defects[0].message and verdict.defects[0].remediation_action


async def test_python_gate_returning_none_fails_closed(env):
    verdict = await run_python(env, "none_gate")
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]


async def test_python_gate_timeout_fails_closed(env):
    verdict = await run_python(env, "slow_gate", timeout_s=0.2)
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"] and "timed out" in verdict.reason


async def test_python_gate_missing_target_fails_closed(env):
    runner, _ = make_runner(env, {HookEvent.PRE_STOP: [GateSpec(name="py", type="python", target="evals/nope.py:gate")]})
    verdict = await runner.run(make_ctx(env))
    assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]


async def test_trace_reason_is_redacted(env):
    cmd = script(env, "leak.py", "import sys\nsys.stderr.write('key sk-ant-abcdefghijklmnopqrstuvwx leaked')\nsys.exit(2)\n")
    runner, tracer = make_runner(env, {HookEvent.PRE_STOP: [GateSpec(name="cmd", type="command", target=cmd)]},
                                 policy=Policy(redact_patterns=[r"sk-ant-[A-Za-z0-9]+"]))
    await runner.run(make_ctx(env))
    assert "sk-ant-" not in tracer.events[0]["reason"] and "[REDACTED]" in tracer.events[0]["reason"]


# ---- builtin: required_outputs_exist --------------------------------------- #


async def test_required_outputs_exist(env):
    ws, _ = env
    (ws / "out").mkdir()
    (ws / "out" / "brief.md").write_text("# Brief\nreal content\n")
    arts = {"brief": "out/brief.md"}
    assert (await run_builtin(env, "required_outputs_exist", artifacts=arts)).allowed
    assert (await run_builtin(env, "required_outputs_exist")).allowed  # nothing declared, nothing to require

    (ws / "empty.md").write_text("  \n")
    verdict = await run_builtin(env, "required_outputs_exist", {"paths": ["out/brief.md", "missing.json", "empty.md", "../x"]})
    assert verdict.decision == Decision.REPAIR
    assert {d.location: d.code for d in verdict.defects} == {
        "missing.json": "OUTPUT_MISSING", "empty.md": "OUTPUT_EMPTY", "../x": "OUTPUT_PATH_INVALID"}
    assert "write_file" in verdict.defects[0].remediation_action


async def test_required_outputs_exist_can_use_contract_outputs(env):
    contract = Contract(name="t", required_outputs=[OutputSpec(name="final", path="final.md")],
                        gates={HookEvent.PRE_STOP: [GateSpec(name="required_outputs_exist", config={"use_contract_outputs": True})]})
    verdict = await GateRunner(contract, workflow_dir=env[1]).run(make_ctx(env))
    assert verdict.decision == Decision.REPAIR and verdict.defects[0].location == "final.md"
    (env[0] / "final.md").write_text("done")
    assert (await GateRunner(contract, workflow_dir=env[1]).run(make_ctx(env))).allowed


# ---- builtin: json_schema_valid -------------------------------------------- #

SCHEMA = {"type": "object", "required": ["title", "claims"],
          "properties": {"title": {"type": "string"}, "claims": {"type": "array", "items": {"type": "object", "required": ["id"]}}}}


async def test_json_schema_valid_on_output(env):
    good = {"title": "T", "claims": [{"id": "C1"}]}
    assert (await run_builtin(env, "json_schema_valid", {"schema": SCHEMA}, output=good)).allowed
    verdict = await run_builtin(env, "json_schema_valid", {"schema": SCHEMA}, output={"title": 3, "claims": [{"id": "C1"}, {}]})
    assert verdict.decision == Decision.REPAIR and codes(verdict) == ["SCHEMA_INVALID", "SCHEMA_INVALID"]
    assert {d.location for d in verdict.defects} == {"output#/claims/1", "output#/title"}


async def test_json_schema_valid_on_file_with_schema_path(env):
    ws, wf = env
    (wf / "evals").mkdir()
    (wf / "evals" / "brief.schema.json").write_text(json.dumps(SCHEMA))
    cfg = {"schema_path": "evals/brief.schema.json", "artifact": "brief"}
    arts = {"brief": "brief.json"}
    verdict = await run_builtin(env, "json_schema_valid", cfg, artifacts=arts)
    assert codes(verdict) == ["OUTPUT_MISSING"]
    (ws / "brief.json").write_text("```json\n{}\n```")
    assert codes(await run_builtin(env, "json_schema_valid", cfg, artifacts=arts)) == ["JSON_INVALID"]
    (ws / "brief.json").write_text(json.dumps({"title": "T"}))
    verdict = await run_builtin(env, "json_schema_valid", cfg, artifacts=arts)
    assert codes(verdict) == ["SCHEMA_INVALID"] and "claims" in verdict.defects[0].message
    (ws / "brief.json").write_text(json.dumps({"title": "T", "claims": []}))
    assert (await run_builtin(env, "json_schema_valid", cfg, artifacts=arts)).allowed
    assert (await run_builtin(env, "json_schema_valid", {"schema": SCHEMA, "path": "brief.json"})).allowed


async def test_json_schema_valid_tool_events_and_config_errors(env):
    schema = {"type": "object", "required": ["path"]}
    verdict = await run_builtin(env, "json_schema_valid", {"schema": schema}, HookEvent.PRE_TOOL_USE,
                                tool_name="write_file", tool_input={"content": "x"})
    assert codes(verdict) == ["SCHEMA_INVALID"] and verdict.defects[0].location.startswith("tool_input")
    assert (await run_builtin(env, "json_schema_valid", {"schema": {"type": "array"}}, HookEvent.POST_TOOL_USE,
                              tool_name="search_corpus", tool_output=[])).allowed
    for bad in ({}, {"schema_path": "nope.json"}, {"schema": {"type": "wat"}}, {"schema": SCHEMA, "source": "moon"}):
        verdict = await run_builtin(env, "json_schema_valid", bad, output={})
        assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]


# ---- builtin: forbid_paths ------------------------------------------------- #


async def test_forbid_paths_on_tool_input(env):
    cfg = {"patterns": ["secrets/**", "*.env", "../**"]}

    async def check(path: str) -> GateVerdict:
        return await run_builtin(env, "forbid_paths", cfg, HookEvent.PRE_TOOL_USE, tool_name="write_file",
                                 tool_input={"path": path, "content": "x"})

    assert (await check("out/brief.md")).allowed
    for path in ("secrets/key.txt", "out/../secrets/key.txt", ".env", "../outside.md"):
        verdict = await check(path)
        assert verdict.decision == Decision.DENY and codes(verdict) == ["FORBIDDEN_PATH"], path
        assert verdict.defects[0].location == "tool_input/path"


async def test_forbid_paths_scans_workspace_on_prestop(env):
    ws, _ = env
    (ws / "notes.md").write_text("ok")
    assert (await run_builtin(env, "forbid_paths", {"patterns": ["tmp/**", "*.bak"]})).allowed
    (ws / "tmp").mkdir()
    (ws / "tmp" / "scratch.txt").write_text("x")
    (ws / "old.bak").write_text("x")
    verdict = await run_builtin(env, "forbid_paths", {"patterns": ["tmp/**", "*.bak"], "decision": "repair"})
    assert verdict.decision == Decision.REPAIR and sorted(d.location for d in verdict.defects) == ["old.bak", "tmp/scratch.txt"]
    assert codes(await run_builtin(env, "forbid_paths", {})) == ["GATE_ERROR"]  # patterns are mandatory


# ---- builtin: max_file_size ------------------------------------------------ #


async def test_max_file_size(env):
    ws, _ = env
    (ws / "small.md").write_text("x" * 10)
    assert (await run_builtin(env, "max_file_size", {"max_bytes": 100})).allowed
    (ws / "big.md").write_text("x" * 500)
    verdict = await run_builtin(env, "max_file_size", {"max_bytes": 100})
    assert verdict.decision == Decision.REPAIR and codes(verdict) == ["FILE_TOO_LARGE"]
    assert verdict.defects[0].location == "big.md" and "500 bytes" in verdict.defects[0].message
    assert (await run_builtin(env, "max_file_size", {"max_bytes": 100, "paths": ["small.*"]})).allowed
    assert (await run_builtin(env, "max_file_size", {"max_bytes": 100}, artifacts={"s": "small.md"})).allowed
    # default limit comes from the policy
    verdict = await run_builtin(env, "max_file_size", policy=Policy(max_file_bytes=50))
    assert codes(verdict) == ["FILE_TOO_LARGE"]


async def test_max_file_size_on_pretooluse_content(env):
    async def check(content: str) -> GateVerdict:
        return await run_builtin(env, "max_file_size", {"max_bytes": 20, "decision": "deny"}, HookEvent.PRE_TOOL_USE,
                                 tool_name="write_file", tool_input={"path": "a.md", "content": content})

    assert (await check("short")).allowed
    verdict = await check("é" * 15)  # 30 bytes in UTF-8
    assert verdict.decision == Decision.DENY and verdict.defects[0].location == "a.md"


# ---- builtin: no_secrets --------------------------------------------------- #

FAKE_KEY = "sk-ant-api03-" + "Ab1" * 12


async def test_no_secrets_in_files(env):
    ws, _ = env
    (ws / "brief.md").write_text("Nothing sensitive. The token budget was 4000.\n")
    assert (await run_builtin(env, "no_secrets")).allowed
    (ws / "brief.md").write_text(f"line one\nuse key {FAKE_KEY} here\n")
    (ws / "blob.bin").write_bytes(b"\x00\x01" + FAKE_KEY.encode())
    verdict = await run_builtin(env, "no_secrets")
    assert verdict.decision == Decision.REPAIR and codes(verdict) == ["SECRET_DETECTED"]
    defect = verdict.defects[0]
    assert defect.location == "brief.md:2" and FAKE_KEY not in defect.message and FAKE_KEY not in verdict.model_dump_json()


async def test_no_secrets_denies_tool_calls_and_supports_custom_patterns(env):
    verdict = await run_builtin(env, "no_secrets", event=HookEvent.PRE_TOOL_USE, tool_name="write_file",
                                tool_input={"path": "a.md", "content": "AWS AKIAIOSFODNN7EXAMPLE"})
    assert verdict.decision == Decision.DENY and codes(verdict) == ["SECRET_DETECTED"]
    assert verdict.defects[0].location.startswith("tool_input/content")
    cfg = {"patterns": {"internal_id": r"\bACME-\d{6}\b"}, "replace_defaults": True}
    assert (await run_builtin(env, "no_secrets", cfg, output={"t": FAKE_KEY})).allowed
    verdict = await run_builtin(env, "no_secrets", cfg, output={"t": ["x", "ticket ACME-123456"]})
    assert verdict.decision == Decision.REPAIR and verdict.defects[0].location == "output/t/1:1"
    assert (await run_builtin(env, "no_secrets", {"scan_output": False}, output={"t": FAKE_KEY})).allowed


# ---- builtin: no_placeholder_text ------------------------------------------ #


async def test_no_placeholder_text(env):
    ws, _ = env
    (ws / "brief.md").write_text("# Findings\nSolar capacity grew 24% [C1].\nThe method todo-list was reviewed.\n")
    assert (await run_builtin(env, "no_placeholder_text", artifacts={"brief": "brief.md"}, output={"title": "Findings"})).allowed
    (ws / "brief.md").write_text("# Findings\nTODO: add numbers\nLorem ipsum dolor.\nAs an AI language model, I cannot.\n[insert citation]\n")
    verdict = await run_builtin(env, "no_placeholder_text", artifacts={"brief": "brief.md"})
    assert verdict.decision == Decision.REPAIR and set(codes(verdict)) == {"PLACEHOLDER_TEXT"}
    assert sorted(d.location for d in verdict.defects) == ["brief.md:2", "brief.md:3", "brief.md:4", "brief.md:5"]
    assert all(d.remediation_action for d in verdict.defects)


async def test_no_placeholder_text_output_and_config(env):
    verdict = await run_builtin(env, "no_placeholder_text", output={"body_markdown": "Intro.\n\nTBD"})
    assert verdict.defects[0].location == "output/body_markdown:3"
    cfg = {"patterns": [r"(?i)\bcoming soon\b"], "replace_defaults": True, "decision": "deny"}
    assert (await run_builtin(env, "no_placeholder_text", cfg, output={"b": "TODO"})).allowed
    assert (await run_builtin(env, "no_placeholder_text", cfg, output={"b": "Coming soon"})).decision == Decision.DENY
    many = await run_builtin(env, "no_placeholder_text", {"max_defects": 3}, output={"b": "TODO " * 10})
    assert len(many.defects) == 3


# ---- builtin: immutable_untouched ------------------------------------------ #


async def test_immutable_untouched(env):
    _, wf = env
    (wf / "contract.yaml").write_text("name: t\n")
    (wf / "evals").mkdir()
    (wf / "evals" / "verify.py").write_text("STRICT = True\n")
    manifest = build_manifest(wf, Contract(name="t", immutable_paths=["contract.yaml", "evals/**"]))
    assert set(manifest) == {"contract.yaml", "evals/verify.py"}

    assert (await run_builtin(env, "immutable_untouched", manifest=manifest)).allowed
    assert (await run_builtin(env, "immutable_untouched", extra={"manifest": manifest})).allowed
    no_manifest = await run_builtin(env, "immutable_untouched")
    assert no_manifest.allowed and "not checked" in no_manifest.metadata["verdicts"][0]["reason"]

    (wf / "evals" / "verify.py").write_text("STRICT = False\n")
    (wf / "contract.yaml").unlink()
    verdict = await run_builtin(env, "immutable_untouched", manifest=manifest)
    assert verdict.decision == Decision.DENY
    assert {d.location: d.code for d in verdict.defects} == {
        "contract.yaml": "IMMUTABLE_DELETED", "evals/verify.py": "IMMUTABLE_MODIFIED"}


# ---- builtin: command_succeeds --------------------------------------------- #


async def test_command_succeeds(env):
    ws, _ = env
    (ws / "data.json").write_text('{"a": 1}')
    check = f'"{PY}" -c "import json; json.load(open(\'data.json\'))"'
    assert (await run_builtin(env, "command_succeeds", {"command": check})).allowed
    assert (await run_builtin(env, "command_succeeds", {"command": [PY, "-c", "import sys; sys.exit(3)"], "expect_exit": 3})).allowed

    (ws / "data.json").write_text("{broken")
    verdict = await run_builtin(env, "command_succeeds", {"command": check, "tail_lines": 3})
    assert verdict.decision == Decision.REPAIR and codes(verdict) == ["COMMAND_FAILED"]
    assert "JSONDecodeError" in verdict.defects[0].message and "status 1" in verdict.defects[0].message

    verdict = await run_builtin(env, "command_succeeds", {"command": "echo lint-problem; exit 4", "code": "LINT_FAILED",
                                                          "remediation": "run the formatter", "decision": "deny"})
    assert verdict.decision == Decision.DENY and codes(verdict) == ["LINT_FAILED"]
    assert "lint-problem" in verdict.defects[0].message and verdict.defects[0].remediation_action == "run the formatter"


async def test_command_succeeds_timeout_and_config_errors(env):
    verdict = await run_builtin(env, "command_succeeds", {"command": "sleep 5", "timeout_s": 0.3})
    assert verdict.decision == Decision.REPAIR and codes(verdict) == ["COMMAND_TIMEOUT"]
    for bad in ({}, {"command": "true", "cwd": "../.."}, {"command": "true", "decision": "maybe"}):
        verdict = await run_builtin(env, "command_succeeds", bad)
        assert verdict.decision == Decision.DENY and codes(verdict) == ["GATE_ERROR"]


def test_all_documented_builtins_are_registered():
    expected = {"required_outputs_exist", "json_schema_valid", "forbid_paths", "max_file_size", "no_secrets",
                "no_placeholder_text", "immutable_untouched", "command_succeeds"}
    assert expected <= set(BUILTIN_GATES)
    for name in expected:
        assert "Config:" in (BUILTIN_GATES[name].__doc__ or ""), name
