from __future__ import annotations

import asyncio
import http.server
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from agent_forge.runtime.contracts import Policy
from agent_forge.runtime.gates import GateRunner
from agent_forge.runtime.harness import Harness, Tool, ToolError, register_builtin_tools
from agent_forge.runtime.state import FileTracer, read_trace, verify_trace
from agent_forge.runtime.types import (
    ApprovalSpec,
    Budget,
    Contract,
    Decision,
    Defect,
    GateSpec,
    GateVerdict,
    HookContext,
    HookEvent,
    ToolHarness,
)


class RecordingTracer:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def emit(self, kind: str, **data: Any) -> None:
        self.events.append({"kind": kind, **data})

    def kinds(self) -> list[str]:
        return [e["kind"] for e in self.events]

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] == kind]


class StubGates:
    """A Gates implementation that is NOT a GateRunner: the harness must only need `async run(ctx)`."""

    def __init__(self, **verdicts: GateVerdict) -> None:
        self.verdicts = {HookEvent(k): v for k, v in verdicts.items()}
        self.seen: list[HookContext] = []

    async def run(self, ctx: HookContext) -> GateVerdict:
        self.seen.append(ctx)
        return self.verdicts.get(ctx.event, GateVerdict.allow(gate="stub"))

    def events(self) -> list[str]:
        return [c.event.value for c in self.seen]


class Env:
    def __init__(self, tmp_path: Path, *, contract: Contract | None = None, policy: Policy | None = None,
                 gates: Any = None, budget: Budget | None = None, builtins: bool = True, **kw: Any) -> None:
        self.root = tmp_path
        self.ws = tmp_path / "run" / "workspace"
        self.pack = tmp_path / "pack"
        self.outside = tmp_path / "outside"
        for d in (self.ws, self.pack / "evals", self.pack / "corpus", self.outside):
            d.mkdir(parents=True, exist_ok=True)
        (self.pack / "contract.yaml").write_text("name: t\n")
        (self.pack / "evals" / "verify.py").write_text("STRICT = True\n")
        (self.outside / "secret.txt").write_text("TOP SECRET")
        self.tracer = RecordingTracer()
        self.gates = gates if gates is not None else StubGates()
        self.budget = budget or Budget(tool_budget=50)
        self.harness = Harness(
            workspace=self.ws, workflow_dir=self.pack, contract=contract or Contract(name="t"),
            policy=policy or Policy(), gates=self.gates, budget=self.budget, tracer=self.tracer, run_id="r1", **kw,
        )
        if builtins:
            register_builtin_tools(self.harness)

    async def call(self, name: str, args: dict | None = None, **kw: Any):
        return await self.harness.call_tool(name, args or {}, **kw)


def codes(result) -> list[str]:
    return [d.code for d in result.verdict.defects] if result.verdict else []


def probe_tool(calls: list[dict], name: str = "probe", result: Any = None, **kw: Any) -> Tool:
    async def fn(args: dict[str, Any]) -> Any:
        calls.append(args)
        return result if result is not None else {"echo": args}

    return Tool(name, "test tool", {"type": "object", "properties": {"x": {"type": "integer"}}, "additionalProperties": False}, fn, **kw)


# ---- basics ---------------------------------------------------------------- #


async def test_harness_satisfies_protocol_and_roundtrips_files(tmp_path):
    env = Env(tmp_path)
    assert isinstance(env.harness, ToolHarness)
    res = await env.call("write_file", {"path": "out/brief.md", "content": "# Brief\n"}, node_id="draft", attempt=2)
    assert res.ok and res.verdict is None
    assert res.output["path"] == "out/brief.md" and res.output["bytes"] == 8 and len(res.output["sha256"]) == 64
    assert (env.ws / "out" / "brief.md").read_text() == "# Brief\n"
    res = await env.call("write_file", {"path": "out/brief.md", "content": "more\n", "append": True})
    assert res.ok and res.output["bytes"] == 13
    res = await env.call("read_file", {"path": "out/brief.md"})
    assert res.ok and res.output == {"path": "out/brief.md", "content": "# Brief\nmore\n", "bytes": 13, "truncated": False}
    res = await env.call("read_file", {"path": "out/brief.md", "max_bytes": 4})
    assert res.output["content"] == "# Br" and res.output["truncated"] is True
    assert env.gates.events() == ["PreToolUse", "PostToolUse"] * 4
    first = env.gates.seen[0]
    assert (first.run_id, first.node_id, first.attempt, first.tool_name) == ("r1", "draft", 2, "write_file")
    assert first.workspace == str(env.ws.resolve()) and first.workflow_dir == str(env.pack.resolve())
    assert first.tool_input["path"] == "out/brief.md" and "contract.yaml" in first.extra["manifest"]
    assert env.gates.seen[1].tool_output["path"] == "out/brief.md"


async def test_list_dir(tmp_path):
    env = Env(tmp_path)
    (env.ws / "a").mkdir()
    (env.ws / "a" / "x.md").write_text("12345")
    (env.ws / "b.txt").write_text("1")
    (env.ws / ".git").mkdir()
    res = await env.call("list_dir")
    assert res.ok and res.output["path"] == "."
    assert [(e["name"], e["type"]) for e in res.output["entries"]] == [("a", "dir"), ("b.txt", "file")]
    res = await env.call("list_dir", {"path": ".", "recursive": True})
    assert {"name": "x.md", "path": "a/x.md", "type": "file", "size": 5} in res.output["entries"]
    res = await env.call("list_dir", {"path": "workflow:evals"})
    assert [e["path"] for e in res.output["entries"]] == ["workflow:evals/verify.py"]
    res = await env.call("list_dir", {"path": "nope"})
    assert not res.ok and codes(res) == ["DIR_NOT_FOUND"]
    res = await env.call("list_dir", {"path": ".", "recursive": True, "max_entries": 1})
    assert res.output["truncated"] is True and len(res.output["entries"]) == 1


async def test_read_only_roots_are_readable(tmp_path):
    env = Env(tmp_path)
    res = await env.call("read_file", {"path": "workflow:evals/verify.py"})
    assert res.ok and res.output["content"] == "STRICT = True\n" and res.output["path"] == "workflow:evals/verify.py"
    res = await env.call("read_file", {"path": str(env.pack / "contract.yaml")})  # absolute, inside an allowed root
    assert res.ok
    res = await env.call("read_file", {"path": "missing.md"})
    assert not res.ok and codes(res) == ["FILE_NOT_FOUND"] and res.verdict.decision == Decision.REPAIR


# ---- the path boundary ----------------------------------------------------- #


@pytest.mark.parametrize("path", ["../outside/secret.txt", "a/../../outside/secret.txt", "../../../../../../etc/passwd",
                                  "/etc/passwd", "~/.ssh/id_rsa", "workflow:../outside/secret.txt",
                                  "corpus:../../outside/secret.txt", "workflow:/etc/passwd", "bad\x00name"])
async def test_read_escapes_are_blocked(tmp_path, path):
    env = Env(tmp_path)
    with pytest.raises(PermissionError):
        env.harness.resolve_path(path, write=False)
    res = await env.call("read_file", {"path": path})
    assert not res.ok and res.output is None and codes(res) == ["PERMISSION_DENIED"]
    assert res.verdict.decision == Decision.DENY and "TOP SECRET" not in str(res)


async def test_absolute_path_outside_is_blocked_for_read_and_write(tmp_path):
    env = Env(tmp_path)
    target = env.outside / "secret.txt"
    assert codes(await env.call("read_file", {"path": str(target)})) == ["PERMISSION_DENIED"]
    assert codes(await env.call("write_file", {"path": str(target), "content": "pwned"})) == ["PERMISSION_DENIED"]
    assert codes(await env.call("write_file", {"path": str(env.outside / "new.txt"), "content": "pwned"})) == ["PERMISSION_DENIED"]
    assert target.read_text() == "TOP SECRET" and not (env.outside / "new.txt").exists()
    inside = env.ws / "abs.md"  # an absolute path that stays inside the workspace is fine
    assert (await env.call("write_file", {"path": str(inside), "content": "ok"})).ok and inside.read_text() == "ok"


@pytest.mark.parametrize("path", ["../outside/new.txt", "sub/../../outside/new.txt", "../pack/evals/verify.py",
                                  "workflow:evals/verify.py", "corpus:new.md", "~/x", "."])
async def test_write_escapes_are_blocked(tmp_path, path):
    env = Env(tmp_path)
    with pytest.raises(PermissionError):
        env.harness.resolve_path(path, write=True)
    res = await env.call("write_file", {"path": path, "content": "pwned"})
    assert not res.ok and codes(res) == ["PERMISSION_DENIED"]
    assert not (env.outside / "new.txt").exists()
    assert (env.pack / "evals" / "verify.py").read_text() == "STRICT = True\n"
    assert not (env.pack / "corpus" / "new.md").exists()


async def test_symlink_escapes_are_blocked_for_read_and_write(tmp_path):
    env = Env(tmp_path)
    os.symlink(env.outside / "secret.txt", env.ws / "link.txt")          # file symlink -> outside
    os.symlink(env.outside, env.ws / "linkdir", target_is_directory=True)  # dir symlink -> outside
    os.symlink(env.ws / "missing-target", env.ws / "dangling")
    os.symlink(env.outside / "not-yet.txt", env.ws / "dangling_out")     # dangling symlink -> outside
    (env.ws / "real.md").write_text("fine")
    os.symlink(env.ws / "real.md", env.ws / "inner_link.md")             # symlink staying inside is fine

    for path in ("link.txt", "linkdir/secret.txt", "linkdir/../outside/secret.txt"):
        res = await env.call("read_file", {"path": path})
        assert not res.ok and codes(res) == ["PERMISSION_DENIED"], path
    for path in ("link.txt", "linkdir/new.txt", "linkdir/deep/new.txt", "dangling_out"):
        res = await env.call("write_file", {"path": path, "content": "pwned"})
        assert not res.ok and codes(res) == ["PERMISSION_DENIED"], path
    assert (env.outside / "secret.txt").read_text() == "TOP SECRET"
    assert sorted(p.name for p in env.outside.iterdir()) == ["secret.txt"]

    assert (await env.call("read_file", {"path": "inner_link.md"})).output["content"] == "fine"
    assert (await env.call("write_file", {"path": "inner_link.md", "content": "edited"})).ok
    assert (env.ws / "real.md").read_text() == "edited"
    assert (await env.call("write_file", {"path": "dangling", "content": "x"})).ok  # resolves inside the workspace


async def test_symlink_escape_inside_readonly_roots_is_blocked(tmp_path):
    env = Env(tmp_path)
    os.symlink(env.outside / "secret.txt", env.pack / "corpus" / "leak.md")
    res = await env.call("read_file", {"path": "corpus:leak.md"})
    assert not res.ok and codes(res) == ["PERMISSION_DENIED"]
    res = await env.call("search_corpus", {"query": "secret"})
    assert res.ok and res.output == []  # a link leading out of the corpus is not part of the corpus


async def test_immutable_and_git_paths_are_never_writable(tmp_path):
    """In-place run (workspace == workflow pack): immutable globs are judged relative to the workflow dir."""
    pack = tmp_path / "pack"
    (pack / "evals").mkdir(parents=True)
    (pack / "contract.yaml").write_text("name: t\n")
    (pack / "evals" / "verify.py").write_text("STRICT = True\n")
    contract = Contract(name="t", immutable_paths=["contract.yaml", "evals/**", "golden/*.json"])
    harness = Harness(workspace=pack, workflow_dir=pack, contract=contract, policy=Policy(), gates=StubGates(),
                      budget=Budget(), tracer=RecordingTracer())
    register_builtin_tools(harness)
    for path in ("contract.yaml", "evals/verify.py", "evals/deep/new.py", "golden/a.json", "x/../evals/verify.py",
                 ".git/hooks/pre-commit", "sub/../.git/config"):
        res = await harness.call_tool("write_file", {"path": path, "content": "pwned"})
        assert not res.ok and codes(res) == ["PERMISSION_DENIED"], path
    assert (pack / "contract.yaml").read_text() == "name: t\n"
    assert (pack / "evals" / "verify.py").read_text() == "STRICT = True\n"
    assert not (pack / "evals" / "deep").exists() and not (pack / "golden").exists() and not (pack / ".git").exists()
    res = await harness.call_tool("write_file", {"path": "evals/verify.py", "content": "x"})
    assert "immutable" in res.error
    assert (await harness.call_tool("write_file", {"path": "golden/notes.md", "content": "x"})).ok
    assert harness.verify_integrity() == []


async def test_git_dir_is_never_writable_in_a_normal_workspace(tmp_path):
    env = Env(tmp_path)
    for path in (".git/hooks/pre-commit", "a/../.git/config", ".git"):
        res = await env.call("write_file", {"path": path, "content": "x"})
        assert not res.ok and codes(res) == ["PERMISSION_DENIED"], path
    assert not (env.ws / ".git").exists()


async def test_workflow_dir_nested_in_workspace_stays_read_only(tmp_path):
    ws = tmp_path / "ws"
    pack = ws / "pack"
    (pack / "evals").mkdir(parents=True)
    (pack / "notes.md").write_text("pack notes")
    harness = Harness(workspace=ws, workflow_dir=pack, contract=Contract(name="t"), policy=Policy(), gates=StubGates(),
                      budget=Budget(), tracer=RecordingTracer())
    register_builtin_tools(harness)
    res = await harness.call_tool("write_file", {"path": "pack/notes.md", "content": "x"})
    assert not res.ok and "read-only" in res.error and (pack / "notes.md").read_text() == "pack notes"
    assert (await harness.call_tool("read_file", {"path": "pack/notes.md"})).ok


async def test_contract_and_policy_forbidden_path_patterns(tmp_path):
    contract = Contract(name="t", forbidden_actions=["write:drafts/*", "read:*.pem"])
    env = Env(tmp_path, contract=contract, policy=Policy(forbidden_actions=["write:*.env"]))
    (env.ws / "key.pem").write_text("k")
    res = await env.call("write_file", {"path": "drafts/a.md", "content": "x"})
    assert not res.ok and "forbidden by 'write:drafts/*'" in res.error
    res = await env.call("write_file", {"path": "x/../drafts/a.md", "content": "x"})  # judged by where it lands
    assert not res.ok and "write:drafts/*" in res.error
    assert "write:*.env" in (await env.call("write_file", {"path": "cfg/.env", "content": "x"})).error
    assert "read:*.pem" in (await env.call("read_file", {"path": "key.pem"})).error
    assert (await env.call("write_file", {"path": "final/a.md", "content": "x"})).ok


async def test_max_file_bytes_enforced_on_write(tmp_path):
    env = Env(tmp_path, policy=Policy(max_file_bytes=10))
    assert (await env.call("write_file", {"path": "a.txt", "content": "x" * 10})).ok
    res = await env.call("write_file", {"path": "b.txt", "content": "x" * 11})
    assert not res.ok and codes(res) == ["FILE_TOO_LARGE"] and res.verdict.decision == Decision.REPAIR
    assert not (env.ws / "b.txt").exists()
    res = await env.call("write_file", {"path": "a.txt", "content": "y", "append": True})
    assert not res.ok and codes(res) == ["FILE_TOO_LARGE"] and (env.ws / "a.txt").read_text() == "x" * 10
    res = await env.call("write_file", {"path": "c.txt", "content": "é" * 6})  # 12 bytes: counted in bytes, not chars
    assert codes(res) == ["FILE_TOO_LARGE"]


# ---- pipeline steps 1-3 ---------------------------------------------------- #


async def test_unknown_not_allowed_and_forbidden_tools(tmp_path):
    calls: list[dict] = []
    contract = Contract(name="t", allowed_tools=["read_file", "shell", "probe"], forbidden_actions=["tool:sh*"])
    env = Env(tmp_path, contract=contract, policy=Policy(forbidden_actions=["tool:pro*"]))
    env.harness.register(probe_tool(calls))
    env.harness.register(probe_tool(calls, name="shell"))
    assert codes(await env.call("nope")) == ["TOOL_UNKNOWN"]
    assert codes(await env.call("write_file", {"path": "a", "content": "b"})) == ["TOOL_NOT_ALLOWED"]
    assert codes(await env.call("shell")) == ["TOOL_FORBIDDEN"]      # forbidden by the contract
    assert codes(await env.call("probe")) == ["TOOL_FORBIDDEN"]      # forbidden by the policy
    assert calls == [] and env.gates.seen == [] and env.budget.tool_calls == 0
    assert [s["function"]["name"] for s in env.harness.tool_specs()] == ["read_file"]
    spec = env.harness.tool_specs()[0]
    assert spec["type"] == "function" and spec["function"]["parameters"]["required"] == ["path"]


@pytest.mark.parametrize("args", [{}, {"path": 3, "content": "x"}, {"path": "a", "content": "x", "mode": "777"},
                                  {"path": "", "content": "x"}, ["a"], "a"])
async def test_invalid_arguments_are_rejected_before_budget_and_gates(tmp_path, args):
    env = Env(tmp_path)
    res = await env.harness.call_tool("write_file", args)
    assert not res.ok and set(codes(res)) == {"TOOL_ARGS_INVALID"} and res.verdict.decision == Decision.REPAIR
    assert env.budget.tool_calls == 0 and env.gates.seen == []


async def test_tool_budget_exhaustion(tmp_path):
    calls: list[dict] = []
    env = Env(tmp_path, budget=Budget(tool_budget=2))
    env.harness.register(probe_tool(calls))
    assert (await env.call("probe", {"x": 1})).ok and (await env.call("probe", {"x": 2})).ok
    res = await env.call("probe", {"x": 3})
    assert not res.ok and codes(res) == ["TOOL_BUDGET_EXCEEDED"] and res.verdict.decision == Decision.DENY
    assert "tool_calls budget exceeded" in res.error
    assert len(calls) == 2 and env.budget.tool_calls == 2
    assert env.gates.events().count("PreToolUse") == 2  # the third call never reached a gate


# ---- pipeline steps 4-6 ---------------------------------------------------- #


@pytest.mark.parametrize("decision", ["deny", "repair"])
async def test_pretooluse_non_allow_prevents_execution(tmp_path, decision):
    calls: list[dict] = []
    verdict = GateVerdict(decision=Decision(decision), gate="guard", reason="not this",
                          defects=[Defect(code="GUARD_1", remediation_action="do something else")])
    env = Env(tmp_path, gates=StubGates(PreToolUse=verdict))
    env.harness.register(probe_tool(calls))
    res = await env.call("probe", {"x": 1})
    assert calls == []  # the tool function was never called
    assert not res.ok and res.output is None and res.verdict.decision == Decision(decision) and codes(res) == ["GUARD_1"]
    assert env.gates.events() == ["PreToolUse"]
    res = await env.call("write_file", {"path": "a.md", "content": "x"})
    assert not res.ok and not (env.ws / "a.md").exists()


async def test_posttooluse_repair_flips_ok_but_keeps_output(tmp_path):
    calls: list[dict] = []
    verdict = GateVerdict.repair(gate="post", reason="output unusable", defects=[Defect(code="POST_1")])
    env = Env(tmp_path, gates=StubGates(PostToolUse=verdict))
    env.harness.register(probe_tool(calls, result={"rows": [1, 2]}))
    res = await env.call("probe", {"x": 1})
    assert calls == [{"x": 1}]
    assert res.ok is False and res.output == {"rows": [1, 2]}
    assert res.verdict.decision == Decision.REPAIR and codes(res) == ["POST_1"] and "output unusable" in res.error
    assert env.gates.seen[-1].tool_output == {"rows": [1, 2]}


async def test_tool_exception_triggers_onerror_and_does_not_raise(tmp_path):
    env = Env(tmp_path)

    async def boom(args):
        raise RuntimeError("disk on fire")

    env.harness.register(Tool("boom", "fails", {"type": "object"}, boom))
    res = await env.call("boom", node_id="n1")
    assert not res.ok and res.output is None and "RuntimeError: disk on fire" in res.error
    assert codes(res) == ["TOOL_ERROR"] and res.verdict.decision == Decision.REPAIR
    assert env.gates.events() == ["PreToolUse", "OnError"]
    on_error = env.gates.seen[-1]
    assert on_error.error == "RuntimeError: disk on fire" and on_error.tool_name == "boom" and on_error.node_id == "n1"


async def test_onerror_verdict_is_merged_into_the_result(tmp_path):
    deny = GateVerdict.deny(gate="circuit_breaker", reason="stop the run", defects=[Defect(code="CIRCUIT_OPEN")])
    env = Env(tmp_path, gates=StubGates(OnError=deny))

    def boom(args):  # sync tools are supported too
        raise ToolError("UPSTREAM_DOWN", "service unavailable", "try later")

    env.harness.register(Tool("boom", "fails", {"type": "object"}, boom))
    res = await env.call("boom")
    assert not res.ok and res.verdict.decision == Decision.DENY and codes(res) == ["UPSTREAM_DOWN", "CIRCUIT_OPEN"]


async def test_tool_timeout_is_a_result_not_an_exception(tmp_path):
    env = Env(tmp_path)

    async def slow(args):
        await asyncio.sleep(5)

    env.harness.register(Tool("slow", "slow", {"type": "object"}, slow, timeout_s=0.1))
    res = await env.call("slow")
    assert not res.ok and codes(res) == ["TOOL_TIMEOUT"] and "timed out after 0.1s" in res.error
    assert env.gates.events() == ["PreToolUse", "OnError"]


async def test_broken_gate_layer_fails_closed(tmp_path):
    calls: list[dict] = []

    class Exploding:
        async def run(self, ctx):
            raise RuntimeError("gate layer down")

    env = Env(tmp_path, gates=Exploding())
    env.harness.register(probe_tool(calls))
    res = await env.call("probe")
    assert calls == [] and not res.ok and codes(res) == ["GATE_ERROR"] and res.verdict.decision == Decision.DENY

    class WrongType:
        async def run(self, ctx):
            return True

    env = Env(tmp_path / "b", gates=WrongType())
    env.harness.register(probe_tool(calls))
    assert codes(await env.call("probe")) == ["GATE_ERROR"] and calls == []


async def test_sync_tool_and_register_validation(tmp_path):
    env = Env(tmp_path, builtins=False)
    env.harness.register(Tool("add", "adds", {"type": "object", "required": ["a"]}, lambda args: args["a"] + 1))
    assert (await env.call("add", {"a": 1})).output == 2
    with pytest.raises(ValueError, match="invalid tool name"):
        env.harness.register(Tool("bad name!", "", {"type": "object"}, lambda a: a))
    with pytest.raises(ValueError, match="invalid input_schema"):
        env.harness.register(Tool("bad_schema", "", {"type": "nonsense"}, lambda a: a))


# ---- human approval -------------------------------------------------------- #


async def test_approval_required_tool_is_held_then_runs_after_approve(tmp_path):
    calls: list[dict] = []
    contract = Contract(name="t", approval=ApprovalSpec(required=True, high_consequence_tools=["publish"]))
    env = Env(tmp_path, contract=contract)
    env.harness.register(probe_tool(calls, name="publish"))

    res = await env.call("publish", {"x": 1}, node_id="ship", attempt=1)
    assert calls == [] and not res.ok and codes(res) == ["APPROVAL_REQUIRED"] and res.verdict.decision == Decision.DENY
    assert env.budget.tool_calls == 0 and env.gates.seen == []  # held calls cost nothing and reach no gate
    requested = env.tracer.of("approval.requested")
    assert len(requested) == 1 and requested[0]["tool"] == "publish" and requested[0]["node_id"] == "ship"
    assert env.harness.pending_approvals[0]["tool"] == "publish"

    env.harness.approve("publish")
    res = await env.call("publish", {"x": 1})
    assert res.ok and calls == [{"x": 1}] and env.harness.pending_approvals == []
    assert len(env.tracer.of("approval.requested")) == 1

    env.harness.revoke("publish")
    assert codes(await env.call("publish", {"x": 2})) == ["APPROVAL_REQUIRED"]


async def test_policy_require_approval_globs_and_preapproval(tmp_path):
    calls: list[dict] = []
    policy = Policy(require_approval_for=["send_*", "write_file"])
    env = Env(tmp_path, policy=policy, approved_tools=["send_email"])
    for name in ("send_email", "send_sms"):
        env.harness.register(probe_tool(calls, name=name))
    assert (await env.call("send_email", {"x": 1})).ok                       # pre-approved at construction
    assert codes(await env.call("send_sms", {"x": 1})) == ["APPROVAL_REQUIRED"]
    res = await env.call("write_file", {"path": "a.md", "content": "x"})
    assert codes(res) == ["APPROVAL_REQUIRED"] and not (env.ws / "a.md").exists()
    assert "policy.require_approval_for" in env.tracer.of("approval.requested")[-1]["rule"]
    assert len(calls) == 1


# ---- tracing --------------------------------------------------------------- #


async def test_trace_events_sizes_and_redaction(tmp_path):
    secret = "sk-ant-api03-" + "Zz9" * 10
    env = Env(tmp_path, policy=Policy(redact_patterns=[r"sk-ant-[A-Za-z0-9\-]+"]))
    body = f"key={secret}\n" + "lorem " * 200
    res = await env.call("write_file", {"path": "notes.md", "content": body}, node_id="n1", attempt=3)
    assert res.ok
    await env.call("read_file", {"path": "notes.md"})
    await env.call("read_file", {"path": f"../{secret}"})
    assert env.tracer.kinds() == ["tool.requested", "tool.result"] * 3
    req, result = env.tracer.events[0], env.tracer.events[1]
    assert (req["tool"], req["node_id"], req["attempt"]) == ("write_file", "n1", 3)
    assert len(req["args"]["content"]) < 260 and "chars)" in req["args"]["content"]
    assert result["ok"] is True and result["duration_ms"] >= 0 and result["output_bytes"] > 0
    assert result["decision"] == "allow" and result["defect_codes"] == []
    read_result = env.tracer.events[3]
    assert read_result["output_bytes"] > 1000 and "output" not in read_result  # size, never the content
    failed = env.tracer.events[5]
    assert failed["ok"] is False and failed["defect_codes"] == ["PERMISSION_DENIED"] and failed["decision"] == "deny"
    dumped = str(env.tracer.events)
    assert secret not in dumped and "[REDACTED]" in dumped and "lorem " * 50 not in dumped


async def test_works_with_real_filetracer_and_gaterunner(tmp_path):
    """End to end with the real layers: a builtin PreToolUse gate stops a secret reaching disk."""
    pack, ws = tmp_path / "pack", tmp_path / "ws"
    pack.mkdir()
    contract = Contract(name="t", gates={
        HookEvent.PRE_TOOL_USE: [GateSpec(name="no_secrets", matcher="^write_file$"),
                                 GateSpec(name="integrity", target="immutable_untouched")],
        HookEvent.POST_TOOL_USE: [GateSpec(name="size", target="max_file_size", config={"max_bytes": 64}, matcher="write_file")],
    })
    (pack / "contract.yaml").write_text("name: t\n")
    tracer = FileTracer(tmp_path / "trace.jsonl", "r1")
    policy = Policy(redact_patterns=[r"AKIA[0-9A-Z]{16}"])
    runner = GateRunner(contract, workflow_dir=pack, policy=policy, tracer=tracer)
    harness = Harness(workspace=ws, workflow_dir=pack, contract=contract, policy=policy, gates=runner,
                      budget=Budget(tool_budget=10), tracer=tracer, run_id="r1")
    register_builtin_tools(harness)

    res = await harness.call_tool("write_file", {"path": "a.md", "content": "token AKIAIOSFODNN7EXAMPLE"}, node_id="n")
    assert not res.ok and codes(res) == ["SECRET_DETECTED"] and not (ws / "a.md").exists()
    assert (await harness.call_tool("write_file", {"path": "a.md", "content": "clean"})).ok
    res = await harness.call_tool("write_file", {"path": "big.md", "content": "x" * 100})
    assert not res.ok and codes(res) == ["FILE_TOO_LARGE"] and res.output["bytes"] == 100  # PostToolUse: output kept
    (pack / "contract.yaml").write_text("name: t\nmax_attempts: 99\n")  # someone weakens the contract mid-run
    res = await harness.call_tool("read_file", {"path": "a.md"})
    assert not res.ok and codes(res) == ["IMMUTABLE_MODIFIED"] and res.verdict.decision == Decision.DENY
    assert [d.code for d in harness.verify_integrity()] == ["IMMUTABLE_MODIFIED"]

    ok, _ = verify_trace(tmp_path / "trace.jsonl")
    assert ok
    kinds = [e["kind"] for e in read_trace(tmp_path / "trace.jsonl")]
    assert kinds[:3] == ["tool.requested", "gate.verdict", "gate.verdict"] and "tool.result" in kinds
    assert "AKIAIOSFODNN7EXAMPLE" not in (tmp_path / "trace.jsonl").read_text()


async def test_verify_integrity(tmp_path):
    env = Env(tmp_path)
    assert env.harness.verify_integrity() == []
    (env.pack / "evals" / "verify.py").write_text("STRICT = False\n")
    (env.pack / "contract.yaml").unlink()
    assert {d.location: d.code for d in env.harness.verify_integrity()} == {
        "contract.yaml": "IMMUTABLE_DELETED", "evals/verify.py": "IMMUTABLE_MODIFIED"}
    explicit = Env(tmp_path / "b", manifest={"ghost.py": "0" * 64})
    assert [d.code for d in explicit.harness.verify_integrity()] == ["IMMUTABLE_DELETED"]


# ---- search_corpus --------------------------------------------------------- #

SOLAR = """# Solar power growth

Global solar capacity grew 24% in 2023, reaching 1.4 terawatts according to the agency report.

Costs for photovoltaic modules have fallen steadily over the last decade.
"""
WIND = """Wind energy outlook

Offshore wind capacity additions slowed in 2023 because of supply chain costs.
"""


async def test_search_corpus_returns_verbatim_excerpts(tmp_path):
    env = Env(tmp_path)
    corpus = env.pack / "corpus"
    (corpus / "energy").mkdir()
    (corpus / "energy" / "solar-2023.md").write_text(SOLAR)
    (corpus / "wind.txt").write_text(WIND)
    (corpus / "cooking.md").write_text("# Bread\n\nKnead the dough for ten minutes.\n")
    (corpus / "data.csv").write_text("solar,capacity,2023\n")

    res = await env.call("search_corpus", {"query": "How much did solar capacity grow in 2023?"})
    assert res.ok and [r["id"] for r in res.output] == ["energy-solar-2023", "wind"]
    top = res.output[0]
    assert set(top) >= {"id", "title", "path", "excerpt"}
    assert top["title"] == "Solar power growth" and top["path"] == "corpus:energy/solar-2023.md"
    assert top["excerpt"] == "Global solar capacity grew 24% in 2023, reaching 1.4 terawatts according to the agency report."
    assert top["excerpt"] in SOLAR and res.output[1]["excerpt"] in WIND  # quotable verbatim
    assert res.output[1]["title"] == "Wind energy outlook"

    read = await env.call("read_file", {"path": top["path"]})  # the returned path is directly readable
    assert read.ok and read.output["content"] == SOLAR
    assert (await env.call("search_corpus", {"query": "solar capacity", "max_results": 1})).output[0]["id"] == "energy-solar-2023"
    assert (await env.call("search_corpus", {"query": "quantum chromodynamics"})).output == []
    assert (await env.call("search_corpus", {"query": "the of"})).output == []


async def test_search_corpus_windows_long_paragraphs_and_custom_dir(tmp_path):
    env = Env(tmp_path, builtins=False)
    corpus = tmp_path / "elsewhere"
    corpus.mkdir()
    long_para = ("filler word " * 80) + "the zebra crossing statute applies " + ("more filler " * 80)
    (corpus / "law.md").write_text(long_para)
    register_builtin_tools(env.harness, corpus_dir=corpus)
    res = await env.call("search_corpus", {"query": "zebra statute", "excerpt_chars": 120})
    excerpt = res.output[0]["excerpt"]
    assert len(excerpt) <= 120 and "zebra" in excerpt and excerpt in long_para
    assert (await env.call("read_file", {"path": "corpus:law.md"})).ok


async def test_search_corpus_without_corpus_dir(tmp_path):
    env = Env(tmp_path, builtins=False)
    register_builtin_tools(env.harness, corpus_dir=tmp_path / "no-such-dir")
    res = await env.call("search_corpus", {"query": "anything"})
    assert not res.ok and codes(res) == ["CORPUS_MISSING"]


# ---- fetch_url ------------------------------------------------------------- #


async def test_fetch_url_refused_when_network_disabled(tmp_path):
    env = Env(tmp_path)  # default policy: empty allowlist
    res = await env.call("fetch_url", {"url": "https://example.org/"})
    assert not res.ok and codes(res) == ["NETWORK_DISABLED"] and res.verdict.decision == Decision.DENY
    assert env.gates.seen == [] and env.budget.tool_calls == 0  # refused before budget and gates
    assert "fetch_url" not in [s["function"]["name"] for s in env.harness.tool_specs()]


@pytest.mark.parametrize(
    ("url", "code"),
    [
        ("https://evil.example.com/x", "NETWORK_FORBIDDEN"),           # not on the allowlist
        ("https://blocked.allowed.test/x", "NETWORK_FORBIDDEN"),       # allowlisted, but forbidden by the contract
        ("file:///etc/passwd", "URL_INVALID"),
        ("ftp://allowed.test/x", "URL_INVALID"),
        ("https://user:pw@allowed.test/x", "URL_INVALID"),
        ("https:///nohost", "URL_INVALID"),
        ("http://127.0.0.1:9/x", "NETWORK_FORBIDDEN"),                 # allowlisted literal, but a loopback address
        ("http://localhost:9/x", "NETWORK_FORBIDDEN"),
    ],
)
async def test_fetch_url_policy_checks(tmp_path, url, code):
    contract = Contract(name="t", forbidden_actions=["network:blocked.*"])
    policy = Policy(network_allowlist=["*.allowed.test", "allowed.test", "127.0.0.1", "localhost"])
    env = Env(tmp_path, contract=contract, policy=policy)
    res = await env.call("fetch_url", {"url": url})
    assert not res.ok and codes(res) == [code] and res.verdict.decision == Decision.DENY


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{self.server.server_address[1]}/page")
            self.end_headers()
            return
        if self.path == "/missing":
            self.send_error(404)
            return
        body = ("hello from the test server " * 20).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_server(monkeypatch):
    for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("no_proxy", "*")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


async def test_fetch_url_get_size_cap_and_guarded_redirect(tmp_path, local_server):
    policy = Policy(network_allowlist=["127.0.0.1"], allow_private_network=True, max_fetch_bytes=100)
    env = Env(tmp_path, policy=policy)
    assert "fetch_url" in [s["function"]["name"] for s in env.harness.tool_specs()]
    res = await env.call("fetch_url", {"url": f"{local_server}/page"})
    assert res.ok and res.output["status"] == 200 and res.output["content_type"].startswith("text/plain")
    assert res.output["text"].startswith("hello from the test server") and res.output["bytes"] == 100
    assert res.output["truncated"] is True
    assert (await env.call("fetch_url", {"url": f"{local_server}/page", "max_bytes": 5})).output["text"] == "hello"
    res = await env.call("fetch_url", {"url": f"{local_server}/missing"})
    assert not res.ok and codes(res) == ["FETCH_FAILED"] and "404" in res.error
    # an allowed host may not bounce the request to a host that is not allowlisted
    res = await env.call("fetch_url", {"url": f"{local_server}/redirect"})
    assert not res.ok and codes(res) == ["NETWORK_FORBIDDEN"] and "localhost" in res.error
