"""Bounded repair loop: generate -> evaluate -> checkpoint -> keep/discard (offline, fakes only)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from agent_forge.runtime.loop import attempt_output_path, run_bounded_loop
from agent_forge.runtime.state import RunStore, read_trace
from agent_forge.runtime.types import (
    Budget,
    BudgetExceeded,
    Contract,
    Decision,
    Defect,
    GateVerdict,
    HookContext,
    HookEvent,
    LLMResponse,
    NodeSpec,
    Severity,
    TerminalState,
    ToolResult,
    Usage,
    WorkerContext,
)

# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #


def err(code: str, **kw: Any) -> Defect:
    return Defect(code=code, message=f"{code} happened", remediation_action=f"fix {code}", **kw)


def warn(code: str) -> Defect:
    return Defect(code=code, severity=Severity.WARNING)


def repair(*codes: str) -> GateVerdict:
    return GateVerdict.repair(gate="fake", reason="needs work", defects=[err(c) for c in codes])


ALLOW = GateVerdict.allow(gate="fake")


class FakeGates:
    """PreStop verdicts are scripted (last one repeats); OnError always allows unless told otherwise."""

    def __init__(self, script: list[GateVerdict], on_error: GateVerdict | None = None):
        self.script = list(script)
        self.on_error = on_error or GateVerdict.allow(gate="on_error")
        self.calls: list[HookContext] = []

    async def run(self, ctx: HookContext) -> GateVerdict:
        self.calls.append(ctx)
        if ctx.event == HookEvent.ON_ERROR:
            return self.on_error
        return self.script.pop(0) if len(self.script) > 1 else self.script[0]

    def events(self, event: HookEvent) -> list[HookContext]:
        return [c for c in self.calls if c.event == event]


class FakeHarness:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.integrity: list[Defect] = []

    async def call_tool(self, name: str, args: dict[str, Any], *, node_id: str = "", attempt: int = 1) -> ToolResult:
        return ToolResult(ok=True, output=None)

    def verify_integrity(self) -> list[Defect]:
        return list(self.integrity)


class FakeLLM:
    async def complete(self, role, messages, **kw: Any) -> LLMResponse:
        return LLMResponse(text="ok", role=role)


class Out(BaseModel):
    text: str
    n: int = 0


class Env:
    def __init__(self, tmp_path: Path, script: list[GateVerdict], **contract_kw: Any):
        self.store = RunStore.create(tmp_path / "runs", "run-1")
        self.harness = FakeHarness(self.store.workspace)
        self.gates = FakeGates(script)
        self.budget = Budget(cost_cap_usd=10.0)
        self.contract = Contract(name="t", **contract_kw)
        self.node = NodeSpec(id="draft", worker="w:run", artifacts={"draft": "draft.md"})
        self.seen: list[WorkerContext] = []

    async def worker(self, ctx: WorkerContext) -> Any:
        self.seen.append(ctx)
        (ctx.workspace / f"attempt{ctx.attempt}.txt").write_text(f"attempt {ctx.attempt}")
        return Out(text=f"v{ctx.attempt}", n=ctx.attempt)

    async def run(self, worker: Any = None, **kw: Any):
        kw.setdefault("escalate_role", None)
        return await run_bounded_loop(
            worker or self.worker, node=kw.pop("node", self.node), contract=self.contract,
            inputs=kw.pop("inputs", {"inputs": {"q": "x"}}), llm=FakeLLM(), harness=self.harness, gates=self.gates,
            store=self.store, budget=self.budget, workflow_dir=Path("/wf"), **kw,
        )

    def trace(self, kind: str) -> list[dict]:
        return [e for e in read_trace(self.store.trace_path) if e["kind"] == kind]


# --------------------------------------------------------------------------- #
# terminal states
# --------------------------------------------------------------------------- #


async def test_accepted_first_try(tmp_path):
    env = Env(tmp_path, [ALLOW])
    before = env.store.head()
    res = await env.run()

    assert res.state == TerminalState.ACCEPTED and res.reason == "accepted"
    assert res.node_id == "draft"
    assert res.output == {"text": "v1", "n": 1}  # pydantic -> model_dump(mode="json")
    assert len(res.attempts) == 1 and res.attempts[0].kept and res.attempts[0].decision == Decision.ALLOW
    assert res.attempts[0].checkpoint and res.attempts[0].checkpoint == env.store.head() != before
    assert env.seen[0].attempt == 1 and env.seen[0].defects == [] and env.seen[0].previous_output is None
    assert env.seen[0].run_id == "run-1" and env.seen[0].role == "worker"

    rec = env.store.get_node("draft")
    assert rec["status"] == "ACCEPTED" and rec["best_output_attempt"] == 1 and rec["reason"] == "accepted"
    assert env.store.load_node_output("draft") == {"text": "v1", "n": 1}
    assert attempt_output_path(env.store, "draft", 1).exists()


async def test_prestop_hook_context(tmp_path):
    env = Env(tmp_path, [ALLOW])
    await env.run()
    (ctx,) = env.gates.events(HookEvent.PRE_STOP)
    assert ctx.run_id == "run-1" and ctx.node_id == "draft" and ctx.attempt == 1
    assert ctx.workspace == str(env.store.workspace) and ctx.workflow_dir == "/wf"
    assert ctx.output == {"text": "v1", "n": 1} and ctx.artifacts == {"draft": "draft.md"}


async def test_repaired_on_second_attempt_gets_specific_defects(tmp_path):
    env = Env(tmp_path, [repair("CITATION_MISSING"), ALLOW])
    res = await env.run()

    assert res.state == TerminalState.ACCEPTED and len(res.attempts) == 2
    second = env.seen[1]
    assert second.attempt == 2
    assert [d.code for d in second.defects] == ["CITATION_MISSING"]
    assert second.defects[0].remediation_action == "fix CITATION_MISSING"
    assert second.previous_output == {"text": "v1", "n": 1}
    assert res.output == {"text": "v2", "n": 2}
    assert [a.decision for a in res.attempts] == [Decision.REPAIR, Decision.ALLOW]
    assert all(a.kept for a in res.attempts)  # baseline kept, then accepted
    assert res.attempts[0].checkpoint != res.attempts[1].checkpoint


async def test_exhausted_returns_best_kept_output_and_its_defects(tmp_path):
    env = Env(tmp_path, [repair("A", "B"), repair("C"), repair("D", "E", "F")], max_attempts=3)
    res = await env.run()

    assert res.state == TerminalState.EXHAUSTED and res.reason == "max_attempts"
    assert len(res.attempts) == 3 and len(env.seen) == 3
    assert [a.kept for a in res.attempts] == [True, True, False]
    assert res.output == {"text": "v2", "n": 2}
    assert [d.code for d in res.defects] == ["C"]
    assert env.store.load_node_output("draft") == {"text": "v2", "n": 2}
    assert env.store.get_node("draft")["status"] == "EXHAUSTED"


async def test_node_max_attempts_overrides_contract(tmp_path):
    env = Env(tmp_path, [repair("A"), repair("B"), repair("C")], max_attempts=5)
    node = env.node.model_copy(update={"max_attempts": 2})
    res = await env.run(node=node)
    assert res.state == TerminalState.EXHAUSTED and len(res.attempts) == 2


async def test_hard_deny_blocks(tmp_path):
    env = Env(tmp_path, [GateVerdict.deny(gate="policy", reason="forbidden content", defects=[err("FORBIDDEN")])])
    res = await env.run()

    assert res.state == TerminalState.BLOCKED and res.reason == "denied:forbidden content"
    assert len(env.seen) == 1 and not res.attempts[0].kept
    assert [d.code for d in res.defects] == ["FORBIDDEN"]
    assert res.output is None
    assert not (env.store.workspace / "attempt1.txt").exists()  # denied work is discarded


async def test_repair_with_only_warnings_is_still_repair(tmp_path):
    soft = GateVerdict.repair(gate="style", defects=[warn("STYLE")])
    env = Env(tmp_path, [soft, ALLOW])
    res = await env.run()
    assert [a.decision for a in res.attempts] == [Decision.REPAIR, Decision.ALLOW]
    assert res.state == TerminalState.ACCEPTED


# --------------------------------------------------------------------------- #
# stall detection / escalation
# --------------------------------------------------------------------------- #


async def test_stall_without_escalation_blocks(tmp_path):
    env = Env(tmp_path, [repair("B", "A")], max_attempts=5)
    res = await env.run(escalate_role=None)

    assert res.state == TerminalState.BLOCKED and res.reason == "stalled:A,B"
    assert len(res.attempts) == 2
    assert res.output == {"text": "v1", "n": 1}
    assert env.trace("loop.escalate") == []


async def test_stall_when_escalation_role_is_current_role_blocks(tmp_path):
    env = Env(tmp_path, [repair("A")], max_attempts=5)
    res = await env.run(escalate_role="worker")
    assert res.state == TerminalState.BLOCKED and res.reason == "stalled:A" and len(res.attempts) == 2


async def test_stall_escalates_once_then_blocks(tmp_path):
    env = Env(tmp_path, [repair("A")], max_attempts=6)
    res = await env.run(escalate_role="orchestrator")

    assert res.state == TerminalState.BLOCKED and res.reason == "stalled:A"
    assert [c.role for c in env.seen] == ["worker", "worker", "orchestrator"]
    (esc,) = env.trace("loop.escalate")
    assert esc["from_role"] == "worker" and esc["to_role"] == "orchestrator" and esc["attempt"] == 2
    assert env.store.get_node("draft")["role"] == "orchestrator"


async def test_escalation_can_rescue(tmp_path):
    env = Env(tmp_path, [repair("A"), repair("A"), ALLOW], max_attempts=6)
    res = await env.run(escalate_role="orchestrator")
    assert res.state == TerminalState.ACCEPTED and len(res.attempts) == 3
    assert env.seen[2].role == "orchestrator"


# --------------------------------------------------------------------------- #
# keep / discard
# --------------------------------------------------------------------------- #


async def test_worse_attempt_is_discarded(tmp_path):
    env = Env(tmp_path, [repair("A"), repair("B", "C"), repair("D")], max_attempts=2)
    head0 = env.store.head()
    res = await env.run()

    ws = env.store.workspace
    assert (ws / "attempt1.txt").read_text() == "attempt 1"  # kept baseline survives
    assert not (ws / "attempt2.txt").exists()  # worse attempt rolled back
    assert [a.kept for a in res.attempts] == [True, False]
    assert res.attempts[0].checkpoint and res.attempts[1].checkpoint is None
    assert env.store.head() == res.attempts[0].checkpoint != head0
    assert res.output == {"text": "v1", "n": 1}
    # the next attempt would still have been told about the *latest* defects; the audit copy of both exists
    assert attempt_output_path(env.store, "draft", 2).exists()
    (discard,) = env.trace("loop.discard")
    assert discard["attempt"] == 2
    assert len(env.trace("loop.checkpoint")) == 1


async def test_equal_attempt_is_not_kept(tmp_path):
    env = Env(tmp_path, [repair("A"), repair("B"), ALLOW], max_attempts=3)
    res = await env.run()
    assert [a.kept for a in res.attempts] == [True, False, True]
    assert not (env.store.workspace / "attempt2.txt").exists()
    assert (env.store.workspace / "attempt3.txt").exists()


# --------------------------------------------------------------------------- #
# failures
# --------------------------------------------------------------------------- #


async def test_worker_exception_is_counted_and_retried(tmp_path):
    env = Env(tmp_path, [ALLOW])

    async def flaky(ctx: WorkerContext) -> Any:
        if ctx.attempt == 1:
            env.seen.append(ctx)
            (ctx.workspace / "partial.txt").write_text("half done")
            raise RuntimeError("boom")
        return await env.worker(ctx)

    res = await env.run(flaky)

    assert res.state == TerminalState.ACCEPTED and len(res.attempts) == 2
    first = res.attempts[0]
    assert first.decision == Decision.REPAIR and not first.kept and "boom" in first.error
    assert [d.code for d in first.defects] == ["WORKER_ERROR"] and first.defects[0].message == "boom"
    (on_error,) = env.gates.events(HookEvent.ON_ERROR)
    assert on_error.error == "boom" and on_error.node_id == "draft" and on_error.attempt == 1
    assert [d.code for d in env.seen[1].defects] == ["WORKER_ERROR"]
    assert not (env.store.workspace / "partial.txt").exists()


async def test_worker_exception_every_time_stays_bounded(tmp_path):
    env = Env(tmp_path, [ALLOW], max_attempts=3)
    calls = 0

    async def broken(ctx: WorkerContext) -> Any:
        nonlocal calls
        calls += 1
        raise ValueError(f"bad {calls}")

    res = await env.run(broken)
    assert res.state == TerminalState.BLOCKED and res.reason == "stalled:WORKER_ERROR"
    assert calls == 2 and res.output is None


async def test_invalid_worker_output(tmp_path):
    env = Env(tmp_path, [ALLOW], max_attempts=1)

    async def bad(ctx: WorkerContext) -> Any:
        return 42

    res = await env.run(bad)
    assert res.state == TerminalState.EXHAUSTED
    assert [d.code for d in res.defects] == ["WORKER_OUTPUT_INVALID"]
    assert env.gates.events(HookEvent.PRE_STOP) == []


@pytest.mark.parametrize("payload", [{"a": 1}, [1, 2], "plain text"])
async def test_plain_outputs_pass_through(tmp_path, payload):
    env = Env(tmp_path, [ALLOW])

    async def plain(ctx: WorkerContext) -> Any:
        return payload

    res = await env.run(plain)
    assert res.state == TerminalState.ACCEPTED and res.output == payload


async def test_budget_exceeded_blocks_immediately(tmp_path):
    env = Env(tmp_path, [ALLOW], max_attempts=5)

    async def greedy(ctx: WorkerContext) -> Any:
        raise BudgetExceeded("cost_usd", 1.5, 1.0)

    res = await env.run(greedy)
    assert res.state == TerminalState.BLOCKED and res.reason == "budget:cost_usd"
    assert len(res.attempts) == 1 and [d.code for d in res.defects] == ["BUDGET_EXCEEDED"]
    assert env.gates.calls == []  # neither OnError nor PreStop gates run


async def test_integrity_violation_blocks(tmp_path):
    env = Env(tmp_path, [ALLOW])
    env.harness.integrity = [err("IMMUTABLE_MODIFIED", location="evals/verify.py")]
    res = await env.run()

    assert res.state == TerminalState.BLOCKED and res.reason == "integrity"
    assert [d.code for d in res.defects] == ["IMMUTABLE_MODIFIED"]
    assert env.gates.events(HookEvent.PRE_STOP) == []  # gates never get to accept a tampered run
    assert not (env.store.workspace / "attempt1.txt").exists()
    assert not res.attempts[0].kept


async def test_cancellation_propagates(tmp_path):
    env = Env(tmp_path, [ALLOW])

    async def cancelled(ctx: WorkerContext) -> Any:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await env.run(cancelled)
    assert env.store.get_node("draft")["status"] == "RUNNING"


async def test_attempt_cost_is_budget_delta(tmp_path):
    env = Env(tmp_path, [repair("A"), ALLOW])

    async def spender(ctx: WorkerContext) -> Any:
        env.budget.record_usage(Usage(prompt_tokens=10, completion_tokens=5, cost_usd=0.25 * ctx.attempt))
        return {"n": ctx.attempt}

    res = await env.run(spender)
    assert [a.cost_usd for a in res.attempts] == [0.25, 0.5]
    assert [e["cost_usd"] for e in env.trace("loop.attempt.end")] == [0.25, 0.5]


# --------------------------------------------------------------------------- #
# externalised state: crash-resume and idempotency
# --------------------------------------------------------------------------- #


class HardCrash(BaseException):
    """Stands in for the process dying (not an Exception, so the loop cannot swallow it)."""


async def test_crash_resume_continues_at_next_attempt(tmp_path):
    env = Env(tmp_path, [repair("A", "B"), repair("A"), ALLOW], max_attempts=4)

    async def crashes_on_second(ctx: WorkerContext) -> Any:
        if ctx.attempt == 2:
            (ctx.workspace / "half.txt").write_text("torn write")
            raise HardCrash()
        return await env.worker(ctx)

    with pytest.raises(HardCrash):
        await env.run(crashes_on_second)
    rec = env.store.get_node("draft")
    assert rec["status"] == "RUNNING" and len(rec["attempts"]) == 1

    # "new process": fresh store object over the same directory, fresh fakes
    env.store = RunStore.open(tmp_path / "runs", "run-1")
    env.gates = FakeGates([repair("A"), ALLOW])
    env.seen.clear()
    res = await env.run()

    assert res.state == TerminalState.ACCEPTED
    assert [c.attempt for c in env.seen] == [2, 3]  # attempt 1 was not re-run
    resumed = env.seen[0]
    assert [d.code for d in resumed.defects] == ["A", "B"]
    assert resumed.previous_output == {"text": "v1", "n": 1}
    assert not (env.store.workspace / "half.txt").exists()  # torn attempt rolled back to the checkpoint
    assert (env.store.workspace / "attempt1.txt").exists()
    assert [a.attempt for a in res.attempts] == [1, 2, 3]
    (resume,) = env.trace("loop.resume")
    assert resume["next_attempt"] == 2


async def test_resume_from_preseeded_record_respects_bounds_and_stall_state(tmp_path):
    env = Env(tmp_path, [repair("A")], max_attempts=3)
    env.store.set_node(
        "draft", status="RUNNING", role="orchestrator", escalated=True, best_output_attempt=None,
        attempts=[
            {"attempt": 1, "decision": "repair", "defects": [{"code": "A"}]},
            {"attempt": 2, "decision": "repair", "defects": [{"code": "A"}]},
        ],
    )
    res = await env.run(escalate_role="orchestrator")

    assert [c.attempt for c in env.seen] == [3] and env.seen[0].role == "orchestrator"
    assert [d.code for d in env.seen[0].defects] == ["A"]
    assert res.state == TerminalState.BLOCKED and res.reason == "stalled:A"  # third repeat after escalation


async def test_terminal_record_is_idempotent(tmp_path):
    env = Env(tmp_path, [repair("A"), ALLOW])
    first = await env.run()
    calls = len(env.seen)
    head = env.store.head()

    again = await env.run()
    assert len(env.seen) == calls  # worker not invoked
    assert again.model_dump() == first.model_dump()
    assert env.store.head() == head
    assert len(env.trace("loop.terminal")) == 1 and len(env.trace("loop.reused")) == 1


async def test_blocked_record_is_idempotent_too(tmp_path):
    env = Env(tmp_path, [GateVerdict.deny(gate="g", reason="no")])
    first = await env.run()
    again = await env.run()
    assert len(env.seen) == 1 and again.model_dump() == first.model_dump()


async def test_changed_inputs_restart_the_loop(tmp_path):
    env = Env(tmp_path, [ALLOW])
    await env.run(inputs={"inputs": {"q": "one"}})
    res = await env.run(inputs={"inputs": {"q": "two"}})
    # a new round: nothing is carried over, but numbering continues so attempt 1's record and file survive
    assert len(env.seen) == 2 and env.seen[1].attempt == 2 and env.seen[1].defects == []
    assert env.seen[1].previous_output is None
    assert res.state == TerminalState.ACCEPTED and [a.attempt for a in res.attempts] == [1, 2]


# --------------------------------------------------------------------------- #
# trace
# --------------------------------------------------------------------------- #


async def test_trace_events(tmp_path):
    env = Env(tmp_path, [repair("A"), repair("B", "C"), ALLOW], max_attempts=3)
    await env.run()
    kinds = [e["kind"] for e in read_trace(env.store.trace_path) if e["kind"].startswith("loop.")]
    assert kinds == [
        "loop.attempt.start", "loop.checkpoint", "loop.attempt.end",
        "loop.attempt.start", "loop.discard", "loop.attempt.end",
        "loop.attempt.start", "loop.checkpoint", "loop.attempt.end",
        "loop.terminal",
    ]
    ends = env.trace("loop.attempt.end")
    assert [(e["decision"], e["defects"], e["kept"]) for e in ends] == [
        ("repair", ["A"], True), ("repair", ["B", "C"], False), ("allow", [], True),
    ]
    assert all(e["node_id"] == "draft" for e in ends)
    assert env.trace("loop.checkpoint")[0]["sha"]
    (term,) = env.trace("loop.terminal")
    assert term["state"] == "ACCEPTED" and term["reason"] == "accepted" and term["attempts"] == 3
