"""Layer 4: the bounded repair loop.

    generate -> evaluate -> checkpoint -> keep / discard

One node, one loop. The worker generates; deterministic gates (never the worker)
evaluate; the workspace is checkpointed in git only when an attempt is accepted or
is strictly better than the best attempt so far, otherwise it is reset to the last
checkpoint. The loop always ends in one of three terminal states:

    ACCEPTED   every PreStop gate allowed the artifact
    BLOCKED    hard deny, integrity violation, budget exhausted, or stalled
    EXHAUSTED  max_attempts used up while defects remained

Nothing lives only in process memory: after every attempt the node record in
state.json is rewritten and the attempt's output is copied to
``<run_dir>/attempts/<node_id>/<n>.json``, so a crashed run resumes at the next
attempt with the previous defects and output restored, and a finished node is
never re-run.

Design notes
- The evaluation is immutable from the worker's point of view: `verify_integrity()`
  runs before the gates on every attempt and a violation ends the loop.
- An attempt is scored by its number of ERROR-severity defects. The gate's
  `decision` is authoritative (a REPAIR verdict with only warnings still repairs);
  the score is only used for keep/discard.
- The workspace always sits at the best kept checkpoint when a new attempt starts,
  while `WorkerContext.defects` / `previous_output` describe the immediately
  preceding attempt (the specific work order), kept or not.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent_forge.runtime.memory import DecisionLog
from agent_forge.runtime.state import RunStore, atomic_write_text, stable_hash
from agent_forge.runtime.types import (
    LLM,
    AttemptRecord,
    Budget,
    BudgetExceeded,
    Contract,
    Decision,
    Defect,
    Gates,
    HookContext,
    HookEvent,
    LoopResult,
    NodeSpec,
    Severity,
    TerminalState,
    ToolHarness,
    Tracer,
    Worker,
    WorkerContext,
)

__all__ = ["RUNNING", "attempt_output_path", "run_bounded_loop", "serialise_output"]

RUNNING = "RUNNING"
_TERMINAL = {s.value for s in TerminalState}
_UNSET = object()


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def serialise_output(raw: Any) -> tuple[Any, Defect | None]:
    """Turn a worker's return value into a JSON-able payload.

    pydantic model -> ``model_dump(mode="json")``; dict / list / str pass through
    (if they really are JSON-serialisable); anything else is a defect.
    """
    if isinstance(raw, BaseModel):
        return raw.model_dump(mode="json"), None
    if isinstance(raw, (dict, list, str)):
        try:
            json.dumps(raw)
        except (TypeError, ValueError) as exc:
            return None, Defect(
                code="WORKER_OUTPUT_INVALID",
                location="output",
                message=f"worker output is not JSON-serialisable: {exc}",
                remediation_action="Return a pydantic model or plain JSON-able dict/list/str.",
            )
        return raw, None
    return None, Defect(
        code="WORKER_OUTPUT_INVALID",
        location="output",
        message=f"worker returned {type(raw).__name__}; expected a pydantic model, dict, list or str",
        remediation_action="Return a pydantic model or plain JSON-able dict/list/str.",
    )


def attempt_output_path(store: RunStore, node_id: str, attempt: int) -> Path:
    """Audit copy of one attempt's output: <run_dir>/attempts/<node_id>/<n>.json."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", node_id) or "_"
    return store.run_dir / "attempts" / safe / f"{attempt}.json"


def _read_attempt_output(store: RunStore, node_id: str, attempt: int) -> Any:
    path = attempt_output_path(store, node_id, attempt)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _error_count(defects: list[Defect]) -> int:
    return sum(1 for d in defects if d.severity == Severity.ERROR)


def _stall_signature(defects: list[Defect]) -> frozenset[str]:
    """Error defect codes; if a repair verdict carries only warnings, fall back to all codes."""
    errors = frozenset(d.code for d in defects if d.severity == Severity.ERROR)
    return errors or frozenset(d.code for d in defects)


def _codes(defects: list[Defect]) -> list[str]:
    return [d.code for d in defects]


@dataclass
class _LoopState:
    """In-memory mirror of the persisted node record."""

    role: str
    attempts: list[AttemptRecord] = field(default_factory=list)
    best_attempt: int | None = None
    best_errors: int | None = None
    best_output: Any = None
    best_defects: list[Defect] = field(default_factory=list)
    prev_defects: list[Defect] = field(default_factory=list)
    prev_output: Any = None
    last_signature: frozenset[str] | None = None
    escalated: bool = False


@dataclass
class _Outcome:
    """What one attempt produced, before keep/discard is decided."""

    decision: Decision
    defects: list[Defect] = field(default_factory=list)
    output: Any = None
    has_output: bool = False
    error: str | None = None
    terminal_reason: str | None = None  # set when the attempt ends the loop as BLOCKED


# --------------------------------------------------------------------------- #
# the loop
# --------------------------------------------------------------------------- #


async def run_bounded_loop(
    worker: Worker,
    *,
    node: NodeSpec,
    contract: Contract,
    inputs: dict[str, Any],
    llm: LLM,
    harness: ToolHarness,
    gates: Gates,
    store: RunStore,
    budget: Budget,
    tracer: Tracer | None = None,
    workflow_dir: Path | None = None,
    escalate_role: str | None = "orchestrator",
    scope_to_artifacts: bool = False,
    version: str = "",
    context_extra: dict[str, Any] | None = None,
) -> LoopResult:
    """Run `worker` for `node` inside a bounded generate/evaluate/keep-or-discard loop.

    ``version`` identifies the evaluation (the engine passes a hash of the pack manifest and
    contract). It is part of the record key, so a verdict reached under other gates is never
    reused: a changed pack, changed inputs or a forced node start a new *round*.

    Attempts are numbered cumulatively over the whole run and never overwritten: a new round
    (fresh ``max_attempts``) continues the numbering, and the node record keeps every attempt.
    """
    tracer = tracer or store.tracer
    max_attempts = max(1, int(node.max_attempts or contract.max_attempts))
    input_hash = stable_hash({"inputs": inputs, "version": version}) if version else stable_hash(inputs)
    workspace = Path(harness.workspace)
    wf_dir = str(workflow_dir) if workflow_dir is not None else ""

    record = store.get_node(node.id) or {}
    stale = bool(record.get("loop_input_hash")) and record["loop_input_hash"] != input_hash
    loop_state = record.get("loop_state") or record.get("status")
    has_record = isinstance(record.get("attempts"), list)
    has_loop_record = has_record and not stale

    # ---- idempotent resume: a finished node is never re-run ---------------- #
    if has_loop_record and loop_state in _TERMINAL:
        result = _result_from_record(store, node.id, record, loop_state)
        tracer.emit(
            "loop.reused", node_id=node.id, state=result.state.value, reason=result.reason,
            attempts=len(result.attempts),
        )
        return result

    # A node owns exactly the workspace paths it declares; scoping checkpoints/discards to them keeps
    # parallel nodes from committing or wiping each other's in-flight files. Off by default (whole workspace);
    # the engine turns it on for multi-node workflows.
    scope = (sorted(set(node.artifacts.values())) or None) if scope_to_artifacts else None
    decisions = DecisionLog(store.run_dir)
    st = _LoopState(role=node.role)
    round_start = 0  # number of attempts made in earlier rounds; this round may add max_attempts more
    # Set while this node is being reworked after a review: the reviewer's findings. They are the
    # first work order of the round and are handed to the gates of every attempt in it.
    rework: dict[str, Any] | None = None
    if has_loop_record and loop_state == RUNNING:
        rework = record.get("rework") if isinstance(record.get("rework"), dict) else None
        round_start = min(max(int(record.get("round_start") or 0), 0), len(record.get("attempts") or []))
        _restore(st, store, node, record, keep_after=round_start if rework else 0)
        if round_start and round_start == len(st.attempts):
            # A retry round granted by `resume`: the last defects/output stay as the work order, but
            # stall detection and escalation start over.
            st.role, st.escalated, st.last_signature = node.role, False, None
            if rework:
                # The accepted output is what the reviewer objected to: it is no longer "the best so
                # far". The findings are the work order; the old output is shown as the previous one.
                st.prev_defects = [Defect.model_validate(d) for d in rework.get("defects") or []]
        # A crash may have left a half-finished attempt in the workspace: go back to the last checkpoint.
        store.discard_changes(scope)
        tracer.emit(
            "loop.resume", node_id=node.id, next_attempt=len(st.attempts) + 1, role=st.role,
            defects=_codes(st.prev_defects), round_start=round_start,
        )
    else:
        if has_record:
            # Stale record (inputs or pack changed, or the node was forced): nothing is carried over,
            # but the attempt history stays and numbering continues so no attempt file is overwritten.
            st.attempts = _load_attempts(record)
            round_start = len(st.attempts)
            tracer.emit("loop.new_round", node_id=node.id, previous_attempts=round_start,
                        reason="inputs, pack or force changed the evaluation")
        store.init_git()

    def persist(status: str, reason: str = "", defects: list[Defect] | None = None) -> None:
        store.set_node(
            node.id,
            status=status,
            loop_state=status,
            attempts=[a.model_dump(mode="json") for a in st.attempts],
            best_output_attempt=st.best_attempt,
            reason=reason,
            role=st.role,
            escalated=st.escalated,
            defects=[d.model_dump(mode="json") for d in (st.prev_defects if defects is None else defects)],
            max_attempts=max_attempts,
            loop_input_hash=input_hash,
            round_start=round_start,
            rework=rework,
        )
        # Spend must survive a hard crash: the budget snapshot is written with every attempt.
        store.update_state(budget=budget.snapshot())

    def finish(state: TerminalState, reason: str, defects: list[Defect], output: Any = _UNSET) -> LoopResult:
        out = st.best_output if output is _UNSET else output
        persist(state.value, reason, defects)
        tracer.emit(
            "loop.terminal", node_id=node.id, state=state.value, reason=reason, attempts=len(st.attempts),
            defects=_codes(defects), best_output_attempt=st.best_attempt,
        )
        return LoopResult(
            state=state, node_id=node.id, output=out, attempts=list(st.attempts), defects=list(defects),
            reason=reason,
        )

    def best_or_last_defects() -> list[Defect]:
        return list(st.best_defects) if st.best_attempt is not None else list(st.prev_defects)

    def discard(attempt: int, why: str) -> None:
        ok = store.discard_changes(scope)
        tracer.emit("loop.discard", node_id=node.id, attempt=attempt, reason=why, reset=ok)

    def checkpoint(attempt: int, label: str) -> str | None:
        sha = store.checkpoint(f"{node.id}: attempt {attempt} {label}", scope)
        tracer.emit("loop.checkpoint", node_id=node.id, attempt=attempt, sha=sha, label=label)
        return sha

    if not has_loop_record or loop_state != RUNNING:
        persist(RUNNING)  # mark the node as in flight before the first attempt

    # A resumed loop whose last recorded attempt already triggered a stall decision
    # re-evaluates nothing: the decision was persisted (role/escalated) with the attempt.
    while len(st.attempts) - round_start < max_attempts:
        n = len(st.attempts) + 1
        cost_before = budget.cost_usd
        tracer.emit(
            "loop.attempt.start", node_id=node.id, attempt=n, max_attempts=max_attempts, role=st.role,
            defects=_codes(st.prev_defects), attempt_in_round=n - round_start,
        )

        ctx = WorkerContext(
            run_id=store.run_id, node_id=node.id, attempt=n, inputs=inputs, workspace=workspace, llm=llm,
            harness=harness, contract=contract, role=st.role, defects=list(st.prev_defects),
            previous_output=st.prev_output, tracer=tracer,
            # Everything this node has already established or ruled out in this run, not just the last
            # attempt's defects: a retry (or a run resumed later) must not rediscover a rejected idea.
            extra={**(context_extra or {}), "decisions": decisions.read(node_id=node.id),
                   "review_findings": list((rework or {}).get("findings") or [])},
        )
        try:
            outcome = await _run_attempt(
                worker, ctx, node=node, harness=harness, gates=gates, store=store, workflow_dir=wf_dir,
                review_findings=ctx.extra["review_findings"],
            )
        except BudgetExceeded as exc:
            outcome = _Outcome(
                decision=Decision.DENY,
                defects=[
                    Defect(
                        code="BUDGET_EXCEEDED", location=exc.kind, message=str(exc),
                        remediation_action="Raise the budget in the contract or reduce the work.",
                    )
                ],
                error=str(exc),
                terminal_reason=f"budget:{exc.kind}",
            )

        cost = round(max(0.0, budget.cost_usd - cost_before), 6)
        errors = _error_count(outcome.defects)
        sha: str | None = None
        kept = False

        if outcome.terminal_reason is not None or outcome.decision == Decision.DENY:
            discard(n, outcome.terminal_reason or "denied")
        elif outcome.decision == Decision.ALLOW:
            sha, kept = checkpoint(n, "accepted"), True
        elif outcome.has_output and (st.best_errors is None or errors < st.best_errors):
            sha, kept = checkpoint(n, f"kept ({errors} error defects)"), True
        else:
            discard(n, "no output" if not outcome.has_output else "not better than best kept attempt")

        if outcome.has_output:
            atomic_write_text(
                attempt_output_path(store, node.id, n), json.dumps(outcome.output, indent=2, default=str)
            )
        if kept:
            st.best_attempt, st.best_errors = n, errors
            st.best_output, st.best_defects = outcome.output, list(outcome.defects)
            store.save_node_output(node.id, outcome.output)

        st.attempts.append(
            AttemptRecord(
                attempt=n, decision=outcome.decision, defects=outcome.defects, checkpoint=sha, kept=kept,
                error=outcome.error, cost_usd=cost,
            )
        )
        if outcome.decision == Decision.ALLOW and outcome.terminal_reason is None:
            decisions.append("confirmed", f"the output of {node.id} passed every gate on attempt {n}",
                             node_id=node.id, attempt=n, source="runtime", data={"checkpoint": sha})
        elif outcome.defects:
            listed = "; ".join(f"{d.code} at {d.location or '-'}" for d in outcome.defects[:12])
            decisions.append(
                "rejected", f"attempt {n} of {node.id} was rejected: {listed}", node_id=node.id, attempt=n,
                source="runtime",
                data={"decision": outcome.decision.value, "kept": kept,
                      "defects": [{"code": d.code, "location": d.location, "message": d.message[:300]}
                                  for d in outcome.defects[:30]]},
            )
        st.prev_defects = list(outcome.defects)
        if outcome.has_output:
            st.prev_output = outcome.output
        tracer.emit(
            "loop.attempt.end", node_id=node.id, attempt=n, decision=outcome.decision.value,
            defects=_codes(outcome.defects), error_defects=errors, kept=kept, checkpoint=sha, cost_usd=cost,
            error=outcome.error, role=st.role,
        )

        # ---- terminal outcomes ------------------------------------------- #
        if outcome.terminal_reason is not None:
            return finish(TerminalState.BLOCKED, outcome.terminal_reason, outcome.defects)
        if outcome.decision == Decision.ALLOW:
            return finish(TerminalState.ACCEPTED, "accepted", outcome.defects)
        if outcome.decision == Decision.DENY:
            return finish(TerminalState.BLOCKED, "denied", outcome.defects)

        # ---- REPAIR: stall detection, then go round again ------------------ #
        signature = _stall_signature(outcome.defects)
        if st.last_signature is not None and signature == st.last_signature:
            can_escalate = (
                not st.escalated and bool(escalate_role) and escalate_role != st.role
                and n - round_start < max_attempts
            )
            if can_escalate:
                tracer.emit(
                    "loop.escalate", node_id=node.id, attempt=n, from_role=st.role, to_role=escalate_role,
                    codes=sorted(signature),
                )
                st.role, st.escalated = str(escalate_role), True
            elif st.escalated or not escalate_role or escalate_role == st.role:
                reason = "stalled:" + ",".join(sorted(signature))
                return finish(TerminalState.BLOCKED, reason, best_or_last_defects())
        st.last_signature = signature
        persist(RUNNING)

    return finish(TerminalState.EXHAUSTED, "max_attempts", best_or_last_defects())


async def _run_attempt(
    worker: Worker,
    ctx: WorkerContext,
    *,
    node: NodeSpec,
    harness: ToolHarness,
    gates: Gates,
    store: RunStore,
    workflow_dir: str,
    review_findings: list[dict[str, Any]] | None = None,
) -> _Outcome:
    """generate + evaluate for one attempt. BudgetExceeded and CancelledError propagate."""
    workspace = str(harness.workspace)
    error: str | None = None
    extra_defects: list[Defect] = []
    output: Any = None
    has_output = False

    # ---- generate --------------------------------------------------------- #
    try:
        raw = await worker(ctx)
    except BudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - a worker may fail in any way; the loop must stay bounded
        error = f"{type(exc).__name__}: {exc}"
        extra_defects.append(
            Defect(
                code="WORKER_ERROR", location=node.id, message=str(exc) or type(exc).__name__,
                remediation_action="Fix the cause of the exception and produce the required output.",
            )
        )
        on_error = await gates.run(
            HookContext(
                event=HookEvent.ON_ERROR, run_id=store.run_id, node_id=node.id, attempt=ctx.attempt,
                workspace=workspace, workflow_dir=workflow_dir, artifacts=dict(node.artifacts), error=str(exc),
                extra={"exception_type": type(exc).__name__},
            )
        )
        extra_defects.extend(on_error.defects)
        if on_error.decision == Decision.DENY:
            return _Outcome(
                decision=Decision.DENY, defects=extra_defects, error=error,
                terminal_reason=f"denied:{on_error.reason or on_error.gate or 'on_error'}",
            )
    else:
        output, bad = serialise_output(raw)
        if bad is not None:
            extra_defects.append(bad)
        else:
            has_output = True

    # ---- the evaluation itself must be untouched --------------------------- #
    integrity = list(harness.verify_integrity())
    if integrity:
        return _Outcome(
            decision=Decision.DENY, defects=integrity + extra_defects, output=output, has_output=has_output,
            error=error, terminal_reason="integrity",
        )
    if not has_output:
        return _Outcome(decision=Decision.REPAIR, defects=extra_defects, error=error)

    # ---- evaluate: deterministic PreStop gates ----------------------------- #
    verdict = await gates.run(
        HookContext(
            event=HookEvent.PRE_STOP, run_id=store.run_id, node_id=node.id, attempt=ctx.attempt,
            workspace=workspace, workflow_dir=workflow_dir, output=output, artifacts=dict(node.artifacts),
            # Pinned by the runtime, not read back from the workspace: a gate can compare a node's
            # output with what upstream nodes actually handed over, and with the run inputs.
            extra={
                "run_inputs": ctx.inputs.get("inputs", {}) if isinstance(ctx.inputs, dict) else {},
                "upstream": {k: v for k, v in ctx.inputs.items() if k != "inputs"} if isinstance(ctx.inputs, dict) else {},
                # While a node is reworked after a review: the findings it must resolve, so a pack
                # gate can check deterministically that each one was dealt with.
                "review_findings": list(review_findings or []),
            },
        )
    )
    reason = None
    if verdict.decision == Decision.DENY:
        reason = f"denied:{verdict.reason or verdict.gate or 'gate'}"
    return _Outcome(
        decision=verdict.decision, defects=list(verdict.defects), output=output, has_output=True,
        terminal_reason=reason,
    )


# --------------------------------------------------------------------------- #
# persistence helpers
# --------------------------------------------------------------------------- #


def _load_attempts(record: dict[str, Any]) -> list[AttemptRecord]:
    return [AttemptRecord.model_validate(a) for a in record.get("attempts") or []]


def _restore(st: _LoopState, store: RunStore, node: NodeSpec, record: dict[str, Any], keep_after: int = 0) -> None:
    """Rebuild loop state from the node record + per-attempt output files (crash-resume).

    ``keep_after``: only attempts numbered above it may count as "best so far" (a rework round does
    not fall back to the output the reviewer sent back).
    """
    st.attempts = _load_attempts(record)
    st.role = record.get("role") or node.role
    st.escalated = bool(record.get("escalated", False))
    kept = [a for a in st.attempts if a.kept and a.attempt > keep_after]
    best = record.get("best_output_attempt")
    best_rec = next((a for a in kept if a.attempt == best), kept[-1] if kept else None)
    if best_rec is not None:
        st.best_attempt = best_rec.attempt
        st.best_errors = _error_count(best_rec.defects)
        st.best_defects = list(best_rec.defects)
        st.best_output = _read_attempt_output(store, node.id, best_rec.attempt)
        if st.best_output is None:
            st.best_output = store.load_node_output(node.id)
    if st.attempts:
        last = st.attempts[-1]
        st.prev_defects = list(last.defects)
        if last.decision == Decision.REPAIR:
            st.last_signature = _stall_signature(last.defects)
        for a in reversed(st.attempts):  # most recent attempt that actually produced an output
            if attempt_output_path(store, node.id, a.attempt).exists():
                st.prev_output = _read_attempt_output(store, node.id, a.attempt)
                break


def _result_from_record(store: RunStore, node_id: str, record: dict[str, Any], state: str) -> LoopResult:
    best = record.get("best_output_attempt")
    output = None
    if best is not None:
        output = _read_attempt_output(store, node_id, int(best))
        if output is None:
            output = store.load_node_output(node_id)
    return LoopResult(
        state=TerminalState(state),
        node_id=node_id,
        output=output,
        attempts=_load_attempts(record),
        defects=[Defect.model_validate(d) for d in record.get("defects") or []],
        reason=record.get("reason", ""),
    )
