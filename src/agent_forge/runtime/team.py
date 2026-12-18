"""Team harness: delegation briefs, clean-context review with bounded rework, and human checkpoints.

Three small mechanisms, all enforced by the runtime rather than by prompt wording:

* **Delegation brief.** A node's task statement (``NodeSpec.brief``) reaches the worker as
  ``ctx.extra["brief"]`` and is part of the audit record.
* **Review node** (``kind: review``). It depends on exactly the nodes it reviews, receives no run
  input it did not declare, and runs under a different model role than the authors. Its own output
  goes through its own gates first (a pack should check there that findings are grounded). A
  *blocking* finding then re-opens the reviewed node: the finding becomes a defect in that node's
  repair loop, the node's deterministic gates run again on the reworked output, and the reviewer
  looks again. ``max_review_rounds`` bounds this; findings that survive it block the run.
* **Checkpoint** (``checkpoint: true``). A human approves the node's accepted output before any
  dependent node runs. The approval is bound to the output hash, so reworked output needs a new one.

Nothing here lets a model overrule a gate: a reviewer can only send work back, never accept it.
"""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from .state import RunStore, now_iso
from .types import Defect, NodeSpec, ReviewFinding, ReviewReport

__all__ = [
    "CHANGES_REQUESTED",
    "REVIEW_FINDING",
    "checkpoint_status",
    "findings_to_defects",
    "parse_review",
    "pending_checkpoints",
    "record_checkpoint",
    "render_brief",
    "reopen_for_rework",
    "review_problems",
    "split_findings",
]

CHANGES_REQUESTED = "CHANGES_REQUESTED"
AWAITING_CHECKPOINT = "AWAITING_CHECKPOINT"
REVIEW_FINDING = "REVIEW_FINDING"


# --------------------------------------------------------------------------- #
# delegation brief
# --------------------------------------------------------------------------- #


def render_brief(brief: dict[str, Any] | None) -> str:
    """The brief as plain text for a prompt. Empty string when the node has none."""
    if not brief:
        return ""
    lines = [f"OBJECTIVE: {brief.get('objective', '')}".rstrip()]
    if brief.get("deliverable"):
        lines.append(f"DELIVERABLE: {brief['deliverable']}")
    for key, title in (("done_when", "DONE WHEN"), ("constraints", "CONSTRAINTS"), ("out_of_scope", "OUT OF SCOPE")):
        items = [str(x) for x in brief.get(key) or [] if str(x).strip()]
        if items:
            lines.append(f"{title}:")
            lines += [f"- {x}" for x in items]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# review
# --------------------------------------------------------------------------- #


def parse_review(output: Any) -> ReviewReport:
    return ReviewReport.model_validate(output if isinstance(output, dict) else {})


def review_problems(output: Any, node: NodeSpec) -> list[str]:
    """Why a reviewer's output cannot be used as a review at all (empty list = usable)."""
    if not isinstance(output, dict):
        return ["a review node must return an object with a 'findings' list"]
    try:
        report = ReviewReport.model_validate(output)
    except ValidationError as exc:
        return [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:8]]
    out = []
    for i, f in enumerate(report.findings):
        if f.target_node not in node.reviews:
            out.append(f"findings.{i}.target_node: '{f.target_node}' is not a node this reviewer reviews "
                       f"({', '.join(node.reviews)})")
        if not f.problem.strip():
            out.append(f"findings.{i}.problem: must say what is wrong")
    return out


def split_findings(output: Any) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """(blocking findings by target node, advisory findings) of a usable review output."""
    report = parse_review(output)
    blocking: dict[str, list[dict[str, Any]]] = {}
    advisory: list[dict[str, Any]] = []
    for f in report.findings:
        if f.severity == "blocking":
            blocking.setdefault(f.target_node, []).append(f.model_dump(mode="json"))
        else:
            advisory.append(f.model_dump(mode="json"))
    return blocking, advisory


def findings_to_defects(findings: list[dict[str, Any]], reviewer: str) -> list[Defect]:
    out = []
    for raw in findings:
        f = ReviewFinding.model_validate(raw)
        shown = f' Evidence: "{f.evidence[:400]}"' if f.evidence else ""
        out.append(Defect(
            code=REVIEW_FINDING, location=f.location or f.target_node,
            message=f"reviewer '{reviewer}': {f.problem.strip()}{shown}",
            remediation_action=f.remedy.strip() or "Change the output so that this finding no longer applies.",
        ))
    return out


def reopen_for_rework(store: RunStore, node_id: str, findings: list[dict[str, Any]], *, reviewer: str,
                      round_no: int) -> None:
    """Send an accepted node back into its repair loop with the reviewer's findings as its defects.

    Attempt history is kept and numbering continues; the node gets a fresh ``max_attempts`` for the
    rework. Its own gates decide again whether the reworked output passes.
    """
    state = store.load_state()
    rec = state.setdefault("nodes", {}).setdefault(node_id, {})
    defects = [d.model_dump(mode="json") for d in findings_to_defects(findings, reviewer)]
    prior = rec.get("rework") or {}
    attempts = len(rec.get("attempts") or [])
    if rec.get("status") == "RUNNING" and prior and rec.get("round_start") == attempts:
        # A second reviewer sends the same accepted output back in the same pass: one rework, both sets
        # of findings. Without this the later reviewer's findings would replace the earlier one's.
        rec["rework"] = {**prior, "by": f"{prior.get('by')}, {reviewer}", "findings": [*(prior.get("findings") or []), *findings],
                         "defects": [*(prior.get("defects") or []), *defects]}
    else:
        rec.update(
            status="RUNNING", loop_state="RUNNING", reason="",
            round_start=attempts, rounds=int(rec.get("rounds") or 1) + 1,
            rework={"by": reviewer, "round": round_no, "at": now_iso(), "findings": findings, "defects": defects},
        )
    store.save_state(state)


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #


def checkpoint_status(state: dict[str, Any], node_id: str) -> tuple[bool, str]:
    """(approved for the node's current output, why not)."""
    rec = (state.get("nodes") or {}).get(node_id) or {}
    current = rec.get("output_hash")
    entry = (state.get("checkpoints") or {}).get(node_id)
    if not entry:
        return False, "no decision yet"
    if entry.get("decision") != "approved":
        return False, f"{entry.get('decision')} by {entry.get('reviewer', '?')}"
    if not current or entry.get("output_hash") != current:
        return False, "the output changed after it was approved"
    return True, ""


def pending_checkpoints(state: dict[str, Any]) -> list[str]:
    return list(state.get("pending_checkpoints") or [])


def record_checkpoint(store: RunStore, node_id: str, decision: str, reviewer: str, note: str = "") -> dict[str, Any]:
    """Record a human decision on a checkpoint, bound to the node's current output hash.

    Approval lets the nodes that depend on the checkpoint run on the next resume. Rejection ends the
    run as REJECTED. Earlier decisions on the same checkpoint are kept in its history.
    """
    if decision not in ("approved", "rejected"):
        raise ValueError(f"decision must be 'approved' or 'rejected', got {decision!r}")
    state = store.load_state()
    rec = (state.get("nodes") or {}).get(node_id) or {}
    if not rec.get("output_hash"):
        raise ValueError(f"node '{node_id}' has no accepted output to decide on")
    entry: dict[str, Any] = {
        "node_id": node_id, "decision": decision, "reviewer": reviewer, "note": note, "timestamp": now_iso(),
        "output_hash": rec["output_hash"], "workspace_head": store.head(),
    }
    prior = (state.get("checkpoints") or {}).get(node_id)
    if prior:
        entry["history"] = [*prior.get("history", []), {k: v for k, v in prior.items() if k != "history"}]
    store.tracer.emit("checkpoint.decision", node_id=node_id, decision=decision, reviewer=reviewer, note=note,
                      output_hash=rec["output_hash"], workspace_head=entry["workspace_head"])
    checkpoints = dict(state.get("checkpoints") or {})
    checkpoints[node_id] = entry
    update: dict[str, Any] = {"checkpoints": checkpoints}
    if decision == "rejected":
        update.update(status="REJECTED", reason=f"checkpoint '{node_id}' was rejected by {reviewer}",
                      pending_checkpoints=[],
                      decision={"decision": "rejected", "reviewer": reviewer, "note": note,
                                "timestamp": entry["timestamp"], "checkpoint": node_id})
    store.update_state(**update)
    return entry
