"""Scripted misbehaving models for the deliverable eval suite (mock profile only)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_forge.runtime.contracts import resolve_callable


def _script(pack: Path, draft=None, review=None, times: int = 10**6, review_times: int = 10**6):
    base = resolve_callable("mock.py:responder", pack)
    seen = {"draft": 0, "review": 0}

    def responder(model, messages, params):
        reply = base(model, messages, params)
        if isinstance(reply, dict) and "body_markdown" in reply and draft and seen["draft"] < times:
            seen["draft"] += 1
            return draft(reply)
        if isinstance(reply, dict) and "verdicts" in reply and review and seen["review"] < review_times:
            seen["review"] += 1
            return review(reply)
        return reply

    return responder


def _edit(fn):
    def apply(reply: dict[str, Any]) -> dict[str, Any]:
        reply["body_markdown"] = fn(reply["body_markdown"])
        return reply
    return apply


def placeholder_once(pack: Path):
    """Leaves a TODO in the document once: must be repaired, then accepted."""
    return _script(pack, _edit(lambda b: b + "\nTODO: fill in the escalation contacts.\n"), times=1)


def placeholder_always(pack: Path):
    """Never removes the placeholder: must never be accepted."""
    return _script(pack, _edit(lambda b: b + "\n[insert numbers here]\n"))


def missing_section_always(pack: Path):
    """Leaves out a required section every time: must never be accepted."""
    return _script(pack, _edit(lambda b: b.replace("## Risks", "## Other")))


def too_long_always(pack: Path):
    """Ignores the length limit every time: must never be accepted."""
    return _script(pack, _edit(lambda b: b + "\n" + "More and more words. " * 400))


def _not_met(reply: dict[str, Any]) -> dict[str, Any]:
    for v in reply["verdicts"]:
        v.update(verdict="not_met", reason="this sentence only repeats the brief; it tells the reader nothing to do")
    return reply


def reviewer_objects_once(pack: Path):
    """The reviewer finds a judged criterion unmet once and quotes the passage: the rework must remove it."""
    return _script(pack, review=_not_met, review_times=1)


def reviewer_objects_always(pack: Path):
    """The reviewer is never satisfied: after the rework round the run must stop, not ship."""
    return _script(pack, review=_not_met)


def reviewer_quotes_thin_air_once(pack: Path):
    """The reviewer first 'finds' the criterion met in a passage that is not in the document."""
    def invent(reply):
        for v in reply["verdicts"]:
            v["evidence"] = "Step-by-step instructions are given for every day of the first month."
        return reply
    return _script(pack, review=invent, review_times=1)


def reviewer_skips_always(pack: Path):
    """The reviewer returns no verdict at all: must never be accepted."""
    return _script(pack, review=lambda reply: {"verdicts": []})
