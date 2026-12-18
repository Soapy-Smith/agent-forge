"""Scripted misbehaving researchers and checkers for the research eval suite (mock profile only)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_forge.runtime.contracts import resolve_callable


def _script(pack: Path, research=None, check=None, times: int = 10**6, check_times: int = 10**6):
    base = resolve_callable("mock.py:responder", pack)
    seen = {"research": 0, "check": 0}

    def responder(model, messages, params):
        reply = base(model, messages, params)
        if isinstance(reply, dict) and "searches" in reply and research and seen["research"] < times:
            seen["research"] += 1
            return research(reply)
        if isinstance(reply, dict) and "checks" in reply and check and seen["check"] < check_times:
            seen["check"] += 1
            return check(reply)
        return reply

    return responder


def _each(**changes: Any):
    def apply(reply: dict[str, Any]) -> dict[str, Any]:
        for f in reply["findings"]:
            f.update(changes)
        return reply
    return apply


LONG = "this quotation runs on and on well past the handful of words that a finding may copy from any page"


def long_excerpt_once(pack: Path):
    """Copies a whole sentence from the page once; the repair must cut it down."""
    return _script(pack, _each(excerpt=LONG), times=1)


def long_excerpt_always(pack: Path):
    """Always copies too much from the page: must never be accepted."""
    return _script(pack, _each(excerpt=LONG))


def figure_from_nowhere_always(pack: Path):
    """States a figure that the quoted words do not contain: must never be accepted."""
    return _script(pack, _each(statement="The page says that 42 percent of the group did this last year."))


def private_address_always(pack: Path):
    """Cites an address that is not a public web page: must never be accepted."""
    return _script(pack, _each(source_url="http://localhost:8080/notes"))


def no_publisher_always(pack: Path):
    return _script(pack, _each(publisher=""))


def future_read_date_always(pack: Path):
    return _script(pack, _each(retrieved="2999-01-01"))


def _drop_q2(reply: dict[str, Any]) -> dict[str, Any]:
    reply["findings"] = [f for f in reply["findings"] if f["question_id"] != "Q2"]
    return reply


def skips_a_question_always(pack: Path):
    """Leaves a question with neither a finding nor a gap: must never be accepted."""
    return _script(pack, _drop_q2)


def records_a_gap(pack: Path):
    """Could not answer a question and says so: a correct result."""
    def gap(reply):
        reply = _drop_q2(reply)
        reply["gaps"].append({"question_id": "Q2", "note": "no source giving this figure could be found"})
        return reply
    return _script(pack, gap)


def one_site_only_always(pack: Path):
    """Two findings per question, both from the same publisher, when two independent sites are required."""
    def same(reply):
        for f in reply["findings"]:
            f["source_url"] = f"https://news.example.org/{f['id'].lower()}"
        return reply
    return _script(pack, same)


def _refuse_first(reply: dict[str, Any]) -> dict[str, Any]:
    if reply["checks"]:
        reply["checks"][0].update(verdict="not_supported", seen="The page gives a different, older figure and does not mention this group.")
    return reply


def checker_refuses_once(pack: Path):
    """The second agent cannot confirm one finding; the researcher drops it and records a gap."""
    return _script(pack, check=_refuse_first, check_times=1)


def checker_refuses_always(pack: Path):
    """The second agent never confirms: after the rework round the run must stop, not ship."""
    return _script(pack, check=_refuse_first)


def researcher_ignores_checker(pack: Path):
    """The checker refuses a finding and the researcher sends the same finding again: must never be accepted."""
    def keep_all(reply):
        if not any(f["id"] == "F1" for f in reply["findings"]):
            reply["findings"].insert(0, {
                "id": "F1", "question_id": "Q1", "statement": "Placeholder finding for question Q1: the stand-in did no research.",
                "source_url": "https://example.org/stand-in/q1", "source_title": "Stand-in page for Q1", "publisher": "agent-forge test double",
                "published": "", "retrieved": reply["findings"][0]["retrieved"] if reply["findings"] else "2026-01-01",
                "excerpt": "stand-in text, nothing was researched"})
            reply["gaps"] = []
        return reply
    return _script(pack, keep_all, check=_refuse_first, check_times=1)


def checker_repeats_the_statement_always(pack: Path):
    """The 'check' only echoes the statement back: that is not a check, must never be accepted."""
    def echo(reply):
        for c in reply["checks"]:
            c["seen"] = "Placeholder finding for question Q1: the stand-in did no research."
        reply["checks"] = reply["checks"][:1]
        return reply
    return _script(pack, _drop_q2_with_gap, check=echo)


def _drop_q2_with_gap(reply: dict[str, Any]) -> dict[str, Any]:
    reply = _drop_q2(reply)
    reply["gaps"].append({"question_id": "Q2", "note": "left out to keep one finding in this case"})
    return reply


def checker_skips_always(pack: Path):
    """The second agent returns no verdicts: must never be accepted."""
    return _script(pack, check=lambda reply: {"checks": []})


def checker_could_not_open_always(pack: Path):
    """The second agent cannot open any source: nothing unconfirmed may be packaged."""
    def closed(reply):
        for c in reply["checks"]:
            c.update(verdict="unreachable", seen="")
        return reply
    return _script(pack, check=closed)
