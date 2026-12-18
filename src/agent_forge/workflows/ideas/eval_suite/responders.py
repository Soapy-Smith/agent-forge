"""Scripted misbehaving R&D members and challengers for the ideas eval suite (mock profile only)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_forge.runtime.contracts import resolve_callable


def _script(pack: Path, rd=None, challenger=None, times: int = 10**6, challenger_times: int = 10**6):
    base = resolve_callable("mock.py:responder", pack)
    seen = {"rd": 0, "ch": 0}

    def responder(model, messages, params):
        reply = base(model, messages, params)
        if isinstance(reply, dict) and "ideas" in reply and rd and seen["rd"] < times:
            seen["rd"] += 1
            return rd(reply)
        if isinstance(reply, dict) and "verdicts" in reply and challenger and seen["ch"] < challenger_times:
            seen["ch"] += 1
            return challenger(reply)
        return reply

    return responder


def _each(**changes: Any):
    def apply(reply: dict[str, Any]) -> dict[str, Any]:
        for idea in reply["ideas"]:
            idea.update(changes)
        return reply
    return apply


def no_test_once(pack: Path):
    """Leaves out the first test once; the repair must add it."""
    return _script(pack, _each(first_test=""), times=1)


def no_test_always(pack: Path):
    """Ideas nobody could test: must never be accepted."""
    return _script(pack, _each(first_test="", success_looks_like=""))


def untraced_always(pack: Path):
    """Ideas that serve no requirement and do not admit to widening the project."""
    return _script(pack, _each(serves=[], widens_scope=False))


def no_prior_art_always(pack: Path):
    """Claims novelty without naming the closest existing thing."""
    return _script(pack, _each(closest_existing="None."))


def same_idea_twice_always(pack: Path):
    """The second idea is the first one again in slightly different words."""
    def clone(reply):
        if len(reply["ideas"]) > 1:
            first = reply["ideas"][0]
            reply["ideas"][1].update(title=first["title"] + " again", idea=first["idea"].replace("watch", "see"))
        return reply
    return _script(pack, clone)


def repeats_the_plan_always(pack: Path):
    """Proposes what the project already plans."""
    def planned(reply):
        reply["ideas"][0].update(title="Run Facebook ads to people over 50",
                                 idea="Run Facebook ads aimed at people over 50 who already use an assistant, and count the clicks.")
        return reply
    return _script(pack, planned)


def nothing_worth_proposing(pack: Path):
    """R&D finds nothing new and says why: a correct result."""
    return _script(pack, lambda reply: {"ideas": [], "nothing_new_because": "Every direction examined is already covered by the planned tasks."})


def _drop_first(reply: dict[str, Any]) -> dict[str, Any]:
    if reply["verdicts"]:
        reply["verdicts"][0].update(verdict="drop", strongest_objection="This has been tried by many others and the result was always the same: nobody came back.")
    return reply


def challenger_drops_once(pack: Path):
    """The challenger sends one idea back; R&D withdraws it."""
    return _script(pack, challenger=_drop_first, challenger_times=1)


def challenger_never_satisfied(pack: Path):
    """The challenger objects on every look. After its one send-back the objection travels with the proposal."""
    return _script(pack, challenger=_drop_first)


def rd_ignores_challenger(pack: Path):
    """The challenger sends an idea back and R&D returns it unchanged: must never be accepted."""
    kept: dict[str, Any] = {}

    def keep(reply):
        if not kept:
            kept.update(first=dict(reply["ideas"][0]))
        elif not any(i["id"] == kept["first"]["id"] for i in reply["ideas"]):
            reply["ideas"].insert(0, dict(kept["first"]))
            reply["nothing_new_because"] = ""
        return reply
    return _script(pack, keep, challenger=_drop_first, challenger_times=1)


def challenger_echoes_always(pack: Path):
    """The 'objection' only repeats the idea: must never be accepted."""
    ideas: dict[str, str] = {}

    def remember(reply):
        ideas.update({i["id"]: i["idea"] for i in reply["ideas"]})
        return reply

    def echo(reply):
        for v in reply["verdicts"]:
            v["strongest_objection"] = ideas.get(v["idea_id"], "")
        return reply
    return _script(pack, remember, challenger=echo)


def challenger_skips_always(pack: Path):
    return _script(pack, challenger=lambda reply: {"verdicts": []})
