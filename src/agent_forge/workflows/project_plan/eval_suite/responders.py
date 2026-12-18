"""Scripted bad planners for the project_plan eval suite (mock profile only)."""
from __future__ import annotations

from pathlib import Path

from agent_forge.runtime.contracts import resolve_callable


def _script(pack: Path, mutate, times: int = 10**6):
    base = resolve_callable("mock.py:responder", pack)
    seen = [0]

    def responder(model, messages, params):
        reply = base(model, messages, params)
        if isinstance(reply, dict) and "tasks" in reply and seen[0] < times:
            seen[0] += 1
            return mutate(reply)
        return reply

    return responder


def _drop_requirement(plan):
    plan["tasks"] = [t for t in plan["tasks"] if t["id"] != "T2"]
    for t in plan["tasks"]:
        t["after"] = [a for a in t["after"] if a != "T2"]
        t["satisfies"] = [s for s in t["satisfies"] if s != "R2"]
    return plan


def _gold_plating(plan):
    plan["tasks"].insert(0, {"id": "T9", "title": "Rebrand the company", "kind": "deliverable", "objective": "A new logo.", "milestone": "M1",
                             "after": [], "satisfies": [], "criteria": plan["tasks"][0]["criteria"]})
    return plan


def _vibes_only(plan):
    plan["tasks"][0]["criteria"] = [{"id": "V1", "text": "It is excellent", "check": {"type": "judged"}}]
    return plan


def _cycle(plan):
    plan["tasks"][0]["after"] = [plan["tasks"][1]["id"]]
    plan["tasks"][1]["after"] = [plan["tasks"][0]["id"]]
    return plan


def _code_without_repo(plan):
    plan["tasks"][0].update(kind="code", change="Make it faster", criteria=[])
    return plan


def _forward_dependency(plan):
    plan["tasks"][0]["after"] = [plan["tasks"][-1]["id"]]
    return plan


def drops_a_requirement_once(pack: Path):
    return _script(pack, _drop_requirement, times=1)


def drops_a_requirement_always(pack: Path):
    return _script(pack, _drop_requirement)


def gold_plating_always(pack: Path):
    return _script(pack, _gold_plating)


def done_by_vibes_always(pack: Path):
    return _script(pack, _vibes_only)


def circular_always(pack: Path):
    return _script(pack, _cycle)


def code_without_repo_always(pack: Path):
    return _script(pack, _code_without_repo)


def waits_on_later_milestone_always(pack: Path):
    return _script(pack, _forward_dependency)
