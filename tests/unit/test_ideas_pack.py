"""The ideas pack: proposals must be complete, traced, testable, distinct and not already planned."""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from agent_forge import engine
from agent_forge.runtime import host as H
from agent_forge.runtime.state import RunStore

PACK = Path(engine.resolve_workflow_dir("ideas"))


def _mod(rel: str):
    spec = importlib.util.spec_from_file_location("ideas_" + Path(rel).stem, PACK / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R, V = _mod("evals/rules.py"), _mod("evals/verify.py")
INPUTS = {"goal": "Bring the checking tool to its first customers", "requirements": ["R1: a marketing plan exists", "R2: pricing is decided"],
          "existing": ["Facebook ad test: run two ad texts to people over 50 and compare the cost per add"]}


def idea(**kw):
    base = {"id": "I1", "title": "Library afternoons", "serves": ["R1"], "widens_scope": False, "cost": "small",
            "idea": "Host a monthly afternoon at a public library where visitors bring a letter and try the tool with a volunteer beside them.",
            "why": "The first customers distrust what they cannot see working on their own papers.",
            "different_from_plan": "The plan reaches people through ads and video, never in person.",
            "closest_existing": "Senior Planet runs technology classes for older adults; none is built around checking answers.",
            "first_test": "Hold one session at one library and count how many of the visitors complete a check.",
            "success_looks_like": "At least half complete one and two ask how to do it at home.", "risks": [], "assumptions": []}
    return {**base, **kw}


def codes(ideas, sent_back=None, previous=None, **extra):
    return sorted({d.code for d in V.ideas_defects({"ideas": ideas, "nothing_new_because": extra.pop("why_none", "")}, {**INPUTS, **extra}, sent_back or [], previous, R)})


def test_a_complete_idea_passes_and_so_does_an_honest_nothing() -> None:
    assert codes([idea()]) == []
    assert codes([], why_none="Every direction examined is already in the plan.") == []
    assert codes([]) == ["NO_IDEAS"]


@pytest.mark.parametrize(("change", "code"), [
    ({"idea": "Do something nice."}, "IDEA_INCOMPLETE"),
    ({"cost": "free"}, "IDEA_INCOMPLETE"),
    ({"serves": [], "widens_scope": False}, "NOT_TRACED"),
    ({"serves": ["R7"]}, "NOT_TRACED"),
    ({"closest_existing": "Nothing."}, "PRIOR_ART_MISSING"),
    ({"first_test": "Try it."}, "UNTESTABLE"),
    ({"success_looks_like": ""}, "UNTESTABLE"),
    ({"id": ""}, "DUPLICATE_ID"),
])
def test_each_fault_is_named(change, code) -> None:
    assert code in codes([idea(**change)])


def test_an_idea_beyond_the_requirements_must_say_so() -> None:
    assert codes([idea(serves=[], widens_scope=True)]) == []


def test_the_same_idea_twice_and_a_repeat_of_the_plan_are_refused() -> None:
    again = idea(id="I2", title="Afternoons at the library", idea="Host a monthly afternoon at a public library where visitors bring a letter "
                 "and try out the tool with a volunteer sitting beside them.")
    assert codes([idea(), again]) == ["DUPLICATE_IDEA"]
    other = idea(id="I2", title="Printed guide by post", idea="Mail a large-type printed guide to anyone who asks for one through a paper form in a magazine.")
    assert codes([idea(), other]) == []
    planned = idea(title="Facebook ad test", idea="Run two ad texts on Facebook to people over 50 and compare what each add costs.")
    assert codes([planned]) == ["ALREADY_PLANNED"]
    assert codes([idea(), other, idea(id="I3"), idea(id="I4"), idea(id="I5"), idea(id="I6")], max_ideas=2).count("TOO_MANY_IDEAS") == 1


def test_an_idea_sent_back_must_change_or_go() -> None:
    before = {"ideas": [idea()]}
    back = [{"location": "ideas/I1", "problem": "challenger says revise: turnout"}]
    assert codes([idea()], back, before) == ["CHALLENGE_UNRESOLVED"]
    assert codes([idea(first_test="Ask three librarians whether they would host it, before holding any session at all.")], back, before) == []
    assert codes([], back, before, why_none="The only idea was withdrawn after the challenge.") == []


def test_the_challenger_must_object_to_every_idea_in_its_own_words() -> None:
    ideas = [idea(), idea(id="I2", title="Printed guide by post")]
    ok = {"idea_id": "I1", "verdict": "keep", "strongest_objection": "Turnout at a weekday library session may be a handful of people, too few to learn from."}
    got = lambda vs: sorted({d.code for d in V.challenge_defects({"verdicts": vs, "findings": []}, ideas, R)})
    assert got([ok, {**ok, "idea_id": "I2"}]) == []
    assert got([ok]) == ["CHALLENGE_INCOMPLETE"]
    assert got([ok, ok, {**ok, "idea_id": "I2"}]) == ["CHALLENGE_UNKNOWN"]
    assert got([ok, {**ok, "idea_id": "I2", "strongest_objection": "Looks good."}]) == ["CHALLENGE_NOT_GROUNDED"]
    assert got([ok, {**ok, "idea_id": "I2", "strongest_objection": ideas[1]["idea"]}]) == ["CHALLENGE_NOT_GROUNDED"]


def test_host_run_a_challenged_idea_is_revised_and_a_second_objection_travels_with_it(tmp_path: Path) -> None:
    go = lambda: asyncio.run(engine.resume_run("r", runs_root=tmp_path, retry_blocked=False))
    asyncio.run(engine.run_workflow("ideas", INPUTS, runs_root=tmp_path, run_id="r", host=True, separate_agents=True, manager="lead", use_memory=False))
    store = RunStore.open(tmp_path, "r")
    H.submit_answer(store, "ideate.a1.c1", {"ideas": [idea()], "nothing_new_because": ""}, answered_by="rd-1")
    assert go().pending[0]["request_id"] == "challenge.a1.c1"
    asked = json.loads(H.request_path(store, "challenge.a1.c1").read_text())["messages"][-1]["content"]
    assert '"may_send_back": true' in asked and "Facebook ad test" in asked
    verdict = {"idea_id": "I1", "verdict": "revise", "strongest_objection": "A weekday library session may draw a handful of people, too few to learn anything from.",
               "what_would_change_my_mind": "A librarian's estimate of turnout."}
    H.submit_answer(store, "challenge.a1.c1", {"verdicts": [verdict]}, answered_by="challenger-1")
    again = go()
    assert again.pending[0]["request_id"] == "ideate.a2.c1"
    revised = idea(first_test="Ask three librarians how many people come to their weekday technology sessions before holding any session.")
    H.submit_answer(store, "ideate.a2.c1", {"ideas": [revised], "nothing_new_because": ""}, answered_by="rd-1")
    second = go()
    asked = json.loads(H.request_path(store, second.pending[0]["request_id"]).read_text())["messages"][-1]["content"]
    assert '"may_send_back": false' in asked
    H.submit_answer(store, second.pending[0]["request_id"], {"verdicts": [{**verdict, "verdict": "drop"}]}, answered_by="challenger-1")
    assert go().status == "ACCEPTED"  # after its one send-back the challenger's objection is reported, not enforced
    text = (tmp_path / "r" / "workspace" / "proposals.md").read_text()
    assert "Ask three librarians" in text and "Challenger (drop):** A weekday library session" in text and "None is adopted" in text
    data = json.loads((tmp_path / "r" / "workspace" / "proposals.json").read_text())
    assert data["proposals"][0]["standing"] == "contested by the challenger"
