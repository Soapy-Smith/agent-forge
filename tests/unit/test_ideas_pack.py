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


SCORES = {"impact": 4, "evidence": 3, "feasibility": 4, "novelty": 3, "testability": 5}
WHY = {k: f"the idea earns this on {k} for a stated reason" for k in SCORES}
WEIGHTS = {"impact": 30, "evidence": 20, "feasibility": 20, "novelty": 10, "testability": 20}
WEIGH = {"weights": WEIGHTS, "reasons": {k: f"for this goal {k} counts this much because of where the project stands" for k in WEIGHTS}, "summary": "s"}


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
    ok = {"idea_id": "I1", "verdict": "keep", "scores": SCORES, "reasons": WHY,
          "strongest_objection": "Turnout at a weekday library session may be a handful of people, too few to learn from."}
    got = lambda vs: sorted({d.code for d in V.challenge_defects({"verdicts": vs, "findings": []}, ideas, R)})
    other = {**ok, "idea_id": "I2", "scores": {**SCORES, "impact": 2}}
    assert got([ok, other]) == []
    assert got([ok, {**ok, "idea_id": "I2"}]) == ["SCORES_UNIFORM"]  # identical marks for different ideas tell nothing apart
    assert got([ok, {**other, "scores": {**SCORES, "impact": 7}}]) == ["SCORE_INVALID"]
    assert got([ok, {**other, "scores": {"impact": 3}}]) == ["SCORE_INVALID"]
    assert got([ok, {**other, "reasons": {}}]) == ["SCORE_NOT_JUSTIFIED"]
    assert got([ok]) == ["CHALLENGE_INCOMPLETE"]
    assert got([ok, ok, other]) == ["CHALLENGE_UNKNOWN"]
    assert got([ok, {**other, "strongest_objection": "Looks good."}]) == ["CHALLENGE_NOT_GROUNDED"]
    assert got([ok, {**other, "strongest_objection": ideas[1]["idea"]}]) == ["CHALLENGE_NOT_GROUNDED"]


def test_weights_must_add_up_stay_within_limits_and_come_with_reasons() -> None:
    bad = lambda w: bool(R.weight_problems(w))
    assert not bad(WEIGHTS) and not bad({k: 20 for k in WEIGHTS})
    assert bad({**WEIGHTS, "impact": 31}) and bad({"impact": 100})                       # not 100 / missing criteria
    assert bad({"impact": 60, "evidence": 10, "feasibility": 10, "novelty": 10, "testability": 10})  # one criterion decides alone
    assert bad({"impact": 40, "evidence": 40, "feasibility": 16, "novelty": 2, "testability": 2})    # a criterion switched off
    assert bad({**WEIGHTS, "impact": 30.0}) and bad({**WEIGHTS, "charm": 0})
    codes_of = lambda out: [d.code for d in V.weights_defects(out, R)]
    assert codes_of(WEIGH) == []
    assert codes_of({**WEIGH, "reasons": {k: "important" for k in WEIGHTS}}) == ["WEIGHTS_INVALID"]
    assert codes_of({**WEIGH, "reasons": {k: "the same sentence given for every single criterion" for k in WEIGHTS}}) == ["WEIGHTS_INVALID"]
    assert codes_of({"weights": {k: 20 for k in WEIGHTS}, "set_by": "owner"}) == []     # the owner owes the tool no reasons


def test_the_weighted_score_is_arithmetic_and_unfound_evidence_is_capped() -> None:
    assert R.weighted_score({k: 5 for k in WEIGHTS}, WEIGHTS) == 100.0 and R.weighted_score({k: 1 for k in WEIGHTS}, WEIGHTS) == 0.0
    assert R.weighted_score(SCORES, WEIGHTS) == (30 * 3 + 20 * 2 + 20 * 3 + 10 * 2 + 20 * 4) / 4 == 72.5
    capped = R.effective_scores({**SCORES, "evidence": 5}, evidenced=False)
    assert capped["evidence"] == 2 and R.effective_scores({**SCORES, "evidence": 5}, evidenced=True)["evidence"] == 5
    assert R.weakest({"impact": 2, "evidence": 5, "feasibility": 5, "novelty": 1, "testability": 5}, WEIGHTS) == ["impact", "novelty"]
    docs = {"notes.md": "Trust and privacy are the top concerns of older adults.\nMost use YouTube."}
    with_ev = idea(evidence=[{"source": "notes.md", "quote": "trust and privacy are the top concerns"}, {"source": "notes.md", "quote": "Nine in ten asked for this"}])
    assert R.evidence_found(with_ev, docs) == (1, ["Nine in ten asked for this"])
    got = [d.code for d in V.ideas_defects({"ideas": [with_ev]}, INPUTS, [], None, R, docs)]
    assert got == ["EVIDENCE_NOT_FOUND"]


def test_host_run_a_challenged_idea_is_revised_and_a_second_objection_travels_with_it(tmp_path: Path) -> None:
    go = lambda: asyncio.run(engine.resume_run("r", runs_root=tmp_path, retry_blocked=False))
    asyncio.run(engine.run_workflow("ideas", INPUTS, runs_root=tmp_path, run_id="r", host=True, separate_agents=True, manager="lead", use_memory=False))
    store = RunStore.open(tmp_path, "r")
    assert [p["request_id"] for p in H.pending_requests(store)] == ["weigh.a1.c1"]  # the yardstick is set before any idea exists
    with pytest.raises(ValueError, match="not waiting"):
        H.submit_answer(store, "ideate.a1.c1", {"ideas": []}, answered_by="rd-1")
    H.submit_answer(store, "weigh.a1.c1", {**WEIGH, "weights": {**WEIGHTS, "impact": 90}}, answered_by="strategist-1")
    assert go().pending[0]["request_id"] == "weigh.a2.c1"  # a lopsided yardstick is refused
    H.submit_answer(store, "weigh.a2.c1", WEIGH, answered_by="strategist-1")
    first = go()
    assert first.pending[0]["request_id"] == "ideate.a1.c1"
    brief = json.loads(H.request_path(store, "ideate.a1.c1").read_text())["messages"][-1]["content"]
    assert '"testability": 20' in brief and '"bar": 60' in brief  # R&D is told what counts and how much
    with pytest.raises(ValueError, match="already answered"):
        H.submit_answer(store, "ideate.a1.c1", {"ideas": []}, answered_by="strategist-1")  # who sets the yardstick does not write the ideas
    H.submit_answer(store, "ideate.a1.c1", {"ideas": [idea()], "nothing_new_because": ""}, answered_by="rd-1")
    assert go().pending[0]["request_id"] == "challenge.a1.c1"
    asked = json.loads(H.request_path(store, "challenge.a1.c1").read_text())["messages"][-1]["content"]
    assert '"may_send_back": true' in asked and "Facebook ad test" in asked
    verdict = {"idea_id": "I1", "verdict": "revise", "scores": SCORES, "reasons": WHY, "strongest_objection": "A weekday library session may draw a handful of people, too few to learn anything from.",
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
    assert "Ask three librarians" in text and "Challenger: drop." in text and "strongest objection:** A weekday library session" in text and "None is adopted" in text
    data = json.loads((tmp_path / "r" / "workspace" / "proposals.json").read_text())
    assert data["proposals"][0]["standing"] == "contested by the challenger"
    # no evidence was quoted, so the evidence score of 3 counts as 2: (30*3 + 20*1 + 20*3 + 10*2 + 20*4) / 4
    assert data["proposals"][0]["weighted_score"] == 67.5 and data["proposals"][0]["evidence_capped"] and data["proposals"][0]["meets_bar"]
    assert data["weights"] == WEIGHTS and data["weights_set_by"] == "system"
    assert "| testability | 20 | for this goal testability counts this much" in text and "**Weighted score 67.5** (meets the bar of 60)" in text


def test_a_kept_idea_below_the_bar_is_sent_back_and_still_shown_if_it_stays_below(tmp_path: Path) -> None:
    go = lambda: asyncio.run(engine.resume_run("r", runs_root=tmp_path, retry_blocked=False))
    asyncio.run(engine.run_workflow("ideas", {**INPUTS, "weights": WEIGHTS}, runs_root=tmp_path, run_id="r", host=True, use_memory=False))
    store = RunStore.open(tmp_path, "r")
    assert [p["request_id"] for p in H.pending_requests(store)] == ["ideate.a1.c1"]  # the owner's weights: nobody is asked for them
    H.submit_answer(store, "ideate.a1.c1", {"ideas": [idea()], "nothing_new_because": ""}, answered_by="x")
    go()
    low = {"idea_id": "I1", "verdict": "keep", "scores": {"impact": 2, "evidence": 2, "feasibility": 3, "novelty": 2, "testability": 3}, "reasons": WHY,
           "strongest_objection": "A weekday library session may draw a handful of people, too few to learn anything from."}
    H.submit_answer(store, "challenge.a1.c1", {"verdicts": [low]}, answered_by="x")
    back = go()
    assert back.pending[0]["request_id"] == "ideate.a2.c1"  # "keep" does not save an idea that scores below the bar
    order = json.loads(H.request_path(store, "ideate.a2.c1").read_text())["messages"][-1]["content"]
    assert "weighted score 35.0 (the bar is 60)" in order and "impact 2/5 (weight 30)" in order  # told where it loses most
    better = idea(first_test="Ask three librarians how many people come to their weekday technology sessions before holding any session.")
    H.submit_answer(store, "ideate.a2.c1", {"ideas": [better], "nothing_new_because": ""}, answered_by="x")
    again = go()
    H.submit_answer(store, again.pending[0]["request_id"], {"verdicts": [low]}, answered_by="x")
    assert go().status == "ACCEPTED"
    text = (tmp_path / "r" / "workspace" / "proposals.md").read_text()
    assert "1 idea(s) for the owner to decide, 0 at or above the bar" in text and "These weights were given by the owner" in text


def test_an_unchanged_idea_keeps_its_first_scores_when_the_challenger_looks_again(tmp_path: Path) -> None:
    """Asking the scorer twice gives different numbers; the ranking must not move for an idea that did not."""
    go = lambda: asyncio.run(engine.resume_run("r", runs_root=tmp_path, retry_blocked=False))
    asyncio.run(engine.run_workflow("ideas", {**INPUTS, "weights": WEIGHTS}, runs_root=tmp_path, run_id="r", host=True, use_memory=False))
    store = RunStore.open(tmp_path, "r")
    steady = idea()
    weak = idea(id="I2", title="Printed guide by post", idea="Mail a large-type printed guide to anyone who asks for one through a paper form in a magazine.")
    H.submit_answer(store, "ideate.a1.c1", {"ideas": [steady, weak], "nothing_new_because": ""}, answered_by="x")
    go()
    objection = "A weekday session may draw a handful of people, which is too few to learn anything useful from."
    good = {"idea_id": "I1", "verdict": "keep", "scores": SCORES, "reasons": WHY, "strongest_objection": objection}
    poor = {"idea_id": "I2", "verdict": "revise", "scores": {k: 2 for k in SCORES}, "reasons": WHY, "strongest_objection": objection}
    H.submit_answer(store, "challenge.a1.c1", {"verdicts": [good, poor]}, answered_by="x")
    back = go()
    changed = {**weak, "first_test": "Place one small advertisement in one local paper and count the forms that come back in a month."}
    H.submit_answer(store, back.pending[0]["request_id"], {"ideas": [steady, changed], "nothing_new_because": ""}, answered_by="x")
    again = go()
    moody = {**good, "scores": {k: 1 for k in SCORES}}       # the same idea, scored far lower the second time
    fairer = {**poor, "scores": {k: 4 for k in SCORES}}      # the changed idea is scored afresh
    H.submit_answer(store, again.pending[0]["request_id"], {"verdicts": [moody, fairer]}, answered_by="x")
    assert go().status == "ACCEPTED"
    data = {p["id"]: p for p in json.loads((tmp_path / "r" / "workspace" / "proposals.json").read_text())["proposals"]}
    assert data["I1"]["scores"] == {**SCORES, "evidence": 2} and data["I1"]["scores_carried_over"] and data["I1"]["weighted_score"] == 67.5
    assert data["I2"]["scores"]["impact"] == 4 and not data["I2"]["scores_carried_over"]
    assert "its first scores stand" in (tmp_path / "r" / "workspace" / "proposals.md").read_text()
