"""The round table: critics with lenses, grounded objections, capped rounds, leftovers go to the owner."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent_forge import engine
from agent_forge.runtime import host as H
from agent_forge.runtime.state import RunStore

CRITERIA = [{"id": "A1", "text": "Has a summary", "check": {"type": "sections", "headings": ["Summary"]}}]
PANEL = [{"seat": "reader", "lens": "can a newcomer follow it"}, {"seat": "skeptic", "lens": "claims that are not backed up"}]
V1 = "## Summary\n\nDo the first thing soon. It will certainly work for everyone.\n"
V2 = "## Summary\n\nOn Monday, file the form. This was tried once, with one applicant.\n"
VAGUE = {"passage": "Do the first thing soon.", "problem": "it does not say when or what the first thing is",
         "suggestion": "name the step and the day", "weight": "must_fix"}
PROMISE = {"passage": "It will certainly work for everyone.", "problem": "an unsupported promise that nobody can check",
           "suggestion": "say what was tested", "weight": "must_fix"}


class Run:
    def __init__(self, root: Path, **inputs):
        self.root = root
        self.last = asyncio.run(engine.run_workflow("deliverable", {"brief": "Write a two-step plan", "criteria": CRITERIA, **inputs},
                                                    runs_root=root, run_id="r", host=True, use_memory=False))
        self.store = RunStore.open(root, "r")

    def pending(self) -> list[str]:
        return sorted(p["request_id"] for p in self.last.pending)

    def answer(self, rid: str, value, resume: bool = True):
        H.submit_answer(self.store, rid, value, answered_by="x")
        if resume:
            self.last = asyncio.run(engine.resume_run("r", runs_root=self.root, retry_blocked=False))
        return self.last

    def request(self, rid: str) -> str:
        return json.loads(H.request_path(self.store, rid).read_text())["messages"][-1]["content"]

    def doc(self, body: str):
        return {"title": "Plan", "body_markdown": body, "assumptions": []}


def test_both_critics_send_the_draft_back_once_and_the_author_gets_both_objections(tmp_path: Path) -> None:
    run = Run(tmp_path, panel=PANEL, panel_rounds=1)
    run.answer("draft.a1.c1", run.doc(V1))
    assert run.pending() == ["seat1.a1.c1", "seat2.a1.c1"]  # the critics look in parallel; the empty third seat asks nothing
    assert "claims that are not backed up" in run.request("seat2.a1.c1") and '"may_send_back": true' in run.request("seat2.a1.c1")
    run.answer("seat1.a1.c1", {"objections": [VAGUE], "strengths": []}, resume=False)
    run.answer("seat2.a1.c1", {"objections": [PROMISE], "strengths": []})
    assert run.pending() == ["draft.a2.c1"]
    order = run.request("draft.a2.c1")
    assert "name the step and the day" in order and "say what was tested" in order  # one rework carries both seats' findings

    # the author changes only one of the two passages: the fixed check refuses, whatever the critics would say
    run.answer("draft.a2.c1", run.doc("## Summary\n\nOn Monday, file the form. It will certainly work for everyone.\n"))
    assert run.pending() == ["draft.a3.c1"] and "REVIEW_FINDING_UNRESOLVED" in run.request("draft.a3.c1")
    run.answer("draft.a3.c1", run.doc(V2))

    # second look: the table sees what was said before, and may not send the draft back again (panel_rounds=1)
    assert run.pending() == ["seat1.a2.c1", "seat2.a2.c1"]
    second = run.request("seat1.a2.c1")
    assert '"may_send_back": false' in second and "an unsupported promise" in second  # the other seat's earlier objection
    run.answer("seat1.a2.c1", {"objections": [], "strengths": ["now names the step"]}, resume=False)
    left = {"passage": "This was tried once, with one applicant.", "problem": "one trial is thin support for a plan",
            "suggestion": "say it is untested at scale", "weight": "must_fix"}
    final = run.answer("seat2.a2.c1", {"objections": [left], "strengths": []})
    assert final.status == "ACCEPTED"  # after the last round an objection is reported, not enforced
    record = (tmp_path / "r" / "workspace" / "acceptance.md").read_text()
    assert "## Round table" in record and "| reader | can a newcomer follow it | 1 | 1 | 0 | yes |" in record
    assert "| skeptic | claims that are not backed up | 2 | 1 | 0 | no |" in record
    assert "Objections left for the owner" in record and "one trial is thin support" in record


def test_an_objection_must_quote_the_document_and_a_seat_may_not_flood(tmp_path: Path) -> None:
    run = Run(tmp_path, panel=PANEL[:1])
    run.answer("draft.a1.c1", run.doc(V1))
    assert run.pending() == ["seat1.a1.c1"]
    run.answer("seat1.a1.c1", {"objections": [{**VAGUE, "passage": "The plan promises instant results."}], "strengths": []})
    assert run.pending() == ["seat1.a2.c1"] and "OBJECTION_NOT_GROUNDED" in run.request("seat1.a2.c1")
    run.answer("seat1.a2.c1", {"objections": [VAGUE, PROMISE, {**VAGUE, "passage": "Summary"}, {**PROMISE, "passage": "for everyone."}], "strengths": []})
    assert "TOO_MANY_MUST_FIX" in run.request("seat1.a3.c1")
    run.answer("seat1.a3.c1", {"objections": [{**VAGUE, "suggestion": ""}], "strengths": []})
    assert run.last.status in ("BLOCKED", "EXHAUSTED")  # a critic that cannot produce a usable critique stops the run


def test_without_a_panel_no_seat_asks_anything(tmp_path: Path) -> None:
    run = Run(tmp_path)
    final = run.answer("draft.a1.c1", run.doc(V2))
    assert final.status == "ACCEPTED" and "Round table" not in (tmp_path / "r" / "workspace" / "acceptance.md").read_text()


def test_an_unusable_panel_is_refused(tmp_path: Path) -> None:
    run = Run(tmp_path, panel=[{"seat": "has spaces", "lens": "x"}])
    final = run.answer("draft.a1.c1", run.doc(V2))
    assert final.status == "BLOCKED" and "PANEL_INVALID" in json.dumps(run.store.load_state()["nodes"])
