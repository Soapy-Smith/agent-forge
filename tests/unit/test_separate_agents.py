"""Separate-agents mode: one named agent serves one node; the manager answers for none."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent_forge import engine
from agent_forge.runtime import host as host_mode
from agent_forge.runtime.state import RunStore

CRITERIA = [
    {"id": "A1", "text": "Has a summary section", "check": {"type": "sections", "headings": ["Summary"]}},
    {"id": "A2", "text": "A reader could act on it", "check": {"type": "judged"}},
]
DOC = {"title": "Plan", "body_markdown": "## Summary\n\nDo the first thing on Monday and the second on Tuesday.\n", "assumptions": []}
VERDICT = {"verdicts": [{"criterion_id": "A2", "verdict": "met", "evidence": "Do the first thing on Monday", "reason": "clear"}]}


def start(tmp_path: Path, **kw):
    return asyncio.run(engine.run_workflow("deliverable", {"brief": "Write a two-step plan", "criteria": CRITERIA},
                                           runs_root=tmp_path, run_id="r", host=True, use_memory=False, **kw))


def resume(tmp_path: Path):
    return asyncio.run(engine.resume_run("r", runs_root=tmp_path, retry_blocked=False))


def test_one_agent_cannot_answer_for_two_nodes(tmp_path: Path) -> None:
    assert start(tmp_path, separate_agents=True, manager="boss").status == "AWAITING_MODEL"
    store = RunStore.open(tmp_path, "r")
    with pytest.raises(ValueError, match="say which agent"):
        host_mode.submit_answer(store, "draft.a1.c1", DOC)
    with pytest.raises(ValueError, match="manager"):
        host_mode.submit_answer(store, "draft.a1.c1", DOC, answered_by="boss")
    host_mode.submit_answer(store, "draft.a1.c1", DOC, answered_by="writer-1")
    assert resume(tmp_path).status == "AWAITING_MODEL"
    with pytest.raises(ValueError, match="already answered for node 'draft'"):
        host_mode.submit_answer(store, "review.a1.c1", VERDICT, answered_by="writer-1")
    host_mode.submit_answer(store, "review.a1.c1", VERDICT, answered_by="checker-1")
    assert resume(tmp_path).status == "ACCEPTED"
    assert host_mode.answerers(store) == {"draft": ["writer-1"], "review": ["checker-1"]}
    events = [json.loads(line)["kind"] for line in (tmp_path / "r" / "trace.jsonl").read_text().splitlines()]
    assert "run.separate_agents" in events and events.count("host.answer_refused") == 3
    package = (tmp_path / "r" / "approval_package.md").read_text()
    assert "separate agents as declared: reviewer checker-1; author writer-1" in package


def test_the_same_agent_may_repair_its_own_node(tmp_path: Path) -> None:
    start(tmp_path, separate_agents=True)
    store = RunStore.open(tmp_path, "r")
    host_mode.submit_answer(store, "draft.a1.c1", {**DOC, "body_markdown": "Nothing under a heading, only this one line of text."},
                            answered_by="writer-1")
    assert resume(tmp_path).status == "AWAITING_MODEL"
    host_mode.submit_answer(store, "draft.a2.c1", DOC, answered_by="writer-1")
    assert resume(tmp_path).pending[0]["request_id"] == "review.a1.c1"


def test_without_the_mode_nothing_changes_and_the_package_says_so(tmp_path: Path) -> None:
    start(tmp_path)
    store = RunStore.open(tmp_path, "r")
    host_mode.submit_answer(store, "draft.a1.c1", DOC, answered_by="claude")
    resume(tmp_path)
    host_mode.submit_answer(store, "review.a1.c1", VERDICT, answered_by="claude")
    assert resume(tmp_path).status == "ACCEPTED"
    assert "one assistant may have seen both" in (tmp_path / "r" / "approval_package.md").read_text()


def test_a_handoff_holds_the_request_and_nothing_else(tmp_path: Path) -> None:
    start(tmp_path, separate_agents=True)
    store = RunStore.open(tmp_path, "r")
    host_mode.submit_answer(store, "draft.a1.c1", {**DOC, "assumptions": ["SECRET-AUTHOR-NOTE"]}, answered_by="writer-1")
    resume(tmp_path)
    path = host_mode.write_handoff(store, "review.a1.c1")
    text = path.read_text()
    assert "Do the first thing on Monday" in text and "criterion_id" in text
    assert "SECRET-AUTHOR-NOTE" not in text  # the author's side notes are not part of the reviewer's request
    assert str(path.with_name("review.a1.c1.answer.json")) in text
    line = [json.loads(x) for x in (tmp_path / "r" / "trace.jsonl").read_text().splitlines() if '"host.handoff"' in x][-1]
    assert line["request_id"] == "review.a1.c1" and len(line["handoff_sha256"]) == 64
    with pytest.raises(ValueError):
        host_mode.write_handoff(store, "nope.a1.c1")
