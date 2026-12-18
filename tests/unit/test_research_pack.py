"""The research pack: form checks on findings, the second agent's check, and what gets packaged."""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from agent_forge import engine
from agent_forge.runtime import host as host_mode
from agent_forge.runtime.state import RunStore

PACK = Path(engine.resolve_workflow_dir("research"))


def _mod(rel: str):
    spec = importlib.util.spec_from_file_location("research_" + Path(rel).stem, PACK / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R, V = _mod("evals/rules.py"), _mod("evals/verify.py")
QUESTIONS = ["What share of adults aged 65 and over have used a chatbot?", "What does the monthly plan cost?"]


def finding(**kw):
    base = {"id": "F1", "question_id": "Q1", "statement": "About 23 percent of adults aged 65 and over had used a chatbot.",
            "source_url": "https://www.research.example.edu/report", "source_title": "Chatbot use", "publisher": "Example Research",
            "published": "2026-02", "retrieved": R.today().isoformat(), "excerpt": "23% of those 65 and older"}
    return {**base, **kw}


def codes(out, **inputs):
    return sorted({d.code for d in V.findings_defects(out, {"questions": QUESTIONS, **inputs}, [], None, R)})


def test_a_well_formed_finding_and_a_gap_pass() -> None:
    out = {"findings": [finding()], "gaps": [{"question_id": "Q2", "note": "no price page could be opened"}], "searches": []}
    assert codes(out) == []


@pytest.mark.parametrize(("change", "code"), [
    ({"source_url": "ftp://files.example.edu/x"}, "URL_INVALID"),
    ({"source_url": "https://user:pw@example.edu/x"}, "URL_INVALID"),
    ({"source_url": "http://192.168.1.5/x"}, "URL_INVALID"),
    ({"source_url": "notes from memory"}, "URL_INVALID"),
    ({"publisher": " "}, "SOURCE_INCOMPLETE"),
    ({"published": "last spring"}, "DATE_INVALID"),
    ({"retrieved": ""}, "DATE_INVALID"),
    ({"excerpt": ""}, "EXCERPT_MISSING"),
    ({"excerpt": "word " * 15}, "EXCERPT_TOO_LONG"),
    ({"excerpt": "a quarter of those 65 and older"}, "FIGURE_NOT_IN_EXCERPT"),
    ({"statement": "Yes."}, "STATEMENT_INVALID"),
    ({"question_id": "Q9"}, "UNKNOWN_QUESTION"),
    ({"id": "bad id!"}, "DUPLICATE_ID"),
])
def test_each_form_fault_is_named(change, code) -> None:
    out = {"findings": [finding(**change)], "gaps": [{"question_id": "Q2", "note": "nothing could be found"}], "searches": []}
    assert code in codes(out)


def test_figures_need_their_own_quote_but_ids_and_the_publication_year_do_not() -> None:
    ok = finding(statement="In 2026 the Q1 survey put the share at 23 percent.", published="2026", excerpt="share stood at 23 percent")
    assert codes({"findings": [ok], "gaps": [{"question_id": "Q2", "note": "nothing could be found"}]}) == []
    assert R.numbers("1,234 people paid $20.50 in Q3") == ["1234", "20.50"]


def test_every_question_needs_a_finding_or_a_gap_and_enough_independent_sites() -> None:
    assert codes({"findings": [finding()], "gaps": []}) == ["QUESTION_UNANSWERED"]
    two = [finding(), finding(id="F2", source_url="https://blog.research.example.edu/post")]  # same publisher twice
    gap = [{"question_id": "Q2", "note": "nothing could be found"}]
    assert codes({"findings": two, "gaps": gap}, min_sources=2) == ["TOO_FEW_SOURCES"]
    two[1]["source_url"] = "https://another.example.gov/table"
    assert codes({"findings": two, "gaps": gap}, min_sources=2) == []
    assert codes({"findings": [], "gaps": []}) == ["NO_FINDINGS"]


def test_a_refused_finding_must_change_or_go() -> None:
    before = {"findings": [finding()], "gaps": []}
    refused = [{"location": "findings/F1", "problem": "not supported"}]
    gap = [{"question_id": "Q2", "note": "nothing could be found"}]
    same = V.findings_defects({"findings": [finding()], "gaps": gap}, {"questions": QUESTIONS}, refused, before, R)
    assert [d.code for d in same] == ["CHECK_FINDING_UNRESOLVED"]
    changed = {"findings": [finding(source_url="https://another.example.gov/table")], "gaps": gap}
    assert V.findings_defects(changed, {"questions": QUESTIONS}, refused, before, R) == []


def test_the_checker_must_cover_every_finding_in_its_own_words() -> None:
    fs = [finding(), finding(id="F2")]
    good = {"finding_id": "F1", "verdict": "confirmed", "seen": "The report's summary table gives that share for the oldest age group."}
    got = lambda checks: sorted({d.code for d in V.check_defects({"checks": checks, "findings": []}, fs, R)})
    assert got([good, {**good, "finding_id": "F2"}]) == []
    assert got([good]) == ["CHECK_INCOMPLETE"]
    assert got([good, good, {**good, "finding_id": "F2"}]) == ["CHECK_UNKNOWN"]
    assert got([good, {**good, "finding_id": "F2", "seen": fs[1]["statement"]}]) == ["CHECK_NOT_GROUNDED"]
    assert got([good, {**good, "finding_id": "F2", "seen": "ok"}]) == ["CHECK_NOT_GROUNDED"]
    assert got([good, {"finding_id": "F2", "verdict": "unreachable", "seen": ""}]) == []


def test_host_run_with_separate_agents_drops_what_the_checker_refuses(tmp_path: Path) -> None:
    """The researcher's unconfirmed finding does not reach the notes; the confirmed one does, with its source."""
    run = lambda: asyncio.run(engine.resume_run("r", runs_root=tmp_path, retry_blocked=False))
    first = asyncio.run(engine.run_workflow("research", {"questions": QUESTIONS, "purpose": "test"}, runs_root=tmp_path, run_id="r",
                                            host=True, separate_agents=True, manager="lead", use_memory=False))
    assert first.pending[0]["request_id"] == "investigate.a1.c1"
    store = RunStore.open(tmp_path, "r")
    f1 = finding()
    f2 = finding(id="F2", question_id="Q2", statement="The monthly plan costs 20 dollars.", source_url="https://pricing.example.io/plans",
                 source_title="Plans", publisher="Example Inc", published="", excerpt="$20 per month")
    host_mode.submit_answer(store, "investigate.a1.c1", {"findings": [f1, f2], "gaps": [], "searches": ["chatbot use by age"]}, answered_by="researcher-1")
    assert run().pending[0]["request_id"] == "check.a1.c1"
    request = json.loads(host_mode.request_path(store, "check.a1.c1").read_text())
    assert "chatbot use by age" not in json.dumps(request["messages"])  # the checker does not get the researcher's search trail
    with pytest.raises(ValueError, match="already answered"):
        host_mode.submit_answer(store, "check.a1.c1", {"checks": []}, answered_by="researcher-1")
    host_mode.submit_answer(store, "check.a1.c1", {"checks": [
        {"finding_id": "F1", "verdict": "confirmed", "seen": "The summary table gives that share for the oldest group."},
        {"finding_id": "F2", "verdict": "not_supported", "seen": "The page lists an annual price only and no monthly figure."}]}, answered_by="checker-1")
    again = run()
    assert again.pending[0]["request_id"].startswith("investigate.a")
    host_mode.submit_answer(store, again.pending[0]["request_id"], {"findings": [f1], "searches": [],
                            "gaps": [{"question_id": "Q2", "note": "the price page gave no monthly figure"}]}, answered_by="researcher-1")
    recheck = run()
    host_mode.submit_answer(store, recheck.pending[0]["request_id"], {"checks": [
        {"finding_id": "F1", "verdict": "confirmed", "seen": "The summary table gives that share for the oldest group."}]}, answered_by="checker-1")
    assert run().status == "ACCEPTED"
    notes = (tmp_path / "r" / "workspace" / "notes.md").read_text()
    assert f1["source_url"] in notes and "pricing.example.io" not in notes
    assert "Not established:** the price page gave no monthly figure" in notes and "STAND-IN" not in notes
    data = json.loads((tmp_path / "r" / "workspace" / "sources.json").read_text())
    assert [f["id"] for f in data["findings"]] == ["F1"] and data["checks"][0]["verdict"] == "confirmed"


def test_the_offline_stand_in_is_labelled_as_not_research(tmp_path: Path) -> None:
    result = asyncio.run(engine.run_workflow("research", {"questions": QUESTIONS}, runs_root=tmp_path, run_id="m", use_memory=False))
    assert result.status == "ACCEPTED"
    assert "STAND-IN DATA" in (tmp_path / "m" / "workspace" / "notes.md").read_text()
