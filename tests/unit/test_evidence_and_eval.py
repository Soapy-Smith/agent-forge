"""Phase 1 (evidence quality) and phase 2 (evaluation with numbers)."""
from __future__ import annotations

import json
import zipfile

import pytest
import yaml
from typer.testing import CliRunner

from agent_forge.cli import EXIT_EVAL_FAILED, app
from agent_forge.runtime import evalsuite
from agent_forge.runtime.corpus import CorpusIndex, split_passages
from agent_forge.runtime.ingest import IngestError, clean_pages, ingest, ingest_file

LONG = (
    "# Handbook\n\nIntro line about the handbook and nothing else of note.\n\n"
    "## Memory\n\n" + " ".join(f"Memory sentence number {i} explains scope, provenance and expiry of stored facts." for i in range(40))
    + "\n\n## Recovery\n\nRecovery reconciles saved progress with what actually happened. Use idempotency keys for retries.\n"
)


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "handbook.md").write_text(LONG)
    (tmp_path / "other.md").write_text("# Other\n\nA note about lunch menus and nothing about engineering at all.\n")
    (tmp_path / "README.md").write_text("# Readme\n\nMemory recovery idempotency keys are discussed in these files.\n")
    return tmp_path


# ---- passage index ------------------------------------------------------------ #


def test_passages_are_verbatim_slices_and_never_cut_a_sentence(corpus):
    index = CorpusIndex(corpus).refresh()
    text = (corpus / "handbook.md").read_text()
    mine = [p for p in index.passages if p.path == "handbook.md"]
    assert len(mine) > 3, "a long section is cut into several passages"
    for p in mine:
        assert text[p.start:p.end] == p.text
        assert p.text.rstrip()[-1] in ".!?", "a passage ends at a sentence end"
        assert len(p.text) < 1600
    assert {p.heading for p in mine} == {"Handbook", "Memory", "Recovery"}
    assert [p.passage_id for p in mine] == [f"handbook.md#p{i}" for i in range(1, len(mine) + 1)]


def test_search_finds_the_section_not_the_introduction(corpus):
    index = CorpusIndex(corpus)
    top, _ = index.search("idempotency keys for retries", limit=3)[0]
    assert top.heading == "Recovery" and "idempotency keys" in top.text
    assert all(p.path != "README.md" for p, _ in index.search("memory recovery idempotency", limit=20)), "README is not evidence"
    assert index.search("zebra crossing", limit=5) == []
    capped = index.search("memory scope provenance expiry", limit=20, max_per_document=2)
    assert len([p for p, _ in capped if p.path == "handbook.md"]) == 2


def test_read_widens_to_whole_sentences_and_index_follows_file_changes(corpus):
    index = CorpusIndex(corpus)
    text = (corpus / "handbook.md").read_text()
    at = text.index("Use idempotency")
    got = index.read("handbook.md", at + 4, at + 9)
    assert got["text"] == "Use idempotency keys for retries." and text[got["start"]:got["end"]] == got["text"]
    before = len(index.refresh().passages)
    (corpus / "new.md").write_text("# New\n\nA brand new document about quorum reads in distributed stores.\n")
    assert len(index.refresh().passages) == before + 1 and index.search("quorum reads")[0][0].path == "new.md"
    outline = index.outline()
    assert outline["passages_total"] == before + 1 and {d["path"] for d in outline["documents"]} >= {"corpus:new.md"}


def test_split_passages_skips_fragments():
    assert split_passages("# T\n\nShort.\n\nOK\n", "t.md", "sha256:x") == []


# ---- ingest --------------------------------------------------------------------- #


def test_clean_pages_removes_page_furniture_and_joins_wrapped_sentences():
    topics = ["hardware", "software", "services", "licensing"]
    pages = [
        f"Annual report 2026\nhttps://example.com/report {n}/4\n"
        + "".join(f"Background sentence {i} about {topic} sets the scene for the reader.\n" for i in range(4))
        + "This sentence recurs in the body of every page and is content.\n"
        + f"The company grew its {topic} revenue by a wide mar-\n"
        f"gin during the year, which management attributes to the new\n{topic} pricing model introduced in spring.\n"
        + "".join(f"Closing remark {i} on {topic} follows here.\n" for i in range(3))
        + "Confidential - Example Corp\n"
        for n, topic in enumerate(topics, 1)
    ]
    text, report = clean_pages(pages)
    assert "Annual report 2026" not in text and "example.com" not in text and "Confidential" not in text
    assert report["furniture_lines_removed"] == 12 and report["thin_pages"] == []
    assert text.count("This sentence recurs in the body of every page and is content.") == 4, "only page edges are furniture"
    assert ("The company grew its hardware revenue by a wide margin during the year, which management attributes to "
            "the new hardware pricing model introduced in spring.") in text


def test_pages_without_text_are_reported(tmp_path):
    _text, report = clean_pages(["Real content. " * 30, "", "   "])
    assert report["thin_pages"] == [2, 3]
    scan = tmp_path / "scan.txt"
    scan.write_text("x")
    _, rep = ingest_file(scan)
    assert any("almost no text" in w for w in rep["warnings"])


def test_ingest_docx_html_and_text(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    body = ('<w:document xmlns:w="x"><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Policy</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Refunds are issued within </w:t></w:r><w:r><w:t>30 days &amp; in full.</w:t></w:r></w:p>'
            "</w:body></w:document>")
    with zipfile.ZipFile(src / "policy.docx", "w") as z:
        z.writestr("word/document.xml", body)
    (src / "page.html").write_text("<html><head><title>x</title><script>evil()</script></head><body><h2>Terms</h2>"
                                   "<p>Payment is due in 14 days.</p><nav>menu</nav></body></html>")
    (src / "notes.txt").write_text("Plain notes about the quarterly review meeting.")
    (src / "skip.bin").write_bytes(b"\x00")
    out = tmp_path / "corpus"
    reports = ingest([src], out)
    assert sorted(p.name for p in out.glob("*.md")) == ["notes.md", "page.md", "policy.md"]
    assert "# Policy" in (out / "policy.md").read_text() and "Refunds are issued within 30 days & in full." in (out / "policy.md").read_text()
    page = (out / "page.md").read_text()
    assert "## Terms" in page and "Payment is due in 14 days." in page and "evil" not in page and "menu" not in page
    assert (out / "notes.md").read_text().startswith("# notes\n\nPlain notes")
    assert json.loads((out / "_ingest.json").read_text())["documents"] and len(reports) == 3
    with pytest.raises(IngestError, match="already exists"):
        ingest([src], out)
    with pytest.raises(IngestError, match="unsupported"):
        ingest_file(src / "skip.bin")
    assert len(CorpusIndex(out).refresh().documents) == 3, "an ingested folder is a usable corpus"


def test_cli_ingest_and_run_with_source(tmp_path):
    runner = CliRunner()
    doc = tmp_path / "memo.txt"
    doc.write_text("Northwind Robotics reported FY2025 revenue of $48.2 million. The auditor's restated FY2025 revenue "
                   "for Northwind Robotics is $41.7 million.")
    res = runner.invoke(app, ["ingest", str(doc), "--out", str(tmp_path / "c")])
    assert res.exit_code == 0 and (tmp_path / "c/memo.md").exists()
    res = runner.invoke(app, ["run", "verified_brief", "--run-id", "s1", "--runs-root", str(tmp_path / "runs"), "-q",
                              "--source", str(doc), "-i", "question=What was Northwind Robotics revenue in FY2025?"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "runs/_corpora/s1/memo.md").exists()
    brief = (tmp_path / "runs/s1/workspace/brief.md").read_text()
    assert "$48.2 million" in brief and "$41.7 million" in brief
    listed = json.loads(runner.invoke(app, ["list", "--runs-root", str(tmp_path / "runs"), "--json"]).output)
    assert [r["run_id"] for r in (listed if isinstance(listed, list) else listed.get("runs", []))] == ["s1"]
    both = runner.invoke(app, ["run", "verified_brief", "--source", str(doc), "--corpus-dir", str(tmp_path / "c"),
                               "-i", "question=x"])
    assert both.exit_code == 1


# ---- coverage in the approval package -------------------------------------------- #


async def test_run_records_queries_and_coverage_and_the_package_shows_them(tmp_path):
    from agent_forge.engine import run_workflow

    r = await run_workflow("verified_brief", {"question": "What was Northwind Robotics revenue in FY2025?"}, runs_root=tmp_path)
    ws = r.run_dir / "workspace"
    plan = json.loads((ws / "evidence/discover.retrieval.json").read_text())
    assert plan["queries"][0] == plan["base"][0] and plan["planned"], "the model's own queries are added to the base query"
    cov = json.loads((ws / "evidence/challenge.coverage.json").read_text())
    assert cov["passages_total"] >= cov["passages_retrieved"] > 0 and isinstance(cov["never_retrieved"], list)
    package = (r.run_dir / "approval_package.md").read_text()
    assert "### Retrieval coverage" in package and "passages reached the model" in package
    assert json.loads((r.run_dir / "approval_package.json").read_text())["retrieval_coverage"]


# ---- evaluation ---------------------------------------------------------------------- #


async def test_bundled_suite_has_no_false_accepts_or_rejects(tmp_path):
    report = await evalsuite.run_suite(evalsuite.find_suite("verified_brief"), out_dir=tmp_path / "rep")
    s = report["summary"]
    assert s["ran"] == s["cases"] == s["correct"] and s["false_accepts"] == 0 and s["false_rejects"] == 0
    by = {c["id"]: c for c in report["cases"]}
    assert by["hallucinated_quote_always"]["outcome"] == "true_reject" and "QUOTE_NOT_IN_SOURCE" in by["hallucinated_quote_always"]["defects"]
    assert by["hallucinated_quote_once"]["outcome"] == "true_accept" and by["hallucinated_quote_once"]["repairs"] == 1
    assert by["malformed_json_once"]["repairs"] == 0, "a malformed reply is repaired by the adapter, not by a loop attempt"
    assert s["good_needing_repair"] == s["repaired_then_accepted"] == 4
    assert by["dropped_qualifier_once"]["outcome"] == "true_accept", "the reviewer sent the claim back and it was fixed"
    assert by["rubber_stamp_reviewer_always"]["outcome"] == "true_reject"
    assert "REVIEW_MISSED_QUALIFIER" in by["rubber_stamp_reviewer_always"]["defects"]
    assert s["tool_calls_per_accepted"] > by["single_fact"]["tool_calls"], "failed work is charged to the accepted results"
    assert json.loads((tmp_path / "rep/report.json").read_text())["summary"] == s


def _weak_suite(tmp_path):
    """A suite whose labels disagree with reality, to prove the report tells the two error kinds apart."""
    suite = {
        "name": "labels", "workflow": "verified_brief",
        "cases": [
            {"id": "ok", "inputs": {"question": "How long is Northwind Robotics cash runway?"}, "should_accept": True},
            {"id": "wrongly_expected_to_stop", "inputs": {"question": "How long is Northwind Robotics cash runway?"},
             "should_accept": False},
            {"id": "wrongly_expected_to_pass", "inputs": {"question": "What was Northwind Robotics revenue in FY2025?"},
             "should_accept": True, "responder_factory": "responders.py:hallucinate_always"},
            {"id": "unmet_expectation", "inputs": {"question": "How long is Northwind Robotics cash runway?"},
             "should_accept": True, "expect": {"artifact_contains": {"brief.md": ["a phrase that is not there"]}}},
        ],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    (tmp_path / "responders.py").write_text((evalsuite.find_suite("verified_brief").parent / "responders.py").read_text())
    return path


async def test_report_separates_false_accepts_false_rejects_and_failed_expectations(tmp_path):
    report = await evalsuite.run_suite(_weak_suite(tmp_path), out_dir=tmp_path / "rep")
    outcome = {c["id"]: c["outcome"] for c in report["cases"]}
    assert outcome == {"ok": "true_accept", "wrongly_expected_to_stop": "false_accept",
                       "wrongly_expected_to_pass": "false_reject", "unmet_expectation": "expectation_failed"}
    s = report["summary"]
    assert (s["correct"], s["false_accepts"], s["false_rejects"], s["expectation_failures"]) == (1, 1, 1, 1)
    assert s["false_accept_rate"] == 1.0 and s["true_accepts"] == 1

    better = json.loads(json.dumps(report))
    for c in better["cases"]:
        c["outcome"] = "true_accept"
    better["summary"]["false_accepts"] = 0
    diff = evalsuite.compare(report, better)
    assert diff["regressed"] and diff["deltas"]["false_accepts"] == {"was": 0, "now": 1, "better": False}
    assert {c["id"] for c in diff["changed_cases"]} == {"wrongly_expected_to_stop", "wrongly_expected_to_pass", "unmet_expectation"}


def test_suite_validation_and_cli_exit_codes(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"workflow": "verified_brief", "cases": [{"id": "a"}]}))
    with pytest.raises(evalsuite.SuiteError, match="should_accept"):
        evalsuite.load_suite(bad)
    bad.write_text(yaml.safe_dump({"workflow": "verified_brief", "cases": [{"id": "a b", "should_accept": True}]}))
    with pytest.raises(evalsuite.SuiteError, match="case id"):
        evalsuite.load_suite(bad)
    with pytest.raises(evalsuite.SuiteError, match="neither"):
        evalsuite.find_suite("no_such_workflow")
    runner = CliRunner()
    res = runner.invoke(app, ["eval", str(_weak_suite(tmp_path)), "--out", str(tmp_path / "r1")])
    assert res.exit_code == EXIT_EVAL_FAILED and "false_accept" in res.output
    res = runner.invoke(app, ["eval", "verified_brief", "--case", "single_fact", "--out", str(tmp_path / "r2"), "--json"])
    assert res.exit_code == 0 and json.loads(res.output)["summary"]["correct"] == 1
    again = runner.invoke(app, ["eval", "verified_brief", "--case", "single_fact", "--out", str(tmp_path / "r2")])
    assert again.exit_code == 1, "a report is never silently overwritten"
