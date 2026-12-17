"""Audit layer: trace summary, approval package, recorded decision, redaction (offline)."""
from __future__ import annotations

import hashlib
import json

import pytest

from agent_forge.runtime.audit import (
    build_approval_package,
    record_decision,
    redact,
    summarize_trace,
)
from agent_forge.runtime.state import RunStore, read_trace, verify_trace
from agent_forge.runtime.types import Contract, NodeSpec, OutputSpec, WorkflowSpec

# --------------------------------------------------------------------------- #
# summarize_trace
# --------------------------------------------------------------------------- #

TRACE = [
    {"seq": 1, "ts": "2026-01-01T00:00:00.000+00:00", "kind": "run.start"},
    {"ts": "2026-01-01T00:00:01.000+00:00", "kind": "llm.call", "node_id": "discover", "ok": True,
     "prompt_tokens": 100, "completion_tokens": 20, "cost_usd": 0.01},
    {"ts": "2026-01-01T00:00:02.000+00:00", "kind": "llm.call", "node_id": "draft", "ok": True,
     "tokens": {"prompt_tokens": 50, "completion_tokens": 10}, "cost_usd": 0.02},
    {"ts": "2026-01-01T00:00:02.500+00:00", "kind": "llm.call", "node_id": "draft", "ok": False, "cost_usd": 0.0},
    {"ts": "2026-01-01T00:00:03.000+00:00", "kind": "tool.requested", "node_id": "discover", "tool": "search_corpus"},
    {"ts": "2026-01-01T00:00:03.100+00:00", "kind": "tool.result", "node_id": "discover", "ok": True},
    {"ts": "2026-01-01T00:00:03.200+00:00", "kind": "tool.requested", "node_id": "draft", "tool": "write_file"},
    {"ts": "2026-01-01T00:00:03.300+00:00", "kind": "tool.result", "node_id": "draft", "ok": False},
    {"ts": "2026-01-01T00:00:04.000+00:00", "kind": "gate.verdict", "event": "PreStop", "gate": "verify_claims",
     "node_id": "draft", "attempt": 1, "decision": "repair", "defects": ["CITATION_MISSING"]},
    {"ts": "2026-01-01T00:00:04.100+00:00", "kind": "loop.attempt.end", "node_id": "draft", "attempt": 1,
     "decision": "repair", "cost_usd": 0.02},
    {"ts": "2026-01-01T00:00:05.000+00:00", "kind": "gate.verdict", "event": "PreStop", "gate": "verify_claims",
     "node_id": "draft", "attempt": 2, "decision": "allow", "defects": []},
    {"ts": "2026-01-01T00:00:05.050+00:00", "kind": "gate.verdict", "event": "PreToolUse", "gate": "forbid_paths",
     "node_id": "draft", "decision": "deny", "defect_codes": ["PATH_FORBIDDEN"]},
    {"ts": "2026-01-01T00:00:05.100+00:00", "kind": "loop.attempt.end", "node_id": "draft", "attempt": 2,
     "decision": "allow", "cost_usd": 0.0},
    {"ts": "2026-01-01T00:00:05.200+00:00", "kind": "loop.terminal", "node_id": "draft", "state": "ACCEPTED",
     "reason": "accepted", "attempts": 2},
    {"ts": "2026-01-01T00:00:06.500+00:00", "kind": "run.end"},
]


def test_summarize_trace_totals():
    s = summarize_trace(TRACE)
    assert s.events == len(TRACE)
    assert s.llm_calls == 3 and s.llm_failures == 1
    assert (s.prompt_tokens, s.completion_tokens, s.total_tokens) == (150, 30, 180)
    assert s.cost_usd == pytest.approx(0.03)
    assert s.tool_calls == 2 and s.tool_failures == 1
    assert s.gate_verdicts == {"repair": 1, "allow": 1, "deny": 1}
    assert s.kinds["llm.call"] == 3
    assert s.first_ts == TRACE[0]["ts"] and s.last_ts == TRACE[-1]["ts"]
    assert s.duration_s == 6.5


def test_summarize_trace_final_gate_verdicts_and_nodes():
    s = summarize_trace(TRACE)
    finals = {(g.event, g.gate, g.node_id): g for g in s.gates}
    claims = finals[("PreStop", "verify_claims", "draft")]
    assert claims.decision == "allow" and claims.attempt == 2 and claims.verdicts == 2  # last verdict wins
    assert finals[("PreToolUse", "forbid_paths", "draft")].defect_codes == ["PATH_FORBIDDEN"]

    draft = s.nodes["draft"]
    assert draft.attempts == 2 and draft.state == "ACCEPTED" and draft.reason == "accepted"
    assert draft.cost_usd == pytest.approx(0.02) and draft.llm_calls == 2 and draft.tool_calls == 1
    assert s.nodes["discover"].cost_usd == pytest.approx(0.01)


def test_summarize_empty_trace():
    s = summarize_trace([])
    assert s.events == 0 and s.duration_s is None and s.gates == [] and s.nodes == {}


# --------------------------------------------------------------------------- #
# approval package
# --------------------------------------------------------------------------- #

OUTPUT = {
    "title": "Brief",
    "body_markdown": "Cats sleep a lot [C1].",
    "claims": [
        {"id": "C1", "text": "Cats sleep most of the day", "source_ids": ["S1"], "quote": "sleep 12 to 16 hours",
         "stance": "supports", "confidence": 0.9},
        {"id": "C2", "text": "Dogs | bark", "source_ids": ["S9"], "quote": "woof"},
    ],
    "sources": [
        {"id": "S1", "title": "Cat facts", "url": "corpus/cats.md", "excerpt": "Adult cats sleep 12 to 16 hours a day."}
    ],
    "caveats": ["Only one source was available on cats."],
}


@pytest.fixture
def run(tmp_path):
    store = RunStore.create(tmp_path / "runs", "run-42")
    store.init_git()
    (store.workspace / "brief.md").write_text("# Brief\n\nCats sleep a lot [C1].\n")
    (store.workspace / "claims.json").write_text(json.dumps({"claims": ["C1"]}))
    store.checkpoint("draft: attempt 1 accepted")
    for ev in TRACE:
        store.tracer.emit(ev["kind"], **{k: v for k, v in ev.items() if k not in ("kind", "ts", "seq")})
    store.set_node("draft", status="ACCEPTED", reason="accepted", attempts=[{}, {}], defects=[])
    contract = Contract(
        name="verified_brief", version="1.2.0", description="Evidence-backed brief.",
        required_outputs=[
            OutputSpec(name="brief", path="brief.md", description="The brief"),
            OutputSpec(name="claims", path="claims.json"),
            OutputSpec(name="appendix", path="appendix.md"),
        ],
        definition_of_done=["Every claim cites a source", "Contradictions are stated"],
        cost_cap_usd=2.0, tool_budget=40,
    )
    workflow = WorkflowSpec(
        name="verified_brief",
        nodes=[NodeSpec(id="discover", worker="w:run"), NodeSpec(id="draft", worker="w:run")],
        final_node="draft",
    )
    result = {
        "status": "AWAITING_APPROVAL", "final_node": "draft", "output": OUTPUT,
        "nodes": {
            "discover": {"status": "ACCEPTED", "reason": "accepted", "defects": []},
            "draft": {"status": "EXHAUSTED", "reason": "max_attempts", "defects": [
                {"code": "CITATION_MISSING", "location": "C2", "message": "source S9 not found",
                 "remediation_action": "cite a listed source", "severity": "error"}]},
        },
        "budget": {"cost_usd": 0.03, "cost_cap_usd": 2.0, "tool_calls": 2, "tool_budget": 40,
                   "prompt_tokens": 150, "completion_tokens": 30},
    }
    manifest = {"contract.yaml": "a" * 64, "evals/verify_claims.py": "b" * 64}
    return store, contract, workflow, result, manifest


def test_approval_package_contents(run):
    store, contract, workflow, result, manifest = run
    path = build_approval_package(store, contract=contract, workflow=workflow, result=result, manifest=manifest)
    assert path == store.run_dir / "approval_package.md"
    md = path.read_text()

    # header, contract, definition of done
    assert "run `run-42`" in md and "`AWAITING_APPROVAL`" in md and "verified_brief v1.2.0" in md
    assert "- [ ] Every claim cites a source" in md
    # artifacts inline: markdown as-is, json fenced, missing flagged
    assert "Cats sleep a lot [C1]." in md
    assert '```json\n{\n  "claims": [' in md
    assert "**MISSING:** required output was not produced." in md
    # traceability claim -> quote -> source, missing source flagged, pipes escaped
    assert '| C1 | Cats sleep most of the day | supports | "sleep 12 to 16 hours" | S1: Cat facts (corpus/cats.md) | ok |' in md
    assert "MISSING SOURCE: S9" in md and "Dogs \\| bark" in md
    # gate table with final verdicts
    assert "| PreStop | verify_claims | draft | ALLOW | 2 | - |" in md
    assert "| PreToolUse | forbid_paths | draft | DENY | 1 | PATH_FORBIDDEN |" in md
    # unresolved defects + caveats
    assert "| draft | error | CITATION_MISSING | C2 | source S9 not found | cite a listed source |" in md
    assert "Only one source was available on cats." in md
    assert "Node `draft` ended EXHAUSTED (max_attempts)." in md
    # budget vs caps
    assert "| Cost (USD) | 0.0300 | 2 |" in md and "| Tool calls | 2 | 40 |" in md
    # integrity: trace + manifest + git
    assert "Trace hash chain: **OK**" in md
    assert f"| evals/verify_claims.py | `{'b' * 64}` |" in md
    assert "brief.md" in md and "2 files changed" in md and "+Cats sleep a lot [C1]." in md
    # decision block
    assert "agent-forge approve run-42 --reviewer <name>" in md
    assert 'agent-forge approve run-42 --reject --note "..."' in md


def test_approval_package_json_twin_and_trace_event(run):
    store, contract, workflow, result, manifest = run
    path = build_approval_package(store, contract=contract, workflow=workflow, result=result, manifest=manifest)
    twin = json.loads((store.run_dir / "approval_package.json").read_text())

    assert twin["run_id"] == "run-42" and twin["status"] == "AWAITING_APPROVAL"
    assert twin["package_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert twin["trace"]["ok"] is True and twin["trace"]["summary"]["llm_calls"] == 3
    assert twin["claim_flags"] == ["claim C2: MISSING SOURCE: S9"]
    assert [a["present"] for a in twin["artifacts"]] == [True, True, False]
    assert twin["unresolved_defects"][0]["code"] == "CITATION_MISSING"
    assert twin["manifest"] == manifest and twin["budget"]["cost_cap_usd"] == 2.0

    last = read_trace(store.trace_path)[-1]
    assert last["kind"] == "approval.requested" and last["package_sha256"] == twin["package_sha256"]
    assert verify_trace(store.trace_path)[0]


def test_approval_package_is_defensive(tmp_path):
    """Empty result, no workflow, no manifest, no git, no trace events: still produces a package."""
    store = RunStore.create(tmp_path / "runs", "bare")
    big = "x" * 30_000
    (store.workspace / "big.txt").write_text(big)
    contract = Contract(name="c", required_outputs=[OutputSpec(name="big", path="big.txt")])
    md = build_approval_package(store, contract=contract, workflow=None, result={}).read_text()

    assert "`RUNNING`" in md and "NOT accepted by the gates" in md
    assert "Truncated: showing the first 20000 of 30000 bytes" in md and big not in md
    assert "workspace is not a git repository" in md
    assert "No immutable-file manifest was supplied." in md
    assert "nothing to trace" in md and "No gate verdicts" in md
    assert "agent-forge approve bare --reviewer <name>" in md


def test_approval_package_reports_broken_trace_and_redacts(run):
    store, contract, workflow, result, _ = run
    lines = store.trace_path.read_text().splitlines()
    lines[1] = lines[1].replace("discover", "tampered")
    store.trace_path.write_text("\n".join(lines) + "\n")

    md = build_approval_package(
        store, contract=contract, workflow=workflow, result=result, redact_patterns=[r"Cat facts"]
    ).read_text()
    assert "Trace hash chain: **FAILED**" in md and "Trace integrity check FAILED" in md
    assert "Cat facts" not in md and "[REDACTED]" in md


# --------------------------------------------------------------------------- #
# record_decision
# --------------------------------------------------------------------------- #


def test_record_decision_requires_package(tmp_path):
    store = RunStore.create(tmp_path / "runs", "r")
    with pytest.raises(ValueError, match="no approval package"):
        record_decision(store, "approved", "ana")


def test_record_decision_binds_package_hash_and_updates_state(run):
    store, contract, workflow, result, manifest = run
    path = build_approval_package(store, contract=contract, workflow=workflow, result=result, manifest=manifest)
    rec = record_decision(store, "approved", "ana", note="looks right")

    assert rec["decision"] == "approved" and rec["reviewer"] == "ana" and rec["note"] == "looks right"
    assert rec["package_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert rec["package_unmodified"] is True
    assert rec["workspace_head"] == store.head() and rec["timestamp"]
    assert json.loads((store.run_dir / "decision.json").read_text()) == rec
    state = store.load_state()
    assert state["status"] == "APPROVED" and state["decision"]["reviewer"] == "ana"
    last = read_trace(store.trace_path)[-1]
    assert last["kind"] == "approval.decision" and last["decision"] == "approved"


def test_record_decision_reject_detects_edited_package_and_keeps_history(run):
    store, contract, workflow, result, manifest = run
    path = build_approval_package(store, contract=contract, workflow=workflow, result=result, manifest=manifest)
    record_decision(store, "approved", "ana")
    path.write_text(path.read_text() + "\nedited after the fact\n")
    rec = record_decision(store, "rejected", "ben", note="package was edited")

    assert rec["package_unmodified"] is False
    assert store.load_state()["status"] == "REJECTED"
    assert [h["decision"] for h in rec["history"]] == ["approved"]
    with pytest.raises(ValueError):
        record_decision(store, "maybe", "ben")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# redact
# --------------------------------------------------------------------------- #


def test_redact_nested():
    data = {
        "key": "sk-abc123XYZ",
        "nested": {"list": ["token sk-zzz999 here", 7, None, {"deep": "mail a@b.co now"}], "n": 1.5},
        "tuple": ("sk-qqq111",),
        "sk-keyname": True,
    }
    out = redact(data, [r"sk-[A-Za-z0-9]+", r"[\w.]+@[\w.]+"])
    assert out == {
        "key": "[REDACTED]",
        "nested": {"list": ["token [REDACTED] here", 7, None, {"deep": "mail [REDACTED] now"}], "n": 1.5},
        "tuple": ["[REDACTED]"],
        "sk-keyname": True,
    }
    assert data["key"] == "sk-abc123XYZ"  # input not mutated
    assert redact("plain sk-1", []) == "plain sk-1"
    assert redact("plain sk-1", [r"sk-\d"]) == "plain [REDACTED]"
