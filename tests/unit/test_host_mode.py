"""Host mode: the assistant driving agent-forge is the model; gates, budgets and the loop are unchanged."""
from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from agent_forge.cli import EXIT_AWAITING_MODEL, app
from agent_forge.engine import resolve_workflow_dir, resume_run, run_workflow
from agent_forge.mcp_server import ForgeService
from agent_forge.runtime.contracts import resolve_callable
from agent_forge.runtime.host import MAX_INVALID_ANSWERS, pending_requests, submit_answer
from agent_forge.runtime.state import RunStore, read_trace, verify_trace

QUESTION = "What was Northwind Robotics revenue in FY2025?"
PACK = resolve_workflow_dir("verified_brief")
BASE = resolve_callable("mock.py:responder", PACK)


def good(request: dict) -> dict:
    """A well-behaved host: answer the request the way the pack's deterministic stand-in would."""
    reply = BASE("host", request["messages"], {"json_schema": request["json_schema"]})
    return json.loads(reply) if isinstance(reply, str) else reply


def bad_quote(request: dict) -> dict:
    answer = good(request)
    if answer.get("claims"):
        answer["claims"][0]["quote"] = "An invented sentence that appears in no source at all."
        answer["claims"][0]["text"] = answer["claims"][0]["quote"]
    return answer


async def drive(tmp_path, answer=good, run_id="h1", max_rounds=12):
    result = await run_workflow("verified_brief", {"question": QUESTION}, runs_root=tmp_path, run_id=run_id, host=True)
    seen: list[list[str]] = []
    while result.status == "AWAITING_MODEL" and len(seen) < max_rounds:
        seen.append([r["request_id"] for r in result.pending])
        store = RunStore.open(tmp_path, run_id)
        for req in result.pending:
            submit_answer(store, req["request_id"], answer(req), answered_by="test-host")
        result = await resume_run(run_id, runs_root=tmp_path, retry_blocked=False)
    return result, seen


async def to_claims_round(tmp_path, run_id="h1"):
    """Start a host run and answer the two search-plan requests, so the claim requests are pending."""
    first = await run_workflow("verified_brief", {"question": QUESTION}, runs_root=tmp_path, run_id=run_id, host=True)
    store = RunStore.open(tmp_path, run_id)
    assert all("queries" in r["json_schema"]["properties"] for r in first.pending), "round 1 asks for search plans"
    for req in first.pending:
        submit_answer(store, req["request_id"], good(req))
    second = await resume_run(run_id, runs_root=tmp_path, retry_blocked=False)
    assert sorted(r["request_id"] for r in second.pending) == ["challenge.a1.c2", "discover.a1.c2"]
    return second, store


def kinds(run_dir, kind):
    return [e for e in read_trace(run_dir / "trace.jsonl") if e["kind"] == kind]


async def test_run_pauses_for_the_host_and_finishes_through_the_gates(tmp_path):
    first = await run_workflow("verified_brief", {"question": QUESTION}, runs_root=tmp_path, run_id="h0", host=True)
    assert first.status == "AWAITING_MODEL"
    assert sorted(r["request_id"] for r in first.pending) == ["challenge.a1.c1", "discover.a1.c1"]  # both branches at once
    req = first.pending[0]
    assert req["json_schema"]["properties"]["queries"] and req["messages"][0]["role"] == "system"
    assert first.nodes["synthesize"]["status"] == "SKIPPED" and not (first.run_dir / "workspace/brief.md").exists()
    assert json.loads((first.run_dir / "state.json").read_text())["status"] == "AWAITING_MODEL"

    result, rounds = await drive(tmp_path)
    assert result.status == "ACCEPTED", result.reason
    assert [sorted(r) for r in rounds] == [["challenge.a1.c1", "discover.a1.c1"],   # search plans
                                           ["challenge.a1.c2", "discover.a1.c2"],   # claims
                                           ["synthesize.a1.c1"]]
    assert all(n["attempts"] == 1 for n in result.nodes.values()), "waiting for the host must not consume attempts"
    state = json.loads((result.run_dir / "state.json").read_text())
    assert state["retry_count"] == 0, "continuing after an answer is not a retry"
    calls = kinds(result.run_dir, "llm.call")
    assert {c["model"] for c in calls} == {"host/worker", "host/verifier", "host/orchestrator"}
    assert len(calls) == 5 + 2, "plan and claims per branch, the brief plan, and the two plans replayed once"
    assert all(c["answered_by"] == "test-host" and c["cost_usd"] == 0 for c in calls)
    assert result.budget["cost_usd"] == 0 and result.budget["tool_calls"] <= 17, "replayed attempts are not charged twice"
    assert verify_trace(result.run_dir / "trace.jsonl")[0]
    assert "[C1]" in (result.run_dir / "workspace/brief.md").read_text()


async def test_a_rejected_answer_comes_back_as_a_repair_request_with_the_defects(tmp_path):
    state = {"n": 0}

    def once_bad(req):
        if req["node_id"] == "discover" and state["n"] == 0:
            state["n"] += 1
            return bad_quote(req)
        return good(req)

    first, store = await to_claims_round(tmp_path)
    for req in first.pending:
        submit_answer(store, req["request_id"], once_bad(req))
    second = await resume_run("h1", runs_root=tmp_path, retry_blocked=False)
    assert second.status == "AWAITING_MODEL"
    repair = next(r for r in second.pending if r["node_id"] == "discover")
    assert repair["request_id"] == "discover.a2.c1" and repair["attempt"] == 2
    prompt = "\n".join(m["content"] for m in repair["messages"])
    codes = {d["code"] for d in (store.get_node("discover") or {})["defects"]}
    assert codes and all(code in prompt for code in codes), "the gate's defect list must be the work order"
    assert "An invented sentence" in prompt, "the previous output must be in the repair request"

    for req in second.pending:
        submit_answer(store, req["request_id"], good(req))
    result = await resume_run("h1", runs_root=tmp_path, retry_blocked=False)
    while result.status == "AWAITING_MODEL":
        for req in result.pending:
            submit_answer(store, req["request_id"], good(req))
        result = await resume_run("h1", runs_root=tmp_path, retry_blocked=False)
    assert result.status == "ACCEPTED" and result.nodes["discover"]["attempts"] == 2
    searches = [e for e in kinds(result.run_dir, "tool.requested") if e.get("tool") == "search_passages" and e.get("node_id") == "discover"]
    assert result.budget["tool_calls"] <= 15 + 2, "a repair in a later process reads its retrieval back: no new searches charged"
    assert len(searches) <= 2 * 3, "searches happen only in the (replayed) first attempt, never in the repair"


async def test_the_host_cannot_talk_its_way_past_the_gates_or_the_attempt_limit(tmp_path):
    result, rounds = await drive(tmp_path, answer=lambda r: bad_quote(r) if r["node_id"] == "discover" else good(r))
    assert result.status in ("BLOCKED", "EXHAUSTED") and not result.pending
    assert result.nodes["discover"]["status"] in ("BLOCKED", "EXHAUSTED")
    assert result.nodes["discover"]["attempts"] <= 3, "max_attempts is counted by the runtime, not the host"
    assert not (result.run_dir / "workspace/brief.md").exists()
    discover_requests = [rid for r in rounds for rid in r if rid.startswith("discover.")]
    assert discover_requests == ["discover.a1.c1", "discover.a1.c2", "discover.a2.c1", "discover.a3.c1"], \
        "one search plan, then one claims request per attempt: the plan is not asked for again"


async def test_an_answer_that_does_not_fit_the_schema_is_returned_not_counted(tmp_path):
    first, store = await to_claims_round(tmp_path)
    for req in first.pending:
        submit_answer(store, req["request_id"], {"claims": "not a list"} if req["node_id"] == "discover" else good(req))
    second = await resume_run("h1", runs_root=tmp_path, retry_blocked=False)
    again = next(r for r in second.pending if r["node_id"] == "discover")
    assert again["request_id"] == "discover.a1.c2" and again["invalid_submissions"] == 1
    assert "claims" in again["validation_error"]
    assert second.nodes["discover"]["attempts"] == 0, "a malformed answer is not an attempt"

    for _ in range(MAX_INVALID_ANSWERS - 1):  # keep sending garbage: the attempt then fails, bounded
        for req in pending_requests(store):
            submit_answer(store, req["request_id"], {"claims": 1} if req["node_id"] == "discover" else good(req))
        second = await resume_run("h1", runs_root=tmp_path, retry_blocked=False)
    assert (store.get_node("discover") or {})["attempts"], "repeated malformed answers cost the attempt"
    assert kinds(second.run_dir, "host.answer_invalid")


async def test_submit_refuses_unknown_duplicate_and_unsafe_request_ids(tmp_path):
    first = await run_workflow("verified_brief", {"question": QUESTION}, runs_root=tmp_path, run_id="h1", host=True)
    store = RunStore.open(tmp_path, "h1")
    rid = first.pending[0]["request_id"]
    for bad in ("nope.a1.c1", "../state", "synthesize.a1.c1", ""):
        with pytest.raises(ValueError):
            submit_answer(store, bad, {})
    submit_answer(store, rid, good(first.pending[0]))
    with pytest.raises(ValueError):
        submit_answer(store, rid, {})
    assert [r["request_id"] for r in pending_requests(store)] == [first.pending[1]["request_id"]]


def test_cli_host_flow(tmp_path):
    runner = CliRunner()
    base = ["--runs-root", str(tmp_path)]
    res = runner.invoke(app, ["run", "verified_brief", "--host", "--run-id", "c1", "-i", f"question={QUESTION}", "-q", *base])
    assert res.exit_code == EXIT_AWAITING_MODEL, res.output
    listing = json.loads(runner.invoke(app, ["pending", "c1", "--json", *base]).output)
    assert len(listing["pending"]) == 2
    code = None
    for _ in range(6):
        reqs = json.loads(runner.invoke(app, ["pending", "c1", "--json", *base]).output)["pending"]
        if not reqs:
            break
        for req in reqs:
            f = tmp_path / f"{req['request_id']}.json"
            f.write_text(json.dumps(good(req)))
            code = runner.invoke(app, ["answer", "c1", req["request_id"], str(f), "--by", "cli-test", "-q", *base]).exit_code
    assert code == 0
    assert json.loads((tmp_path / "c1/state.json").read_text())["status"] == "ACCEPTED"
    bad = runner.invoke(app, ["answer", "c1", "discover.a1.c1", str(tmp_path / "discover.a1.c1.json"), *base])
    assert bad.exit_code == 1


async def test_mcp_service_host_mode(tmp_path):
    svc = ForgeService(runs_root=tmp_path, host_mode=True)
    out = await svc.run_workflow("verified_brief", {"question": QUESTION})
    assert out["status"] == "AWAITING_MODEL" and out["ok"] is False and len(out["pending"]) == 2
    assert "host_submit_answers" in " ".join(out["next_steps"])
    partial = await svc.host_submit_answers(out["run_id"], {out["pending"][0]["request_id"]: good(out["pending"][0])})
    assert partial["status"] == "AWAITING_MODEL" and len(partial["pending"]) == 1
    out = await svc.host_submit_answers(out["run_id"], {partial["pending"][0]["request_id"]: good(partial["pending"][0])})
    assert out["status"] == "AWAITING_MODEL" and sorted(r["request_id"] for r in out["pending"]) == ["challenge.a1.c2", "discover.a1.c2"]
    out = await svc.host_submit_answers(out["run_id"], {r["request_id"]: good(r) for r in out["pending"]})
    assert out["status"] == "AWAITING_MODEL" and [r["node_id"] for r in out["pending"]] == ["synthesize"]
    out = await svc.host_submit_answers(out["run_id"], {r["request_id"]: good(r) for r in out["pending"]})
    assert out["status"] == "ACCEPTED" and out["ok"] is True and out["pending"] == []
    assert (await svc.host_pending(out["run_id"]))["pending"] == []
