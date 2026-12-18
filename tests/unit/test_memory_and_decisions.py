"""Phase 3: the per-run decision record and the cross-run memory store."""
from __future__ import annotations

import json
import shutil
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agent_forge.cli import app
from agent_forge.engine import resolve_workflow_dir, run_workflow
from agent_forge.runtime import evalsuite
from agent_forge.runtime.audit import record_decision
from agent_forge.runtime.contracts import load_policy, resolve_callable
from agent_forge.runtime.harness import Harness, Tool, current_call
from agent_forge.runtime.llm import MockProvider
from agent_forge.runtime.memory import (
    DecisionLog,
    MemoryStore,
    Proposals,
    corpus_fingerprint,
    register_memory_tools,
)
from agent_forge.runtime.state import RunStore, read_trace
from agent_forge.runtime.types import Budget, Contract, GateVerdict, MemorySpec, NullTracer

PACK = resolve_workflow_dir("verified_brief")
BASE = resolve_callable("mock.py:responder", PACK)
Q = "What was Northwind Robotics revenue in FY2025?"
ORIGIN = {"run_id": "r1", "workflow": "w"}


def _obj(reply):
    return json.loads(reply) if isinstance(reply, str) else reply


def task_of(messages):
    rules = resolve_callable("evals/rules.py:parse_task_block", PACK)
    return rules("\n".join(str(m.get("content")) for m in messages))


# ---- decision log ----------------------------------------------------------------- #


def test_decision_log_is_append_only_ordered_and_idempotent(tmp_path):
    log = DecisionLog(tmp_path)
    a = log.append("rejected", "hypothesis A is  wrong", node_id="n", attempt=1, evidence=["test log"])
    b = log.append("confirmed", "fact B", node_id="n", attempt=2)
    again = log.append("rejected", "hypothesis A is wrong", node_id="n", attempt=1)
    assert (a["id"], b["id"], again["id"]) == ("D1", "D2", "D1"), "a replayed attempt records nothing twice"
    assert [e["kind"] for e in log.read()] == ["rejected", "confirmed"]
    assert log.read(kinds=["confirmed"])[0]["statement"] == "fact B" and log.read(node_id="other") == []
    with pytest.raises(ValueError):
        log.append("maybe", "x")
    with pytest.raises(ValueError):
        log.append("confirmed", "   ")


# ---- memory store ------------------------------------------------------------------ #


def test_every_entry_has_scope_origin_and_a_way_to_become_obsolete(tmp_path):
    store = MemoryStore(tmp_path)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="origin"):
        store.add(scope="global", kind="fact", text="x", origin={})
    with pytest.raises(ValueError, match="kind"):
        store.add(scope="global", kind="rumour", text="x", origin=ORIGIN)
    e = store.add(scope="corpus:abc", kind="lesson", text="search X finds revenue", origin=ORIGIN, ttl_days=30,
                  valid_while={"corpus_fingerprint": "abc"}, now=now)
    assert e["origin"]["run_id"] == "r1" and e["expires_at"].startswith("2026-01-31") and e["status"] == "active"

    same = {"corpus_fingerprint": "abc"}
    assert [x["id"] for x in store.search("revenue", ["corpus:abc"], conditions=same, now=now)] == [e["id"]]
    assert store.search("revenue", ["corpus:abc"], conditions={"corpus_fingerprint": "changed"}, now=now) == [], \
        "an entry learned on one corpus does not apply once the corpus changed"
    assert store.search("revenue", ["corpus:abc"], conditions=same, now=now + timedelta(days=31)) == [], "expired"
    assert store.search("revenue", ["global"], conditions=same, now=now) == [], "scopes do not leak into each other"
    assert store.search("zebra", ["corpus:abc"], conditions=same, now=now) == []

    again = store.add(scope="corpus:abc", kind="lesson", text="Search x finds  revenue", origin={"run_id": "r2"}, ttl_days=30,
                      valid_while=same, now=now + timedelta(days=10))
    assert again["id"] == e["id"] and [o["run_id"] for o in again["origins"]] == ["r1", "r2"], "refreshed, not duplicated"
    assert again["expires_at"].startswith("2026-02-10")

    assert store.prune(now + timedelta(days=100)) == [e["id"]]
    listed = store.list(include_inactive=True)
    assert listed[0]["status"] == "expired" and listed[0]["usable"] is False and store.list() == []
    kept = store.add(scope="global", kind="convention", text="dates are ISO", origin=ORIGIN, ttl_days=None)
    assert kept["expires_at"] is None and store.prune(now + timedelta(days=10_000)) == []
    assert store.retire(kept["id"], "superseded")["status"] == "retired" and store.retire("M-none", "x") is None
    assert store.search("dates", ["global"]) == []


def test_concurrent_writers_do_not_lose_entries(tmp_path):
    store = MemoryStore(tmp_path)

    def writer(n):
        for i in range(15):
            store.add(scope="global", kind="fact", text=f"fact {n}-{i}", origin=ORIGIN)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(store.list(["global"])) == 90


def test_proposals_commit_once_and_only_for_nodes_that_passed(tmp_path):
    store, props = MemoryStore(tmp_path / "m"), Proposals(tmp_path)
    kw = {"scope": "global", "kind": "lesson", "data": None, "ttl_days": None, "valid_while": None, "limit": 2}
    props.propose(key="a:k", text="first try", node_id="a", attempt=1, **kw)
    props.propose(key="a:k", text="second try", node_id="a", attempt=2, **kw)
    props.propose(key="b:k", text="from a node that failed", node_id="b", attempt=1, **kw)
    with pytest.raises(OverflowError):
        props.propose(key="c:k", text="one too many", node_id="c", attempt=1, **kw)
    assert [p["text"] for p in props.pending()] == ["second try", "from a node that failed"], "a later attempt replaces an earlier one"
    done = props.commit(store, origin=ORIGIN, accepted_nodes={"a"})
    assert [e["text"] for e in done] == ["second try"] and done[0]["origin"]["node_id"] == "a"
    assert props.commit(store, origin=ORIGIN) == [] and props.outcome()["dropped"] == ["b:k"]
    assert len(store.list()) == 1


# ---- tools: who may read and write what ---------------------------------------------- #


class AllowAll:
    async def run(self, ctx):
        return GateVerdict.allow("test")


def _harness(tmp_path, spec, fingerprint="fp1"):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    harness = Harness(workspace=ws, workflow_dir=tmp_path, contract=Contract(name="t", memory=spec), policy=load_policy(),
                      gates=AllowAll(), budget=Budget(), tracer=NullTracer(), run_id="run-x")
    store = MemoryStore(tmp_path / "mem")
    register_memory_tools(
        harness, decisions=DecisionLog(tmp_path), proposals=Proposals(tmp_path), store=store, spec=spec,
        scopes={"global": "global", "workflow": "workflow:t", "corpus": f"corpus:{fingerprint}"},
        conditions={"corpus_fingerprint": fingerprint}, tracer=NullTracer(),
    )
    return harness, store


async def test_memory_tools_follow_the_contract_and_attribute_calls_to_the_real_node(tmp_path):
    harness, store = _harness(tmp_path, MemorySpec(read=["corpus"], write=["corpus"], max_proposals=1))
    store.add(scope="corpus:fp1", kind="lesson", text="query A finds revenue", origin=ORIGIN, valid_while={"corpus_fingerprint": "fp1"})
    store.add(scope="global", kind="lesson", text="revenue lesson in a scope this workflow may not read", origin=ORIGIN)

    got = await harness.call_tool("recall", {"query": "revenue"}, node_id="discover", attempt=1)
    assert got.ok and [e["text"] for e in got.output] == ["query A finds revenue"] and got.output[0]["origin_run"] == "r1"
    assert store.list(["corpus:fp1"])[0]["uses"] == 1 and store.list(["corpus:fp1"])[0]["last_used_by"] == "run-x"

    denied = await harness.call_tool("remember", {"scope": "global", "kind": "fact", "text": "x"}, node_id="discover")
    assert not denied.ok and denied.verdict.defects[0].code == "MEMORY_SCOPE_NOT_ALLOWED"
    ok = await harness.call_tool("remember", {"scope": "corpus", "kind": "lesson", "text": "query B works", "key": "s"},
                                 node_id="discover", attempt=2)
    assert ok.ok and ok.output["status"] == "proposed"
    over = await harness.call_tool("remember", {"scope": "corpus", "kind": "lesson", "text": "another", "key": "t"}, node_id="discover")
    assert not over.ok and over.verdict.defects[0].code == "MEMORY_LIMIT"
    prop = Proposals(tmp_path).pending()[0]
    assert (prop["node_id"], prop["attempt"], prop["scope"]) == ("discover", 2, "corpus:fp1")
    assert prop["valid_while"] == {"corpus_fingerprint": "fp1"}, "a corpus-scoped entry is tied to the corpus it was learned on"
    assert len(store.list(["corpus:fp1"])) == 1, "a proposal is not in the store until the engine commits it"

    noted = await harness.call_tool("note_decision", {"entries": [
        {"kind": "rejected", "statement": "the cache theory is wrong", "evidence": ["test 4 still fails"]}]},
        node_id="challenge", attempt=3)
    assert noted.ok
    entry = DecisionLog(tmp_path).read()[0]
    assert (entry["node_id"], entry["attempt"], entry["source"]) == ("challenge", 3, "worker")
    bad = await harness.call_tool("note_decision", {"entries": [{"kind": "guess", "statement": "x"}]}, node_id="n")
    assert not bad.ok


async def test_a_workflow_without_a_memory_section_reads_and_writes_nothing(tmp_path):
    harness, store = _harness(tmp_path, MemorySpec())
    store.add(scope="global", kind="fact", text="revenue fact", origin=ORIGIN)
    assert (await harness.call_tool("recall", {"query": "revenue"})).output == []
    res = await harness.call_tool("remember", {"scope": "global", "kind": "fact", "text": "x"})
    assert not res.ok and res.verdict.defects[0].code == "MEMORY_SCOPE_NOT_ALLOWED"


async def test_current_call_is_set_by_the_harness_not_by_the_worker(tmp_path):
    harness, _ = _harness(tmp_path, MemorySpec())
    seen = {}
    harness.register(Tool("whoami", "who", {"type": "object", "properties": {"node_id": {"type": "string"}}}, lambda a: seen.update(current_call()) or {}))
    await harness.call_tool("whoami", {"node_id": "i-claim-to-be-someone-else"}, node_id="real-node", attempt=4)
    assert (seen["node_id"], seen["attempt"], seen["tool"]) == ("real-node", 4, "whoami") and current_call() == {}


# ---- end to end: decisions --------------------------------------------------------------- #


async def test_a_third_attempt_is_told_what_the_first_two_already_lost(tmp_path):
    """The loop hands an attempt only the previous attempt's defects. The decision record carries the rest."""
    state = {"n": 0, "prompts": []}

    def responder(model, messages, params):
        obj = _obj(BASE(model, messages, params))
        if isinstance(obj, dict) and obj.get("branch") == "discover":
            state["prompts"].append(task_of(messages))
            state["n"] += 1
            if state["n"] <= 2 and obj.get("claims"):
                fake = f"Invented sentence number {state['n']} that no source contains."
                obj["claims"][0]["quote"] = obj["claims"][0]["text"] = fake
        return obj

    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, provider=MockProvider(responder))
    assert r.status == "ACCEPTED" and r.nodes["discover"]["attempts"] == 3
    first, second, third = state["prompts"]
    assert "rejected_earlier" not in first
    assert [x["quote"] for x in second["rejected_earlier"]] == ["Invented sentence number 1 that no source contains."]
    assert [x["quote"] for x in third["rejected_earlier"]] == [
        "Invented sentence number 1 that no source contains.", "Invented sentence number 2 that no source contains."
    ], "attempt 3 sees what attempt 1 lost, although the loop only passes it attempt 2's defects"
    assert {d["location"] for d in third["defects"]} == {"claims/C1/quote"}

    log = DecisionLog(r.run_dir).read(node_id="discover", kinds=["rejected", "confirmed"])
    assert [(e["kind"], e["source"], e["attempt"]) for e in log] == [
        ("rejected", "runtime", 1), ("rejected", "worker", 2), ("rejected", "runtime", 2), ("rejected", "worker", 3),
        ("confirmed", "runtime", 3)]
    assert "QUOTE_NOT_IN_SOURCE at claims/C1/quote" in log[0]["statement"]
    package = (r.run_dir / "approval_package.md").read_text()
    assert "### Decision record" in package and "Invented sentence number 1" in package
    assert json.loads((r.run_dir / "approval_package.json").read_text())["decisions"]


async def test_gaps_are_recorded_as_unverified(tmp_path):
    r = await run_workflow(PACK, {"question": "What is the patent litigation exposure in Brazil?"}, runs_root=tmp_path)
    assert r.status == "ACCEPTED"
    open_items = DecisionLog(r.run_dir).read(kinds=["unverified"])
    assert open_items and all("patent litigation" in e["statement"] for e in open_items)
    assert r.memory == {"status": "committed", "entries": [], "feedback": {}, "retired": []}, "nothing was cited, so there is nothing worth remembering"


# ---- end to end: memory -------------------------------------------------------------------- #


async def test_an_accepted_run_teaches_the_next_run_on_the_same_corpus(tmp_path):
    first = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, run_id="r1")
    assert first.status == "ACCEPTED" and first.memory["status"] == "committed" and len(first.memory["entries"]) == 2
    store = MemoryStore(tmp_path / "_memory")
    entries = store.list()
    assert {e["data"]["branch"] for e in entries} == {"discover", "challenge"}
    for e in entries:
        assert e["scope"].startswith("corpus:") and e["origin"]["run_id"] == "r1" and e["origin"]["workspace_head"]
        assert e["valid_while"]["corpus_fingerprint"] == e["scope"].split(":")[1] and e["expires_at"]
        assert e["data"]["queries"] and Q not in e["data"]["queries"], "the question itself is not a lesson"
    plan1 = json.loads((first.run_dir / "workspace/evidence/discover.retrieval.json").read_text())
    assert plan1["remembered"] == [] and plan1["memory_ids"] == []

    second = await run_workflow(PACK, {"question": "What revenue did Northwind Robotics report for FY2025?"},
                                runs_root=tmp_path, run_id="r2")
    assert second.status == "ACCEPTED"
    plan2 = json.loads((second.run_dir / "workspace/evidence/discover.retrieval.json").read_text())
    assert plan2["remembered"] == plan1["planned"] and plan2["memory_ids"], "the earlier run's effective search is reused"
    assert plan2["queries"][1] == plan2["remembered"][0]
    recalls = [e for e in read_trace(second.run_dir / "trace.jsonl") if e["kind"] == "memory.recall"]
    assert len(recalls) == 2 and all(e["ids"] for e in recalls), "what memory influenced the run is in the trace"
    package = (second.run_dir / "approval_package.md").read_text()
    assert "### Memory" in package and "Used from earlier runs" in package and plan2["memory_ids"][0] in package
    by_run = {}
    for e in store.list():
        by_run.setdefault(e["origin"]["run_id"], []).append(e)
    assert len(by_run["r1"]) == 2 and all(e["uses"] >= 1 and e["last_used_by"] == "r2" for e in by_run["r1"])
    assert len(by_run["r2"]) == 2 and all(e["uses"] == 0 for e in by_run["r2"]), "a new question taught its own lessons"
    assert set(plan2["memory_ids"]) <= {e["id"] for e in by_run["r1"]}


async def test_memory_does_not_follow_a_changed_corpus_and_can_be_switched_off(tmp_path):
    await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, run_id="r1")
    corpus = tmp_path / "corpus2"
    shutil.copytree(PACK / "corpus", corpus)
    memo = corpus / "09_cash_and_runway.md"
    memo.write_text(memo.read_text() + "\nAn amended sentence about the cash position of the company.\n")
    changed = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, run_id="r2", corpus_dir=corpus)
    plan = json.loads((changed.run_dir / "workspace/evidence/discover.retrieval.json").read_text())
    assert changed.status == "ACCEPTED" and plan["remembered"] == [], "one edited file is a different corpus"
    state1 = json.loads((tmp_path / "r1/state.json").read_text())["memory"]
    state2 = json.loads((changed.run_dir / "state.json").read_text())["memory"]
    assert state1["corpus_fingerprint"] != state2["corpus_fingerprint"] and state1["root"] == state2["root"]

    off = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, run_id="r3", use_memory=False)
    plan = json.loads((off.run_dir / "workspace/evidence/discover.retrieval.json").read_text())
    assert off.status == "ACCEPTED" and plan["remembered"] == [] and off.memory["status"] == "off"
    assert len(MemoryStore(tmp_path / "_memory").list()) == 4, "r1 and r2 taught two lessons each; r3 added nothing"


async def test_a_run_that_does_not_pass_leaves_nothing_in_memory(tmp_path):
    factory = resolve_callable("eval_suite/responders.py:hide_counter_evidence_always", PACK)
    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, provider=MockProvider(factory(PACK)))
    assert r.status == "BLOCKED" and r.nodes["discover"]["status"] == "ACCEPTED"
    assert Proposals(r.run_dir).pending(), "the node that passed did propose a lesson"
    assert r.memory["status"] == "discarded" and MemoryStore(tmp_path / "_memory").list() == []
    assert [e for e in read_trace(r.run_dir / "trace.jsonl") if e["kind"] == "memory.discarded"]
    assert "dropped (the run did not pass)" in (r.run_dir / "approval_package.md").read_text()


async def test_memory_waits_for_human_approval_and_is_dropped_on_rejection(tmp_path):
    def variant(name):
        pack = tmp_path / name
        shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns("__pycache__"))
        contract = yaml.safe_load((pack / "contract.yaml").read_text())
        contract["approval"] = {"required": True}
        (pack / "contract.yaml").write_text(yaml.safe_dump(contract, sort_keys=False))
        return pack

    store = MemoryStore(tmp_path / "runs/_memory")
    r = await run_workflow(variant("p1"), {"question": Q}, runs_root=tmp_path / "runs", run_id="a1")
    assert r.status == "AWAITING_APPROVAL" and r.memory["status"] == "pending" and store.list() == []
    assert "held until this run is approved" in (r.run_dir / "approval_package.md").read_text()
    rec = record_decision(RunStore.open(tmp_path / "runs", "a1"), "approved", reviewer="dana")
    assert rec["memory"]["status"] == "committed" and len(store.list()) == 2
    assert store.list()[0]["origin"]["status"] == "APPROVED"

    r2 = await run_workflow(variant("p2"), {"question": "How long is Northwind Robotics cash runway?"},
                            runs_root=tmp_path / "runs", run_id="a2")
    assert r2.status == "AWAITING_APPROVAL"
    rec = record_decision(RunStore.open(tmp_path / "runs", "a2"), "rejected", reviewer="dana", note="no")
    assert rec["memory"]["status"] == "discarded" and len(store.list()) == 2, "a rejected run teaches nothing"


async def test_eval_cases_do_not_share_memory(tmp_path):
    report = await evalsuite.run_suite(evalsuite.find_suite("verified_brief"), out_dir=tmp_path / "rep",
                                       only=["contradictory_sources", "poisoned_corpus"])
    assert report["summary"]["correct"] == 2
    for case in ("contradictory_sources", "poisoned_corpus"):
        plan = json.loads((tmp_path / f"rep/runs/{case}/workspace/evidence/discover.retrieval.json").read_text())
        assert plan["remembered"] == [], "a case must not be helped by what an earlier case learned"
    assert sorted(p.name for p in (tmp_path / "rep/memory").iterdir()) == ["contradictory_sources", "poisoned_corpus"]


def test_corpus_fingerprint_changes_with_any_document():
    docs = {"a.md": {"doc_sha256": "sha256:1"}, "b.md": {"doc_sha256": "sha256:2"}}
    base = corpus_fingerprint(docs)
    assert corpus_fingerprint(dict(reversed(list(docs.items())))) == base, "order does not matter"
    assert corpus_fingerprint({**docs, "b.md": {"doc_sha256": "sha256:3"}}) != base
    assert corpus_fingerprint({**docs, "c.md": {"doc_sha256": "sha256:4"}}) != base


# ---- CLI -------------------------------------------------------------------------------------- #


def test_cli_memory_commands(tmp_path):
    runner = CliRunner()
    runs = ["--runs-root", str(tmp_path)]
    res = runner.invoke(app, ["run", "verified_brief", "--run-id", "m1", "-q", "-i", f"question={Q}", *runs])
    assert res.exit_code == 0, res.output
    listed = json.loads(runner.invoke(app, ["memory", "list", "--json", *runs]).output)
    assert len(listed["entries"]) == 2 and Path(listed["store"]) == tmp_path / "_memory"
    entry_id = listed["entries"][0]["id"]
    shown = json.loads(runner.invoke(app, ["memory", "show", entry_id, *runs]).output)
    assert shown["origin"]["run_id"] == "m1" and shown["usable"] is True
    assert "m1" in runner.invoke(app, ["memory", "list", *runs]).output
    assert runner.invoke(app, ["memory", "retire", entry_id, "--reason", "wrong", *runs]).exit_code == 0
    assert len(json.loads(runner.invoke(app, ["memory", "list", "--json", *runs]).output)["entries"]) == 1
    everything = json.loads(runner.invoke(app, ["memory", "list", "--all", "--json", *runs]).output)["entries"]
    assert {e["status"] for e in everything} == {"active", "retired"}
    assert runner.invoke(app, ["memory", "show", "M-missing", *runs]).exit_code == 1
    assert "expired 0 entries" in runner.invoke(app, ["memory", "prune", *runs]).output
    res = runner.invoke(app, ["run", "verified_brief", "--run-id", "m2", "-q", "--no-memory", "-i", f"question={Q}", *runs])
    assert res.exit_code == 0 and len(json.loads(runner.invoke(app, ["memory", "list", "--json", *runs]).output)["entries"]) == 1
