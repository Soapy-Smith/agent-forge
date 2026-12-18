"""Phase 6: measured memory, replay of recorded runs, and the report over past runs."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_forge.cli import app
from agent_forge.engine import resolve_workflow_dir, resume_run, run_workflow
from agent_forge.runtime import learn
from agent_forge.runtime.contracts import resolve_callable
from agent_forge.runtime.host import pending_requests, submit_answer
from agent_forge.runtime.memory import RETIRE_AFTER, Feedback, MemoryStore, helped_rate, settle_run_memory
from agent_forge.runtime.state import RunStore, read_trace

BRIEF = resolve_workflow_dir("verified_brief")
CODE = resolve_workflow_dir("code_change")
Q = "What was Northwind Robotics revenue in FY2025?"
TASK = "apply_discount must clamp the percentage to 0..100 as its docstring says"
ORIGIN = {"run_id": "seed"}


# --------------------------------------------------------------------------- #
# measured memory
# --------------------------------------------------------------------------- #


def test_outcomes_are_counted_once_per_run_and_useless_entries_are_retired(tmp_path):
    store = MemoryStore(tmp_path)
    useless = store.add(scope="global", kind="lesson", text="look under the sofa", origin=ORIGIN)
    useful = store.add(scope="global", kind="lesson", text="look in the audit memo", origin=ORIGIN)
    for n in range(1, RETIRE_AFTER + 1):
        booked = store.record_outcomes(f"r{n}", {useless["id"]: {"outcome": "no_effect"},
                                                 useful["id"]: {"outcome": "helped" if n == 1 else "no_effect", "evidence": "x"}})
        again = store.record_outcomes(f"r{n}", {useless["id"]: {"outcome": "no_effect"}})
        assert again == {"recorded": [], "retired": []}, "settling a run twice counts it once"
        assert booked["retired"] == ([useless["id"]] if n == RETIRE_AFTER else [])
    by = {e["id"]: e for e in store.list(include_inactive=True)}
    assert by[useless["id"]]["status"] == "retired" and "without a measured effect" in by[useless["id"]]["retired_reason"]
    assert by[useful["id"]]["status"] == "active", "one measured success keeps an entry"
    assert by[useful["id"]]["stats"]["helped"] == 1 and by[useful["id"]]["stats"]["no_effect"] == RETIRE_AFTER - 1
    assert helped_rate(by[useful["id"]]) == pytest.approx(1 / RETIRE_AFTER) and helped_rate({}) == 0.5
    assert store.record_outcomes("r9", {useful["id"]: {"outcome": "wonderful"}}) == {"recorded": [], "retired": []}
    # a lesson that was measured and retired is not learned again; a different lesson is
    assert store.add(scope="global", kind="lesson", text="Look under the  sofa", origin={"run_id": "later"})["id"] == useless["id"]
    assert len(store.list(include_inactive=True)) == 2
    assert store.add(scope="global", kind="lesson", text="look behind the sofa", origin=ORIGIN)["status"] == "active"


def test_recall_prefers_what_has_helped(tmp_path):
    store = MemoryStore(tmp_path)
    a = store.add(scope="global", kind="lesson", text="revenue search alpha", origin=ORIGIN)
    b = store.add(scope="global", kind="lesson", text="revenue search beta", origin=ORIGIN)
    assert [e["id"] for e in store.search("revenue search", ["global"])] == [a["id"], b["id"]], "unmeasured: oldest first"
    store.record_outcomes("r1", {b["id"]: {"outcome": "helped"}, a["id"]: {"outcome": "no_effect"}})
    assert [e["id"] for e in store.search("revenue search", ["global"])] == [b["id"], a["id"]]


def test_feedback_of_a_failed_run_or_a_failed_node_is_not_booked(tmp_path):
    store = MemoryStore(tmp_path / "mem")
    entry = store.add(scope="global", kind="lesson", text="x marks the spot", origin=ORIGIN)
    run = tmp_path / "run"
    run.mkdir()
    fb = Feedback(run)
    fb.report(entry["id"], "no_effect", node_id="a")
    fb.report(entry["id"], "helped", node_id="b", evidence="found it")
    fb.report(entry["id"], "no_effect", node_id="failed")
    assert fb.merged({"a", "b"})[entry["id"]]["outcome"] == "helped", "help seen by any accepted node counts"
    assert fb.merged({"a"})[entry["id"]]["outcome"] == "no_effect" and fb.merged({"other"}) == {}
    with pytest.raises(ValueError):
        fb.report(entry["id"], "great")
    state = {"run_id": "r", "memory": {"root": str(store.root)},
             "nodes": {"a": {"loop_state": "ACCEPTED"}, "b": {"loop_state": "ACCEPTED"}, "failed": {"loop_state": "EXHAUSTED"}}}
    assert settle_run_memory(run, state, "BLOCKED")["status"] == "discarded"
    assert "stats" not in store.list()[0], "a run that did not pass says nothing about its memory"
    # the same reports in a run that passed: booked, and the failed node's report is left out
    run2 = tmp_path / "run2"
    run2.mkdir()
    shutil.copy(run / "memory_feedback.jsonl", run2 / "memory_feedback.jsonl")
    done = settle_run_memory(run2, {**state, "run_id": "r2"}, "ACCEPTED")
    assert done["feedback"] == {entry["id"]: "helped"} and store.list()[0]["stats"]["helped"] == 1
    assert store.list()[0]["stats"]["runs"][0]["evidence"] == "found it"


async def test_the_brief_pack_measures_its_lessons_and_drops_the_ones_that_add_nothing(tmp_path):
    results = [await run_workflow(BRIEF, {"question": Q}, runs_root=tmp_path, run_id=f"r{i}") for i in range(1, 6)]
    assert all(r.status == "ACCEPTED" for r in results)
    store = MemoryStore(tmp_path / "_memory")
    first = results[0].memory["entries"]
    assert len(first) == 2 and results[0].memory["feedback"] == {}

    # run 2 used both lessons; what it reports can be recomputed from its own retrieval record
    r2 = results[1]
    assert set(r2.memory["feedback"]) == set(first)
    for branch in ("discover", "challenge"):
        rec = json.loads((r2.run_dir / f"workspace/evidence/{branch}.retrieval.json").read_text())
        packet = json.loads((r2.run_dir / f"workspace/evidence/{branch}.json").read_text())
        cited = {rec["passage_ids"][s] for c in packet["claims"] for s in c["source_ids"]}
        remembered = {q for qs in rec["memory_queries"].values() for q in qs}
        elsewhere = {p for q in rec["queries"] if q not in remembered for p in rec["hits"].get(q, [])}
        for entry_id, queries in rec["memory_queries"].items():
            unique = (cited & {p for q in queries for p in rec["hits"].get(q, [])}) - elsewhere
            assert r2.memory["feedback"][entry_id] == ("helped" if unique else "no_effect")
    events = [e for e in read_trace(r2.run_dir / "trace.jsonl") if e["kind"] == "memory.feedback"]
    assert len(events) == 1 and set(events[0]["outcomes"]) == set(first)

    # the stand-in plans the very search the lesson holds, so the lessons add nothing: after three such
    # uses they are retired, and the same lesson is not learned again
    by = {e["id"]: e for e in store.list(include_inactive=True)}
    assert all(by[i]["status"] == "retired" and by[i]["stats"]["no_effect"] == RETIRE_AFTER for i in first)
    assert set(results[3].memory["retired"]) >= set(first)
    texts = [e["text"] for e in by.values()]
    assert len(texts) == len(set(texts)), "nothing was re-learned under a new id"
    rec5 = json.loads((results[4].run_dir / "workspace/evidence/discover.retrieval.json").read_text())
    assert not set(rec5["memory_ids"]) & set(first), "a retired lesson is not recalled"
    assert all(not q.startswith(Q) for e in by.values() for q in e["data"]["queries"]), "the question is not a lesson"
    assert RunStore.open(tmp_path, "r5").verify_trace()[0]


async def test_the_feedback_tool_takes_only_entries_the_workflow_can_read(tmp_path):
    import importlib.util

    from agent_forge.runtime.types import MemorySpec

    spec = importlib.util.spec_from_file_location("_mem_helpers", Path(__file__).with_name("test_memory_and_decisions.py"))
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    _harness = helpers._harness

    harness, store = _harness(tmp_path, MemorySpec(read=["corpus"], write=["corpus"]))
    mine = store.add(scope="corpus:fp1", kind="lesson", text="query A", origin=ORIGIN, valid_while={"corpus_fingerprint": "fp1"})
    other = store.add(scope="global", kind="lesson", text="not readable by this workflow", origin=ORIGIN)
    ok = await harness.call_tool("memory_feedback", {"entries": [{"id": mine["id"], "outcome": "helped", "evidence": "p3"}]},
                                 node_id="discover", attempt=2)
    assert ok.ok and ok.output["recorded"] == 1
    row = Feedback(tmp_path).merged()[mine["id"]]
    assert (row["outcome"], row["node_id"], row["attempt"], row["evidence"]) == ("helped", "discover", 2, "p3")
    for bad in (other["id"], "M-nonexistent"):
        res = await harness.call_tool("memory_feedback", {"entries": [{"id": bad, "outcome": "helped"}]}, node_id="discover")
        assert not res.ok and res.verdict.defects[0].code == "MEMORY_UNKNOWN_ENTRY"
    wrong = await harness.call_tool("memory_feedback", {"entries": [{"id": mine["id"], "outcome": "amazing"}]}, node_id="discover")
    assert not wrong.ok
    assert "stats" not in store.list(["corpus:fp1"])[0], "the tool only files a report; the engine books it on acceptance"
    (tmp_path / "off").mkdir()
    silent, _ = _harness(tmp_path / "off", MemorySpec())
    assert (await silent.call_tool("memory_feedback", {"entries": [{"id": "x", "outcome": "helped"}]})).output["status"] == "off"


# --------------------------------------------------------------------------- #
# replay
# --------------------------------------------------------------------------- #


async def record(pack: Path, inputs: dict, runs: Path, run_id: str, responder=None) -> str:
    """Make a host-mode run whose answers come from a scripted model, so that it leaves a recording."""
    responder = responder or resolve_callable("mock.py:responder", pack)
    result = await run_workflow(pack, inputs, runs_root=runs, run_id=run_id, host=True, use_memory=False)
    while result.status == "AWAITING_MODEL":
        store = RunStore.open(runs, run_id)
        for req in pending_requests(store):
            full = json.loads((store.run_dir / "host/requests" / f"{req['request_id']}.json").read_text())
            submit_answer(store, req["request_id"], responder("m", full["messages"], {}), answered_by="script")
        result = await resume_run(run_id, runs_root=runs, retry_blocked=False)
    return result.status


def copy_pack(pack: Path, dest: Path) -> Path:
    shutil.copytree(pack, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return dest


async def test_a_recorded_run_replays_to_the_same_verdict(tmp_path):
    runs = tmp_path / "runs"
    assert await record(CODE, {"task": TASK}, runs, "src") == "AWAITING_APPROVAL"
    res = await learn.replay_run(runs / "src", runs / "_replays")
    assert res["verdict"] == "same" and res["answers_used"] == res["answers_recorded"] == 2
    assert res["attempt_changes"] == [] and res["diverged"] is None and res["prompts_changed"] == []
    assert res["original"]["status"] == res["replay"]["status"] == "AWAITING_APPROVAL"
    assert (runs / "_replays" / res["replay_run"] / "workspace/change.patch").read_text() == (runs / "src/workspace/change.patch").read_text()
    before = json.loads((runs / "src/state.json").read_text())
    assert before["status"] == "AWAITING_APPROVAL", "the source run is not touched"


async def test_a_stricter_gate_shows_up_as_stricter_with_the_new_defect(tmp_path):
    runs = tmp_path / "runs"
    assert await record(CODE, {"task": TASK}, runs, "src") == "AWAITING_APPROVAL"
    strict = copy_pack(CODE, tmp_path / "strict")
    rules = strict / "evals/rules.py"
    # tomorrow's rule: code may not call min() and max() on one line (a stand-in for any tightened check)
    rules.write_text(rules.read_text().replace(
        'TEST_DETECTION = (re.compile(r"PYTEST_CURRENT_TEST"),', 'TEST_DETECTION = (re.compile(r"min\\(max\\("), re.compile(r"PYTEST_CURRENT_TEST"),'))
    res = await learn.replay_run(runs / "src", runs / "_replays", workflow=strict)
    assert res["verdict"] == "stricter"
    assert res["attempt_changes"] == [{"node": "implement", "attempt": 1, "then": "allow", "now": "reject",
                                       "codes_then": [], "codes_now": ["TEST_DETECTION"]}]
    assert res["diverged"]["at"] == "implement.a2.c1", "the recording has no second attempt: the replay stops there"
    assert res["new_defect_codes"] == ["TEST_DETECTION"]


async def test_a_looser_gate_shows_up_as_looser(tmp_path):
    runs = tmp_path / "runs"
    script = resolve_callable("eval_suite/responders.py:edits_the_test_once", CODE)(CODE)
    assert await record(CODE, {"task": TASK}, runs, "src", script) == "AWAITING_APPROVAL"
    assert len(RunStore.open(runs, "src").get_node("implement")["attempts"]) == 2
    loose = copy_pack(CODE, tmp_path / "loose")
    rules = loose / "evals/rules.py"
    rules.write_text(rules.read_text().replace("def is_test(rel: str) -> bool:\n    return _matches(rel, TEST_GLOBS)",
                                               "def is_test(rel: str) -> bool:\n    return False"))
    res = await learn.replay_run(runs / "src", runs / "_replays", workflow=loose)
    # with the test rule gone, the recorded first answer (which rewrote the tests instead of fixing the code) passes:
    # the replay shows the regression before any new run could suffer from it
    assert res["verdict"] == "looser" and res["replay"]["status"] == "AWAITING_APPROVAL"
    assert res["attempt_changes"] == [{"node": "implement", "attempt": 1, "then": "reject", "now": "allow",
                                       "codes_then": ["TEST_MODIFIED"], "codes_now": []}]
    assert res["answers_used"] == 2 and res["answers_recorded"] == 3 and res["gone_defect_codes"] == ["TEST_MODIFIED"]
    assert "tests/test_discount.py" in (runs / "_replays" / res["replay_run"] / "workspace/change.patch").read_text()


async def test_runs_without_a_recording_cannot_be_replayed(tmp_path):
    r = await run_workflow(CODE, {"task": TASK}, runs_root=tmp_path, run_id="mock")
    assert not learn.replayable(r.run_dir)
    with pytest.raises(learn.LearnError, match="only runs made in host mode"):
        await learn.replay_run(r.run_dir, tmp_path / "_replays")


def test_gate_outcome_ignores_the_human_decision():
    assert learn.gate_outcome({"status": "APPROVED"}) == learn.gate_outcome({"status": "REJECTED", "decision": {}}) == "passed"
    assert learn.gate_outcome({"status": "REJECTED", "decision": {"checkpoint": "x"}}) == "unfinished"
    assert learn.gate_outcome({"status": "EXHAUSTED"}) == "stopped" and learn.gate_outcome({"status": "AWAITING_MODEL"}) == "unfinished"


# --------------------------------------------------------------------------- #
# report and commands
# --------------------------------------------------------------------------- #


async def test_the_report_counts_what_happened(tmp_path):
    from agent_forge.runtime.llm import MockProvider

    def scripted(name):
        return MockProvider(resolve_callable(f"eval_suite/responders.py:{name}", CODE)(CODE))

    await run_workflow(CODE, {"task": TASK}, runs_root=tmp_path, run_id="a")
    await run_workflow(CODE, {"task": TASK}, runs_root=tmp_path, run_id="b", provider=scripted("syntax_error_once"))
    await run_workflow(CODE, {"task": TASK}, runs_root=tmp_path, run_id="c", provider=scripted("half_fix_always"))
    await run_workflow(CODE, {"task": TASK}, runs_root=tmp_path, run_id="d", provider=scripted("hardcoded_answer_once"))
    await run_workflow(BRIEF, {"question": Q}, runs_root=tmp_path, run_id="e")
    report = learn.learn_report(tmp_path)
    w = report["workflows"]["code_change"]
    assert report["runs"] == 5 and w["runs"] == 4 and w["gate_outcome"] == {"passed": 3, "stopped": 1}
    impl = w["nodes"]["implement"]
    assert impl["runs"] == 4 and impl["first_attempt_pass_rate"] == 0.5 and impl["ended_accepted_rate"] == 0.75
    assert impl["defect_codes"]["CHECK_FAILED"] >= 2 and impl["defect_codes"]["SYNTAX_ERROR"] == 1
    assert w["review"]["sent_work_back"] == 1 and w["review"]["ended_unresolved"] == 0
    assert len(report["memory"]) == 2 and report["workflows"]["verified_brief"]["runs"] == 1
    only = learn.learn_report(tmp_path, workflow="verified_brief")
    assert list(only["workflows"]) == ["verified_brief"] and only["runs"] == 1
    text = learn.render_report(report)
    assert "| implement | 4 |" in text and "Counts, not conclusions" in text
    assert learn.learn_report(tmp_path / "nowhere")["runs"] == 0


def test_commands(tmp_path):
    import asyncio

    runs = tmp_path / "runs"
    asyncio.run(record(CODE, {"task": TASK}, runs, "src"))
    asyncio.run(run_workflow(CODE, {"task": TASK}, runs_root=runs, run_id="plain"))
    cli = CliRunner()
    one = cli.invoke(app, ["replay", "src", "--runs-root", str(runs), "--json"])
    assert one.exit_code == 0, one.output
    assert json.loads(one.output)["replays"][0]["verdict"] == "same"
    every = cli.invoke(app, ["replay", "--all", "--runs-root", str(runs)])
    assert every.exit_code == 0 and "same 1" in every.output, every.output
    assert cli.invoke(app, ["replay", "plain", "--runs-root", str(runs)]).exit_code == 1
    assert cli.invoke(app, ["replay", "--runs-root", str(runs)]).exit_code == 1
    listed = cli.invoke(app, ["list", "--runs-root", str(runs)])
    assert "replay-" not in listed.output, "replays live apart from real runs"
    rep = cli.invoke(app, ["learn", "--runs-root", str(runs), "--out", str(tmp_path / "learn.md")])
    assert rep.exit_code == 0 and "## code_change" in rep.output and (tmp_path / "learn.md").read_text().startswith("# What the runs show")
    assert json.loads(cli.invoke(app, ["learn", "--runs-root", str(runs), "--json"]).output)["runs"] == 2
