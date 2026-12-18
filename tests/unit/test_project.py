"""The project layer: the deliverable and project_plan packs, and plan -> line -> sign-off -> change."""
from __future__ import annotations

import asyncio
import copy
import json
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agent_forge.cli import app
from agent_forge.engine import resolve_workflow_dir, run_workflow
from agent_forge.runtime import audit, evalsuite, factory
from agent_forge.runtime import project as P
from agent_forge.runtime.contracts import resolve_callable
from agent_forge.runtime.llm import MockProvider
from agent_forge.runtime.state import RunStore, read_trace

DELIV = resolve_workflow_dir("deliverable")
PLAN = resolve_workflow_dir("project_plan")
DR = sys.modules[resolve_callable("evals/rules.py:evaluate", DELIV).__module__]
DG = sys.modules[resolve_callable("evals/verify.py:draft", DELIV).__module__]
PR = sys.modules[resolve_callable("evals/rules.py:problems", PLAN).__module__]
PM = sys.modules[resolve_callable("mock.py:build", PLAN).__module__]

GOAL = "Open a second warehouse shift by March"
REQS = ["A staffing plan for the second shift exists", "A safety procedure for night operation exists"]
CRITERIA = [
    {"id": "A1", "text": "Has sections", "check": {"type": "sections", "headings": ["Week 1", "Risks"]}},
    {"id": "A2", "text": "Names the handover", "check": {"type": "contains", "phrases": ["shift handover"]}},
    {"id": "A3", "text": "Has a schedule", "check": {"type": "table", "columns": ["Day", "Owner"]}},
    {"id": "A4", "text": "Short", "check": {"type": "max_words", "n": 300}},
    {"id": "A5", "text": "A newcomer could follow it", "check": {"type": "judged"}},
]
DOC = ("# Plan\n\nThe shift handover happens at six.\n\n## Week 1\n\nShadow the lead.\n\n## Risks\n\nFatigue.\n\n"
       "| Day | Activity | Owner |\n| --- | --- | --- |\n| 1 | Tour | Lead |\n")


def codes(defects) -> list[str]:
    return sorted({d.code if hasattr(d, "code") else d["code"] if isinstance(d, dict) else d[0] for d in defects})


# --------------------------------------------------------------------------- #
# deliverable pack
# --------------------------------------------------------------------------- #


def test_criteria_are_decided_by_code_where_code_can_decide():
    results = {c["id"]: DR.evaluate(c, DOC) for c in CRITERIA}
    assert [results[k][0] for k in ("A1", "A2", "A3", "A4")] == [True, True, True, True] and results["A5"] is None
    assert DR.evaluate(CRITERIA[0], DOC.replace("## Risks", "## Other")) == (False, "missing heading(s): Risks")
    assert DR.evaluate(CRITERIA[1], DOC.replace("shift handover", "handoff"))[0] is False
    assert DR.evaluate(CRITERIA[2], DOC.replace("| --- | --- | --- |", ""))[0] is False, "a row of pipes is not a table"
    assert DR.evaluate({"check": {"type": "max_words", "n": 5}}, DOC)[0] is False
    assert DR.evaluate({"check": {"type": "min_words", "n": 5}}, DOC)[0] is True
    assert DR.evaluate({"check": {"type": "absent", "phrases": ["Fatigue"]}}, DOC) == (False, "present: Fatigue")
    assert DR.criteria_problems(CRITERIA) == [] and DR.criteria_problems([]) and DR.criteria_problems("x")
    bad = [{"id": "a b", "text": "x", "check": {"type": "judged"}}, {"id": "B", "text": "", "check": {"type": "judged"}},
           {"id": "C", "text": "x", "check": {"type": "vibes"}}, {"id": "D", "text": "x", "check": {"type": "sections", "headings": []}},
           {"id": "E", "text": "x", "check": {"type": "max_words", "n": 0}}, {"id": "E", "text": "x", "check": {"type": "judged"}}]
    assert len(DR.criteria_problems(bad)) == 6


def test_draft_and_review_gates():
    out = {"title": "Plan", "markdown": DOC}
    assert DG.draft_defects(out, CRITERIA, [], DR) == []
    assert codes(DG.draft_defects({**out, "markdown": DOC + "\nTODO: add contacts\n"}, CRITERIA, [], DR)) == ["PLACEHOLDER"]
    assert codes(DG.draft_defects({**out, "markdown": DOC + "\n[insert figure]\n"}, CRITERIA, [], DR)) == ["PLACEHOLDER"]
    assert codes(DG.draft_defects({**out, "markdown": DOC.replace("## Risks", "## Other")}, CRITERIA, [], DR)) == ["CRITERION_NOT_MET"]
    assert codes(DG.draft_defects({"title": "", "markdown": "x"}, CRITERIA, [], DR)) == ["EMPTY"]
    assert codes(DG.draft_defects("nope", CRITERIA, [], DR)) == ["SCHEMA_INVALID"]
    assert codes(DG.draft_defects({**out, "markdown": DOC + "word " * 30_000}, CRITERIA[:1], [], DR)) == ["TOO_LONG"]
    objection = [{"evidence": "Shadow the lead.", "location": "criteria/A5"}]
    assert codes(DG.draft_defects(out, CRITERIA, objection, DR)) == ["REVIEW_FINDING_UNRESOLVED"]
    assert DG.draft_defects({**out, "markdown": DOC.replace("Shadow the lead.", "Walk the floor with the lead.")}, CRITERIA, objection, DR) == []

    def review(*verdicts):
        return {"verdicts": list(verdicts), "findings": []}

    met = {"criterion_id": "A5", "verdict": "met", "evidence": "Shadow the lead."}
    assert DG.review_defects(review(met), CRITERIA, DOC, DR) == []
    assert codes(DG.review_defects(review(), CRITERIA, DOC, DR)) == ["REVIEW_INCOMPLETE"]
    assert codes(DG.review_defects(review({**met, "evidence": ""}), CRITERIA, DOC, DR)) == ["VERDICT_NOT_GROUNDED"], \
        "'met' must point at the passage"
    assert codes(DG.review_defects(review({**met, "evidence": "Every step is spelled out."}), CRITERIA, DOC, DR)) == ["VERDICT_NOT_GROUNDED"]
    assert DG.review_defects(review({"criterion_id": "A5", "verdict": "not_met", "evidence": "", "reason": "no contacts"}), CRITERIA, DOC, DR) == []
    assert codes(DG.review_defects(review(met, met), CRITERIA, DOC, DR)) == ["REVIEW_UNKNOWN_CRITERION"]
    assert codes(DG.review_defects(review(met, {**met, "criterion_id": "A1"}), CRITERIA, DOC, DR)) == ["REVIEW_UNKNOWN_CRITERION"], \
        "criteria that code decides are not the reviewer's to judge"


async def test_a_deliverable_run_records_how_each_criterion_was_checked(tmp_path):
    earlier = tmp_path / "earlier.md"
    earlier.write_text("# Earlier work\n\nThe night shift starts at 22:00.\n")
    prompts = []
    inner = resolve_callable("mock.py:responder", DELIV)

    def recording(model, messages, params):
        prompts.append(DR.parse_task_block(messages[-1]["content"]))
        return inner(model, messages, params)

    r = await run_workflow(DELIV, {"brief": "Write the onboarding plan", "criteria": CRITERIA, "context": [str(earlier), "/nowhere.md"],
                                   "requirements": ["R1: a plan exists"]}, runs_root=tmp_path / "runs", provider=MockProvider(recording))
    assert r.status == "ACCEPTED", r.reason
    record = (r.run_dir / "workspace/acceptance.md").read_text()
    assert "| A1 | Has sections | code (sections) | met |" in record and "| A5 | A newcomer could follow it | reviewer (a model) | met |" in record
    assert "Nothing here checks that the content is true" in record
    draft = next(p for p in prompts if p["task"] == "draft")
    assert draft["context"][0] == {"path": "earlier.md", "content": earlier.read_text()} and draft["context"][1]["note"] == "could not be read"
    review = next(p for p in prompts if p["task"] == "review")
    assert [c["id"] for c in review["criteria"]] == ["A5"] and "requirements" not in review and "assumptions" not in json.dumps(review), \
        "the reviewer sees the document, the brief, the judged criteria and the earlier work, nothing of the author's own"
    assert review["context"][0]["content"] == earlier.read_text(), "consistency with earlier work cannot be judged without it"
    only_code = await run_workflow(DELIV, {"brief": "Write it", "criteria": CRITERIA[:4]}, runs_root=tmp_path / "runs2")
    calls = [e for e in read_trace(only_code.run_dir / "trace.jsonl") if e["kind"] == "llm.call" and e.get("node_id") == "review"]
    assert only_code.status == "ACCEPTED" and calls == [], "with nothing to judge, no reviewer is asked"
    none = await run_workflow(DELIV, {"brief": "Write it", "criteria": [{"id": "X", "text": "nice", "check": {"type": "vibes"}}]},
                              runs_root=tmp_path / "runs3")
    assert none.status == "BLOCKED" and codes(none.nodes["draft"]["defects"]) == ["CRITERIA_INVALID"] and none.nodes["draft"]["attempts"] == 1


async def test_bundled_suites(tmp_path):
    for name, cases, repaired in (("deliverable", 15, 5), ("project_plan", 8, 1), ("research", 17, 3), ("ideas", 14, 3)):
        s = (await evalsuite.run_suite(evalsuite.find_suite(name), out_dir=tmp_path / name))["summary"]
        assert s["ran"] == s["correct"] == cases and s["false_accepts"] == 0 and s["false_rejects"] == 0, name
        assert s["repaired_then_accepted"] == repaired


# --------------------------------------------------------------------------- #
# plan rules
# --------------------------------------------------------------------------- #

INPUTS = {"goal": GOAL, "requirements": [{"id": "R1", "text": REQS[0]}, {"id": "R2", "text": REQS[1]}], "has_repo": False, "has_sources": False}


def plan(mutate=None) -> dict:
    p = copy.deepcopy(PM.build(INPUTS))
    if mutate:
        mutate(p)
    return p


def task(p: dict, tid: str) -> dict:
    return next(t for t in p["tasks"] if t["id"] == tid)


@pytest.mark.parametrize(("mutate", "expect"), [
    (lambda p: task(p, "T2").update(satisfies=[]), ["TASK_UNTRACED"]),  # R2 is still served by the summary task
    (lambda p: [t.update(satisfies=[s for s in t["satisfies"] if s != "R2"] or ["R1"]) for t in p["tasks"]], ["REQUIREMENT_UNCOVERED"]),
    (lambda p: task(p, "T1").update(satisfies=["R9"]), ["TASK_UNTRACED"]),
    (lambda p: p["tasks"].append({**task(p, "T1"), "id": "T8", "satisfies": []}), ["TASK_UNTRACED"]),
    (lambda p: task(p, "T1").update(criteria=[{"id": "x", "text": "great", "check": {"type": "judged"}}]), ["DONE_ONLY_JUDGED"]),
    (lambda p: task(p, "T1").update(criteria=[]), ["TASK_NOT_CHECKABLE"]),
    (lambda p: task(p, "T1").update(kind="code", change="speed it up"), ["KIND_UNAVAILABLE"]),
    (lambda p: task(p, "T1").update(kind="brief", question=""), ["KIND_UNAVAILABLE", "TASK_NOT_CHECKABLE"]),
    (lambda p: task(p, "T1").update(after=["T2"]) or task(p, "T2").update(after=["T1"]), ["DEPENDENCY_CYCLE"]),
    (lambda p: task(p, "T1").update(after=["T3"]), ["DEPENDENCY_CYCLE", "MILESTONE_ORDER"]),
    (lambda p: task(p, "T1").update(after=["ghost"]), ["UNKNOWN_DEPENDENCY"]),
    (lambda p: task(p, "T1").update(milestone="M9"), ["UNKNOWN_MILESTONE"]),
    (lambda p: p["milestones"].append({"id": "M3", "title": "Later", "exit": "x"}), ["EMPTY_MILESTONE"]),
    (lambda p: p["milestones"][0].update(exit=""), ["PLAN_SCHEMA"]),
    # two tasks share an id: neither counts, so the milestone they filled and the task that waited on them are reported too
    (lambda p: task(p, "T2").update(id="T1"), ["EMPTY_MILESTONE", "TASK_ID_INVALID", "UNKNOWN_DEPENDENCY"]),
    (lambda p: p.update(tasks="none"), ["PLAN_SCHEMA"]),
])
def test_plan_rules(mutate, expect):
    assert codes(PR.problems(plan(mutate), INPUTS)) == expect


def test_a_plan_fits_its_project_and_a_task_hash_follows_its_work():
    assert PR.problems(plan(), INPUTS) == []
    assert codes(PR.problems(plan(), {**INPUTS, "max_tasks": 2})) == ["TOO_MANY_TASKS"]
    extra = {**INPUTS, "requirements": [*INPUTS["requirements"], {"id": "R3", "text": "A budget exists"}]}
    assert codes(PR.problems(plan(), extra)) == ["REQUIREMENT_UNCOVERED"], "a plan made for two requirements does not cover a third"
    with_repo = plan(lambda p: task(p, "T1").update(kind="code", change="add the roster export", criteria=[]))
    assert PR.problems(with_repo, {**INPUTS, "has_repo": True}) == []
    reqs = {"R1": REQS[0], "R2": REQS[1]}
    t = task(plan(), "T2")
    base = PR.task_hash(t, reqs)
    assert PR.task_hash({**t, "title": "another title"}, reqs) == base, "a title is not the work"
    assert PR.task_hash({**t, "objective": "something else"}, reqs) != base
    assert PR.task_hash(t, {**reqs, "R2": REQS[1] + " and names the fire warden"}) != base
    assert PR.task_hash(t, {**reqs, "R1": "changed"}) == base, "a task is not touched by a requirement it does not serve"
    text = PR.render(plan(), INPUTS)
    assert "| R2 | A safety procedure for night operation exists | T2, T3 |" in text and "| M1 | Requirements delivered |" in text


# --------------------------------------------------------------------------- #
# the project
# --------------------------------------------------------------------------- #


def approve(project_dir: Path, run_id: str) -> None:
    store = RunStore.open(project_dir / "planning", run_id)
    assert audit.decision_blockers(store, "approved") == []
    audit.record_decision(store, "approved", "dana")


def tasks(view: dict) -> dict[str, str]:
    return {t["id"]: t["state"] for m in view["milestones"] for t in m["tasks"]}


def milestones(view: dict) -> dict[str, str]:
    return {m["id"]: m["state"] for m in view["milestones"]}


async def test_a_project_runs_milestone_by_milestone_and_only_from_an_approved_plan(tmp_path):
    root = tmp_path / "proj"
    P.init_project(root, name="shift", goal=GOAL, requirements=REQS)
    assert P.status(root)["phase"] == "planning" and [r["state"] for r in P.status(root)["requirements"]] == ["not planned"] * 2
    with pytest.raises(P.ProjectError, match="no approved plan"):
        await P.run_project(root)
    result = await P.make_plan(root)
    assert result.status == "AWAITING_APPROVAL" and "plan.md" in P.status(root)["next"]
    with pytest.raises(P.ProjectError, match="no approved plan"):
        await P.run_project(root)
    assert not (root / "line").exists(), "an unapproved plan starts nothing"

    approve(root, "plan-1")
    view = await P.run_project(root)
    assert tasks(view) == {"T1": "done", "T2": "done", "T3": "not started"}
    assert milestones(view) == {"M1": "awaiting_signoff", "M2": "not_started"} and view["phase"] == "signoff"
    assert sorted(p.stem for p in (root / "line/queue").glob("*.yaml")) == ["T1", "T2"], "the next milestone's work is not even queued"
    assert [r["state"] for r in view["requirements"]] == ["open", "open"], "T3 also serves them and has not run"

    with pytest.raises(P.ProjectError, match=r"M2 cannot be signed off: T3 \(not started\) not done"):
        P.sign_off(root, "M2", "dana")
    with pytest.raises(P.ProjectError, match="not a milestone"):
        P.sign_off(root, "M7", "dana")
    with pytest.raises(P.ProjectError, match="name of the person"):
        P.sign_off(root, "M1", "")
    entry = P.sign_off(root, "M1", "dana", "both read")
    assert set(entry["covers"]) == {"T1", "T2"} and all(c["status"] == "ACCEPTED" and c["workspace_head"] for c in entry["covers"].values())
    with pytest.raises(P.ProjectError, match="already signed off"):
        P.sign_off(root, "M1", "dana")

    view = await P.run_project(root)
    assert tasks(view)["T3"] == "done" and milestones(view) == {"M1": "signed_off", "M2": "awaiting_signoff"}
    job = yaml.safe_load((root / "line/queue/T3.yaml").read_text())
    assert job["after"] == ["T1", "T2"] and job["inputs"]["requirements"] == [f"R1: {REQS[0]}", f"R2: {REQS[1]}"]
    assert [Path(c).parent.parent.name for c in job["inputs"]["context"]] == ["T1", "T2"] and all(Path(c).is_file() for c in job["inputs"]["context"])
    assert [r["state"] for r in view["requirements"]] == ["delivered", "delivered"]
    P.sign_off(root, "M2", "dana")
    done = P.status(root)
    assert done["phase"] == "complete" and [r["state"] for r in done["requirements"]] == ["delivered and signed off"] * 2
    report = P.render_status(done)
    assert "Nothing here was typed in" in report and "| T3 | deliverable | Project summary | done | ACCEPTED | R1, R2 |" in report
    assert "Signed off by dana" in report


async def test_a_changed_requirement_reruns_exactly_what_it_touches_and_withdraws_the_sign_off(tmp_path):
    root = tmp_path / "proj"
    P.init_project(root, name="shift", goal=GOAL, requirements=REQS)
    await P.make_plan(root)
    approve(root, "plan-1")
    await P.run_project(root)
    P.sign_off(root, "M1", "dana")
    await P.run_project(root)
    t1_trace = len(read_trace(root / "line/runs/T1/trace.jsonl"))
    t2_first = (root / "line/runs/T2/workspace/deliverable.md").read_text()

    change = P.change_requirement(root, "R2", REQS[1] + " and names the fire warden", "dana")
    assert change["affected_tasks"] == ["T2", "T3"]
    before = P.status(root)
    assert tasks(before) == {"T1": "done", "T2": "stale", "T3": "stale"}, "status shows the finished work is out of date before anything reruns"

    events = []
    view = await P.run_project(root, on_event=events.append)
    assert next(e for e in events if e["kind"] == "stale")["reset"] == ["T2", "T3"]
    assert tasks(view) == {"T1": "done", "T2": "done", "T3": "not started"} and milestones(view) == {"M1": "awaiting_signoff", "M2": "not_started"}
    assert len(read_trace(root / "line/runs/T1/trace.jsonl")) == t1_trace, "the task the change does not touch was not run again"
    assert (root / "line/runs/_T2.stale1/workspace/deliverable.md").read_text() == t2_first, "the earlier result is kept aside"
    assert "names the fire warden" in (root / "line/runs/T2/workspace/deliverable.md").read_text()
    assert view["withdrawn"][0]["milestone"] == "M1" and view["withdrawn"][0]["reviewer"] == "dana"
    assert view["changes"][0]["by"] == "dana" and "fire warden" in view["changes"][0]["to"]
    with pytest.raises(P.ProjectError, match="no requirement R9"):
        P.change_requirement(root, "R9", "x", "dana")


async def test_a_requirement_the_plan_does_not_cover_forces_a_new_plan_and_a_new_plan_keeps_what_did_not_change(tmp_path):
    root = tmp_path / "proj"
    P.init_project(root, name="shift", goal=GOAL, requirements=REQS)
    await P.make_plan(root)
    approve(root, "plan-1")
    await P.run_project(root)
    cfg = yaml.safe_load((root / "project.yaml").read_text())
    cfg["requirements"].append({"id": "R3", "text": "A budget for the second shift exists"})
    (root / "project.yaml").write_text(yaml.safe_dump(cfg))
    assert P.status(root)["phase"] == "replan"
    with pytest.raises(P.ProjectError, match="no longer fits the project"):
        await P.run_project(root)

    await P.make_plan(root)
    assert P.Project(root).approved_plan()[0] == "plan-1", "a new plan changes nothing until a person approves it"
    approve(root, "plan-2")
    t1 = len(read_trace(root / "line/runs/T1/trace.jsonl"))
    view = await P.run_project(root)
    # in the new plan T3 is the budget document; the summary moved to T4 (second milestone)
    assert view["plan_run"] == "plan-2" and tasks(view) == {"T1": "done", "T2": "done", "T3": "done", "T4": "not started"}
    assert len(read_trace(root / "line/runs/T1/trace.jsonl")) == t1, "unchanged tasks keep their results across plans"
    assert yaml.safe_load((root / "line/queue/T3.yaml").read_text())["inputs"]["requirements"] == ["R3: A budget for the second shift exists"]


async def test_an_approved_plan_that_was_edited_afterwards_is_not_executed(tmp_path):
    root = tmp_path / "proj"
    P.init_project(root, name="shift", goal=GOAL, requirements=REQS)
    await P.make_plan(root)
    approve(root, "plan-1")
    path = root / "planning/plan-1/workspace/plan.json"
    data = json.loads(path.read_text())
    data["tasks"][0]["objective"] = "Do something nobody approved"
    path.write_text(json.dumps(data))
    with pytest.raises(P.ProjectError, match="integrity check"):
        await P.run_project(root)


def test_job_specs_for_every_kind_and_project_validation(tmp_path):
    repo, sources = tmp_path / "repo", tmp_path / "docs"
    repo.mkdir()
    sources.mkdir()
    project = P.init_project(tmp_path / "p", name="x", goal="g", requirements=["r"], repo=str(repo), sources=str(sources), audience="the board")
    cfg = project.config()
    assert project.plan_inputs()["has_repo"] and project.plan_inputs()["has_sources"]
    kinds = {"A": "brief", "B": "code"}
    brief = P._job_spec({"kind": "brief", "question": "What changed?"}, cfg, project, kinds)
    assert brief == {"workflow": "verified_brief", "inputs": {"question": "What changed?", "audience": "the board"}, "corpus_dir": str(sources)}
    code = P._job_spec({"kind": "code", "change": "export the roster"}, cfg, project, kinds)
    assert code == {"workflow": "code_change", "inputs": {"task": "export the roster", "repo": str(repo)}}
    doc = P._job_spec({"kind": "deliverable", "objective": "o", "criteria": CRITERIA, "after": ["A", "B"], "satisfies": ["R1"]}, cfg, project, kinds)
    assert [Path(c).name for c in doc["inputs"]["context"]] == ["brief.md", "report.md"] and doc["inputs"]["requirements"] == ["R1: r"]
    with pytest.raises(P.ProjectError, match="already is a project"):
        P.init_project(tmp_path / "p", name="x", goal="g", requirements=["r"])
    with pytest.raises(P.ProjectError, match="needs a goal"):
        P.init_project(tmp_path / "q", name="x", goal=" ", requirements=["r"])
    with pytest.raises(P.ProjectError, match="directory not found"):
        P.init_project(tmp_path / "q", name="x", goal="g", requirements=["r"], repo=str(tmp_path / "nope"))
    with pytest.raises(P.ProjectError, match="not a project"):
        P.Project(tmp_path)
    (tmp_path / "p/project.yaml").write_text("name: x\ngoal: g\nrequirements: []\nauto_approve: true\n")
    with pytest.raises(P.ProjectError, match="auto_approve"):
        project.config()


async def test_planning_in_host_mode_waits_for_the_model(tmp_path):
    root = tmp_path / "proj"
    P.init_project(root, name="shift", goal=GOAL, requirements=REQS)
    result = await P.make_plan(root, host=True)
    assert result.status == "AWAITING_MODEL" and "agent-forge pending plan-1" in P.status(root)["next"]
    request = json.loads(next((root / "planning/plan-1/host/requests").glob("*.json")).read_text())
    text = request["messages"][-1]["content"]
    assert GOAL in text and REQS[1] in text and "OBJECTIVE: Break the goal into the smallest set of checkable tasks" in text


async def test_reference_files_reach_every_document_task_and_a_changed_reference_makes_them_stale(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("# Notes\n\nThe night shift starts at 22:00.\n")
    root = tmp_path / "proj"
    P.init_project(root, name="shift", goal=GOAL, requirements=REQS, references=[str(notes)])
    with pytest.raises(P.ProjectError, match="reference file not found"):
        P.init_project(tmp_path / "other", name="x", goal="g", requirements=["r"], references=[str(tmp_path / "nope.md")])
    await P.make_plan(root)
    approve(root, "plan-1")
    view = await P.run_project(root)
    assert tasks(view) == {"T1": "done", "T2": "done", "T3": "not started"}
    job = yaml.safe_load((root / "line/queue/T1.yaml").read_text())
    assert job["inputs"]["context"] == [str(notes)], "a task without upstream work still gets the owner's reference"
    notes.write_text("# Notes\n\nThe night shift starts at 23:00.\n")
    assert tasks(P.status(root)) == {"T1": "stale", "T2": "stale", "T3": "not started"}
    events = []
    await P.run_project(root, on_event=events.append)
    assert next(e for e in events if e["kind"] == "stale")["reset"] == ["T1", "T2"]


def test_reset_jobs_cascades_and_keeps_history(tmp_path):
    line = factory.init_line(tmp_path / "line", workflow="deliverable")
    for jid, after in (("a", []), ("b", ["a"]), ("c", ["b"]), ("d", [])):
        factory.add_job(line, jid, inputs={"brief": "x", "criteria": CRITERIA[:1]}, after=after)
    (line.runs / "a").mkdir(parents=True)
    (line.runs / "a/marker").write_text("old")
    assert factory.reset_jobs(line, ["a"], "spec changed") == ["a", "b", "c"]
    state = line.load()
    assert state["jobs"]["a"]["reset_reason"] == "spec changed" and "d" not in {k for k, v in state["jobs"].items() if v.get("resets")}
    assert (line.runs / "_a.stale1/marker").read_text() == "old" and not (line.runs / "a").exists()
    assert factory.reset_jobs(line, ["ghost"], "x") == []


def test_commands(tmp_path):
    cli = CliRunner()
    root = str(tmp_path / "proj")
    made = cli.invoke(app, ["project", "init", root, "--goal", GOAL, "-r", REQS[0], "-r", REQS[1], "--name", "shift"])
    assert made.exit_code == 0, made.output
    assert cli.invoke(app, ["project", "run", root]).exit_code == 1
    planned = cli.invoke(app, ["project", "plan", root])
    assert planned.exit_code == 0 and "AWAITING_APPROVAL" in planned.output and "agent-forge approve plan-1" in planned.output
    ok = cli.invoke(app, ["approve", "plan-1", "--reviewer", "dana", "--runs-root", str(tmp_path / "proj/planning")])
    assert ok.exit_code == 0, ok.output
    line_cfg = tmp_path / "proj/line/line.yaml"
    ran = cli.invoke(app, ["project", "run", root, "-q"])
    assert ran.exit_code == 0 and "M1 Requirements delivered: awaiting signoff" in ran.output, ran.output
    assert yaml.safe_load(line_cfg.read_text())["canary"] is True, "a project's line checks the gates before it starts"
    assert cli.invoke(app, ["project", "signoff", root, "M2", "--reviewer", "dana"]).exit_code == 1
    assert cli.invoke(app, ["project", "signoff", root, "M1", "--reviewer", "dana", "--note", "read"]).exit_code == 0
    assert cli.invoke(app, ["project", "run", root, "-q"]).exit_code == 0
    assert cli.invoke(app, ["project", "signoff", root, "M2", "--reviewer", "dana"]).exit_code == 0
    status = cli.invoke(app, ["project", "status", root, "--out", str(tmp_path / "status.md")])
    assert "phase: complete" in status.output and (tmp_path / "status.md").read_text().startswith("# Project status: shift")
    changed = cli.invoke(app, ["project", "change", root, "R1", "--text", "A staffing plan with names exists", "--reviewer", "dana"])
    assert changed.exit_code == 0 and "T1, T3" in changed.output
    view = json.loads(cli.invoke(app, ["project", "status", root, "--json"]).output)
    assert tasks(view) == {"T1": "stale", "T2": "done", "T3": "stale"}
    assert asyncio.run(P.run_project(Path(root)))["phase"] == "signoff"


def test_a_research_task_needs_web_research_and_questions_and_feeds_later_documents(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("plan_rules_research", resolve_workflow_dir("project_plan") / "evals" / "rules.py")
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    crit = [{"id": "A", "text": "has a summary", "check": {"type": "sections", "headings": ["Summary"]}}]
    plan = {"summary": "s", "milestones": [{"id": "M1", "title": "m", "exit": "done"}], "risks": [], "out_of_scope": [],
            "tasks": [{"id": "T1", "title": "Facts", "kind": "research", "objective": "Establish the market facts", "milestone": "M1",
                       "satisfies": ["R1"], "questions": ["How many adults over 65 use chatbots?"]},
                      {"id": "T2", "title": "Doc", "kind": "deliverable", "objective": "Write it up", "milestone": "M1",
                       "satisfies": ["R1"], "after": ["T1"], "criteria": crit}]}
    inputs = {"goal": "g", "requirements": [{"id": "R1", "text": "a market summary exists"}], "max_tasks": 12}
    assert "KIND_UNAVAILABLE" in {d[0] for d in rules.problems(plan, inputs)}
    assert rules.problems(plan, {**inputs, "has_web": True}) == []
    plan["tasks"][0]["questions"] = ["chatbots?"]
    assert "TASK_NOT_CHECKABLE" in {d[0] for d in rules.problems(plan, {**inputs, "has_web": True})}
    plan["tasks"][0]["questions"] = ["How many adults over 65 use chatbots?"]
    h1 = rules.task_hash(plan["tasks"][0], {"R1": "x"})
    plan["tasks"][0]["questions"].append("What does the monthly plan cost?")
    assert rules.task_hash(plan["tasks"][0], {"R1": "x"}) != h1  # other questions, other work

    project = P.init_project(tmp_path / "p", name="p", goal="g", requirements=["a market summary exists"], web_research=True)
    cfg = project.config()
    assert project.plan_inputs()["has_web"] is True
    kinds = {"T1": "research", "T2": "deliverable"}
    job = P._job_spec(plan["tasks"][0], cfg, project, kinds)
    assert job["workflow"] == "research" and job["inputs"]["questions"] == plan["tasks"][0]["questions"]
    doc = P._job_spec(plan["tasks"][1], cfg, project, kinds)
    assert doc["inputs"]["context"][0].endswith("runs/T1/workspace/notes.md")


def test_rd_proposals_are_only_adopted_by_a_named_person_and_then_need_a_new_plan(tmp_path: Path, monkeypatch) -> None:
    """ideas task -> proposals listed -> adopt adds a requirement and the project asks for a new plan; decline stays on record."""
    root = tmp_path / "p"
    P.init_project(root, name="p", goal="Bring the checking tool to its first customers", requirements=["a launch summary exists", "pricing is decided"])
    crit = [{"id": "A", "text": "has a summary", "check": {"type": "sections", "headings": ["Summary"]}}]
    plan = {"summary": "s", "milestones": [{"id": "M1", "title": "m", "exit": "done"}], "risks": [], "out_of_scope": [],
            "tasks": [{"id": "T1", "title": "Launch summary", "kind": "deliverable", "objective": "Write the launch summary", "milestone": "M1",
                       "satisfies": ["R1", "R2"], "criteria": crit, "panel": [{"seat": "reader", "lens": "can a newcomer follow it"}]},
                      {"id": "T2", "title": "New directions", "kind": "ideas", "objective": "Propose what the plan misses", "milestone": "M1",
                       "satisfies": ["R1"], "after": ["T1"]}]}
    project = P.Project(root)
    assert project.plan_inputs() and not P._plan_rules().problems(plan, project.plan_inputs())
    bad = copy.deepcopy(plan)
    bad["tasks"][0]["panel"] = [{"seat": "two words", "lens": "x"}]
    assert "TASK_NOT_CHECKABLE" in {d[0] for d in P._plan_rules().problems(bad, project.plan_inputs())}
    cfg, kinds, tasks = project.config(), {"T1": "deliverable", "T2": "ideas"}, {t["id"]: t for t in plan["tasks"]}
    doc = P._job_spec(tasks["T1"], cfg, project, kinds, tasks)
    assert doc["inputs"]["panel"] == plan["tasks"][0]["panel"] and doc["inputs"]["panel_rounds"] == 2
    job = P._job_spec(tasks["T2"], cfg, project, kinds, tasks)
    assert job["workflow"] == "ideas" and job["inputs"]["existing"] == ["Launch summary: Write the launch summary"]
    assert job["inputs"]["requirements"][0].startswith("R1: ") and job["inputs"]["context"][0].endswith("T1/workspace/deliverable.md")

    # stand in for an approved plan and an accepted ideas run
    run = root / "line" / "runs" / "T2"
    (run / "workspace").mkdir(parents=True)
    (run / "state.json").write_text(json.dumps({"status": "ACCEPTED"}))
    (run / "workspace" / "proposals.json").write_text(json.dumps({"proposals": [
        {"id": "I1", "title": "Library afternoons", "idea": "Host a monthly session at a library.", "cost": "small",
         "challenger_verdict": "keep", "strongest_objection": "Turnout may be tiny."},
        {"id": "I2", "title": "Printed guide by post", "idea": "Mail a large-type guide.", "cost": "small",
         "challenger_verdict": "drop", "strongest_objection": "Postage eats the margin."}]}))
    monkeypatch.setattr(P.Project, "approved_plan", lambda self: ("plan-1", plan))
    if True:
        assert [p["key"] for p in P.proposals(root)] == ["T2/I1", "T2/I2"]
        with pytest.raises(P.ProjectError, match="name of the person"):
            P.decide_proposal(root, "T2/I1", "adopted", " ")
        with pytest.raises(P.ProjectError, match="no proposal"):
            P.decide_proposal(root, "T2/I9", "adopted", "Dana")
        got = P.decide_proposal(root, "T2/I1", "adopted", "Dana")
        assert got["requirement"] == "R3"
        assert P.Project(root).config().requirements[-1].text.startswith("Library afternoons: Host a monthly")
        with pytest.raises(P.ProjectError, match="already adopted"):
            P.decide_proposal(root, "T2/I1", "declined", "Dana")
        P.decide_proposal(root, "T2/I2", "declined", "Dana", "too costly")
        rows = {p["key"]: p["decision"] for p in P.proposals(root)}
        assert rows["T2/I1"]["decision"] == "adopted" and rows["T2/I2"]["note"] == "too costly"
        # the approved plan does not cover R3: nothing runs on it until a person approves a new plan
        assert "REQUIREMENT_UNCOVERED" in {d[0] for d in P._plan_rules().problems(plan, P.Project(root).plan_inputs())}
        assert P.Project(root).load()["changes"][-1]["because"] == "adopted R&D proposal T2/I1"
