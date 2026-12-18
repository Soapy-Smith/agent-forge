"""What makes a project plan acceptable, decided in code.

A plan is a set of tasks grouped into milestones. Each task is carried out later by one gated
workflow (its ``kind``), so a plan is only as good as its tasks are checkable:

* every requirement of the project is covered by at least one task, and every task names the
  requirement(s) it serves (no uncovered requirement, no untraced work);
* every task says how "done" will be decided: a question for a verified brief, a change for a
  tested code change, acceptance criteria for a deliverable - and for a deliverable at least one
  criterion that code decides, so "done" never rests on a model's opinion alone;
* dependencies exist, form no cycle and never point forward to a later milestone;
* a task only uses a kind of work the project can actually do (no code task without a repository,
  no brief without source documents).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

KINDS = ("brief", "code", "deliverable", "research", "ideas")
WORKFLOW = {"brief": "verified_brief", "code": "code_change", "deliverable": "deliverable"}
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
OPEN, CLOSE = "<<<TASK_JSON", "TASK_JSON>>>"


def deliverable_rules() -> Any:
    """The criteria rules of the deliverable pack: a plan's criteria must be ones that pack can check."""
    from agent_forge.engine import resolve_workflow_dir

    path = resolve_workflow_dir("deliverable") / "evals" / "rules.py"
    name = "_plan_deliverable_rules_" + hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _cycle(edges: dict[str, list[str]]) -> list[str] | None:
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        state[n] = 1
        stack.append(n)
        for m in edges.get(n, []):
            if state.get(m) == 1:
                return [*stack[stack.index(m):], m]
            if m in edges and state.get(m) is None:
                found = visit(m)
                if found:
                    return found
        stack.pop()
        state[n] = 2
        return None

    for n in edges:
        if state.get(n) is None:
            found = visit(n)
            if found:
                return found
    return None


def problems(plan: Any, inputs: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """(code, location, message, fix) for everything wrong with the plan. Empty = acceptable."""
    out: list[tuple[str, str, str, str]] = []

    def add(code: str, where: str, message: str, fix: str) -> None:
        out.append((code, where, message, fix))

    if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list) or not isinstance(plan.get("milestones"), list):
        return [("PLAN_SCHEMA", "plan", "a plan needs `milestones` and `tasks` lists", "Return {summary, milestones, tasks, risks, out_of_scope}.")]
    reqs = {str(r.get("id")): str(r.get("text")) for r in inputs.get("requirements") or [] if isinstance(r, dict)}
    milestones = [m for m in plan["milestones"] if isinstance(m, dict)]
    order = {str(m.get("id")): i for i, m in enumerate(milestones)}
    if not milestones or len(order) != len(plan["milestones"]):
        add("PLAN_SCHEMA", "milestones", "milestones must be objects with unique ids, at least one", "Give every milestone an id, a title and an exit condition.")
    for m in milestones:
        if not _ID.match(str(m.get("id") or "")) or not str(m.get("title") or "").strip() or not str(m.get("exit") or "").strip():
            add("PLAN_SCHEMA", f"milestones/{m.get('id')}", "a milestone needs an id, a title and an `exit` (what must be true to sign it off)",
                "State the exit condition a person can check at sign-off.")
    tasks = [t for t in plan["tasks"] if isinstance(t, dict)]
    ids = [str(t.get("id")) for t in tasks]
    if len(tasks) != len(plan["tasks"]) or not tasks:
        add("PLAN_SCHEMA", "tasks", "tasks must be a non-empty list of objects", "Return the tasks as objects.")
    limit = int(inputs.get("max_tasks") or 12)
    if len(tasks) > limit:
        add("TOO_MANY_TASKS", "tasks", f"the plan has {len(tasks)} tasks; this project allows {limit}", "Merge or drop tasks.")
    D = deliverable_rules()
    by_id = {}
    for t in tasks:
        tid = str(t.get("id"))
        where = f"tasks/{tid}"
        if not _ID.match(tid) or ids.count(tid) > 1 or tid in order:
            add("TASK_ID_INVALID", where, f"task id '{tid}' is malformed, used twice, or the same as a milestone id", "Use unique ids such as T1, T2.")
            continue
        by_id[tid] = t
        if not str(t.get("title") or "").strip() or not str(t.get("objective") or "").strip():
            add("PLAN_SCHEMA", where, "a task needs a title and an objective", "Say what the task produces and why.")
        if str(t.get("milestone")) not in order:
            add("UNKNOWN_MILESTONE", where, f"milestone '{t.get('milestone')}' is not in the plan", "Assign the task to one of the plan's milestones.")
        satisfies = [str(s) for s in t.get("satisfies") or []]
        unknown = [s for s in satisfies if s not in reqs]
        if not satisfies or unknown:
            add("TASK_UNTRACED", where, "the task names no requirement it serves" if not satisfies else f"unknown requirement(s): {', '.join(unknown)}",
                "List in `satisfies` the requirement ids this task serves; drop the task if it serves none.")
        kind = t.get("kind")
        if kind not in KINDS:
            add("PLAN_SCHEMA", where, f"kind must be one of {', '.join(KINDS)}", "Choose the kind of work that produces this task's result.")
        elif kind == "code":
            if not inputs.get("has_repo"):
                add("KIND_UNAVAILABLE", where, "a code task needs a repository, and this project has none", "Use a deliverable task, or drop it.")
            if not str(t.get("change") or "").strip():
                add("TASK_NOT_CHECKABLE", where, "a code task needs `change`: what the code must do when the task is done", "State the change; the repository's tests decide.")
        elif kind == "brief":
            if not inputs.get("has_sources"):
                add("KIND_UNAVAILABLE", where, "a brief task needs source documents, and this project has none", "Use a deliverable task, or drop it.")
            if not str(t.get("question") or "").strip():
                add("TASK_NOT_CHECKABLE", where, "a brief task needs `question`: the question the sources must answer", "State the question.")
        elif kind == "research":
            if not inputs.get("has_web"):
                add("KIND_UNAVAILABLE", where, "a research task needs agents that can open web pages, and this project is not set up for web research",
                    "Use a deliverable task that states its assumptions, or drop it.")
            qs = t.get("questions")
            if not isinstance(qs, list) or not qs or len(qs) > 12 or any(not isinstance(q, str) or len(q.split()) < 3 for q in qs):
                add("TASK_NOT_CHECKABLE", where, "a research task needs `questions`: 1 to 12 questions, each a full question",
                    "List the questions the research must answer; each gets a sourced finding or a recorded gap.")
        elif kind == "ideas":
            pass  # R&D proposals: the ideas workflow checks them, and nothing is adopted without the owner
        else:
            if D.panel_problems(t):
                add("TASK_NOT_CHECKABLE", where, "its round table cannot be used: " + "; ".join(D.panel_problems(t)[:2]),
                    "Give `panel` as at most 3 seats [{seat, lens}], or leave it out.")
            bad = D.criteria_problems(t.get("criteria"))
            if bad:
                add("TASK_NOT_CHECKABLE", where, "its acceptance criteria cannot be used: " + "; ".join(bad[:3]),
                    "Give criteria as [{id, text, check: {type, ...}}] with check types " + ", ".join(D.TYPES) + ".")
            elif all((c.get("check") or {}).get("type") == "judged" for c in t["criteria"]):
                add("DONE_ONLY_JUDGED", where, "every criterion of this task is `judged`: nothing about its result would be decided by code",
                    "Add at least one criterion code can check (required sections, phrases, a table, a length limit).")
    for tid, t in by_id.items():
        for dep in [str(a) for a in t.get("after") or []]:
            if dep not in by_id or dep == tid:
                add("UNKNOWN_DEPENDENCY", f"tasks/{tid}", f"`after` names '{dep}', which is not another task of the plan", "Depend only on tasks of this plan.")
            elif order.get(str(by_id[dep].get("milestone")), 0) > order.get(str(t.get("milestone")), 0):
                add("MILESTONE_ORDER", f"tasks/{tid}", f"it depends on {dep}, which belongs to a later milestone",
                    "Move one of the two tasks so that work never waits on a later milestone.")
    loop = _cycle({tid: [str(a) for a in t.get("after") or []] for tid, t in by_id.items()})
    if loop:
        add("DEPENDENCY_CYCLE", "tasks", "tasks depend on each other in a circle: " + " -> ".join(loop), "Break the circle.")
    covered = {s for t in by_id.values() for s in t.get("satisfies") or []}
    for rid in reqs:
        if rid not in covered:
            add("REQUIREMENT_UNCOVERED", f"requirements/{rid}", f"no task serves requirement {rid} (\"{reqs[rid][:120]}\")",
                f"Add a task that satisfies {rid}, or list {rid} in an existing task's `satisfies` if that task really delivers it.")
    for mid in order:
        if not any(str(t.get("milestone")) == mid for t in by_id.values()):
            add("EMPTY_MILESTONE", f"milestones/{mid}", f"milestone {mid} has no task", "Remove it or give it work.")
    return out


def task_hash(task: dict[str, Any], requirements: dict[str, str]) -> str:
    """Identity of a task's work: its specification plus the text of the requirements it serves."""
    spec = {k: task.get(k) for k in ("kind", "objective", "question", "change", "criteria", "after", "audience", "questions", "focus", "panel", "panel_rounds")}
    spec["requirements"] = [requirements.get(str(r), "") for r in task.get("satisfies") or []]
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


def render(plan: dict[str, Any], inputs: dict[str, Any]) -> str:
    reqs = [r for r in inputs.get("requirements") or [] if isinstance(r, dict)]
    cell = lambda s: " ".join(str(s or "").split()).replace("|", "/")[:200]
    md = [f"# Project plan: {cell(inputs.get('goal'))}", "", cell(plan.get("summary")), "", "## Milestones", "",
          "| milestone | title | signed off when |", "| --- | --- | --- |"]
    md += [f"| {m.get('id')} | {cell(m.get('title'))} | {cell(m.get('exit'))} |" for m in plan.get("milestones") or []]
    md += ["", "## Tasks", "", "| task | milestone | kind | title | after | serves | done is decided by |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for t in plan.get("tasks") or []:
        done = {"brief": f"verified_brief gates on: {cell(t.get('question'))}", "code": f"the repository's tests after: {cell(t.get('change'))}",
                "ideas": "the ideas gates (complete, traced, testable, not already planned); a challenger argues against each; the owner decides",
                "research": f"{len(t.get('questions') or [])} question(s): a sourced finding or a gap for each, sources opened again by a second agent",
                "deliverable": "; ".join(f"{c.get('id')} ({(c.get('check') or {}).get('type')})" for c in t.get("criteria") or [])}.get(t.get("kind"), "?")
        md.append(f"| {t.get('id')} | {t.get('milestone')} | {t.get('kind')} | {cell(t.get('title'))} | {', '.join(t.get('after') or []) or '-'} | "
                  f"{', '.join(t.get('satisfies') or [])} | {done} |")
    md += ["", "## Requirements and the tasks that serve them", "", "| requirement | text | tasks |", "| --- | --- | --- |"]
    for r in reqs:
        serving = [str(t.get("id")) for t in plan.get("tasks") or [] if str(r.get("id")) in (t.get("satisfies") or [])]
        md.append(f"| {r.get('id')} | {cell(r.get('text'))} | {', '.join(serving) or 'NONE'} |")
    if plan.get("risks"):
        md += ["", "## Risks the planner named", ""] + [f"- {cell(r.get('text'))} Mitigation: {cell(r.get('mitigation'))}" for r in plan["risks"] if isinstance(r, dict)]
    if plan.get("out_of_scope"):
        md += ["", "## Out of scope", ""] + [f"- {cell(x)}" for x in plan["out_of_scope"]]
    return "\n".join(md) + "\n"


def task_block(payload: dict[str, Any]) -> str:
    return f"{OPEN}\n{json.dumps(payload, indent=1, ensure_ascii=False)}\n{CLOSE}"


def parse_task_block(content: str) -> dict[str, Any] | None:
    start, end = (content or "").find(OPEN + "\n"), (content or "").rfind("\n" + CLOSE)
    if start < 0 or end < start:
        return None
    try:
        task = json.loads(content[start + len(OPEN) + 1:end])
    except json.JSONDecodeError:
        return None
    return task if isinstance(task, dict) else None


def load(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
