"""Project layer: a goal becomes an approved plan, the plan becomes a line of gated jobs, and the
project's status is computed from what the gates and the people actually decided.

A project is a directory::

    project.yaml         goal, requirements, constraints, optional repo / sources
    planning/<run>/      runs of the project_plan workflow (the latest APPROVED one is the plan)
    line/                the factory line that carries the tasks out (queue/, runs/, line_state.json)
    project_state.json   which plan is being executed, milestone sign-offs, requirement changes

The rules, all enforced here rather than promised:

* **Nothing runs from an unapproved plan.** ``run`` refuses until a person approved a plan run.
* **Milestones are gates.** Only the tasks of the first milestone without a sign-off are queued. A
  milestone can be signed off only when every one of its tasks passed, and the sign-off records
  exactly which results it covers.
* **"Done" has one meaning.** A task is done when its run passed its gates (and was approved, where
  its workflow requires that). A requirement is delivered when every task serving it is done.
  Status is derived from run states; nobody types it in.
* **Change is traced.** Each task's work is identified by a hash of its specification and the text
  of the requirements it serves. When a requirement is edited or a new plan is approved, exactly
  the tasks whose hash changed (and what depends on them) become stale and are run again, and the
  sign-offs that covered them are withdrawn.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import factory
from .state import RunStore, atomic_write_text, now_iso, read_state

__all__ = ["Project", "ProjectError", "change_requirement", "init_project", "make_plan", "render_status", "run_project",
           "sign_off", "status"]

#: the file of a finished task that later tasks may build on
PRIMARY_OUTPUT = {"deliverable": "deliverable.md", "brief": "brief.md", "code": "report.md", "research": "notes.md", "ideas": "proposals.md"}
_RID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,15}$")


class ProjectError(RuntimeError):
    pass


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    goal: str
    requirements: list[Requirement]
    constraints: list[str] = Field(default_factory=list)
    audience: str = ""
    repo: str | None = None  # a code repository: allows code tasks
    sources: str | None = None  # a folder of source documents (already ingested text): allows brief tasks
    check: str | None = None  # the repository's test command, if not the default
    # Reference files the owner supplies (research notes, facts, house rules). Every document task is
    # shown them as context. They are the owner's material: the gates do not check what they say.
    references: list[str] = Field(default_factory=list)
    # The agents that answer can open web pages: allows research tasks. The runtime itself never goes online.
    web_research: bool = False
    # Ideas tasks: left empty, the system sets the weights of what a good idea is from the goal. The owner may fix them
    # here (impact, evidence, feasibility, novelty, testability: whole numbers adding up to 100) and move the bar.
    idea_weights: dict[str, int] = Field(default_factory=dict)
    idea_min_score: int | None = None
    max_tasks: int = 12
    max_parallel: int = 2


def _plan_rules() -> Any:
    from agent_forge.engine import resolve_workflow_dir

    path = resolve_workflow_dir("project_plan") / "evals" / "rules.py"
    name = "_project_layer_plan_rules_" + hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class Project:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.config_path = self.root / "project.yaml"
        self.planning = self.root / "planning"
        self.line_dir = self.root / "line"
        self.state_path = self.root / "project_state.json"
        if not self.config_path.is_file():
            raise ProjectError(f"{self.root} is not a project (no project.yaml); create one with `agent-forge project init`")

    def config(self) -> ProjectConfig:
        try:
            cfg = ProjectConfig.model_validate(yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {})
        except (yaml.YAMLError, ValidationError) as exc:
            raise ProjectError(f"{self.config_path}: {exc}") from exc
        ids = [r.id for r in cfg.requirements]
        if not ids or len(set(ids)) != len(ids) or not all(_RID.match(i) and r.text.strip() for i, r in zip(ids, cfg.requirements, strict=True)):
            raise ProjectError(f"{self.config_path}: a project needs requirements with unique ids (like R1) and a text each")
        return cfg

    def load(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {"plan_run": None, "tasks": {}, "signoffs": {}, "changes": [], "withdrawn": []}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save(self, state: dict[str, Any]) -> None:
        state["updated_at"] = now_iso()
        atomic_write_text(self.state_path, json.dumps(state, indent=2, default=str))

    def plan_inputs(self) -> dict[str, Any]:
        cfg = self.config()
        return {"goal": cfg.goal, "requirements": [r.model_dump() for r in cfg.requirements], "constraints": cfg.constraints,
                "has_repo": bool(cfg.repo), "has_sources": bool(cfg.sources), "has_web": bool(cfg.web_research), "max_tasks": cfg.max_tasks}

    # ---- the plan -------------------------------------------------------------------------------- #

    def plan_runs(self) -> list[dict[str, Any]]:
        out = []
        for d in sorted(self.planning.iterdir()) if self.planning.is_dir() else []:
            if (d / "state.json").is_file():
                s = read_state(d)
                out.append({"run_id": d.name, "status": s.get("status"), "created_at": s.get("created_at"),
                            "reviewer": (s.get("decision") or {}).get("reviewer")})
        return sorted(out, key=lambda r: str(r["created_at"]))

    def approved_plan(self) -> tuple[str, dict[str, Any]] | None:
        """(run id, plan) of the most recent plan run a person approved, re-checked against the plan rules."""
        approved = [r for r in self.plan_runs() if r["status"] == "APPROVED"]
        if not approved:
            return None
        run_id = approved[-1]["run_id"]
        store = RunStore.open(self.planning, run_id)
        ok, why = store.verify_trace()
        if not ok or store.dirty_paths():
            raise ProjectError(f"plan run {run_id} failed its integrity check ({why if not ok else 'its files changed after approval'}); "
                               "it cannot be executed")
        plan = json.loads((store.workspace / "plan.json").read_text(encoding="utf-8"))
        return run_id, plan

    def line(self) -> factory.Line | None:
        return factory.Line(self.line_dir) if (self.line_dir / "line.yaml").is_file() else None


def init_project(root: Path, *, name: str | None, goal: str, requirements: list[str], constraints: list[str] | None = None,
                 repo: str | None = None, sources: str | None = None, audience: str = "",
                 references: list[str] | None = None, web_research: bool = False) -> Project:
    root = Path(root)
    if (root / "project.yaml").exists():
        raise ProjectError(f"{root} already is a project")
    if not goal.strip() or not requirements:
        raise ProjectError("a project needs a goal and at least one requirement")
    for label, path in (("repo", repo), ("sources", sources)):
        if path and not Path(path).is_dir():
            raise ProjectError(f"{label} directory not found: {path}")
    for ref in references or []:
        if not Path(ref).is_file():
            raise ProjectError(f"reference file not found: {ref}")
    root.mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig(
        name=name or root.name, goal=goal.strip(), audience=audience, constraints=list(constraints or []),
        requirements=[Requirement(id=f"R{i}", text=t.strip()) for i, t in enumerate(requirements, 1)],
        repo=str(Path(repo).resolve()) if repo else None, sources=str(Path(sources).resolve()) if sources else None,
        references=[str(Path(r).resolve()) for r in references or []], web_research=bool(web_research))
    (root / "project.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, width=100), encoding="utf-8")
    return Project(root)


async def make_plan(root: Path, *, host: bool = False, profile: str | None = None,
                    separate_agents: bool | None = None, manager: str | None = None) -> Any:
    """Run the planning workflow. The result is a plan run that waits for a person's approval."""
    from agent_forge import engine

    project = Project(root)
    n = len(project.plan_runs()) + 1
    return await engine.run_workflow("project_plan", project.plan_inputs(), runs_root=project.planning, run_id=f"plan-{n}",
                                     host=host, profile=profile, use_memory=False,
                                     separate_agents=separate_agents, manager=manager)


# --------------------------------------------------------------------------- #
# executing
# --------------------------------------------------------------------------- #


def _task_hash(task: dict[str, Any], cfg: ProjectConfig) -> str:
    """The plan rules' task hash, extended by the content of the owner's reference files for document tasks:
    when the reference material changes, the documents written from it are out of date."""
    base = _plan_rules().task_hash(task, {r.id: r.text for r in cfg.requirements})
    if task.get("kind") != "deliverable" or not cfg.references:
        return base
    digest = hashlib.sha256()
    for ref in cfg.references:
        path = Path(ref)
        digest.update(path.read_bytes() if path.is_file() else b"<missing>")
    return base + "-" + digest.hexdigest()[:8]


def _job_spec(task: dict[str, Any], cfg: ProjectConfig, project: Project, kinds: dict[str, str],
              tasks: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    reqs = {r.id: r.text for r in cfg.requirements}
    kind = task["kind"]
    # what the tasks it depends on produced: later work builds on earlier, accepted work
    context = [str(project.line_dir / "runs" / dep / "workspace" / PRIMARY_OUTPUT[kinds[dep]])
               for dep in task.get("after") or [] if dep in kinds] + list(cfg.references)
    if kind == "ideas":
        return {"workflow": "ideas", "inputs": {
            "goal": cfg.goal, "requirements": [f"{r.id}: {r.text}" for r in cfg.requirements], "focus": task.get("focus") or task.get("objective") or "",
            # everything the plan already contains: an idea has to differ from these
            "existing": [f"{t.get('title')}: {t.get('objective')}" for tid, t in (tasks or {}).items() if tid != task.get("id")],
            "context": context,
            **({"weights": dict(cfg.idea_weights)} if cfg.idea_weights else {}),
            **({"min_score": cfg.idea_min_score} if cfg.idea_min_score is not None else {})}}
    if kind == "brief":
        return {"workflow": "verified_brief", "inputs": {"question": task["question"], **({"audience": cfg.audience} if cfg.audience else {})},
                "corpus_dir": cfg.sources}
    if kind == "research":
        return {"workflow": "research", "inputs": {"questions": task["questions"], "purpose": task["objective"]}}
    if kind == "code":
        return {"workflow": "code_change", "inputs": {"task": task["change"], "repo": cfg.repo, **({"check": cfg.check} if cfg.check else {})}}
    return {"workflow": "deliverable", "inputs": {
        "brief": task["objective"], "criteria": task["criteria"], "audience": task.get("audience") or cfg.audience,
        "requirements": [f"{r}: {reqs[r]}" for r in task.get("satisfies") or [] if r in reqs],
        "context": context,
        **({"panel": task["panel"], "panel_rounds": int(task.get("panel_rounds") or 2)} if task.get("panel") else {}),
    }}


def _sync(project: Project) -> dict[str, Any]:
    """Make the line match the approved plan: add the current milestone's jobs, reset what went stale."""
    R = _plan_rules()
    cfg = project.config()
    got = project.approved_plan()
    if got is None:
        raise ProjectError("no approved plan: run `agent-forge project plan`, read planning/<run>/workspace/plan.md, "
                           "then approve it with `agent-forge approve <run> --reviewer <name> --runs-root <project>/planning`")
    run_id, plan = got
    bad = R.problems(plan, project.plan_inputs())
    if bad:
        raise ProjectError(f"the approved plan {run_id} no longer fits the project ({bad[0][0]} at {bad[0][1]}: {bad[0][2]}). "
                           "Requirements were added or changed since: make and approve a new plan.")
    state = project.load()
    line = project.line() or factory.init_line(project.line_dir, name=cfg.name)
    line_cfg = yaml.safe_load(line.config_path.read_text(encoding="utf-8"))
    if line_cfg.get("max_parallel") != cfg.max_parallel:
        line_cfg["max_parallel"] = cfg.max_parallel
        line.config_path.write_text(yaml.safe_dump(line_cfg, sort_keys=False), encoding="utf-8")
    {r.id: r.text for r in cfg.requirements}
    tasks = {t["id"]: t for t in plan["tasks"]}
    kinds = {tid: t["kind"] for tid, t in tasks.items()}
    hashes = {tid: _task_hash(t, cfg) for tid, t in tasks.items()}

    # 1. jobs of tasks that left the plan, or whose work changed, are out of date
    existing = {p.stem for p in line.queue.glob("*.yaml")}
    removed = sorted(existing - set(tasks))
    stale = sorted(tid for tid in existing & set(tasks) if state["tasks"].get(tid, {}).get("hash") != hashes[tid])
    if removed:
        factory.reset_jobs(line, removed, f"task no longer in plan {run_id}")
        for jid in removed:
            (line.queue / f"{jid}.yaml").rename(line.queue / f"{jid}.yaml.removed")
    reset = factory.reset_jobs(line, stale, f"specification changed (plan {run_id})") if stale else []
    for jid in set(reset) | set(stale):
        (line.queue / f"{jid}.yaml").unlink(missing_ok=True)
    # a sign-off covers specific results: if any of them is gone, so is the sign-off
    milestone_of = {tid: t["milestone"] for tid, t in tasks.items()}
    hit = {milestone_of[j] for j in reset if j in milestone_of}
    order = [m["id"] for m in plan["milestones"]]
    if hit or state.get("plan_run") not in (None, run_id):
        first = min((order.index(m) for m in hit), default=None)
        for mid in list(state["signoffs"]):
            if mid not in order or (first is not None and order.index(mid) >= first):
                state["withdrawn"].append({**state["signoffs"].pop(mid), "milestone": mid, "withdrawn_at": now_iso(),
                                           "because": "work it covered was reset" if mid in order else "milestone left the plan"})
    state["plan_run"] = run_id

    # 2. queue the tasks of every signed-off milestone and of the first one that is not
    current = next((m for m in order if m not in state["signoffs"]), None)
    open_to = order.index(current) if current else len(order) - 1
    for tid, task in tasks.items():
        if order.index(task["milestone"]) > open_to or (line.queue / f"{tid}.yaml").exists():
            continue
        spec = _job_spec(task, cfg, project, kinds, tasks)
        factory.add_job(line, tid, workflow=spec["workflow"], inputs=spec["inputs"], corpus_dir=spec.get("corpus_dir"),
                        after=[a for a in task.get("after") or []], note=task["title"])
        state["tasks"][tid] = {"hash": hashes[tid], "queued_at": now_iso(), "plan_run": run_id}
    for tid in list(state["tasks"]):
        if tid not in tasks:
            state["tasks"].pop(tid)
    project.save(state)
    return {"plan_run": run_id, "plan": plan, "current": current, "reset": reset, "removed": removed}


async def run_project(root: Path, *, host: bool = False, max_jobs: int | None = None, on_event: Any = None,
                      separate_agents: bool | None = None, manager: str | None = None) -> dict[str, Any]:
    """Bring the line in step with the approved plan and work through the open milestone. Returns the status."""
    project = Project(root)
    synced = _sync(project)
    if on_event and (synced["reset"] or synced["removed"]):
        on_event({"kind": "stale", "reset": synced["reset"], "removed": synced["removed"]})
    await factory.run_line(project.line_dir, host=host, max_jobs=max_jobs, on_event=on_event,
                           separate_agents=separate_agents, manager=manager)
    return status(root)


def sign_off(root: Path, milestone: str, reviewer: str, note: str = "") -> dict[str, Any]:
    """A person accepts a milestone. Only possible when every task of it is done; records what it covers."""
    if not reviewer.strip():
        raise ProjectError("a sign-off needs the name of the person who decided it")
    project = Project(root)
    view = status(root)
    entry = next((m for m in view["milestones"] if m["id"] == milestone), None)
    if entry is None:
        raise ProjectError(f"'{milestone}' is not a milestone of the plan ({', '.join(m['id'] for m in view['milestones'])})")
    if entry["state"] == "signed_off":
        raise ProjectError(f"{milestone} is already signed off")
    if entry["state"] != "awaiting_signoff":
        open_tasks = [f"{t['id']} ({t['state']})" for t in entry["tasks"] if t["state"] != "done"]
        raise ProjectError(f"{milestone} cannot be signed off: " + (", ".join(open_tasks) + " not done" if open_tasks
                                                                    else "an earlier milestone is not signed off"))
    line = project.line()
    covers = {}
    for t in entry["tasks"]:
        run = read_state(line.runs / t["id"])
        covers[t["id"]] = {"status": run.get("status"), "workspace_head": run.get("workspace_head")}
    state = project.load()
    state["signoffs"][milestone] = {"reviewer": reviewer.strip(), "note": note, "at": now_iso(), "plan_run": view["plan_run"], "covers": covers}
    project.save(state)
    return state["signoffs"][milestone]


def change_requirement(root: Path, requirement_id: str, text: str, reviewer: str) -> dict[str, Any]:
    """Edit a requirement's text. The tasks that serve it go stale on the next run; the change is on record."""
    if not reviewer.strip() or not text.strip():
        raise ProjectError("a requirement change needs the new text and the name of the person who decided it")
    project = Project(root)
    raw = yaml.safe_load(project.config_path.read_text(encoding="utf-8"))
    target = next((r for r in raw["requirements"] if r["id"] == requirement_id), None)
    if target is None:
        raise ProjectError(f"no requirement {requirement_id}")
    before, target["text"] = target["text"], text.strip()
    project.config_path.write_text(yaml.safe_dump(raw, sort_keys=False, width=100), encoding="utf-8")
    state = project.load()
    change = {"requirement": requirement_id, "from": before, "to": text.strip(), "by": reviewer.strip(), "at": now_iso()}
    state["changes"].append(change)
    project.save(state)
    got = project.approved_plan()
    affected = sorted(t["id"] for t in got[1]["tasks"] if requirement_id in (t.get("satisfies") or [])) if got else []
    return {**change, "affected_tasks": affected}


# --------------------------------------------------------------------------- #
# R&D proposals: the team proposes, the owner decides
# --------------------------------------------------------------------------- #


def proposals(root: Path) -> list[dict[str, Any]]:
    """Every idea the project's accepted `ideas` tasks produced, with the owner's decision if there is one."""
    project = Project(root)
    decided = project.load().get("proposals") or {}
    got = project.approved_plan()
    out = []
    for task in (got[1]["tasks"] if got else []):
        run_dir = project.line_dir / "runs" / str(task["id"])
        if task.get("kind") != "ideas" or not (run_dir / "state.json").is_file() or read_state(run_dir).get("status") != "ACCEPTED":
            continue
        try:
            data = json.loads((run_dir / "workspace" / "proposals.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for p in data.get("proposals") or []:
            key = f"{task['id']}/{p.get('id')}"
            out.append({"key": key, "task": task["id"], **p, "decision": decided.get(key) or None})
    return out


def decide_proposal(root: Path, key: str, decision: str, reviewer: str, note: str = "") -> dict[str, Any]:
    """Record the owner's decision on a proposal. Adopting one adds it as a requirement; the plan then has to be
    extended and approved again before any work on it starts. Nothing adopts a proposal but this call."""
    if decision not in ("adopted", "declined"):
        raise ProjectError("a proposal is adopted or declined")
    if not reviewer.strip():
        raise ProjectError("a decision on a proposal needs the name of the person who made it")
    project = Project(root)
    found = next((p for p in proposals(root) if p["key"] == key), None)
    if found is None:
        known = ", ".join(p["key"] for p in proposals(root)) or "none yet"
        raise ProjectError(f"no proposal {key!r} (proposals: {known})")
    if found["decision"]:
        raise ProjectError(f"proposal {key} was already {found['decision']['decision']} by {found['decision']['by']}")
    state = project.load()
    entry: dict[str, Any] = {"decision": decision, "by": reviewer.strip(), "at": now_iso(), "note": note, "title": found.get("title")}
    if decision == "adopted":
        raw = yaml.safe_load(project.config_path.read_text(encoding="utf-8"))
        numbers = [int(m.group(1)) for r in raw["requirements"] if (m := re.fullmatch(r"R(\d+)", str(r["id"])))]
        rid = f"R{max(numbers, default=0) + 1}"
        text = " ".join(f"{found.get('title')}: {found.get('idea')}".split())[:600]
        raw["requirements"].append({"id": rid, "text": text})
        project.config_path.write_text(yaml.safe_dump(raw, sort_keys=False, width=100), encoding="utf-8")
        entry["requirement"] = rid
        state["changes"].append({"requirement": rid, "from": "", "to": text, "by": reviewer.strip(), "at": entry["at"],
                                 "because": f"adopted R&D proposal {key}"})
    state.setdefault("proposals", {})[key] = entry
    project.save(state)
    return {"key": key, **entry}


# --------------------------------------------------------------------------- #
# status: derived, never typed in
# --------------------------------------------------------------------------- #


def status(root: Path) -> dict[str, Any]:
    project = Project(root)
    cfg = project.config()
    state = project.load()
    runs = project.plan_runs()
    view: dict[str, Any] = {"project": cfg.name, "goal": cfg.goal, "root": str(project.root), "plan_run": None, "plan_runs": runs,
                            "milestones": [], "requirements": [], "inbox": [], "changes": state["changes"], "withdrawn": state["withdrawn"], "proposals": [],
                            "stop": None, "cost_usd": 0.0, "phase": "planning", "next": ""}
    got = project.approved_plan()
    if got is None:
        waiting = [r for r in runs if r["status"] == "AWAITING_APPROVAL"]
        pending = [r for r in runs if r["status"] == "AWAITING_MODEL"]
        view["requirements"] = [{"id": r.id, "text": r.text, "tasks": [], "state": "not planned"} for r in cfg.requirements]
        view["next"] = (f"read {project.planning / waiting[-1]['run_id'] / 'workspace' / 'plan.md'}, then: agent-forge approve "
                        f"{waiting[-1]['run_id']} --reviewer <name> --runs-root {project.planning}" if waiting else
                        f"answer the planning requests: agent-forge pending {pending[-1]['run_id']} --runs-root {project.planning}" if pending else
                        f"agent-forge project plan {project.root}")
        return view
    run_id, plan = got
    R = _plan_rules()
    view["proposals"] = [{"key": p["key"], "title": p.get("title"), "challenger": p.get("challenger_verdict"),
                          "decision": (p["decision"] or {}).get("decision"), "by": (p["decision"] or {}).get("by"),
                          "requirement": (p["decision"] or {}).get("requirement")} for p in proposals(root)]
    {r.id: r.text for r in cfg.requirements}
    line = project.line()
    board = line.board() if line else {"jobs": [], "stop": None, "cost_usd": 0.0}
    jobs = {j["id"]: j for j in board["jobs"]}
    view.update(plan_run=run_id, stop=board["stop"], cost_usd=board["cost_usd"], inbox=line.inbox() if line else [])
    order = [m["id"] for m in plan["milestones"]]
    task_state: dict[str, str] = {}
    for t in plan["tasks"]:
        job = jobs.get(t["id"])
        fresh = state["tasks"].get(t["id"], {}).get("hash") == _task_hash(t, cfg)
        if job is None:
            task_state[t["id"]] = "not started"
        elif not fresh:
            task_state[t["id"]] = "stale"
        else:
            task_state[t["id"]] = {"passed": "done", "waiting": f"waiting for {job['waiting_on']}", "failed": "failed",
                                   "skipped": "skipped", "running": "running", "queued": "queued"}[job["state"]]
    earlier_open = False
    for m in plan["milestones"]:
        tasks = [{"id": t["id"], "title": t["title"], "kind": t["kind"], "state": task_state[t["id"]], "satisfies": t.get("satisfies") or [],
                  "run_status": (jobs.get(t["id"]) or {}).get("status"), "after": t.get("after") or []}
                 for t in plan["tasks"] if t["milestone"] == m["id"]]
        signed = state["signoffs"].get(m["id"])
        if signed:
            mstate = "signed_off"
        elif earlier_open:
            mstate = "not_started"
        elif all(t["state"] == "done" for t in tasks):
            mstate = "awaiting_signoff"
        else:
            mstate = "in_progress"
        earlier_open = earlier_open or not signed
        view["milestones"].append({"id": m["id"], "title": m["title"], "exit": m["exit"], "state": mstate, "tasks": tasks,
                                   "signoff": signed})
    for r in cfg.requirements:
        serving = [t["id"] for t in plan["tasks"] if r.id in (t.get("satisfies") or [])]
        done = bool(serving) and all(task_state[t] == "done" for t in serving)
        signed = done and all(state["signoffs"].get(next(t["milestone"] for t in plan["tasks"] if t["id"] == tid)) for tid in serving)
        view["requirements"].append({"id": r.id, "text": r.text, "tasks": serving,
                                     "state": "delivered and signed off" if signed else "delivered" if done else
                                     "not covered by the plan" if not serving else "open"})
    plan_fits = not R.problems(plan, project.plan_inputs())
    states = [m["state"] for m in view["milestones"]]
    if not plan_fits:
        view["phase"], view["next"] = "replan", f"the requirements changed beyond the approved plan: agent-forge project plan {project.root}"
    elif all(s == "signed_off" for s in states):
        view["phase"], view["next"] = "complete", "every milestone is signed off"
    elif board["stop"]:
        view["phase"], view["next"] = "stopped", f"agent-forge factory restart {project.line_dir} --reviewer <name>"
    elif "awaiting_signoff" in states:
        mid = order[states.index("awaiting_signoff")]
        view["phase"], view["next"] = "signoff", f"agent-forge project signoff {project.root} {mid} --reviewer <name>"
    elif any(i["kind"] != "line_stopped" for i in view["inbox"]):
        view["phase"], view["next"] = "waiting", f"agent-forge factory inbox {project.line_dir}"
    else:
        view["phase"], view["next"] = "executing", f"agent-forge project run {project.root}"
    return view


def render_status(view: dict[str, Any]) -> str:
    cell = lambda s: " ".join(str(s or "").split()).replace("|", "/")[:180]
    md = [f"# Project status: {view['project']}", "", f"**Goal:** {cell(view['goal'])}", "",
          "Every state below is computed from run records. \"Done\" means the task's run passed its gates and, where its",
          "workflow requires it, was approved by a person. Nothing here was typed in.", "",
          f"**Phase:** {view['phase']}. **Next:** `{view['next']}`", ""]
    if view["stop"]:
        md += [f"**The line is stopped:** {cell(view['stop']['reason'])}", ""]
    md += ["## Requirements", "", "| requirement | text | served by | state |", "| --- | --- | --- | --- |"]
    md += [f"| {r['id']} | {cell(r['text'])} | {', '.join(r['tasks']) or '-'} | {r['state']} |" for r in view["requirements"]]
    for m in view["milestones"]:
        signed = m["signoff"]
        md += ["", f"## {m['id']} {cell(m['title'])}: {m['state'].replace('_', ' ')}", "", f"Signed off when: {cell(m['exit'])}", ""]
        if signed:
            md += [f"Signed off by {signed['reviewer']} at {signed['at']}" + (f" ({cell(signed['note'])})" if signed.get("note") else "") + ".", ""]
        md += ["| task | kind | title | state | run status | serves |", "| --- | --- | --- | --- | --- | --- |"]
        md += [f"| {t['id']} | {t['kind']} | {cell(t['title'])} | {t['state']} | {t['run_status'] or '-'} | {', '.join(t['satisfies'])} |" for t in m["tasks"]]
    if view["inbox"]:
        md += ["", "## Waiting for a person", ""] + [f"- {i['kind']}" + (f" {i['job']}" if i["job"] else "") + f": `{i['command']}`" for i in view["inbox"]]
    if view["changes"]:
        md += ["", "## Requirement changes", ""] + [f"- {c['at']}: {c['requirement']} changed by {c['by']}: \"{cell(c['from'])}\" -> \"{cell(c['to'])}\"" for c in view["changes"]]
    if view.get("proposals"):
        md += ["", "## R&D proposals", "", "Proposed by the team. Only the owner adopts or declines one; an adopted proposal becomes a requirement.", "",
               "| proposal | title | challenger | owner's decision |", "| --- | --- | --- | --- |"]
        md += [f"| {p['key']} | {cell(p['title'])} | {p['challenger']} | "
               + (f"{p['decision']} by {p['by']}" + (f" (now {p['requirement']})" if p.get("requirement") else "") if p["decision"] else "waiting for the owner")
               + " |" for p in view["proposals"]]
    if view["withdrawn"]:
        md += ["", "## Withdrawn sign-offs", ""] + [f"- {w['milestone']} (was signed by {w['reviewer']}): {w['because']}" for w in view["withdrawn"]]
    md += ["", f"Plan: run `{view['plan_run'] or 'none approved'}`. Cost so far: ${view['cost_usd']:.4f}."]
    return "\n".join(md) + "\n"
