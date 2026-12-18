"""PreStop gate of the project_plan pack: the plan must pass every rule of rules.problems, and the
files on disk must be exactly the plan that was returned."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from agent_forge.runtime.types import Decision, Defect, GateVerdict, HookContext

GATE = "verify_plan"
DEFECT_CODES = {
    "PLAN_SCHEMA": "the plan does not have the required shape",
    "TOO_MANY_TASKS": "the plan has more tasks than the project allows",
    "TASK_ID_INVALID": "a task id is malformed or not unique",
    "UNKNOWN_MILESTONE": "a task belongs to a milestone that is not in the plan",
    "EMPTY_MILESTONE": "a milestone has no task",
    "TASK_UNTRACED": "a task serves no known requirement",
    "REQUIREMENT_UNCOVERED": "a requirement is served by no task",
    "KIND_UNAVAILABLE": "a task needs a repository or source documents the project does not have",
    "TASK_NOT_CHECKABLE": "a task does not say how 'done' will be decided",
    "DONE_ONLY_JUDGED": "a deliverable's acceptance rests on judgement alone",
    "UNKNOWN_DEPENDENCY": "a task depends on something that is not a task of the plan",
    "MILESTONE_ORDER": "a task depends on work of a later milestone",
    "DEPENDENCY_CYCLE": "tasks depend on each other in a circle",
    "ARTIFACT_MISMATCH": "plan.json or plan.md on disk differ from the returned plan",
}


def _load(rel: str) -> Any:
    path = (Path(__file__).resolve().parent / rel).resolve()
    name = f"_project_plan_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def gate(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    inputs = dict(ctx.extra.get("run_inputs") or {})
    defects = [Defect(code=c, location=w, message=m, remediation_action=f) for c, w, m, f in R.problems(ctx.output, inputs)]
    if not defects and ctx.workspace:
        ws = Path(ctx.workspace)
        try:
            same = json.loads((ws / "plan.json").read_text(encoding="utf-8")) == ctx.output and \
                (ws / "plan.md").read_text(encoding="utf-8") == R.render(ctx.output, inputs)
        except (OSError, json.JSONDecodeError):
            same = False
        if not same:
            defects.append(Defect(code="ARTIFACT_MISMATCH", location="plan.json", message="plan.json / plan.md differ from the returned plan",
                                  remediation_action="Write exactly the returned plan."))
    if not defects:
        return GateVerdict(decision=Decision.ALLOW, gate=GATE, metadata={"tasks": len(ctx.output["tasks"])})
    codes = ", ".join(sorted({d.code for d in defects}))
    return GateVerdict(decision=Decision.REPAIR, gate=GATE, reason=f"{len(defects)} defect(s): {codes}", defects=defects)
