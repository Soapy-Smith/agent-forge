"""Gates of the ideas pack.

``ideate``    each idea is complete, traced to a requirement (or declared as widening the project),
              distinct from the other ideas and from what is already planned, has a first test, and
              an idea the challenger sent back was changed or withdrawn.
``challenge`` the challenger gave one verdict per idea with an objection in its own words.
``packaged``  proposals.md and proposals.json hold exactly the accepted ideas with their objections.

What they cannot check: whether an idea is good, feasible or really new. Novelty is checked only
against the project's own plan and the other ideas, by word overlap, which a rewording can defeat.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from agent_forge.runtime.types import Decision, Defect, GateVerdict, HookContext

GATE = "verify_ideas"
DEFECT_CODES = {
    "INPUT_INVALID": "the run was given no goal (deny)",
    "SCHEMA_INVALID": "the output does not have the required shape",
    "NO_IDEAS": "the output holds no idea and does not say why",
    "TOO_MANY_IDEAS": "more ideas than the run allows",
    "DUPLICATE_ID": "two ideas share an id, or an id is unusable",
    "IDEA_INCOMPLETE": "an idea lacks what it is, why, how it differs, or its cost",
    "NOT_TRACED": "an idea names no known requirement and does not say that it widens the project",
    "PRIOR_ART_MISSING": "an idea does not name the closest thing that already exists",
    "UNTESTABLE": "an idea has no cheap first test or no statement of what success looks like",
    "DUPLICATE_IDEA": "two ideas are the same idea",
    "ALREADY_PLANNED": "an idea repeats what the project already plans",
    "CHALLENGE_UNRESOLVED": "an idea the challenger sent back is still present unchanged",
    "ARTIFACT_MISMATCH": "a file on disk differs from the output",
    "CHALLENGE_INCOMPLETE": "an idea has no verdict from the challenger",
    "CHALLENGE_UNKNOWN": "a verdict names something that is not an idea, or names one twice",
    "CHALLENGE_NOT_GROUNDED": "a verdict gives no objection in the challenger's own words",
    "REPORT_INVALID": "the proposals do not match the accepted work",
}


def _load(rel: str) -> Any:
    path = (Path(__file__).resolve().parent / rel).resolve()
    name = f"_ideas_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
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


def _d(code: str, location: str, message: str, fix: str) -> Defect:
    return Defect(code=code, location=location, message=message, remediation_action=fix)


def _verdict(defects: list[Defect], *, deny: bool = False, **meta: Any) -> GateVerdict:
    if not defects:
        return GateVerdict(decision=Decision.ALLOW, gate=GATE, metadata=meta)
    codes = ", ".join(sorted({d.code for d in defects}))
    return GateVerdict(decision=Decision.DENY if deny else Decision.REPAIR, gate=GATE,
                       reason=f"{len(defects)} defect(s): {codes}", defects=defects, metadata=meta)


def ideas_defects(out: Any, inputs: dict[str, Any], sent_back: list[Any], previous: Any, R: Any) -> list[Defect]:
    if not isinstance(out, dict) or not isinstance(out.get("ideas"), list):
        return [_d("SCHEMA_INVALID", "output", "the output needs an `ideas` list", "Return {ideas, nothing_new_because}.")]
    ideas = [i for i in out["ideas"] if isinstance(i, dict)]
    if not ideas:
        if R.word_count(out.get("nothing_new_because")) >= 6:
            return []  # "I found nothing worth proposing, because ..." is a correct result
        return [_d("NO_IDEAS", "ideas", "there is no idea and no reason why", "Propose ideas, or say in `nothing_new_because` why there is nothing worth proposing.")]
    defects: list[Defect] = []
    if len(ideas) > R.max_ideas(inputs):
        defects.append(_d("TOO_MANY_IDEAS", "ideas", f"{len(ideas)} ideas; this run allows {R.max_ideas(inputs)}", "Keep the strongest."))
    known = R.requirement_ids(inputs.get("requirements"))
    seen: set[str] = set()
    for n, idea in enumerate(ideas):
        iid = str(idea.get("id") or "")
        where = f"ideas/{iid or n}"
        if not R.valid_id(iid) or iid in seen:
            defects.append(_d("DUPLICATE_ID", where, f"idea id '{iid}' is missing, unusable or used twice", "Give every idea its own short id (I1, I2, ...)."))
        seen.add(iid)
        defects += [_d(code, where, msg, fix) for code, msg, fix in R.idea_problems(idea, known)]
        hit = R.planned_match(idea, inputs.get("existing") or [])
        if hit:
            defects.append(_d("ALREADY_PLANNED", where, f"this repeats what the project already plans: \"{hit[:140]}\"",
                              "Drop it, or propose something the plan does not contain."))
        for other in ideas[:n]:
            if R.same_idea(idea, other):
                defects.append(_d("DUPLICATE_IDEA", where, f"this is the same idea as {other.get('id')}", "Merge the two or replace one."))
                break
    before = {str(i.get("id")): i for i in ((previous or {}).get("ideas") or []) if isinstance(i, dict)} if isinstance(previous, dict) else {}
    for f in sent_back or []:
        iid = str((f or {}).get("location") or "").removeprefix("ideas/") if isinstance(f, dict) else ""
        old = before.get(iid)
        if old and any(R.unchanged(old, i) for i in ideas):
            defects.append(_d("CHALLENGE_UNRESOLVED", f"ideas/{iid}", f"the challenger sent idea {iid} back and it is still present unchanged",
                              "Change the idea to answer the objection, or withdraw it."))
    return defects


def ideate(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    inputs = dict(ctx.extra.get("run_inputs") or {})
    if R.word_count(inputs.get("goal")) < 3:
        return _verdict([_d("INPUT_INVALID", "inputs/goal", "the run needs the project's goal", "Start a new run with the goal.")], deny=True)
    sent_back = ctx.extra.get("review_findings") or []
    previous = None
    if sent_back and ctx.workspace:
        try:
            previous = json.loads((Path(ctx.workspace) / "challenge.json").read_text(encoding="utf-8")).get("challenged_output")
        except (OSError, json.JSONDecodeError, AttributeError):
            previous = None
    defects = ideas_defects(ctx.output, inputs, sent_back, previous, R)
    if not defects and ctx.workspace:
        try:
            same = json.loads((Path(ctx.workspace) / "ideas.json").read_text(encoding="utf-8")) == ctx.output
        except (OSError, json.JSONDecodeError):
            same = False
        if not same:
            defects.append(_d("ARTIFACT_MISMATCH", "ideas.json", "ideas.json differs from the output", "Write the returned ideas."))
    return _verdict(defects)


def challenge_defects(out: Any, ideas: list[dict[str, Any]], R: Any) -> list[Defect]:
    if not isinstance(out, dict) or not isinstance(out.get("verdicts"), list) or not isinstance(out.get("findings"), list):
        return [_d("SCHEMA_INVALID", "output", "the challenge needs `verdicts` and `findings` lists", "Return one verdict per idea.")]
    by_id = {str(i.get("id")): i for i in ideas}
    seen: set[str] = set()
    defects = []
    for v in out["verdicts"]:
        iid = str((v or {}).get("idea_id")) if isinstance(v, dict) else ""
        if iid not in by_id or iid in seen:
            defects.append(_d("CHALLENGE_UNKNOWN", f"verdicts/{iid}", f"'{iid}' is not an idea you were given, or has more than one verdict",
                              "Return exactly one verdict for each idea."))
            continue
        seen.add(iid)
        if v.get("verdict") not in R.VERDICTS:
            defects.append(_d("SCHEMA_INVALID", f"verdicts/{iid}", f"verdict must be one of {', '.join(R.VERDICTS)}", "Choose one."))
            continue
        objection = v.get("strongest_objection")
        if R.word_count(objection) < 8 or R.covered(objection, R.idea_text(by_id[iid]) + " " + str(by_id[iid].get("why") or "")) > 0.9:
            defects.append(_d("CHALLENGE_NOT_GROUNDED", f"verdicts/{iid}",
                              "every idea needs the strongest objection to it, in your own words, even one you would keep; repeating the idea is not an objection",
                              "Say what is most likely to make this idea fail or not matter."))
    for iid in sorted(set(by_id) - seen):
        defects.append(_d("CHALLENGE_INCOMPLETE", f"verdicts/{iid}", f"idea {iid} has no verdict", f"Add a verdict for {iid}."))
    return defects


def challenge(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    ideas = list(((ctx.extra.get("upstream") or {}).get("ideate") or {}).get("ideas") or [])
    return _verdict(challenge_defects(ctx.output, ideas, R))


def packaged(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    up = ctx.extra.get("upstream") or {}
    ideas = list((up.get("ideate") or {}).get("ideas") or [])
    ws = Path(ctx.workspace) if ctx.workspace else None
    try:
        text = (ws / "proposals.md").read_text(encoding="utf-8") if ws else ""
        data = json.loads((ws / "proposals.json").read_text(encoding="utf-8")) if ws else {}
    except (OSError, json.JSONDecodeError):
        text, data = "", {}
    defects = []
    if not text.strip() or sorted(p.get("id") for p in data.get("proposals") or []) != sorted(i.get("id") for i in ideas):
        defects.append(_d("REPORT_INVALID", "proposals.md", "the proposals are missing or do not list exactly the accepted ideas", "Write them from the accepted ideas."))
    for p in data.get("proposals") or []:
        if not str(p.get("strongest_objection") or "").strip():
            defects.append(_d("REPORT_INVALID", f"proposals/{p.get('id')}", "a proposal travels without the challenger's objection", "Every proposal carries its objection."))
    return _verdict(defects, deny=True)
