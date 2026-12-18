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
    "WEIGHTS_INVALID": "the weights are not five whole numbers adding up to 100 within the limits, each with a reason",
    "WEIGHTS_CHANGED": "the weights the ideas were written against are not the ones fixed at the start",
    "EVIDENCE_NOT_FOUND": "an idea quotes support that is not in the document it names",
    "SCORE_INVALID": "an idea lacks a whole-number score from 1 to 5 on every criterion",
    "SCORE_NOT_JUSTIFIED": "a score has no reason",
    "SCORES_UNIFORM": "every idea received exactly the same scores, so the scoring tells nothing apart",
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


def weights_defects(out: Any, R: Any) -> list[Defect]:
    if not isinstance(out, dict):
        return [_d("SCHEMA_INVALID", "output", "the output needs `weights` and `reasons`", "Return {weights, reasons, summary}.")]
    problems = R.weight_problems(out.get("weights"))
    if problems:
        return [_d("WEIGHTS_INVALID", "weights", "; ".join(problems),
                   f"Give one whole number for each of {', '.join(R.CRITERIA)}, adding up to 100, each between {R.MIN_WEIGHT} and {R.MAX_WEIGHT}.")]
    if out.get("set_by") == "owner":
        return []
    reasons = out.get("reasons") if isinstance(out.get("reasons"), dict) else {}
    thin = [k for k in R.CRITERIA if R.word_count(reasons.get(k)) < 6]
    same = len({R.fold(reasons.get(k)) for k in R.CRITERIA}) < len(R.CRITERIA)
    if thin or same:
        return [_d("WEIGHTS_INVALID", "reasons", "each weight needs its own reason in terms of this project" + (f" (missing or too short: {', '.join(thin)})" if thin else ""),
                   "Say for each criterion why it should count this much for this goal.")]
    return []


def weigh(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    inputs = dict(ctx.extra.get("run_inputs") or {})
    if R.word_count(inputs.get("goal")) < 3:
        return _verdict([_d("INPUT_INVALID", "inputs/goal", "the run needs the project's goal", "Start a new run with the goal.")], deny=True)
    defects = weights_defects(ctx.output, R)
    # weights the owner gave cannot be repaired by a model: an unusable set ends the run
    return _verdict(defects, deny=bool(defects) and bool(inputs.get("weights")))


def _documents(inputs: dict[str, Any], R: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in inputs.get("context") or []:
        path = Path(str(raw)).expanduser()
        try:
            out[path.name] = path.read_text(encoding="utf-8")[: R.CONTEXT_BUDGET]
        except (OSError, UnicodeDecodeError):
            continue
    return out


def ideas_defects(out: Any, inputs: dict[str, Any], sent_back: list[Any], previous: Any, R: Any,
                  documents: dict[str, str] | None = None) -> list[Defect]:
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
        missing = R.evidence_found(idea, documents or {})[1]
        if missing:
            defects.append(_d("EVIDENCE_NOT_FOUND", where, f"quoted support is not in the document it names: \"{missing[0]}\"",
                              "Copy the passage exactly from a context document and name that file, or remove the evidence entry."))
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
    defects = ideas_defects(ctx.output, inputs, sent_back, previous, R, _documents(inputs, R))
    fixed = ((ctx.extra.get("upstream") or {}).get("weigh") or {}).get("weights")
    if isinstance(ctx.output, dict) and ctx.output.get("weights") != fixed:
        defects.append(_d("WEIGHTS_CHANGED", "weights", "the weights in the output are not the ones fixed before the ideas were written",
                          "The weights are set by the weigh step and copied by code; they cannot be changed here."))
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
        problems = R.score_problems(v.get("scores"))
        if problems:
            defects.append(_d("SCORE_INVALID", f"verdicts/{iid}", "; ".join(problems), "Score the idea from 1 to 5 on every criterion."))
        else:
            reasons = v.get("reasons") if isinstance(v.get("reasons"), dict) else {}
            thin = [k for k in R.CRITERIA if R.word_count(reasons.get(k)) < 5]
            if thin:
                defects.append(_d("SCORE_NOT_JUSTIFIED", f"verdicts/{iid}", f"no reason, or too short a reason, for: {', '.join(thin)}",
                                  "Say for each score what about the idea earns it."))
        objection = v.get("strongest_objection")
        if R.word_count(objection) < 8 or R.covered(objection, R.idea_text(by_id[iid]) + " " + str(by_id[iid].get("why") or "")) > 0.9:
            defects.append(_d("CHALLENGE_NOT_GROUNDED", f"verdicts/{iid}",
                              "every idea needs the strongest objection to it, in your own words, even one you would keep; repeating the idea is not an objection",
                              "Say what is most likely to make this idea fail or not matter."))
    vectors = [tuple(sorted(v["scores"].items())) for v in out["verdicts"] if isinstance(v, dict) and not R.score_problems(v.get("scores"))]
    if len(by_id) >= 2 and len(vectors) == len(by_id) and len(set(vectors)) == 1:
        defects.append(_d("SCORES_UNIFORM", "verdicts", "every idea received exactly the same scores on every criterion",
                          "Different ideas differ somewhere. Score each on its own merits and use the whole scale."))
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
    fixed = (up.get("weigh") or {}).get("weights")
    if data.get("weights") != fixed or (up.get("ideate") or {}).get("weights") != fixed:
        defects.append(_d("WEIGHTS_CHANGED", "proposals.json", "the weights in the proposals are not the ones fixed at the start", "Use the fixed weights."))
    for p in data.get("proposals") or []:
        if not str(p.get("strongest_objection") or "").strip():
            defects.append(_d("REPORT_INVALID", f"proposals/{p.get('id')}", "a proposal travels without the challenger's objection", "Every proposal carries its objection."))
    return _verdict(defects, deny=True)
