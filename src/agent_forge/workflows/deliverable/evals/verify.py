"""Gates of the deliverable pack.

``draft``    the document meets every criterion that code can decide, has no placeholder text, and
             no passage a reviewer objected to is still in it.
``review``   the reviewer gave exactly one verdict per judged criterion and every quote it relies
             on is in the document (a "met" verdict must point at the passage that meets it).
``packaged`` the acceptance record matches the accepted document and review.

What they cannot check: whether a judged criterion is really met. That is the reviewer's call, shown
with its quote in acceptance.md for a human.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

from agent_forge.runtime.types import Decision, Defect, GateVerdict, HookContext

GATE = "verify_deliverable"
DEFECT_CODES = {
    "CRITERIA_INVALID": "the acceptance criteria given to the run cannot be used (deny)",
    "SCHEMA_INVALID": "the output does not have the required shape",
    "EMPTY": "the document has no content",
    "TOO_LONG": "the document is larger than the pack allows",
    "PLACEHOLDER": "the document contains placeholder text",
    "CRITERION_NOT_MET": "a criterion that code can decide is not met",
    "REVIEW_FINDING_UNRESOLVED": "a passage the reviewer objected to is still in the document",
    "ARTIFACT_MISMATCH": "a file on disk differs from the output",
    "REVIEW_INCOMPLETE": "a judged criterion has no verdict",
    "REVIEW_UNKNOWN_CRITERION": "a verdict names something that is not a judged criterion, or names one twice",
    "VERDICT_NOT_GROUNDED": "a verdict's quote is not in the document",
    "REPORT_INVALID": "the acceptance record does not match the accepted work",
    "PANEL_INVALID": "the round table given to the run cannot be used (deny)",
    "OBJECTION_NOT_GROUNDED": "a critic's objection does not quote a passage of the document",
    "OBJECTION_INVALID": "an objection does not say what is wrong or, for a must-fix, what to do instead",
    "TOO_MANY_MUST_FIX": "a seat raised more must-fix objections than allowed in one look",
    "PANEL_ROUND_OVER": "a seat tried to send the document back after the last round",
}


def _load(rel: str) -> Any:
    path = (Path(__file__).resolve().parent / rel).resolve()
    name = f"_deliverable_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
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


def _criteria(ctx: HookContext) -> list[dict[str, Any]]:
    return list((ctx.extra.get("run_inputs") or {}).get("criteria") or [])


def draft_defects(out: Any, criteria: list[dict[str, Any]], findings: list[Any], R: Any) -> list[Defect]:
    if not isinstance(out, dict) or not isinstance(out.get("title"), str) or not isinstance(out.get("markdown"), str):
        return [_d("SCHEMA_INVALID", "output", "the output needs `title` and `markdown`", "Return {title, body_markdown}.")]
    md = out["markdown"]
    if not out["title"].strip() or R.word_count(md) < 5:
        return [_d("EMPTY", "markdown", "the document has no real content", "Write the deliverable.")]
    defects = []
    if len(md) > R.MAX_CHARS:
        defects.append(_d("TOO_LONG", "markdown", f"the document has {len(md)} characters; the limit is {R.MAX_CHARS}", "Shorten it."))
    for m in list(R.PLACEHOLDERS.finditer(md))[:5]:
        defects.append(_d("PLACEHOLDER", f"markdown@{m.start()}", f"placeholder text '{m.group(0)}' is in the document",
                          "Replace it with real content, or remove the sentence if you cannot support it."))
    for c in criteria:
        result = R.evaluate(c, md)
        if result is not None and not result[0]:
            defects.append(_d("CRITERION_NOT_MET", f"criteria/{c['id']}", f"criterion {c['id']} (\"{c['text'][:160]}\") is not met: {result[1]}",
                              f"Change the document so that it meets criterion {c['id']}."))
    text = R.fold(md)
    for f in findings or []:
        quote = R.fold((f or {}).get("evidence")) if isinstance(f, dict) else ""
        if quote and quote in text:
            defects.append(_d("REVIEW_FINDING_UNRESOLVED", str(f.get("location") or "markdown"),
                              f"the reviewer objected to the passage \"{str(f.get('evidence'))[:120]}\" and it is still in the document",
                              "Rewrite or remove that passage so that the criterion is met."))
    return defects


def draft(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    criteria = _criteria(ctx)
    problems = R.criteria_problems(criteria)
    if problems:
        return _verdict([_d("CRITERIA_INVALID", "inputs/criteria", "; ".join(problems[:6]), "Start a new run with usable criteria.")], deny=True)
    panel = R.panel_problems(dict(ctx.extra.get("run_inputs") or {}))
    if panel:  # refuse before any critic is asked
        return _verdict([_d("PANEL_INVALID", "inputs/panel", "; ".join(panel[:4]), "Start a new run with a usable panel.")], deny=True)
    defects = draft_defects(ctx.output, criteria, ctx.extra.get("review_findings") or [], R)
    if not defects and ctx.workspace:
        try:
            same = (Path(ctx.workspace) / "deliverable.md").read_text(encoding="utf-8") == ctx.output["markdown"]
        except OSError:
            same = False
        if not same:
            defects.append(_d("ARTIFACT_MISMATCH", "deliverable.md", "deliverable.md differs from the output", "Write the returned document."))
    return _verdict(defects)


def review_defects(out: Any, criteria: list[dict[str, Any]], markdown: str, R: Any) -> list[Defect]:
    if not isinstance(out, dict) or not isinstance(out.get("verdicts"), list) or not isinstance(out.get("findings"), list):
        return [_d("SCHEMA_INVALID", "output", "the review needs `verdicts` and `findings` lists", "Return one verdict per judged criterion.")]
    want = {c["id"] for c in R.judged(criteria)}
    text = R.fold(markdown)
    seen: set[str] = set()
    defects = []
    for v in out["verdicts"]:
        cid = str((v or {}).get("criterion_id")) if isinstance(v, dict) else ""
        if cid not in want or cid in seen:
            defects.append(_d("REVIEW_UNKNOWN_CRITERION", f"verdicts/{cid}", f"'{cid}' is not a judged criterion, or has more than one verdict",
                              "Return exactly one verdict for each judged criterion and nothing else."))
            continue
        seen.add(cid)
        quote = R.fold(v.get("evidence"))
        met = v.get("verdict") == "met"
        if (met and not quote) or (quote and quote not in text):
            defects.append(_d("VERDICT_NOT_GROUNDED", f"verdicts/{cid}",
                              "a 'met' verdict must quote the passage of the document that meets the criterion, and any quote must "
                              "be copied exactly from the document",
                              "Copy the passage character for character; if no passage meets the criterion, the verdict is not_met."))
    for cid in sorted(want - seen):
        defects.append(_d("REVIEW_INCOMPLETE", f"verdicts/{cid}", f"judged criterion {cid} has no verdict", f"Add a verdict for {cid}."))
    return defects


def review(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    markdown = str(((ctx.extra.get("upstream") or {}).get("draft") or {}).get("markdown") or "")
    return _verdict(review_defects(ctx.output, _criteria(ctx), markdown, R))


def seat_defects(out: Any, markdown: str, inputs: dict[str, Any], R: Any) -> list[Defect]:
    if not isinstance(out, dict) or not isinstance(out.get("objections"), list) or not isinstance(out.get("findings"), list):
        return [_d("SCHEMA_INVALID", "output", "a critique needs `objections` and `findings` lists", "Return {objections, strengths}.")]
    text = R.fold(markdown)
    defects = []
    must = [o for o in out["objections"] if isinstance(o, dict) and o.get("weight") == "must_fix"]
    if len(must) > R.MAX_MUST_FIX:
        defects.append(_d("TOO_MANY_MUST_FIX", "objections", f"{len(must)} must-fix objections; a seat may raise {R.MAX_MUST_FIX} per look",
                          f"Keep the {R.MAX_MUST_FIX} that matter most as must_fix and mark the rest `consider`."))
    for i, o in enumerate(out["objections"]):
        where = f"objections/{i}"
        if not isinstance(o, dict) or o.get("weight") not in R.WEIGHTS:
            defects.append(_d("SCHEMA_INVALID", where, f"weight must be one of {', '.join(R.WEIGHTS)}", "Choose one."))
            continue
        quote = R.fold(o.get("passage"))
        if R.word_count(quote) < 2 or quote not in text:
            defects.append(_d("OBJECTION_NOT_GROUNDED", where, "an objection must quote the passage of the document it is about, copied exactly",
                              "Copy the passage character for character. An objection about something missing quotes the place where it belongs."))
        if R.word_count(str(o.get("problem") or "")) < 4 or (o["weight"] == "must_fix" and R.word_count(str(o.get("suggestion") or "")) < 3):
            defects.append(_d("OBJECTION_INVALID", where, "say what is wrong with the passage, and for a must-fix what to do instead",
                              "Add `problem`, and for must_fix a concrete `suggestion`."))
    look, rounds = int(out.get("round") or 1), R.panel_rounds(inputs)
    if look > rounds and any(isinstance(f, dict) and f.get("severity") == "blocking" for f in out["findings"]):
        defects.append(_d("PANEL_ROUND_OVER", "findings", f"look {look} comes after the last of {rounds} round(s); nothing may be sent back now",
                          "Report what is left as advisory."))
    return defects


def seat(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    inputs = dict(ctx.extra.get("run_inputs") or {})
    problems = R.panel_problems(inputs)
    if problems:
        return _verdict([_d("PANEL_INVALID", "inputs/panel", "; ".join(problems[:4]), "Start a new run with a usable panel.")], deny=True)
    markdown = str(((ctx.extra.get("upstream") or {}).get("draft") or {}).get("markdown") or "")
    return _verdict(seat_defects(ctx.output, markdown, inputs, R))


def packaged(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    up = ctx.extra.get("upstream") or {}
    out = ctx.output if isinstance(ctx.output, dict) else {}
    defects = []
    ws = Path(ctx.workspace) if ctx.workspace else None
    try:
        doc = (ws / "deliverable.md").read_text(encoding="utf-8") if ws else ""
        record = (ws / "acceptance.md").read_text(encoding="utf-8") if ws else ""
    except OSError:
        doc, record = "", ""
    if not doc or doc != (up.get("draft") or {}).get("markdown"):
        defects.append(_d("REPORT_INVALID", "deliverable.md", "deliverable.md is not the accepted document", "Do not rewrite it."))
    rows = out.get("criteria") or []
    if not record.strip() or len(rows) != len(_criteria(ctx)) or not all(r.get("met") for r in rows):
        defects.append(_d("REPORT_INVALID", "acceptance.md", "the acceptance record is missing or shows an unmet criterion",
                          "Every criterion must be met when the record is written."))
    for c in _criteria(ctx):
        result = R.evaluate(c, doc)
        if result is not None and not result[0]:
            defects.append(_d("REPORT_INVALID", f"criteria/{c['id']}", f"criterion {c['id']} is not met by the final document", "Fix the document."))
    return _verdict(defects, deny=True)
