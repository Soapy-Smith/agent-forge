"""Gates of the research pack.

``investigate`` every question is answered or recorded as a gap; every finding has a usable source,
                dates and a short quote; figures in a statement are in its quote; nothing the
                checker refused is still there unchanged.
``check``       the second agent gave exactly one verdict per finding and, for each, said in its own
                words what it saw on the page.
``packaged``    notes.md and sources.json hold exactly the accepted findings, all confirmed.

What they cannot check: this process has no web access. It cannot open a source, so it cannot tell
a real page from an invented one. That is the checker's job, and the checker is a model.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from agent_forge.runtime.types import Decision, Defect, GateVerdict, HookContext

GATE = "verify_research"
DEFECT_CODES = {
    "QUESTIONS_INVALID": "the questions given to the run cannot be used (deny)",
    "SCHEMA_INVALID": "the output does not have the required shape",
    "NO_FINDINGS": "the output has neither findings nor gaps",
    "TOO_MANY_FINDINGS": "more findings than the run allows",
    "DUPLICATE_ID": "two findings share an id, or an id is unusable",
    "UNKNOWN_QUESTION": "a finding or gap names a question that is not in the run",
    "STATEMENT_INVALID": "a statement is empty, too short or too long",
    "URL_INVALID": "a source is not a public web address",
    "SOURCE_INCOMPLETE": "a source lacks its title or publisher",
    "DATE_INVALID": "a date is missing or malformed",
    "EXCERPT_MISSING": "a finding quotes nothing from its source",
    "EXCERPT_TOO_LONG": "a finding copies more than a few words from its source",
    "FIGURE_NOT_IN_EXCERPT": "a figure in a statement is not in the quoted words",
    "QUESTION_UNANSWERED": "a question has neither a finding nor a gap",
    "TOO_FEW_SOURCES": "an answered question rests on fewer independent sites than required",
    "CHECK_FINDING_UNRESOLVED": "a finding the checker did not confirm is still present unchanged",
    "ARTIFACT_MISMATCH": "a file on disk differs from the output",
    "CHECK_INCOMPLETE": "a finding has no verdict from the checker",
    "CHECK_UNKNOWN": "a verdict names something that is not a finding, or names one twice",
    "CHECK_NOT_GROUNDED": "a verdict does not say, in the checker's own words, what the page shows",
    "REPORT_INVALID": "the notes do not match the accepted work",
}


def _load(rel: str) -> Any:
    path = (Path(__file__).resolve().parent / rel).resolve()
    name = f"_research_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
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


def _inputs(ctx: HookContext) -> dict[str, Any]:
    return dict(ctx.extra.get("run_inputs") or {})


def findings_defects(out: Any, inputs: dict[str, Any], refused: list[Any], previous: Any, R: Any) -> list[Defect]:
    if not isinstance(out, dict) or not isinstance(out.get("findings"), list) or not isinstance(out.get("gaps"), list):
        return [_d("SCHEMA_INVALID", "output", "the output needs `findings` and `gaps` lists", "Return {findings, gaps, searches}.")]
    qs = R.questions(inputs.get("questions"))
    known = {q["id"] for q in qs}
    findings = [f for f in out["findings"] if isinstance(f, dict)]
    gaps = [g for g in out["gaps"] if isinstance(g, dict)]
    if not findings and not gaps:
        return [_d("NO_FINDINGS", "output", "there is neither a finding nor a gap", "Research the questions; record a gap for what cannot be found.")]
    defects: list[Defect] = []
    limit = int(inputs.get("max_findings") or 20)
    if len(findings) > limit:
        defects.append(_d("TOO_MANY_FINDINGS", "findings", f"{len(findings)} findings; this run allows {limit}", "Keep the findings that answer the questions."))
    seen: set[str] = set()
    for i, f in enumerate(findings):
        fid = str(f.get("id") or "")
        where = f"findings/{fid or i}"
        if not R.valid_id(fid) or fid in seen:
            defects.append(_d("DUPLICATE_ID", where, f"finding id '{fid}' is missing, unusable or used twice", "Give every finding its own short id (F1, F2, ...)."))
        seen.add(fid)
        defects += [_d(code, where, msg, fix) for code, msg, fix in R.finding_problems(f, known)]
    for g in gaps:
        if str(g.get("question_id")) not in known or R.word_count(g.get("note")) < 3:
            defects.append(_d("UNKNOWN_QUESTION", f"gaps/{g.get('question_id')}", "a gap needs the id of one of the questions and a note on what could not be found",
                              "Name the question and say what is missing."))
    need = max(1, int(inputs.get("min_sources") or 1))
    gap_ids = {str(g.get("question_id")) for g in gaps}
    for q in qs:
        sites = {R.site(f.get("source_url")) for f in findings if str(f.get("question_id")) == q["id"]} - {""}
        if not sites and q["id"] not in gap_ids:
            defects.append(_d("QUESTION_UNANSWERED", f"questions/{q['id']}", f"question {q['id']} (\"{q['text'][:140]}\") has neither a finding nor a gap",
                              "Add a finding with its source, or a gap saying what you looked for and did not find."))
        elif sites and len(sites) < need and q["id"] not in gap_ids:
            defects.append(_d("TOO_FEW_SOURCES", f"questions/{q['id']}", f"question {q['id']} rests on {len(sites)} site(s); this run asks for {need} independent ones",
                              f"Add a finding from another publisher, or record a gap for {q['id']} saying that only {len(sites)} could be found."))
    # A finding the checker refused must change or go. `previous` is the output the checker saw.
    before = {str(f.get("id")): f for f in ((previous or {}).get("findings") or []) if isinstance(f, dict)} if isinstance(previous, dict) else {}
    for r in refused or []:
        fid = str((r or {}).get("location") or "").removeprefix("findings/") if isinstance(r, dict) else ""
        old = before.get(fid)
        if old and any(R.same_finding(old, f) for f in findings):
            defects.append(_d("CHECK_FINDING_UNRESOLVED", f"findings/{fid}", f"the checker did not confirm finding {fid} and it is still present unchanged",
                              "Correct the statement to what the page says, replace the source, or drop the finding and record a gap."))
    return defects


def investigate(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    inputs = _inputs(ctx)
    problems = R.question_problems(inputs.get("questions"))
    if problems:
        return _verdict([_d("QUESTIONS_INVALID", "inputs/questions", "; ".join(problems[:6]), "Start a new run with usable questions.")], deny=True)
    refused = ctx.extra.get("review_findings") or []
    previous = None
    if refused and ctx.workspace:
        try:
            previous = json.loads((Path(ctx.workspace) / "check.json").read_text(encoding="utf-8")).get("checked_output")
        except (OSError, json.JSONDecodeError, AttributeError):
            previous = None
    defects = findings_defects(ctx.output, inputs, refused, previous, R)
    if not defects and ctx.workspace:
        try:
            same = json.loads((Path(ctx.workspace) / "findings.json").read_text(encoding="utf-8")) == ctx.output
        except (OSError, json.JSONDecodeError):
            same = False
        if not same:
            defects.append(_d("ARTIFACT_MISMATCH", "findings.json", "findings.json differs from the output", "Write the returned findings."))
    return _verdict(defects)


def check_defects(out: Any, findings: list[dict[str, Any]], R: Any) -> list[Defect]:
    if not isinstance(out, dict) or not isinstance(out.get("checks"), list) or not isinstance(out.get("findings"), list):
        return [_d("SCHEMA_INVALID", "output", "the check needs `checks` and `findings` lists", "Return one verdict per finding.")]
    by_id = {str(f.get("id")): f for f in findings}
    seen: set[str] = set()
    defects = []
    for c in out["checks"]:
        fid = str((c or {}).get("finding_id")) if isinstance(c, dict) else ""
        if fid not in by_id or fid in seen:
            defects.append(_d("CHECK_UNKNOWN", f"checks/{fid}", f"'{fid}' is not a finding you were given, or has more than one verdict",
                              "Return exactly one verdict for each finding and nothing else."))
            continue
        seen.add(fid)
        if c.get("verdict") not in R.VERDICTS:
            defects.append(_d("SCHEMA_INVALID", f"checks/{fid}", f"verdict must be one of {', '.join(R.VERDICTS)}", "Choose one."))
            continue
        saw = R.fold(c.get("seen"))
        f = by_id[fid]
        copied = saw and (saw == R.fold(f.get("statement")) or saw == R.fold(f.get("excerpt")))
        if c["verdict"] != "unreachable" and (R.word_count(saw) < R.MIN_SEEN_WORDS or copied):
            defects.append(_d("CHECK_NOT_GROUNDED", f"checks/{fid}",
                              "say in your own words what the page shows about this statement; repeating the statement or its quote is not a check",
                              f"Open the source and describe what it says, in at least {R.MIN_SEEN_WORDS} words of your own."))
    for fid in sorted(set(by_id) - seen):
        defects.append(_d("CHECK_INCOMPLETE", f"checks/{fid}", f"finding {fid} has no verdict", f"Add a verdict for {fid}."))
    return defects


def check(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    findings = list(((ctx.extra.get("upstream") or {}).get("investigate") or {}).get("findings") or [])
    return _verdict(check_defects(ctx.output, findings, R))


def packaged(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    up = ctx.extra.get("upstream") or {}
    findings = list((up.get("investigate") or {}).get("findings") or [])
    checks = {str(c.get("finding_id")): c for c in (up.get("check") or {}).get("checks") or []}
    ws = Path(ctx.workspace) if ctx.workspace else None
    defects = []
    try:
        notes = (ws / "notes.md").read_text(encoding="utf-8") if ws else ""
        data = json.loads((ws / "sources.json").read_text(encoding="utf-8")) if ws else {}
    except (OSError, json.JSONDecodeError):
        notes, data = "", {}
    if not notes.strip() or [f.get("id") for f in data.get("findings") or []] != [f.get("id") for f in findings]:
        defects.append(_d("REPORT_INVALID", "notes.md", "the notes or sources.json are missing or do not list the accepted findings", "Write them from the accepted findings."))
    for f in findings:
        fid = str(f.get("id"))
        if (checks.get(fid) or {}).get("verdict") != "confirmed":
            defects.append(_d("REPORT_INVALID", f"findings/{fid}", f"finding {fid} was not confirmed by the checker", "Only confirmed findings may be packaged."))
        elif str(f.get("source_url")) not in notes:
            defects.append(_d("REPORT_INVALID", f"findings/{fid}", f"the notes do not give the source of finding {fid}", "List every finding with its source."))
    return _verdict(defects, deny=True)
