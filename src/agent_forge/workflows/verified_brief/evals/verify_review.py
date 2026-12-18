"""PreStop gate for the fidelity review node: a reviewer's verdicts are checked like any other output.

A model reviewer is useful only if it can neither invent problems nor skip its job. This gate
makes both checkable. It recomputes, from the upstream packets the runtime pinned, which claims
were shortened, and then requires:

* one verdict for every shortened claim and none for anything else
  (REVIEW_INCOMPLETE, REVIEW_UNKNOWN_CLAIM, REVIEW_DUPLICATE);
* for every ``distorts`` verdict, ``dropped`` is text of the quote that the claim really leaves
  out (FINDING_NOT_GROUNDED): a reviewer cannot send work back over words that are not there;
* a claim that drops a known qualifying word of its quote (``rules.QUALIFIERS``) is not marked
  ``faithful`` (REVIEW_MISSED_QUALIFIER): the deterministic floor under the model's judgement;
* the findings of the report are exactly the ``distorts`` verdicts (FINDINGS_MISMATCH), and the
  report on disk is the report returned (ARTIFACT_MISMATCH).

What it cannot check: whether a ``faithful`` verdict on a claim that drops no listed word is
right. That judgement is the reviewer's, and the approval package shows the pairs to a human.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from agent_forge.runtime.types import Decision, Defect, GateVerdict, HookContext

GATE_NAME = "verify_review"
BRANCHES = ("discover", "challenge")

DEFECT_CODES = {
    "SCHEMA_INVALID": "the review output is not an object with verdicts and findings",
    "REVIEW_INCOMPLETE": "a shortened claim has no verdict",
    "REVIEW_UNKNOWN_CLAIM": "a verdict names a claim that is not a shortened claim of the reviewed packets",
    "REVIEW_DUPLICATE": "a claim has more than one verdict",
    "FINDING_NOT_GROUNDED": "the words a 'distorts' verdict names are not in the quote, or are still in the claim",
    "REVIEW_MISSED_QUALIFIER": "a claim that leaves out a qualifying word of its quote was marked faithful",
    "FINDINGS_MISMATCH": "the findings are not exactly the 'distorts' verdicts",
    "ARTIFACT_MISMATCH": "the review file on disk differs from the review the worker returned",
}


def _load(rel: str) -> Any:
    path = (Path(__file__).resolve().parent / rel).resolve()
    name = f"_verified_brief_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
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


def check(output: Any, upstream: dict[str, Any], rules: Any) -> list[Defect]:
    if not isinstance(output, dict) or not isinstance(output.get("verdicts"), list) \
            or not isinstance(output.get("findings"), list):
        return [_d("SCHEMA_INVALID", "output", "the review must be an object with 'verdicts' and 'findings' lists",
                   "Return one verdict per item of `pairs`.")]
    shortened: dict[tuple[str, str], dict[str, Any]] = {}
    for node in BRANCHES:
        packet = upstream.get(node) if isinstance(upstream.get(node), dict) else {}
        for c in packet.get("claims") or []:
            if isinstance(c, dict) and rules.is_shortened(c.get("text"), c.get("quote")):
                shortened[(node, str(c.get("id")))] = c

    defects: list[Defect] = []
    seen: set[tuple[str, str]] = set()
    distorts: set[tuple[str, str]] = set()
    for i, v in enumerate(output["verdicts"]):
        if not isinstance(v, dict):
            defects.append(_d("SCHEMA_INVALID", f"verdicts/{i}", "a verdict must be an object", "Return an object."))
            continue
        key = (str(v.get("node")), str(v.get("claim_id")))
        where = f"verdicts/{key[0]}/{key[1]}"
        claim = shortened.get(key)
        if claim is None:
            defects.append(_d("REVIEW_UNKNOWN_CLAIM", where, f"{key[0]} claim {key[1]} is not one of the claims to review",
                              "Return verdicts only for the items of `pairs`; delete this one."))
            continue
        if key in seen:
            defects.append(_d("REVIEW_DUPLICATE", where, f"{key[0]} claim {key[1]} has more than one verdict",
                              "Return exactly one verdict per item."))
            continue
        seen.add(key)
        text, quote = claim.get("text"), claim.get("quote")
        missed = rules.dropped_qualifiers(text, quote)
        if v.get("verdict") == "distorts":
            distorts.add(key)
            dropped = rules.fold(v.get("dropped"))
            if not dropped or dropped not in rules.fold(quote) or dropped in rules.fold(text):
                hint = f' For example "{missed[0]}".' if missed else " If nothing was left out that matters, the verdict is faithful."
                defects.append(_d(
                    "FINDING_NOT_GROUNDED", where,
                    f"'dropped' (\"{str(v.get('dropped') or '')[:80]}\") must be words of the quote that the claim leaves out; "
                    "it is empty, not in the quote, or still present in the claim",
                    "Copy the left-out words character-for-character from the quote, as one contiguous span." + hint))
        elif missed:
            defects.append(_d(
                "REVIEW_MISSED_QUALIFIER", where,
                f"the claim leaves out the qualifying word(s) {', '.join(repr(m) for m in missed[:5])} of its quote, "
                "but the verdict is 'faithful'",
                f"Set the verdict to 'distorts' and name the left-out words in 'dropped' (for example \"{missed[0]}\")."))
    for key in shortened.keys() - seen:
        defects.append(_d("REVIEW_INCOMPLETE", f"verdicts/{key[0]}/{key[1]}",
                          f"{key[0]} claim {key[1]} was shortened but has no verdict",
                          f"Add a verdict for node '{key[0]}', claim_id '{key[1]}'."))
    found = {(str(f.get("target_node")), str(f.get("location") or "").removeprefix("claims/"))
             for f in output["findings"] if isinstance(f, dict)}
    if found != distorts:
        defects.append(_d("FINDINGS_MISMATCH", "findings",
                          "the findings must be exactly the claims with a 'distorts' verdict",
                          "Build the findings from the verdicts; do not add or remove any."))
    return defects


def gate(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    rules = _load("rules.py")
    upstream = ctx.extra.get("upstream") if isinstance(ctx.extra.get("upstream"), dict) else {}
    defects = check(ctx.output, upstream, rules)
    rel = next(iter(ctx.artifacts.values()), None)
    if rel and ctx.workspace and not defects:
        try:
            on_disk = json.loads((Path(ctx.workspace) / rel).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            on_disk = None
        if on_disk != ctx.output:
            defects.append(_d("ARTIFACT_MISMATCH", str(rel), f"'{rel}' on disk differs from the review that was returned",
                              f"Write exactly the returned review to '{rel}'."))
    if not defects:
        reviewed = len(ctx.output.get("verdicts") or []) if isinstance(ctx.output, dict) else 0
        return GateVerdict(decision=Decision.ALLOW, gate=GATE_NAME, metadata={"reviewed": reviewed})
    codes = ", ".join(sorted({d.code for d in defects}))
    return GateVerdict(decision=Decision.REPAIR, gate=GATE_NAME,
                       reason=f"fidelity review: {len(defects)} defect(s): {codes}", defects=defects)
