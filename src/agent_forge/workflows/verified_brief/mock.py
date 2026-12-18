"""Offline stand-in "model" for the verified_brief pack. A demo/test double - NOT a language model.

``responder(model, messages, params)`` is what the engine plugs into ``MockProvider`` when the
active models profile is ``mock`` (the default), so the pack runs end to end with no API key.

What it does: it parses the task block the workers put in every prompt (``rules.parse_task_block``)
and builds a schema-valid reply *extractively* with the pack's own deterministic rules
(``evals/rules.py``, the same file the gate uses):

* a sentence is relevant if it shares enough non-name words with the question;
* ``discover`` returns the most relevant sentences as claims, each quoted whole and verbatim;
* ``challenge`` returns relevant sentences that give a different figure for the same quantity
  than a sentence from another file, then relevant sentences that carry a qualifying cue word
  (restated, risk, excludes, unaudited, ...);
* ``review_fidelity`` marks a shortened claim ``distorts`` exactly when it drops a word of the pack's
  qualifier list (it cannot judge meaning);
* ``synthesize`` returns a title made of the question and the ids of all verified claims;
* when nothing is relevant it returns no claims and says so in ``gaps`` - it never fills a gap;
* on a retry it rebuilds from the sources; if the previous attempt had a claim that a defect
  names and that cannot be re-grounded, it records in ``gaps`` that a claim was removed.

What it is not: it does not understand language, paraphrase, weigh evidence or reason. Its
output shows that the runtime, the gates and the contract work; it says nothing about the
quality a real model would reach. Because it is always well-behaved, it cannot show that the
gate stops a badly behaved model: the regression suite wraps it with hostile responders for
that, and ``tests/unit/test_verify_claims.py`` attacks the gate directly.

Pure standard library, deterministic, no I/O except loading ``evals/rules.py``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

_REPAIRABLE = {"QUOTE_NOT_IN_SOURCE", "QUOTE_MISSING", "QUOTE_TOO_SHORT", "QUOTE_NOT_WHOLE_SENTENCE", "CITATION_MISSING",
               "SOURCE_UNKNOWN", "CLAIM_EXCEEDS_QUOTE"}
REMOVED_NOTE = "A drafted claim could not be verified against the sources and was removed."


def _load(rel: str) -> Any:
    """Load a pack file as a module named after its content (an edited file is never served stale)."""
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


def _claim(n: int, cand: dict[str, Any], stance: str) -> dict[str, Any]:
    confidence = round(min(0.9, 0.5 + 0.4 * cand["score"] / max(1, cand["terms"])), 2)
    return {"id": f"C{n}", "text": cand["sentence"], "source_ids": [cand["source_id"]], "quote": cand["sentence"],
            "stance": stance, "confidence": confidence}


def _removed_claims(task: dict[str, Any], kept_quotes: set[str]) -> list[str]:
    """One neutral note if the previous attempt made a claim that a defect names and that is not kept."""
    previous = task.get("previous_output")
    if not isinstance(previous, dict):
        return []
    by_id = {str(c.get("id")): c for c in previous.get("claims") or [] if isinstance(c, dict)}
    for defect in task.get("defects") or []:
        if not isinstance(defect, dict) or defect.get("code") not in _REPAIRABLE:
            continue
        m = re.match(r"claims/([^/]+)", str(defect.get("location") or ""))
        claim = by_id.get(m.group(1)) if m else None
        if claim and " ".join(str(claim.get("quote") or "").split()) not in kept_quotes:
            return [REMOVED_NOTE]
    return []


def build_packet(task: dict[str, Any]) -> dict[str, Any]:
    rules = _load("evals/rules.py")
    branch = str(task.get("task"))
    question = str(task.get("question") or "")
    limit = max(1, int(task.get("max_claims") or 6))
    sources = [s for s in task.get("sources") or [] if isinstance(s, dict)]
    found = rules.relevant_sentences(question, sources)
    _, names = rules.question_terms(question)
    shown = re.sub(r"[<>`|\[\]#*_]", " ", question)

    if branch == "challenge":
        in_conflict = {i for pair in rules.conflict_pairs(found, names) for i in pair}
        first = [c for c in found if c["order"] in in_conflict]
        rest = sorted((c for c in found if c["cue"] and c["order"] not in in_conflict),
                      key=lambda c: (-c["score"], c["order"]))
        chosen = (first + rest)[: max(limit, len(first))]  # never split a conflicting pair
        stance = "contradicts"
        empty_gap = f"No counter-evidence bearing on the question was found in the retrieved sources: {shown}"
    else:
        chosen = sorted(found, key=lambda c: (-c["score"], c["order"]))[:limit]
        stance = "supports"
        empty_gap = f"The retrieved sources contain no statement that addresses the question: {shown}"

    claims = [_claim(n, cand, stance) for n, cand in enumerate(chosen, 1)]
    gaps = [] if claims else [empty_gap]
    gaps += _removed_claims(task, {c["quote"] for c in claims})
    return {"question": question, "branch": branch, "claims": claims, "sources": [], "gaps": gaps}


def build_plan(task: dict[str, Any]) -> dict[str, Any]:
    question = re.sub(r"[<>`|\[\]#*_]", " ", str(task.get("question") or ""))
    claims = [c for c in task.get("claims") or [] if isinstance(c, dict)]
    return {"title": f"Verified brief: {' '.join(question.split())}", "claim_ids": [str(c.get("id")) for c in claims]}


def parse_task(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The task block of the first message that carries an intact one, or None."""
    rules = _load("evals/rules.py")
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            task = rules.parse_task_block(content)
            if task is not None:
                return task
    return None


def responder(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any] | str:
    task = parse_task(messages)
    if task is None:
        return "mock response (no task block in the prompt)"
    kind = task.get("task")
    if kind == "plan_search":
        # the stand-in proposes one keyword query built from the question's content words
        rules = _load("evals/rules.py")
        words = list(dict.fromkeys(rules.content_words(str(task.get("question") or ""))))
        return {"queries": [" ".join(words)] if words else []}
    if kind == "review_fidelity":
        # the stand-in knows no language: it flags a claim exactly when it drops a listed qualifying word
        rules = _load("evals/rules.py")
        verdicts = []
        for pair in task.get("pairs") or []:
            missed = rules.dropped_qualifiers(pair.get("claim"), pair.get("quote"))
            verdicts.append({"node": pair.get("node"), "claim_id": pair.get("claim_id"),
                             "verdict": "distorts" if missed else "faithful", "dropped": missed[0] if missed else "",
                             "reason": "a qualifying word of the quote is missing" if missed else "nothing limiting was left out"})
        return {"verdicts": verdicts}
    if kind in ("discover", "challenge"):
        return build_packet(task)
    if kind == "synthesize":
        return build_plan(task)
    return f"mock response (unknown task {kind!r})"
