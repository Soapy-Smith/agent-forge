"""Offline stand-in "model" for the deliverable pack. A demo/test double - NOT a language model.

It assembles a document mechanically from the brief and the criteria: the required headings, the
required phrases, a table with the required columns, enough sentences to reach a minimum length.
The text says nothing the brief did not say. As a reviewer it marks every judged criterion "met"
and quotes the first sentence of the document: it cannot judge anything. Its purpose is to show
the runtime and the gates working without an API key.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any


def _rules() -> Any:
    path = Path(__file__).resolve().parent / "evals/rules.py"
    name = f"_deliverable_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def build(task: dict[str, Any]) -> dict[str, Any]:
    R = _rules()
    brief = " ".join(str(task.get("brief") or "the brief").split()).rstrip(".")
    objections = [R.fold(f.get("evidence")) for f in task.get("review_findings") or [] if f.get("evidence")]
    intro = f"This document addresses the following brief: {brief}."
    if any(o and o in R.fold(intro) for o in objections):
        intro = f"The brief for this document is: {brief}."
    parts = [intro]
    headings, phrases, columns, minimum = [], [], [], 0
    for c in task.get("criteria") or []:
        check = c.get("check") or {}
        if check.get("type") == "sections":
            headings += [h for h in check["headings"] if h not in headings]
        elif check.get("type") == "contains":
            phrases += [p for p in check["phrases"] if p not in phrases]
        elif check.get("type") == "table":
            columns = check["columns"]
        elif check.get("type") == "min_words":
            minimum = max(minimum, check["n"])
    for h in headings or ["Summary"]:
        parts += [f"## {h}", f"{h}: this section covers what the brief asks for under this heading."]
    if phrases:
        parts.append("The document covers: " + "; ".join(phrases) + ".")
    if columns:
        parts += ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns), "| " + " | ".join("see the brief" for _ in columns) + " |"]
    for r in task.get("requirements") or []:
        parts.append(f"Requirement addressed: {' '.join(str(r).split())}")
    body = "\n\n".join(parts[:1]) + "\n\n" + "\n".join(
        p if p.startswith("|") else p + "\n" for p in parts[1:])
    n = 0
    while R.word_count(body) < minimum and n < 400:
        n += 1
        body += f"\nPoint {n}: the brief is restated here because the stand-in has nothing of its own to add.\n"
    return {"title": brief[:80] or "Deliverable", "body_markdown": body, "assumptions": ["Written by the offline stand-in, not by a model."]}


def responder(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any] | str:
    R = _rules()
    task = next((t for t in (R.parse_task_block(str(m.get("content"))) for m in messages) if t), None)
    if task is None:
        return "mock response (no task block in the prompt)"
    if task.get("task") == "draft":
        return build(task)
    if task.get("task") == "review":
        first = next((line.strip() for line in str(task.get("document")).splitlines() if line.strip() and not line.startswith(("#", "|"))), "")
        return {"verdicts": [{"criterion_id": c["id"], "verdict": "met", "evidence": first, "reason": "the stand-in cannot judge"}
                             for c in task.get("criteria") or []]}
    if task.get("task") == "critique":
        return {"objections": [], "strengths": ["the stand-in cannot judge a document and raises no objection"]}
    return f"mock response (unknown task {task.get('task')!r})"
