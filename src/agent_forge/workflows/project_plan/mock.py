"""Offline stand-in "planner". A demo/test double - NOT a language model.

It writes the most mechanical plan that passes the gate: one deliverable task per requirement in a
first milestone, and a closing summary task in a second milestone that builds on all of them. With
source documents it puts a brief on the goal in front. It understands nothing about the project.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any


def _rules() -> Any:
    path = Path(__file__).resolve().parent / "evals/rules.py"
    name = f"_project_plan_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def criteria(prefix: str, headings: list[str]) -> list[dict[str, Any]]:
    return [{"id": f"{prefix}a", "text": "Has the required sections", "check": {"type": "sections", "headings": headings}},
            {"id": f"{prefix}b", "text": "At most 900 words", "check": {"type": "max_words", "n": 900}},
            {"id": f"{prefix}c", "text": "Addresses the requirement so that a reader can act on it", "check": {"type": "judged"}}]


def build(task: dict[str, Any]) -> dict[str, Any]:
    reqs = [r for r in task.get("requirements") or [] if isinstance(r, dict)]
    goal = " ".join(str(task.get("goal") or "").split())
    tasks, first = [], []
    if task.get("has_sources") and reqs:
        tasks.append({"id": "T0", "title": "Establish the facts", "kind": "brief", "objective": "Answer the goal's question from the sources.",
                      "milestone": "M1", "after": [], "satisfies": [reqs[0]["id"]], "question": goal if goal.endswith("?") else f"What do the sources say about: {goal}?"})
        first = ["T0"]
    for i, r in enumerate(reqs, 1):
        tasks.append({"id": f"T{i}", "title": f"Deliver {r['id']}", "kind": "deliverable", "objective": f"Write the document that satisfies: {r['text']}",
                      "milestone": "M1", "after": list(first), "satisfies": [r["id"]], "criteria": criteria(f"T{i}", ["Summary", "Details"])})
    tasks.append({"id": f"T{len(reqs) + 1}", "title": "Project summary", "kind": "deliverable",
                  "objective": f"Summarise what was delivered for the goal: {goal}", "milestone": "M2",
                  "after": [f"T{i}" for i in range(1, len(reqs) + 1)], "satisfies": [r["id"] for r in reqs],
                  "criteria": criteria(f"T{len(reqs) + 1}", ["Summary", "What was delivered", "Open points"])})
    return {"summary": f"A mechanical plan for: {goal}. One document per requirement, then a summary.",
            "milestones": [{"id": "M1", "title": "Requirements delivered", "exit": "Every requirement has an accepted document."},
                           {"id": "M2", "title": "Wrap-up", "exit": "The summary is accepted and matches what was delivered."}],
            "tasks": tasks, "risks": [{"text": "This plan was written by the offline stand-in, which understands nothing about the project.",
                                       "mitigation": "Plan with a real model or in host mode."}],
            "out_of_scope": ["Anything not named in the requirements."]}


def responder(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any] | str:
    task = next((t for t in (_rules().parse_task_block(str(m.get("content"))) for m in messages) if t), None)
    if task is None or task.get("task") != "plan":
        return "mock response (no plan task in the prompt)"
    return build(task)
