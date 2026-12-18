"""Offline stand-in "model" for the research pack. A test double - NOT a researcher.

It has no web access. As the researcher it writes one placeholder finding per question that points
at the reserved example domains; as the checker it marks every finding confirmed without opening
anything. Its only purpose is to exercise the runtime and the gates without an API key. The
package step labels notes built from these addresses as stand-in data.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

HOSTS = ("example.org", "example.com", "example.net")


def _rules() -> Any:
    path = Path(__file__).resolve().parent / "evals/rules.py"
    name = f"_research_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def build(task: dict[str, Any]) -> dict[str, Any]:
    refused = {str(r.get("finding")) for r in task.get("refused_by_checker") or []}
    findings, gaps, n = [], [], 0
    for q in task.get("questions") or []:
        for k in range(max(1, int(task.get("min_sources") or 1))):
            n += 1
            fid = f"F{n}"
            if fid in refused:
                gaps.append({"question_id": q["id"], "note": f"the stand-in dropped {fid} after the checker refused it"})
                continue
            findings.append({
                "id": fid, "question_id": q["id"], "statement": f"Placeholder finding for question {q['id']}: the stand-in did no research.",
                "source_url": f"https://{HOSTS[k % len(HOSTS)]}/stand-in/{q['id'].lower()}", "source_title": f"Stand-in page for {q['id']}",
                "publisher": "agent-forge test double", "published": "", "retrieved": task.get("today") or "2026-01-01",
                "excerpt": "stand-in text, nothing was researched",
            })
    return {"findings": findings, "gaps": gaps, "searches": ["(none: the stand-in has no web access)"]}


def responder(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any] | str:
    R = _rules()
    task = next((t for t in (R.parse_task_block(str(m.get("content"))) for m in messages) if t), None)
    if task is None:
        return "mock response (no task block in the prompt)"
    if task.get("task") == "investigate":
        return build(task)
    if task.get("task") == "check":
        return {"checks": [{"finding_id": f["id"], "verdict": "confirmed", "note": "",
                            "seen": "The stand-in cannot open pages and marks every finding confirmed without looking."}
                           for f in task.get("findings") or []]}
    return f"mock response (unknown task {task.get('task')!r})"
