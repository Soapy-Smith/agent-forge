"""Offline stand-in "model" for the code_change pack. A demo/test double - NOT a language model.

It can fix exactly one thing: the documented bug of the bundled demo repository (the discount
percentage that is not clamped). For any other repository or task it returns an empty change, which
the gate rejects as NO_CHANGE: the stand-in never pretends. As a reviewer it objects to nothing.
Its only purpose is to show the runtime, the sandbox and the gates working without an API key.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

BUGGY = "    return round(price * (1 - percent / 100), 2)\n"
FIXED = "    percent = min(max(percent, 0), 100)\n    return round(price * (1 - percent / 100), 2)\n"


def _rules() -> Any:
    path = Path(__file__).resolve().parent / "evals/rules.py"
    name = f"_code_change_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def responder(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any] | str:
    task = next((t for t in (_rules().parse_task_block(str(m.get("content"))) for m in messages) if t), None)
    if task is None:
        return "mock response (no task block in the prompt)"
    if task.get("task") == "implement":
        for f in task.get("files") or []:
            if f.get("path") == "pricing/discount.py" and BUGGY in f.get("content", "") and FIXED not in f["content"]:
                return {"summary": "Clamp the discount percentage to 0..100 before applying it.",
                        "edits": [{"path": f["path"], "content": f["content"].replace(BUGGY, FIXED, 1)}], "deletions": []}
        return {"summary": "The offline stand-in only knows the demo repository's bug; it proposes no change here.",
                "edits": [], "deletions": []}
    if task.get("task") == "review_change":
        return {"findings": []}
    return f"mock response (unknown task {task.get('task')!r})"
