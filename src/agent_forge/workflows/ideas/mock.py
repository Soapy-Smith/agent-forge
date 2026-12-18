"""Offline stand-in "model" for the ideas pack. A test double - it has no ideas.

As the R&D member it writes one mechanical placeholder per requirement; as the challenger it keeps
everything with a canned objection. Its only purpose is to exercise the runtime and the gates
without an API key. Its proposals say that they are placeholders.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

# (title, what would be done): mechanical placeholders that share no wording, so that they count as different ideas
ANGLES = (
    ("Pilot with one customer", "Offer the whole thing to a single customer for a month and watch where they get stuck."),
    ("Printed checklist", "Hand out a one-page paper checklist that walks a beginner through their first session."),
    ("Partner organisation", "Ask a local library to host an afternoon where visitors bring their own questions."),
    ("Weekly review", "Meet every Friday to look at what went wrong and choose one thing to repair."),
    ("Public demonstration", "Record a short video showing a mistake being caught, start to finish, unedited."),
    ("Interview series", "Phone ten people who gave up and ask each what made them stop."),
    ("Price experiment", "Show half of the visitors a higher price and compare how many buy."),
    ("Referral scheme", "Give existing users an invitation they can pass to a friend or relative."),
)


def _rules() -> Any:
    path = Path(__file__).resolve().parent / "evals/rules.py"
    name = f"_ideas_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def build(task: dict[str, Any]) -> dict[str, Any]:
    R = _rules()
    known = R.requirement_ids(task.get("requirements"))
    sent_back = {str(s.get("idea")) for s in task.get("sent_back_by_challenger") or []}
    ideas = []
    for n in range(min(int(task.get("max_ideas") or 5), max(1, len(known)), len(ANGLES))):
        iid = f"I{n + 1}"
        if iid in sent_back:
            continue  # the stand-in withdraws what the challenger sent back
        title, what = ANGLES[n]
        ideas.append({
            "id": iid, "title": title, "idea": what,
            "why": "The stand-in cannot reason about the goal; this line only fills the field.",
            "serves": known[n:n + 1], "widens_scope": not known,
            "different_from_plan": "It is a placeholder and matches nothing planned.",
            "closest_existing": "None looked for: the stand-in cannot search.",
            "first_test": "Do it once, on the smallest scale possible, and write down the outcome.",
            "success_looks_like": "The participant asks for it again.", "cost": "small",
            "risks": ["This is not a real idea."], "assumptions": ["Written by the offline stand-in, not by a model."],
        })
    return {"ideas": ideas, "nothing_new_because": "" if ideas else "The stand-in withdrew every placeholder after the challenger sent it back."}


def responder(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any] | str:
    R = _rules()
    task = next((t for t in (R.parse_task_block(str(m.get("content"))) for m in messages) if t), None)
    if task is None:
        return "mock response (no task block in the prompt)"
    if task.get("task") == "ideate":
        return build(task)
    if task.get("task") == "weigh":
        return {"weights": {"impact": 30, "evidence": 20, "feasibility": 20, "novelty": 15, "testability": 15},
                "reasons": {"impact": "A fixed default of the test double, which cannot read the goal.",
                            "evidence": "The test double always gives this criterion one fifth of the total.",
                            "feasibility": "Chosen mechanically by the stand-in and not derived from anything.",
                            "novelty": "The stand-in splits what is left between the last two criteria.",
                            "testability": "The remainder, so that the five numbers add up to one hundred."},
                "summary": "Fixed weights from the offline stand-in."}
    if task.get("task") == "challenge":
        return {"verdicts": [{"idea_id": i["id"], "verdict": "keep",
                              # canned scores that differ a little from idea to idea; the stand-in judges nothing
                              "scores": {"impact": 4, "evidence": 3, "feasibility": 4, "novelty": 4 if n % 2 == 0 else 3, "testability": 4},
                              "reasons": {k: "A canned score from the test double, not a judgement." for k in R.CRITERIA},
                              "strongest_objection": "A canned objection from the test double, which cannot weigh anything: nobody has shown demand.",
                              "what_would_change_my_mind": "Evidence of demand."} for n, i in enumerate(task.get("ideas") or [])]}
    return f"mock response (unknown task {task.get('task')!r})"
