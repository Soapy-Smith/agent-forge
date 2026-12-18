"""Rules of the ideas pack: what makes a proposal specific enough to be judged."""
from __future__ import annotations

import json
import re
from typing import Any

OPEN, CLOSE = "<<<TASK_JSON", "TASK_JSON>>>"
CONTEXT_BUDGET = 40_000
MAX_IDEAS = 8
COSTS = ("small", "medium", "large")
VERDICTS = ("keep", "revise", "drop")
SAME_IDEA = 0.6        # word overlap above which two ideas count as one
ALREADY_PLANNED = 0.6  # share of an idea's title words found in one planned item
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")
_REQ = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_.-]{0,15})\s*:")
_STOP = frozenset(["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "with", "will", "would", "we", "our", "not", "no", "can", "could", "should", "than", "then", "them", "they", "you", "your", "new", "more", "most", "one", "use", "using", "used", "make", "makes", "add", "adds"])


def fold(text: Any) -> str:
    return " ".join(str(text or "").casefold().split())


def word_count(text: Any) -> int:
    return len(re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", str(text or "")))


def keywords(text: Any) -> set[str]:
    """Content words of a text, crudely stemmed: enough to notice the same idea in other words' clothing."""
    out = set()
    for w in re.findall(r"[^\W\d_]{3,}", str(text or "").casefold()):
        if w in _STOP:
            continue
        for suffix in ("ing", "ies", "es", "ed", "s"):
            if len(w) > len(suffix) + 3 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
        out.add(w)
    return out


def overlap(a: Any, b: Any) -> float:
    """Jaccard overlap of content words."""
    x, y = keywords(a), keywords(b)
    return len(x & y) / len(x | y) if x and y else 0.0


def covered(a: Any, b: Any) -> float:
    """Share of a's content words that appear in b."""
    x, y = keywords(a), keywords(b)
    return len(x & y) / len(x) if x else 0.0


def requirement_ids(requirements: Any) -> list[str]:
    out = []
    for r in requirements or []:
        m = _REQ.match(str(r))
        if m:
            out.append(m.group(1))
    return out


def max_ideas(inputs: dict[str, Any]) -> int:
    try:
        n = int(inputs.get("max_ideas") or 5)
    except (TypeError, ValueError):
        n = 5
    return max(1, min(MAX_IDEAS, n))


def idea_text(idea: dict[str, Any]) -> str:
    return f"{idea.get('title') or ''}. {idea.get('idea') or ''}"


def idea_problems(idea: dict[str, Any], known: list[str]) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    short = [name for name, n in (("title", 2), ("idea", 10), ("why", 6), ("different_from_plan", 5)) if word_count(idea.get(name)) < n]
    if short or idea.get("cost") not in COSTS:
        out.append(("IDEA_INCOMPLETE", "missing or too thin: " + ", ".join(short + ([] if idea.get("cost") in COSTS else ["cost (small, medium or large)"])),
                    "Say what the idea is, why it would help, how it differs from what is planned, and roughly what it costs."))
    serves = [str(s) for s in idea.get("serves") or []]
    unknown = [s for s in serves if s not in known]
    if unknown or (not serves and not idea.get("widens_scope")):
        out.append(("NOT_TRACED", f"unknown requirement(s): {', '.join(unknown)}" if unknown else "it names no requirement and does not say that it widens the project",
                    "List the requirement ids it serves, or set `widens_scope` to true if it goes beyond them."))
    if word_count(idea.get("closest_existing")) < 3:
        out.append(("PRIOR_ART_MISSING", "it does not name the closest thing that already exists",
                    "Name the nearest existing product, practice or earlier attempt and how this differs; if you looked and found none, say where you looked."))
    if word_count(idea.get("first_test")) < 6 or word_count(idea.get("success_looks_like")) < 4:
        out.append(("UNTESTABLE", "it needs a cheap first test and what result would count as success",
                    "Describe the smallest experiment that could show the idea is wrong, and the result that would count as success."))
    return out


def same_idea(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return fold(a.get("title")) == fold(b.get("title")) or overlap(idea_text(a), idea_text(b)) >= SAME_IDEA


def planned_match(idea: dict[str, Any], existing: list[Any]) -> str | None:
    """The planned item this idea repeats, if any."""
    for item in existing or []:
        if fold(idea.get("title")) and fold(idea.get("title")) == fold(item):
            return str(item)
        if covered(idea.get("title"), item) >= ALREADY_PLANNED and overlap(idea_text(idea), item) >= 0.35:
            return str(item)
    return None


def unchanged(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return all(fold(a.get(k)) == fold(b.get(k)) for k in ("title", "idea", "why", "first_test"))


def task_block(payload: dict[str, Any]) -> str:
    return f"{OPEN}\n{json.dumps(payload, indent=1, ensure_ascii=False)}\n{CLOSE}"


def parse_task_block(content: str) -> dict[str, Any] | None:
    start, end = content.rfind(OPEN), content.rfind(CLOSE)
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(content[start + len(OPEN):end])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def valid_id(text: Any) -> bool:
    return bool(_ID.match(str(text or "")))
