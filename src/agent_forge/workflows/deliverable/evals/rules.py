"""Acceptance criteria for a written deliverable: what can be checked in code, and how.

A criterion is ``{id, text, check: {type, ...}}``. Every type except ``judged`` is decided here,
deterministically, from the markdown. ``judged`` criteria go to the clean-context reviewer.

    sections   {headings: [..]}    each is a markdown heading of the document
    contains   {phrases: [..]}     each phrase occurs (case-insensitive)
    absent     {phrases: [..]}     none of the phrases occurs
    min_words  {n}                 at least n words
    max_words  {n}                 at most n words
    table      {columns: [..]}     a markdown table whose header row has these columns
    judged     {}                  a reviewer decides, and must quote the passage that shows it
"""
from __future__ import annotations

import json
import re
from typing import Any

TYPES = ("sections", "contains", "absent", "min_words", "max_words", "table", "judged")
PLACEHOLDERS = re.compile(r"\b(TODO|TBD|FIXME|lorem ipsum)\b|\[(insert|placeholder|your )[^\]]*\]|<placeholder>", re.IGNORECASE)
MAX_CHARS = 120_000
CONTEXT_BUDGET = 40_000
MAX_SEATS = 3            # the workflow has three seat nodes; unused seats do nothing
MAX_PANEL_ROUNDS = 3
MAX_MUST_FIX = 3         # per seat and look: a critic has to choose what matters
WEIGHTS = ("must_fix", "consider")
OPEN, CLOSE = "<<<TASK_JSON", "TASK_JSON>>>"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")


def fold(text: Any) -> str:
    return " ".join(str(text or "").casefold().split())


def word_count(markdown: str) -> int:
    return len(re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", markdown or ""))


def headings(markdown: str) -> list[str]:
    return [fold(m.group(1).strip(" #")) for m in re.finditer(r"^#{1,6}\s+(.+?)\s*$", markdown or "", re.MULTILINE)]


def table_headers(markdown: str) -> list[list[str]]:
    lines = (markdown or "").splitlines()
    out = []
    for i in range(len(lines) - 1):
        if "|" in lines[i] and re.fullmatch(r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*", lines[i + 1]):
            out.append([fold(c) for c in lines[i].strip().strip("|").split("|")])
    return out


def criteria_problems(criteria: Any) -> list[str]:
    """Why the criteria themselves cannot be used (empty = usable)."""
    if not isinstance(criteria, list) or not criteria:
        return ["`criteria` must be a non-empty list: a deliverable without acceptance criteria cannot be checked"]
    out, seen = [], set()
    for i, c in enumerate(criteria):
        where = f"criteria[{i}]"
        if not isinstance(c, dict) or not _ID.match(str(c.get("id") or "")) or not str(c.get("text") or "").strip():
            out.append(f"{where}: needs an `id` (letters, digits, . _ -) and a `text`")
            continue
        if c["id"] in seen:
            out.append(f"{where}: duplicate id {c['id']}")
        seen.add(c["id"])
        check = c.get("check") or {}
        kind = check.get("type") if isinstance(check, dict) else None
        if kind not in TYPES:
            out.append(f"{where}: check.type must be one of {', '.join(TYPES)}")
        elif kind in ("sections", "contains", "absent", "table"):
            key = {"sections": "headings", "contains": "phrases", "absent": "phrases", "table": "columns"}[kind]
            items = check.get(key)
            if not isinstance(items, list) or not items or not all(isinstance(x, str) and x.strip() for x in items):
                out.append(f"{where}: a `{kind}` check needs a non-empty list `{key}`")
        elif kind in ("min_words", "max_words") and not (isinstance(check.get("n"), int) and check["n"] > 0):
            out.append(f"{where}: a `{kind}` check needs a positive integer `n`")
    return out


def evaluate(criterion: dict[str, Any], markdown: str) -> tuple[bool, str] | None:
    """(met, detail) for a deterministic criterion; None for a judged one."""
    check = criterion.get("check") or {}
    kind = check.get("type")
    text = fold(markdown)
    if kind == "sections":
        have = headings(markdown)
        missing = [h for h in check["headings"] if fold(h) not in have]
        return (not missing, "all headings present" if not missing else "missing heading(s): " + ", ".join(missing))
    if kind == "contains":
        missing = [p for p in check["phrases"] if fold(p) not in text]
        return (not missing, "all phrases present" if not missing else "missing: " + ", ".join(missing))
    if kind == "absent":
        found = [p for p in check["phrases"] if fold(p) in text]
        return (not found, "none present" if not found else "present: " + ", ".join(found))
    if kind == "min_words":
        n = word_count(markdown)
        return (n >= check["n"], f"{n} words (minimum {check['n']})")
    if kind == "max_words":
        n = word_count(markdown)
        return (n <= check["n"], f"{n} words (maximum {check['n']})")
    if kind == "table":
        want = [fold(c) for c in check["columns"]]
        ok = any(all(w in header for w in want) for header in table_headers(markdown))
        return (ok, "table found" if ok else "no table with the columns: " + ", ".join(check["columns"]))
    return None


def judged(criteria: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [c for c in criteria if (c.get("check") or {}).get("type") == "judged"]


def render(title: str, body: str) -> str:
    return f"# {title.strip()}\n\n{body.strip()}\n"


def task_block(payload: dict[str, Any]) -> str:
    return f"{OPEN}\n{json.dumps(payload, indent=1, ensure_ascii=False)}\n{CLOSE}"


def parse_task_block(content: str) -> dict[str, Any] | None:
    start, end = (content or "").find(OPEN + "\n"), (content or "").rfind("\n" + CLOSE)
    if start < 0 or end < start:
        return None
    try:
        task = json.loads(content[start + len(OPEN) + 1:end])
    except json.JSONDecodeError:
        return None
    return task if isinstance(task, dict) else None


def panel(inputs: dict[str, Any]) -> list[dict[str, str]]:
    """The round table's seats as given to the run: [{seat, lens}], at most MAX_SEATS."""
    raw = inputs.get("panel")
    return [{"seat": " ".join(str(x.get("seat") or "").split()), "lens": " ".join(str(x.get("lens") or "").split())}
            for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []


def panel_rounds(inputs: dict[str, Any]) -> int:
    """How many times the panel may send the document back (1..MAX_PANEL_ROUNDS, default 2)."""
    try:
        n = int(inputs.get("panel_rounds") or 2)
    except (TypeError, ValueError):
        n = 2
    return max(1, min(MAX_PANEL_ROUNDS, n))


def panel_problems(inputs: dict[str, Any]) -> list[str]:
    raw = inputs.get("panel")
    if raw in (None, []):
        return []
    if not isinstance(raw, list) or len(raw) > MAX_SEATS:
        return [f"`panel` must be a list of at most {MAX_SEATS} seats"]
    out, names = [], set()
    for i, x in enumerate(raw, 1):
        if not isinstance(x, dict) or not _ID.match(str(x.get("seat") or "")) or word_count(str(x.get("lens") or "")) < 3:
            out.append(f"seat {i} needs `seat` (a short name without spaces) and `lens` (what this critic looks for)")
        elif x["seat"] in names:
            out.append(f"seat name '{x['seat']}' is used twice")
        else:
            names.add(x["seat"])
    return out
