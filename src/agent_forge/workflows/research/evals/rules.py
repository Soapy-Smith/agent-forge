"""Rules of the research pack: what a usable finding is. Shared by the workers, the gates and the mock."""
from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

OPEN, CLOSE = "<<<TASK_JSON", "TASK_JSON>>>"
MAX_QUESTIONS = 12
MAX_EXCERPT_WORDS = 14      # a few words to find the place on the page, never a passage
MAX_STATEMENT_WORDS = 60
MIN_SEEN_WORDS = 6
VERDICTS = ("confirmed", "not_supported", "contradicted", "unreachable")
STAND_IN_HOSTS = ("example.org", "example.com", "example.net")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")
_NUM = re.compile(r"(?<![A-Za-z\d.,])\d[\d,]*(?:\.\d+)?")  # a figure, not the digit of an id such as Q1
_PUBLISHED = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")


def fold(text: Any) -> str:
    return " ".join(str(text or "").casefold().split())


def word_count(text: Any) -> int:
    return len(re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", str(text or "")))


def numbers(text: Any) -> list[str]:
    return [n.replace(",", "").rstrip(".") for n in _NUM.findall(str(text or ""))]


def questions(raw: Any) -> list[dict[str, str]]:
    """The run's questions with the ids findings refer to: Q1, Q2, ..."""
    return [{"id": f"Q{i}", "text": " ".join(str(q).split())} for i, q in enumerate(raw or [], 1)] if isinstance(raw, list) else []


def question_problems(raw: Any) -> list[str]:
    if not isinstance(raw, list) or not raw:
        return ["`questions` must be a non-empty list of strings"]
    out = []
    if len(raw) > MAX_QUESTIONS:
        out.append(f"at most {MAX_QUESTIONS} questions per run")
    for i, q in enumerate(raw, 1):
        if not isinstance(q, str) or word_count(q) < 3:
            out.append(f"question {i} is not a usable question")
    return out


def host(url: Any) -> str:
    """The site a URL points at, or '' when it is not a usable public web address."""
    try:
        parts = urlsplit(str(url or "").strip())
    except ValueError:
        return ""
    name = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or "." not in name or name.endswith(".") or parts.username or parts.password:
        return ""
    if name in ("localhost",) or re.fullmatch(r"[\d.]+", name) or name.endswith((".local", ".internal", ".test", ".invalid")):
        return ""
    return name.removeprefix("www.")


def site(url: Any) -> str:
    """Last two labels of the host: a rough 'same publisher' key (news.example.com and example.com count once)."""
    name = host(url)
    return ".".join(name.split(".")[-2:]) if name else ""


def parse_day(text: Any) -> date | None:
    try:
        return datetime.strptime(str(text or ""), "%Y-%m-%d").date()
    except ValueError:
        return None


def today() -> date:
    return datetime.now(UTC).date()


def finding_problems(f: dict[str, Any], known_questions: set[str]) -> list[tuple[str, str, str]]:
    """(code, message, fix) for one finding."""
    out: list[tuple[str, str, str]] = []
    if str(f.get("question_id")) not in known_questions:
        out.append(("UNKNOWN_QUESTION", f"question_id '{f.get('question_id')}' is not a question of this run", "Use one of the given question ids."))
    statement = str(f.get("statement") or "")
    if word_count(statement) < 4:
        out.append(("STATEMENT_INVALID", "the statement is empty or too short to be a finding", "State in one or two sentences what the source establishes."))
    elif word_count(statement) > MAX_STATEMENT_WORDS:
        out.append(("STATEMENT_INVALID", f"the statement has more than {MAX_STATEMENT_WORDS} words", "Say it shorter, in your own words; split it if it holds two findings."))
    if not host(f.get("source_url")):
        out.append(("URL_INVALID", f"'{str(f.get('source_url'))[:120]}' is not a public web address (http or https, a real site name, no login in it)",
                    "Give the address of the page you read."))
    if not str(f.get("source_title") or "").strip() or not str(f.get("publisher") or "").strip():
        out.append(("SOURCE_INCOMPLETE", "the finding needs the page's title and who publishes it", "Add `source_title` and `publisher`."))
    published = str(f.get("published") or "")
    if published and not _PUBLISHED.match(published):
        out.append(("DATE_INVALID", f"`published` is '{published}'; write YYYY, YYYY-MM or YYYY-MM-DD, or leave it empty if the page gives no date",
                    "Correct the date or leave it empty."))
    read = parse_day(f.get("retrieved"))
    if read is None or read > today() + timedelta(days=1):
        out.append(("DATE_INVALID", "`retrieved` must be the day you read the page, as YYYY-MM-DD, and not in the future", "Give the day you opened the page."))
    excerpt = str(f.get("excerpt") or "")
    if word_count(excerpt) < 2:
        out.append(("EXCERPT_MISSING", "the finding needs a few words copied from the page, so that a reader can find the place", "Copy a short phrase from the page."))
    elif word_count(excerpt) > MAX_EXCERPT_WORDS:
        out.append(("EXCERPT_TOO_LONG", f"the quote has {word_count(excerpt)} words; at most {MAX_EXCERPT_WORDS} may be copied from a page",
                    "Keep only the few words that carry the fact; put the rest in your own words in the statement."))
    else:
        have = set(numbers(excerpt)) | set(numbers(published[:4]))
        missing = [n for n in numbers(statement) if n not in have]
        if missing:
            out.append(("FIGURE_NOT_IN_EXCERPT", f"the statement gives {', '.join(missing[:4])}, which the quoted words do not contain",
                        "Quote the words that contain each figure, or make one finding per figure; drop a figure the page does not give."))
    return out


def same_finding(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return fold(a.get("statement")) == fold(b.get("statement")) and str(a.get("source_url") or "").strip() == str(b.get("source_url") or "").strip()


def stand_in(findings: list[dict[str, Any]]) -> bool:
    """True when sources are the reserved example domains the offline stand-in uses: not research."""
    return any(site(f.get("source_url")) in STAND_IN_HOSTS for f in findings or [])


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
