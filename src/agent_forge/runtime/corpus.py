"""Passage-level index over a read-only corpus of .md / .txt files.

Document-level keyword search hands a worker the top of each file: titles and introductions.
The answers are usually further down. This index cuts every document into passages (paragraphs,
merged or split at sentence boundaries so no sentence is ever cut), ranks them with BM25, and
gives each one a stable address: ``<path>#p<n>`` plus character offsets into the file.

Every passage's ``text`` is a verbatim slice of its file (``file_text[start:end]``), so a quote
copied from a passage can be checked character for character against the source.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TARGET_CHARS = 900  # a passage is about this long
MAX_CHARS = 1400  # and never longer than this unless one sentence is
MIN_WORDS = 6  # shorter fragments (stray headings, UI residue) are not evidence
MAX_FILE_BYTES = 5_000_000
SUFFIXES = (".md", ".txt")

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")
_SENT_END_RE = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[$]?[A-Z0-9])")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "may", "more", "most", "must", "no", "not", "of", "on", "or", "our", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would", "you", "your", "about", "after", "also", "any", "because", "before", "between", "both", "each", "few", "other", "over", "same", "should", "those", "through", "under", "until", "up", "very", "while"]
)


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _WORD_RE.findall(text.lower()):
        if len(tok) < 2 or tok in _STOP:
            continue
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def doc_hash(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


@dataclass
class Passage:
    passage_id: str  # "<relative path>#p<n>", n counted from 1 within the document
    path: str  # corpus-relative posix path
    title: str
    heading: str  # nearest heading above the passage ("" if none)
    start: int  # character offsets into the file's text; text == file_text[start:end]
    end: int
    text: str
    doc_sha256: str
    index: int  # position within the document, from 0
    tokens: list[str] = field(default_factory=list, repr=False)

    def public(self, score: float | None = None) -> dict[str, Any]:
        out = {
            "passage_id": self.passage_id, "path": f"corpus:{self.path}", "title": self.title,
            "heading": self.heading, "start": self.start, "end": self.end, "text": self.text,
            "doc_sha256": self.doc_sha256,
        }
        if score is not None:
            out["score"] = round(score, 4)
        return out


def _title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip().lstrip("#").strip()[:120] or fallback
    return fallback


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of every blank-line-separated block, without surrounding whitespace."""
    spans: list[tuple[int, int]] = []
    pos, block_start, block_end = 0, None, 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped:
            if block_start is None:
                block_start = pos + (len(line) - len(line.lstrip()))
            block_end = pos + len(line.rstrip())
        elif block_start is not None:
            spans.append((block_start, block_end))
            block_start = None
        pos += len(line)
    if block_start is not None:
        spans.append((block_start, block_end))
    return spans


def _split_long(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Cut one long block into pieces of about TARGET_CHARS, only ever between sentences."""
    bounds = [start + m.end() for m in _SENT_END_RE.finditer(text[start:end])] + [end]
    pieces: list[tuple[int, int]] = []
    a = start
    for i, cut in enumerate(bounds):
        nxt = bounds[i + 1] if i + 1 < len(bounds) else None
        if nxt is None or nxt - a > TARGET_CHARS:  # taking one more sentence would overshoot: cut here
            piece_end = a + len(text[a:cut].rstrip())
            if piece_end > a:
                pieces.append((a, piece_end))
            a = cut
    return pieces


def split_passages(text: str, rel: str, sha: str) -> list[Passage]:
    title = _title(text, Path(rel).stem)
    raw: list[tuple[int, int, str]] = []  # start, end, heading
    heading = ""
    for start, end in _paragraph_spans(text):
        block = text[start:end]
        m = _HEADING_RE.match(block) if "\n" not in block else None
        if m:
            heading = m.group(1)[:120]
            continue
        if end - start > MAX_CHARS:
            raw.extend((s, e, heading) for s, e in _split_long(text, start, end))
        else:
            raw.append((start, end, heading))

    merged: list[tuple[int, int, str]] = []
    for start, end, head in raw:  # glue short neighbours under the same heading into one passage
        if merged and merged[-1][2] == head and end - merged[-1][0] <= TARGET_CHARS:
            merged[-1] = (merged[-1][0], end, head)
        else:
            merged.append((start, end, head))

    passages = []
    for start, end, head in merged:
        body = text[start:end]
        toks = tokenize(body)
        if len(body.split()) < MIN_WORDS or not toks:
            continue
        n = len(passages)
        passages.append(Passage(
            passage_id=f"{rel}#p{n + 1}", path=rel, title=title, heading=head, start=start, end=end, text=body,
            doc_sha256=sha, index=n, tokens=toks + tokenize(head),
        ))
    return passages


class CorpusIndex:
    """BM25 over the passages of every document under `root`. Rebuilt when any file changes."""

    def __init__(self, root: Path, *, skip_readme: bool = True):
        self.root = Path(root).resolve()
        self.skip_readme = skip_readme
        self._lock = threading.Lock()
        self._stamp: tuple[Any, ...] | None = None
        self.passages: list[Passage] = []
        self.documents: dict[str, dict[str, Any]] = {}
        self._texts: dict[str, str] = {}
        self._df: dict[str, int] = {}
        self._avg_len = 1.0

    def _files(self) -> list[Path]:
        out = []
        for path in sorted(p for p in self.root.rglob("*") if p.suffix.lower() in SUFFIXES):
            real = path.resolve()
            if not real.is_file() or not real.is_relative_to(self.root) or real.stat().st_size > MAX_FILE_BYTES:
                continue  # a symlink leading out of the corpus is not part of the corpus
            if self.skip_readme and path.stem.lower() == "readme":
                continue
            out.append(path)
        return out

    def refresh(self) -> CorpusIndex:
        files = self._files() if self.root.is_dir() else []
        stamp = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
        with self._lock:
            if stamp == self._stamp:
                return self
            passages: list[Passage] = []
            documents: dict[str, dict[str, Any]] = {}
            texts: dict[str, str] = {}
            for path in files:
                data = path.read_bytes()
                text = data.decode("utf-8", errors="replace")
                rel = path.relative_to(self.root).as_posix()
                found = split_passages(text, rel, doc_hash(data))
                passages.extend(found)
                texts[rel] = text
                headings = list(dict.fromkeys(p.heading for p in found if p.heading))
                documents[rel] = {
                    "path": f"corpus:{rel}", "title": _title(text, path.stem), "passages": len(found),
                    "chars": len(text), "headings": headings[:30], "doc_sha256": doc_hash(data),
                }
            df: dict[str, int] = {}
            for p in passages:
                for tok in set(p.tokens):
                    df[tok] = df.get(tok, 0) + 1
            self.passages, self.documents, self._texts, self._df = passages, documents, texts, df
            self._avg_len = (sum(len(p.tokens) for p in passages) / len(passages)) if passages else 1.0
            self._stamp = stamp
        return self

    # ---- queries ----------------------------------------------------------- #

    def search(self, query: str, *, limit: int = 8, max_per_document: int = 3) -> list[tuple[Passage, float]]:
        self.refresh()
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or not self.passages:
            return []
        n, k1, b = len(self.passages), 1.4, 0.7
        idf = {t: math.log(1 + (n - self._df.get(t, 0) + 0.5) / (self._df.get(t, 0) + 0.5)) for t in terms}
        scored: list[tuple[float, int, Passage]] = []
        for i, p in enumerate(self.passages):
            score, matched = 0.0, 0
            length = len(p.tokens) or 1
            for t in terms:
                tf = p.tokens.count(t)
                if tf:
                    matched += 1
                    score += idf[t] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / self._avg_len))
            if matched:
                scored.append((score * (1 + 0.15 * (matched - 1)), i, p))  # reward covering more of the query
        scored.sort(key=lambda s: (-s[0], s[1]))
        out: list[tuple[Passage, float]] = []
        per_doc: dict[str, int] = {}
        for score, _, p in scored:
            if per_doc.get(p.path, 0) >= max_per_document:
                continue
            per_doc[p.path] = per_doc.get(p.path, 0) + 1
            out.append((p, score))
            if len(out) >= limit:
                break
        return out

    def get(self, passage_id: str) -> Passage | None:
        self.refresh()
        return next((p for p in self.passages if p.passage_id == passage_id), None)

    def read(self, rel: str, start: int, end: int) -> dict[str, Any]:
        """A verbatim slice of a document, widened outward to whole sentences."""
        self.refresh()
        text = self._texts.get(rel)
        if text is None:
            raise KeyError(rel)
        start, end = max(0, start), min(len(text), end)
        if end <= start:
            raise ValueError("empty range")
        bounds = [0] + [m.end() for m in _SENT_END_RE.finditer(text)] + [len(text)]
        lo = max(bd for bd in bounds if bd <= start)
        hi = min(bd for bd in bounds if bd >= end)
        body = text[lo:hi].strip()
        lo = lo + (len(text[lo:hi]) - len(text[lo:hi].lstrip()))
        return {"path": f"corpus:{rel}", "start": lo, "end": lo + len(body), "text": body,
                "doc_sha256": self.documents[rel]["doc_sha256"]}

    def outline(self) -> dict[str, Any]:
        self.refresh()
        return {"documents": list(self.documents.values()), "passages_total": len(self.passages)}
