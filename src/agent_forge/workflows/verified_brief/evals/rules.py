"""rules - the deterministic text rules of the verified_brief pack. One copy, three users.

The gate (``verify_claims.py``), the workers (``workers/common.py``) and the offline stand-in
model (``mock.py``) all load this file, so "what is a sentence", "do these two sentences
conflict", "how are the two evidence packets merged" and "what does the brief look like" have
exactly one definition. It lives under ``evals/`` and is therefore part of the immutable
manifest of a run.

Pure standard library, no I/O, no model call.

What these rules can and cannot establish (also stated in the pack README):

* They establish that a quote is one or more *whole sentences* of a corpus file, that a claim
  adds no figure, no word and no negation to its quote and keeps the quote's word order, that
  two sentences give different figures for what looks like the same quantity, and that the
  brief is exactly the deterministic rendering of the verified claims.
* They cannot establish that a claim which *omits* words of its quote still means the same,
  that the relevance and conflict heuristics found everything a careful reader would, or that
  a source is right. Those are for the human reviewer; the approval package exists for them.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from typing import Any

MIN_QUOTE_WORDS = 5  # a quote shorter than this proves nothing
MIN_GAP_WORDS = 4  # "." or "none" is not an explanation
MAX_GAP_CHARS = 400
MAX_TITLE_CHARS = 200
MARKER_RE = re.compile(r"\[(C[0-9]+)\]")
CLAIM_ID_RE = re.compile(r"^C[1-9][0-9]*$")
SOURCE_ID_RE = re.compile(r"^S[1-9][0-9]*$")
HASH_PREFIX = "sha256:"
BRANCH_ORDER = ("discover", "challenge")

SECTION_SCOPE = "Scope"
SECTION_FINDINGS = "Findings"
SECTION_ADVERSE = "Contested or adverse evidence"
SECTION_CAVEATS = "Caveats and evidence gaps"
SECTION_SOURCES = "Sources"
SECTIONS = (SECTION_SCOPE, SECTION_FINDINGS, SECTION_ADVERSE, SECTION_CAVEATS, SECTION_SOURCES)

NO_FINDINGS = "Basis: no verified claim; this brief states no findings."
NO_EVIDENCE = ("Insufficient evidence: the corpus contains no verified claim that answers the question, "
               "so this brief states no findings.")
NO_CAVEATS = "None: the evidence branches reported no counter-evidence and no evidence gap."

_TYPOGRAPHY = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
})
_STOP = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "did", "do", "does", "for", "from", "had", "has", "have", "how", "if", "in", "into", "is", "it", "its", "of", "on", "or", "our", "than", "that", "the", "their", "them", "then", "there", "these", "this", "those", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with", "would", "much", "many", "any", "some", "about", "over", "under", "most", "more", "very", "also", "yes"]
)
_NEGATIONS = frozenset(["no", "not", "never", "none", "nothing", "neither", "nor", "without", "cannot", "nobody", "nowhere", "non"])
_CUES = frozenset(
    ["restated", "overstated", "understated", "unaudited", "preliminary", "excludes", "excluding", "excluded", "dispute", "disputed", "risk", "risks", "declined", "decline", "delay", "delayed", "shortfall", "however", "concern", "concerns", "correction", "corrected", "warning", "qualified", "unresolved", "failure", "failed", "loss", "losses", "complaint", "lower"]
)
# Words that limit or weaken a statement. A claim that keeps a sentence but leaves one of these out says
# more than its quote does, so the fidelity reviewer must flag it (the floor under the model's judgement).
QUALIFIERS = _CUES | frozenset(
    ["approximately", "roughly", "nearly", "almost", "estimated", "estimate", "expected", "projected", "forecast",
     "may", "might", "could", "pending", "unless", "provisional", "provisionally", "draft", "alleged", "allegedly",
     "reportedly", "partially", "partly", "contingent", "except", "subject", "tentative", "tentatively", "interim"]
)
_UNITS = frozenset(["million", "billion", "thousand", "percent", "usd", "eur", "gbp"])
# Words a title may use besides the words of the question.
TITLE_VOCAB = frozenset(["verified", "brief", "evidence", "insufficient", "summary", "answer", "answers", "question", "report", "findings", "on"])
# Words a gap may use besides the words of the question. Gaps are model-written and are printed in
# the brief, so they are held to a closed, meta-level vocabulary: they can say WHAT is missing (in
# the question's own words), they cannot introduce a fact.
GAP_VOCAB = frozenset(
    ["source", "sources", "retrieved", "corpus", "document", "documents", "file", "files", "excerpt", "excerpts", "contain", "contains", "state", "states", "statement", "statements", "mention", "mentions", "say", "says", "give", "gives", "provide", "provides", "report", "reports", "reported", "address", "addresses", "addressed", "establish", "establishes", "established", "cover", "covers", "coverage", "question", "asked", "ask", "asks", "counter", "evidence", "bearing", "found", "find", "finds", "none", "nothing", "missing", "absent", "unavailable", "available", "figure", "figures", "number", "numbers", "data", "information", "detail", "details", "amount", "amounts", "value", "values", "date", "dates", "period", "periods", "topic", "subject", "claim", "claims", "drafted", "could", "verified", "against", "removed", "supporting", "support", "supports", "contradict", "contradicts", "contradicting", "part", "parts", "only", "one", "two", "both", "either", "other", "another", "same", "different", "directly", "explicitly", "specifically", "all", "each", "every", "so", "because", "cannot", "answer", "answered", "answers", "unknown", "unclear", "whether"]
)
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_FIGURE_RE = re.compile(r"[$\u20ac\u00a3]?[A-Za-z]*\d(?:[\d,.]*\d)?[A-Za-z]*%?")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.])(\$?)(\d[\d,]*(?:\.\d+)?)(%?)(?![A-Za-z0-9])")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[$]?[A-Z0-9])")
_BULLET_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+(.*)$")
_RULE_RE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,}|=+)$")


# --------------------------------------------------------------------------- #
# comparison forms
# --------------------------------------------------------------------------- #


def normalise(text: Any) -> str:
    """Verbatim comparison form: NFC, straight quotes and dashes, single spaces. Nothing else.

    Letter case, digits and every other character must match exactly. No NFKC: a superscript or
    full-width digit is not the digit it resembles.
    """
    s = unicodedata.normalize("NFC", str(text or "")).translate(_TYPOGRAPHY)
    return " ".join(s.split())


def fold(text: Any) -> str:
    """Loose form for searching phrases (banned text): compatibility-folded and case-folded."""
    s = unicodedata.normalize("NFKC", str(text or "")).translate(_TYPOGRAPHY)
    return " ".join(s.split()).casefold()


def words(text: Any) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(normalise(text))]


def word_count(text: Any) -> int:
    return len(_WORD_RE.findall(normalise(text)))


def _stem(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token


def content_words(text: Any) -> list[str]:
    """Meaning-bearing words in order: alphabetic, longer than two letters, not a stop word, lightly stemmed."""
    out = []
    for w in words(text):
        if w.endswith("n't"):
            continue  # a negation, judged by negations()
        w = w.split("'")[0]
        if w.isalpha() and len(w) > 2 and w not in _STOP and w not in _NEGATIONS:
            out.append(_stem(w))
    return out


def figures(text: Any) -> set[str]:
    """Every token that carries a digit: amounts, percentages, years, codes ("$48.2", "31%", "fy2025")."""
    s = MARKER_RE.sub(" ", normalise(text))
    return {m.group().replace(",", "").rstrip(".").lower() for m in _FIGURE_RE.finditer(s)}


def negations(text: Any) -> list[str]:
    out = []
    for w in words(text):
        if w in _NEGATIONS or w.endswith("n't"):
            out.append(w)
    return sorted(out)


def _is_subsequence(needle: list[str], haystack: list[str]) -> bool:
    it = iter(haystack)
    return all(any(h == n for h in it) for n in needle)


def exceeds(text: Any, quote: Any) -> list[str]:
    """Ways in which `text` says something its `quote` does not. Empty list = extractive.

    A claim (or a sentence of the brief) may leave words of its quote out. It may not add a
    figure, add a meaning-bearing word, add or drop a negation, or reorder the words it keeps.
    """
    reasons: list[str] = []
    extra_figures = sorted(figures(text) - figures(quote))
    if extra_figures:
        reasons.append("figures that are not in the quote: " + ", ".join(extra_figures))
    quote_words = content_words(quote)
    known = set(quote_words)
    novel = list(dict.fromkeys(w for w in content_words(text) if w not in known))
    if novel:
        reasons.append("words that are not in the quote: " + ", ".join(novel[:8]))
    if negations(text) != negations(quote):
        reasons.append(f"negation words differ from the quote ({negations(text) or 'none'} vs {negations(quote) or 'none'})")
    if not novel and not _is_subsequence(content_words(text), quote_words):
        reasons.append("the words of the quote are used in a different order")
    return reasons


def is_shortened(text: Any, quote: Any) -> bool:
    """True when a claim's text is not simply its quote."""
    return normalise(text) != normalise(quote)


def dropped_qualifiers(text: Any, quote: Any) -> list[str]:
    """Qualifying words of the quote (as written there) that the claim text leaves out."""
    kept = {w.casefold() for w in words(text)}
    out: list[str] = []
    for w in words(quote):
        if w.casefold() in QUALIFIERS and w.casefold() not in kept and w not in out:
            out.append(w)
    return out


# --------------------------------------------------------------------------- #
# markdown blocks and sentences
# --------------------------------------------------------------------------- #


def raw_blocks(text: Any) -> list[str]:
    """Split text into blocks, keeping each block's raw lines: a heading, a list item (with its
    continuation lines), a table row, or a paragraph."""
    out: list[str] = []
    cur: list[str] = []

    def flush() -> None:
        if cur:
            out.append("\n".join(cur))
            cur.clear()

    for line in str(text or "").splitlines():
        s = line.strip()
        if not s or _RULE_RE.match(s):
            flush()
        elif s.startswith(("#", "|")):
            flush()
            out.append(line)
        elif _BULLET_RE.match(s):
            flush()
            cur.append(line)
        else:
            cur.append(line)
    flush()
    return out


def _block_text(raw: str) -> str:
    """The prose of one raw block: heading hashes, the bullet marker and block-quote marks removed."""
    lines = [ln.strip() for ln in raw.splitlines()]
    first = lines[0]
    if first.startswith("#"):
        lines[0] = first.lstrip("#").strip()
    else:
        m = _BULLET_RE.match(first)
        if m:
            lines[0] = m.group(1)
    return normalise(" ".join(ln.lstrip("> ").strip() if ln.startswith(">") else ln for ln in lines))


def blocks(text: Any) -> list[str]:
    return [b for b in (_block_text(r) for r in raw_blocks(text)) if b]


def split_sentences(block: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(block) if s.strip()]


def sentences(text: Any) -> list[str]:
    """Every sentence of every block, in order, in normalised form."""
    return [s for b in blocks(text) for s in split_sentences(b)]


def is_whole_sentences(quote: Any, text: Any) -> bool:
    """True if `quote` is exactly one or more consecutive whole sentences of one block of `text`."""
    q = normalise(quote)
    if not q:
        return False
    for block in blocks(text):
        sents = split_sentences(block)
        for i in range(len(sents)):
            acc = sents[i]
            j = i
            while True:
                if acc == q:
                    return True
                j += 1
                if j >= len(sents) or not q.startswith(acc + " "):
                    break
                acc = acc + " " + sents[j]
    return False


def clip_excerpt(paragraph: str, limit: int) -> str:
    """Shorten a paragraph to about `limit` characters without ever cutting a sentence in half."""
    if len(paragraph) <= limit:
        return paragraph
    kept: list[str] = []
    for raw in raw_blocks(paragraph):
        if len("\n".join([*kept, raw])) > limit:
            break
        kept.append(raw)
    if kept:
        return "\n".join(kept)
    first = raw_blocks(paragraph)[:1]
    sents = split_sentences(_block_text(first[0])) if first else []
    out: list[str] = []
    for s in sents:
        if out and len(" ".join([*out, s])) > limit:
            break
        out.append(s)
    return " ".join(out) or paragraph[:limit]


def doc_title(text: str, fallback: str) -> str:
    """Title of a corpus document: its first non-empty line without heading marks (as search_corpus reports it)."""
    for line in str(text or "").splitlines():
        line = line.strip()
        if line:
            return line.lstrip("#").strip()[:120] or fallback
    return fallback


def file_hash(data: bytes) -> str:
    return HASH_PREFIX + hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- #
# relevance and conflict heuristics (recall checks; shared with the offline stand-in model)
# --------------------------------------------------------------------------- #


def question_terms(question: str) -> tuple[list[str], set[str]]:
    """(content terms, name terms). A capitalised alphabetic word that is not the first word is a name."""
    terms: dict[str, None] = {}
    names: set[str] = set()
    for i, word in enumerate(re.findall(r"[A-Za-z0-9][A-Za-z0-9'&-]*", str(question or ""))):
        base = word.split("'")[0]
        for tok in (_stem(t) for t in re.findall(r"[a-z0-9]+", base.lower())):
            if len(tok) < 3 or tok in _STOP:
                continue
            if i > 0 and base[:1].isupper() and base.isalpha():
                names.add(tok)
            else:
                terms[tok] = None
    return list(terms), names


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())]


def relevant_sentences(question: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every quotable sentence of every source excerpt that shares enough terms with the question.

    Each item: sentence, source_id, url, score, cue (carries a qualifying cue word), order.
    """
    terms, names = question_terms(question)
    scoring = terms or sorted(names)
    need = min(len(scoring), max(2, math.ceil(len(scoring) / 3))) if terms else 1
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for src in sources or []:
        if not isinstance(src, dict):
            continue
        for sentence in sentences(str(src.get("excerpt") or "")):
            if word_count(sentence) < MIN_QUOTE_WORDS:
                continue
            toks = set(_tokens(sentence))
            score = sum(1 for t in scoring if t in toks)
            if not scoring or score < need or sentence in seen:
                continue
            seen.add(sentence)
            found.append({
                "sentence": sentence, "source_id": str(src.get("id")), "url": str(src.get("url") or ""),
                "score": score, "cue": bool(toks & _CUES), "order": len(found), "terms": len(scoring),
            })
    return found


def _numbers(sentence: str) -> tuple[set[str], set[str]]:
    values, kinds = set(), set()
    for cur, num, pct in _NUMBER_RE.findall(sentence):
        values.add(num.replace(",", ""))
        kinds.add("$" if cur else "%" if pct else "n")
    return values, kinds


def _periods(sentence: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", sentence.lower()) if re.search(r"[a-z]", t) and re.search(r"\d", t)}


def _plain(sentence: str) -> set[str]:
    return {t for t in _tokens(sentence) if t.isalpha() and len(t) > 2 and t not in _STOP and t not in _UNITS}


def conflict(a: dict[str, Any], b: dict[str, Any], names: set[str]) -> bool:
    """Two sentences from different files that give different figures for what looks like the same quantity.

    `a` and `b` need the keys ``sentence`` and ``url``.
    """
    if a["url"] == b["url"]:
        return False
    na, ka = _numbers(a["sentence"])
    nb, kb = _numbers(b["sentence"])
    if not na or not nb or na & nb or not ka & kb:
        return False
    if _periods(a["sentence"]) != _periods(b["sentence"]):
        return False
    shared = _plain(a["sentence"]) & _plain(b["sentence"])
    plain = shared - names
    return len(plain) >= 2 or (len(plain) >= 1 and len(shared) >= 3)


def conflict_pairs(items: list[dict[str, Any]], names: set[str]) -> list[tuple[int, int]]:
    """Index pairs (i < j) of `items` (each with ``sentence`` and ``url``) that conflict."""
    return [(i, j) for i, a in enumerate(items) for j, b in enumerate(items) if i < j and conflict(a, b, names)]


# --------------------------------------------------------------------------- #
# vocabulary rules for the two pieces of model-written prose that reach the brief
# --------------------------------------------------------------------------- #


def _question_vocab(question: str) -> set[str]:
    out = set(words(question))
    out |= {_stem(w) for w in out}
    return out


def title_problems(title: Any, question: str) -> list[str]:
    """Why `title` is not acceptable: it may only reuse the words of the question plus a few neutral ones."""
    t = str(title or "")
    problems = []
    if not t.strip():
        return ["the title is empty"]
    if "\n" in t or "\r" in t or len(t) > MAX_TITLE_CHARS:
        problems.append(f"the title must be one line of at most {MAX_TITLE_CHARS} characters")
    if re.search(r"[<>`|\[\]#*_]", t):
        problems.append("the title contains markdown or HTML characters")
    allowed = _question_vocab(question) | TITLE_VOCAB | _STOP
    novel = [w for w in dict.fromkeys(words(t)) if w not in allowed and _stem(w) not in allowed]
    if novel:
        problems.append("the title uses words that are not in the question: " + ", ".join(novel[:8]))
    return problems


def gap_problems(gap: Any, question: str, extra_vocab: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """Why `gap` is not acceptable. A gap names what is missing in the question's own words; it adds no fact."""
    g = str(gap or "")
    problems = []
    if word_count(g) < MIN_GAP_WORDS:
        problems.append(f"a gap needs at least {MIN_GAP_WORDS} words that say what is missing")
    if len(g) > MAX_GAP_CHARS or "\n" in g.strip():
        problems.append(f"a gap is one line of at most {MAX_GAP_CHARS} characters")
    if re.search(r"[<>`|\[\]#*_]", g):
        problems.append("a gap contains markdown, HTML or a [C#] marker")
    allowed = _question_vocab(question) | GAP_VOCAB | _STOP | _NEGATIONS | set(extra_vocab)
    novel = [w for w in dict.fromkeys(words(g)) if w not in allowed and _stem(w) not in allowed and not w.endswith("n't")]
    if novel:
        problems.append("a gap may only use the words of the question and neutral words; not allowed: " + ", ".join(novel[:8]))
    return problems


# --------------------------------------------------------------------------- #
# merging the evidence branches (deterministic; the gate recomputes it)
# --------------------------------------------------------------------------- #

_CLAIM_KEYS = ("id", "text", "source_ids", "quote", "stance", "confidence")
_SOURCE_KEYS = ("id", "title", "url", "excerpt", "retrieved_at")


def _branches(upstream: dict[str, Any]) -> list[str]:
    known = [b for b in BRANCH_ORDER if b in upstream]
    return known + sorted(b for b in upstream if b not in BRANCH_ORDER)


def merge_packets(upstream: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Merge branch packets (plain dicts) into one numbered claim list (C1..) and source list (S1..).

    Branches are taken in a fixed order. Identical sources (same file, same excerpt) and identical
    claims (same quote) are merged. A claim that any branch marks ``contradicts`` stays
    ``contradicts``: counter-evidence is never laundered into support by the merge. Only sources
    that a claim cites are kept. Returns (claims, sources, gaps as {branch, gap}).
    """
    sources: list[dict[str, Any]] = []
    source_key: dict[tuple[str, str], str] = {}
    claims: list[dict[str, Any]] = []
    claim_key: dict[str, int] = {}
    gaps: list[dict[str, str]] = []
    for branch in _branches(upstream):
        packet = upstream[branch] if isinstance(upstream[branch], dict) else {}
        local: dict[str, str] = {}
        for src in packet.get("sources") or []:
            key = (str(src.get("url") or ""), normalise(src.get("excerpt")))
            if key not in source_key:
                new_id = f"S{len(sources) + 1}"
                source_key[key] = new_id
                sources.append({**{k: src.get(k, "") for k in _SOURCE_KEYS}, "id": new_id})
            local[str(src.get("id"))] = source_key[key]
        for claim in packet.get("claims") or []:
            ids = list(dict.fromkeys(local.get(str(s), str(s)) for s in claim.get("source_ids") or []))
            key = normalise(claim.get("quote"))
            if key in claim_key:
                old = claims[claim_key[key]]
                old["source_ids"] = list(dict.fromkeys(old["source_ids"] + ids))
                if "contradicts" in (old["stance"], claim.get("stance")):
                    old["stance"] = "contradicts"
                old["confidence"] = max(old["confidence"], float(claim.get("confidence", 0.5)))
                continue
            claim_key[key] = len(claims)
            claims.append({
                "id": f"C{len(claims) + 1}", "text": str(claim.get("text") or ""), "source_ids": ids,
                "quote": str(claim.get("quote") or ""), "stance": claim.get("stance", "supports"),
                "confidence": float(claim.get("confidence", 0.5)),
            })
        gaps += [{"branch": branch, "gap": str(g)} for g in packet.get("gaps") or [] if str(g).strip()]
    used = {sid for c in claims for sid in c["source_ids"]}
    return claims, [s for s in sources if s["id"] in used], gaps


def sources_for(claims: list[dict[str, Any]], sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    used = {sid for c in claims for sid in c.get("source_ids") or []}
    return [s for s in sources if s.get("id") in used]


# --------------------------------------------------------------------------- #
# the brief is rendered, not written
# --------------------------------------------------------------------------- #


def expected_caveats(question: str, claims: list[dict[str, Any]], sources: list[dict[str, Any]],
                     gaps: list[dict[str, str]]) -> list[str]:
    """The caveats of a brief, generated from its claims: one per conflicting pair of adverse claims,
    one per other adverse claim, the no-evidence statement when there are no claims, and every gap."""
    _, names = question_terms(question)
    url_of = {str(s.get("id")): str(s.get("url") or "") for s in sources}
    adverse = [c for c in claims if c.get("stance") == "contradicts"]
    views = [{"sentence": str(c.get("quote") or ""), "url": url_of.get(str((c.get("source_ids") or [""])[0]), "")}
             for c in adverse]
    pairs = conflict_pairs(views, names)
    paired = {i for pair in pairs for i in pair}
    out = [
        f"Sources disagree: [{adverse[i]['id']}] and [{adverse[j]['id']}] report different figures for the same "
        "quantity; the corpus does not resolve the conflict."
        for i, j in pairs
    ]
    out += [f"Adverse evidence [{c['id']}] qualifies the findings and is not rebutted by any source in the corpus."
            for i, c in enumerate(adverse) if i not in paired]
    if not claims:
        out.append(NO_EVIDENCE)
    out += [f"Evidence gap ({g.get('branch')}): {g.get('gap')}" for g in gaps]
    return out


def claim_line(claim: dict[str, Any]) -> str:
    """One bullet of the brief: the claim, its quote when the claim is not the quote itself, its marker."""
    text, quote = normalise(claim.get("text")), normalise(claim.get("quote"))
    if text == quote:
        return f"- {text} [{claim.get('id')}]"
    return f"- {text} (quote: \"{quote}\") [{claim.get('id')}]"


def scope_lines(question: str, audience: str, n_claims: int, n_sources: int) -> list[str]:
    basis = (f"Basis: {n_claims} verified claim(s) from {n_sources} corpus excerpt(s); every statement below is a "
             "claim with its marker." if n_claims else NO_FINDINGS)
    return [f"Question: {normalise(question)}", f"Audience: {normalise(audience)}", basis]


def source_line(source: dict[str, Any]) -> str:
    return f"{source.get('id')}: {source.get('title')} ({source.get('url')})"


def render_brief(title: str, question: str, audience: str, claims: list[dict[str, Any]],
                 sources: list[dict[str, Any]], caveats: list[str]) -> str:
    """The body of the brief. Deterministic: the gate renders it again and compares."""
    findings = [c for c in claims if c.get("stance") != "contradicts"]
    adverse = [c for c in claims if c.get("stance") == "contradicts"]
    lines = [f"# {normalise(title)}", "", f"## {SECTION_SCOPE}", ""]
    lines += [f"- {ln}" for ln in scope_lines(question, audience, len(claims), len(sources))]
    if findings:
        lines += ["", f"## {SECTION_FINDINGS}", ""] + [claim_line(c) for c in findings]
    if adverse:
        lines += ["", f"## {SECTION_ADVERSE}", ""] + [claim_line(c) for c in adverse]
    lines += ["", f"## {SECTION_CAVEATS}", ""] + [f"- {normalise(c)}" for c in (caveats or [NO_CAVEATS])]
    if sources:
        lines += ["", f"## {SECTION_SOURCES}", ""] + [f"- {source_line(s)}" for s in sources]
    return "\n".join(lines) + "\n"


def evidence_record(question: str, audience: str, draft: dict[str, Any], gaps: list[dict[str, str]]) -> dict[str, Any]:
    """The content of evidence.json. Every key is derived, so the gate can require the file to equal it."""
    claims = draft.get("claims") or []
    sources = draft.get("sources") or []
    return {
        "question": question,
        "audience": audience,
        "status": "supported" if claims else "insufficient_evidence",
        "title": draft.get("title"),
        "body_markdown": draft.get("body_markdown"),
        "claims": claims,
        "sources": sources,
        "caveats": draft.get("caveats") or [],
        "upstream_gaps": gaps,
        # which version of each corpus file the brief was built from
        "corpus_files": {str(s.get("url")): str(s.get("retrieved_at") or "") for s in sources},
    }


# --------------------------------------------------------------------------- #
# the task block of a prompt
# --------------------------------------------------------------------------- #

_TASK_OPEN_RE = re.compile(r"<<<TASK_JSON_([0-9a-f]{16})\n")


def task_block(payload: dict[str, Any]) -> str:
    """The machine-readable part of a prompt, between delimiters that carry a digest of the payload.

    Source text is untrusted. It sits inside JSON strings (so its newlines are escaped) and it
    cannot contain the closing delimiter, because the delimiter is derived from the payload that
    contains it.
    """
    body = json.dumps(payload, indent=1, ensure_ascii=False)
    nonce = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    return f"<<<TASK_JSON_{nonce}\n{body}\nTASK_JSON_{nonce}>>>"


def parse_task_block(content: str) -> dict[str, Any] | None:
    """The payload of the first intact task block in `content`, or None."""
    for m in _TASK_OPEN_RE.finditer(content or ""):
        nonce = m.group(1)
        end = content.find(f"\nTASK_JSON_{nonce}>>>", m.end())
        if end < 0:
            continue
        body = content[m.end():end]
        if hashlib.sha256(body.encode("utf-8")).hexdigest()[:16] != nonce:
            continue
        try:
            task = json.loads(body)
        except json.JSONDecodeError:
            continue
        if isinstance(task, dict):
            return task
    return None
