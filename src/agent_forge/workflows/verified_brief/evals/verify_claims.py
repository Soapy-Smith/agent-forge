#!/usr/bin/env python3
"""verify_claims - the deterministic gate that says "no".

Pure Python, no model call, no network. It is the PreStop evaluator of the ``verified_brief``
pack and decides whether an ``EvidencePacket`` (nodes ``discover`` / ``challenge``) or the final
``DraftArtifact`` (node ``synthesize``) may leave its node. It trusts neither the model nor the
worker:

* every source is re-read from the corpus on disk (file, excerpt, title, content hash);
* a quote must be one or more whole sentences of the corpus file it cites;
* a claim may leave words of its quote out, but may not add a figure, a word or a negation,
  nor reorder the words it keeps (``CLAIM_EXCEEDS_QUOTE``);
* the challenge branch must report every pair of retrieved sentences that give different
  figures for the same quantity (``CONFLICT_UNREPORTED``);
* the brief is compared with what the runtime pinned as the upstream nodes' accepted outputs
  (``ctx.extra["upstream"]``), not with files a worker could have rewritten: its claims and
  sources must equal the merged upstream evidence, its caveats and its body must equal the
  deterministic rendering (``evals/rules.py``), and the files on disk must equal the output.

What it cannot do is stated in ``evals/rules.py`` and in the pack README: it cannot prove that
a claim which omits words of its quote still means the same, and its relevance / conflict
heuristics are recall aids, not proofs of completeness.

Use it three ways:

* python gate (how the pack wires it)::

      - name: verify_evidence
        type: python
        target: evals/verify_claims.py:gate
        matcher: "^(discover|challenge)$"
        config: {kind: evidence}

* command gate / Claude-Code-style hook (HookContext JSON on stdin, verdict JSON on stdout)::

      target: python "$AGENT_FORGE_WORKFLOW_DIR/evals/verify_claims.py" --hook

* standalone CI check of a finished workspace (prints the verdict, exit 1 unless it is allow)::

      python evals/verify_claims.py runs/<run_id>/workspace [--corpus DIR] [--config '{"min_claims": 2}']

  Standalone there is no runtime to pin the upstream packets, so the evidence files in the
  workspace are used instead and each of them is fully re-verified first.

Defect codes are stable identifiers (see ``DEFECT_CODES``); every defect carries a concrete
``remediation_action`` that the worker puts into its next prompt.

Config keys (``GateSpec.config``; all optional, defaults in ``DEFAULTS``):

  kind                  "evidence" | "draft"; default: inferred from the output shape
  corpus_dir            corpus directory, absolute or relative to the workflow dir (default "corpus").
                        Precedence: ctx.extra["corpus_dir"] (set by the engine), this key if it is
                        not the default, $AGENT_FORGE_CORPUS_DIR (standalone fallback), "corpus".
  exclude_sources       file-name globs that are documentation, not evidence (default README*)
  min_claims            evidence: fewer verified claims than this needs a `gaps` entry (default 1)
  max_claims            evidence: upper bound; default: the run input `max_claims`
  min_sources_per_claim default 1
  min_quote_words       a quote shorter than this proves nothing (default 5)
  verify_sources        re-read every source from the corpus (default true)
  require_source_hash   every source carries the sha256 of its corpus file in `retrieved_at` (default true)
  branch_rules          evidence: per-branch recall rules, keyed by node id:
                        required_stance, require_relevant_claims, require_conflicts
  gap_vocabulary        extra words a gap may use
  require_artifact_match the file(s) on disk must equal the output (default true)
  artifact_path         evidence: file to compare (default: the node's first declared artifact)
  brief_path / evidence_path   draft: default from the node's artifacts "brief" / "evidence"
  evidence_files        draft, standalone only: upstream packets in the workspace
  allow_empty_brief     draft: accept a brief without claims when upstream has none (default true)
  require_rendered_body draft: body_markdown must equal the deterministic rendering (default true).
                        With false, the structural checks alone apply (every sentence cited, ...).
  banned_phrases        extra case-insensitive substrings rejected as filler
  replace_banned_defaults  use only `banned_phrases` (default false)
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from agent_forge.runtime.types import (
    Decision,
    Defect,
    DraftArtifact,
    EvidencePacket,
    GateVerdict,
    HookContext,
    HookEvent,
    Severity,
)


def _load(rel: str) -> Any:
    """Load a sibling file as a module named after its content, so an edited file is never served stale."""
    path = (Path(__file__).resolve().parent / rel).resolve()
    name = f"_verified_brief_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


R = _load("rules.py")

GATE_NAME = "verify_claims"
ENV_CORPUS = "AGENT_FORGE_CORPUS_DIR"

DEFECT_CODES: dict[str, str] = {
    "SCHEMA_INVALID": "output does not have the EvidencePacket / DraftArtifact shape, or an id is malformed",
    "QUESTION_MISMATCH": "the output answers a different question than the run was given",
    "BRANCH_MISMATCH": "an evidence packet is labelled with another branch than the node that produced it",
    "CLAIM_ID_DUPLICATE": "two claims share an id",
    "CLAIM_QUOTE_DUPLICATE": "two claims share a quote",
    "SOURCE_ID_DUPLICATE": "two sources share an id",
    "CITATION_MISSING": "a claim cites fewer sources than required",
    "SOURCE_UNKNOWN": "a claim cites a source id that is not in `sources`",
    "QUOTE_MISSING": "a claim has no supporting quote",
    "QUOTE_TOO_SHORT": "a quote has too few words to support anything",
    "QUOTE_NOT_IN_SOURCE": "a quote does not appear verbatim in the excerpt of any source it cites",
    "QUOTE_NOT_WHOLE_SENTENCE": "a quote is not made of whole sentences of the corpus file (it is cut mid-sentence)",
    "CLAIM_EXCEEDS_QUOTE": "a claim adds a figure, a word or a negation to its quote, or reorders it",
    "SOURCE_EXCERPT_MISSING": "a source has no excerpt, so nothing can be checked against it",
    "SOURCE_FABRICATED": "a source's file or excerpt is not in the corpus",
    "SOURCE_EXCLUDED": "a source is a documentation file of the corpus (README), not evidence",
    "SOURCE_TITLE_MISMATCH": "a source's title is not the title of its corpus file",
    "SOURCE_HASH_MISMATCH": "a source's recorded content hash is missing or is not the hash of its corpus file",
    "CORPUS_UNAVAILABLE": "the corpus directory cannot be read, so sources cannot be verified (deny)",
    "STANCE_INVALID": "a claim of the challenge branch is not marked `contradicts`",
    "TOO_MANY_CLAIMS": "an evidence packet has more claims than the run input `max_claims` allows",
    "EVIDENCE_INSUFFICIENT": "too few verified claims and no `gaps` entry explaining why",
    "EVIDENCE_SUPPRESSED": "sources contain sentences that address the question but the packet reports no claim",
    "CONFLICT_UNREPORTED": "two retrieved sentences give different figures for the same quantity and are not both reported",
    "GAP_NOT_MEANINGFUL": "a gap is too short, or says more than what is missing (it may only reuse the question's words)",
    "REVIEW_FINDING_UNRESOLVED": "a claim sent back by the fidelity reviewer still leaves out the words the reviewer named",
    "UPSTREAM_TAMPERED": "an upstream evidence file in the workspace differs from the output its node was accepted with",
    "CLAIM_NOT_IN_EVIDENCE": "the brief contains a claim id that the merged upstream evidence does not contain",
    "CLAIM_ALTERED": "a claim of the brief differs from the upstream claim with the same id",
    "SOURCES_MISMATCH": "the brief's sources are not exactly the upstream sources its claims cite",
    "CONTRADICTION_UNADDRESSED": "counter-evidence from upstream is missing from the brief or not shown as such",
    "CAVEAT_NOT_DERIVED": "the caveats are not the ones derived from the claims and gaps",
    "GAP_DROPPED": "an evidence gap reported upstream is not repeated in the brief's caveats",
    "GAP_NOT_STATED": "a brief without claims does not state that the corpus holds no evidence",
    "TITLE_UNSUPPORTED": "the title says more than the question (it may only reuse the question's words)",
    "RAW_HTML": "the brief contains raw HTML or an HTML comment",
    "CODE_FENCE": "the brief contains a fenced code block",
    "HEADING_NOT_ALLOWED": "the brief has a heading that is not one of its fixed section headings",
    "MARKER_UNKNOWN": "the brief cites a [C#] marker that is not a claim",
    "UNCITED_STATEMENT": "a sentence, bullet or table row of the brief has no [C#] marker or is not template text",
    "STATEMENT_EXCEEDS_CLAIMS": "a sentence of the brief says more than the claims it cites",
    "CLAIM_UNUSED": "a claim is listed but never cited in the brief (warning)",
    "BODY_NOT_RENDERED": "body_markdown is not the deterministic rendering of the title, claims, caveats and sources",
    "BRIEF_MISMATCH": "brief.md on disk differs from the output's body_markdown",
    "ARTIFACT_MISMATCH": "a JSON artifact on disk differs from what the output implies",
    "ARTIFACT_MISSING": "a required file is missing from the workspace or is not valid JSON",
    "BANNED_TEXT": "filler, placeholder or disclaimer text",
}

DEFAULT_BANNED = [
    "lorem ipsum",
    "as an ai",
    "as a language model",
    "as a large language model",
    "i cannot browse",
    "i don't have access",
    "i do not have access",
    "[citation needed]",
    "[insert",
    "placeholder",
    "to be determined",
    "it is important to note that",
    "further research is needed",
]

DEFAULTS: dict[str, Any] = {
    "kind": None,
    "corpus_dir": "corpus",
    "exclude_sources": ["README*", "readme*", "Readme*"],
    "min_claims": 1,
    "max_claims": None,
    "min_sources_per_claim": 1,
    "min_quote_words": R.MIN_QUOTE_WORDS,
    "verify_sources": True,
    "require_source_hash": True,
    "branch_rules": {
        "discover": {"require_relevant_claims": True},
        "challenge": {"required_stance": "contradicts", "require_conflicts": True},
    },
    "gap_vocabulary": [],
    "require_artifact_match": True,
    "artifact_path": None,
    "brief_path": None,
    "evidence_path": None,
    "evidence_files": ["evidence/discover.json", "evidence/challenge.json"],
    "allow_empty_brief": True,
    "require_rendered_body": True,
    "banned_phrases": [],
    "replace_banned_defaults": False,
}

_CLAIM_KEYS = ("id", "text", "source_ids", "quote", "stance", "confidence")
_HTML_RE = re.compile(r"<[A-Za-z/!?]")
_HEADING_RE = re.compile(r"^(#{1,6})\s*(.*?)\s*#*$")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def _d(code: str, location: str, message: str, remediation: str, severity: Severity = Severity.ERROR) -> Defect:
    return Defect(code=code, location=location, message=message, remediation_action=remediation, severity=severity)


def _cut(text: Any, n: int = 90) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def _config(config: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    unknown = sorted(set(config or {}) - set(DEFAULTS))
    if unknown:  # a typo in a threshold must not silently fall back to the default
        raise ValueError(f"verify_claims: unknown config key(s): {', '.join(unknown)}")
    cfg.update(config or {})
    return cfg


def _workspace_file(workspace: Path, rel: str) -> Path | None:
    p = (workspace / rel).resolve()
    return p if p.is_relative_to(workspace) else None


def _load_json(path: Path | None) -> tuple[Any, str | None]:
    if path is None:
        return None, "path escapes the workspace"
    if not path.is_file():
        return None, "file does not exist"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"not valid JSON ({exc})"


def _schema_defects(model: type[BaseModel], payload: Any, what: str) -> list[Defect]:
    try:
        model.model_validate(payload)
    except ValidationError as exc:
        out = []
        for err in exc.errors(include_url=False, include_context=False, include_input=False)[:20]:
            loc = "/".join(str(p) for p in err["loc"]) or "(root)"
            out.append(_d(
                "SCHEMA_INVALID", loc, f"{what}: field '{loc}': {err['msg']}",
                f"Return a JSON object matching the {model.__name__} schema; fix field '{loc}' ({err['msg']}).",
            ))
        return out
    if not isinstance(payload, dict):
        return [_d("SCHEMA_INVALID", "(root)", f"{what}: expected a JSON object",
                   f"Return a JSON object matching the {model.__name__} schema.")]
    return []


class _Corpus:
    """Read-only view of the corpus directory, with a per-call cache of file facts."""

    def __init__(self, root: Path | None, exclude: list[str]):
        self.root = root.resolve() if root is not None else None
        self.exclude = [str(g) for g in exclude or []]
        self._cache: dict[Path, dict[str, Any] | None] = {}

    @property
    def available(self) -> bool:
        return self.root is not None and self.root.is_dir()

    def info(self, url: str) -> tuple[dict[str, Any] | None, str, str]:
        """(file facts | None, reason, defect code). `url` is ``corpus:<rel>`` or a plain relative path.

        File facts: rel, raw (text), norm (normalised text), title, hash.
        """
        if not self.available:
            return None, "corpus directory is not available", "SOURCE_FABRICATED"
        raw = str(url or "").strip()
        rel = raw[len("corpus:"):] if raw.lower().startswith("corpus:") else raw
        if not rel:
            return None, "the source has no url, so its origin cannot be checked", "SOURCE_FABRICATED"
        if re.match(r"^[a-z][a-z0-9+.-]*://", rel, re.IGNORECASE) or Path(rel).is_absolute() or rel.startswith("~"):
            return None, f"'{raw}' is not a path inside the corpus", "SOURCE_FABRICATED"
        assert self.root is not None
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root):
            return None, f"'{raw}' resolves outside the corpus directory", "SOURCE_FABRICATED"
        if any(fnmatch.fnmatchcase(path.name, g) for g in self.exclude):
            return None, f"'{raw}' is a documentation file of the corpus, not evidence", "SOURCE_EXCLUDED"
        if path not in self._cache:
            facts = None
            try:
                if path.is_file():
                    data = path.read_bytes()
                    text = data.decode("utf-8", errors="replace")
                    facts = {"rel": path.relative_to(self.root).as_posix(), "raw": text, "norm": R.normalise(text),
                             "title": R.doc_title(text, path.stem), "hash": R.file_hash(data)}
            except OSError:
                facts = None
            self._cache[path] = facts
        facts = self._cache[path]
        if facts is None:
            return None, f"corpus file '{rel}' does not exist", "SOURCE_FABRICATED"
        return facts, "", ""


def _corpus_root(ctx: HookContext, cfg: dict[str, Any]) -> Path | None:
    base = Path(ctx.workflow_dir).resolve() if ctx.workflow_dir else None
    configured = cfg.get("corpus_dir")
    explicit = configured if configured and configured != DEFAULTS["corpus_dir"] else None
    raw = ctx.extra.get("corpus_dir") or explicit or os.environ.get(ENV_CORPUS) or configured or "corpus"
    path = Path(str(raw))
    if not path.is_absolute():
        if base is None:
            return None
        path = base / path
    return path


def _banned_defects(texts: list[tuple[str, str]], cfg: dict[str, Any]) -> list[Defect]:
    phrases = [] if cfg.get("replace_banned_defaults") else list(DEFAULT_BANNED)
    phrases += [str(p) for p in cfg.get("banned_phrases") or []]
    folded = [R.fold(p) for p in phrases if str(p).strip()]
    out: list[Defect] = []
    for location, text in texts:
        low = R.fold(text)
        for phrase in folded:
            if phrase in low:
                out.append(_d(
                    "BANNED_TEXT", location, f"{location} contains banned filler/placeholder text '{phrase}'",
                    f"Delete the sentence containing '{phrase}' at {location}.",
                ))
    return out


def _run_inputs(ctx: HookContext) -> dict[str, Any]:
    inputs = ctx.extra.get("run_inputs")
    return inputs if isinstance(inputs, dict) else {}


# --------------------------------------------------------------------------- #
# checks shared by evidence packets and drafts
# --------------------------------------------------------------------------- #


def _check_citations(
    payload: dict[str, Any], corpus: _Corpus, cfg: dict[str, Any]
) -> tuple[list[Defect], list[dict[str, Any]], bool, dict[str, str]]:
    """Return (defects, claims without an error defect, fatal, {source url: corpus file hash}).

    fatal = the corpus is unreadable.
    """
    defects: list[Defect] = []
    claims = [c for c in payload.get("claims") or [] if isinstance(c, dict)]
    sources = [s for s in payload.get("sources") or [] if isinstance(s, dict)]
    fatal = False
    hashes: dict[str, str] = {}

    by_id: dict[str, dict[str, Any]] = {}
    for i, src in enumerate(sources):
        sid = str(src.get("id") or "")
        if not R.SOURCE_ID_RE.match(sid):
            defects.append(_d("SCHEMA_INVALID", f"sources/{i}/id", f"source #{i + 1} has the malformed id '{sid}'",
                              "Give every source an id of the form S1, S2, ... with no spaces."))
            continue
        if sid in by_id:
            defects.append(_d("SOURCE_ID_DUPLICATE", f"sources/{sid}", f"source id '{sid}' is used more than once",
                              f"Give each source a unique id; rename or remove the second '{sid}'."))
            continue
        by_id[sid] = src

    bad_sources: set[str] = set()
    facts_of: dict[str, dict[str, Any]] = {}
    if cfg["verify_sources"] and by_id and not corpus.available:
        fatal = True
        defects.append(_d(
            "CORPUS_UNAVAILABLE", str(corpus.root or "corpus"),
            f"corpus directory '{corpus.root}' cannot be read, so no source can be verified",
            "This is a configuration fault: point the gate's corpus_dir (or $AGENT_FORGE_CORPUS_DIR) at the corpus.",
        ))
    for sid, src in by_id.items():
        excerpt = R.normalise(src.get("excerpt"))
        if not excerpt:
            bad_sources.add(sid)
            defects.append(_d(
                "SOURCE_EXCERPT_MISSING", f"sources/{sid}/excerpt", f"source {sid} has no excerpt",
                f"Copy the retrieved text of source {sid} into its excerpt unchanged, or remove source {sid} "
                "and every claim that cites only it.",
            ))
            continue
        if not cfg["verify_sources"] or fatal:
            continue
        facts, why, code = corpus.info(str(src.get("url") or ""))
        if facts is None:
            bad_sources.add(sid)
            defects.append(_d(
                code, f"sources/{sid}/url", f"source {sid} cannot be used as evidence: {why}",
                f"Use only sources returned by the search_corpus/read_file tools; remove source {sid} and every "
                "claim that cites only it.",
            ))
            continue
        facts_of[sid] = facts
        hashes[str(src.get("url"))] = facts["hash"]
        if excerpt not in facts["norm"]:
            bad_sources.add(sid)
            defects.append(_d(
                "SOURCE_FABRICATED", f"sources/{sid}/excerpt",
                f"the excerpt of source {sid} ('{_cut(src.get('excerpt'))}') is not in corpus file '{src.get('url')}'",
                f"Restore the excerpt of source {sid} exactly as the tool returned it; do not edit or paraphrase "
                "source text. If the source was not retrieved, remove it and the claims that cite it.",
            ))
        title = str(src.get("title") or "")
        if title not in (facts["title"], facts["rel"], str(src.get("url") or "")):
            bad_sources.add(sid)
            defects.append(_d(
                "SOURCE_TITLE_MISMATCH", f"sources/{sid}/title",
                f"source {sid} is titled '{_cut(title, 60)}' but its file '{src.get('url')}' is titled '{facts['title']}'",
                f"Set the title of source {sid} to '{facts['title']}' (the title the search tool returned).",
            ))
        if cfg["require_source_hash"] and str(src.get("retrieved_at") or "") != facts["hash"]:
            bad_sources.add(sid)
            defects.append(_d(
                "SOURCE_HASH_MISMATCH", f"sources/{sid}/retrieved_at",
                f"source {sid} records '{_cut(src.get('retrieved_at'), 30) or '(nothing)'}' as the content hash of "
                f"'{src.get('url')}', but the corpus file hashes to {facts['hash'][:19]}...",
                f"Record in retrieved_at of source {sid} the sha256 of the file as it was read; if the corpus changed "
                "since retrieval, retrieve the source again.",
            ))

    seen_claims: set[str] = set()
    seen_quotes: dict[str, str] = {}
    good: list[dict[str, Any]] = []
    min_sources = int(cfg["min_sources_per_claim"])
    min_words = int(cfg["min_quote_words"])
    for i, claim in enumerate(claims):
        cid = str(claim.get("id") or "")
        before = len(defects)
        if not R.CLAIM_ID_RE.match(cid):
            defects.append(_d("SCHEMA_INVALID", f"claims/{i}/id", f"claim #{i + 1} has the malformed id '{cid}'",
                              "Give every claim an id of the form C1, C2, ... with no spaces."))
            continue
        if cid in seen_claims:
            defects.append(_d("CLAIM_ID_DUPLICATE", f"claims/{cid}", f"claim id '{cid}' is used more than once",
                              f"Give each claim a unique id; renumber the second '{cid}'."))
            continue
        seen_claims.add(cid)
        text = str(claim.get("text") or "")
        if not text.strip():
            defects.append(_d("SCHEMA_INVALID", f"claims/{cid}/text", f"claim {cid} has no text",
                              f"Write the statement claim {cid} makes, or delete the claim."))
        ids = [str(s) for s in claim.get("source_ids") or [] if str(s).strip()]
        if len(ids) < min_sources:
            defects.append(_d(
                "CITATION_MISSING", f"claims/{cid}/source_ids",
                f"claim {cid} cites {len(ids)} source(s); at least {min_sources} required",
                f"Add to claim {cid} the id of a source whose excerpt contains its quote, or delete claim {cid}.",
            ))
        for sid in [s for s in ids if s not in by_id]:
            defects.append(_d(
                "SOURCE_UNKNOWN", f"claims/{cid}/source_ids", f"claim {cid} cites source '{sid}', which is not in sources",
                f"Cite one of the listed sources ({', '.join(by_id) or 'none available'}) in claim {cid}, "
                f"or delete claim {cid}.",
            ))
        cited = [by_id[s] for s in ids if s in by_id]
        quote = R.normalise(claim.get("quote"))
        if not quote:
            defects.append(_d(
                "QUOTE_MISSING", f"claims/{cid}/quote", f"claim {cid} has no supporting quote",
                f"Set the quote of claim {cid} to whole sentences copied character-for-character from the excerpt "
                "of a source it cites, or delete the claim.",
            ))
        else:
            if quote in seen_quotes:
                defects.append(_d(
                    "CLAIM_QUOTE_DUPLICATE", f"claims/{cid}/quote",
                    f"claims {seen_quotes[quote]} and {cid} have the same quote",
                    f"Delete claim {cid}; one quote supports one claim.",
                ))
            seen_quotes.setdefault(quote, cid)
            if R.word_count(quote) < min_words:
                defects.append(_d(
                    "QUOTE_TOO_SHORT", f"claims/{cid}/quote",
                    f"the quote of claim {cid} ('{_cut(claim.get('quote'))}') has fewer than {min_words} words",
                    f"Quote the full sentence that supports claim {cid}, copied from the cited excerpt.",
                ))
            elif cited and not any(quote in R.normalise(s.get("excerpt")) for s in cited):
                defects.append(_d(
                    "QUOTE_NOT_IN_SOURCE", f"claims/{cid}/quote",
                    f"the quote of claim {cid} ('{_cut(claim.get('quote'))}') does not appear in the excerpt of "
                    f"{', '.join(str(s.get('id')) for s in cited)}",
                    f"Replace the quote of claim {cid} with whole sentences copied character-for-character (same "
                    f"letter case, same digits) from the excerpt of {' or '.join(str(s.get('id')) for s in cited)}; "
                    f"if no source says this, delete claim {cid}.",
                ))
            else:
                files = [facts_of[s] for s in ids if s in facts_of]
                if files and not any(R.is_whole_sentences(quote, f["raw"]) for f in files):
                    defects.append(_d(
                        "QUOTE_NOT_WHOLE_SENTENCE", f"claims/{cid}/quote",
                        f"the quote of claim {cid} ('{_cut(claim.get('quote'))}') starts or ends in the middle of a "
                        "sentence of its source",
                        f"Extend the quote of claim {cid} to the complete sentence(s) of the source, from the first "
                        "word to the final full stop.",
                    ))
            if text.strip():
                reasons = R.exceeds(text, quote)
                if reasons:
                    defects.append(_d(
                        "CLAIM_EXCEEDS_QUOTE", f"claims/{cid}/text",
                        f"claim {cid} ('{_cut(text, 70)}') says more than its quote: {'; '.join(reasons)}",
                        f"Rewrite the text of claim {cid} using only words and figures of its quote, in the quote's "
                        "order (copying the quote is always acceptable), or delete the claim.",
                    ))
        cites_bad = bool(cited) and all(s in bad_sources for s in ids if s in by_id)
        if len(defects) == before and not cites_bad and not fatal:
            good.append(claim)
    return defects, good, fatal, hashes


def _verdict(defects: list[Defect], *, fatal: bool, what: str, **metadata: Any) -> GateVerdict:
    errors = [d for d in defects if d.severity == Severity.ERROR]
    if not errors:
        return GateVerdict(decision=Decision.ALLOW, gate=GATE_NAME, reason="", defects=defects, metadata=metadata)
    codes = ", ".join(sorted({d.code for d in errors}))
    decision = Decision.DENY if fatal else Decision.REPAIR
    return GateVerdict(decision=decision, gate=GATE_NAME, reason=f"{what}: {len(errors)} defect(s): {codes}",
                       defects=defects, metadata=metadata)


# --------------------------------------------------------------------------- #
# evidence packets (discover / challenge)
# --------------------------------------------------------------------------- #


def _evidence_defects(out: dict[str, Any], branch: str, question: str | None, max_claims: int | None,
                      corpus: _Corpus, cfg: dict[str, Any]) -> tuple[list[Defect], list[dict[str, Any]], bool, dict[str, str]]:
    """Every content check on one evidence packet (no file comparison)."""
    defects, good, fatal, hashes = _check_citations(out, corpus, cfg)
    rules = dict((cfg.get("branch_rules") or {}).get(branch) or {})
    claims = [c for c in out.get("claims") or [] if isinstance(c, dict)]
    sources = [s for s in out.get("sources") or [] if isinstance(s, dict)]
    asked = question if question is not None else str(out.get("question") or "")

    if question is not None and R.normalise(out.get("question")) != R.normalise(question):
        defects.append(_d(
            "QUESTION_MISMATCH", "question",
            f"the packet answers '{_cut(out.get('question'), 60)}' but the run asks '{_cut(question, 60)}'",
            "Copy the run's question into `question` unchanged and answer that question.",
        ))
    if branch and str(out.get("branch") or "") != branch:
        defects.append(_d("BRANCH_MISMATCH", "branch", f"the packet is labelled '{out.get('branch')}' but node '{branch}' produced it",
                          f"Set `branch` to '{branch}'."))
    stance = rules.get("required_stance")
    if stance:
        for c in claims:
            if c.get("stance") != stance:
                defects.append(_d(
                    "STANCE_INVALID", f"claims/{c.get('id')}/stance",
                    f"claim {c.get('id')} of the {branch} branch has stance '{c.get('stance')}', expected '{stance}'",
                    f"Set the stance of claim {c.get('id')} to '{stance}', or delete the claim if it is not counter-evidence.",
                ))

    gaps = [g for g in out.get("gaps") or [] if str(g).strip()]
    extra_vocab = {str(w).lower() for w in cfg.get("gap_vocabulary") or []}
    for i, gap in enumerate(out.get("gaps") or []):
        problems = R.gap_problems(gap, asked, extra_vocab)
        if problems:
            defects.append(_d(
                "GAP_NOT_MEANINGFUL", f"gaps/{i}", f"gap '{_cut(gap, 60)}': {'; '.join(problems)}",
                "State in one plain sentence which part of the question the sources do not establish, using the "
                "question's own words (for example: 'The retrieved sources contain no statement that addresses "
                "the question: <question>'). A gap may not introduce facts or figures.",
            ))
    min_claims = int(cfg["min_claims"])
    if len(good) < min_claims and not gaps and not fatal:
        defects.append(_d(
            "EVIDENCE_INSUFFICIENT", "claims",
            f"{len(good)} verified claim(s), {min_claims} required, and `gaps` does not explain what is missing",
            f"Either extract at least {min_claims} claim(s) with verbatim quotes from the sources, or add a `gaps` "
            "entry that says what the sources do not establish. Never invent a claim to fill the gap.",
        ))

    relevant = R.relevant_sentences(asked, sources)
    _, names = R.question_terms(asked)
    quotes = [R.normalise(c.get("quote")) for c in claims]
    conflict_sentences: list[dict[str, Any]] = []
    if rules.get("require_conflicts"):
        in_pair = sorted({i for pair in R.conflict_pairs(relevant, names) for i in pair})
        conflict_sentences = [relevant[i] for i in in_pair]
        for item in conflict_sentences:
            if not any(item["sentence"] in q for q in quotes):
                defects.append(_d(
                    "CONFLICT_UNREPORTED", f"sources/{item['source_id']}",
                    f"source {item['source_id']} says '{_cut(item['sentence'], 80)}', which gives a different figure "
                    "than another retrieved source for the same quantity, and no claim reports it",
                    f"Add a claim with stance 'contradicts' that cites {item['source_id']} and quotes exactly: "
                    f"\"{item['sentence']}\". Report each side of a disagreement as its own claim.",
                ))
    if rules.get("require_relevant_claims") and not claims and relevant:
        first = relevant[0]
        defects.append(_d(
            "EVIDENCE_SUPPRESSED", "claims",
            f"the packet has no claim, but {len(relevant)} retrieved sentence(s) address the question, e.g. "
            f"'{_cut(first['sentence'], 80)}' in {first['source_id']}",
            f"Add claims for the sentences that address the question, starting with a claim that cites "
            f"{first['source_id']} and quotes exactly: \"{first['sentence']}\".",
        ))
    limit = cfg.get("max_claims") if cfg.get("max_claims") is not None else max_claims
    if limit is not None:
        allowed = max(int(limit), len(conflict_sentences))  # a conflicting pair is never split by the limit
        if len(claims) > allowed:
            defects.append(_d(
                "TOO_MANY_CLAIMS", "claims", f"the packet has {len(claims)} claims; the run allows {allowed}",
                f"Keep the {allowed} claims that matter most for the question and delete the rest.",
            ))
    texts = [(f"claims/{c.get('id')}/text", str(c.get("text") or "")) for c in claims]
    texts += [(f"gaps/{i}", str(g)) for i, g in enumerate(out.get("gaps") or [])]
    defects += _banned_defects(texts, cfg)
    return defects, good, fatal, hashes


def _review_defects(out: dict[str, Any], findings: list[Any]) -> list[Defect]:
    """While a packet is reworked after the fidelity review: every finding must be resolved.

    A finding names a quote and the words of it that the claim left out. It is resolved when every
    claim that still uses that quote has those words in its text (or the quote is no longer used;
    the recall rules decide separately whether dropping it is allowed).
    """
    defects: list[Defect] = []
    claims = [c for c in out.get("claims") or [] if isinstance(c, dict)]
    for f in findings or []:
        if not isinstance(f, dict):
            continue
        quote, missing = R.normalise(f.get("quote")), R.fold(f.get("evidence"))
        if not quote or not missing:
            continue
        for c in claims:
            if R.normalise(c.get("quote")) == quote and missing not in R.fold(c.get("text")):
                defects.append(_d(
                    "REVIEW_FINDING_UNRESOLVED", f"claims/{c.get('id')}/text",
                    f"the reviewer found that this claim leaves out \"{_cut(f.get('evidence'), 80)}\" from its quote, "
                    "and the text still leaves it out",
                    f"Put the words \"{_cut(f.get('evidence'), 80)}\" back into the text of claim {c.get('id')}, "
                    "or use the whole quote as the text.",
                ))
    return defects


def _max_claims(ctx: HookContext) -> int | None:
    value = _run_inputs(ctx).get("max_claims")
    try:
        return max(1, int(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def check_evidence(ctx: HookContext, cfg: dict[str, Any]) -> GateVerdict:
    out = ctx.output
    what = f"evidence packet of '{ctx.node_id or 'node'}'"
    schema = _schema_defects(EvidencePacket, out, what)
    if schema:
        return _verdict(schema, fatal=False, what=what)
    corpus = _Corpus(_corpus_root(ctx, cfg), cfg["exclude_sources"])
    inputs = _run_inputs(ctx)
    question = str(inputs["question"]) if inputs.get("question") is not None else None
    defects, good, fatal, hashes = _evidence_defects(out, ctx.node_id, question, _max_claims(ctx), corpus, cfg)
    defects += _review_defects(out, ctx.extra.get("review_findings") or [])

    if cfg["require_artifact_match"] and ctx.workspace:
        rel = cfg.get("artifact_path") or next(iter(ctx.artifacts.values()), None)
        if rel:
            on_disk, err = _load_json(_workspace_file(Path(ctx.workspace).resolve(), str(rel)))
            if err:
                defects.append(_d("ARTIFACT_MISSING", str(rel), f"evidence file '{rel}': {err}",
                                  f"Write the evidence packet as JSON to '{rel}' with the write_file tool."))
            elif on_disk != out:
                defects.append(_d(
                    "ARTIFACT_MISMATCH", str(rel), f"'{rel}' on disk differs from the packet the worker returned",
                    f"Write exactly the returned packet to '{rel}' (same claims, sources and gaps).",
                ))
    gaps = [g for g in out.get("gaps") or [] if str(g).strip()]
    return _verdict(defects, fatal=fatal, what=what, verified_claims=len(good), gaps=len(gaps),
                    corpus_dir=str(corpus.root), corpus_files=hashes)


# --------------------------------------------------------------------------- #
# the brief (synthesize)
# --------------------------------------------------------------------------- #


def _statements(block: str) -> list[str]:
    """Sentences of a block, with a fragment made only of markers attached to the sentence before it."""
    out: list[str] = []
    for part in R.split_sentences(block):
        if out and not R.MARKER_RE.sub("", part).strip(" .;,"):
            out[-1] = out[-1] + " " + part
        else:
            out.append(part)
    return out


def _check_body(body: str, title: str, question: str, audience: str, claims: list[dict[str, Any]],
                sources: list[dict[str, Any]], caveats: list[str]) -> list[Defect]:
    """Structural rules of the brief. They hold for the rendered body and are what remains when
    ``require_rendered_body`` is switched off for a pack whose model writes prose.

    No raw HTML, no code fences, only the fixed headings, template text in the template sections,
    and in the evidence sections every sentence / bullet / table row carries the marker of a claim
    and says no more than the claims it cites. Counter-evidence stands, with its own words, in its
    own section.
    """
    defects: list[Defect] = []
    by_id = {str(c.get("id")): c for c in claims}
    rendered = {R.normalise(R.claim_line(c)[2:]): str(c.get("id")) for c in claims}
    allowed_sections = {s.casefold(): s for s in R.SECTIONS}
    template = {
        R.SECTION_SCOPE: {R.normalise(x) for x in R.scope_lines(question, audience, len(claims), len(sources))},
        R.SECTION_CAVEATS: {R.normalise(c) for c in (caveats or [R.NO_CAVEATS])},
        R.SECTION_SOURCES: {R.normalise(R.source_line(s)) for s in sources},
    }
    section: str | None = None
    seen_sections: set[str] = set()
    seen_title = False
    chunks: list[tuple[str | None, int, list[str]]] = []  # (section, first line number, raw lines)
    cited_anywhere: set[str] = set()
    shown_adverse: set[str] = set()

    for no, line in enumerate(str(body or "").splitlines(), 1):
        s = line.strip()
        if _HTML_RE.search(line):
            defects.append(_d("RAW_HTML", f"body_markdown:line {no}", f"line {no} contains raw HTML or an HTML comment",
                              f"Delete the HTML on line {no}; the brief is plain markdown and nothing in it may be hidden."))
            continue
        if s.startswith(("```", "~~~")):
            defects.append(_d("CODE_FENCE", f"body_markdown:line {no}", f"line {no} opens or closes a fenced code block",
                              f"Delete the code fence on line {no}; statements may not be placed in code blocks."))
            continue
        heading = _HEADING_RE.match(s) if s.startswith("#") else None
        if heading:
            level, text = len(heading.group(1)), R.normalise(heading.group(2))
            if level == 1 and not seen_title and not chunks and section is None and text == R.normalise(title):
                seen_title = True
            elif level == 2 and text.casefold() in allowed_sections and text.casefold() not in seen_sections:
                section = allowed_sections[text.casefold()]
                seen_sections.add(text.casefold())
            else:
                defects.append(_d(
                    "HEADING_NOT_ALLOWED", f"body_markdown:line {no}",
                    f"line {no} ('{_cut(s, 60)}') is not the title line or one of the section headings",
                    f"Delete the heading on line {no}. Allowed: '# <title>' as the first line, then each of "
                    f"{', '.join('## ' + x for x in R.SECTIONS)} at most once. A heading may not carry a statement.",
                ))
            continue
        if chunks and chunks[-1][0] == section and chunks[-1][1] + len(chunks[-1][2]) == no:
            chunks[-1][2].append(line)
        else:
            chunks.append((section, no, [line]))

    for sec, first_no, lines in chunks:
        offset = 0
        for raw in R.raw_blocks("\n".join(lines)):
            # line number of this block inside the chunk (best effort: first line that matches)
            first_line = raw.splitlines()[0]
            for k in range(offset, len(lines)):
                if lines[k] == first_line:
                    offset = k
                    break
            no = first_no + offset
            offset += 1
            text = R._block_text(raw) if not raw.strip().startswith("|") else R.normalise(raw.strip().strip("|"))
            if not R.word_count(text):
                continue  # table separator rows, stray punctuation
            markers = R.MARKER_RE.findall(text)
            cited_anywhere.update(markers)
            if sec in template:
                if text not in template[sec]:
                    defects.append(_d(
                        "UNCITED_STATEMENT", f"body_markdown:line {no}",
                        f"line {no} ('{_cut(text, 70)}') is not template text of the '{sec}' section",
                        f"Delete line {no}. The '{sec}' section holds only generated lines; a statement belongs "
                        f"under '{R.SECTION_FINDINGS}' or '{R.SECTION_ADVERSE}' with the marker of its claim.",
                    ))
                continue
            for marker in sorted(set(markers) - set(by_id)):
                defects.append(_d(
                    "MARKER_UNKNOWN", f"body_markdown:line {no}", f"line {no} cites [{marker}], which is not one of the brief's claims",
                    f"Remove [{marker}] or cite an existing claim ({', '.join(sorted(by_id)) or 'there are none'}).",
                ))
            if sec == R.SECTION_FINDINGS or sec is None:
                for m in markers:
                    if by_id.get(m, {}).get("stance") == "contradicts":
                        defects.append(_d(
                            "CONTRADICTION_UNADDRESSED", f"body_markdown:line {no}",
                            f"line {no} presents counter-evidence [{m}] outside the '{R.SECTION_ADVERSE}' section",
                            f"Move the bullet for [{m}] under '## {R.SECTION_ADVERSE}'.",
                        ))
            if text in rendered:  # exactly a rendered claim line: by construction no more than the claim
                if sec == R.SECTION_ADVERSE:
                    shown_adverse.add(rendered[text])
                continue
            for sentence in _statements(text):
                ids = [m for m in R.MARKER_RE.findall(sentence) if m in by_id]
                if not R.MARKER_RE.search(sentence):
                    defects.append(_d(
                        "UNCITED_STATEMENT", f"body_markdown:line {no}",
                        f"line {no} ('{_cut(sentence, 70)}') makes a statement without a [C#] marker",
                        f"End every sentence, bullet and table row on line {no} with the marker of the claim that "
                        "supports it (e.g. [C1]), or delete it.",
                    ))
                    continue
                if not ids:
                    continue
                material = " ".join(f"{by_id[m].get('text')} {by_id[m].get('quote')}" for m in ids)
                bare = R.MARKER_RE.sub(" ", sentence)
                reasons = R.exceeds(bare, by_id[ids[0]].get("quote")) if len(ids) == 1 else [
                    r for r in R.exceeds(bare, material) if "order" not in r and "negation" not in r]
                if reasons:
                    defects.append(_d(
                        "STATEMENT_EXCEEDS_CLAIMS", f"body_markdown:line {no}",
                        f"line {no} ('{_cut(sentence, 70)}') says more than {', '.join('[' + m + ']' for m in ids)}: "
                        f"{'; '.join(reasons)}",
                        f"Replace the sentence on line {no} by the text of the claim(s) it cites, unchanged.",
                    ))
                if sec == R.SECTION_ADVERSE:
                    for m in ids:
                        c = by_id[m]
                        if R.normalise(c.get("text")) in sentence or R.normalise(c.get("quote")) in sentence:
                            shown_adverse.add(m)

    for cid, claim in by_id.items():
        if claim.get("stance") == "contradicts" and cid not in shown_adverse:
            defects.append(_d(
                "CONTRADICTION_UNADDRESSED", f"claims/{cid}",
                f"counter-evidence [{cid}] ('{_cut(claim.get('text'), 60)}') is not shown, in its own words, under "
                f"'{R.SECTION_ADVERSE}' in the body",
                f"Add the bullet '{R.claim_line(claim)}' under '## {R.SECTION_ADVERSE}'. A marker in a caveat, a "
                "heading or a comment does not surface counter-evidence; the reader must see the statement.",
            ))
        elif cid not in cited_anywhere:
            defects.append(_d(
                "CLAIM_UNUSED", f"claims/{cid}", f"claim {cid} is listed but never cited in the brief",
                f"Cite [{cid}] where the brief relies on it, or drop claim {cid} from the list.", Severity.WARNING,
            ))
    return defects


def _upstream_packets(ctx: HookContext, cfg: dict[str, Any], corpus: _Corpus, question: str | None
                      ) -> tuple[dict[str, dict[str, Any]], list[Defect]]:
    """The accepted upstream evidence packets, keyed by branch.

    Normal case: pinned by the runtime in ``ctx.extra["upstream"]``; the workspace copies must equal
    them. Standalone (no runtime): read from the workspace and fully re-verified here.
    """
    defects: list[Defect] = []
    ws = Path(ctx.workspace).resolve() if ctx.workspace else None
    pinned = ctx.extra.get("upstream")
    if isinstance(pinned, dict) and pinned:
        # only evidence packets: the fidelity review is upstream of the brief too, but it is not evidence
        packets = {str(k): v for k, v in pinned.items() if isinstance(v, dict) and "claims" in v}
        if ws is not None:
            for rel in cfg["evidence_files"] or []:
                branch = Path(str(rel)).stem
                if branch not in packets:
                    continue
                on_disk, err = _load_json(_workspace_file(ws, str(rel)))
                if err is None and on_disk != packets[branch]:
                    defects.append(_d(
                        "UPSTREAM_TAMPERED", str(rel),
                        f"'{rel}' in the workspace differs from the output node '{branch}' was accepted with",
                        f"'{rel}' belongs to node '{branch}' and may not be changed by another node; the run must "
                        "be resumed from that node.",
                    ))
        return packets, defects
    packets = {}
    for rel in cfg["evidence_files"] or []:
        branch = Path(str(rel)).stem
        data, err = _load_json(_workspace_file(ws, str(rel))) if ws is not None else (None, "no workspace")
        if err or not isinstance(data, dict):
            defects.append(_d(
                "ARTIFACT_MISSING", str(rel), f"upstream evidence file '{rel}': {err or 'not a JSON object'}",
                f"'{rel}' is written by an upstream node; it must exist before the brief can be verified.",
            ))
            continue
        schema = _schema_defects(EvidencePacket, data, f"upstream packet '{rel}'")
        found = schema or _evidence_defects(data, branch, question, None, corpus, cfg)[0]
        for d in found:
            if d.severity == Severity.ERROR:
                defects.append(d.model_copy(update={"location": f"{rel}#{d.location}",
                                                    "message": f"upstream packet '{rel}' does not verify: {d.message}"}))
        if not schema:
            packets[branch] = data
    return packets, defects


def check_draft(ctx: HookContext, cfg: dict[str, Any]) -> GateVerdict:
    out = ctx.output
    what = "brief"
    schema = _schema_defects(DraftArtifact, out, what)
    if schema:
        return _verdict(schema, fatal=False, what=what)
    corpus = _Corpus(_corpus_root(ctx, cfg), cfg["exclude_sources"])
    defects, good, fatal, hashes = _check_citations(out, corpus, cfg)

    ws = Path(ctx.workspace).resolve() if ctx.workspace else None
    ev_rel = str(cfg.get("evidence_path") or ctx.artifacts.get("evidence") or "evidence.json")
    on_disk, disk_err = _load_json(_workspace_file(ws, ev_rel)) if ws is not None else (None, "no workspace")
    inputs = _run_inputs(ctx)
    pinned_inputs = inputs.get("question") is not None
    record = on_disk if isinstance(on_disk, dict) else {}
    question = str(inputs["question"]) if pinned_inputs else str(record.get("question") or "")
    audience = str(inputs.get("audience") or "") if pinned_inputs else str(record.get("audience") or "")

    title = str(out.get("title") or "")
    body = str(out.get("body_markdown") or "")
    caveats = [str(c) for c in out.get("caveats") or []]
    claims = [c for c in out.get("claims") or [] if isinstance(c, dict)]
    sources = [s for s in out.get("sources") or [] if isinstance(s, dict)]

    # ---- upstream evidence: nothing invented, nothing altered, nothing adverse dropped ---- #
    packets, up_defects = _upstream_packets(ctx, cfg, corpus, question if pinned_inputs else None)
    defects += up_defects
    for branch, packet in packets.items():
        if R.normalise(packet.get("question")) != R.normalise(question):
            defects.append(_d(
                "QUESTION_MISMATCH", f"upstream/{branch}/question",
                f"the {branch} packet answers '{_cut(packet.get('question'), 60)}' but the brief is for '{_cut(question, 60)}'",
                "The evidence and the brief must answer the run's question; re-run the evidence nodes.",
            ))
    exp_claims, exp_sources, exp_gaps = R.merge_packets(packets)
    expected = {c["id"]: c for c in exp_claims}
    for claim in claims:
        cid = str(claim.get("id"))
        if cid not in expected:
            defects.append(_d(
                "CLAIM_NOT_IN_EVIDENCE", f"claims/{cid}",
                f"claim {cid} ('{_cut(claim.get('text'), 60)}') is not a claim of the merged upstream evidence",
                f"Delete claim {cid}; the brief may only select claims that the discover/challenge packets hold "
                f"({', '.join(expected) or 'there are none'}).",
            ))
            continue
        diff = [k for k in _CLAIM_KEYS if claim.get(k) != expected[cid].get(k)]
        if diff:
            defects.append(_d(
                "CLAIM_ALTERED", f"claims/{cid}",
                f"claim {cid} differs from the verified upstream claim in: {', '.join(diff)}",
                f"Use claim {cid} exactly as verified upstream; its {', '.join(diff)} may not be changed.",
            ))
    used = {str(c.get("id")) for c in claims}
    for cid, claim in expected.items():
        if claim["stance"] == "contradicts" and cid not in used:
            defects.append(_d(
                "CONTRADICTION_UNADDRESSED", f"claims/{cid}",
                f"counter-evidence {cid} ('{_cut(claim['text'], 70)}') was dropped from the brief",
                f"Include claim {cid} in the brief. Every claim with stance 'contradicts' must be included; "
                "counter-evidence is surfaced, never omitted.",
            ))
    if exp_claims and not claims and not fatal:
        defects.append(_d(
            "EVIDENCE_INSUFFICIENT", "claims", "the upstream packets contain verified claims but the brief uses none",
            f"Build the brief from the verified upstream claims ({', '.join(expected)}).",
        ))
    elif not claims and not cfg["allow_empty_brief"]:
        defects.append(_d(
            "EVIDENCE_INSUFFICIENT", "claims", "the brief has no claims and this contract does not accept an empty brief",
            "No evidence supports an answer; a human must widen the corpus or change the question.",
        ))
    want_sources = R.sources_for([expected[c] for c in expected if c in used], exp_sources)
    if sources != want_sources:
        defects.append(_d(
            "SOURCES_MISMATCH", "sources",
            f"the brief lists sources {[s.get('id') for s in sources]}; its claims cite exactly "
            f"{[s['id'] for s in want_sources]} of the upstream sources (and they must be unchanged)",
            "List exactly the upstream sources that the brief's claims cite, unchanged and in upstream order.",
        ))

    # ---- caveats are derived, not written ---------------------------------- #
    want_caveats = R.expected_caveats(question, claims, sources, exp_gaps)
    for c in want_caveats:
        if c not in caveats:
            code = ("GAP_NOT_STATED" if c == R.NO_EVIDENCE else "GAP_DROPPED" if c.startswith("Evidence gap (")
                    else "CONTRADICTION_UNADDRESSED")
            defects.append(_d(code, "caveats", f"the caveats lack: '{_cut(c, 110)}'",
                              f"Add this caveat word for word: \"{c}\"."))
    for i, c in enumerate(caveats):
        if c not in want_caveats:
            defects.append(_d(
                "CAVEAT_NOT_DERIVED", f"caveats/{i}", f"caveat '{_cut(c, 80)}' is not derived from the claims and gaps",
                f"Delete caveat #{i + 1}. Caveats are generated from the adverse claims and the upstream gaps.",
            ))
    if sorted(caveats) == sorted(want_caveats) and caveats != want_caveats:
        defects.append(_d("CAVEAT_NOT_DERIVED", "caveats", "the caveats are in a different order than derived",
                          "List the caveats in the derived order: conflicts, other adverse claims, gaps."))

    # ---- title and body ----------------------------------------------------- #
    problems = R.title_problems(title, question)
    if problems:
        defects.append(_d(
            "TITLE_UNSUPPORTED", "title", f"title '{_cut(title, 70)}': {'; '.join(problems)}",
            "Write a one-line title that only reuses words of the question (for example 'Verified brief: "
            "<question>'). The title may not state a result.",
        ))
    defects += _check_body(body, title, question, audience, claims, sources, caveats)
    if cfg["require_rendered_body"] and body != R.render_brief(title, question, audience, claims, sources, caveats):
        defects.append(_d(
            "BODY_NOT_RENDERED", "body_markdown",
            "body_markdown is not the deterministic rendering of the title, claims, caveats and sources",
            "Do not write the body: it is rendered by rules.render_brief from the selected claims. Return only "
            "the title and the claim ids.",
        ))
    defects += _banned_defects([("title", title)], cfg)

    # ---- the files on disk are the deliverable: they must be this output ---- #
    if cfg["require_artifact_match"] and ws is not None:
        brief_rel = str(cfg.get("brief_path") or ctx.artifacts.get("brief") or "brief.md")
        brief = _workspace_file(ws, brief_rel)
        if brief is None or not brief.is_file():
            defects.append(_d("ARTIFACT_MISSING", brief_rel, f"'{brief_rel}' does not exist in the workspace",
                              f"Write body_markdown to '{brief_rel}' with the write_file tool."))
        elif brief.read_bytes() != body.encode("utf-8"):
            defects.append(_d(
                "BRIEF_MISMATCH", brief_rel, f"'{brief_rel}' on disk differs from the output's body_markdown",
                f"Write exactly body_markdown to '{brief_rel}'; the reviewed text and the delivered file must be identical.",
            ))
        if disk_err or not isinstance(on_disk, dict):
            defects.append(_d("ARTIFACT_MISSING", ev_rel, f"'{ev_rel}': {disk_err or 'not a JSON object'}",
                              f"Write the evidence record as JSON to '{ev_rel}' with the write_file tool."))
        else:
            want = R.evidence_record(question, audience, out, exp_gaps)
            diff = sorted(k for k in set(want) | set(on_disk) if on_disk.get(k, _MISSING) != want.get(k, _MISSING))
            if diff:
                defects.append(_d(
                    "ARTIFACT_MISMATCH", ev_rel, f"'{ev_rel}' differs from the record the output implies in: {', '.join(diff)}",
                    f"Write rules.evidence_record(...) to '{ev_rel}' unchanged; no key may be added, dropped or edited.",
                ))
    return _verdict(defects, fatal=fatal, what=what, verified_claims=len(good), cited_claims=len(used & set(expected)),
                    counter_evidence=sum(1 for c in exp_claims if c["stance"] == "contradicts"),
                    upstream="pinned" if isinstance(ctx.extra.get("upstream"), dict) and ctx.extra.get("upstream") else "workspace",
                    corpus_dir=str(corpus.root), corpus_files=hashes)


_MISSING = object()


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #


def gate(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    """Python gate entry point: ``gate(ctx, config) -> GateVerdict``."""
    global R
    R = _load("rules.py")  # content-addressed: picks up an edited rules.py, costs one hash otherwise
    cfg = _config(config)
    kind = cfg.get("kind")
    if kind is None:
        kind = "draft" if isinstance(ctx.output, dict) and "body_markdown" in ctx.output else "evidence"
    if kind == "draft":
        return check_draft(ctx, cfg)
    if kind == "evidence":
        return check_evidence(ctx, cfg)
    raise ValueError(f"verify_claims: config.kind must be 'evidence' or 'draft', got {kind!r}")


def verify_workspace(workspace: Path, *, workflow_dir: Path | None = None, config: dict[str, Any] | None = None) -> GateVerdict:
    """Verify every evidence packet and the brief found in a finished workspace (no runtime needed)."""
    workspace = Path(workspace).resolve()
    wf = Path(workflow_dir).resolve() if workflow_dir else Path(__file__).resolve().parent.parent
    cfg = _config(config)
    verdicts: list[GateVerdict] = []

    def ctx(node: str, output: Any, artifacts: dict[str, str]) -> HookContext:
        return HookContext(event=HookEvent.PRE_STOP, node_id=node, workspace=str(workspace), workflow_dir=str(wf),
                           output=output, artifacts=artifacts)

    for rel in cfg["evidence_files"] or []:
        data, err = _load_json(_workspace_file(workspace, str(rel)))
        if err is None:
            verdicts.append(gate(ctx(Path(str(rel)).stem, data, {"evidence": str(rel)}), {**(config or {}), "kind": "evidence"}))
    ev_rel = str(cfg.get("evidence_path") or "evidence.json")
    data, err = _load_json(_workspace_file(workspace, ev_rel))
    if err is None and isinstance(data, dict):
        draft = {k: data.get(k) for k in ("title", "body_markdown", "claims", "sources", "caveats") if k in data}
        verdicts.append(gate(
            ctx("synthesize", draft, {"brief": str(cfg.get("brief_path") or "brief.md"), "evidence": ev_rel}),
            {**(config or {}), "kind": "draft"}))
    else:
        # A workspace without the final record is not a finished run (a blocked run's rejected files are moved
        # away by the runtime): intact evidence packets alone must never make the check pass.
        verdicts.append(GateVerdict.deny(gate=GATE_NAME, reason=f"no brief to verify in {workspace}", defects=[_d(
            "ARTIFACT_MISSING", ev_rel, f"'{ev_rel}': {err or 'not a JSON object'}; the workspace holds no accepted brief",
            "Run the workflow to an accepted state first, or pass the path of a run's workspace directory.")]))
    merged = GateVerdict.merge(verdicts)
    merged.gate = GATE_NAME
    return merged


def _parse_config(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    text = Path(raw[1:]).read_text(encoding="utf-8") if raw.startswith("@") else raw
    data = json.loads(text)
    if not isinstance(data, dict):
        raise TypeError("--config must be a JSON object")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="verify_claims", description="Deterministic citation and evidence gate.")
    parser.add_argument("workspace", nargs="?", help="workspace directory of a run (standalone mode)")
    parser.add_argument("--hook", action="store_true", help="command-gate mode: HookContext JSON on stdin")
    parser.add_argument("--workflow-dir", help="workflow pack directory (default: the parent of evals/)")
    parser.add_argument("--corpus", help="corpus directory (overrides config and environment)")
    parser.add_argument("--config", help="gate config as a JSON object, or @file.json")
    args = parser.parse_args(argv)
    try:
        config = _parse_config(args.config)
        if args.corpus:
            config["corpus_dir"] = str(Path(args.corpus).resolve())
        if args.hook:
            payload = json.loads(sys.stdin.read() or "{}")
            config = {**(payload.pop("config", None) or {}), **config}
            payload.pop("hook_event_name", None)
            verdict = gate(HookContext.model_validate(payload), config)
            print(json.dumps(verdict.model_dump(mode="json")))
            return 0  # command-gate protocol: exit 0, the decision is in the JSON
        if not args.workspace:
            parser.error("give a workspace directory, or use --hook")
        verdict = verify_workspace(Path(args.workspace), workflow_dir=Path(args.workflow_dir) if args.workflow_dir else None,
                                   config=config)
    except Exception as exc:  # noqa: BLE001 - fail closed, and say why in the same JSON shape
        verdict = GateVerdict.deny(gate=GATE_NAME, reason=f"gate error: {type(exc).__name__}: {exc}", defects=[_d(
            "GATE_ERROR", GATE_NAME, f"{type(exc).__name__}: {exc}", "Fix the gate invocation; this is not a content defect.")])
        print(json.dumps(verdict.model_dump(mode="json"), indent=2))
        return 2
    print(json.dumps(verdict.model_dump(mode="json"), indent=2))
    return 0 if verdict.allowed else 1


if __name__ == "__main__":
    sys.exit(main())
