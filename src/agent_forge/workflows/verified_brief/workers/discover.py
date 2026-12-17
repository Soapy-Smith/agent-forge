"""Branch A - discover: gather the evidence that directly answers the question.

Retrieval is deterministic (search_corpus + read_file through the harness). The model only
proposes claims over the retrieved excerpts; each claim is a quote of whole sentences plus a
text that says no more than the quote. Runs in parallel with ``challenge``; writes
``evidence/discover.json``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

from agent_forge.runtime.types import EvidencePacket, WorkerContext


def _load(rel: str):
    """Load a sibling file as a module named after its content, at call time, so an edited
    ``common.py`` is never served stale in a long-lived process and two packs never share one."""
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


ARTIFACT = "evidence/discover.json"

INSTRUCTIONS = """TASK: discover - supporting evidence.
Extract up to `max_claims` claims from SOURCES that directly help answer `question`.

Output one EvidencePacket JSON object:
- question: copy it. branch: "discover".
- claims: each has id ("C1", "C2", ...), quote (one or more COMPLETE sentences copied character-for-character
  from a source's excerpt, at least 5 words), text (the quote itself, or a shortened version that adds no word,
  no figure and no negation and keeps the quote's word order), source_ids (ids of the sources that contain the
  quote), stance ("supports", or "neutral" for background), confidence (0 to 1). One claim per quote.
- sources: leave empty; the runtime attaches the retrieved sources.
- gaps: what the question asks that the sources do not establish, one plain sentence each, in the question's own
  words (e.g. "The retrieved sources contain no statement that addresses the question: <question>"). A gap may
  not introduce a fact or a figure. If a source sentence addresses the question, it must be a claim, not a gap."""


async def run(ctx: WorkerContext) -> EvidencePacket:
    common = _load("common.py")
    question = common.run_inputs(ctx)["question"]
    return await common.gather_evidence(
        ctx, branch="discover", queries=[question], instructions=INSTRUCTIONS, artifact=ARTIFACT
    )
