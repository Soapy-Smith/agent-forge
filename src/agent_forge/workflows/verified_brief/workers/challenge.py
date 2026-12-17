"""Branch B - challenge: the adversarial verifier.

Looks for what the straightforward answer leaves out: sources that disagree with each other,
restatements, exclusions, risks. Retrieval adds a fixed adversarial query to the question so
this branch sees material the discover branch may not rank highly. Runs in parallel with
``discover``; writes ``evidence/challenge.json``.

The gate holds this branch to a recall rule a model cannot talk its way around: when two
retrieved sentences from different files give different figures for the same quantity, both
must be reported (``CONFLICT_UNREPORTED``).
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


ARTIFACT = "evidence/challenge.json"

# Deterministic query expansion: words that tend to appear where a source qualifies or disputes a figure.
ADVERSARIAL_TERMS = (
    "restated overstated unaudited preliminary excludes dispute risk concentration decline delay "
    "shortfall however concern correction"
)

INSTRUCTIONS = """TASK: challenge - counter-evidence. You are the adversarial reviewer.
Find evidence in SOURCES that contradicts, qualifies or undermines the straightforward answer to `question`:
- two sources that give different figures for the same quantity: report EACH side as its own claim (the checker
  detects such pairs itself and rejects a packet that leaves one out);
- restatements, corrections, exclusions, unaudited or preliminary figures;
- risks or dependencies that bear directly on the question.

Output one EvidencePacket JSON object:
- question: copy it. branch: "challenge".
- claims: up to `max_claims`, each with id ("C1", ...), quote (one or more COMPLETE sentences copied
  character-for-character from a source's excerpt, at least 5 words), text (the quote itself, or a shortened
  version that adds no word, no figure and no negation and keeps the quote's word order), source_ids, stance
  "contradicts" (always), confidence (0 to 1). One claim per quote.
- sources: leave empty; the runtime attaches the retrieved sources.
- gaps: if the sources contain no counter-evidence, return no claims and say so in one plain sentence in the
  question's own words (e.g. "No counter-evidence bearing on the question was found in the retrieved sources:
  <question>"). Do not manufacture doubt."""


async def run(ctx: WorkerContext) -> EvidencePacket:
    common = _load("common.py")
    question = common.run_inputs(ctx)["question"]
    return await common.gather_evidence(
        ctx, branch="challenge", queries=[f"{question} {ADVERSARIAL_TERMS}", question],
        instructions=INSTRUCTIONS, artifact=ARTIFACT,
    )
