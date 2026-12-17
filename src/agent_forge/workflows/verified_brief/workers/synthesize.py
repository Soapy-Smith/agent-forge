"""Synthesize: merge both evidence packets into one bounded, fully cited brief.

The brief is rendered, not written. Deterministic code (``evals/rules.py``) merges and renumbers
the verified claims, derives the caveats and renders ``brief.md``. The model decides two things:
the title and which verified claims the brief uses, in which order (``common.BriefPlan``). A claim
id the model invents is dropped here; a title that states a result, or counter-evidence the model
left out, is not repaired here - the gate rejects it (``TITLE_UNSUPPORTED``,
``CONTRADICTION_UNADDRESSED``) and the defect comes back as a work order.

Writes ``brief.md`` (the body) and ``evidence.json`` (the brief with its claims and sources).
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

from agent_forge.runtime.types import DraftArtifact, EvidencePacket, WorkerContext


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


BRIEF = "brief.md"
EVIDENCE = "evidence.json"
BRANCHES = ("discover", "challenge")

INSTRUCTIONS = """TASK: synthesize - plan the brief for `audience` that answers `question`, using only CLAIMS.
CLAIMS are already verified against the sources. You do not write the brief: the runtime renders it from the
claims you select (one bullet per claim, with its marker), derives the caveats and lists the sources.

Output one JSON object with exactly two keys:
- title: one line that only reuses words of the question (for example "Verified brief: <question>"). The title
  may not state a result or a figure.
- claim_ids: the ids of the claims to include, in the order they should appear. You MUST include every claim
  whose stance is "contradicts". Leave out a supporting claim only if it does not help answer the question.
If CLAIMS is empty, return an empty claim_ids list; the runtime states the evidence gap."""


async def run(ctx: WorkerContext) -> DraftArtifact:
    common = _load("common.py")
    rules = common.load_rules()
    params = common.run_inputs(ctx)
    upstream = {}
    for branch in BRANCHES:
        if ctx.inputs.get(branch) is not None:
            EvidencePacket.model_validate(ctx.inputs[branch])  # typed edge: fail loudly on a malformed packet
            upstream[branch] = ctx.inputs[branch]
    claims, sources, gaps = rules.merge_packets(upstream)

    payload = common.task_payload(
        ctx, "synthesize", question=params["question"], audience=params["audience"], claims=claims,
        sources=[{k: s[k] for k in ("id", "title", "url")} for s in sources], upstream_gaps=gaps,
    )
    response = await ctx.llm.complete(
        role=ctx.role, messages=common.build_messages(ctx, INSTRUCTIONS, payload), response_model=common.BriefPlan,
        node_id=ctx.node_id,
    )
    plan = response.parsed

    verified = {c["id"]: c for c in claims}
    chosen = [verified[cid] for cid in dict.fromkeys(plan.claim_ids) if cid in verified]  # unknown ids are dropped
    used_sources = rules.sources_for(chosen, sources)
    caveats = rules.expected_caveats(params["question"], chosen, used_sources, gaps)
    body = rules.render_brief(plan.title, params["question"], params["audience"], chosen, used_sources, caveats)
    draft = DraftArtifact(title=plan.title, body_markdown=body, claims=chosen, sources=used_sources, caveats=caveats)

    await common.call(ctx, "write_file", {"path": BRIEF, "content": body})
    record = rules.evidence_record(params["question"], params["audience"], draft.model_dump(mode="json"), gaps)
    await common.write_json(ctx, EVIDENCE, record)
    return draft
