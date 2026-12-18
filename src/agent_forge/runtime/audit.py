"""Layer 6: audit - trace summaries, the human approval package and the recorded decision.

The approval package is the product a reviewer signs: everything needed to decide
(artifact, claim -> quote -> source traceability, what the gates said, what is still
unresolved, what it cost, whether the trace and the immutable evaluation files are
intact) in one markdown file, with a machine-readable JSON twin. `record_decision`
binds the reviewer's decision to the sha256 of the package they saw and to the
workspace HEAD.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_forge.runtime.memory import DecisionLog, Proposals, settle_run_memory
from agent_forge.runtime.state import (
    RunStore,
    atomic_write_text,
    file_sha256,
    now_iso,
    read_trace,
    verify_trace,
)
from agent_forge.runtime.types import Contract, WorkflowSpec

__all__ = [
    "REDACTED",
    "GateFinal",
    "NodeSummary",
    "TraceSummary",
    "build_approval_package",
    "record_decision",
    "redact",
    "summarize_trace",
]

REDACTED = "[REDACTED]"
MAX_INLINE_BYTES = 20_000  # per artifact rendered inline
MAX_DIFF_CHARS = 20_000
MAX_CELL_CHARS = 300


# --------------------------------------------------------------------------- #
# redaction
# --------------------------------------------------------------------------- #


def redact(obj: Any, patterns: list[str]) -> Any:
    """Return a copy of `obj` with every regex match in every string replaced by "[REDACTED]".

    Walks nested dicts / lists / tuples (tuples become lists). Dict keys and non-string
    scalars are left untouched. An invalid pattern raises `re.error` (fail loudly: a
    silently ignored redaction rule is a leak).
    """
    compiled = [re.compile(p) for p in patterns or []]
    if not compiled:
        return obj

    def scrub(value: Any) -> Any:
        if isinstance(value, str):
            for rx in compiled:
                value = rx.sub(REDACTED, value)
            return value
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [scrub(v) for v in value]
        return value

    return scrub(obj)


# --------------------------------------------------------------------------- #
# trace summary
# --------------------------------------------------------------------------- #


class GateFinal(BaseModel):
    """The last verdict a gate gave for one (event, gate, node_id)."""

    event: str = ""
    gate: str = ""
    node_id: str = ""
    decision: str = ""
    defect_codes: list[str] = Field(default_factory=list)
    attempt: int | None = None
    ts: str = ""
    verdicts: int = 1  # how many times this gate ran for this key


class NodeSummary(BaseModel):
    attempts: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0
    state: str = ""  # loop terminal state, else the graph's node.end status
    reason: str = ""


class TraceSummary(BaseModel):
    events: int = 0
    kinds: dict[str, int] = Field(default_factory=dict)
    llm_calls: int = 0
    llm_failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: int = 0
    tool_failures: int = 0
    gate_verdicts: dict[str, int] = Field(default_factory=dict)  # decision -> count
    gates: list[GateFinal] = Field(default_factory=list)  # final verdict per (event, gate, node_id)
    nodes: dict[str, NodeSummary] = Field(default_factory=dict)
    first_ts: str | None = None
    last_ts: str | None = None
    duration_s: float | None = None


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _tokens(ev: dict[str, Any]) -> tuple[int, int, int]:
    """(prompt, completion, total) from an llm.call event, tolerant of the field layout."""
    prompt = completion = total = 0
    for src in (ev, ev.get("usage"), ev.get("tokens")):
        if isinstance(src, dict):
            prompt = prompt or int(_num(src.get("prompt_tokens", src.get("prompt"))))
            completion = completion or int(_num(src.get("completion_tokens", src.get("completion"))))
            total = total or int(_num(src.get("total_tokens", src.get("total"))))
    if isinstance(ev.get("tokens"), (int, float)) and not isinstance(ev.get("tokens"), bool):
        total = total or int(ev["tokens"])
    return prompt, completion, total or prompt + completion


def _defect_codes(ev: dict[str, Any]) -> list[str]:
    for key in ("defect_codes", "defects", "codes"):
        value = ev.get(key)
        if isinstance(value, list):
            return [str(v.get("code", "")) if isinstance(v, dict) else str(v) for v in value]
    return []


def _parse_ts(ts: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(ts))
    except (TypeError, ValueError):
        return None


def summarize_trace(events: list[dict]) -> TraceSummary:
    """Fold a trace (list of event dicts, as returned by `read_trace`) into totals."""
    s = TraceSummary(events=len(events))
    finals: dict[tuple[str, str, str], GateFinal] = {}
    llm_cost: dict[str, float] = {}
    attempt_cost: dict[str, float] = {}
    requested = results = 0

    def node(ev: dict[str, Any]) -> NodeSummary | None:
        nid = ev.get("node_id")
        return s.nodes.setdefault(str(nid), NodeSummary()) if nid else None

    for ev in events:
        if not isinstance(ev, dict):
            continue
        kind = str(ev.get("kind", ""))
        s.kinds[kind] = s.kinds.get(kind, 0) + 1
        ts = ev.get("ts")
        if ts:
            s.first_ts = s.first_ts or str(ts)
            s.last_ts = str(ts)
        n = node(ev)

        if kind == "llm.call":
            s.llm_calls += 1
            if ev.get("ok") is False:
                s.llm_failures += 1
            p, c, t = _tokens(ev)
            s.prompt_tokens += p
            s.completion_tokens += c
            s.total_tokens += t
            cost = _num(ev.get("cost_usd"))
            s.cost_usd += cost
            if n is not None:
                n.llm_calls += 1
                nid = str(ev["node_id"])
                llm_cost[nid] = llm_cost.get(nid, 0.0) + cost
        elif kind == "tool.requested":
            requested += 1
            if n is not None:
                n.tool_calls += 1
        elif kind == "tool.result":
            results += 1
            if ev.get("ok") is False:
                s.tool_failures += 1
        elif kind == "gate.verdict":
            decision = str(ev.get("decision", ""))
            s.gate_verdicts[decision] = s.gate_verdicts.get(decision, 0) + 1
            key = (str(ev.get("event", "")), str(ev.get("gate", "")), str(ev.get("node_id") or ""))
            prior = finals.get(key)
            finals[key] = GateFinal(
                event=key[0], gate=key[1], node_id=key[2], decision=decision, defect_codes=_defect_codes(ev),
                attempt=ev.get("attempt") if isinstance(ev.get("attempt"), int) else None, ts=str(ts or ""),
                verdicts=(prior.verdicts + 1) if prior else 1,
            )
        elif kind == "loop.attempt.end" and n is not None:
            n.attempts = max(n.attempts + 1, int(_num(ev.get("attempt"))))
            nid = str(ev["node_id"])
            attempt_cost[nid] = attempt_cost.get(nid, 0.0) + _num(ev.get("cost_usd"))
        elif kind == "loop.terminal" and n is not None:
            n.state, n.reason = str(ev.get("state", "")), str(ev.get("reason", ""))
        elif kind == "node.end" and n is not None and not n.state:
            n.state = str(ev.get("status", ""))

    s.tool_calls = max(requested, results)
    s.cost_usd = round(s.cost_usd, 6)
    for nid, n in s.nodes.items():
        # llm.call events are the ground truth for spend; the loop's per-attempt delta is the fallback
        n.cost_usd = round(llm_cost[nid] if llm_cost.get(nid) else attempt_cost.get(nid, 0.0), 6)
    s.gates = list(finals.values())
    first, last = _parse_ts(s.first_ts), _parse_ts(s.last_ts)
    if first and last:
        s.duration_s = round((last - first).total_seconds(), 3)
    return s


# --------------------------------------------------------------------------- #
# markdown helpers
# --------------------------------------------------------------------------- #


def _cell(value: Any, limit: int = MAX_CELL_CHARS) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _fence(text: str, lang: str = "") -> str:
    ticks = "```"
    while ticks in text:
        ticks += "`"
    return f"{ticks}{lang}\n{text.rstrip()}\n{ticks}"


def _git(workspace: Path, *args: str) -> str | None:
    """stdout of a git command in the workspace, or None when git is missing / the command fails."""
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    try:
        out = subprocess.run(
            ["git", "-C", str(workspace), *args], check=False, capture_output=True, text=True, env=env,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _workspace_changes(workspace: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"available": False, "first": None, "head": None, "stat": "", "diff": "", "log": ""}
    if not (workspace / ".git").exists():
        info["note"] = "workspace is not a git repository (no checkpoints were taken)"
        return info
    head = _git(workspace, "rev-parse", "HEAD")
    roots = _git(workspace, "rev-list", "--max-parents=0", "HEAD")
    if not head or not roots:
        info["note"] = "git unavailable or the workspace has no commits"
        return info
    first = roots.split()[-1]
    info.update(available=True, first=first, head=head.strip())
    info["log"] = (_git(workspace, "log", "--oneline", "--no-decorate", "-n", "50") or "").strip()
    info["stat"] = (_git(workspace, "diff", "--stat", first, "HEAD") or "").strip()
    diff = _git(workspace, "diff", "--no-color", first, "HEAD") or ""
    if len(diff) > MAX_DIFF_CHARS:
        info["diff_truncated"] = len(diff)
        diff = diff[:MAX_DIFF_CHARS]
    info["diff"] = diff.strip()
    return info


def _render_artifact(workspace: Path, name: str, rel: str, description: str) -> tuple[str, dict[str, Any]]:
    meta: dict[str, Any] = {"name": name, "path": rel, "present": False}
    head = f"### {name} (`{rel}`)"
    if description:
        head += f"\n\n{description}"
    root = workspace.resolve()
    path = (root / rel).resolve()
    if root != path and root not in path.parents:
        return f"{head}\n\n**NOT RENDERED:** path escapes the workspace.", meta
    if not path.is_file():
        return f"{head}\n\n**MISSING:** required output was not produced.", meta
    size = path.stat().st_size
    meta.update(present=True, bytes=size, sha256=file_sha256(path))
    with open(path, "rb") as f:
        raw = f.read(MAX_INLINE_BYTES)
    text = raw.decode("utf-8", errors="replace")
    note = ""
    if size > MAX_INLINE_BYTES:
        meta["truncated"] = True
        note = f"\n\n_Truncated: showing the first {MAX_INLINE_BYTES} of {size} bytes; see the file in the workspace._"
    suffix = path.suffix.lower()
    info = f"`sha256 {meta['sha256']}` - {size} bytes"
    if suffix in (".md", ".markdown", ".txt", ""):
        body = text.rstrip()  # prose is inlined so the reviewer reads it as written
    else:
        if suffix == ".json" and size <= MAX_INLINE_BYTES:
            try:
                text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                pass
        body = _fence(text, suffix.lstrip("."))
    return f"{head}\n\n{info}\n\n{body}{note}", meta


def _traceability(output: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """claim -> quote -> source rows and flags, if `output` looks like a DraftArtifact / EvidencePacket."""
    if not isinstance(output, dict):
        return [], []
    claims, sources = output.get("claims"), output.get("sources")
    if not isinstance(claims, list) or not isinstance(sources, list):
        return [], []
    by_id = {str(s.get("id")): s for s in sources if isinstance(s, dict)}
    rows: list[dict[str, Any]] = []
    flags: list[str] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        cid = str(claim.get("id", "?"))
        ids = [str(i) for i in claim.get("source_ids") or []]
        quote = str(claim.get("quote") or "")
        problems: list[str] = []
        if not ids:
            problems.append("NO SOURCE")
        missing = [i for i in ids if i not in by_id]
        if missing:
            problems.append("MISSING SOURCE: " + ", ".join(missing))
        found = [by_id[i] for i in ids if i in by_id]
        if not quote:
            problems.append("NO QUOTE")
        elif found and not any(
            " ".join(quote.split()) in " ".join(str(s.get("excerpt") or "").split()) for s in found  # verbatim, like the gate
        ):
            problems.append("QUOTE NOT FOUND IN CITED EXCERPT")
        refs = [
            f"{i}: {by_id[i].get('title') or by_id[i].get('url') or ''}"
            + (f" ({by_id[i]['url']})" if by_id[i].get("title") and by_id[i].get("url") else "")
            if i in by_id
            else f"{i}: (missing)"
            for i in ids
        ]
        rows.append(
            {
                "claim_id": cid, "text": str(claim.get("text") or ""), "stance": claim.get("stance", ""),
                "confidence": claim.get("confidence"), "quote": quote, "source_ids": ids, "sources": refs,
                "problems": problems,
            }
        )
        flags += [f"claim {cid}: {p}" for p in problems]
    return rows, flags


def _coverage_reports(workspace: Path) -> list[dict[str, Any]]:
    """Retrieval coverage reports a workflow left in its workspace (any `*.coverage.json`, by convention:
    {branch, queries, passages_total, passages_retrieved, documents: [{path, passages, retrieved}], never_retrieved})."""
    out = []
    for path in sorted(workspace.rglob("*.coverage.json")):
        if ".git" in path.parts or "rejected" in path.parts or path.stat().st_size > 2_000_000:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("documents"), list):
            data["_file"] = path.relative_to(workspace).as_posix()
            out.append(data)
    return out


def _coverage_documents(reports: list[dict[str, Any]]) -> list[tuple[str, int]]:
    docs: dict[str, int] = {}
    for rep in reports:
        for d in rep.get("documents") or []:
            if isinstance(d, dict) and d.get("path"):
                docs.setdefault(str(d["path"]), int(d.get("passages") or 0))
    return sorted(docs.items())


def _fmt_cap(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and value == float("inf"):
        return "unlimited"
    return f"{value:g}" if isinstance(value, float) else str(value)


# --------------------------------------------------------------------------- #
# approval package
# --------------------------------------------------------------------------- #


def build_approval_package(
    store: RunStore,
    *,
    contract: Contract,
    workflow: WorkflowSpec | None,
    result: dict,
    manifest: dict[str, str] | None = None,
    redact_patterns: list[str] | None = None,
) -> Path:
    """Write `<run_dir>/approval_package.md` (+ `.json` twin) and emit `approval.requested`."""
    result = result if isinstance(result, dict) else {}
    state = store.load_state()
    run_id = store.run_id
    status = str(result.get("status") or state.get("status") or "UNKNOWN")
    final_node = result.get("final_node") or (workflow.final_node if workflow else None)
    if not final_node and workflow and workflow.nodes:
        final_node = workflow.nodes[-1].id
    output = result.get("output")
    if output is None and final_node:
        output = store.load_node_output(str(final_node))

    events = read_trace(store.trace_path)
    summary = summarize_trace(events)
    trace_ok, trace_msg = verify_trace(store.trace_path)  # anchor is stamped after the package is built

    # ---- nodes, unresolved defects ----------------------------------------- #
    state_nodes = state.get("nodes") if isinstance(state.get("nodes"), dict) else {}
    result_nodes = result.get("nodes") if isinstance(result.get("nodes"), dict) else {}
    order = [n.id for n in workflow.nodes] if workflow else []
    node_ids = order + [n for n in list(result_nodes) + list(state_nodes) if n not in order]
    node_ids = list(dict.fromkeys(node_ids))
    nodes: dict[str, dict[str, Any]] = {}
    unresolved: list[dict[str, Any]] = []
    for nid in node_ids:
        rec = dict(state_nodes.get(nid) or {})
        rec.update(result_nodes.get(nid) or {})
        tsum = summary.nodes.get(nid)
        defects = [d for d in rec.get("defects") or [] if isinstance(d, dict)]
        nodes[nid] = {
            "status": rec.get("status") or (tsum.state if tsum else "") or "-",
            "reason": rec.get("reason") or (tsum.reason if tsum else ""),
            "attempts": len(rec["attempts"]) if isinstance(rec.get("attempts"), list) else (tsum.attempts if tsum else 0),
            "cost_usd": tsum.cost_usd if tsum else 0.0,
            "defects": defects,
        }
        unresolved += [{"node_id": nid, **d} for d in defects]

    # ---- artifacts, traceability -------------------------------------------- #
    artifact_md: list[str] = []
    artifacts: list[dict[str, Any]] = []
    for spec in contract.required_outputs:
        md, meta = _render_artifact(store.workspace, spec.name, spec.path, spec.description)
        artifact_md.append(md)
        artifacts.append(meta)
    claims, claim_flags = _traceability(output)

    # ---- caveats -------------------------------------------------------------- #
    caveats: list[str] = []
    if isinstance(output, dict):
        caveats += [str(c) for c in output.get("caveats") or [] if c]
        caveats += [f"Gap: {g}" for g in output.get("gaps") or [] if g]
    system_caveats: list[str] = []
    if not trace_ok:
        system_caveats.append(f"Trace integrity check FAILED: {trace_msg}")
    system_caveats += [f"Required output `{a['path']}` is missing." for a in artifacts if not a["present"]]
    system_caveats += [
        f"Node `{nid}` ended {n['status']}" + (f" ({n['reason']})" if n["reason"] else "") + "."
        for nid, n in nodes.items()
        if str(n["status"]).upper() in {"BLOCKED", "EXHAUSTED", "FAILED", "SKIPPED"}
    ]
    system_caveats += [f"Traceability: {f}" for f in claim_flags]

    # ---- budget ----------------------------------------------------------------- #
    snap = result.get("budget") if isinstance(result.get("budget"), dict) else state.get("budget") or {}
    budget = {
        "cost_usd": snap.get("cost_usd", summary.cost_usd),
        "cost_cap_usd": snap.get("cost_cap_usd", contract.cost_cap_usd),
        "tool_calls": snap.get("tool_calls", summary.tool_calls),
        "tool_budget": snap.get("tool_budget", contract.tool_budget),
        "prompt_tokens": snap.get("prompt_tokens", summary.prompt_tokens),
        "completion_tokens": snap.get("completion_tokens", summary.completion_tokens),
    }
    changes = _workspace_changes(store.workspace)
    generated_at = now_iso()

    # ---- render ------------------------------------------------------------------ #
    md: list[str] = [f"# Approval package: {contract.name} - run `{run_id}`", ""]
    verdict_line = "ready for review" if status in {"ACCEPTED", "AWAITING_APPROVAL"} else "NOT accepted by the gates"
    waiting_checkpoints = list(state.get("pending_checkpoints") or result.get("pending_checkpoints") or [])
    if status == "AWAITING_CHECKPOINT":
        verdict_line = "paused at a checkpoint: not finished, a human decision is needed before the rest runs"
    md += [
        f"**Status:** `{status}` ({verdict_line})  ",
        f"**Contract:** {contract.name} v{contract.version}  ",
        f"**Workflow:** {workflow.name if workflow else '-'} (final node: `{final_node or '-'}`)  ",
        f"**Run created:** {state.get('created_at', '-')}  ",
        f"**Trace window:** {summary.first_ts or '-'} -> {summary.last_ts or '-'}"
        + (f" ({summary.duration_s:g}s)" if summary.duration_s is not None else "") + "  ",
        f"**Package generated:** {generated_at}  ",
        f"**Trace integrity:** {'OK' if trace_ok else 'FAILED'} - {trace_msg}",
        "",
    ]
    if contract.description:
        md += [contract.description.strip(), ""]

    spec_nodes = {n.id: n for n in (workflow.nodes if workflow else [])}
    if status == "AWAITING_CHECKPOINT" and waiting_checkpoints:
        md += ["## Checkpoint: your decision is needed", ""]
        for cp in waiting_checkpoints:
            held = [n.id for n in spec_nodes.values() if cp in n.depends_on]
            md += [(f"The output of `{cp}` passed its gates. Nothing that depends on it "
                   f"({', '.join(f'`{h}`' for h in held) or '-'}) has run."), ""]
            node = spec_nodes.get(cp)
            for name, rel in (node.artifacts.items() if node else []):
                block, _ = _render_artifact(store.workspace, name, rel, f"written by {cp}")
                md += [block, ""]
        md += ["Approve to let the run continue, or reject to end it. The approval is bound to this exact output:",
               "", _fence(f"agent-forge checkpoint {run_id} --reviewer <name>\n"
                          f'agent-forge checkpoint {run_id} --reject --note "..."', "bash"), ""]

    md += ["## 1. Definition of done", ""]
    md += [f"- [ ] {item}" for item in contract.definition_of_done] or ["_The contract lists no definition of done._"]
    md += ["", "_Unchecked on purpose: the reviewer confirms each item against the evidence below._", ""]

    md += ["## 2. Final artifacts", ""]
    md += ["\n\n".join(artifact_md) if artifact_md else "_The contract declares no required outputs._", ""]

    md += ["## 3. Claims and citations (claim -> quote -> source)", ""]
    if claims:
        md += [
            _table(
                ["Claim", "Text", "Stance", "Supporting quote", "Source(s)", "Check"],
                [
                    [
                        r["claim_id"], r["text"], r["stance"], f'"{r["quote"]}"' if r["quote"] else "-",
                        "; ".join(r["sources"]) or "-", "; ".join(r["problems"]) if r["problems"] else "ok",
                    ]
                    for r in claims
                ],
            ),
            "",
        ]
        md += (
            [f"**{len(claim_flags)} traceability problem(s) flagged:**", ""] + [f"- {f}" for f in claim_flags]
            if claim_flags
            else ["All claims resolve to a listed source and their quote appears in a cited excerpt."]
        )
        md += [""]
    else:
        md += ["_The final output carries no `claims` / `sources`; nothing to trace._", ""]

    coverage = _coverage_reports(store.workspace)
    if coverage:
        # What retrieval looked at bounds what the artifact can know: show the blind spots to the reviewer.
        md += ["### Retrieval coverage", ""]
        for rep in coverage:
            never = rep.get("never_retrieved") or []
            md.append(f"- **{_cell(rep.get('branch') or rep['_file'], 40)}**: {rep.get('passages_retrieved', 0)} of "
                      f"{rep.get('passages_total', 0)} passages reached the model, from {len(rep.get('queries') or [])} "
                      f"search queries. Documents never retrieved: {', '.join(_cell(n, 60) for n in never) or 'none'}.")
        md += ["", _table(["document", "passages", *[_cell(r.get("branch") or r["_file"], 20) for r in coverage]], [
            [doc, total, *[next((d.get("retrieved", 0) for d in r.get("documents") or [] if d.get("path") == doc), 0)
                           for r in coverage]]
            for doc, total in _coverage_documents(coverage)
        ]), ""]

    # ---- team: who was asked to do what, who checked whom, what a human signed off ---- #
    node_records = state.get("nodes") or {}
    briefs = {n.id: n.brief.model_dump(mode="json") for n in spec_nodes.values() if n.brief}
    reviews_info = dict(state.get("reviews") or {})
    run_config = state.get("config") or {}
    separate_agents = bool(run_config.get("separate_agents"))
    host_answerers: dict[str, list[str]] | None = None
    if run_config.get("host"):
        from agent_forge.runtime import host as host_mode  # local import: host imports nothing from audit
        host_answerers = host_mode.answerers(store)
    review_rows: list[list[Any]] = []
    team_reviews: dict[str, Any] = {}
    for rid, info in reviews_info.items():
        rec = node_records.get(rid) or {}
        history = list(rec.get("review_history") or [])
        team_reviews[rid] = {**info, "rounds_used": int(rec.get("review_rounds") or 0),
                             "state": rec.get("review_state") or "", "history": history}
        independence = {True: "a different model", False: "the same model, separate context",
                        None: "not known"}[info.get("distinct_model")]
        if host_answerers is not None:
            mine = ", ".join(n or "(unnamed)" for n in host_answerers.get(rid) or []) or "-"
            theirs = ", ".join(sorted({n or "(unnamed)" for tgt in info.get("authors") or {} for n in host_answerers.get(tgt) or []})) or "-"
            independence = (f"separate agents as declared: reviewer {mine}; author {theirs}" if separate_agents
                            else f"host mode, answered by {mine}; author answered by {theirs} (one assistant may have seen both)")
        for n_pass, h in enumerate(history, 1):
            blocking = [f for fs in (h.get("blocking") or {}).values() for f in fs]
            review_rows.append([rid, f"{info.get('role')} ({info.get('model') or '?'})", independence, n_pass,
                                len(blocking), len(h.get("advisory") or []),
                                _cell("; ".join(f"{f.get('target_node')}/{f.get('location')}: {f.get('problem')}"
                                                for f in blocking) or "-", 260)])
        if not history:
            review_rows.append([rid, f"{info.get('role')} ({info.get('model') or '?'})", independence, "-", "-", "-",
                                "did not run"])
    checkpoint_log = dict(state.get("checkpoints") or {})
    checkpoint_nodes = [n.id for n in spec_nodes.values() if n.checkpoint]
    if briefs or reviews_info or checkpoint_nodes:
        md += ["### Team", ""]
        if briefs:
            md += ["Delegation briefs (what each node was asked to do):", "",
                   _table(["node", "objective", "done when", "out of scope"], [
                       [nid, _cell(b.get("objective"), 200), _cell("; ".join(b.get("done_when") or []) or "-", 240),
                        _cell("; ".join(b.get("out_of_scope") or []) or "-", 200)] for nid, b in briefs.items()]), ""]
        if review_rows:
            md += ["Reviews (a reviewer sees only the output it reviews; it can send work back, never accept it):", "",
                   _table(["reviewer", "runs as", "compared with the authors", "pass", "blocking", "advisory",
                           "blocking findings"], review_rows), ""]
            for rid, tr in team_reviews.items():
                if tr["rounds_used"]:
                    md.append(f"- `{rid}` sent work back {tr['rounds_used']} time(s) "
                              f"(limit {tr.get('max_review_rounds')}); final state: {tr['state'] or 'not finished'}.")
            md.append("")
        if checkpoint_nodes:
            md += ["Checkpoints (human sign-off before the run continues):", "",
                   _table(["checkpoint", "decision", "by", "at", "note"], [
                       [cp, (checkpoint_log.get(cp) or {}).get("decision", "pending"),
                        (checkpoint_log.get(cp) or {}).get("reviewer", "-"),
                        (checkpoint_log.get(cp) or {}).get("timestamp", "-"),
                        _cell((checkpoint_log.get(cp) or {}).get("note") or "-", 160)] for cp in checkpoint_nodes]), ""]

    decisions = DecisionLog(store.run_dir).read()
    if decisions:
        # What the run established, ruled out or left open: the reviewer sees the dead ends, not only the result.
        md += ["### Decision record", "", _table(["id", "kind", "node", "attempt", "by", "statement"], [
            [d.get("id"), d.get("kind"), d.get("node_id") or "-", d.get("attempt") or "-", d.get("source") or "-",
             _cell(d.get("statement"), 220)] for d in decisions[-60:]
        ]), ""]
        if len(decisions) > 60:
            md += [f"_{len(decisions) - 60} earlier entries are in decisions.jsonl._", ""]
    recalls = [e for e in events if e.get("kind") == "memory.recall" and e.get("ids")]
    pending_memory = Proposals(store.run_dir).pending()
    if recalls or pending_memory:
        md += ["### Memory", ""]
        if recalls:
            used = sorted({i for e in recalls for i in e["ids"]})
            md.append(f"- Used from earlier runs: {len(used)} entr{'y' if len(used) == 1 else 'ies'} ({', '.join(used)}). "
                      "Each carries the run it came from; see `agent-forge memory show <id>`.")
        if pending_memory:
            fate = {"ACCEPTED": "kept (the run was accepted)", "APPROVED": "kept (approved)",
                    "AWAITING_APPROVAL": "held until this run is approved; dropped if it is rejected",
                    "AWAITING_CHECKPOINT": "held until the run finishes",
                    "AWAITING_MODEL": "held until the run finishes"}.get(status, "dropped (the run did not pass)")
            md.append(f"- Proposed by this run: {len(pending_memory)}, {fate}.")
            md += ["", _table(["scope", "kind", "node", "text"], [
                [p.get("scope"), p.get("kind"), p.get("node_id") or "-", _cell(p.get("text"), 200)] for p in pending_memory
            ])]
        md.append("")

    md += ["## 4. Workspace changes (first checkpoint -> HEAD)", ""]
    if changes["available"]:
        md += [f"`{changes['first'][:12]}` -> `{changes['head'][:12]}`", ""]
        if changes["log"]:
            md += ["Checkpoints:", "", _fence(changes["log"]), ""]
        md += [_fence(changes["stat"] or "(no changes)"), ""]
        if changes["diff"]:
            md += ["<details><summary>Diff</summary>", "", _fence(changes["diff"], "diff"), ""]
            if changes.get("diff_truncated"):
                md += [f"_Diff truncated to {MAX_DIFF_CHARS} of {changes['diff_truncated']} characters._", ""]
            md += ["</details>", ""]
    else:
        md += [f"_{changes.get('note', 'not available')}_", ""]

    md += ["## 5. Nodes", ""]
    md += [
        _table(
            ["Node", "Status", "Reason", "Attempts", "Cost (USD)", "Open defects"],
            [[nid, n["status"], n["reason"] or "-", n["attempts"], f"{n['cost_usd']:.4f}", len(n["defects"])]
             for nid, n in nodes.items()],
        )
        if nodes
        else "_No node records._",
        "",
    ]

    md += ["## 6. Gates (final verdict per gate)", ""]
    if summary.gates:
        md += [
            _table(
                ["Event", "Gate", "Node", "Final verdict", "Runs", "Defect codes"],
                [[g.event, g.gate, g.node_id or "-", g.decision.upper(), g.verdicts, ", ".join(g.defect_codes) or "-"]
                 for g in summary.gates],
            ),
            "",
        ]
        counts = ", ".join(f"{k}: {v}" for k, v in sorted(summary.gate_verdicts.items()))
        md += [f"All verdicts in the trace - {counts}.", ""]
    else:
        md += ["_No gate verdicts were recorded in the trace._", ""]

    md += ["## 7. Unresolved defects and caveats", ""]
    if unresolved:
        md += [
            _table(
                ["Node", "Severity", "Code", "Location", "Message", "Remediation"],
                [[d["node_id"], d.get("severity", "error"), d.get("code", ""), d.get("location", ""),
                  d.get("message", ""), d.get("remediation_action", "")] for d in unresolved],
            ),
            "",
        ]
    else:
        md += ["No unresolved defects.", ""]
    md += ["**Caveats stated by the workflow:**", ""]
    md += [f"- {c}" for c in caveats] or ["- none"]
    md += ["", "**Caveats raised by the runtime:**", ""]
    md += [f"- {c}" for c in system_caveats] or ["- none"]
    md += [""]

    md += ["## 8. Budget", ""]
    md += [
        _table(
            ["Resource", "Used", "Cap"],
            [
                ["Cost (USD)", f"{_num(budget['cost_usd']):.4f}", _fmt_cap(budget["cost_cap_usd"])],
                ["Tool calls", budget["tool_calls"], _fmt_cap(budget["tool_budget"])],
                ["Prompt tokens", budget["prompt_tokens"], "-"],
                ["Completion tokens", budget["completion_tokens"], "-"],
                ["LLM calls (trace)", summary.llm_calls, "-"],
                ["Tool failures (trace)", summary.tool_failures, "-"],
                ["Max attempts per node", max((n["attempts"] for n in nodes.values()), default=0),
                 contract.max_attempts],
            ],
        ),
        "",
    ]

    md += ["## 9. Integrity", ""]
    md += [f"- Trace hash chain: **{'OK' if trace_ok else 'FAILED'}** ({trace_msg})"]
    md += [f"- Workspace HEAD: `{changes['head'] or 'n/a'}`", ""]
    if manifest:
        md += ["Immutable files (sha256 at run start):", ""]
        md += [_table(["Path", "sha256"], [[p, f"`{h}`"] for p, h in sorted(manifest.items())]), ""]
    else:
        md += ["_No immutable-file manifest was supplied._", ""]

    md += [
        "## 10. Decision",
        "",
        "Nothing is final until a human decides. Review the artifact, the traceability table and the",
        "unresolved items above, then record the decision (it is bound to the sha256 of this file):",
        "",
        _fence(
            f"agent-forge approve {run_id} --reviewer <name>\n"
            f'agent-forge approve {run_id} --reject --note "..."',
            "bash",
        ),
        "",
    ]

    text = "\n".join(md).rstrip() + "\n"
    twin: dict[str, Any] = {
        "retrieval_coverage": [{k: v for k, v in r.items() if k != "_file"} for r in coverage],
        "team": {"briefs": briefs, "reviews": team_reviews, "checkpoints": checkpoint_log,
                 "pending_checkpoints": waiting_checkpoints},
        "decisions": decisions, "memory_proposals": pending_memory,
        "memory_used": sorted({i for e in recalls for i in e["ids"]}),
        "run_id": run_id,
        "status": status,
        "generated_at": generated_at,
        "contract": {
            "name": contract.name, "version": contract.version,
            "definition_of_done": list(contract.definition_of_done),
        },
        "workflow": workflow.name if workflow else None,
        "final_node": final_node,
        "nodes": nodes,
        "artifacts": artifacts,
        "claims": claims,
        "claim_flags": claim_flags,
        "unresolved_defects": unresolved,
        "caveats": caveats,
        "system_caveats": system_caveats,
        "budget": budget,
        "trace": {"ok": trace_ok, "message": trace_msg, "summary": summary.model_dump(mode="json")},
        "workspace": {k: changes.get(k) for k in ("available", "first", "head", "stat", "note")},
        "manifest": dict(manifest or {}),
        "commands": {
            "approve": f"agent-forge approve {run_id} --reviewer <name>",
            "reject": f'agent-forge approve {run_id} --reject --note "..."',
        },
    }
    if redact_patterns:
        text = redact(text, redact_patterns)
        twin = redact(twin, redact_patterns)

    md_path = store.run_dir / "approval_package.md"
    atomic_write_text(md_path, text)
    twin["package_sha256"] = file_sha256(md_path)
    atomic_write_text(store.run_dir / "approval_package.json", json.dumps(twin, indent=2, default=str))
    store.tracer.emit(
        "approval.requested", status=status, package=md_path.name, package_sha256=twin["package_sha256"],
        unresolved_defects=len(unresolved), trace_ok=trace_ok,
    )
    return md_path


# --------------------------------------------------------------------------- #
# decision
# --------------------------------------------------------------------------- #


def checkpoint_blockers(store: RunStore, node_id: str | None, decision: str) -> tuple[str | None, list[str]]:
    """(the checkpoint a decision would apply to, reasons it cannot be recorded as things stand)."""
    state = store.load_state()
    status = str(state.get("status") or "")
    pending = list(state.get("pending_checkpoints") or [])
    if status != "AWAITING_CHECKPOINT" or not pending:
        return None, [f"run {store.run_id} is {status or 'UNKNOWN'}: it is not waiting at a checkpoint"]
    if node_id is None:
        if len(pending) > 1:
            return None, [f"several checkpoints are waiting ({', '.join(pending)}): name one with --node"]
        node_id = pending[0]
    elif node_id not in pending:
        return None, [f"'{node_id}' is not a waiting checkpoint of run {store.run_id} (waiting: {', '.join(pending)})"]
    problems: list[str] = []
    if decision == "approved":
        ok, message = store.verify_trace()
        if not ok:
            problems.append(f"the audit trace failed its integrity check ({message})")
        dirty = store.dirty_paths()
        if dirty:
            problems.append("the workspace changed after the run paused: " + ", ".join(dirty[:5])
                            + ". What you would approve is no longer what the gates checked.")
    return node_id, problems


def decision_blockers(store: RunStore, decision: Literal["approved", "rejected"]) -> list[dict[str, Any]]:
    """Reasons a human decision should not be recorded as things stand.

    Each blocker is ``{"code", "message", "overridable"}``. The CLI refuses while any blocker is
    present; ``--override`` waives the overridable ones (and records which were waived).

    * ``NOT_AWAITING_APPROVAL``  the run is not AWAITING_APPROVAL (ACCEPTED is overridable: the
      contract did not ask for a decision; RUNNING/BLOCKED/EXHAUSTED/FAILED never are: there is
      nothing that passed its gates to decide on).
    * ``ALREADY_DECIDED``        the run already has a decision (overridable; history is kept).
    * ``NO_PACKAGE``             there is no approval package to have reviewed.
    * ``TRACE_INVALID``          the audit trace fails its integrity check (approvals only).
    * ``PACKAGE_MODIFIED``       approval_package.md changed after it was generated (overridable).
    * ``WORKSPACE_DIRTY`` / ``WORKSPACE_MOVED``  the workspace no longer is what the gates saw (overridable).
    """
    state = store.load_state()
    status = str(state.get("status") or "")
    out: list[dict[str, Any]] = []

    def add(code: str, message: str, overridable: bool) -> None:
        out.append({"code": code, "message": message, "overridable": overridable})

    if status in ("APPROVED", "REJECTED"):
        prev = state.get("decision") or {}
        add("ALREADY_DECIDED", f"run {store.run_id} was already {status} by {prev.get('reviewer', '?')} "
            f"at {prev.get('timestamp', '?')}; a second decision replaces it (the first stays in the history)", True)
    elif status == "ACCEPTED":
        add("NOT_AWAITING_APPROVAL", f"run {store.run_id} is ACCEPTED: its contract does not require approval, "
            "so there is no pending decision", True)
    elif status != "AWAITING_APPROVAL":
        add("NOT_AWAITING_APPROVAL", f"run {store.run_id} is {status or 'UNKNOWN'}: only a run whose gates all "
            "passed (AWAITING_APPROVAL) can be decided on; resume it or start a new run", False)

    md_path = store.run_dir / "approval_package.md"
    if not md_path.is_file():
        add("NO_PACKAGE", f"run {store.run_id} has no approval package yet (did the run finish?)", False)
    else:
        try:
            built = json.loads((store.run_dir / "approval_package.json").read_text(encoding="utf-8")).get("package_sha256")
        except (OSError, json.JSONDecodeError, AttributeError):
            built = None
        if built and hashlib.sha256(md_path.read_bytes()).hexdigest() != built:
            add("PACKAGE_MODIFIED", "approval_package.md was edited after it was generated: it is no longer "
                "the bundle the run produced", True)

    if decision == "approved":
        ok, message = store.verify_trace()
        if not ok:
            add("TRACE_INVALID", f"the audit trace failed its integrity check ({message})", False)
        dirty = store.dirty_paths()
        if dirty:
            shown = ", ".join(dirty[:5]) + (f" (+{len(dirty) - 5} more)" if len(dirty) > 5 else "")
            add("WORKSPACE_DIRTY", f"the workspace differs from what the gates checked: {shown}", True)
        recorded = state.get("workspace_head")
        if recorded and store.head() and store.head() != recorded:
            add("WORKSPACE_MOVED", f"the workspace is at commit {str(store.head())[:10]}, but the run ended at "
                f"{str(recorded)[:10]}", True)
    return out


def record_decision(
    store: RunStore, decision: Literal["approved", "rejected"], reviewer: str, note: str = "",
    overrides: list[str] | None = None,
) -> dict:
    """Record the human decision, bound to the package the reviewer saw and the workspace HEAD.

    This is the raw recorder: policy (which runs may be decided, what must be intact) lives in
    :func:`decision_blockers`, which the CLI enforces. ``overrides`` lists the blocker codes the
    reviewer explicitly waived; they are stored with the decision.
    """
    if decision not in ("approved", "rejected"):
        raise ValueError(f"decision must be 'approved' or 'rejected', got {decision!r}")
    md_path = store.run_dir / "approval_package.md"
    if not md_path.is_file():
        raise ValueError(f"no approval package for run {store.run_id}: build it before recording a decision")

    package_sha = hashlib.sha256(md_path.read_bytes()).hexdigest()
    built_sha: str | None = None
    try:
        built_sha = json.loads((store.run_dir / "approval_package.json").read_text(encoding="utf-8")).get(
            "package_sha256"
        )
    except (OSError, json.JSONDecodeError, AttributeError):
        pass

    record: dict[str, Any] = {
        "run_id": store.run_id,
        "decision": decision,
        "reviewer": reviewer,
        "note": note,
        "timestamp": now_iso(),
        "workspace_head": store.head(),
        "package_sha256": package_sha,
        # False means approval_package.md was edited after it was generated
        "package_unmodified": (package_sha == built_sha) if built_sha else None,
        # True means files in the workspace differed from the last checkpoint when the decision was made
        "workspace_dirty": bool(store.dirty_paths()),
        "overrides": sorted(set(overrides or [])),
    }
    # Memory proposals of a run that needed sign-off are held until now: approval keeps them, rejection drops them.
    record["memory"] = settle_run_memory(
        store.run_dir, store.load_state(), "APPROVED" if decision == "approved" else "REJECTED", store.tracer)
    path = store.run_dir / "decision.json"
    if path.is_file():  # keep earlier decisions: an audit record is never silently overwritten
        try:
            prior = json.loads(path.read_text(encoding="utf-8"))
            record["history"] = [*prior.pop("history", []), prior]
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    atomic_write_text(path, json.dumps(record, indent=2, default=str))
    status = "APPROVED" if decision == "approved" else "REJECTED"
    store.tracer.emit(
        "approval.decision", decision=decision, status=status, reviewer=reviewer, note=note,
        package_sha256=package_sha, workspace_head=record["workspace_head"], overrides=record["overrides"],
    )
    # state is written after the events so the stored trace anchor covers the decision itself
    store.update_state(status=status, decision={k: v for k, v in record.items() if k != "history"})
    return record
