"""Learning loop: replay recorded runs against the current gates, and report what fails most.

Nothing here changes a pack, a gate or a prompt. A pack is immutable to the runs that use it; what
is learned from runs is handed to a human as evidence:

* :func:`replay_run` feeds the model answers recorded in an earlier host-mode run to the workflow
  as it is *now* and compares the verdicts. It answers "would today's gates decide this past run
  the same way?", which is what you want to know before and after changing a gate. A flipped
  verdict is either a fixed false accept, a fixed false reject, or a regression; the report shows
  the defect codes on both sides so a person can tell which.
* :func:`learn_report` reads every run under a runs root and counts, per workflow and node, how
  often the first attempt passed, which defect codes caused repairs, how often reviewers sent work
  back, and what the memory entries measurably contributed.

Memory outcome tracking (which entries helped, automatic retirement of those that never do) lives
in ``memory.py``; this module only reports it.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .memory import MemoryStore, default_memory_root, helped_rate
from .state import RunStore, now_iso, read_state

__all__ = ["LearnError", "gate_outcome", "learn_report", "render_report", "replay_run", "replayable"]

PASSED = {"ACCEPTED", "AWAITING_APPROVAL", "APPROVED"}
STOPPED = {"BLOCKED", "EXHAUSTED", "FAILED"}


class LearnError(RuntimeError):
    pass


def gate_outcome(state: dict[str, Any]) -> str:
    """What the gates decided, leaving the human decision aside: passed | stopped | unfinished."""
    status = str(state.get("status") or "")
    if status in PASSED:
        return "passed"
    if status == "REJECTED":  # a person said no; the gates had passed unless it was a mid-run checkpoint
        return "unfinished" if (state.get("decision") or {}).get("checkpoint") else "passed"
    return "stopped" if status in STOPPED else "unfinished"


def _answers(run_dir: Path) -> dict[str, Any]:
    out = {}
    for path in sorted((run_dir / "host" / "answers").glob("*.json")):
        try:
            out[path.stem] = json.loads(path.read_text(encoding="utf-8"))["answer"]
        except (OSError, ValueError, KeyError):
            continue
    return out


def replayable(run_dir: Path) -> bool:
    return bool(_answers(Path(run_dir)))


def _prompt_hash(run_dir: Path, request_id: str) -> str | None:
    try:
        req = json.loads((run_dir / "host" / "requests" / f"{request_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return hashlib.sha256(json.dumps(req.get("messages"), sort_keys=True).encode()).hexdigest()


def _profile(state: dict[str, Any]) -> dict[str, Any]:
    nodes = state.get("nodes") or {}
    return {
        "status": state.get("status"), "outcome": gate_outcome(state), "workflow_version": state.get("workflow_version"),
        "attempts": {n: len(rec.get("attempts") or []) for n, rec in nodes.items()},
        "defect_codes": sorted({str(d.get("code")) for rec in nodes.values() for a in rec.get("attempts") or []
                                for d in a.get("defects") or []}),
        "unresolved": sorted({str(d.get("code")) for rec in nodes.values() for d in rec.get("defects") or []}),
    }


def _attempt_changes(then: dict[str, Any], now: dict[str, Any]) -> list[dict[str, Any]]:
    """Attempts that got the same recorded answer in both runs and a different gate decision."""
    out = []
    for node_id, rec in (then.get("nodes") or {}).items():
        new = ((now.get("nodes") or {}).get(node_id) or {}).get("attempts") or []
        for old_a, new_a in zip(rec.get("attempts") or [], new, strict=False):
            a, b = _decision(old_a), _decision(new_a)
            if a != b:
                out.append({"node": node_id, "attempt": old_a.get("attempt"), "then": a, "now": b,
                            "codes_then": sorted({str(d.get("code")) for d in old_a.get("defects") or []}),
                            "codes_now": sorted({str(d.get("code")) for d in new_a.get("defects") or []})})
    return out


def _decision(attempt: dict[str, Any]) -> str:
    return "allow" if attempt.get("decision") == "allow" else "reject"


async def replay_run(source: Path, out_root: Path, *, workflow: Path | None = None, run_id: str | None = None) -> dict[str, Any]:
    """Run the workflow again, answering every model request with what the source run's model answered.

    The replay is a new run under ``out_root`` (memory off, same inputs and corpus). It stops the
    moment the workflow asks for something the source run never answered: from there on the
    recording says nothing. The verdict compares, attempt by attempt, what the gates decided about
    the same answer then and now:

    * ``same``      every recorded answer got the same decision
    * ``stricter``  an answer that was accepted then is rejected now
    * ``looser``    an answer that was rejected then is accepted now
    * ``mixed``     both
    * ``diverged``  the runs took different paths for another reason (changed retrieval, changed
      reply schema, a run that never finished), so they cannot be compared
    * ``flipped``   same decisions per attempt, different end result (a run-level rule changed)
    """
    from agent_forge.engine import resume_run, run_workflow  # engine imports runtime modules; avoid the cycle
    from agent_forge.runtime.host import pending_requests, submit_answer

    source = Path(source)
    state = read_state(source)
    recorded = _answers(source)
    if not recorded:
        raise LearnError(f"run {source.name} has no recorded model answers: only runs made in host mode can be replayed")
    config = state.get("config") or {}
    target = Path(workflow) if workflow else Path(str(state.get("workflow_dir")))
    if not target.is_dir():
        raise LearnError(f"workflow directory not found: {target}")
    replay_id = run_id or f"replay-{source.name}-{now_iso()[:19].replace(':', '').replace('-', '')}"
    result = await run_workflow(
        target, dict(state.get("inputs") or {}), runs_root=out_root, run_id=replay_id, host=True, use_memory=False,
        corpus_dir=Path(config["corpus_dir"]) if config.get("corpus_dir") else None,
    )
    used: list[str] = []
    changed_prompts: list[str] = []
    diverged: dict[str, str] | None = None
    while result.status == "AWAITING_MODEL" and diverged is None:
        store = RunStore.open(out_root, replay_id)
        for req in pending_requests(store):
            rid = str(req["request_id"])
            if rid not in recorded:
                diverged = {"at": rid, "why": "the source run was never asked this (its run took another path)"}
                break
            if rid in used:
                diverged = {"at": rid, "why": "the recorded answer no longer fits the reply schema"}
                break
            if _prompt_hash(source, rid) != _prompt_hash(store.run_dir, rid):
                changed_prompts.append(rid)
            try:
                submit_answer(store, rid, recorded[rid], answered_by=f"replay:{source.name}")
            except (ValueError, RuntimeError) as exc:
                diverged = {"at": rid, "why": f"the recorded answer could not be submitted: {exc}"}
                break
            used.append(rid)
        if diverged is None:
            result = await resume_run(replay_id, runs_root=out_root, retry_blocked=False)
    replayed = read_state(Path(out_root) / replay_id)
    before, after = _profile(state), _profile(replayed)
    changes = _attempt_changes(state, replayed)
    stricter = [c for c in changes if c["then"] == "allow"]
    looser = [c for c in changes if c["now"] == "allow"]
    if stricter and looser:
        verdict = "mixed"
    elif stricter:
        verdict = "stricter"  # today's gates reject an answer they accepted then
    elif looser:
        verdict = "looser"  # today's gates accept an answer they rejected then
    elif diverged is not None or "unfinished" in (before["outcome"], after["outcome"]):
        verdict = "diverged"
    else:
        verdict = "same" if before["outcome"] == after["outcome"] else "flipped"
    return {
        "source_run": source.name, "replay_run": replay_id, "workflow": state.get("workflow"), "verdict": verdict,
        "original": before, "replay": after, "diverged": diverged, "attempt_changes": changes,
        "answers_used": len(used), "answers_recorded": len(recorded), "prompts_changed": changed_prompts,
        "new_defect_codes": sorted(set(after["defect_codes"]) - set(before["defect_codes"])),
        "gone_defect_codes": sorted(set(before["defect_codes"]) - set(after["defect_codes"])),
        "note": ("the pack changed since the source run" if before["workflow_version"] != after["workflow_version"]
                 else "same pack version"),
    }


# --------------------------------------------------------------------------- #
# report over past runs
# --------------------------------------------------------------------------- #


def learn_report(runs_root: Path, *, workflow: str | None = None, memory_root: Path | None = None) -> dict[str, Any]:
    """Counts over every finished run under ``runs_root`` (replay and eval runs live elsewhere and are not read)."""
    runs_root = Path(runs_root)
    per: dict[str, dict[str, Any]] = {}
    runs = 0
    for d in sorted(runs_root.iterdir()) if runs_root.is_dir() else []:
        if d.name.startswith("_") or not (d / "state.json").is_file():
            continue
        try:
            state = read_state(d)
        except (OSError, ValueError):
            continue
        name = str(state.get("workflow") or "?")
        if workflow and name != workflow:
            continue
        runs += 1
        w = per.setdefault(name, {"runs": 0, "status": Counter(), "outcome": Counter(), "nodes": {}, "host_runs": 0,
                                  "review_passes": 0, "review_sent_back": 0, "review_unresolved": 0})
        w["runs"] += 1
        w["status"][str(state.get("status"))] += 1
        w["outcome"][gate_outcome(state)] += 1
        w["host_runs"] += 1 if (state.get("config") or {}).get("host") else 0
        for node_id, rec in (state.get("nodes") or {}).items():
            attempts = rec.get("attempts") or []
            if not attempts:
                continue
            n = w["nodes"].setdefault(node_id, {"runs": 0, "attempts": 0, "first_pass": 0, "ended_accepted": 0, "codes": Counter()})
            n["runs"] += 1
            n["attempts"] += len(attempts)
            n["first_pass"] += 1 if attempts[0].get("decision") == "allow" else 0
            n["ended_accepted"] += 1 if rec.get("loop_state") == "ACCEPTED" else 0
            for a in attempts:
                for code in {str(x.get("code")) for x in a.get("defects") or []}:
                    n["codes"][code] += 1
            history = rec.get("review_history") or []
            w["review_passes"] += len(history)
            w["review_sent_back"] += sum(1 for h in history if h.get("blocking"))
            w["review_unresolved"] += 1 if rec.get("review_state") == "UNRESOLVED" else 0
    workflows = {}
    for name, w in per.items():
        nodes = {}
        for node_id, n in w["nodes"].items():
            nodes[node_id] = {
                "runs": n["runs"], "attempts_per_run": round(n["attempts"] / n["runs"], 2),
                "first_attempt_pass_rate": round(n["first_pass"] / n["runs"], 3),
                "ended_accepted_rate": round(n["ended_accepted"] / n["runs"], 3),
                "defect_codes": dict(n["codes"].most_common(12)),
            }
        workflows[name] = {
            "runs": w["runs"], "host_runs": w["host_runs"], "status": dict(w["status"]), "gate_outcome": dict(w["outcome"]),
            "nodes": nodes, "review": {"passes": w["review_passes"], "sent_work_back": w["review_sent_back"],
                                       "ended_unresolved": w["review_unresolved"]},
        }
    store = MemoryStore(memory_root or default_memory_root(runs_root))
    memory = []
    for e in store.list(include_inactive=True):
        stats = e.get("stats") or {}
        memory.append({"id": e["id"], "scope": e["scope"], "status": e.get("status"), "uses": int(e.get("uses") or 0),
                       "helped": int(stats.get("helped") or 0), "no_effect": int(stats.get("no_effect") or 0),
                       "helped_rate": round(helped_rate(e), 2) if stats else None,
                       "retired_reason": e.get("retired_reason"), "text": str(e.get("text"))[:160]})
    memory.sort(key=lambda m: (-m["helped"], -m["uses"], m["id"]))
    return {"generated_at": now_iso(), "runs_root": str(runs_root), "runs": runs, "workflows": workflows, "memory": memory,
            "observations": _observations(workflows, memory)}


def _observations(workflows: dict[str, Any], memory: list[dict[str, Any]]) -> list[str]:
    """Plain statements of what the counts show. They point at where to look; they decide nothing."""
    out = []
    for name, w in workflows.items():
        for node_id, n in w["nodes"].items():
            if n["runs"] >= 3 and n["first_attempt_pass_rate"] < 0.5 and n["defect_codes"]:
                code, count = next(iter(n["defect_codes"].items()))
                out.append(f"{name}/{node_id}: the first attempt passed in {n['first_attempt_pass_rate']:.0%} of {n['runs']} runs; "
                           f"the most frequent defect is {code} ({count} attempts). The prompt or brief may not state that rule clearly.")
            if n["runs"] >= 3 and n["ended_accepted_rate"] < 0.7:
                out.append(f"{name}/{node_id}: only {n['ended_accepted_rate']:.0%} of {n['runs']} runs got this node accepted at all.")
        r = w["review"]
        if r["passes"] >= 4 and r["sent_work_back"] == 0:
            out.append(f"{name}: the reviewer made {r['passes']} passes and never sent work back. Either the authors are careful "
                       "or the reviewer adds nothing here; the counts cannot tell which.")
        if r["ended_unresolved"]:
            out.append(f"{name}: {r['ended_unresolved']} run(s) ended with review findings unresolved.")
    measured = [m for m in memory if m["helped"] + m["no_effect"]]
    if measured:
        helped = sum(1 for m in measured if m["helped"])
        out.append(f"memory: {helped} of {len(measured)} measured entries helped at least once; "
                   f"{sum(1 for m in memory if m['status'] == 'retired')} retired.")
    return out


def render_report(report: dict[str, Any]) -> str:
    md = ["# What the runs show", "", f"{report['runs']} run(s) under `{report['runs_root']}`, read {report['generated_at']}.", "",
          "Counts, not conclusions: nothing in a pack was changed. Use them to decide what to look at.", ""]
    for name, w in report["workflows"].items():
        md += [f"## {name}", "", f"{w['runs']} run(s) ({w['host_runs']} in host mode). Gate outcome: "
               + ", ".join(f"{k} {v}" for k, v in sorted(w["gate_outcome"].items())) + ".", "",
               "| node | runs | attempts per run | first attempt passed | ended accepted | most frequent defects |",
               "| --- | --- | --- | --- | --- | --- |"]
        for node_id, n in w["nodes"].items():
            codes = ", ".join(f"{c} ({k})" for c, k in list(n["defect_codes"].items())[:4]) or "-"
            md.append(f"| {node_id} | {n['runs']} | {n['attempts_per_run']} | {n['first_attempt_pass_rate']:.0%} | "
                      f"{n['ended_accepted_rate']:.0%} | {codes} |")
        r = w["review"]
        if r["passes"]:
            md += ["", (f"Review: {r['passes']} pass(es), work sent back in {r['sent_work_back']}, "
                       f"{r['ended_unresolved']} run(s) ended unresolved.")]
        md.append("")
    if report["memory"]:
        md += ["## Memory", "", "| entry | status | recalled | helped | no effect | text |", "| --- | --- | --- | --- | --- | --- |"]
        md += [f"| {m['id']} | {m['status']} | {m['uses']} | {m['helped']} | {m['no_effect']} | {m['text'].replace('|', '/')} |"
               for m in report["memory"][:40]]
        md.append("")
    if report["observations"]:
        md += ["## Where to look", ""] + [f"- {o}" for o in report["observations"]] + [""]
    return "\n".join(md)
