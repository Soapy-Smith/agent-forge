"""Evaluate a workflow, not a paragraph: run a fixed set of cases and report the numbers.

A demo that works says little about a system. This runs every case of a suite end to end
(same runtime, same gates) and measures what the sources call the things that matter:

    quality     accepted results (and whether each case ended the way it should)
    integrity   false accepts: a run that should have been stopped was accepted
    usefulness  false rejects: a run that should have passed was not accepted
    recovery    runs that needed a repair and were then accepted without help
    efficiency  cost, tokens and tool calls per ACCEPTED result (not per model call)

Run the same suite when the model, a tool, a gate or the graph changes, and compare reports.

suite.yaml
----------
    name: verified_brief core
    workflow: verified_brief          # default for every case (name or path, relative to the suite file)
    cases:
      - id: contradictory_sources
        inputs: {question: "..."}
        corpus: corpus_x              # optional, relative to the suite file
        should_accept: true           # the label: is ACCEPTED the right outcome for this case?
        expect:                       # optional extra checks on an accepted run
          status: ACCEPTED
          artifact_contains: {brief.md: ["$41.7 million"]}
          artifact_not_contains: {brief.md: ["$900 million"]}
        responder_factory: responders.py:hallucinate_once   # optional fault injection (mock profile only)
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent_forge import engine
from agent_forge.runtime.contracts import resolve_callable
from agent_forge.runtime.llm import MockProvider, load_models_config
from agent_forge.runtime.state import now_iso

ACCEPTED = ("ACCEPTED", "AWAITING_APPROVAL")


class SuiteError(ValueError):
    pass


@dataclass
class CaseResult:
    id: str
    workflow: str
    should_accept: bool
    status: str = ""  # run status, or SKIPPED / ERROR
    accepted: bool = False
    correct: bool = False  # ended the way the label says, and every `expect` check held
    outcome: str = ""  # true_accept | true_reject | false_accept | false_reject | expectation_failed | skipped | error
    repaired: bool = False  # at least one node needed more than one attempt
    attempts: int = 0
    repairs: int = 0
    cost_usd: float = 0.0
    tokens: int = 0
    tool_calls: int = 0
    duration_s: float = 0.0
    defects: list[str] = field(default_factory=list)  # unresolved defect codes
    failures: list[str] = field(default_factory=list)  # `expect` checks that did not hold
    note: str = ""
    run_id: str = ""


def load_suite(path: Path) -> dict[str, Any]:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SuiteError(f"{path}: cannot read suite ({exc})") from exc
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise SuiteError(f"{path}: a suite needs a non-empty `cases` list")
    seen: set[str] = set()
    for i, case in enumerate(data["cases"]):
        if not isinstance(case, dict) or not case.get("id"):
            raise SuiteError(f"{path}: cases[{i}] needs an `id`")
        if case["id"] in seen:
            raise SuiteError(f"{path}: duplicate case id {case['id']!r}")
        seen.add(case["id"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(case["id"])):
            raise SuiteError(f"{path}: case id {case['id']!r} may only use letters, digits, '.', '_' and '-'")
        if "should_accept" not in case:
            raise SuiteError(f"{path}: case {case['id']!r} needs `should_accept: true|false` (the label)")
        if not (case.get("workflow") or data.get("workflow")):
            raise SuiteError(f"{path}: case {case['id']!r} has no workflow and the suite sets no default")
        unknown = set(case) - {"id", "workflow", "inputs", "corpus", "should_accept", "expect", "responder_factory",
                               "description", "tags"}
        if unknown:
            raise SuiteError(f"{path}: case {case['id']!r} has unknown key(s): {', '.join(sorted(unknown))}")
    data["_path"] = str(path.resolve())
    return data


def find_suite(target: str) -> Path:
    """A suite file, or a workflow name/path whose pack ships eval_suite/suite.yaml."""
    p = Path(target)
    if p.is_file():
        return p
    try:
        pack = engine.resolve_workflow_dir(target)
    except engine.EngineError as exc:
        raise SuiteError(f"{target!r} is neither a suite file nor a workflow: {exc}") from exc
    suite = pack / "eval_suite" / "suite.yaml"
    if not suite.is_file():
        raise SuiteError(f"workflow {target!r} ships no eval suite ({suite})")
    return suite


def _resolve_workflow(ref: str, base: Path) -> Path:
    candidate = (base / ref)
    if candidate.is_dir() and (candidate / "contract.yaml").exists():
        return candidate.resolve()
    return engine.resolve_workflow_dir(ref)


def _check_expectations(expect: dict[str, Any], result: engine.RunResult) -> list[str]:
    failures: list[str] = []
    workspace = result.run_dir / "workspace"
    if "status" in expect and result.status != expect["status"]:
        failures.append(f"status is {result.status}, expected {expect['status']}")
    if "status_in" in expect and result.status not in expect["status_in"]:
        failures.append(f"status is {result.status}, expected one of {expect['status_in']}")
    for key, want in (expect.get("output") or {}).items():
        got = result.output.get(key) if isinstance(result.output, dict) else None
        if got != want:
            failures.append(f"output.{key} is {got!r}, expected {want!r}")
    for kind, should_have in (("artifact_contains", True), ("artifact_not_contains", False)):
        for rel, needles in (expect.get(kind) or {}).items():
            path = workspace / rel
            text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
            if text is None:
                failures.append(f"artifact {rel} does not exist")
                continue
            for needle in needles if isinstance(needles, list) else [needles]:
                if (str(needle) in text) != should_have:
                    failures.append(f"artifact {rel} {'lacks' if should_have else 'contains'} {str(needle)!r}")
    return failures


async def run_case(case: dict[str, Any], suite: dict[str, Any], *, runs_root: Path, profile: str | None,
                   models_path: Path | None, mock_active: bool) -> CaseResult:
    base = Path(suite["_path"]).parent
    workflow_ref = str(case.get("workflow") or suite.get("_pack") or suite["workflow"])
    res = CaseResult(id=str(case["id"]), workflow=workflow_ref, should_accept=bool(case["should_accept"]))
    if case.get("responder_factory") and not mock_active:
        res.status, res.outcome = "SKIPPED", "skipped"
        res.note = "fault-injection case: needs the mock profile (a real model cannot be scripted)"
        return res
    started = time.monotonic()
    try:
        pack = _resolve_workflow(workflow_ref, base)
        provider = None
        if case.get("responder_factory"):
            factory = resolve_callable(str(case["responder_factory"]), base)
            provider = MockProvider(factory(pack))
        corpus = (base / str(case["corpus"])).resolve() if case.get("corpus") else None
        result = await engine.run_workflow(
            pack, dict(case.get("inputs") or {}), runs_root=runs_root, run_id=res.id, profile=profile,
            models_path=models_path, provider=provider, corpus_dir=corpus,
            # each case gets its own empty memory: a case must not be helped by what an earlier case learned
            memory_root=runs_root.parent / "memory" / res.id,
        )
    except Exception as exc:  # noqa: BLE001 - a crashing case is a result, not a reason to lose the suite
        res.status, res.outcome, res.note = "ERROR", "error", f"{type(exc).__name__}: {exc}"[:400]
        res.duration_s = round(time.monotonic() - started, 3)
        return res
    res.duration_s = round(time.monotonic() - started, 3)
    res.run_id, res.status = result.run_id, result.status
    res.accepted = result.status in ACCEPTED
    attempts = [int(n.get("attempts") or 0) for n in result.nodes.values()]
    res.attempts, res.repairs = sum(attempts), sum(max(0, a - 1) for a in attempts)
    res.repaired = res.repairs > 0
    res.cost_usd = float(result.budget.get("cost_usd") or 0.0)
    res.tokens = int(result.budget.get("prompt_tokens") or 0) + int(result.budget.get("completion_tokens") or 0)
    res.tool_calls = int(result.budget.get("tool_calls") or 0)
    res.defects = sorted({str(d.get("code")) for n in result.nodes.values() for d in n.get("defects") or []
                          if n.get("status") != "ACCEPTED"} | {str(d.get("code")) for d in result.defects})
    if res.accepted:
        res.failures = _check_expectations(dict(case.get("expect") or {}), result)
    if res.accepted and not res.should_accept:
        res.outcome = "false_accept"
    elif not res.accepted and res.should_accept:
        res.outcome = "false_reject"
    elif res.failures:
        res.outcome = "expectation_failed"
    else:
        res.outcome = "true_accept" if res.accepted else "true_reject"
    res.correct = res.outcome in ("true_accept", "true_reject")
    return res


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    ran = [r for r in results if r.outcome not in ("skipped", "error")]
    accepted = [r for r in ran if r.accepted]
    good = [r for r in ran if r.outcome == "true_accept"]
    should_pass = [r for r in ran if r.should_accept]
    should_stop = [r for r in ran if not r.should_accept]

    def per(total: float, n: int) -> float | None:
        return round(total / n, 6) if n else None

    return {
        "cases": len(results), "ran": len(ran),
        "skipped": sum(r.outcome == "skipped" for r in results), "errors": sum(r.outcome == "error" for r in results),
        "correct": sum(r.correct for r in ran),
        "accepted": len(accepted), "true_accepts": len(good),
        "false_accepts": sum(r.outcome == "false_accept" for r in ran),
        "false_rejects": sum(r.outcome == "false_reject" for r in ran),
        "expectation_failures": sum(r.outcome == "expectation_failed" for r in ran),
        "false_accept_rate": per(sum(r.outcome == "false_accept" for r in ran), len(should_stop)),
        "false_reject_rate": per(sum(r.outcome == "false_reject" for r in ran), len(should_pass)),
        "repaired_then_accepted": sum(r.repaired and r.outcome == "true_accept" for r in ran),
        "needed_repair": sum(r.repaired for r in ran),
        "good_needing_repair": sum(r.repaired and r.should_accept for r in ran),
        "attempts": sum(r.attempts for r in ran),
        "cost_usd": round(sum(r.cost_usd for r in ran), 6),
        "tokens": sum(r.tokens for r in ran), "tool_calls": sum(r.tool_calls for r in ran),
        # the denominators are correctly accepted results: work that failed still has to be paid for
        "cost_per_accepted_usd": per(sum(r.cost_usd for r in ran), len(good)),
        "tokens_per_accepted": per(sum(r.tokens for r in ran), len(good)),
        "tool_calls_per_accepted": per(sum(r.tool_calls for r in ran), len(good)),
        "duration_s": round(sum(r.duration_s for r in ran), 3),
    }


async def run_suite(suite_path: Path, *, out_dir: Path, profile: str | None = None, models_path: Path | None = None,
                    only: list[str] | None = None, pack: Path | None = None) -> dict[str, Any]:
    """``pack``: test this pack directory instead of the workflow the suite names (for a copy of a pack)."""
    suite = load_suite(suite_path)
    if pack is not None:
        suite["_pack"] = str(Path(pack).resolve())
    cfg = load_models_config(models_path)
    active = cfg.active_profile_name(profile)
    _, worker = cfg.resolve_role("worker", profile)
    mock_active = str(worker.model).startswith("mock/")
    cases = [c for c in suite["cases"] if not only or c["id"] in only]
    unknown = sorted(set(only or []) - {c["id"] for c in suite["cases"]})
    if unknown:
        raise SuiteError(f"no such case(s): {', '.join(unknown)}")
    out_dir = Path(out_dir)
    runs_root = out_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    results = [await run_case(c, suite, runs_root=runs_root, profile=profile, models_path=models_path,
                              mock_active=mock_active) for c in cases]  # one at a time: comparable timings
    report = {
        "suite": suite.get("name") or Path(suite_path).stem, "suite_path": suite["_path"], "generated_at": now_iso(),
        "profile": active, "worker_model": str(worker.model), "runs_root": str(runs_root),
        "summary": summarize(results), "cases": [asdict(r) for r in results],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


LOWER_IS_BETTER = ("false_accepts", "false_rejects", "expectation_failures", "errors", "needed_repair", "attempts",
                   "cost_usd", "tokens", "tool_calls", "cost_per_accepted_usd", "tokens_per_accepted",
                   "tool_calls_per_accepted", "false_accept_rate", "false_reject_rate")  # not duration: it is noise
HIGHER_IS_BETTER = ("correct", "true_accepts", "repaired_then_accepted")


def compare(report: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Metric deltas against an earlier report, and the cases whose outcome changed."""
    now, was = report["summary"], baseline["summary"]
    deltas = {}
    for key in (*HIGHER_IS_BETTER, *LOWER_IS_BETTER):
        a, b = now.get(key), was.get(key)
        if isinstance(a, int | float) and isinstance(b, int | float) and a != b:
            better = (a > b) if key in HIGHER_IS_BETTER else (a < b)
            deltas[key] = {"was": b, "now": a, "better": better}
    before = {c["id"]: c for c in baseline.get("cases", [])}
    changed = [{"id": c["id"], "was": before[c["id"]]["outcome"], "now": c["outcome"]}
               for c in report["cases"] if c["id"] in before and before[c["id"]]["outcome"] != c["outcome"]]
    regressed = any(c["now"] in ("false_accept", "false_reject", "expectation_failed", "error")
                    and c["was"] in ("true_accept", "true_reject") for c in changed)
    return {"baseline_profile": baseline.get("profile"), "deltas": deltas, "changed_cases": changed, "regressed": regressed}
