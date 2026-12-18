"""Factory layer: a line of jobs run unattended through gated workflows.

A *line* is a directory::

    line.yaml            settings: parallelism, budget, stop rules, default workflow and inputs
    queue/<job>.yaml     one job each: workflow, inputs, optional corpus_dir, after: [job ids]
    runs/<job>/          the run of that job (a normal agent-forge run directory)
    line_state.json      what happened to every job, totals, canary results, stop record

Unattended does not mean unsupervised. Three things keep a line honest, all in code:

* **Canary.** Before the first job of a workflow starts, that pack's eval suite is run on the offline
  stand-in (its scripted fault cases). If any bad case is accepted, the gates are not catching what
  they claim to catch, and the line refuses to start. The result is cached per pack content hash,
  so an edited pack is checked again.
* **Line stop.** After every job the stop rules are evaluated: too many failures in a row, too high
  a failure rate over the recent jobs, or the line's cost cap reached. A stopped line starts no
  further job until a person restarts it (:func:`restart_line`), and the stop is on record.
* **No self-approval.** A job that ends awaiting a human (final approval, a checkpoint) or a host
  model stays there. The line moves on to other jobs and lists what is waiting in the inbox. Failed
  jobs are not retried by the line; a retry is a person's decision (:func:`retry_job`).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .state import atomic_write_text, now_iso, read_state

__all__ = ["FactoryError", "Line", "LineConfig", "StopRules", "add_job", "init_line", "reset_jobs", "restart_line", "retry_job", "run_line"]

JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
PASSED = {"ACCEPTED", "APPROVED"}
WAITING = {"AWAITING_APPROVAL": "approval", "AWAITING_CHECKPOINT": "checkpoint", "AWAITING_MODEL": "model"}
FAILED = {"BLOCKED", "EXHAUSTED", "FAILED", "REJECTED"}
#: job states. queued -> running -> passed | waiting | failed ; skipped = a job it depends on failed
DONE_STATES = {"passed", "failed", "skipped"}


class FactoryError(RuntimeError):
    pass


class StopRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_consecutive_failures: int = 3  # stop after this many failed jobs in a row (0 = off)
    max_failure_rate: float = 0.5  # stop when more than this share of the last `window` finished jobs failed
    window: int = 10
    min_sample: int = 6  # the rate rule needs at least this many finished jobs
    cost_cap_usd: float | None = None  # stop when the line has spent this much


class LineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "line"
    workflow: str | None = None  # default workflow for jobs that name none
    inputs: dict[str, Any] = Field(default_factory=dict)  # default inputs, overridden per job
    max_parallel: int = 2
    profile: str | None = None
    canary: bool = True  # run each pack's eval suite before its first job; refuse to start on a false accept
    stop: StopRules = Field(default_factory=StopRules)


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    workflow: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    corpus_dir: str | None = None
    after: list[str] = Field(default_factory=list)  # jobs that must have passed first
    note: str = ""


# --------------------------------------------------------------------------- #
# the line on disk
# --------------------------------------------------------------------------- #


class Line:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.config_path = self.root / "line.yaml"
        self.queue = self.root / "queue"
        self.runs = self.root / "runs"
        self.state_path = self.root / "line_state.json"
        self.lock_path = self.root / ".running"
        if not self.config_path.is_file():
            raise FactoryError(f"{self.root} is not a factory line (no line.yaml); create one with `agent-forge factory init`")

    def config(self) -> LineConfig:
        try:
            return LineConfig.model_validate(yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {})
        except (yaml.YAMLError, ValidationError) as exc:
            raise FactoryError(f"{self.config_path}: {exc}") from exc

    def jobs(self) -> list[Job]:
        out, seen = [], set()
        for path in sorted(self.queue.glob("*.yaml")):
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                job = Job.model_validate({"id": path.stem, **raw})
            except (yaml.YAMLError, ValidationError) as exc:
                raise FactoryError(f"{path}: {exc}") from exc
            if job.id != path.stem or not JOB_ID.match(job.id):
                raise FactoryError(f"{path}: the job id must equal the file name and match {JOB_ID.pattern}")
            seen.add(job.id)
            out.append(job)
        for job in out:
            missing = [a for a in job.after if a not in seen]
            if missing or job.id in job.after:
                raise FactoryError(f"job {job.id}: `after` names unknown job(s) or itself: {', '.join(missing) or job.id}")
        return out

    def load(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {"jobs": {}, "canary": {}, "stop": None, "stops": [], "started_at": None, "updated_at": None}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save(self, state: dict[str, Any]) -> None:
        state["updated_at"] = now_iso()
        atomic_write_text(self.state_path, json.dumps(state, indent=2, default=str))

    # ---- views --------------------------------------------------------------------------------- #

    def refresh(self, state: dict[str, Any] | None = None) -> dict[str, Any]:
        """Bring every job record in line with its run directory (a waiting run may have been decided since)."""
        state = state if state is not None else self.load()
        for job in self.jobs():
            rec = state["jobs"].setdefault(job.id, {"state": "queued"})
            run_dir = self.runs / job.id
            if rec["state"] in ("queued", "skipped") or not (run_dir / "state.json").is_file():
                continue
            try:
                run = read_state(run_dir)
            except (OSError, ValueError):
                continue
            _apply_run(rec, str(run.get("status")), run)
        return state

    def board(self) -> dict[str, Any]:
        state = self.refresh()
        jobs = self.jobs()
        rows = []
        for job in jobs:
            rec = state["jobs"].get(job.id, {"state": "queued"})
            rows.append({"id": job.id, "workflow": job.workflow or self.config().workflow, "state": rec["state"],
                         "status": rec.get("status"), "waiting_on": rec.get("waiting_on"), "cost_usd": rec.get("cost_usd", 0.0),
                         "reason": rec.get("reason", ""), "after": job.after, "run_dir": str(self.runs / job.id)})
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        return {"line": self.config().name, "root": str(self.root), "jobs": rows, "counts": counts,
                "cost_usd": round(sum(float(r["cost_usd"] or 0) for r in rows), 6), "stop": state.get("stop"),
                "stops": state.get("stops") or [], "canary": state.get("canary") or {}, "updated_at": state.get("updated_at")}

    def inbox(self) -> list[dict[str, Any]]:
        """Everything that waits for a person or a host model, with the command that moves it on."""
        out = []
        board = self.board()
        if board["stop"]:
            out.append({"kind": "line_stopped", "job": None, "reason": board["stop"]["reason"],
                        "command": f"agent-forge factory restart {self.root} --reviewer <name> --note \"...\""})
        for r in board["jobs"]:
            run_root = f"--runs-root {self.runs}"
            if r["state"] == "waiting":
                command = {"approval": f"agent-forge approve {r['id']} --reviewer <name> {run_root}",
                           "checkpoint": f"agent-forge checkpoint {r['id']} --reviewer <name> {run_root}",
                           "model": f"agent-forge pending {r['id']} {run_root}"}[r["waiting_on"]]
                out.append({"kind": f"awaiting_{r['waiting_on']}", "job": r["id"], "reason": r["reason"], "command": command,
                            "approval_package": str(Path(r["run_dir"]) / "approval_package.md")})
            elif r["state"] == "failed":
                out.append({"kind": "failed", "job": r["id"], "reason": r["reason"],
                            "command": f"agent-forge inspect {r['id']} {run_root}   (then: agent-forge factory retry {self.root} {r['id']})"})
        return out


def _apply_run(rec: dict[str, Any], status: str, run: dict[str, Any]) -> None:
    rec["status"] = status
    rec["cost_usd"] = float((run.get("budget") or {}).get("cost_usd") or 0.0)
    rec["reason"] = str(run.get("reason") or "")[:300]
    if status in PASSED:
        rec.update(state="passed", waiting_on=None)
    elif status in WAITING:
        rec.update(state="waiting", waiting_on=WAITING[status])
    elif status in FAILED:
        rec.update(state="failed", waiting_on=None)
    elif status == "RUNNING":
        rec.update(state="running", waiting_on=None)  # interrupted mid-run: the next line run resumes it


# --------------------------------------------------------------------------- #
# setting a line up
# --------------------------------------------------------------------------- #


def init_line(root: Path, *, name: str | None = None, workflow: str | None = None) -> Line:
    root = Path(root)
    if (root / "line.yaml").exists():
        raise FactoryError(f"{root} already is a factory line")
    (root / "queue").mkdir(parents=True, exist_ok=True)
    config = LineConfig(name=name or root.name, workflow=workflow)
    header = ("# agent-forge factory line. Jobs are the YAML files in queue/.\n"
              "# stop: the line stops itself (and waits for a person) when these are exceeded.\n")
    (root / "line.yaml").write_text(header + yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    return Line(root)


def add_job(line: Line, job_id: str, *, workflow: str | None = None, inputs: dict[str, Any] | None = None,
            corpus_dir: str | None = None, after: list[str] | None = None, note: str = "") -> Path:
    if not JOB_ID.match(job_id):
        raise FactoryError(f"job id {job_id!r} must match {JOB_ID.pattern}")
    path = line.queue / f"{job_id}.yaml"
    if path.exists():
        raise FactoryError(f"job {job_id} already exists")
    if not (workflow or line.config().workflow):
        raise FactoryError("the job names no workflow and line.yaml has no default")
    body = {k: v for k, v in {"workflow": workflow, "inputs": inputs or {}, "corpus_dir": corpus_dir,
                              "after": after or [], "note": note}.items() if v not in (None, [], "", {})}
    line.queue.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False) if body else "{}\n", encoding="utf-8")
    line.jobs()  # validates the whole queue, including `after`
    return path


def restart_line(line: Line, reviewer: str, note: str = "") -> dict[str, Any]:
    """A person clears a line stop. The failures that caused it stay failed and stay on record."""
    if not reviewer.strip():
        raise FactoryError("a restart needs the name of the person who decided it")
    state = line.load()
    if not state.get("stop"):
        raise FactoryError("the line is not stopped")
    cleared = {**state["stop"], "restarted_by": reviewer.strip(), "restarted_at": now_iso(), "note": note}
    state["stops"] = [*(state.get("stops") or []), cleared]
    state["stop"] = None
    # the rules look only at jobs finished after the restart; otherwise the same failures would stop it again
    state["counted_from"] = now_iso()
    line.save(state)
    return cleared


def retry_job(line: Line, job_id: str, reviewer: str) -> dict[str, Any]:
    """A person puts a failed or skipped job back in the queue. Its earlier run directory is kept aside."""
    if not reviewer.strip():
        raise FactoryError("a retry needs the name of the person who decided it")
    state = line.refresh()
    rec = state["jobs"].get(job_id)
    if rec is None or rec["state"] not in ("failed", "skipped"):
        raise FactoryError(f"job {job_id} is not failed or skipped (state: {(rec or {}).get('state', 'unknown')})")
    run_dir = line.runs / job_id
    n = int(rec.get("retries") or 0) + 1
    if run_dir.exists():
        run_dir.rename(line.runs / f"_{job_id}.try{n}")
    state["jobs"][job_id] = {"state": "queued", "retries": n, "retried_by": reviewer.strip(), "retried_at": now_iso(),
                             "previous": {"status": rec.get("status"), "reason": rec.get("reason")}}
    for other in line.jobs():  # jobs that were skipped because of it get their chance again
        if job_id in other.after and state["jobs"].get(other.id, {}).get("state") == "skipped":
            state["jobs"][other.id] = {"state": "queued"}
    line.save(state)
    return state["jobs"][job_id]


def reset_jobs(line: Line, job_ids: list[str], reason: str) -> list[str]:
    """Put jobs back in the queue because their work is out of date, together with every job that depends on them.

    Unlike :func:`retry_job` this is not about failure: the jobs' specification changed (a requirement
    was edited, the plan was replaced). Earlier run directories are kept aside. Returns the reset ids.
    """
    jobs = {j.id: j for j in line.jobs()}
    todo, seen = list(job_ids), []
    while todo:
        jid = todo.pop()
        if jid in seen or jid not in jobs:
            continue
        seen.append(jid)
        todo += [other.id for other in jobs.values() if jid in other.after]
    state = line.refresh()
    for jid in seen:
        rec = state["jobs"].get(jid) or {"state": "queued"}
        run_dir = line.runs / jid
        n = int(rec.get("resets") or 0) + 1
        if run_dir.exists():
            run_dir.rename(line.runs / f"_{jid}.stale{n}")
        state["jobs"][jid] = {"state": "queued", "resets": n, "reset_reason": reason, "reset_at": now_iso(),
                              "retries": rec.get("retries", 0)}
    line.save(state)
    return sorted(seen)


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #


def pack_hash(pack: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in Path(pack).rglob("*") if p.is_file() and "__pycache__" not in p.parts
                       and ".pytest_cache" not in p.parts):
        h.update(path.relative_to(pack).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:20]


async def _canary(line: Line, workflow: str, state: dict[str, Any]) -> dict[str, Any]:
    """Prove, on the offline stand-in, that this pack's gates still stop its known bad cases."""
    from agent_forge import engine
    from agent_forge.runtime import evalsuite

    pack = engine.resolve_workflow_dir(workflow)
    digest = pack_hash(pack)
    cached = (state.get("canary") or {}).get(workflow)
    if cached and cached.get("pack_hash") == digest:
        return cached
    suite = pack / "eval_suite" / "suite.yaml"
    if not suite.is_file():
        result = {"pack_hash": digest, "status": "no_suite", "ok": True, "at": now_iso(),
                  "note": "this pack ships no eval suite: its gates were not checked before the line started"}
    else:
        out_dir = line.root / "canary" / f"{Path(workflow).name}-{digest}"
        report = await evalsuite.run_suite(suite, out_dir=out_dir, profile="mock", pack=pack)
        s = report["summary"]
        bad = [c["id"] for c in report.get("cases", []) if c.get("outcome") in ("false_accept", "false_reject", "error", "expectation_failed")]
        result = {"pack_hash": digest, "status": "passed" if s["correct"] == s["ran"] and not s["false_accepts"] else "failed",
                  "ok": s["correct"] == s["ran"] and not s["false_accepts"], "at": now_iso(), "cases": s["ran"],
                  "false_accepts": s["false_accepts"], "false_rejects": s["false_rejects"], "wrong": bad,
                  "report": str(out_dir / "report.json")}
    state.setdefault("canary", {})[workflow] = result
    return result


def _stop_reason(state: dict[str, Any], rules: StopRules, order: list[str]) -> str | None:
    since = state.get("counted_from") or ""
    finished = [state["jobs"][j] for j in order if state["jobs"].get(j, {}).get("state") in ("passed", "failed", "waiting")
                and state["jobs"][j].get("finished_at") and state["jobs"][j]["finished_at"] > since]
    finished.sort(key=lambda r: r["finished_at"])
    spent = sum(float(r.get("cost_usd") or 0) for r in state["jobs"].values())
    if rules.cost_cap_usd is not None and spent >= rules.cost_cap_usd:
        return f"the line has spent ${spent:.2f}, at or above its cap of ${rules.cost_cap_usd:.2f}"
    run = 0
    for rec in reversed(finished):
        if rec["state"] != "failed":
            break
        run += 1
    if rules.max_consecutive_failures and run >= rules.max_consecutive_failures:
        return f"{run} jobs failed in a row (limit {rules.max_consecutive_failures})"
    recent = finished[-rules.window:]
    if len(recent) >= rules.min_sample:
        rate = sum(1 for r in recent if r["state"] == "failed") / len(recent)
        if rate > rules.max_failure_rate:
            return f"{rate:.0%} of the last {len(recent)} jobs failed (limit {rules.max_failure_rate:.0%})"
    return None


async def run_line(root: Path, *, max_jobs: int | None = None, host: bool = False, on_event: Any = None,
                   separate_agents: bool | None = None, manager: str | None = None) -> dict[str, Any]:
    """Work through the queue until it is empty, the line stops itself, or ``max_jobs`` were started.

    Returns the board. Safe to call again: finished jobs are not run twice, interrupted ones resume,
    and waiting ones are picked up once a person (or the host model) has moved them on.
    """
    from agent_forge import engine

    line = Line(root)
    config = line.config()
    jobs = {j.id: j for j in line.jobs()}
    order = list(jobs)
    try:
        fd = os.open(line.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        raise FactoryError(f"another process is running this line ({line.lock_path}); if it crashed, delete that file") from None

    def emit(kind: str, **data: Any) -> None:
        if on_event:
            on_event({"kind": kind, **data})

    try:
        state = line.refresh()
        state["started_at"] = state.get("started_at") or now_iso()
        if state.get("stop"):
            emit("stopped", reason=state["stop"]["reason"])
            return line.board()

        if config.canary:
            for workflow in sorted({j.workflow or config.workflow or "" for j in jobs.values()
                                    if state["jobs"].get(j.id, {}).get("state") in ("queued", "running", None)}):
                if not workflow:
                    raise FactoryError("a job names no workflow and line.yaml has no default")
                result = await _canary(line, workflow, state)
                emit("canary", workflow=workflow, **result)
                if not result["ok"]:
                    state["stop"] = {"reason": f"canary failed for {workflow}: its gates let through or wrongly blocked "
                                               f"known cases ({', '.join(result.get('wrong') or [])})",
                                     "at": now_iso(), "rule": "canary"}
                    line.save(state)
                    return line.board()
            line.save(state)

        started = 0
        lock = asyncio.Lock()
        slots = max(1, config.max_parallel)

        def ready() -> list[str]:
            changed = True
            while changed:  # a skip can make further jobs skippable, whatever their order in the queue
                changed = False
                for jid in order:
                    rec = state["jobs"].setdefault(jid, {"state": "queued"})
                    deps = [state["jobs"].get(a, {}).get("state") for a in jobs[jid].after]
                    if rec["state"] == "queued" and any(d in ("failed", "skipped") for d in deps):
                        rec.update(state="skipped", reason="a job it depends on did not pass", finished_at=now_iso())
                        emit("job", job=jid, state="skipped")
                        changed = True
            out = []
            for jid in order:
                rec = state["jobs"][jid]
                if rec["state"] == "running" and not rec.get("in_flight"):
                    out.append(jid)  # interrupted earlier: resume
                elif rec["state"] == "queued" and all(state["jobs"].get(a, {}).get("state") == "passed" for a in jobs[jid].after):
                    out.append(jid)
            return out

        async def work(jid: str) -> None:
            job = jobs[jid]
            rec = state["jobs"][jid]
            resume = rec["state"] == "running" and (line.runs / jid / "state.json").is_file()
            rec.update(state="running", in_flight=True, started_at=rec.get("started_at") or now_iso())
            emit("job", job=jid, state="running")
            try:
                if resume:
                    result = await engine.resume_run(jid, runs_root=line.runs, retry_blocked=False)
                else:
                    result = await engine.run_workflow(
                        job.workflow or config.workflow, {**config.inputs, **job.inputs}, runs_root=line.runs, run_id=jid,
                        corpus_dir=Path(job.corpus_dir) if job.corpus_dir else None, profile=config.profile, host=host,
                        separate_agents=separate_agents, manager=manager)
                run = read_state(line.runs / jid)
                _apply_run(rec, result.status, run)
            except Exception as exc:  # noqa: BLE001 - a job that cannot even start is a failed job, not a crashed line
                rec.update(state="failed", status="ERROR", reason=f"{type(exc).__name__}: {exc}"[:300], waiting_on=None)
            rec.update(in_flight=False, finished_at=now_iso())
            emit("job", job=jid, state=rec["state"], status=rec.get("status"), reason=rec.get("reason", ""))
            async with lock:
                reason = _stop_reason(state, config.stop, order)
                if reason and not state.get("stop"):
                    state["stop"] = {"reason": reason, "at": now_iso(), "rule": "stop_rules", "after_job": jid}
                    emit("stopped", reason=reason)
                line.save(state)

        running: set[asyncio.Task] = set()
        in_flight: set[str] = set()
        while True:
            # A job is started only when a slot is free and the line is not stopped at that moment: a stop
            # caused by one job must hold back the next, so jobs are never scheduled ahead.
            if not state.get("stop"):
                for jid in ready():
                    if len(running) >= slots:
                        break
                    if jid in in_flight or (max_jobs is not None and started >= max_jobs):
                        continue
                    in_flight.add(jid)
                    started += 1
                    running.add(asyncio.create_task(work(jid)))
            if not running:
                break
            done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        for rec in state["jobs"].values():
            rec.pop("in_flight", None)
        line.save(state)
        return line.board()
    finally:
        line.lock_path.unlink(missing_ok=True)
