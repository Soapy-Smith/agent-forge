"""Externalised run state: runs/<run_id>/{state.json, trace.jsonl, workspace/, nodes/}.

Nothing about a run lives only in a prompt or in process memory. `RunStore` owns
atomic state.json writes, per-node output persistence, git checkpointing of the
workspace, and the hash-chained append-only trace (`FileTracer`).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def stable_hash(obj: Any) -> str:
    """Deterministic sha256 of any JSON-able object (used for cache keys / invalidation)."""
    data = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}-{threading.get_ident()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class FileTracer:
    """Append-only, hash-chained JSONL trace. Each event carries the sha256 of the previous line.

    Event shape: {"seq", "ts", "kind", "prev", ...data}. `verify_trace()` re-checks the chain.
    """

    def __init__(self, path: Path, run_id: str = ""):
        self.path = Path(path)
        self.run_id = run_id
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq, self._prev = 0, "0" * 64
        if self.path.exists():  # resume: continue the chain
            with open(self.path, "rb") as f:
                for line in f:
                    if line.strip():
                        self._seq += 1
                        self._prev = hashlib.sha256(line.rstrip(b"\n")).hexdigest()

    def emit(self, kind: str, **data: Any) -> None:
        with self._lock:
            self._seq += 1
            event = {"seq": self._seq, "ts": now_iso(), "kind": kind, "run_id": self.run_id, "prev": self._prev}
            event.update(data)
            line = json.dumps(event, default=str, separators=(",", ":"))
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
            self._prev = hashlib.sha256(line.encode()).hexdigest()

    def anchor(self) -> dict[str, Any]:
        """Where the chain stands now: ``{"events": <count>, "head": <sha256 of the last line>}``.

        Stored in state.json so that removing lines from the END of the trace - which a hash
        chain alone cannot see - is detected by ``verify_trace(path, anchor)``.
        """
        with self._lock:
            return {"events": self._seq, "head": self._prev}


def read_trace(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_trace(path: Path, anchor: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Return (ok, message). Detects edited, removed or reordered trace lines.

    A hash chain cannot tell that its tail was cut off, so pass ``anchor`` (the
    ``trace_anchor`` recorded in state.json: event count + hash of the last line at the time
    of the last state write): the trace must then reach that event with that hash. Events
    written after the anchor are allowed (they are still chain-checked).
    """
    prev, seq = "0" * 64, 0
    want_events = int(anchor.get("events") or 0) if isinstance(anchor, dict) else 0
    want_head = str(anchor.get("head") or "") if isinstance(anchor, dict) else ""
    anchor_ok = want_events == 0
    path = Path(path)
    if not path.exists():
        return False, "trace file missing"
    with open(path, "rb") as f:
        for raw in f:
            raw = raw.rstrip(b"\n")
            if not raw.strip():
                continue
            seq += 1
            try:
                ev = json.loads(raw)
            except json.JSONDecodeError:
                return False, f"line {seq}: not valid JSON"
            if ev.get("seq") != seq:
                return False, f"line {seq}: seq mismatch ({ev.get('seq')})"
            if ev.get("prev") != prev:
                return False, f"line {seq}: hash chain broken"
            prev = hashlib.sha256(raw).hexdigest()
            if seq == want_events:
                if prev != want_head:
                    return False, f"line {seq}: does not match the anchor recorded in state.json (trace rewritten)"
                anchor_ok = True
    if not anchor_ok:
        return False, f"trace truncated: {seq} events on disk, state.json recorded {want_events}"
    return True, f"{seq} events, chain intact"


def read_state(run_dir: Path) -> dict[str, Any]:
    """Read ``<run_dir>/state.json`` without creating anything (unlike constructing a RunStore)."""
    return json.loads((Path(run_dir) / "state.json").read_text(encoding="utf-8"))


class RunStore:
    """File-system home of one run.

    Layout:
        <run_dir>/state.json          run status, inputs, budget snapshot, per-node records
        <run_dir>/trace.jsonl         append-only audit trace
        <run_dir>/workspace/          the only directory workers may write to (a git repo)
        <run_dir>/nodes/<id>.json     persisted node outputs (typed edge payloads)
        <run_dir>/approval_package.md human-review bundle
    """

    def __init__(self, run_dir: Path, run_id: str | None = None):
        self.run_dir = Path(run_dir).resolve()
        self.run_id = run_id or self.run_dir.name
        self.workspace = self.run_dir / "workspace"
        self.nodes_dir = self.run_dir / "nodes"
        self.state_path = self.run_dir / "state.json"
        self.trace_path = self.run_dir / "trace.jsonl"
        self._lock = threading.RLock()
        for d in (self.run_dir, self.workspace, self.nodes_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.tracer = FileTracer(self.trace_path, self.run_id)

    # ---- construction ---------------------------------------------------- #

    @classmethod
    def create(cls, runs_root: Path, run_id: str | None = None) -> RunStore:
        run_id = run_id or new_run_id()
        store = cls(Path(runs_root) / run_id, run_id)
        if not store.state_path.exists():
            store.save_state(
                {"run_id": run_id, "status": "RUNNING", "created_at": now_iso(), "nodes": {}, "budget": {}}
            )
        return store

    @classmethod
    def open(cls, runs_root: Path, run_id: str) -> RunStore:
        run_dir = Path(runs_root) / run_id
        if not (run_dir / "state.json").exists():
            raise FileNotFoundError(f"no such run: {run_dir}")
        return cls(run_dir, run_id)

    # ---- state.json ------------------------------------------------------ #

    def load_state(self) -> dict[str, Any]:
        with self._lock:
            if not self.state_path.exists():
                return {"run_id": self.run_id, "status": "RUNNING", "nodes": {}, "budget": {}}
            return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            state["updated_at"] = now_iso()
            state["trace_anchor"] = self.tracer.anchor()  # lets verify_trace detect a cut-off tail
            atomic_write_text(self.state_path, json.dumps(state, indent=2, default=str))

    def update_state(self, **fields: Any) -> dict[str, Any]:
        with self._lock:
            state = self.load_state()
            state.update(fields)
            self.save_state(state)
            return state

    def stamp(self) -> dict[str, Any]:
        """Re-write state.json so its ``trace_anchor`` covers every event emitted so far."""
        return self.update_state()

    def verify_trace(self) -> tuple[bool, str]:
        """Chain check of trace.jsonl plus the truncation check against the stored anchor."""
        anchor = None
        if self.state_path.exists():
            try:
                anchor = self.load_state().get("trace_anchor")
            except (OSError, ValueError):
                return False, "state.json is unreadable, so the trace anchor cannot be checked"
        return verify_trace(self.trace_path, anchor)

    # ---- per-node records ------------------------------------------------ #

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        return self.load_state().get("nodes", {}).get(node_id)

    def set_node(self, node_id: str, **fields: Any) -> dict[str, Any]:
        """Merge fields into the node record (e.g. status, input_hash, attempts, defects, reason)."""
        with self._lock:
            state = self.load_state()
            rec = state.setdefault("nodes", {}).setdefault(node_id, {})
            rec.update(fields)
            self.save_state(state)
            return rec

    def save_node_output(self, node_id: str, output: Any) -> Path:
        path = self.nodes_dir / f"{node_id}.json"
        atomic_write_text(path, json.dumps(output, indent=2, default=str))
        return path

    def load_node_output(self, node_id: str) -> Any:
        path = self.nodes_dir / f"{node_id}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    # ---- git checkpointing of the workspace ------------------------------- #

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.update(
            GIT_AUTHOR_NAME="agent-forge", GIT_AUTHOR_EMAIL="agent-forge@localhost",
            GIT_COMMITTER_NAME="agent-forge", GIT_COMMITTER_EMAIL="agent-forge@localhost",
            GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
        )
        return subprocess.run(
            ["git", "-C", str(self.workspace), *args], check=False, capture_output=True, text=True, env=env,
            timeout=60,
        )

    def init_git(self) -> bool:
        """Initialise the workspace repo (idempotent). Returns False if git is unavailable."""
        with self._lock:
            try:
                if not (self.workspace / ".git").exists():
                    if self._git("init", "-q").returncode != 0:
                        return False
                    self._git("commit", "-q", "--allow-empty", "-m", "run start")
                return True
            except (OSError, subprocess.SubprocessError):
                return False

    def checkpoint(self, message: str, paths: list[str] | None = None) -> str | None:
        """Commit the workspace and return the commit sha (None if git is unavailable).

        paths=None commits everything. A list scopes the commit to those workspace-relative
        paths, so parallel nodes sharing one workspace never commit each other's in-flight
        files; an empty list records an empty marker commit.
        """
        with self._lock:
            if not self.init_git():
                return None
            if paths is None:
                self._git("add", "-A")
                self._git("commit", "-q", "--allow-empty", "-m", message)
            else:
                existing = [p for p in paths if (self.workspace / p).exists() or self._tracked(p)]
                if existing:
                    self._git("add", "-A", "--", *existing)
                    self._git("commit", "-q", "--allow-empty", "-m", message, "--", *existing)
                else:
                    self._git("commit", "-q", "--allow-empty", "--only", "-m", message)
            out = self._git("rev-parse", "HEAD")
            return out.stdout.strip() or None

    def _tracked(self, path: str) -> bool:
        return bool(self._git("ls-files", "--", path).stdout.strip())

    def discard_changes(self, paths: list[str] | None = None) -> bool:
        """Discard an attempt: reset to the last checkpoint.

        paths=None resets the whole workspace. A list resets only those paths (tracked files
        restored, untracked ones removed); an empty list is a no-op.
        """
        with self._lock:
            if not self.init_git():
                return False
            if paths is None:
                ok = self._git("reset", "-q", "--hard", "HEAD").returncode == 0
                self._git("clean", "-fdq")
                return ok
            for p in paths:
                if self._tracked(p):
                    self._git("checkout", "-q", "HEAD", "--", p)
                self._git("clean", "-fdq", "--", p)
            return True

    def head(self) -> str | None:
        if not (self.workspace / ".git").exists():
            return None
        return self._git("rev-parse", "HEAD").stdout.strip() or None

    def dirty_paths(self) -> list[str] | None:
        """Workspace paths that differ from the last checkpoint (None if git is unavailable)."""
        if not (self.workspace / ".git").exists():
            return None
        try:
            out = self._git("status", "--porcelain", "--untracked-files=all")
        except (OSError, subprocess.SubprocessError):
            return None
        if out.returncode != 0:
            return None
        return [line[3:].strip() for line in out.stdout.splitlines() if line.strip()]
