"""Decisions and memory: two kinds of remembered knowledge, kept apart from context and history.

Four things are easy to blur and should not be:

    context        what the model is shown for its next decision (assembled per call)
    task state     where this run stands (state.json, written by the loop and the graph)
    event history  what happened (trace.jsonl)
    decisions      what this run has established, ruled out, or left open   -> DecisionLog (per run)
    memory         knowledge worth keeping across runs                      -> MemoryStore (cross-run)

DecisionLog is an append-only file in the run directory. Its point is that a retry, or a run
resumed days later, starts from what was already ruled out instead of rediscovering it.

MemoryStore holds entries that outlive a run. An entry without scope, origin and a way to become
obsolete is a liability, so every entry has all three:

    scope        where it applies: global, one workflow, or one exact corpus
    origin       the run, node and workspace commit it came from
    obsolescence an expiry date, and/or conditions that must still hold (e.g. the corpus
                 fingerprint it was learned on); it can also be retired by hand

A run never writes to the store directly. Workers *propose* entries; the engine commits them only
when the run is accepted (after human approval, where the contract requires it). Work that the
gates rejected leaves nothing behind.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agent_forge.runtime.corpus import tokenize
from agent_forge.runtime.state import atomic_write_text, now_iso

DECISION_KINDS = ("confirmed", "rejected", "unverified", "assumption", "decision")
MEMORY_KINDS = ("fact", "lesson", "convention", "preference")
OUTCOMES = ("helped", "no_effect")
RETIRE_AFTER = 3  # uses without a measured effect before an entry is retired
MAX_TEXT = 2000
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _thread_lock(path: Path) -> threading.RLock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(str(path), threading.RLock())


@contextlib.contextmanager
def _file_lock(path: Path):
    """Exclusive lock for read-modify-write on a store file (threads and processes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with _thread_lock(path), open(lock_path, "a+") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            locked = True
        except (ImportError, OSError):
            locked = False  # no flock on this platform: the thread lock still serialises this process
        try:
            yield
        finally:
            if locked:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _parse(ts: Any) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(ts))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # a torn last line from a crash is skipped, not fatal
    return out


# --------------------------------------------------------------------------- #
# per-run decision record
# --------------------------------------------------------------------------- #


class DecisionLog:
    """Append-only record of what a run established, ruled out or left open: <run_dir>/decisions.jsonl."""

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "decisions.jsonl"

    def append(self, kind: str, statement: str, *, node_id: str = "", attempt: int = 0,
               evidence: list[str] | None = None, source: str = "worker", data: dict[str, Any] | None = None) -> dict[str, Any]:
        if kind not in DECISION_KINDS:
            raise ValueError(f"decision kind must be one of {', '.join(DECISION_KINDS)}")
        statement = " ".join(str(statement).split())[:MAX_TEXT]
        if not statement:
            raise ValueError("a decision needs a statement")
        with _file_lock(self.path):
            existing = _read_jsonl(self.path)
            for prior in existing:  # a replayed attempt (host mode, crash-resume) must not record the same thing twice
                if (prior.get("kind"), prior.get("statement"), prior.get("node_id"), prior.get("attempt")) == (
                        kind, statement, node_id, attempt):
                    return prior
            n = len(existing) + 1
            entry = {
                "id": f"D{n}", "ts": now_iso(), "kind": kind, "statement": statement, "node_id": node_id,
                "attempt": attempt, "evidence": [str(e)[:500] for e in (evidence or [])][:20],
                "source": source,  # "runtime" (recorded by the loop) or "worker"
                "data": data or {},
            }
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        return entry

    def read(self, *, node_id: str | None = None, kinds: tuple[str, ...] | list[str] | None = None) -> list[dict[str, Any]]:
        out = _read_jsonl(self.path)
        if node_id is not None:
            out = [e for e in out if e.get("node_id") == node_id]
        if kinds:
            out = [e for e in out if e.get("kind") in kinds]
        return out


# --------------------------------------------------------------------------- #
# cross-run memory store
# --------------------------------------------------------------------------- #


def scope_file(scope: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", scope).strip("_") + ".jsonl"


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


class MemoryStore:
    """File-backed store: one JSONL file per scope under `root`. Every change is a locked rewrite."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, scope: str) -> Path:
        return self.root / scope_file(scope)

    def _load(self, scope: str) -> list[dict[str, Any]]:
        return _read_jsonl(self._path(scope))

    def _save(self, scope: str, entries: list[dict[str, Any]]) -> None:
        atomic_write_text(self._path(scope), "".join(json.dumps(e, default=str) + "\n" for e in entries))

    def scopes(self) -> list[str]:
        if not self.root.is_dir():
            return []
        found = set()
        for path in sorted(self.root.glob("*.jsonl")):
            for entry in _read_jsonl(path)[:1]:
                found.add(str(entry.get("scope")))
        return sorted(found)

    # ---- writing ----------------------------------------------------------- #

    def add(self, *, scope: str, kind: str, text: str, origin: dict[str, Any], data: dict[str, Any] | None = None,
            ttl_days: int | None = 90, valid_while: dict[str, Any] | None = None, now: datetime | None = None) -> dict[str, Any]:
        """Store an entry. An active entry with the same scope, kind and text is refreshed, not duplicated."""
        if kind not in MEMORY_KINDS:
            raise ValueError(f"memory kind must be one of {', '.join(MEMORY_KINDS)}")
        text = " ".join(str(text).split())[:MAX_TEXT]
        if not text or not scope:
            raise ValueError("a memory entry needs a scope and a text")
        if not origin or not origin.get("run_id"):
            raise ValueError("a memory entry needs an origin (the run it came from)")
        now = now or datetime.now(UTC)
        expires = (now + timedelta(days=ttl_days)).isoformat(timespec="seconds") if ttl_days is not None else None
        with _file_lock(self._path(scope)):
            entries = self._load(scope)
            for entry in entries:
                if entry.get("status") == "active" and entry.get("kind") == kind and _norm(entry.get("text", "")) == _norm(text):
                    entry.update(data=data or {}, expires_at=expires, valid_while=valid_while or {},
                                 refreshed_at=now.isoformat(timespec="seconds"))
                    entry.setdefault("origins", [entry["origin"]])
                    if origin not in entry["origins"]:
                        entry["origins"].append(origin)
                    self._save(scope, entries)
                    return entry
            for entry in entries:
                # The same lesson was measured before and never helped: it is not learned a second time.
                if (entry.get("status") == "retired" and entry.get("kind") == kind and (entry.get("stats") or {}).get("runs")
                        and not (entry.get("stats") or {}).get("helped") and _norm(entry.get("text", "")) == _norm(text)
                        and (entry.get("valid_while") or {}) == (valid_while or {})):
                    return entry
            entry = {
                "id": "M-" + uuid.uuid4().hex[:10], "scope": scope, "kind": kind, "text": text, "data": data or {},
                "origin": origin, "created_at": now.isoformat(timespec="seconds"), "expires_at": expires,
                "valid_while": valid_while or {}, "status": "active", "uses": 0, "last_used_at": None,
            }
            entries.append(entry)
            self._save(scope, entries)
            return entry

    def retire(self, entry_id: str, reason: str) -> dict[str, Any] | None:
        for scope in self.scopes():
            with _file_lock(self._path(scope)):
                entries = self._load(scope)
                for entry in entries:
                    if entry.get("id") == entry_id:
                        entry.update(status="retired", retired_at=now_iso(), retired_reason=str(reason)[:500])
                        self._save(scope, entries)
                        return entry
        return None

    def prune(self, now: datetime | None = None) -> list[str]:
        """Mark entries past their expiry date as expired. Returns their ids."""
        now = now or datetime.now(UTC)
        expired = []
        for scope in self.scopes():
            with _file_lock(self._path(scope)):
                entries = self._load(scope)
                changed = False
                for entry in entries:
                    due = _parse(entry.get("expires_at"))
                    if entry.get("status") == "active" and due and due <= now:
                        entry.update(status="expired", expired_at=now.isoformat(timespec="seconds"))
                        expired.append(entry["id"])
                        changed = True
                if changed:
                    self._save(scope, entries)
        return expired

    def mark_used(self, ids: list[str], run_id: str) -> None:
        wanted = set(ids)
        for scope in self.scopes():
            with _file_lock(self._path(scope)):
                entries = self._load(scope)
                hit = False
                for entry in entries:
                    if entry.get("id") in wanted:
                        entry["uses"] = int(entry.get("uses") or 0) + 1
                        entry["last_used_at"] = now_iso()
                        entry["last_used_by"] = run_id
                        hit = True
                if hit:
                    self._save(scope, entries)

    def record_outcomes(self, run_id: str, outcomes: dict[str, dict[str, Any]], *, retire_after: int = RETIRE_AFTER) -> dict[str, Any]:
        """Book what an accepted run measured about the entries it used: {entry id: {outcome, evidence}}.

        ``helped`` / ``no_effect`` are counted per entry (once per run). An entry that was used
        ``retire_after`` times and never helped is retired: memory that does not earn its place goes.
        Returns {"recorded": [ids], "retired": [ids]}.
        """
        recorded, retired = [], []
        for scope in self.scopes():
            with _file_lock(self._path(scope)):
                entries = self._load(scope)
                changed = False
                for entry in entries:
                    got = outcomes.get(str(entry.get("id")))
                    if not got or got.get("outcome") not in OUTCOMES:
                        continue
                    stats = entry.setdefault("stats", {"helped": 0, "no_effect": 0, "runs": []})
                    if any(r.get("run_id") == run_id for r in stats["runs"]):
                        continue  # a run counts once, however often it is settled
                    stats[got["outcome"]] = int(stats.get(got["outcome"]) or 0) + 1
                    stats["runs"] = [*stats["runs"], {"run_id": run_id, "outcome": got["outcome"], "at": now_iso(),
                                                      "evidence": str(got.get("evidence") or "")[:300]}][-20:]
                    recorded.append(entry["id"])
                    changed = True
                    if (entry.get("status") == "active" and not stats["helped"] and retire_after > 0
                            and stats["no_effect"] >= retire_after):
                        entry.update(status="retired", retired_at=now_iso(),
                                     retired_reason=f"used {stats['no_effect']} times without a measured effect")
                        retired.append(entry["id"])
                if changed:
                    self._save(scope, entries)
        return {"recorded": recorded, "retired": retired}

    # ---- reading ----------------------------------------------------------- #

    @staticmethod
    def applies(entry: dict[str, Any], *, conditions: dict[str, Any] | None = None, now: datetime | None = None) -> tuple[bool, str]:
        """(usable, why not). Usable = active, not past expiry, and every `valid_while` condition still holds."""
        now = now or datetime.now(UTC)
        if entry.get("status") != "active":
            return False, str(entry.get("status"))
        due = _parse(entry.get("expires_at"))
        if due and due <= now:
            return False, "expired"
        for key, want in (entry.get("valid_while") or {}).items():
            if (conditions or {}).get(key) != want:
                return False, f"{key} changed"
        return True, ""

    def list(self, scopes: list[str] | None = None, *, include_inactive: bool = False,
             conditions: dict[str, Any] | None = None, now: datetime | None = None) -> list[dict[str, Any]]:
        """Entries with a `usable` flag. With `conditions`, an entry whose `valid_while` no longer holds is
        unusable; without, only status and expiry are judged."""
        out = []
        for scope in scopes if scopes is not None else self.scopes():
            for entry in self._load(scope):
                probe = entry if conditions is not None else {**entry, "valid_while": {}}
                usable, why = self.applies(probe, conditions=conditions, now=now)
                if usable or include_inactive:
                    out.append({**entry, "usable": usable, **({"unusable_because": why} if not usable else {})})
        return out

    def search(self, query: str, scopes: list[str], *, limit: int = 5, kinds: list[str] | None = None,
               conditions: dict[str, Any] | None = None, now: datetime | None = None) -> list[dict[str, Any]]:
        """Usable entries in the given scopes, ranked by word overlap with the query."""
        terms = set(tokenize(query))
        scored = []
        for scope in scopes:
            for entry in self._load(scope):
                if kinds and entry.get("kind") not in kinds:
                    continue
                if not self.applies(entry, conditions=conditions or {}, now=now)[0]:
                    continue
                words = set(tokenize(entry.get("text", "") + " " + json.dumps(entry.get("data") or {}, default=str)))
                overlap = len(terms & words) / (len(terms) or 1)
                if overlap > 0 or not terms:
                    scored.append((overlap, helped_rate(entry), str(entry.get("created_at")), entry))
        # best match first; among equal matches, the entry that has measurably helped more often
        scored.sort(key=lambda s: (-s[0], -s[1], s[2]))
        return [e for *_, e in scored[:limit]]


# --------------------------------------------------------------------------- #
# proposals: what a run would like remembered, held until the run is accepted
# --------------------------------------------------------------------------- #


def helped_rate(entry: dict[str, Any]) -> float:
    """Share of measured uses in which the entry helped; 0.5 while nothing was measured (no prior either way)."""
    stats = entry.get("stats") or {}
    helped, none = int(stats.get("helped") or 0), int(stats.get("no_effect") or 0)
    return helped / (helped + none) if helped + none else 0.5


class Feedback:
    """<run_dir>/memory_feedback.jsonl: what a run measured about the memory entries it used.

    Like a proposal, it is only booked if the run is accepted: a failed run teaches nothing, in
    either direction.
    """

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "memory_feedback.jsonl"

    def report(self, entry_id: str, outcome: str, *, evidence: str = "", node_id: str = "", attempt: int = 0) -> dict[str, Any]:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}")
        row = {"id": str(entry_id), "outcome": outcome, "evidence": str(evidence)[:300], "node_id": node_id,
               "attempt": attempt, "ts": now_iso()}
        with _file_lock(self.path), open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def merged(self, accepted_nodes: set[str] | None = None) -> dict[str, dict[str, Any]]:
        """One outcome per entry: the latest report of each node, and "helped" wins if any node saw help."""
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for row in _read_jsonl(self.path):
            if accepted_nodes is None or not row.get("node_id") or row["node_id"] in accepted_nodes:
                latest[(str(row.get("node_id")), str(row.get("id")))] = row
        out: dict[str, dict[str, Any]] = {}
        for (_, entry_id), row in latest.items():
            if entry_id not in out or row["outcome"] == "helped":
                out[entry_id] = row
        return out


def corpus_fingerprint(documents: dict[str, dict[str, Any]]) -> str:
    """Identity of an exact corpus: a hash over every document's path and content hash."""
    body = json.dumps(sorted((path, str(doc.get("doc_sha256"))) for path, doc in documents.items()))
    return hashlib.sha256(body.encode()).hexdigest()[:16]


class Proposals:
    """<run_dir>/memory_proposals.jsonl: entries proposed by workers, committed by the engine on acceptance."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "memory_proposals.jsonl"
        self.done_path = self.run_dir / "memory_committed.json"

    def propose(self, *, key: str, scope: str, kind: str, text: str, data: dict[str, Any] | None, ttl_days: int | None,
                valid_while: dict[str, Any] | None, node_id: str, attempt: int, limit: int) -> dict[str, Any]:
        if kind not in MEMORY_KINDS:
            raise ValueError(f"memory kind must be one of {', '.join(MEMORY_KINDS)}")
        text = " ".join(str(text).split())[:MAX_TEXT]
        if not text:
            raise ValueError("a memory entry needs a text")
        with _file_lock(self.path):
            current = self.pending()
            if key not in {p["key"] for p in current} and len(current) >= limit:
                raise OverflowError(f"this run may propose at most {limit} memory entries")
            entry = {"key": key, "scope": scope, "kind": kind, "text": text, "data": data or {}, "ttl_days": ttl_days,
                     "valid_while": valid_while or {}, "node_id": node_id, "attempt": attempt, "ts": now_iso()}
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        return entry

    def pending(self) -> list[dict[str, Any]]:
        """The latest proposal per key (a later attempt replaces what an earlier one proposed)."""
        latest: dict[str, dict[str, Any]] = {}
        for entry in _read_jsonl(self.path):
            latest[str(entry.get("key"))] = entry
        return list(latest.values())

    def outcome(self) -> dict[str, Any] | None:
        if not self.done_path.is_file():
            return None
        try:
            return json.loads(self.done_path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def commit(self, store: MemoryStore, *, origin: dict[str, Any], accepted_nodes: set[str] | None = None) -> list[dict[str, Any]]:
        """Write the pending proposals to the store (once). Proposals of nodes that did not pass are dropped."""
        if self.outcome() is not None:
            return []
        committed, dropped = [], []
        for prop in self.pending():
            if accepted_nodes is not None and prop.get("node_id") and prop["node_id"] not in accepted_nodes:
                dropped.append(prop["key"])
                continue
            entry = store.add(
                scope=prop["scope"], kind=prop["kind"], text=prop["text"], data=prop.get("data"),
                ttl_days=prop.get("ttl_days"), valid_while=prop.get("valid_while"),
                origin={**origin, "node_id": prop.get("node_id", ""), "attempt": prop.get("attempt", 0)},
            )
            if entry.get("status") == "active":
                committed.append(entry)
            else:
                dropped.append(prop["key"])  # already tried and retired for having no effect
        atomic_write_text(self.done_path, json.dumps(
            {"status": "committed", "at": now_iso(), "entries": [e["id"] for e in committed], "dropped": dropped,
             "store": str(store.root)}, indent=2))
        return committed

    def discard(self, reason: str) -> int:
        """Record that nothing from this run is kept (the run did not pass). Idempotent."""
        if self.outcome() is not None:
            return 0
        pending = self.pending()
        if pending or self.path.exists():
            atomic_write_text(self.done_path, json.dumps(
                {"status": "discarded", "at": now_iso(), "reason": reason, "entries": [],
                 "dropped": [p["key"] for p in pending]}, indent=2))
        return len(pending)


def settle_run_memory(run_dir: Path, state: dict[str, Any], status: str, tracer: Any = None) -> dict[str, Any]:
    """Apply a run's final status to its memory proposals: commit them if it passed, drop them if not.

    ACCEPTED / APPROVED commit; AWAITING_APPROVAL and AWAITING_MODEL leave them pending; anything else
    discards. Safe to call more than once.
    """
    info = state.get("memory") or {}
    proposals = Proposals(run_dir)
    if not info.get("root"):
        return {"status": "off", "entries": []}
    if status in ("AWAITING_APPROVAL", "AWAITING_MODEL", "AWAITING_CHECKPOINT", "RUNNING"):
        return {"status": "pending", "entries": [], "pending": len(proposals.pending())}
    if status in ("ACCEPTED", "APPROVED"):
        accepted = {nid for nid, rec in (state.get("nodes") or {}).items()
                    if rec.get("loop_state") == "ACCEPTED" or (rec.get("kind") == "script" and rec.get("status") == "ACCEPTED")}
        store = MemoryStore(Path(info["root"]))
        entries = proposals.commit(store, accepted_nodes=accepted, origin={
            "run_id": state.get("run_id"), "workflow": state.get("workflow"), "workflow_version": state.get("workflow_version"),
            "workspace_head": state.get("workspace_head"), "status": status,
        })
        if tracer is not None and entries:
            tracer.emit("memory.committed", ids=[e["id"] for e in entries], scopes=sorted({e["scope"] for e in entries}))
        # what this run measured about the entries it used (booked once per run; never for a failed run)
        measured = Feedback(run_dir).merged(accepted)
        booked = store.record_outcomes(str(state.get("run_id")), measured) if measured else {"recorded": [], "retired": []}
        if tracer is not None and booked["recorded"]:
            tracer.emit("memory.feedback", outcomes={i: measured[i]["outcome"] for i in booked["recorded"]},
                        retired=booked["retired"])
        prior = proposals.outcome() or {}
        return {"status": "committed", "entries": [e["id"] for e in entries] or list(prior.get("entries") or []),
                "feedback": {i: m["outcome"] for i, m in measured.items()}, "retired": booked["retired"]}
    dropped = proposals.discard(f"run ended {status}")
    if tracer is not None and dropped:
        tracer.emit("memory.discarded", count=dropped, reason=f"run ended {status}")
    return {"status": "discarded", "entries": [], "dropped": dropped}


def default_memory_root(runs_root: Path) -> Path:
    env = os.environ.get("AGENT_FORGE_MEMORY")
    return Path(env).resolve() if env else Path(runs_root) / "_memory"


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #


def register_memory_tools(harness: Any, *, decisions: DecisionLog, proposals: Proposals, store: MemoryStore | None,
                          spec: Any, scopes: dict[str, str], conditions: dict[str, Any], tracer: Any) -> None:
    """Register note_decision (always) and recall / remember (as far as the contract's `memory` allows).

    `scopes` maps the contract's symbolic scopes to concrete ones, e.g. {"corpus": "corpus:3f2a..."}.
    """
    from agent_forge.runtime.harness import Tool, ToolError, current_call

    def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {"type": "object", "properties": props, "required": required, "additionalProperties": False}

    def note_decision(args: dict[str, Any]) -> dict[str, Any]:
        who = current_call()
        made = []
        for item in args["entries"]:
            try:
                made.append(decisions.append(
                    item["kind"], item["statement"], node_id=str(who.get("node_id") or ""),
                    attempt=int(who.get("attempt") or 0), evidence=item.get("evidence"), data=item.get("data"),
                )["id"])
            except ValueError as exc:
                raise ToolError("DECISION_INVALID", str(exc), "Give each entry a kind and a non-empty statement.") from exc
        tracer.emit("decision.noted", node_id=who.get("node_id"), attempt=who.get("attempt"), ids=made,
                    kinds=[i["kind"] for i in args["entries"]])
        return {"recorded": made}

    entry_schema = _obj({
        "kind": {"type": "string", "enum": list(DECISION_KINDS)},
        "statement": {"type": "string", "minLength": 1, "maxLength": MAX_TEXT},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
        "data": {"type": "object"},
    }, ["kind", "statement"])
    harness.register(Tool(
        "note_decision",
        "Append to this run's decision record: what was confirmed, rejected (and why), left unverified, assumed or "
        "decided. Later attempts and a resumed run start from this record instead of rediscovering it.",
        _obj({"entries": {"type": "array", "items": entry_schema, "minItems": 1, "maxItems": 20}}, ["entries"]),
        note_decision))

    read_scopes = [scopes[s] for s in getattr(spec, "read", []) if s in scopes]
    write_scopes = {s: scopes[s] for s in getattr(spec, "write", []) if s in scopes}
    feedback = Feedback(decisions.path.parent)

    def recall(args: dict[str, Any]) -> list[dict[str, Any]]:
        who = current_call()
        if store is None or not read_scopes:
            return []
        found = store.search(args["query"], read_scopes, limit=int(args.get("limit") or 5), kinds=args.get("kinds"),
                             conditions=conditions)
        store.mark_used([e["id"] for e in found], str(who.get("run_id") or ""))
        tracer.emit("memory.recall", node_id=who.get("node_id"), attempt=who.get("attempt"), query=str(args["query"])[:200],
                    ids=[e["id"] for e in found], scopes=read_scopes)
        return [{"id": e["id"], "scope": e["scope"], "kind": e["kind"], "text": e["text"], "data": e.get("data") or {},
                 "origin_run": (e.get("origin") or {}).get("run_id"), "created_at": e.get("created_at"),
                 "expires_at": e.get("expires_at")} for e in found]

    def remember(args: dict[str, Any]) -> dict[str, Any]:
        who = current_call()
        scope = str(args["scope"])
        if scope not in write_scopes or store is None:
            allowed = ", ".join(sorted(write_scopes)) or "none"
            raise ToolError("MEMORY_SCOPE_NOT_ALLOWED", f"this workflow may not write memory in scope '{scope}' (allowed: {allowed})",
                            "Propose the entry in an allowed scope, or leave it out.", decision="deny", location=scope)
        ttl = args.get("ttl_days", getattr(spec, "ttl_days", 90))
        valid_while = {"corpus_fingerprint": conditions.get("corpus_fingerprint")} if scope == "corpus" else {}
        node = str(who.get("node_id") or "")
        try:
            prop = proposals.propose(
                key=f"{node}:{args.get('key') or args['kind']}", scope=write_scopes[scope], kind=args["kind"],
                text=args["text"], data=args.get("data"), ttl_days=ttl, valid_while=valid_while, node_id=node,
                attempt=int(who.get("attempt") or 0), limit=int(getattr(spec, "max_proposals", 20)),
            )
        except OverflowError as exc:
            raise ToolError("MEMORY_LIMIT", str(exc), "Keep only the entries worth remembering.") from exc
        except ValueError as exc:
            raise ToolError("MEMORY_INVALID", str(exc), "Give the entry a kind and a non-empty text.") from exc
        tracer.emit("memory.proposed", node_id=node, attempt=who.get("attempt"), key=prop["key"], scope=prop["scope"],
                    entry_kind=prop["kind"])
        return {"status": "proposed", "key": prop["key"], "scope": prop["scope"],
                "note": "kept only if this run is accepted"}

    def memory_feedback(args: dict[str, Any]) -> dict[str, Any]:
        who = current_call()
        if store is None or not read_scopes:
            return {"status": "off", "recorded": 0}
        known = {e["id"] for e in store.list(read_scopes, include_inactive=True)}
        rows = []
        for item in args["entries"]:
            if item["id"] not in known:
                raise ToolError("MEMORY_UNKNOWN_ENTRY", f"'{item['id']}' is not a memory entry this workflow can read",
                                "Report only on entries that `recall` returned.", location=str(item["id"]))
            rows.append(feedback.report(item["id"], item["outcome"], evidence=item.get("evidence", ""),
                                        node_id=str(who.get("node_id") or ""), attempt=int(who.get("attempt") or 0)))
        return {"status": "recorded", "recorded": len(rows), "note": "booked only if this run is accepted"}

    harness.register(Tool(
        "memory_feedback",
        "Report, for memory entries this run recalled, whether using them made a measurable difference (helped) or "
        "not (no_effect). Booked only if the run is accepted. Entries that never help are retired.",
        _obj({"entries": {"type": "array", "minItems": 1, "maxItems": 50, "items": _obj(
            {"id": {"type": "string"}, "outcome": {"type": "string", "enum": list(OUTCOMES)},
             "evidence": {"type": "string", "maxLength": 300}}, ["id", "outcome"])}}, ["entries"]),
        memory_feedback))
    harness.register(Tool(
        "recall",
        "Search the cross-run memory this workflow may read. Returns entries that are still valid (not expired, and "
        "learned under conditions that still hold), each with the run it came from.",
        _obj({"query": {"type": "string", "minLength": 1}, "limit": {"type": "integer", "minimum": 1, "maximum": 20},
              "kinds": {"type": "array", "items": {"type": "string", "enum": list(MEMORY_KINDS)}}}, ["query"]),
        recall))
    harness.register(Tool(
        "remember",
        "Propose an entry for the cross-run memory. It is stored only if this run is accepted; a later proposal with "
        "the same key replaces an earlier one.",
        _obj({"scope": {"type": "string", "enum": ["global", "workflow", "corpus"]},
              "kind": {"type": "string", "enum": list(MEMORY_KINDS)},
              "text": {"type": "string", "minLength": 1, "maxLength": MAX_TEXT}, "data": {"type": "object"},
              "key": {"type": "string", "maxLength": 80}, "ttl_days": {"type": ["integer", "null"], "minimum": 1}},
             ["scope", "kind", "text"]),
        remember))
