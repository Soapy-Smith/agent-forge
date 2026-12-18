"""Layer 3a - harness: the only door between a worker and the outside world.

A worker never touches the file system or the network directly; it calls
``harness.call_tool(name, args)``. Every call goes through one fixed pipeline:

1. the tool exists and is allowed (contract ``allowed_tools``, ``tool:*`` forbids in contract
   and policy, network switch, human-approval holds)
2. the arguments validate against the tool's JSON Schema
3. the run-wide tool budget is charged
4. PreToolUse gates - deny/repair returns WITHOUT executing
5. execution under a timeout - any exception goes to OnError gates and becomes a result
6. PostToolUse gates - deny/repair flips ``ok`` to False (the output is still returned)

``call_tool`` never raises. Every ``ok=False`` result carries a ``verdict`` with at least one
``Defect`` (stable ``code`` + ``remediation_action``), so callers branch on codes, not prose.

Tools are narrow and typed: there is deliberately no shell tool.

File boundary (``resolve_path``): reads inside the workspace, and read-only inside the
workflow pack (``workflow:<rel>``) and the corpus (``corpus:<rel>``); writes only inside the
workspace. Paths are checked *after* ``Path.resolve()``, so ``..`` segments, absolute paths
and symlinks pointing outside are all judged by where they really lead. Known limits of a
path-based sandbox, stated honestly: a hard link created outside the harness is
indistinguishable from a regular file, and check-then-open is racy against another process
rewriting the tree (``write_file`` narrows this with ``O_NOFOLLOW`` on the final component).
For hostile code, run the whole process in a container as well.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import fnmatch
import hashlib
import inspect
import ipaddress
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

from agent_forge.runtime.contracts import (
    Policy,
    build_manifest,
    is_action_forbidden,
    match_path_glob,
    verify_manifest,
)
from agent_forge.runtime.corpus import CorpusIndex
from agent_forge.runtime.types import (
    Budget,
    BudgetExceeded,
    Contract,
    Decision,
    Defect,
    Gates,
    GateVerdict,
    HookContext,
    HookEvent,
    NullTracer,
    ToolResult,
    Tracer,
)

__all__ = ["Harness", "NodeHarness", "Tool", "ToolError", "register_builtin_tools"]

_PREFIX_RE = re.compile(r"^([a-z][a-z0-9_]*):(.*)$", re.DOTALL)


_CALL: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("agent_forge_tool_call", default=None)


def current_call() -> dict[str, Any]:
    """Who is calling the tool that is executing right now: {node_id, attempt, run_id, tool}.

    Lets a tool attribute what it records (a decision, a memory proposal) to the node and attempt
    that made the call, without the worker being able to claim to be another node.
    """
    return dict(_CALL.get() or {})


class ToolError(Exception):
    """Raised by a tool to refuse or fail with a precise, machine-readable defect."""

    def __init__(self, code: str, message: str, remediation: str = "", *, decision: str = "repair", location: str = ""):
        super().__init__(message)
        self.code, self.message, self.remediation = code, message, remediation
        self.decision, self.location = decision, location


@dataclass
class Tool:
    """A typed capability. ``fn`` takes the validated argument dict: ``async def fn(args) -> JSON-able``
    (a plain ``def`` is also accepted and runs in a worker thread)."""

    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[[dict[str, Any]], Any]
    writes: bool = False  # mutates the workspace
    network: bool = False  # talks to the network (refused while policy.network_allowlist is empty)
    timeout_s: float | None = None  # default: policy.tool_timeout_s


class Harness:
    """Sandboxed tool registry + permission boundary. Implements ``types.ToolHarness``.

    ``gates`` is anything with ``async run(ctx: HookContext) -> GateVerdict``.
    """

    def __init__(
        self,
        *,
        workspace: Path,
        workflow_dir: Path,
        contract: Contract,
        policy: Policy,
        gates: Gates,
        budget: Budget,
        tracer: Tracer,
        run_id: str = "",
        manifest: dict[str, str] | None = None,
        approved_tools: Iterable[str] | None = None,
    ):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.workflow_dir = Path(workflow_dir).resolve()
        self.contract = contract
        self.policy = policy
        self.gates = gates
        self.budget = budget
        self.tracer: Tracer = tracer or NullTracer()
        self.run_id = run_id
        self.manifest = manifest if manifest is not None else build_manifest(self.workflow_dir, contract)
        self.pending_approvals: list[dict[str, Any]] = []  # held calls, for the engine / CLI to surface
        self._tools: dict[str, Tool] = {}
        self._approved: set[str] = set(approved_tools or ())
        self._read_roots: dict[str, Path] = {"workflow": self.workflow_dir}
        self._artifact_owners: dict[str, set[str]] = {}  # workspace-relative artifact path -> owning node ids

    # ---- registry --------------------------------------------------------- #

    def register(self, tool: Tool) -> None:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\-]{0,63}", tool.name):
            raise ValueError(f"invalid tool name {tool.name!r}")
        try:
            jsonschema.validators.validator_for(tool.input_schema).check_schema(tool.input_schema)
        except jsonschema.SchemaError as exc:
            raise ValueError(f"tool '{tool.name}': invalid input_schema: {exc.message}") from exc
        self._tools[tool.name] = tool

    def add_read_root(self, name: str, path: Path) -> None:
        """Expose a directory read-only as ``<name>:<relative path>`` (e.g. the corpus)."""
        self._read_roots[name] = Path(path).resolve()

    def register_artifact_owners(self, node_artifacts: dict[str, Iterable[str]]) -> None:
        """Declare which node owns which workspace paths: ``{node_id: [artifact paths]}``.

        Once registered, a writing tool call made on behalf of a node is refused
        (``ARTIFACT_NOT_OWNED``) when its path is - or lies under - an artifact declared only by
        OTHER nodes. Paths nobody declares stay writable by everyone, and with no map registered
        nothing changes (backwards compatible).
        """
        owners: dict[str, set[str]] = {}
        for node_id, paths in node_artifacts.items():
            for raw in paths:
                rel = os.path.normpath(str(raw).replace("\\", "/")).replace("\\", "/").strip("/")
                if rel and rel != ".":
                    owners.setdefault(rel, set()).add(str(node_id))
        self._artifact_owners = owners

    def artifact_owner_conflict(self, rel: str, node_id: str) -> tuple[str, list[str]] | None:
        """(declared path, owners) if ``rel`` belongs to other nodes' artifacts and not to ``node_id``."""
        low = rel.lower()
        for art, nodes in self._artifact_owners.items():
            a = art.lower()
            if (low == a or low.startswith(a + "/")) and node_id not in nodes:
                return art, sorted(nodes)
        return None

    def for_node(self, node_id: str) -> NodeHarness:
        """A view of this harness whose tool calls are always attributed to ``node_id``."""
        return NodeHarness(self, node_id)

    def approve(self, tool_name: str) -> None:
        """Record a human approval: calls to this high-consequence tool now execute."""
        self._approved.add(tool_name)
        self.pending_approvals = [p for p in self.pending_approvals if p["tool"] != tool_name]
        self._emit("approval.granted", tool=tool_name)

    def revoke(self, tool_name: str) -> None:
        self._approved.discard(tool_name)

    def _refusal(self, tool: Tool) -> tuple[str, str, str] | None:
        """(code, message, remediation) if the tool may not be used at all in this run."""
        name = tool.name
        if self.contract.allowed_tools and name not in self.contract.allowed_tools:
            return ("TOOL_NOT_ALLOWED", f"tool '{name}' is not in the contract's allowed_tools",
                    f"Use one of the allowed tools: {', '.join(self.contract.allowed_tools)}.")
        pattern = is_action_forbidden(self.contract, self.policy, "tool", name)
        if pattern:
            return ("TOOL_FORBIDDEN", f"tool '{name}' is forbidden by '{pattern}'",
                    "This capability is outside the contract; complete the task without it.")
        if tool.network and not self.policy.network_allowlist:
            return ("NETWORK_DISABLED", f"tool '{name}' needs the network, which policy disables (empty network_allowlist)",
                    "Work from the local corpus/workspace; network access must be enabled in policy.yaml by an operator.")
        return None

    def _approval_rule(self, name: str) -> str | None:
        for pat in self.contract.approval.high_consequence_tools:
            if fnmatch.fnmatchcase(name, pat):
                return f"contract.approval.high_consequence_tools: {pat}"
        for pat in self.policy.require_approval_for:
            if fnmatch.fnmatchcase(name, pat):
                return f"policy.require_approval_for: {pat}"
        return None

    def tool_specs(self) -> list[dict[str, Any]]:
        """OpenAI-style function specs for the tools this run may call."""
        return [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
            for t in self._tools.values()
            if self._refusal(t) is None
        ]

    # ---- integrity -------------------------------------------------------- #

    def verify_integrity(self) -> list[Defect]:
        """Immutable workflow files (contract, evals...) still match the manifest taken at start."""
        return verify_manifest(self.workflow_dir, self.manifest)

    # ---- path boundary ---------------------------------------------------- #

    def resolve_path(self, rel: str, *, write: bool) -> Path:
        """Map a tool path argument to a real path, or raise PermissionError.

        Relative paths are workspace-relative. ``workflow:<rel>`` / ``corpus:<rel>`` address the
        read-only roots; absolute paths are accepted only if they resolve inside an allowed root.
        """
        if not isinstance(rel, str) or not rel.strip():
            raise PermissionError("path must be a non-empty string")
        if "\x00" in rel:
            raise PermissionError("path contains a NUL byte")
        if rel.startswith("~"):
            raise PermissionError(f"'{rel}': home-directory paths are not allowed; use a workspace-relative path")
        kind = "write" if write else "read"
        base, raw = self.workspace, rel
        m = _PREFIX_RE.match(rel)
        if m and m.group(1) in self._read_roots:
            if write:
                raise PermissionError(f"'{rel}': the {m.group(1)} directory is read-only")
            base, raw = self._read_roots[m.group(1)], m.group(2) or "."
            if Path(raw).is_absolute():
                raise PermissionError(f"'{rel}': a prefixed path must be relative")
        resolved = (base / raw).resolve()  # collapses '..' and follows every symlink

        if write:
            if not resolved.is_relative_to(self.workspace):
                raise PermissionError(f"'{rel}' resolves outside the workspace; writes are only allowed inside it")
            if resolved == self.workspace:
                raise PermissionError(f"'{rel}' is the workspace directory itself, not a file")
            if ".git" in resolved.relative_to(self.workspace).parts:
                raise PermissionError(f"'{rel}': the workspace's .git directory is managed by the runtime")
            if resolved.is_relative_to(self.workflow_dir):
                # Only reachable when the workspace overlaps the pack (in-place runs). Immutable globs are
                # relative to the workflow dir, so that is the frame they are judged in.
                wf_rel = resolved.relative_to(self.workflow_dir).as_posix()
                if wf_rel in self.manifest:
                    raise PermissionError(f"'{rel}' is an immutable workflow file and can never be written")
                for glob in self.contract.immutable_paths:
                    if match_path_glob(wf_rel, glob):
                        raise PermissionError(f"'{rel}' matches immutable path '{glob}' and can never be written")
            for root in self._read_roots.values():  # a read-only root nested inside the workspace stays read-only
                if root != self.workspace and root.is_relative_to(self.workspace) and resolved.is_relative_to(root):
                    raise PermissionError(f"'{rel}' is inside a read-only directory")
        else:
            roots = [self.workspace, *self._read_roots.values()]
            if not any(resolved.is_relative_to(root) for root in roots):
                raise PermissionError(f"'{rel}' resolves outside the workspace and the read-only workflow/corpus directories")
        normalised = (
            resolved.relative_to(self.workspace).as_posix() if resolved.is_relative_to(self.workspace) else resolved.as_posix()
        )
        for candidate in dict.fromkeys([rel, raw, normalised]):
            pattern = is_action_forbidden(self.contract, self.policy, kind, candidate)
            if pattern:
                raise PermissionError(f"{kind} of '{rel}' is forbidden by '{pattern}'")
        return resolved

    def display_path(self, path: Path) -> str:
        """Workspace-relative path, ``<root>:<rel>`` for read-only roots, else the absolute path."""
        if path.is_relative_to(self.workspace):
            return path.relative_to(self.workspace).as_posix() or "."
        for name, root in self._read_roots.items():
            if path.is_relative_to(root):
                return f"{name}:{path.relative_to(root).as_posix()}"
        return path.as_posix()

    # ---- the pipeline ----------------------------------------------------- #

    async def call_tool(self, name: str, args: dict[str, Any], *, node_id: str = "", attempt: int = 1) -> ToolResult:
        started = time.monotonic()
        try:
            result = await self._pipeline(name, args, node_id, attempt)
        except Exception as exc:  # noqa: BLE001 - the worker must never see a harness exception
            result = self._fail("HARNESS_ERROR", f"internal harness error: {type(exc).__name__}: {exc}",
                                "This is an infrastructure fault, not something the worker can repair.",
                                location=str(name), decision="deny")
        size = 0
        if result.output is not None:
            try:
                size = len(json.dumps(result.output, default=str))
            except (TypeError, ValueError):
                size = len(str(result.output))
        self._emit(
            "tool.result", tool=name, node_id=node_id, attempt=attempt, ok=result.ok,
            duration_ms=round((time.monotonic() - started) * 1000, 2), output_bytes=size,
            error=result.error[:500] if result.error else None,
            decision=result.verdict.decision.value if result.verdict else "allow",
            defect_codes=[d.code for d in result.verdict.defects] if result.verdict else [],
        )
        return result

    async def _pipeline(self, name: str, args: Any, node_id: str, attempt: int) -> ToolResult:
        args = {} if args is None else args
        self._emit("tool.requested", tool=name, node_id=node_id, attempt=attempt, args=_summarise(args))

        # 1. exists + allowed
        tool = self._tools.get(name) if isinstance(name, str) else None
        if tool is None:
            return self._fail("TOOL_UNKNOWN", f"no such tool '{name}'",
                              f"Call one of the registered tools: {', '.join(sorted(self._tools)) or '(none)'}.",
                              location=str(name), decision="deny")
        refusal = self._refusal(tool)
        if refusal:
            return self._fail(refusal[0], refusal[1], refusal[2], location=name, decision="deny")

        # 2. arguments
        if not isinstance(args, dict):
            return self._fail("TOOL_ARGS_INVALID", f"arguments for '{name}' must be an object, got {type(args).__name__}",
                              "Pass the arguments as a JSON object matching the tool's input schema.", location=name)
        validator = jsonschema.validators.validator_for(tool.input_schema)(tool.input_schema)
        errors = sorted(validator.iter_errors(args), key=lambda e: list(map(str, e.absolute_path)))
        if errors:
            defects = [
                Defect(code="TOOL_ARGS_INVALID",
                       location=f"{name}#/" + "/".join(str(p) for p in e.absolute_path),
                       message=e.message[:300],
                       remediation_action=f"Fix the '{name}' arguments to satisfy its input schema: {e.message[:200]}")
                for e in errors[:10]
            ]
            verdict = GateVerdict.repair(gate="harness", reason=f"invalid arguments for '{name}'", defects=defects)
            return ToolResult(ok=False, error=f"invalid arguments for '{name}': {errors[0].message[:300]}", verdict=verdict)

        # 2b. per-node artifact ownership: a node may not overwrite what another node declared as its artifact
        if tool.writes and self._artifact_owners and node_id and isinstance(args.get("path"), str):
            try:
                target = self.resolve_path(args["path"], write=True)
                rel_target = target.relative_to(self.workspace).as_posix()
            except (PermissionError, ValueError, OSError):
                rel_target = None  # the tool itself will refuse this path with a precise defect
            conflict = self.artifact_owner_conflict(rel_target, node_id) if rel_target else None
            if conflict:
                art, owners = conflict
                return self._fail(
                    "ARTIFACT_NOT_OWNED",
                    f"node '{node_id}' may not write '{args['path']}': '{art}' is a declared artifact of "
                    f"node(s) {', '.join(owners)}",
                    "Write only to this node's own declared artifacts (or to paths no node declares); "
                    "read the other node's output from the inputs instead of rewriting its file.",
                    location=str(args["path"]), decision="deny")

        # 1b. human approval hold (checked on a well-formed call, before any budget is spent)
        rule = self._approval_rule(name)
        if rule and name not in self._approved:
            self.pending_approvals.append({"tool": name, "args": _summarise(args), "node_id": node_id, "attempt": attempt, "rule": rule})
            self._emit("approval.requested", tool=name, node_id=node_id, attempt=attempt, rule=rule, args=_summarise(args))
            return self._fail("APPROVAL_REQUIRED", f"tool '{name}' is high-consequence and needs human approval ({rule})",
                              "Stop and wait: a human must approve this tool before it can run. Do not look for a workaround.",
                              location=name, decision="deny")

        # 3. budget
        try:
            self.budget.record_tool_call()
        except BudgetExceeded as exc:
            return self._fail("TOOL_BUDGET_EXCEEDED", str(exc),
                              "The run's tool budget is spent; finish with the information already gathered.",
                              location=name, decision="deny")

        def ctx(event: HookEvent, **kw: Any) -> HookContext:
            return HookContext(
                event=event, run_id=self.run_id, node_id=node_id, attempt=attempt, workspace=str(self.workspace),
                workflow_dir=str(self.workflow_dir), tool_name=name, tool_input=args, extra={"manifest": self.manifest}, **kw,
            )

        # 4. PreToolUse
        pre = await self._run_gates(ctx(HookEvent.PRE_TOOL_USE))
        if not pre.allowed:
            return ToolResult(ok=False, error=f"blocked before execution: {pre.reason or pre.decision.value}", verdict=pre)

        # 5. execute (a writing tool's target is snapshotted so a PostToolUse refusal can undo the write)
        undo = self._snapshot_target(tool, args)
        try:
            token = _CALL.set({"node_id": node_id, "attempt": attempt, "run_id": self.run_id, "tool": name})
            try:
                output = await asyncio.wait_for(self._execute(tool, args), timeout=tool.timeout_s or self.policy.tool_timeout_s)
            finally:
                _CALL.reset(token)
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, ToolError):
                code, message, remediation, decision, location = exc.code, exc.message, exc.remediation, exc.decision, exc.location
            elif isinstance(exc, PermissionError):
                code, message, decision, location = "PERMISSION_DENIED", str(exc), "deny", name
                remediation = "Stay inside the workspace: use a workspace-relative path that is not immutable or forbidden."
            elif isinstance(exc, asyncio.TimeoutError):
                limit = tool.timeout_s or self.policy.tool_timeout_s
                code, message, decision, location = "TOOL_TIMEOUT", f"tool '{name}' timed out after {limit:g}s", "repair", name
                remediation = "Retry with a smaller request, or proceed without this result."
            else:
                code, message, decision, location = "TOOL_ERROR", f"{type(exc).__name__}: {exc}", "repair", name
                remediation = f"The '{name}' call failed; check the arguments against the error and retry, or proceed without it."
            failed = self._fail(code, message, remediation, location=location or name, decision=decision)
            on_error = await self._run_gates(ctx(HookEvent.ON_ERROR, error=message))
            if not on_error.allowed:
                failed.verdict = GateVerdict.merge([failed.verdict, on_error])
            return failed

        # 6. PostToolUse
        post = await self._run_gates(ctx(HookEvent.POST_TOOL_USE, tool_output=output))
        if not post.allowed:
            reverted = self._undo_write(undo)
            if reverted:
                self._emit("tool.write_reverted", tool=name, node_id=node_id, attempt=attempt, path=reverted,
                           defect_codes=[d.code for d in post.defects])
            note = "; the write was reverted" if reverted else ""
            return ToolResult(ok=False, output=output,
                              error=f"flagged after execution: {post.reason or post.decision.value}{note}", verdict=post)
        return ToolResult(ok=True, output=output)

    def _snapshot_target(self, tool: Tool, args: dict[str, Any]) -> tuple[Path, bytes | None] | None:
        """(path, previous bytes or None if it did not exist) for a writing tool with a ``path`` argument."""
        if not tool.writes or not isinstance(args.get("path"), str):
            return None
        try:
            path = self.resolve_path(args["path"], write=True)
            if path.is_dir():
                return None
            if not path.exists():
                return path, None
            if path.stat().st_size > max(self.policy.max_file_bytes, 1) * 4:
                return None  # too large to keep in memory; such a file could not have been written by us anyway
            return path, path.read_bytes()
        except (PermissionError, OSError, ValueError):
            return None

    def _undo_write(self, undo: tuple[Path, bytes | None] | None) -> str | None:
        """Put the file back as it was before a write the PostToolUse gates refused. Returns its path."""
        if undo is None:
            return None
        path, previous = undo
        try:
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(previous)
            return self.display_path(path)
        except OSError:
            return None

    @staticmethod
    async def _execute(tool: Tool, args: dict[str, Any]) -> Any:
        if inspect.iscoroutinefunction(tool.fn):
            return await tool.fn(args)
        result = await asyncio.to_thread(tool.fn, args)
        if inspect.isawaitable(result):
            result = await result
        return result

    async def _run_gates(self, ctx: HookContext) -> GateVerdict:
        try:
            verdict = await self.gates.run(ctx)
            if not isinstance(verdict, GateVerdict):
                raise TypeError(f"gates.run returned {type(verdict).__name__}, expected GateVerdict")
            return verdict
        except Exception as exc:  # noqa: BLE001 - a broken gate layer must fail closed
            msg = f"{ctx.event.value} gates failed: {type(exc).__name__}: {exc}"
            return GateVerdict.deny(gate="harness", reason=msg, defects=[Defect(
                code="GATE_ERROR", location=ctx.tool_name or "", message=msg,
                remediation_action="The gate layer is broken, so the action is denied. Fix the gates; do not retry.")])

    def _fail(self, code: str, message: str, remediation: str, *, location: str = "", decision: str = "repair") -> ToolResult:
        verdict = GateVerdict(
            decision=Decision(decision), gate="harness", reason=message,
            defects=[Defect(code=code, location=location, message=message, remediation_action=remediation)],
        )
        return ToolResult(ok=False, error=message, verdict=verdict)

    def _emit(self, kind: str, **data: Any) -> None:
        with contextlib.suppress(Exception):  # tracing must never break a tool call
            self.tracer.emit(kind, **self.policy.redact(data))


class NodeHarness:
    """A node-bound view of a :class:`Harness`: every ``call_tool`` is attributed to one node.

    The engine hands each worker such a view, so per-node rules (artifact ownership, trace
    attribution) do not depend on the worker passing ``node_id`` itself. Everything else is
    delegated to the underlying harness.
    """

    def __init__(self, harness: Harness, node_id: str):
        self._harness = harness
        self.node_id = node_id

    @property
    def workspace(self) -> Path:
        return self._harness.workspace

    async def call_tool(self, name: str, args: dict[str, Any], *, node_id: str = "", attempt: int = 1) -> ToolResult:
        return await self._harness.call_tool(name, args, node_id=self.node_id, attempt=attempt)

    def verify_integrity(self) -> list[Defect]:
        return self._harness.verify_integrity()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._harness, item)


def _summarise(obj: Any, limit: int = 200) -> Any:
    """Trace-safe view of tool arguments: long strings are cut and annotated with their length."""
    if isinstance(obj, str):
        return obj if len(obj) <= limit else f"{obj[:limit]}...({len(obj)} chars)"
    if isinstance(obj, dict):
        return {str(k): _summarise(v, limit) for k, v in list(obj.items())[:50]}
    if isinstance(obj, (list, tuple)):
        return [_summarise(v, limit) for v in list(obj)[:50]]
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    return _summarise(str(obj), limit)


# --------------------------------------------------------------------------- #
# built-in tools
# --------------------------------------------------------------------------- #

_STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "does", "for", "from", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "was", "what", "when", "where", "which", "who", "why", "will", "with"]
)


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _doc_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line.lstrip("#").strip()[:120] or fallback
    return fallback


def _best_excerpt(text: str, terms: list[str], limit: int) -> str:
    """The paragraph with the most query-term hits, verbatim (windowed around the first hit if too long)."""
    best, best_key = "", (-1, -1, -1)
    for para in re.split(r"\n\s*\n", text):
        p = para.strip()
        if not p:
            continue
        low = p.lower()
        distinct = sum(1 for t in terms if t in low)
        total = sum(min(low.count(t), 5) for t in terms)
        is_body = 0 if (p.startswith("#") and "\n" not in p) else 1
        key = (distinct, is_body, total)
        if distinct and key > best_key:
            best, best_key = p, key
    if len(best) <= limit:
        return best
    low = best.lower()
    first = min((i for i in (low.find(t) for t in terms) if i >= 0), default=0)
    start = max(0, first - limit // 4)
    if start:
        nxt = best.find(" ", start)
        start = nxt + 1 if 0 <= nxt < first else start
    end = min(len(best), start + limit)
    if end < len(best):
        cut = best.rfind(" ", start, end)
        end = cut if cut > start + limit // 2 else end
    return best[start:end]


def _search_corpus(corpus: Path, query: str, max_results: int, excerpt_chars: int) -> list[dict[str, Any]]:
    tokens = list(dict.fromkeys(re.findall(r"[a-z0-9]+", query.lower())))
    terms = [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]
    if not terms:
        return []
    hits: list[tuple[int, int, str, dict[str, Any]]] = []
    for path in sorted(p for p in corpus.rglob("*") if p.suffix.lower() in (".md", ".txt")):
        real = path.resolve()
        if not real.is_file() or not real.is_relative_to(corpus) or real.stat().st_size > 2_000_000:
            continue  # a symlink leading out of the corpus is not part of the corpus
        text = real.read_text(encoding="utf-8", errors="replace")
        low = text.lower()
        distinct = sum(1 for t in terms if t in low)
        if not distinct:
            continue
        total = sum(min(low.count(t), 5) for t in terms)
        rel = path.relative_to(corpus).as_posix()
        doc_id = re.sub(r"[^A-Za-z0-9]+", "-", rel.rsplit(".", 1)[0]).strip("-")
        hits.append((distinct, total, rel, {
            "id": doc_id, "title": _doc_title(text, path.stem), "path": f"corpus:{rel}",
            "excerpt": _best_excerpt(text, terms, excerpt_chars), "score": distinct * 10 + total,
        }))
    hits.sort(key=lambda h: (-h[0], -h[1], h[2]))
    return [h[3] for h in hits[:max_results]]


class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
    """Re-applies the network policy to every redirect hop (an allowed host must not bounce us elsewhere)."""

    def __init__(self, check: Callable[[str], Any]):
        self._check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def register_builtin_tools(harness: Harness, *, corpus_dir: Path | None = None) -> None:
    """Register read_file, write_file, list_dir, search_corpus and fetch_url on a harness.

    ``corpus_dir`` defaults to ``<workflow_dir>/corpus``; it is exposed read-only as ``corpus:<rel>``.
    """
    policy = harness.policy
    corpus = Path(corpus_dir).resolve() if corpus_dir is not None else harness.workflow_dir / "corpus"
    harness.add_read_root("corpus", corpus)

    def read_file(args: dict[str, Any]) -> dict[str, Any]:
        path = harness.resolve_path(args["path"], write=False)
        if not path.is_file():
            raise ToolError("FILE_NOT_FOUND", f"'{args['path']}' is not an existing file",
                            "Use list_dir to see which files exist, then read one of them.", location=args["path"])
        limit = min(int(args.get("max_bytes") or policy.max_file_bytes), policy.max_file_bytes)
        size = path.stat().st_size
        with open(path, "rb") as f:
            raw = f.read(limit)
        return {"path": harness.display_path(path), "content": raw.decode("utf-8", "replace"), "bytes": size,
                "truncated": size > limit}

    def write_file(args: dict[str, Any]) -> dict[str, Any]:
        path = harness.resolve_path(args["path"], write=True)
        data = args["content"].encode("utf-8")
        append = bool(args.get("append", False))
        if path.is_dir():
            raise ToolError("PATH_IS_DIRECTORY", f"'{args['path']}' is a directory", "Give a file path, not a directory.",
                            location=args["path"])
        existing = path.stat().st_size if append and path.exists() else 0
        if existing + len(data) > policy.max_file_bytes:
            raise ToolError("FILE_TOO_LARGE",
                            f"writing '{args['path']}' would make it {existing + len(data)} bytes; the limit is {policy.max_file_bytes}",
                            f"Reduce the content to at most {policy.max_file_bytes} bytes or split it across files.",
                            location=args["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.parent.resolve().is_relative_to(harness.workspace):  # re-check after mkdir
            raise PermissionError(f"'{args['path']}' resolves outside the workspace")
        flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return {"path": harness.display_path(path), "bytes": existing + len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def list_dir(args: dict[str, Any]) -> dict[str, Any]:
        root = harness.resolve_path(args.get("path") or ".", write=False)
        if not root.is_dir():
            raise ToolError("DIR_NOT_FOUND", f"'{args.get('path', '.')}' is not an existing directory",
                            "List '.' to see the workspace root.", location=str(args.get("path", ".")))
        limit = int(args.get("max_entries") or 200)
        entries: list[dict[str, Any]] = []
        truncated = False
        walker = os.walk(root) if args.get("recursive") else [next(os.walk(root))]
        for dirpath, dirnames, filenames in walker:
            dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__"))
            for name in [*dirnames, *sorted(filenames)]:
                full = Path(dirpath) / name
                if len(entries) >= limit:
                    truncated = True
                    break
                is_dir = full.is_dir()
                entries.append({"name": name, "path": harness.display_path(full), "type": "dir" if is_dir else "file",
                                "size": 0 if is_dir or not full.exists() else full.stat().st_size})
            if truncated:
                break
        return {"path": harness.display_path(root), "entries": entries, "truncated": truncated}

    async def search_corpus(args: dict[str, Any]) -> list[dict[str, Any]]:
        if not corpus.is_dir():
            raise ToolError("CORPUS_MISSING", "this workflow has no corpus directory",
                            "No local corpus is available; state the gap instead of inventing sources.", decision="deny")
        return await asyncio.to_thread(
            _search_corpus, corpus, args["query"], int(args.get("max_results") or 5), int(args.get("excerpt_chars") or 600)
        )

    index = CorpusIndex(corpus)

    def _need_corpus() -> None:
        if not corpus.is_dir():
            raise ToolError("CORPUS_MISSING", "this workflow has no corpus directory",
                            "No local corpus is available; state the gap instead of inventing sources.", decision="deny")

    def _rel(path: str) -> str:
        rel = path.split(":", 1)[1] if path.startswith("corpus:") else path
        rel = rel.split("#", 1)[0]
        if rel not in index.refresh().documents:
            raise ToolError("PASSAGE_NOT_FOUND", f"'{path}' is not a document of the corpus",
                            "Use corpus_outline or search_passages to get a valid path.", location=path)
        return rel

    def search_passages(args: dict[str, Any]) -> list[dict[str, Any]]:
        _need_corpus()
        hits = index.search(args["query"], limit=int(args.get("max_results") or 8),
                            max_per_document=int(args.get("max_per_document") or 3))
        return [p.public(score) for p, score in hits]

    def read_passage(args: dict[str, Any]) -> dict[str, Any]:
        _need_corpus()
        if args.get("passage_id"):
            target = index.get(str(args["passage_id"]).removeprefix("corpus:"))
            if target is None:
                raise ToolError("PASSAGE_NOT_FOUND", f"no passage '{args['passage_id']}'",
                                "Use a passage_id returned by search_passages.", location=str(args["passage_id"]))
            around = max(0, min(int(args.get("neighbours") or 0), 3))
            doc = [p for p in index.passages if p.path == target.path]
            lo, hi = max(0, target.index - around), min(len(doc) - 1, target.index + around)
            out = index.read(target.path, doc[lo].start, doc[hi].end)
            out["passage_ids"] = [p.passage_id for p in doc[lo:hi + 1]]
            return out
        if "path" not in args or "start" not in args or "end" not in args:
            raise ToolError("TOOL_ARGS_INVALID", "give passage_id, or path with start and end",
                            "Pass {passage_id} or {path, start, end}.")
        start, end = int(args["start"]), int(args["end"])
        if end <= start or end - start > 6000:
            raise ToolError("TOOL_ARGS_INVALID", "the range must be 1 to 6000 characters long",
                            "Read a smaller range.", location=str(args["path"]))
        return index.read(_rel(str(args["path"])), start, end)

    def corpus_outline(args: dict[str, Any]) -> dict[str, Any]:
        _need_corpus()
        return index.outline()

    def check_url(url: str) -> str:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https"):
            raise ToolError("URL_INVALID", f"unsupported URL scheme '{parts.scheme}'", "Use an http:// or https:// URL.",
                            decision="deny", location=url)
        host = (parts.hostname or "").lower()
        if not host or parts.username or parts.password:
            raise ToolError("URL_INVALID", "URL must have a host and no embedded credentials",
                            "Use a plain https://host/path URL.", decision="deny", location=url)
        if not policy.network_allowlist:
            raise ToolError("NETWORK_DISABLED", "network access is disabled by policy (empty network_allowlist)",
                            "Work from the local corpus; an operator must allowlist hosts in policy.yaml.",
                            decision="deny", location=host)
        for target in (host, url):
            pattern = is_action_forbidden(harness.contract, policy, "network", target)
            if pattern:
                raise ToolError("NETWORK_FORBIDDEN", f"host '{host}' is forbidden by '{pattern}'",
                                "Do not contact this host; use an allowed source.", decision="deny", location=host)
        if not any(fnmatch.fnmatchcase(host, g.lower()) for g in policy.network_allowlist):
            raise ToolError("NETWORK_FORBIDDEN", f"host '{host}' is not in policy.network_allowlist",
                            f"Only these hosts may be fetched: {', '.join(policy.network_allowlist)}.",
                            decision="deny", location=host)
        if not policy.allow_private_network:
            try:
                infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)
            except OSError as exc:
                raise ToolError("FETCH_FAILED", f"cannot resolve host '{host}': {exc}", "Check the host name.", location=host) from exc
            for info in infos:
                ip = ipaddress.ip_address(info[4][0].split("%")[0])
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
                    raise ToolError("NETWORK_FORBIDDEN", f"host '{host}' resolves to non-public address {ip}",
                                    "Internal addresses are off limits; fetch public sources only.", decision="deny", location=host)
        return host

    def fetch_sync(url: str, cap: int) -> dict[str, Any]:
        check_url(url)
        opener = urllib.request.build_opener(_GuardedRedirect(check_url))
        req = urllib.request.Request(url, method="GET", headers={"User-Agent": "agent-forge/0.1", "Accept": "*/*"})
        try:
            with opener.open(req, timeout=policy.fetch_timeout_s) as resp:
                raw = resp.read(cap + 1)
                charset = resp.headers.get_content_charset() or "utf-8"
                try:
                    text = raw[:cap].decode(charset, "replace")
                except LookupError:
                    text = raw[:cap].decode("utf-8", "replace")
                return {"url": resp.geturl(), "status": resp.status, "content_type": resp.headers.get("Content-Type", ""),
                        "text": text, "bytes": min(len(raw), cap), "truncated": len(raw) > cap}
        except urllib.error.HTTPError as exc:
            raise ToolError("FETCH_FAILED", f"GET {url} returned HTTP {exc.code}", "Try a different URL or source.", location=url) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ToolError("FETCH_FAILED", f"GET {url} failed: {getattr(exc, 'reason', exc)}",
                            "Try a different URL or proceed without this source.", location=url) from exc

    async def fetch_url(args: dict[str, Any]) -> dict[str, Any]:
        cap = min(int(args.get("max_bytes") or policy.max_fetch_bytes), policy.max_fetch_bytes)
        return await asyncio.to_thread(fetch_sync, args["url"], cap)

    harness.register(Tool(
        "read_file",
        "Read a UTF-8 text file. Paths are workspace-relative; 'workflow:<rel>' and 'corpus:<rel>' read the read-only "
        "workflow pack and corpus.",
        _obj({"path": {"type": "string", "minLength": 1}, "max_bytes": {"type": "integer", "minimum": 1}}, ["path"]),
        read_file))
    harness.register(Tool(
        "write_file",
        "Create or overwrite (or append to) a UTF-8 text file inside the workspace. Parent directories are created.",
        _obj({"path": {"type": "string", "minLength": 1}, "content": {"type": "string"}, "append": {"type": "boolean"}},
             ["path", "content"]),
        write_file, writes=True))
    harness.register(Tool(
        "list_dir",
        "List a directory (default: the workspace root). Accepts 'workflow:' and 'corpus:' prefixes.",
        _obj({"path": {"type": "string"}, "recursive": {"type": "boolean"},
              "max_entries": {"type": "integer", "minimum": 1, "maximum": 2000}}, []),
        list_dir))
    harness.register(Tool(
        "search_corpus",
        "Keyword search over the workflow's read-only corpus of .md/.txt files. Returns the best-matching documents, "
        "each with a verbatim excerpt that can be quoted.",
        _obj({"query": {"type": "string", "minLength": 1}, "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
              "excerpt_chars": {"type": "integer", "minimum": 50, "maximum": 5000}}, ["query"]),
        search_corpus))
    harness.register(Tool(
        "search_passages",
        "Ranked passage search (BM25) over the read-only corpus. Returns passages, not whole documents: each has a "
        "stable passage_id, its document path, character offsets and verbatim text that can be quoted.",
        _obj({"query": {"type": "string", "minLength": 1}, "max_results": {"type": "integer", "minimum": 1, "maximum": 40},
              "max_per_document": {"type": "integer", "minimum": 1, "maximum": 20}}, ["query"]),
        search_passages))
    harness.register(Tool(
        "read_passage",
        "Read corpus text verbatim by address: a passage_id (optionally with up to 3 neighbouring passages on each "
        "side), or a document path with start and end character offsets (widened to whole sentences).",
        _obj({"passage_id": {"type": "string"}, "neighbours": {"type": "integer", "minimum": 0, "maximum": 3},
              "path": {"type": "string"}, "start": {"type": "integer", "minimum": 0},
              "end": {"type": "integer", "minimum": 1}}, []),
        read_passage))
    harness.register(Tool(
        "corpus_outline",
        "List the corpus documents with their titles, headings and passage counts.",
        _obj({}, []),
        corpus_outline))
    harness.register(Tool(
        "fetch_url",
        "HTTP GET a public http(s) URL on an allowlisted host and return its text (size-capped).",
        _obj({"url": {"type": "string", "minLength": 1}, "max_bytes": {"type": "integer", "minimum": 1}}, ["url"]),
        fetch_url, network=True))
