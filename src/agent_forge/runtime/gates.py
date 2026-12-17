"""Layer 3b - gates: deterministic hooks that can say "no".

Modelled on the Claude Code hook lifecycle (PreToolUse / PostToolUse / Stop, JSON on stdin,
exit code 2 blocks, JSON decision on stdout, regex matchers on tool names), adapted as follows:

* Events: ``PreToolUse``, ``PostToolUse``, ``PreStop`` (our "Stop": may the worker finish?) and
  ``OnError``.
* Verdict vocabulary: ``allow`` / ``deny`` / ``repair`` plus a ``defects`` array of
  ``{code, location, message, remediation_action, severity}`` - a machine-readable work order
  for the next attempt rather than a free-text reason.
* **Fail closed everywhere.** Claude Code treats a hook that crashes, times out or exits with a
  code other than 0/2 as a non-blocking error; here each of those is a ``deny`` with defect
  ``GATE_ERROR``. A gate that cannot give an answer has not given permission.
* Matchers: ``GateSpec.matcher`` is a regular expression applied with ``re.search``
  (unanchored, like Claude Code; write ``^write_file$`` for an exact match) against
  ``tool_name`` for tool events and ``node_id`` for PreStop/OnError. ``None``, ``""`` and
  ``"*"`` always match.

Gate types (see ``GateSpec``): ``builtin`` (a function in :data:`BUILTIN_GATES`; an empty
``target`` means "use the gate's name"), ``python`` (``file.py:function`` in the workflow dir,
sync or async, returning a ``GateVerdict`` or a plain dict) and ``command`` (a shell command).

Command gate protocol: cwd is the workspace; stdin is the ``HookContext`` as JSON plus two
extra keys, ``hook_event_name`` and ``config`` (the gate's ``config``); environment adds
``AGENT_FORGE_WORKFLOW_DIR``, ``AGENT_FORGE_WORKSPACE``, ``AGENT_FORGE_EVENT`` and
``AGENT_FORGE_GATE``. Exit 0: stdout is the verdict JSON (empty stdout = allow). Exit 2: deny,
stderr is the reason (defects in a JSON stdout are kept). Anything else: ``GATE_ERROR`` deny.

Verdict JSON: ``{"decision": "allow"|"deny"|"repair", "reason": "...", "defects": [...]}``.
For drop-in reuse of existing Claude Code hooks these are also understood:
``{"decision": "block", "reason"}``, ``{"continue": false, "stopReason"}`` and
``{"hookSpecificOutput": {"permissionDecision": "allow"|"deny"|"ask", ...}}`` (``block`` and
``ask`` become ``deny``: there is nobody to ask inside a gate).
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import re
import signal
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from agent_forge.runtime.contracts import Policy, match_path_glob, resolve_callable, verify_manifest
from agent_forge.runtime.types import (
    Contract,
    Decision,
    Defect,
    GateSpec,
    GateVerdict,
    HookContext,
    HookEvent,
    NullTracer,
    Severity,
    Tracer,
)

__all__ = ["BUILTIN_GATES", "GateRunner", "coerce_verdict", "gate"]

GateFn = Callable[[HookContext, dict[str, Any]], Any]
BUILTIN_GATES: dict[str, GateFn] = {}
_TOOL_EVENTS = (HookEvent.PRE_TOOL_USE, HookEvent.POST_TOOL_USE)
_SKIP_DIRS = {".git", "__pycache__"}


def gate(name: str) -> Callable[[GateFn], GateFn]:
    """Register a builtin gate: ``@gate("my_gate") def my_gate(ctx, config) -> GateVerdict | dict``."""

    def decorator(fn: GateFn) -> GateFn:
        BUILTIN_GATES[name] = fn
        return fn

    return decorator


# --------------------------------------------------------------------------- #
# verdict normalisation
# --------------------------------------------------------------------------- #


def _gate_error(gate_name: str, message: str) -> GateVerdict:
    return GateVerdict.deny(
        gate=gate_name,
        reason=f"gate error (fail closed): {message}",
        defects=[
            Defect(
                code="GATE_ERROR",
                location=gate_name,
                message=message,
                remediation_action=(
                    f"Gate '{gate_name}' could not produce a verdict, so the action is denied. "
                    "This is an infrastructure fault: fix the gate, do not retry the action."
                ),
            )
        ],
    )


def coerce_verdict(obj: Any, gate_name: str = "") -> GateVerdict:
    """Turn a gate's return value / stdout JSON into a GateVerdict. Raises ValueError if it is not one.

    A non-allow verdict always carries at least one defect so downstream loops have a work order.
    """
    if isinstance(obj, GateVerdict):
        verdict = obj.model_copy(deep=True)
    elif isinstance(obj, dict):
        verdict = _verdict_from_dict(obj)
    else:
        raise TypeError(f"gate returned {type(obj).__name__}, expected GateVerdict or dict")
    verdict.gate = gate_name or verdict.gate
    if not verdict.allowed and not verdict.defects:
        code = "GATE_DENIED" if verdict.decision == Decision.DENY else "GATE_REPAIR"
        verdict.defects = [
            Defect(
                code=code,
                location=verdict.gate,
                message=verdict.reason or f"gate '{verdict.gate}' returned {verdict.decision.value}",
                remediation_action=verdict.reason or "Address the gate's objection before retrying.",
            )
        ]
    return verdict


def _verdict_from_dict(data: dict[str, Any]) -> GateVerdict:
    raw_defects = data.get("defects") or []
    if not isinstance(raw_defects, list):
        raise TypeError("'defects' must be a list")
    defects = [d if isinstance(d, Defect) else Defect.model_validate(d) for d in raw_defects]
    reason = str(data.get("reason") or "")
    decision = data.get("decision")
    hso = data.get("hookSpecificOutput")
    if decision is None and isinstance(hso, dict) and "permissionDecision" in hso:
        decision = hso.get("permissionDecision")
        reason = reason or str(hso.get("permissionDecisionReason") or "")
    if decision is None and data.get("continue") is False:
        decision = "deny"
        reason = reason or str(data.get("stopReason") or "")
    if decision is None and data.get("continue") is True:
        decision = "allow"  # Claude Code hook output: an explicit "carry on"
    if decision is None:
        # Fail closed: a gate that returns {} (or only defects) has not said "allow".
        raise ValueError("verdict has no 'decision' (expected allow, deny or repair); a gate must decide explicitly")
    if isinstance(decision, Decision):
        decision = decision.value
    decision = {"block": "deny", "ask": "deny", "approve": "allow"}.get(str(decision).lower(), str(decision).lower())
    if decision not in ("allow", "deny", "repair"):
        raise ValueError(f"unknown decision {decision!r} (expected allow, deny or repair)")
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    return GateVerdict(decision=Decision(decision), reason=reason, defects=defects, metadata=metadata)


# --------------------------------------------------------------------------- #
# subprocess helper (shared by command gates and the command_succeeds builtin)
# --------------------------------------------------------------------------- #


async def _run_subprocess(
    command: str | list[str], *, cwd: Path, stdin: bytes | None, env: dict[str, str], timeout_s: float
) -> tuple[int | None, str, str, bool]:
    """Run a command in its own process group. Returns (returncode, stdout, stderr, timed_out)."""
    kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdin": asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "start_new_session": True,
    }
    if isinstance(command, str):
        proc = await asyncio.create_subprocess_shell(command, **kwargs)
    else:
        proc = await asyncio.create_subprocess_exec(*[str(c) for c in command], **kwargs)
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout_s)
        return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), False
    except (TimeoutError, asyncio.CancelledError) as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the whole group: a shell's children must die too
        except OSError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=5)
        if isinstance(exc, asyncio.CancelledError):
            raise
        return None, "", "", True


def _tail(text: str, lines: int = 20, chars: int = 2000) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])[-chars:]


def _parse_stdout_json(stdout: str) -> Any:
    text = stdout.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        last = text.splitlines()[-1].strip()  # tolerate log lines before a final JSON line
        return json.loads(last)


# --------------------------------------------------------------------------- #
# GateRunner
# --------------------------------------------------------------------------- #


class GateRunner:
    """Runs every gate bound to an event and merges the verdicts (strictest wins). Implements ``Gates``.

    Gates run sequentially in declaration order (contract gates, then ``extra_gates``), so the
    trace is deterministic. All gates run even after a deny: the worker gets the full defect list.
    Before a gate runs, ``ctx.extra`` is enriched (without overwriting caller values) with
    ``manifest`` (if the runner has one), ``required_outputs`` (from the contract),
    ``max_file_bytes`` (from the policy) and ``gate`` (``{name, timeout_s}``).
    """

    def __init__(
        self,
        contract: Contract,
        *,
        workflow_dir: Path,
        policy: Policy | None = None,
        tracer: Tracer | None = None,
        extra_gates: dict[HookEvent, list[GateSpec]] | None = None,
        manifest: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
    ):
        self.extra = dict(extra or {})  # run-scoped values merged into every ctx.extra (e.g. corpus_dir)
        self.contract = contract
        self.workflow_dir = Path(workflow_dir).resolve()
        self.policy = policy or Policy()
        self.tracer: Tracer = tracer or NullTracer()
        self.extra_gates = extra_gates or {}
        self.manifest = manifest

    def gates_for(self, ctx: HookContext) -> list[GateSpec]:
        """The gates bound to ``ctx.event`` whose matcher accepts this tool/node (invalid matchers included)."""
        event = HookEvent(ctx.event)
        specs = [*self.contract.gates.get(event, []), *self.extra_gates.get(event, [])]
        return [s for s in specs if self._matches(s, ctx) is not False]

    @staticmethod
    def _matches(spec: GateSpec, ctx: HookContext) -> bool | None:
        """True/False, or None when the matcher is not a valid regex (the gate then fails closed)."""
        if spec.matcher in (None, "", "*"):
            return True
        subject = (ctx.tool_name or "") if ctx.event in _TOOL_EVENTS else ctx.node_id
        try:
            return re.search(spec.matcher, subject) is not None
        except re.error:
            return None

    async def run(self, ctx: HookContext) -> GateVerdict:
        verdicts: list[GateVerdict] = []
        specs = self.gates_for(ctx)
        if not specs and HookEvent(ctx.event) == HookEvent.PRE_STOP and not self.contract.allow_ungated_nodes:
            # Nothing deterministic would decide that this node is done (no PreStop gate, or every
            # matcher misses the node id). That is not permission: deny, unless the contract opts out.
            verdict = GateVerdict.deny(
                gate="runtime",
                reason=f"no PreStop gate matches node '{ctx.node_id}'",
                defects=[Defect(
                    code="NO_PRESTOP_GATE", location=ctx.node_id,
                    message=f"no PreStop gate in the contract matches node '{ctx.node_id}', so nothing decides "
                            "whether its work is done",
                    remediation_action="Add a PreStop gate whose matcher covers this node (fix the matcher regex), "
                                       "or set `allow_ungated_nodes: true` in contract.yaml to accept ungated nodes.",
                )],
            )
            with contextlib.suppress(Exception):
                self.tracer.emit("gate.verdict", event=ctx.event.value, gate="runtime", gate_type="runtime",
                                 decision="deny", defect_codes=["NO_PRESTOP_GATE"], reason=verdict.reason,
                                 node_id=ctx.node_id, attempt=ctx.attempt, tool_name=ctx.tool_name, duration_ms=0.0)
            return verdict
        for spec in specs:
            started = time.monotonic()
            verdict = await self._run_one(spec, ctx)
            verdicts.append(verdict)
            self._trace(spec, ctx, verdict, (time.monotonic() - started) * 1000)
        return GateVerdict.merge(verdicts)

    # ---- one gate --------------------------------------------------------- #

    def _enrich(self, spec: GateSpec, ctx: HookContext) -> HookContext:
        extra = dict(ctx.extra)
        for k, v in self.extra.items():
            extra.setdefault(k, v)
        if self.manifest is not None:
            extra.setdefault("manifest", self.manifest)
        extra.setdefault("required_outputs", [o.model_dump(mode="json") for o in self.contract.required_outputs])
        extra.setdefault("max_file_bytes", self.policy.max_file_bytes)
        extra["gate"] = {"name": spec.name, "timeout_s": spec.timeout_s}
        return ctx.model_copy(
            update={"workflow_dir": ctx.workflow_dir or str(self.workflow_dir), "extra": extra}
        )

    async def _run_one(self, spec: GateSpec, ctx: HookContext) -> GateVerdict:
        try:
            if self._matches(spec, ctx) is None:
                return _gate_error(spec.name, f"matcher {spec.matcher!r} is not a valid regular expression")
            ectx = self._enrich(spec, ctx)
            if spec.type == "command":
                return await self._run_command(spec, ectx)
            if spec.type == "builtin":
                name = spec.target or spec.name
                fn = BUILTIN_GATES.get(name)
                if fn is None:
                    return _gate_error(spec.name, f"unknown builtin gate '{name}' (known: {', '.join(sorted(BUILTIN_GATES))})")
            elif spec.type == "python":
                fn = resolve_callable(spec.target, self.workflow_dir)
            else:
                return _gate_error(spec.name, f"unknown gate type '{spec.type}'")
            result = await asyncio.wait_for(self._invoke(fn, ectx, dict(spec.config)), timeout=spec.timeout_s)
            return coerce_verdict(result, spec.name)
        except TimeoutError:
            return _gate_error(spec.name, f"timed out after {spec.timeout_s:g}s")
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except BaseException as exc:  # noqa: BLE001 - fail closed on anything, sys.exit() in a gate included
            return _gate_error(spec.name, f"{type(exc).__name__}: {exc}")

    @staticmethod
    async def _invoke(fn: GateFn, ctx: HookContext, config: dict[str, Any]) -> Any:
        if inspect.iscoroutinefunction(fn):
            return await fn(ctx, config)
        result = await asyncio.to_thread(fn, ctx, config)  # sync gates must not block the event loop
        if inspect.isawaitable(result):
            result = await result
        return result

    async def _run_command(self, spec: GateSpec, ctx: HookContext) -> GateVerdict:
        if not spec.target.strip():
            return _gate_error(spec.name, "command gate has an empty target")
        workspace = Path(ctx.workspace) if ctx.workspace else None
        cwd = workspace if workspace and workspace.is_dir() else self.workflow_dir
        payload = ctx.model_dump(mode="json")
        payload["hook_event_name"] = ctx.event.value
        payload["config"] = spec.config
        env = dict(os.environ)
        env.update(
            AGENT_FORGE_WORKFLOW_DIR=str(self.workflow_dir),
            AGENT_FORGE_WORKSPACE=str(cwd),
            AGENT_FORGE_EVENT=ctx.event.value,
            AGENT_FORGE_GATE=spec.name,
        )
        rc, out, err, timed_out = await _run_subprocess(
            spec.target, cwd=cwd, stdin=json.dumps(payload, default=str).encode(), env=env, timeout_s=spec.timeout_s
        )
        if timed_out:
            return _gate_error(spec.name, f"command timed out after {spec.timeout_s:g}s")
        if rc == 2:
            reason = _tail(err) or "command exited with status 2 (deny)"
            defects: list[Defect] = []
            if out.strip():
                try:
                    defects = coerce_verdict(_parse_stdout_json(out), spec.name).defects
                except Exception:  # noqa: BLE001 - exit 2 is already a deny; stdout is optional detail
                    defects = []
            return coerce_verdict(GateVerdict.deny(reason=reason, defects=defects), spec.name)
        if rc != 0:
            return _gate_error(spec.name, f"command exited with status {rc}: {_tail(err, 5, 500) or '(no stderr)'}")
        if not out.strip():
            return GateVerdict.allow(gate=spec.name)
        try:
            return coerce_verdict(_parse_stdout_json(out), spec.name)
        except Exception as exc:  # noqa: BLE001
            return _gate_error(spec.name, f"unparseable verdict on stdout ({type(exc).__name__}: {exc}): {out.strip()[:200]!r}")

    def _trace(self, spec: GateSpec, ctx: HookContext, verdict: GateVerdict, duration_ms: float) -> None:
        with contextlib.suppress(Exception):  # tracing must never change a verdict
            self.tracer.emit(
                "gate.verdict",
                event=ctx.event.value,
                gate=spec.name,
                gate_type=spec.type,
                decision=verdict.decision.value,
                defect_codes=[d.code for d in verdict.defects],
                reason=self.policy.redact(verdict.reason[:500]),
                node_id=ctx.node_id,
                attempt=ctx.attempt,
                tool_name=ctx.tool_name,
                duration_ms=round(duration_ms, 2),
            )


# --------------------------------------------------------------------------- #
# helpers for builtin gates
# --------------------------------------------------------------------------- #


def _workspace(ctx: HookContext) -> Path:
    if not ctx.workspace:
        raise ValueError("HookContext.workspace is empty; this gate needs the workspace path")
    return Path(ctx.workspace).resolve()


def _inside(root: Path, rel: str) -> Path | None:
    """Resolve a workspace-relative path; None if it escapes the root."""
    p = (root / rel).resolve()
    return p if p.is_relative_to(root) else None


def _size(path: Path) -> int | None:
    """File size, or None for an entry that cannot be read (dangling symlink, vanished file...)."""
    try:
        return path.stat().st_size
    except OSError:
        return None


def _walk(root: Path, globs: list[str] | None = None) -> Iterator[tuple[str, Path]]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            if globs is None or any(match_path_glob(rel, g) for g in globs):
                yield rel, full


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def _payload(ctx: HookContext) -> tuple[str, Any]:
    if ctx.event == HookEvent.PRE_TOOL_USE:
        return "tool_input", ctx.tool_input
    if ctx.event == HookEvent.POST_TOOL_USE:
        return "tool_output", ctx.tool_output
    return "output", ctx.output


def _strings(obj: Any, pointer: str) -> Iterator[tuple[str, str]]:
    if isinstance(obj, str):
        yield pointer, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{pointer}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{pointer}/{i}")


def _text_targets(ctx: HookContext, config: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Yield (location, text) for everything a text-scanning gate should look at.

    Files: ``config.paths`` globs if given, else the node's declared artifacts, else (PreStop
    only) every file in the workspace. Payload (``config.scan_output``, default true): the
    tool input (PreToolUse), tool output (PostToolUse) or worker output (PreStop/OnError).
    """
    max_bytes = int(config.get("max_scan_bytes", 2_000_000))
    globs = [str(g) for g in _as_list(config.get("paths"))]
    files: list[tuple[str, Path]] = []
    if ctx.workspace:
        ws = _workspace(ctx)
        if globs:
            files = list(_walk(ws, globs))
        elif ctx.artifacts:
            for rel in ctx.artifacts.values():
                p = _inside(ws, rel)
                if p is not None and p.is_file():
                    files.append((rel, p))
        elif ctx.event == HookEvent.PRE_STOP:
            files = list(_walk(ws))
    for rel, path in files:
        try:
            if path.stat().st_size > max_bytes:
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:8192]:
            continue  # binary
        yield rel, raw.decode("utf-8", "replace")
    if config.get("scan_output", True):
        name, payload = _payload(ctx)
        yield from _strings(payload, name)


def _decision(config: dict[str, Any], default: str) -> str:
    decision = str(config.get("decision", default)).lower()
    if decision not in ("deny", "repair"):
        raise ValueError(f"config.decision must be 'deny' or 'repair', got {decision!r}")
    return decision


def _verdict(decision: str, defects: list[Defect], reason: str) -> GateVerdict:
    if not defects:
        return GateVerdict.allow()
    if all(d.severity == Severity.WARNING for d in defects):
        return GateVerdict(decision=Decision.ALLOW, reason=reason, defects=defects)
    return GateVerdict(decision=Decision(decision), reason=reason, defects=defects)


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


# --------------------------------------------------------------------------- #
# builtin gates
# --------------------------------------------------------------------------- #


@gate("required_outputs_exist")
def required_outputs_exist(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    """Every expected output file exists in the workspace (and is not empty). Event: PreStop.

    Config:
      paths: list[str]            workspace-relative files to require. Default: the node's
                                  declared artifacts (``ctx.artifacts`` values).
      use_contract_outputs: bool  also require every ``contract.required_outputs`` path
                                  (default false - use it on the final node only).
      non_empty: bool             an empty/whitespace-only file counts as missing (default true).
      min_bytes: int              minimum size in bytes (default 1 when non_empty, else 0).
    Defects (repair): OUTPUT_MISSING, OUTPUT_EMPTY, OUTPUT_PATH_INVALID.
    """
    ws = _workspace(ctx)
    paths = [str(p) for p in _as_list(config.get("paths"))] or list(ctx.artifacts.values())
    if config.get("use_contract_outputs"):
        paths += [o["path"] for o in ctx.extra.get("required_outputs", []) if o.get("path")]
    non_empty = bool(config.get("non_empty", True))
    min_bytes = int(config.get("min_bytes", 1 if non_empty else 0))
    defects: list[Defect] = []
    for rel in dict.fromkeys(paths):
        path = _inside(ws, rel)
        if path is None:
            defects.append(Defect(code="OUTPUT_PATH_INVALID", location=rel,
                                  message=f"required output '{rel}' resolves outside the workspace",
                                  remediation_action=f"Write the output to a path inside the workspace instead of '{rel}'."))
        elif not path.is_file():
            defects.append(Defect(code="OUTPUT_MISSING", location=rel,
                                  message=f"required output '{rel}' does not exist",
                                  remediation_action=f"Create '{rel}' in the workspace with the write_file tool."))
        else:
            try:
                size = path.stat().st_size
                blank = non_empty and size < 65536 and not path.read_bytes().strip()
            except OSError:
                size, blank = 0, True
            if size < min_bytes or blank:
                defects.append(Defect(code="OUTPUT_EMPTY", location=rel,
                                      message=f"required output '{rel}' is empty ({size} bytes, minimum {min_bytes})",
                                      remediation_action=f"Write the real content to '{rel}'; an empty file is not a deliverable."))
    return _verdict("repair", defects, f"{len(defects)} required output(s) missing or empty")


@gate("json_schema_valid")
def json_schema_valid(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    """Validate a JSON value against a JSON Schema. Events: any.

    Config:
      schema: dict        inline JSON Schema, or
      schema_path: str    schema file relative to the workflow dir (one of the two is required).
      source: str         what to validate: "output" (worker output; default for PreStop/OnError),
                          "tool_input" (default for PreToolUse), "tool_output" (default for
                          PostToolUse) or "file".
      path: str           workspace-relative JSON file (implies source "file"), or
      artifact: str       name of a declared artifact to read as the file.
      max_defects: int    cap on reported violations (default 20).
    Defects (repair): SCHEMA_INVALID (location = JSON pointer), JSON_INVALID, OUTPUT_MISSING.
    A missing/broken schema is a configuration fault and fails closed (GATE_ERROR).
    """
    import jsonschema

    schema = config.get("schema")
    if schema is None:
        if not config.get("schema_path"):
            raise ValueError("json_schema_valid needs config.schema or config.schema_path")
        base = Path(ctx.workflow_dir).resolve()
        schema_file = _inside(base, str(config["schema_path"]))
        if schema_file is None or not schema_file.is_file():
            raise ValueError(f"schema file '{config['schema_path']}' not found inside the workflow dir")
        schema = json.loads(schema_file.read_text(encoding="utf-8"))
    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)

    rel = config.get("path")
    if rel is None and config.get("artifact"):
        rel = ctx.artifacts.get(str(config["artifact"]))
        if rel is None:
            raise ValueError(f"artifact '{config['artifact']}' is not declared for node '{ctx.node_id}'")
    source = str(config.get("source") or ("file" if rel else _payload(ctx)[0]))
    if source == "file":
        if not rel:
            raise ValueError("json_schema_valid with source 'file' needs config.path or config.artifact")
        path = _inside(_workspace(ctx), str(rel))
        if path is None or not path.is_file():
            return GateVerdict.repair(reason=f"'{rel}' does not exist", defects=[Defect(
                code="OUTPUT_MISSING", location=str(rel), message=f"JSON file '{rel}' does not exist in the workspace",
                remediation_action=f"Write valid JSON matching the schema to '{rel}'.")])
        try:
            instance = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return GateVerdict.repair(reason=f"'{rel}' is not valid JSON", defects=[Defect(
                code="JSON_INVALID", location=str(rel), message=f"'{rel}' is not valid JSON: {exc}",
                remediation_action=f"Rewrite '{rel}' as a single well-formed JSON document (no prose, no code fences).")])
        where = str(rel)
    elif source in ("output", "tool_input", "tool_output"):
        instance = {"output": ctx.output, "tool_input": ctx.tool_input, "tool_output": ctx.tool_output}[source]
        where = source
    else:
        raise ValueError(f"unknown config.source {source!r}")

    limit = int(config.get("max_defects", 20))
    errors = sorted(validator_cls(schema).iter_errors(instance), key=lambda e: list(map(str, e.absolute_path)))
    defects = []
    for err in errors[:limit]:
        pointer = "/" + "/".join(str(p) for p in err.absolute_path) if err.absolute_path else ""
        defects.append(Defect(
            code="SCHEMA_INVALID", location=f"{where}#{pointer}", message=err.message[:500],
            remediation_action=f"Change the value at '{pointer or '/'}' in {where} so that it satisfies "
                               f"the schema rule '{err.validator}'."))
    reason = f"{len(errors)} schema violation(s) in {where}"
    return _verdict("repair", defects, reason)


@gate("forbid_paths")
def forbid_paths(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    """Block paths matching forbidden globs. Events: PreToolUse (tool arguments), PreStop (workspace scan).

    Config:
      patterns: list[str]   path globs (``**`` spans directories; a directory pattern covers its
                            contents). Required.
      fields: list[str]     tool_input keys holding paths (default: path, file_path, filename,
                            dest, destination, target, src, source).
      scan_workspace: bool  also flag existing workspace files that match (default: true on
                            PreStop, false otherwise).
      decision: str         "deny" (default) or "repair".
      case_sensitive: bool  match patterns case-sensitively (default false: ``x.PY`` matches ``*.py``).
    Defects: FORBIDDEN_PATH.
    """
    patterns = [str(p) for p in _as_list(config.get("patterns"))]
    if not patterns:
        raise ValueError("forbid_paths needs a non-empty config.patterns list")
    decision = _decision(config, "deny")
    fields = [str(f) for f in _as_list(config.get("fields"))] or [
        "path", "file_path", "filename", "dest", "destination", "target", "src", "source"]
    defects: list[Defect] = []

    ignore_case = not bool(config.get("case_sensitive", False))

    def hit(rel: str) -> str | None:
        return next((p for p in patterns if match_path_glob(rel, p, ignore_case=ignore_case)), None)

    if ctx.tool_name:
        ws = Path(ctx.workspace).resolve() if ctx.workspace else None
        for key in fields:
            value = ctx.tool_input.get(key)
            if not isinstance(value, str) or not value:
                continue
            forms = {value, os.path.normpath(value).replace("\\", "/")}
            if ws is not None:
                resolved = (ws / value).resolve()
                forms.add(resolved.relative_to(ws).as_posix() if resolved.is_relative_to(ws) else resolved.as_posix())
            pattern = next((p for f in sorted(forms) if (p := hit(f))), None)
            if pattern:
                defects.append(Defect(
                    code="FORBIDDEN_PATH", location=f"tool_input/{key}",
                    message=f"{ctx.tool_name}: path '{value}' matches forbidden pattern '{pattern}'",
                    remediation_action=f"Do not touch '{value}'; choose a path that does not match '{pattern}'."))
    if config.get("scan_workspace", ctx.event == HookEvent.PRE_STOP) and ctx.workspace:
        for rel, _ in _walk(_workspace(ctx)):
            pattern = hit(rel)
            if pattern:
                defects.append(Defect(
                    code="FORBIDDEN_PATH", location=rel,
                    message=f"workspace file '{rel}' matches forbidden pattern '{pattern}'",
                    remediation_action=f"Remove '{rel}' from the workspace or move its content to an allowed path."))
    return _verdict(decision, defects, f"{len(defects)} forbidden path(s)")


@gate("max_file_size")
def max_file_size(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    """Cap file sizes. Events: PreToolUse (size of content about to be written), PostToolUse/PreStop (files on disk).

    Config:
      max_bytes: int        limit per file (default: policy.max_file_bytes, else 1048576).
      paths: list[str]      workspace globs to check (default: declared artifacts, else every file).
      content_field: str    tool_input key holding content to be written (default "content").
      decision: str         "repair" (default) or "deny".
    Defects: FILE_TOO_LARGE.
    """
    limit = int(config.get("max_bytes") or ctx.extra.get("max_file_bytes") or 1_048_576)
    decision = _decision(config, "repair")
    defects: list[Defect] = []
    if ctx.event == HookEvent.PRE_TOOL_USE:
        key = str(config.get("content_field", "content"))
        content = ctx.tool_input.get(key)
        if isinstance(content, (str, bytes)):
            size = len(content.encode("utf-8")) if isinstance(content, str) else len(content)
            if size > limit:
                target = ctx.tool_input.get("path", ctx.tool_name or "")
                defects.append(Defect(
                    code="FILE_TOO_LARGE", location=str(target),
                    message=f"content for '{target}' is {size} bytes; the limit is {limit}",
                    remediation_action=f"Shorten the content to at most {limit} bytes or split it across several files."))
        return _verdict(decision, defects, "content too large")
    ws = _workspace(ctx)
    globs = [str(g) for g in _as_list(config.get("paths"))]
    if globs:
        files = list(_walk(ws, globs))
    elif ctx.artifacts:
        files = [(rel, p) for rel in ctx.artifacts.values() if (p := _inside(ws, rel)) is not None and p.is_file()]
    else:
        files = list(_walk(ws))
    for rel, path in files:
        size = _size(path)
        if size is None:
            continue  # dangling symlink / unreadable entry: there is no file content to measure
        if size > limit:
            defects.append(Defect(
                code="FILE_TOO_LARGE", location=rel, message=f"'{rel}' is {size} bytes; the limit is {limit}",
                remediation_action=f"Reduce '{rel}' to at most {limit} bytes (trim, summarise or split it)."))
    return _verdict(decision, defects, f"{len(defects)} file(s) over {limit} bytes")


SECRET_PATTERNS: dict[str, str] = {
    "aws_access_key_id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "api_key_sk": r"\bsk-(?:ant-|proj-|or-)?[A-Za-z0-9_\-]{20,}",
    "github_token": r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})",
    "slack_token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "google_api_key": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "private_key_block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    "credential_assignment": r"(?i)\b(?:api[_-]?key|secret|token|passwd|password)\b[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_\-/+]{16,}",
}


@gate("no_secrets")
def no_secrets(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    """Regex scan for key-like strings in files and payloads. Events: any.

    Config:
      patterns: list[str] | dict[str, str]  extra regexes (dict form: name -> regex).
      replace_defaults: bool   use only ``patterns`` (default false: add to SECRET_PATTERNS).
      paths: list[str]         workspace globs to scan (default: declared artifacts; on PreStop
                               with no artifacts, the whole workspace).
      scan_output: bool        scan tool_input / tool_output / worker output (default true).
      max_scan_bytes: int      skip files larger than this (default 2000000).
      decision: str            default "deny" on PreToolUse (the call must not happen),
                               "repair" on other events (remove the secret and retry).
    Defects: SECRET_DETECTED (the secret itself is never echoed, only a masked prefix).
    """
    patterns: dict[str, str] = {} if config.get("replace_defaults") else dict(SECRET_PATTERNS)
    extra = config.get("patterns") or {}
    if isinstance(extra, dict):
        patterns.update({str(k): str(v) for k, v in extra.items()})
    else:
        patterns.update({f"custom_{i}": str(p) for i, p in enumerate(_as_list(extra))})
    compiled = {name: re.compile(rx) for name, rx in patterns.items()}
    decision = _decision(config, "deny" if ctx.event == HookEvent.PRE_TOOL_USE else "repair")
    defects: list[Defect] = []
    for location, text in _text_targets(ctx, config):
        for name, rx in compiled.items():
            m = rx.search(text)
            if not m:
                continue
            masked = m.group(0)[:4] + "****"
            line = _line_of(text, m.start())
            defects.append(Defect(
                code="SECRET_DETECTED", location=f"{location}:{line}",
                message=f"possible secret ({name}) starting '{masked}' at {location} line {line}",
                remediation_action=f"Remove the credential from {location} and refer to it by environment "
                                   "variable name instead; never write secrets into artifacts or tool calls."))
    return _verdict(decision, defects, f"{len(defects)} possible secret(s) detected")


PLACEHOLDER_PATTERNS: dict[str, str] = {
    "todo": r"\b(?:TODO|FIXME|TBD|XXX)\b",
    "lorem_ipsum": r"(?i)\blorem ipsum\b",
    "as_an_ai": r"(?i)\bas an? (?:AI|artificial intelligence|large language model|language model)\b",
    "bracket_placeholder": r"(?i)\[(?:insert|placeholder|your|citation needed|add|fill in)\b[^\]\n]{0,80}\]",
    "angle_placeholder": r"(?i)<(?:placeholder|insert[^>\n]{0,40}|your[ _-][^>\n]{0,40})>",
    "template_braces": r"\{\{\s*[A-Za-z_][\w .]*\s*\}\}",
}


@gate("no_placeholder_text")
def no_placeholder_text(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    """Reject unfinished text: TODO/FIXME/TBD, lorem ipsum, "as an AI", [insert ...], {{template}}. Events: any.

    Config:
      patterns: list[str] | dict[str, str]  extra regexes (dict form: name -> regex).
      replace_defaults: bool   use only ``patterns`` (default false: add to PLACEHOLDER_PATTERNS).
      paths: list[str]         workspace globs to scan (default: declared artifacts; on PreStop
                               with no artifacts, the whole workspace).
      scan_output: bool        scan tool_input / tool_output / worker output (default true).
      max_defects: int         cap on reported hits (default 20).
      decision: str            "repair" (default) or "deny".
    Defects: PLACEHOLDER_TEXT (location = ``file:line`` or JSON pointer).
    """
    patterns: dict[str, str] = {} if config.get("replace_defaults") else dict(PLACEHOLDER_PATTERNS)
    extra = config.get("patterns") or {}
    if isinstance(extra, dict):
        patterns.update({str(k): str(v) for k, v in extra.items()})
    else:
        patterns.update({f"custom_{i}": str(p) for i, p in enumerate(_as_list(extra))})
    compiled = {name: re.compile(rx) for name, rx in patterns.items()}
    decision = _decision(config, "repair")
    limit = int(config.get("max_defects", 20))
    defects: list[Defect] = []
    for location, text in _text_targets(ctx, config):
        for name, rx in compiled.items():
            for m in rx.finditer(text):
                if len(defects) >= limit:
                    break
                line = _line_of(text, m.start())
                snippet = m.group(0)[:60]
                defects.append(Defect(
                    code="PLACEHOLDER_TEXT", location=f"{location}:{line}",
                    message=f"placeholder text ({name}) '{snippet}' at {location} line {line}",
                    remediation_action=f"Replace '{snippet}' at {location} line {line} with the finished "
                                       "content, or delete the sentence if there is nothing real to say."))
    return _verdict(decision, defects, f"{len(defects)} placeholder(s) found")


@gate("immutable_untouched")
def immutable_untouched(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    """The workflow pack's immutable files (contract, evals...) still match the manifest. Events: any.

    The manifest (relpath -> sha256, from ``contracts.build_manifest``) is read from
    ``ctx.extra["manifest"]``; ``GateRunner(manifest=...)`` and the harness both put it there.
    Without a manifest nothing can be compared, so the gate allows and says so in ``reason``.

    Config:
      workflow_dir: str   override the directory to verify (default ``ctx.workflow_dir``).
    Defects (deny): IMMUTABLE_MODIFIED, IMMUTABLE_DELETED.
    """
    manifest = ctx.extra.get("manifest")
    if not isinstance(manifest, dict):
        return GateVerdict.allow(reason="no manifest in ctx.extra['manifest']; immutability not checked", checked=False)
    workflow_dir = config.get("workflow_dir") or ctx.workflow_dir
    if not workflow_dir:
        raise ValueError("immutable_untouched needs ctx.workflow_dir")
    defects = verify_manifest(Path(workflow_dir), manifest)
    if defects:
        return GateVerdict.deny(reason=f"{len(defects)} immutable file(s) changed", defects=defects)
    return GateVerdict.allow(checked=True, files=len(manifest))


@gate("command_succeeds")
async def command_succeeds(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    """Run a linter/test command inside the workspace; a wrong exit status is a repair. Events: any.

    Config:
      command: str | list[str]  shell string, or argv list run without a shell. Required.
      cwd: str                  workspace-relative working directory (default ".").
      timeout_s: float          default: 90% of the gate's own timeout_s (so a slow command is a
                                repairable COMMAND_TIMEOUT, not a gate error).
      expect_exit: int          expected exit status (default 0).
      tail_lines: int           lines of stderr (stdout if stderr is empty) in the defect (default 20).
      code: str                 defect code on failure (default COMMAND_FAILED).
      env: dict[str, str]       extra environment variables.
      remediation: str          remediation text (default: fix the reported problems and re-run).
      decision: str             "repair" (default) or "deny".
    Defects: COMMAND_FAILED (or ``code``), COMMAND_TIMEOUT.
    """
    command = config.get("command")
    if not command or not isinstance(command, (str, list)):
        raise ValueError("command_succeeds needs config.command (string or argv list)")
    ws = _workspace(ctx)
    cwd = _inside(ws, str(config.get("cwd", ".")))
    if cwd is None or not cwd.is_dir():
        raise ValueError(f"config.cwd '{config.get('cwd')}' is not a directory inside the workspace")
    gate_timeout = float(ctx.extra.get("gate", {}).get("timeout_s", 60.0))
    timeout_s = float(config.get("timeout_s") or gate_timeout * 0.9)
    decision = _decision(config, "repair")
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in (config.get("env") or {}).items()})
    env.update(AGENT_FORGE_WORKSPACE=str(ws), AGENT_FORGE_WORKFLOW_DIR=ctx.workflow_dir)
    shown = command if isinstance(command, str) else " ".join(map(str, command))
    rc, out, err, timed_out = await _run_subprocess(command, cwd=cwd, stdin=None, env=env, timeout_s=timeout_s)
    if timed_out:
        return GateVerdict(decision=Decision(decision), reason=f"`{shown}` timed out", defects=[Defect(
            code="COMMAND_TIMEOUT", location=shown, message=f"`{shown}` did not finish within {timeout_s:g}s",
            remediation_action="Make the checked artifact cheaper to verify (or remove whatever makes the check hang).")])
    expected = int(config.get("expect_exit", 0))
    if rc == expected:
        return GateVerdict.allow(exit_code=rc)
    tail = _tail(err if err.strip() else out, int(config.get("tail_lines", 20)))
    return GateVerdict(decision=Decision(decision), reason=f"`{shown}` exited with status {rc}", defects=[Defect(
        code=str(config.get("code", "COMMAND_FAILED")), location=shown,
        message=f"`{shown}` exited with status {rc} (expected {expected}):\n{tail}".rstrip(),
        remediation_action=str(config.get("remediation") or f"Fix the problems reported above so that `{shown}` exits with status {expected}."))])
