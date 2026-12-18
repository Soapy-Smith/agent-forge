"""agent-forge command line.

    agent-forge run verified_brief --input question="..."
    agent-forge inspect <run_id> / resume <run_id> / approve <run_id> --reviewer NAME

Exit codes: 0 = ACCEPTED / AWAITING_APPROVAL, 2 = BLOCKED, 3 = EXHAUSTED, 4 = FAILED, 7 = AWAITING_CHECKPOINT,
1 = usage or configuration error (bad arguments, invalid contract, unknown run, refused
resume or approval...), 130 = interrupted (Ctrl-C; the run can be resumed).
"""
# ruff: noqa: B008  (typer declares options as call defaults)
from __future__ import annotations

import asyncio
import functools
import importlib.metadata
import importlib.util
import json
import os
import re
import shlex
import shutil
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from typer.core import TyperGroup

from agent_forge import __version__, engine
from agent_forge.runtime import audit, evalsuite, learn, team
from agent_forge.runtime import factory as factory_mod
from agent_forge.runtime import host as host_mode
from agent_forge.runtime import ingest as ingest_mod
from agent_forge.runtime import memory as memory_mod
from agent_forge.runtime import project as project_mod
from agent_forge.runtime.contracts import (
    ContractError,
    discover_workflows,
    load_contract,
    load_policy,
    load_workflow,
    resolve_callable,
    validate_inputs,
)
from agent_forge.runtime.gates import BUILTIN_GATES
from agent_forge.runtime.graph import Graph, GraphNode
from agent_forge.runtime.llm import ModelsConfigError, load_models_config
from agent_forge.runtime.state import RunStore, new_run_id, read_trace
from agent_forge.runtime.types import Contract, HookEvent, WorkflowSpec

EXIT_OK, EXIT_ERROR, EXIT_BLOCKED, EXIT_EXHAUSTED, EXIT_FAILED = 0, 1, 2, 3, 4
EXIT_EVAL_FAILED = 6  # `eval`: a case ended the wrong way, or the suite regressed against the baseline
EXIT_AWAITING_MODEL = 5  # host mode: the run is paused until the host assistant answers its requests
EXIT_AWAITING_CHECKPOINT = 7  # the run is paused until a human decides on a checkpoint
EXIT_LINE_STOPPED = 8  # a factory line stopped itself and waits for a person
STATUS_EXIT = {
    "ACCEPTED": EXIT_OK, "AWAITING_APPROVAL": EXIT_OK, "APPROVED": EXIT_OK,
    "BLOCKED": EXIT_BLOCKED, "EXHAUSTED": EXIT_EXHAUSTED, "FAILED": EXIT_FAILED, "REJECTED": EXIT_FAILED,
    "AWAITING_MODEL": EXIT_AWAITING_MODEL, "AWAITING_CHECKPOINT": EXIT_AWAITING_CHECKPOINT,
}
STATUS_STYLE = {
    "ACCEPTED": "green", "APPROVED": "bold green", "AWAITING_APPROVAL": "yellow", "RUNNING": "cyan",
    "AWAITING_MODEL": "yellow", "AWAITING_CHECKPOINT": "yellow", "CHANGES_REQUESTED": "yellow",
    "BLOCKED": "red", "EXHAUSTED": "red", "FAILED": "bold red", "REJECTED": "bold red", "SKIPPED": "dim",
    "INTERRUPTED": "yellow",
}
BUILTIN_TOOL_NAMES = {"read_file", "write_file", "list_dir", "search_corpus", "search_passages", "read_passage",
                      "corpus_outline", "fetch_url", "note_decision", "recall", "remember", "memory_feedback"}
# Standard key variable per LiteLLM vendor prefix, used only to report "set / not set".
VENDOR_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY", "mistral": "MISTRAL_API_KEY", "groq": "GROQ_API_KEY",
    "azure": "AZURE_API_KEY", "xai": "XAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
}
_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_STATE: dict[str, Any] = {"debug": False, "explicit_exit": False, "run_id": None}

out = Console()
err = Console(stderr=True)


class _ForgeGroup(TyperGroup):
    """Exit code 2 is reserved for BLOCKED, so click's usage errors (normally 2) become 1."""

    def main(self, *args: Any, **kwargs: Any) -> Any:
        _STATE["explicit_exit"] = False
        _STATE["run_id"] = None
        try:
            return super().main(*args, **kwargs)
        except SystemExit as exc:
            if exc.code == 2 and not _STATE["explicit_exit"]:
                raise SystemExit(EXIT_ERROR) from None
            raise


app = typer.Typer(
    name="agent-forge", cls=_ForgeGroup, no_args_is_help=True, add_completion=False,
    pretty_exceptions_enable=False, rich_markup_mode=None,
    help="Model-agnostic agent runtime: contracts, deterministic gates, bounded repair loops, audit trails.",
)


# --------------------------------------------------------------------------- #
# plumbing
# --------------------------------------------------------------------------- #


class CliError(Exception):
    """A user-facing error: printed without a traceback, exit code 1."""


def _exit(code: int) -> None:
    _STATE["explicit_exit"] = True
    raise typer.Exit(code)


def _guard(fn):
    """Turn expected errors into one readable line + exit 1 (full traceback with --debug)."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (typer.Exit, typer.Abort, SystemExit):
            raise
        except (CliError, ContractError, engine.EngineError, ModelsConfigError, FileNotFoundError) as exc:
            if _STATE["debug"]:
                raise
            err.print(f"[bold red]error:[/] {escape(str(exc))}")
            _exit(EXIT_ERROR)
        except KeyboardInterrupt:
            rid = _STATE.get("run_id") or "<run_id>"
            err.print(f"[yellow]interrupted[/] - state is on disk; continue with `agent-forge resume {rid}`")
            _exit(130)
        except Exception as exc:  # last line of defence: still no traceback by default
            if _STATE["debug"]:
                raise
            err.print(f"[bold red]error:[/] {type(exc).__name__}: {escape(str(exc))}  (re-run with --debug)")
            _exit(EXIT_ERROR)

    return wrapper


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"agent-forge {_pkg_version()}")
        raise typer.Exit()


@app.callback()
def _root(
    debug: bool = typer.Option(False, "--debug", help="Show full tracebacks instead of one-line errors."),
    version: bool = typer.Option(False, "--version", callback=_version_callback, is_eager=True,
                                 help="Print the version and exit."),
) -> None:
    _STATE["debug"] = debug


def _pkg_version() -> str:
    try:
        return importlib.metadata.version("agent-forge")
    except importlib.metadata.PackageNotFoundError:
        return __version__


def _runs_root(runs_root: Path | None) -> Path:
    return Path(runs_root).resolve() if runs_root else engine.default_runs_root()


def _open_run(run_id: str, runs_root: Path | None) -> RunStore:
    root = _runs_root(runs_root)
    if not _RUN_ID_RE.match(run_id or ""):
        raise CliError(f"invalid run id {run_id!r}")
    if not (root / run_id / "state.json").is_file():
        known = [r["run_id"] for r in engine.list_runs(root)][:5]
        hint = f"; most recent: {', '.join(known)}" if known else "; no runs there yet"
        raise CliError(f"no run {run_id!r} under {root}{hint}")
    return RunStore.open(root, run_id)


def _status_text(status: str | None) -> str:
    status = status or "?"
    style = STATUS_STYLE.get(status)
    return f"[{style}]{status}[/]" if style else status


def _json_out(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, default=str) + "\n")
    sys.stdout.flush()


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #

_TRUE, _FALSE = {"true", "1", "yes", "y", "on"}, {"false", "0", "no", "n", "off"}


def coerce_value(raw: str, type_name: str, key: str = "") -> Any:
    """Convert one ``--input key=value`` string to the type the contract declares."""
    where = f"input '{key}': " if key else ""
    try:
        if type_name == "string":
            return raw
        if type_name == "integer":
            return int(raw.strip())
        if type_name == "number":
            return float(raw.strip())
        if type_name == "boolean":
            low = raw.strip().lower()
            if low in _TRUE:
                return True
            if low in _FALSE:
                return False
            raise ValueError("expected true/false")
        if type_name == "array":
            text = raw.strip()
            if text.startswith("["):
                value = json.loads(text)
                if not isinstance(value, list):
                    raise ValueError("expected a JSON list")
                return value
            return [part.strip() for part in text.split(",") if part.strip()]
        if type_name == "object":
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("expected a JSON object")
            return value
    except (ValueError, json.JSONDecodeError) as exc:
        raise CliError(f"{where}cannot read {raw!r} as {type_name}: {exc}") from exc
    return raw


def load_inputs_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CliError(f"inputs file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise CliError(f"{path}: cannot parse: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise CliError(f"{path}: top level must be a mapping of input name -> value")
    return data


def build_inputs(contract: Contract, pairs: list[str] | None, inputs_file: Path | None) -> dict[str, Any]:
    """Merge --inputs-file and --input pairs (pairs win), coercing pair values by declared type."""
    inputs: dict[str, Any] = load_inputs_file(inputs_file) if inputs_file else {}
    for pair in pairs or []:
        if "=" not in pair:
            raise CliError(f"--input expects key=value, got {pair!r}")
        key, _, raw = pair.partition("=")
        key = key.strip()
        spec = contract.inputs.get(key)
        # an undeclared key is passed through so validate_inputs can report it with a suggestion
        inputs[key] = coerce_value(raw, spec.type, key) if spec else raw
    return inputs


# --------------------------------------------------------------------------- #
# live progress: tail the run's hash-chained trace from a thread
# --------------------------------------------------------------------------- #


def format_trace_event(ev: dict[str, Any]) -> str | None:
    """One human line for the trace events worth watching; None for the rest."""
    kind, node = ev.get("kind"), ev.get("node_id", "")
    if kind == "run.offline":
        return "[dim]offline: using the pack's deterministic mock responder[/]"
    if kind == "run.serialised":
        return "[yellow]note:[/] nodes run one at a time (bounded nodes without declared artifacts)"
    if kind == "node.start":
        return f"[cyan]>[/] {node}: started"
    if kind == "node.reused":
        return f"[dim]= {node}: reused (inputs unchanged)[/]"
    if kind == "node.skipped":
        return f"[dim]- {node}: skipped (upstream {ev.get('blocked_by', '?')} did not pass)[/]"
    if kind == "loop.attempt.end":
        codes = ", ".join(dict.fromkeys(ev.get("defects") or []))
        tail = f" - defects: {codes}" if codes else ""
        if ev.get("error"):
            tail += f" - error: {str(ev['error'])[:120]}"
        return f"  {node}: attempt {ev.get('attempt')} -> {ev.get('decision')}{escape(tail)}"
    if kind == "loop.escalate":
        return f"  {node}: stalled on {', '.join(ev.get('codes') or [])}; escalating to role '{ev.get('to_role')}'"
    if kind == "loop.terminal":
        return f"  {node}: {_status_text(ev.get('state'))} ({escape(str(ev.get('reason', '')))})"
    if kind == "node.end" and ev.get("status") not in ("ok", None):
        return f"[red]x[/] {node}: {ev.get('status')}"
    return None


class TraceTail:
    """Print progress lines while a run executes, by following trace.jsonl from a daemon thread.

    The engine has no callback API; the trace is the single source of truth, so the CLI reads it
    exactly as an outside observer (or `tail -f`) would.
    """

    def __init__(self, path: Path, console: Console, interval: float = 0.15):
        self.path, self.console, self.interval = Path(path), console, interval
        self._offset = self.path.stat().st_size if self.path.exists() else 0
        self._buf = b""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="agent-forge-trace-tail", daemon=True)

    def start(self) -> TraceTail:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._drain()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._drain()

    def _drain(self) -> None:
        try:
            with open(self.path, "rb") as f:
                f.seek(self._offset)
                chunk = f.read()
        except OSError:
            return
        self._offset += len(chunk)
        self._buf += chunk
        *lines, self._buf = self._buf.split(b"\n")
        for raw in lines:
            try:
                line = format_trace_event(json.loads(raw))
            except (json.JSONDecodeError, AttributeError):
                continue
            if line:
                self.console.print(line, soft_wrap=True)


def _execute(coro_factory, trace_path: Path, progress: bool) -> engine.RunResult:
    tail = TraceTail(trace_path, err).start() if progress else None
    try:
        return asyncio.run(coro_factory())
    finally:
        if tail:
            tail.stop()


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #


def _defect_codes(defects: list[Any] | None) -> str:
    codes: dict[str, int] = {}
    for d in defects or []:
        code = d.get("code", "?") if isinstance(d, dict) else str(d)
        codes[code] = codes.get(code, 0) + 1
    return ", ".join(f"{c} x{n}" if n > 1 else c for c, n in codes.items())


def _attempt_count(value: Any) -> str:
    if isinstance(value, list):
        return str(len(value))
    return str(value) if value not in (None, "") else "-"


def _nodes_table(nodes: dict[str, dict[str, Any]], order: list[str] | None = None) -> Table:
    table = Table(box=None, pad_edge=False, header_style="bold")
    for col in ("node", "status", "attempts", "unresolved defects", "reason"):
        table.add_column(col, overflow="fold")
    for nid in order or list(nodes):
        info = nodes.get(nid) or {}
        status = info.get("status") or info.get("loop_state") or info.get("graph_status") or "-"
        table.add_row(nid, _status_text(status), _attempt_count(info.get("attempts")),
                      escape(_defect_codes(info.get("defects"))) or "-", escape(str(info.get("reason") or "")))
    return table


def _fmt_cap(value: Any) -> str:
    try:
        return "unlimited" if value is None or float(value) == float("inf") else f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def _budget_line(budget: dict[str, Any]) -> str:
    if not budget:
        return "budget: nothing recorded yet (the run did not get as far as its first attempt)"
    cost, cap = float(budget.get("cost_usd") or 0), budget.get("cost_cap_usd")
    tokens = int(budget.get("prompt_tokens") or 0) + int(budget.get("completion_tokens") or 0)
    return (f"cost ${cost:.4f} / ${_fmt_cap(cap)}   tool calls {budget.get('tool_calls', 0)} / "
            f"{_fmt_cap(budget.get('tool_budget'))}   tokens {tokens}")


def artifact_paths(contract: Contract | None, workspace: Path) -> list[tuple[str, Path, bool]]:
    """(name, absolute path, exists) for every output the contract requires."""
    if contract is None:
        return []
    return [(o.name, workspace / o.path, (workspace / o.path).is_file()) for o in contract.required_outputs]


def _render_result(result: engine.RunResult, contract: Contract | None) -> None:
    out.print()
    out.print(f"[bold]run[/] {result.run_id}   {_status_text(result.status)}")
    if result.reason:
        out.print(f"reason: {escape(result.reason)}")
    out.print(_nodes_table(result.nodes))
    if result.reused:
        out.print(f"[dim]reused from the previous run: {', '.join(result.reused)}[/]")
    out.print(_budget_line(result.budget))
    arts = artifact_paths(contract, result.run_dir / "workspace")
    for name, path, exists in arts:
        out.print(f"output {name}: {path}" + ("" if exists else "  [red](missing)[/]"), soft_wrap=True)
    if result.approval_package:
        out.print(f"approval package: {result.approval_package}", soft_wrap=True)
    for req in result.pending:
        why = "  [red](last answer did not fit the schema)[/]" if req.get("validation_error") else ""
        out.print(f"request {req['request_id']}: {result.run_dir / 'host' / 'requests' / (req['request_id'] + '.json')}{why}",
                  soft_wrap=True)
    for hint in _next_steps(result.status, result.run_id):
        out.print(f"[dim]next:[/] {hint}", soft_wrap=True)
    key = next((p for _, p, exists in arts if exists), None)
    if key and STATUS_EXIT.get(result.status) == EXIT_OK:
        out.print(f"artifact: {key}", soft_wrap=True)


def _next_steps(status: str, run_id: str) -> list[str]:
    if status == "AWAITING_APPROVAL":
        return [f"review the approval package, then: agent-forge approve {run_id} --reviewer <name>  (or --reject)"]
    if status == "AWAITING_CHECKPOINT":
        return ["the run is paused at a checkpoint: read the top of the approval package, then:",
                f"agent-forge checkpoint {run_id} --reviewer <name>   (the run continues; --reject ends it)"]
    if status == "AWAITING_MODEL":
        return ["read each request file (messages + json_schema) and write the JSON answer to a file, then:",
                f"agent-forge answer {run_id} <request_id> <answer.json>   (the run continues once every request is answered)"]
    if status in ("BLOCKED", "EXHAUSTED", "FAILED"):
        return [f"agent-forge inspect {run_id}    (per-node defects and the trace summary)",
                f"agent-forge resume {run_id}     (retry the unfinished nodes; accepted ones are reused)",
                "artifacts of nodes that did not pass were moved to workspace/rejected/<node>/"]
    return []


def _load_contract_quiet(workflow_dir: str | Path | None) -> Contract | None:
    if not workflow_dir:
        return None
    try:
        return load_contract(Path(workflow_dir), strict=False)
    except (ContractError, OSError):
        return None


# --------------------------------------------------------------------------- #
# run / resume
# --------------------------------------------------------------------------- #


@app.command()
@_guard
def run(
    workflow: str = typer.Argument(..., metavar="WORKFLOW",
                                help="Workflow name (see `agent-forge workflows`) or path to a pack."),
    input_: list[str] = typer.Option(None, "--input", "-i", metavar="KEY=VALUE",
                                     help="Workflow input; repeatable. Coerced to the contract's type."),
    inputs_file: Path = typer.Option(None, "--inputs-file", help="JSON or YAML file of inputs."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live [$AGENT_FORGE_RUNS or ./runs]."),
    run_id: str = typer.Option(None, "--run-id", help="Use this run id instead of a generated one."),
    profile: str = typer.Option(None, "--profile", help="Model profile from models.yaml [$AGENT_FORGE_PROFILE]."),
    models: Path = typer.Option(None, "--models", help="Path to models.yaml."),
    policy: Path = typer.Option(None, "--policy", help="Path to policy.yaml."),
    corpus_dir: Path = typer.Option(None, "--corpus-dir", help="Read-only corpus for search_corpus [<pack>/corpus]."),
    source: list[Path] = typer.Option(
        None, "--source", metavar="FILE_OR_DIR",
        help="Document(s) to use as the corpus (PDF, DOCX, HTML, Markdown, text); repeatable. They are converted "
             "with `agent-forge ingest` into <runs>/_corpora/<run-id>/. Not together with --corpus-dir."),
    approve_tool: list[str] = typer.Option(None, "--approve-tool", metavar="NAME",
                                           help="Pre-approve a tool that policy holds for a human; repeatable."),
    force: list[str] = typer.Option(None, "--force", metavar="NODE", help="Re-run this node even if reusable."),
    tool_budget: int = typer.Option(None, "--tool-budget", min=0,
                                    help="Tool-call budget for this run instead of the contract's."),
    no_memory: bool = typer.Option(False, "--no-memory", help="Run without the cross-run memory store."),
    host: bool = typer.Option(
        False, "--host",
        help="Host mode: no API. Each model call pauses the run with a request file that the assistant "
             "driving agent-forge answers (`agent-forge answer`). Gates and budgets are unchanged."),
    separate_agents: bool = typer.Option(False, "--separate-agents", help="Host mode with a team: each node must be answered by a different named agent (see `agent-forge handoff`)."),
    manager: str = typer.Option("", "--manager", help="With --separate-agents: the name of the agent that hands work out; it may not answer for a role."),
    as_json: bool = typer.Option(False, "--json", help="Print the RunResult as JSON (no progress output)."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No live progress, just the summary."),
) -> None:
    """Run a workflow pack end to end."""
    if separate_agents and not host:
        raise CliError("--separate-agents needs --host")
    workflow_dir = engine.resolve_workflow_dir(workflow)
    if corpus_dir is not None and not corpus_dir.is_dir():
        raise CliError(f"--corpus-dir {corpus_dir} is not a directory")
    contract = load_contract(workflow_dir, policy=load_policy(policy))
    inputs = build_inputs(contract, input_, inputs_file)
    root = _runs_root(runs_root)
    if run_id is None:
        run_id = new_run_id()
    elif not _RUN_ID_RE.match(run_id):
        raise CliError(f"invalid --run-id {run_id!r}: use letters, digits, '.', '_' and '-'")
    elif (root / run_id / "state.json").exists():
        raise CliError(f"run {run_id!r} already exists under {root}; use `agent-forge resume {run_id}`")
    # validate before a run directory is created, so a typo does not leave an empty run behind
    validate_inputs(contract, inputs)
    load_models_config(models).active_profile_name(profile)
    if source:
        if corpus_dir is not None:
            raise CliError("use either --source or --corpus-dir, not both")
        corpus_dir = root / "_corpora" / run_id
        try:
            reports = ingest_mod.ingest(list(source), corpus_dir)
        except ingest_mod.IngestError as exc:
            raise CliError(str(exc)) from None
        if not as_json:
            _print_ingest(reports, corpus_dir)
    _STATE["run_id"] = run_id
    if not as_json:
        err.print(f"[bold]{contract.name}[/] v{contract.version}  run {run_id}")
    result = _execute(
        lambda: engine.run_workflow(
            workflow_dir, inputs, runs_root=root, run_id=run_id, models_path=models, policy_path=policy,
            profile=profile, approved_tools=list(approve_tool or []), corpus_dir=corpus_dir,
            force=set(force) if force else None, tool_budget=tool_budget, host=host or None,
            separate_agents=separate_agents or None, manager=manager or None,
            use_memory=not no_memory,
        ),
        root / run_id / "trace.jsonl", progress=not (as_json or quiet),
    )
    _finish(result, contract, as_json)


@app.command()
@_guard
def resume(
    run_id: str = typer.Argument(..., metavar="RUN_ID", help="Run to continue."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    no_retry_blocked: bool = typer.Option(False, "--no-retry-blocked",
                                          help="Do not give BLOCKED/EXHAUSTED nodes a fresh set of attempts."),
    approve_tool: list[str] = typer.Option(None, "--approve-tool", metavar="NAME",
                                           help="Approve a tool that was held for a human; repeatable."),
    force: list[str] = typer.Option(None, "--force", metavar="NODE",
                                    help="Run this node's worker and gates again even if it already passed."),
    profile: str = typer.Option(None, "--profile", help="Model profile [default: the one the run started with]."),
    models: Path = typer.Option(None, "--models", help="Path to models.yaml [default: as the run started]."),
    policy: Path = typer.Option(None, "--policy", help="Path to policy.yaml [default: as the run started]."),
    corpus_dir: Path = typer.Option(None, "--corpus-dir", help="Read-only corpus [default: as the run started]."),
    accept_pack_change: bool = typer.Option(
        False, "--accept-pack-change",
        help="Resume although the workflow pack changed since the run started; every node is evaluated again."),
    max_resumes: int = typer.Option(None, "--max-resumes", min=0,
                                    help="Allow this many retry resumes for this run instead of the contract's max_resumes."),
    tool_budget: int = typer.Option(None, "--tool-budget", min=0,
                                    help="Raise the run's cumulative tool-call budget to this number."),
    as_json: bool = typer.Option(False, "--json", help="Print the RunResult as JSON."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No live progress, just the summary."),
) -> None:
    """Resume a crashed, blocked or exhausted run from its on-disk state.

    A crashed run continues where it stopped. BLOCKED/EXHAUSTED nodes get a fresh round of attempts
    (at most the contract's max_resumes times per run); attempt history, cost and tool calls are
    cumulative. The corpus, policy, models file and profile of the original run are reused."""
    store = _open_run(run_id, runs_root)
    _STATE["run_id"] = run_id
    if corpus_dir is not None and not corpus_dir.is_dir():
        raise CliError(f"--corpus-dir {corpus_dir} is not a directory")
    state = store.load_state()
    if state.get("status") in ("APPROVED", "REJECTED"):
        raise CliError(f"run {run_id} already has a human decision ({state['status']}); start a new run instead")
    contract = _load_contract_quiet(state.get("workflow_dir"))
    if not as_json:
        err.print(f"[bold]{state.get('workflow', '?')}[/]  resuming run {run_id} (was {state.get('status')})")
    result = _execute(
        lambda: engine.resume_run(
            run_id, runs_root=store.run_dir.parent, retry_blocked=not no_retry_blocked,
            approved_tools=list(approve_tool or []), force=set(force) if force else None,
            models_path=models, policy_path=policy, profile=profile, corpus_dir=corpus_dir,
            accept_pack_change=accept_pack_change, max_resumes=max_resumes, tool_budget=tool_budget,
        ),
        store.trace_path, progress=not (as_json or quiet),
    )
    _finish(result, contract, as_json)


def _finish(result: engine.RunResult, contract: Contract | None, as_json: bool) -> None:
    if as_json:
        _json_out(result.to_dict())
    else:
        _render_result(result, contract)
    _exit(STATUS_EXIT.get(result.status, EXIT_FAILED))


# --------------------------------------------------------------------------- #
# memory
# --------------------------------------------------------------------------- #

memory_app = typer.Typer(help="Inspect and manage the cross-run memory store.", no_args_is_help=True)
app.add_typer(memory_app, name="memory")


def _memory_store(runs_root: Path | None, memory_root: Path | None) -> memory_mod.MemoryStore:
    return memory_mod.MemoryStore(memory_root or memory_mod.default_memory_root(_runs_root(runs_root)))


_MEM_ROOT = typer.Option(None, "--memory-root", help="Memory directory [$AGENT_FORGE_MEMORY or <runs>/_memory].")
_MEM_RUNS = typer.Option(None, "--runs-root", help="Runs directory the memory belongs to.")


@memory_app.command("list")
@_guard
def memory_list(
    scope: str = typer.Option(None, "--scope", help="Only this scope, e.g. global, workflow:verified_brief, corpus:<id>."),
    include_all: bool = typer.Option(False, "--all", help="Also show expired and retired entries."),
    runs_root: Path = _MEM_RUNS, memory_root: Path = _MEM_ROOT,
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """List memory entries: what is remembered, where it applies, where it came from, when it expires."""
    store = _memory_store(runs_root, memory_root)
    entries = store.list([scope] if scope else None, include_inactive=include_all)
    if as_json:
        _json_out({"store": str(store.root), "entries": entries})
        return
    if not entries:
        out.print(f"no memory entries in {store.root}", soft_wrap=True)
        return
    table = Table(box=None, pad_edge=False)
    for col in ("id", "scope", "kind", "status", "from run", "expires", "recalled", "helped", "no effect", "text"):
        table.add_column(col, overflow="fold")
    for e in entries:
        status = e.get("status") if e.get("usable") else (e.get("unusable_because") or e.get("status"))
        stats = e.get("stats") or {}
        table.add_row(e["id"], e["scope"], e["kind"], str(status), str((e.get("origin") or {}).get("run_id")),
                      str(e.get("expires_at") or "never")[:10], str(e.get("uses") or 0), str(stats.get("helped", "-")),
                      str(stats.get("no_effect", "-")), escape(e["text"][:140]))
    out.print(table)


@memory_app.command("show")
@_guard
def memory_show(
    entry_id: str = typer.Argument(..., metavar="ID"),
    runs_root: Path = _MEM_RUNS, memory_root: Path = _MEM_ROOT,
) -> None:
    """Show one entry in full, including its origin (run, node, workspace commit) and validity conditions."""
    store = _memory_store(runs_root, memory_root)
    found = next((e for e in store.list(include_inactive=True) if e["id"] == entry_id), None)
    if found is None:
        raise CliError(f"no memory entry {entry_id!r} in {store.root}")
    _json_out(found)


@memory_app.command("retire")
@_guard
def memory_retire(
    entry_id: str = typer.Argument(..., metavar="ID"),
    reason: str = typer.Option(..., "--reason", help="Why this entry should no longer be used."),
    runs_root: Path = _MEM_RUNS, memory_root: Path = _MEM_ROOT,
) -> None:
    """Stop using an entry. It stays on file, marked retired with the reason."""
    store = _memory_store(runs_root, memory_root)
    if store.retire(entry_id, reason) is None:
        raise CliError(f"no memory entry {entry_id!r} in {store.root}")
    out.print(f"retired {entry_id}")


@memory_app.command("prune")
@_guard
def memory_prune(runs_root: Path = _MEM_RUNS, memory_root: Path = _MEM_ROOT) -> None:
    """Mark entries that are past their expiry date as expired."""
    expired = _memory_store(runs_root, memory_root).prune()
    out.print(f"expired {len(expired)} entr{'y' if len(expired) == 1 else 'ies'}" + (": " + ", ".join(expired) if expired else ""))


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #

_OUTCOME_STYLE = {"true_accept": "green", "true_reject": "green", "false_accept": "bold red", "false_reject": "red",
                  "expectation_failed": "red", "error": "bold red", "skipped": "dim"}


def _fmt_metric(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 100 else (f"{value:.4f}".rstrip("0").rstrip(".") if value else "0")
    return str(value)


@app.command("eval")
@_guard
def eval_cmd(
    target: str = typer.Argument(..., metavar="SUITE_OR_WORKFLOW",
                                 help="A suite.yaml, or a workflow that ships eval_suite/suite.yaml."),
    profile: str = typer.Option(None, "--profile", help="Model profile to evaluate [$AGENT_FORGE_PROFILE]."),
    models: Path = typer.Option(None, "--models", help="Path to models.yaml."),
    case: list[str] = typer.Option(None, "--case", metavar="ID", help="Run only this case; repeatable."),
    out_dir: Path = typer.Option(None, "--out", "-o", help="Directory for report.json and the case runs [eval_reports/<suite>-<time>]."),
    baseline: Path = typer.Option(None, "--baseline", help="An earlier report.json to compare against."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Run an evaluation suite and report accepted results, false accepts and rejects, repairs and cost.

    Each case is a full run through the same gates. A case is labelled with whether ACCEPTED is the
    right way for it to end, so the report separates a gate that lets bad work through (false accept)
    from one that blocks good work (false reject). Cost is reported per correctly accepted result.
    Exit code 0 only when every case ended the way it should and nothing regressed against --baseline."""
    try:
        suite_path = evalsuite.find_suite(target)
        if out_dir is None:
            out_dir = Path("eval_reports") / f"{suite_path.parent.parent.name}-{new_run_id()}"
        if (out_dir / "report.json").exists():
            raise CliError(f"{out_dir} already holds a report; choose another --out")
        report = asyncio.run(evalsuite.run_suite(suite_path, out_dir=out_dir, profile=profile, models_path=models,
                                                 only=list(case) if case else None))
        diff = None
        if baseline is not None:
            try:
                diff = evalsuite.compare(report, json.loads(baseline.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError) as exc:
                raise CliError(f"cannot read baseline {baseline}: {exc}") from None
            report["comparison"] = diff
            (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    except evalsuite.SuiteError as exc:
        raise CliError(str(exc)) from None
    summary = report["summary"]
    failed = summary["correct"] != summary["ran"] or summary["errors"] or bool(diff and diff["regressed"])
    if as_json:
        _json_out(report)
        _exit(EXIT_EVAL_FAILED if failed else EXIT_OK)
    con = out
    con.print(f"[bold]{report['suite']}[/]   profile {report['profile']}   worker model {report['worker_model']}")
    problems: list[str] = []
    table = Table(box=None, pad_edge=False)
    for col in ("case", "label", "outcome", "tries", "cost"):
        table.add_column(col, no_wrap=True)
    for c in report["cases"]:
        style = _OUTCOME_STYLE.get(c["outcome"], "")
        notes = "; ".join([*c["failures"], *(c["defects"] if c["outcome"] not in ("true_reject", "true_accept") else []),
                           c["note"]]).strip("; ")
        table.add_row(c["id"], "accept" if c["should_accept"] else "stop",
                      f"[{style}]{c['outcome']}[/]" if style else c["outcome"], str(c["attempts"]), f"${c['cost_usd']:.4f}")
        if notes:
            problems.append(f"{c['id']}: {notes[:300]}")
    con.print(table)
    for line in problems:
        con.print(f"  [dim]{escape(line)}[/]", soft_wrap=True)
    con.print()
    rows = [
        ("cases run", f"{summary['ran']} of {summary['cases']}" + (f" ({summary['skipped']} skipped)" if summary["skipped"] else "")),
        ("ended the way they should", f"{summary['correct']} of {summary['ran']}"),
        ("false accepts (bad work let through)", summary["false_accepts"]),
        ("false rejects (good work blocked)", summary["false_rejects"]),
        ("expectation failures", summary["expectation_failures"]),
        ("good cases that needed a repair / recovered", f"{summary['good_needing_repair']} / {summary['repaired_then_accepted']}"),
        ("cost per accepted result", "-" if summary["cost_per_accepted_usd"] is None else f"${summary['cost_per_accepted_usd']:.4f}"),
        ("tokens per accepted result", _fmt_metric(summary["tokens_per_accepted"])),
        ("tool calls per accepted result", _fmt_metric(summary["tool_calls_per_accepted"])),
    ]
    metrics = Table(box=None, pad_edge=False, show_header=False)
    metrics.add_column("metric")
    metrics.add_column("value")
    for name, value in rows:
        metrics.add_row(name, _fmt_metric(value) if not isinstance(value, str) else value)
    con.print(metrics)
    if diff is not None:
        con.print()
        con.print(f"[bold]against baseline[/] (profile {diff['baseline_profile']}):")
        if not diff["deltas"] and not diff["changed_cases"]:
            con.print("  no change")
        for key, d in diff["deltas"].items():
            mark = "[green]better[/]" if d["better"] else "[red]worse[/]"
            con.print(f"  {key}: {_fmt_metric(d['was'])} -> {_fmt_metric(d['now'])}  {mark}")
        for ch in diff["changed_cases"]:
            con.print(f"  case {ch['id']}: {ch['was']} -> {ch['now']}")
    con.print(f"[dim]report:[/] {out_dir / 'report.json'}", soft_wrap=True)
    _exit(EXIT_EVAL_FAILED if failed else EXIT_OK)


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #


def _print_ingest(reports: list[dict[str, Any]], out_dir: Path) -> None:
    table = Table(box=None, pad_edge=False)
    for col in ("document", "pages", "paragraphs", "chars"):
        table.add_column(col, overflow="fold")
    for rep in reports:
        table.add_row(Path(rep["output"]).name, str(rep["pages"]), str(rep["paragraphs"]), str(rep["chars"]))
    err.print(table)
    for rep in reports:
        for warning in rep["warnings"]:
            err.print(f"[yellow]warning[/] {Path(rep['source']).name}: {escape(warning)}", soft_wrap=True)
    err.print(f"corpus: {out_dir}  ({len(reports)} document(s))", soft_wrap=True)


@app.command()
@_guard
def ingest(
    sources: list[Path] = typer.Argument(..., metavar="FILE_OR_DIR...", help="PDF, DOCX, HTML, Markdown or text files, or directories of them."),
    out: Path = typer.Option(..., "--out", "-o", help="Corpus directory to write the converted .md documents to."),
    force: bool = typer.Option(False, "--force", help="Overwrite documents that already exist in --out."),
    as_json: bool = typer.Option(False, "--json", help="Print the conversion report as JSON."),
) -> None:
    """Convert documents into a corpus that gates can check quotes against.

    Removes page headers and footers, joins wrapped lines so sentences stay whole, and warns about
    pages with no text layer (scans): their content is not in the corpus and cannot be quoted."""
    try:
        reports = ingest_mod.ingest(list(sources), out, force=force)
    except ingest_mod.IngestError as exc:
        raise CliError(str(exc)) from None
    if as_json:
        _json_out({"corpus": str(out), "documents": reports})
    else:
        _print_ingest(reports, out)
        err.print(f"[dim]next:[/] agent-forge run <workflow> --corpus-dir {shlex.quote(str(out))} ...", soft_wrap=True)
    if any(r["warnings"] for r in reports) and all(len(r["thin_pages"]) == r["pages"] for r in reports):
        _exit(EXIT_ERROR)  # nothing usable was extracted from any document


# --------------------------------------------------------------------------- #
# host mode: pending / answer
# --------------------------------------------------------------------------- #


@app.command()
@_guard
def pending(
    run_id: str = typer.Argument(..., metavar="RUN_ID", help="A run started with --host."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    as_json: bool = typer.Option(False, "--json", help="Print the full requests (messages and schema) as JSON."),
) -> None:
    """Host mode: list the model requests a run is waiting on."""
    store = _open_run(run_id, runs_root)
    reqs = host_mode.pending_requests(store)
    if as_json:
        _json_out({"run_id": run_id, "status": store.load_state().get("status"), "pending": reqs})
        return
    if not reqs:
        out.print(f"run {run_id} ({_status_text(store.load_state().get('status'))}) is not waiting on the host model")
        return
    for req in reqs:
        out.print(f"[bold]{req['request_id']}[/]  node {req['node_id']}  role {req['role']}  attempt {req['attempt']}")
        out.print(f"  request: {host_mode.request_path(store, req['request_id'])}", soft_wrap=True)
        if req.get("validation_error"):
            out.print(f"  [red]last answer rejected by the schema:[/] {escape(str(req['validation_error'])[:400])}")
    out.print(f"[dim]next:[/] agent-forge answer {run_id} <request_id> <answer.json>", soft_wrap=True)


@app.command()
@_guard
def handoff(
    run_id: str = typer.Argument(..., metavar="RUN_ID", help="A run waiting on the host model."),
    request_id: str = typer.Argument(None, metavar="[REQUEST_ID]", help="One request; omit for every pending request."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Host mode with a team: write each pending request as a self-contained work order for a separate agent.

    Give the work order file, and nothing else, to a fresh agent. It writes its reply to the file the
    work order names; submit that with `agent-forge answer ... --by <agent name>`."""
    store = _open_run(run_id, runs_root)
    ids = [request_id] if request_id else [r["request_id"] for r in host_mode.pending_requests(store)]
    rows = []
    for rid in ids:
        try:
            path = host_mode.write_handoff(store, rid)
        except ValueError as exc:
            raise CliError(str(exc)) from None
        rows.append({"request_id": rid, "node": host_mode.node_of(rid), "work_order": str(path),
                     "reply_file": str(path.with_name(f"{rid}.answer.json"))})
    if as_json:
        _json_out({"run_id": run_id, "handoffs": rows})
        return
    if not rows:
        out.print(f"run {run_id} is not waiting on the host model")
    for r in rows:
        out.print(f"[bold]{r['request_id']}[/]  node {r['node']}")
        out.print(f"  work order: {r['work_order']}", soft_wrap=True)
        out.print(f"  reply file: {r['reply_file']}", soft_wrap=True)


@app.command()
@_guard
def answer(
    run_id: str = typer.Argument(..., metavar="RUN_ID", help="A run waiting on the host model."),
    request_id: str = typer.Argument(..., metavar="REQUEST_ID", help="e.g. discover.a1.c1 (see `agent-forge pending`)."),
    answer_file: Path = typer.Argument(..., metavar="FILE", help="File holding the JSON answer ('-' reads stdin)."),
    by: str = typer.Option("", "--by", help="Who answered (recorded in the trace), e.g. claude-code."),
    no_resume: bool = typer.Option(False, "--no-resume", help="Only store the answer; do not continue the run."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    as_json: bool = typer.Option(False, "--json", help="Print the RunResult as JSON."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No live progress, just the summary."),
) -> None:
    """Host mode: submit the answer to one model request; continue the run when none is left.

    The answer is checked against the request's JSON schema and then judged by the same gates as
    any model output. A rejected answer comes back as the next request, with its defect list."""
    store = _open_run(run_id, runs_root)
    _STATE["run_id"] = run_id
    raw = sys.stdin.read() if str(answer_file) == "-" else answer_file.read_text(encoding="utf-8")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CliError(f"the answer is not valid JSON: {exc}") from None
    try:
        host_mode.submit_answer(store, request_id, value, answered_by=by)
    except ValueError as exc:
        raise CliError(str(exc)) from None
    left = host_mode.pending_requests(store)
    if left or no_resume:
        waiting = ", ".join(r["request_id"] for r in left) or "none"
        if as_json:
            _json_out({"run_id": run_id, "stored": request_id, "still_pending": [r["request_id"] for r in left]})
        else:
            out.print(f"stored the answer to {request_id}; still waiting on: {waiting}")
        _exit(EXIT_AWAITING_MODEL if left else EXIT_OK)
    state = store.load_state()
    contract = _load_contract_quiet(state.get("workflow_dir"))
    if not as_json:
        err.print(f"[bold]{state.get('workflow', '?')}[/]  all requests answered, continuing run {run_id}")
    result = _execute(
        lambda: engine.resume_run(run_id, runs_root=store.run_dir.parent, retry_blocked=False),
        store.trace_path, progress=not (as_json or quiet),
    )
    _finish(result, contract, as_json)


# --------------------------------------------------------------------------- #
# list / workflows
# --------------------------------------------------------------------------- #


@app.command("list")
@_guard
def list_(
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    limit: int = typer.Option(30, "--limit", "-n", help="Show at most this many runs (newest first)."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """List runs, most recently updated first."""
    root = _runs_root(runs_root)
    runs = engine.list_runs(root)[: max(limit, 0)]
    if as_json:
        _json_out(runs)
        return
    if not runs:
        out.print(f"no runs under {root}", soft_wrap=True)
        return
    table = Table(box=None, pad_edge=False, header_style="bold")
    table.add_column("run id", no_wrap=True, overflow="fold")  # never shorten: the id is what you paste next
    for col in ("workflow", "status", "cost usd", "updated"):
        table.add_column(col)
    for r in runs:
        cost = r.get("cost_usd")
        updated = str(r.get("updated_at") or "-")[:19].replace("T", " ")
        table.add_row(r["run_id"], str(r.get("workflow") or "-"), _status_text(r.get("status")),
                      f"{cost:.4f}" if isinstance(cost, (int, float)) else "-", updated)
    out.print(table)


def describe_pack(name: str, pack_dir: Path) -> dict[str, Any]:
    """Machine-readable description of one pack (used by `workflows` and by the MCP server)."""
    info: dict[str, Any] = {"name": name, "path": str(pack_dir)}
    try:
        contract = load_contract(pack_dir, strict=False)
        info.update(
            version=contract.version, description=contract.description.strip(),
            inputs={k: {"type": v.type, "required": v.required and v.default is None, "default": v.default,
                        "description": v.description} for k, v in contract.inputs.items()},
            required_outputs=[{"name": o.name, "path": o.path, "description": o.description}
                              for o in contract.required_outputs],
            definition_of_done=list(contract.definition_of_done),
            limits={"max_attempts": contract.max_attempts, "tool_budget": contract.tool_budget,
                    "cost_cap_usd": contract.cost_cap_usd, "timeout_s": contract.timeout_s},
            approval_required=contract.approval.required,
            gates={e.value: [g.name for g in gs] for e, gs in contract.gates.items()},
        )
        spec = load_workflow(pack_dir)
        info["nodes"] = [{"id": n.id, "kind": n.kind, "role": n.role, "depends_on": list(n.depends_on)}
                         for n in spec.nodes]
        info["final_node"] = spec.final_node or spec.nodes[-1].id
    except (ContractError, OSError) as exc:
        info["error"] = str(exc)
    return info


def _graph_text(nodes: list[dict[str, Any]]) -> str:
    parts = []
    for n in nodes:
        deps = n.get("depends_on") or []
        parts.append(f"{' + '.join(deps)} -> {n['id']}" if deps else n["id"])
    return ";  ".join(parts)


def _mermaid(spec: WorkflowSpec, statuses: dict[str, str] | None = None) -> str:
    async def _noop(_: dict[str, Any]) -> None:
        return None

    graph = Graph()
    for n in spec.nodes:
        graph.add(GraphNode(id=n.id, fn=_noop, depends_on=list(n.depends_on)))
    return graph.to_mermaid(statuses)


@app.command()
@_guard
def workflows(
    workflows_dir: list[Path] = typer.Option(None, "--workflows-dir", help="Extra directory to search; repeatable."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """List discovered workflow packs: description, inputs and node graph."""
    found = discover_workflows(list(workflows_dir or []))
    packs = [describe_pack(name, path) for name, path in sorted(found.items())]
    if as_json:
        _json_out(packs)
        return
    if not packs:
        out.print("no workflow packs found. Create one with `agent-forge init <name>`; packs are searched in "
                  "the installed package, ./workflows and $AGENT_FORGE_WORKFLOWS.", soft_wrap=True)
        return
    for p in packs:
        out.print(f"[bold]{p['name']}[/] v{p.get('version', '?')}   [dim]{p['path']}[/]", soft_wrap=True)
        if p.get("error"):
            out.print(f"  [red]invalid:[/] {escape(p['error'])}", soft_wrap=True)
            continue
        if p.get("description"):
            out.print(f"  {escape(' '.join(p['description'].split()))}", soft_wrap=True)
        for key, spec in (p.get("inputs") or {}).items():
            need = "required" if spec["required"] else f"default {spec['default']!r}"
            desc = f" - {spec['description']}" if spec["description"] else ""
            out.print(f"  input  {key}: {spec['type']} ({escape(need)}){escape(desc)}", soft_wrap=True)
        out.print(f"  graph  {escape(_graph_text(p.get('nodes') or []))}", soft_wrap=True)
        flags = [f"max_attempts {p['limits']['max_attempts']}", f"tool_budget {p['limits']['tool_budget']}",
                 f"cost cap ${p['limits']['cost_cap_usd']:g}"]
        if p.get("approval_required"):
            flags.append("human approval required")
        out.print(f"  limits {', '.join(flags)}", soft_wrap=True)


# --------------------------------------------------------------------------- #
# inspect / approve / verify-trace
# --------------------------------------------------------------------------- #


def run_snapshot(store: RunStore) -> dict[str, Any]:
    """Everything `inspect` shows, as plain data."""
    state = store.load_state()
    events = read_trace(store.trace_path)
    trace_ok, trace_msg = store.verify_trace()
    summary = state.get("node_summary") or {}
    nodes: dict[str, dict[str, Any]] = {}
    for nid in list(summary) + [n for n in state.get("nodes", {}) if n not in summary]:
        rec = (state.get("nodes") or {}).get(nid) or {}
        info = summary.get(nid) or {}
        nodes[nid] = {
            "status": info.get("status") or rec.get("loop_state") or rec.get("status") or "",
            "graph_status": info.get("graph_status") or rec.get("graph_status") or "",
            "reason": info.get("reason") or rec.get("reason") or "",
            "attempts": rec.get("attempts") if isinstance(rec.get("attempts"), list) else [],
            "attempt_count": len(rec["attempts"]) if isinstance(rec.get("attempts"), list) else info.get("attempts", 0),
            "defects": info.get("defects") or rec.get("defects") or [],
            "role": rec.get("role"), "escalated": rec.get("escalated"),
        }
    contract = _load_contract_quiet(state.get("workflow_dir"))
    package = store.run_dir / "approval_package.md"
    return {
        "run_id": store.run_id, "status": state.get("status"), "reason": state.get("reason", ""),
        "workflow": state.get("workflow"), "workflow_version": state.get("workflow_version"),
        "workflow_dir": state.get("workflow_dir"), "run_dir": str(store.run_dir),
        "created_at": state.get("created_at"), "finished_at": state.get("finished_at"),
        "updated_at": state.get("updated_at"), "inputs": state.get("inputs") or {},
        "budget": state.get("budget") or {}, "final_node": state.get("final_node"),
        "nodes": nodes, "decision": state.get("decision"),
        "approved_tools": state.get("approved_tools") or [],
        "artifacts": [{"name": n, "path": str(p), "exists": e}
                      for n, p, e in artifact_paths(contract, store.workspace)],
        "approval_package": str(package) if package.is_file() else None,
        "trace": {"ok": trace_ok, "message": trace_msg, **audit.summarize_trace(events).model_dump(mode="json")},
    }


@app.command()
@_guard
def inspect(
    run_id: str = typer.Argument(..., metavar="RUN_ID", help="Run to inspect."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    node: str = typer.Option(None, "--node", help="Show every attempt and defect of this node."),
    trace: bool = typer.Option(False, "--trace", help="Dump trace events (filtered by --node if given)."),
    mermaid: bool = typer.Option(False, "--mermaid", help="Print the node graph as Mermaid, coloured by status."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Show a run's state, per-node attempts and defects, and its trace summary."""
    store = _open_run(run_id, runs_root)
    snap = run_snapshot(store)
    if node and node not in snap["nodes"]:
        raise CliError(f"run {run_id} has no node {node!r}; nodes: {', '.join(snap['nodes']) or '(none)'}")
    events = read_trace(store.trace_path) if trace else []
    if node:
        events = [e for e in events if e.get("node_id") == node]
    if mermaid:
        spec = load_workflow(Path(snap["workflow_dir"]))
        statuses = {k: v["graph_status"] for k, v in snap["nodes"].items() if v["graph_status"]}
        text = _mermaid(spec, statuses)
        if not as_json:
            typer.echo(text)
            return
        snap["mermaid"] = text
    if as_json:
        if trace:
            snap["events"] = events
        _json_out(snap)
        return

    out.print(f"[bold]run[/] {snap['run_id']}   {_status_text(snap['status'])}")
    out.print(f"workflow: {snap['workflow']} v{snap['workflow_version']}   [dim]{snap['workflow_dir']}[/]",
              soft_wrap=True)
    out.print(f"created: {snap['created_at']}   finished: {snap['finished_at'] or '-'}")
    if snap["reason"]:
        out.print(f"reason: {escape(snap['reason'])}", soft_wrap=True)
    out.print(f"inputs: {escape(json.dumps(snap['inputs'], default=str))}", soft_wrap=True)
    out.print(_budget_line(snap["budget"]))
    if snap["decision"]:
        d = snap["decision"]
        out.print(f"decision: {d.get('decision')} by {escape(str(d.get('reviewer')))} at {d.get('timestamp')}"
                  + (f" - {escape(str(d.get('note')))}" if d.get("note") else ""), soft_wrap=True)
    out.print()
    table_nodes = {k: {**v, "attempts": v["attempt_count"]} for k, v in snap["nodes"].items()}
    out.print(_nodes_table(table_nodes))

    if node:
        _print_node_detail(node, snap["nodes"][node])
    t = snap["trace"]
    out.print()
    integrity = "[green]intact[/]" if t["ok"] else "[bold red]BROKEN[/]"
    out.print(f"trace: {t['events']} events, hash chain {integrity} ({escape(t['message'])})")
    out.print(f"  llm calls {t['llm_calls']} ({t['llm_failures']} failed)   tokens {t['total_tokens']}   "
              f"cost ${t['cost_usd']:.4f}   tool calls {t['tool_calls']} ({t['tool_failures']} failed)")
    verdicts = ", ".join(f"{k} {v}" for k, v in sorted(t["gate_verdicts"].items())) or "none"
    out.print(f"  gate verdicts: {verdicts}" + (f"   duration {t['duration_s']}s" if t.get("duration_s") else ""))
    not_allowed = [g for g in t["gates"] if g["decision"] != "allow"]
    for g in not_allowed:
        out.print(f"  [red]gate {g['gate']}[/] ({g['event']}, node {g['node_id'] or '-'}): final verdict "
                  f"{g['decision']} {escape(', '.join(g['defect_codes']))}", soft_wrap=True)
    for art in snap["artifacts"]:
        out.print(f"output {art['name']}: {art['path']}" + ("" if art["exists"] else "  [red](missing)[/]"),
                  soft_wrap=True)
    if snap["approval_package"]:
        out.print(f"approval package: {snap['approval_package']}", soft_wrap=True)
    if trace:
        out.print()
        for ev in events:
            rest = {k: v for k, v in ev.items() if k not in ("seq", "ts", "kind", "prev", "run_id")}
            out.print(f"{ev.get('seq'):>5} {ev.get('ts')} [bold]{ev.get('kind')}[/] "
                      f"{escape(json.dumps(rest, default=str))}", soft_wrap=True)


def _print_node_detail(node: str, info: dict[str, Any]) -> None:
    out.print()
    out.print(f"[bold]node {node}[/]  role {info.get('role') or '-'}"
              + ("  (escalated)" if info.get("escalated") else ""))
    for att in info.get("attempts") or []:
        kept = "kept" if att.get("kept") else "discarded"
        sha = f" checkpoint {str(att['checkpoint'])[:10]}" if att.get("checkpoint") else ""
        out.print(f"  attempt {att.get('attempt')}: {att.get('decision')} ({kept}){sha}"
                  f"  cost ${float(att.get('cost_usd') or 0):.4f}")
        if att.get("error"):
            out.print(f"    error: {escape(str(att['error']))}", soft_wrap=True)
        for d in att.get("defects") or []:
            _print_defect(d, indent="    ")
    if info.get("defects"):
        out.print("  [bold]unresolved defects[/]")
        for d in info["defects"]:
            _print_defect(d, indent="    ")


def _print_defect(d: dict[str, Any], indent: str = "") -> None:
    sev = d.get("severity", "error")
    colour = "red" if sev == "error" else "yellow"
    loc = f" @ {d['location']}" if d.get("location") else ""
    out.print(f"{indent}[{colour}]{d.get('code')}[/]{escape(loc)}: {escape(str(d.get('message', '')))}",
              soft_wrap=True)
    if d.get("remediation_action"):
        out.print(f"{indent}  fix: {escape(str(d['remediation_action']))}", soft_wrap=True)


@app.command()
@_guard
def approve(
    run_id: str = typer.Argument(..., metavar="RUN_ID", help="Run to decide on."),
    reviewer: str = typer.Option(..., "--reviewer", help="Who is making the decision (recorded in the audit trail)."),
    reject: bool = typer.Option(False, "--reject", help="Record a rejection instead of an approval."),
    note: str = typer.Option("", "--note", help="Free-text note stored with the decision."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    override: bool = typer.Option(
        False, "--override",
        help="Record the decision although the run is not AWAITING_APPROVAL but ACCEPTED, already has a "
             "decision, or its package/workspace changed. The override is stored with the decision."),
    as_json: bool = typer.Option(False, "--json", help="Print the decision record as JSON."),
) -> None:
    """Record the human decision on a run (approve, or --reject). Deliberately CLI-only.

    Only a run that is AWAITING_APPROVAL can be decided on, and only while the audit trace, the
    approval package and the workspace are exactly what the run produced. --override waives the
    waivable checks (deciding on an ACCEPTED run, replacing an earlier decision, an edited package,
    a changed workspace); what was waived is stored with the decision. Earlier decisions stay in
    decision.json's history."""
    store = _open_run(run_id, runs_root)
    if not reviewer.strip():
        raise CliError("--reviewer must not be empty")
    decision = "rejected" if reject else "approved"
    blockers = audit.decision_blockers(store, decision)
    hard = [b for b in blockers if not b["overridable"]]
    soft = [b for b in blockers if b["overridable"]]
    if hard or (soft and not override):
        lines = [f"refusing to record '{decision}' for run {run_id}:"]
        lines += [f"  - {b['message']}" + ("" if b["overridable"] else "  (cannot be overridden)") for b in hard + soft]
        if soft and not hard:
            lines.append("  re-run with --override to record the decision anyway (the override is logged)")
        raise CliError("\n".join(lines))
    waived = [b["code"] for b in soft]
    record = audit.record_decision(store, decision, reviewer.strip(), note, overrides=waived)
    if as_json:
        _json_out(record)
        return
    out.print(f"run {run_id}: {_status_text('REJECTED' if reject else 'APPROVED')} by {escape(reviewer.strip())}")
    for b in soft:
        out.print(f"[yellow]override:[/] {escape(b['message'])}", soft_wrap=True)
    out.print(f"decision record: {store.run_dir / 'decision.json'}", soft_wrap=True)


@app.command()
@_guard
def checkpoint(
    run_id: str = typer.Argument(..., metavar="RUN_ID", help="Run that is paused at a checkpoint."),
    reviewer: str = typer.Option(..., "--reviewer", help="Who is making the decision (recorded in the audit trail)."),
    node: str = typer.Option(None, "--node", help="Which checkpoint, when several are waiting."),
    reject: bool = typer.Option(False, "--reject", help="Reject: the run ends as REJECTED."),
    note: str = typer.Option("", "--note", help="Free-text note stored with the decision."),
    no_continue: bool = typer.Option(False, "--no-continue", help="Record the approval but do not continue the run now."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    as_json: bool = typer.Option(False, "--json", help="Print the result as JSON."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No progress output."),
) -> None:
    """Decide on a mid-run checkpoint (approve, or --reject). Deliberately CLI-only.

    A workflow node marked `checkpoint: true` stops the run once its output passed the gates: nothing
    that depends on it runs until a human approves that exact output. Approving continues the run;
    rejecting ends it. This is not the final sign-off: a contract with approval.required still ends
    in AWAITING_APPROVAL afterwards."""
    store = _open_run(run_id, runs_root)
    if not reviewer.strip():
        raise CliError("--reviewer must not be empty")
    decision = "rejected" if reject else "approved"
    target, problems = audit.checkpoint_blockers(store, node, decision)
    if problems or target is None:
        raise CliError(f"refusing to record '{decision}' at a checkpoint of run {run_id}:\n"
                       + "\n".join(f"  - {m}" for m in problems))
    entry = team.record_checkpoint(store, target, decision, reviewer.strip(), note)
    if reject:
        from agent_forge.runtime.memory import settle_run_memory

        settle_run_memory(store.run_dir, store.load_state(), "REJECTED", store.tracer)
        store.stamp()
        if as_json:
            _json_out({"run_id": run_id, "status": "REJECTED", "checkpoint": entry})
        else:
            out.print(f"run {run_id}: checkpoint {target} {_status_text('REJECTED')} by {escape(reviewer.strip())}")
        _exit(EXIT_FAILED)
    store.stamp()
    if no_continue:
        if as_json:
            _json_out({"run_id": run_id, "status": "AWAITING_CHECKPOINT", "checkpoint": entry})
        else:
            out.print(f"run {run_id}: checkpoint {target} approved by {escape(reviewer.strip())}; "
                      f"continue with: agent-forge resume {run_id}")
        return
    state = store.load_state()
    contract = _load_contract_quiet(state.get("workflow_dir"))
    if not as_json:
        err.print(f"[bold]{state.get('workflow', '?')}[/]  checkpoint {target} approved by "
                  f"{escape(reviewer.strip())}, continuing run {run_id}")
    result = _execute(
        lambda: engine.resume_run(run_id, runs_root=store.run_dir.parent, retry_blocked=False),
        store.trace_path, progress=not (as_json or quiet),
    )
    _finish(result, contract, as_json)


@app.command()
@_guard
def replay(
    run_id: str = typer.Argument(None, metavar="[RUN_ID]", help="A run made in host mode. Omit with --all."),
    every: bool = typer.Option(False, "--all", help="Replay every run under the runs root that has recorded answers."),
    workflow: Path = typer.Option(None, "--workflow", help="Replay against this pack directory instead of the one the run used."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    as_json: bool = typer.Option(False, "--json", help="Print the result as JSON."),
) -> None:
    """Feed a past run's recorded model answers to the workflow as it is now and compare the verdicts.

    Use it before and after changing a gate: "same" means today's gates decide the recorded answers as
    before, "stricter" / "looser" mean an answer that was accepted then is rejected now, or the reverse (the
    defect codes show whether that is a fix or a regression), "diverged" means the runs took
    different paths and cannot be compared. Replays are new
    runs under <runs-root>/_replays with memory off; the original run is not touched. Exit code 6 if
    any decision changed."""
    root = _runs_root(runs_root)
    if every == bool(run_id):
        raise CliError("give a RUN_ID or --all (not both)")
    if every:
        sources = [d for d in sorted(root.iterdir()) if not d.name.startswith("_") and learn.replayable(d)] if root.is_dir() else []
        if not sources:
            raise CliError(f"no run under {root} has recorded model answers (only host-mode runs do)")
    else:
        sources = [_open_run(run_id, runs_root).run_dir]
    results = []
    for src in sources:
        try:
            results.append(asyncio.run(learn.replay_run(src, root / "_replays", workflow=workflow)))
        except learn.LearnError as exc:
            if not every:
                raise CliError(str(exc)) from exc
            results.append({"source_run": src.name, "verdict": "error", "error": str(exc)})
    if as_json:
        _json_out({"replays": results})
    else:
        table = Table(box=None, pad_edge=False)
        for col in ("run", "then", "now", "verdict", "answers used", "detail"):
            table.add_column(col, overflow="fold")
        for r in results:
            if r["verdict"] == "error":
                table.add_row(r["source_run"], "-", "-", "error", "-", escape(r["error"]))
                continue
            detail = []
            for c in r["attempt_changes"]:
                detail.append(f"{c['node']} attempt {c['attempt']}: {c['then']} -> {c['now']}"
                              + (f" ({', '.join(c['codes_now'] or c['codes_then'])})" if c["codes_now"] or c["codes_then"] else ""))
            if r["diverged"] and not r["attempt_changes"]:
                detail.append(f"stopped at {r['diverged']['at']}: {r['diverged']['why']}")
            if r["new_defect_codes"]:
                detail.append("new: " + ", ".join(r["new_defect_codes"]))
            if r["gone_defect_codes"]:
                detail.append("gone: " + ", ".join(r["gone_defect_codes"]))
            if r["prompts_changed"]:
                detail.append(f"{len(r['prompts_changed'])} prompt(s) differ")
            table.add_row(r["source_run"], f"{r['original']['status']} (v{r['original']['workflow_version']})",
                          f"{r['replay']['status']} (v{r['replay']['workflow_version']})", r["verdict"],
                          f"{r['answers_used']} of {r['answers_recorded']}", escape("; ".join(detail) or "-"))
        out.print(table)
        counts = Counter(r["verdict"] for r in results)
        out.print("  ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if any(r["verdict"] not in ("same", "diverged", "error") for r in results):
        _exit(EXIT_EVAL_FAILED)


@app.command("learn")
@_guard
def learn_cmd(
    workflow: str = typer.Option(None, "--workflow", help="Only runs of this workflow."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
    memory_root: Path = typer.Option(None, "--memory-root", help="Memory store (default: <runs-root>/_memory)."),
    out_file: Path = typer.Option(None, "--out", help="Also write the report as markdown to this file."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Report what past runs show: first-attempt pass rates, the defects behind repairs, review and memory effect.

    Read-only. It changes no pack, gate or prompt; it tells you where to look."""
    report = learn.learn_report(_runs_root(runs_root), workflow=workflow, memory_root=memory_root)
    text = learn.render_report(report)
    if out_file:
        out_file.write_text(text, encoding="utf-8")
    if as_json:
        _json_out(report)
    else:
        out.print(text, markup=False, highlight=False)


factory_app = typer.Typer(help="Run a queue of jobs unattended through gated workflows (a factory line).", no_args_is_help=True)
app.add_typer(factory_app, name="factory")

JOB_STYLE = {"passed": "green", "waiting": "yellow", "running": "cyan", "failed": "red", "skipped": "dim", "queued": "white"}


def _line(path: Path) -> factory_mod.Line:
    try:
        return factory_mod.Line(path)
    except factory_mod.FactoryError as exc:
        raise CliError(str(exc)) from exc


def _print_board(board: dict[str, Any]) -> None:
    table = Table(box=None, pad_edge=False)
    for col in ("job", "workflow", "state", "run status", "cost", "detail"):
        table.add_column(col, overflow="fold")
    for r in board["jobs"]:
        detail = f"waiting for {r['waiting_on']}" if r["state"] == "waiting" else (r["reason"] if r["state"] in ("failed", "skipped") else "")
        if r["after"] and r["state"] == "queued":
            detail = "after " + ", ".join(r["after"])
        table.add_row(r["id"], str(r["workflow"]), f"[{JOB_STYLE.get(r['state'], 'white')}]{r['state']}[/]", str(r["status"] or "-"),
                      f"${float(r['cost_usd'] or 0):.4f}", escape(detail[:120]))
    out.print(f"[bold]{escape(board['line'])}[/]  {board['root']}", soft_wrap=True)
    out.print(table)
    out.print("  ".join(f"{k} {v}" for k, v in sorted(board["counts"].items())) + f"   cost ${board['cost_usd']:.4f}")
    for name, c in (board.get("canary") or {}).items():
        out.print(f"canary {escape(name)}: {c['status']}" + (f" ({c.get('cases')} cases, {c.get('false_accepts')} false accepts)" if "cases" in c else f" - {c.get('note', '')}"))
    if board["stop"]:
        out.print(f"[red]LINE STOPPED[/]: {escape(board['stop']['reason'])}")
        out.print(f"next: agent-forge factory restart {board['root']} --reviewer <name>", soft_wrap=True)


@factory_app.command("init")
@_guard
def factory_init(
    path: Path = typer.Argument(..., help="Directory of the new line."),
    workflow: str = typer.Option(None, "--workflow", help="Default workflow for its jobs."),
    name: str = typer.Option(None, "--name", help="Name of the line (default: the directory name)."),
) -> None:
    """Create a factory line: a directory with line.yaml and an empty queue."""
    try:
        line = factory_mod.init_line(path, name=name, workflow=workflow)
    except factory_mod.FactoryError as exc:
        raise CliError(str(exc)) from exc
    out.print(f"created line {line.root}\nadd jobs with: agent-forge factory add {line.root} <job-id> -i key=value", soft_wrap=True)


@factory_app.command("add")
@_guard
def factory_add(
    path: Path = typer.Argument(..., help="The line directory."),
    job_id: str = typer.Argument(..., metavar="JOB_ID"),
    workflow: str = typer.Option(None, "--workflow", help="Workflow of this job (default: the line's)."),
    input_: list[str] = typer.Option(None, "--input", "-i", metavar="KEY=VALUE", help="Workflow input (repeatable)."),
    corpus_dir: Path = typer.Option(None, "--corpus-dir", help="Document folder for this job."),
    after: list[str] = typer.Option(None, "--after", help="Run only after this job passed (repeatable)."),
    note: str = typer.Option("", "--note"),
) -> None:
    """Put a job in the queue."""
    inputs: dict[str, Any] = {}
    for pair in input_ or []:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise CliError(f"--input needs KEY=VALUE, got {pair!r}")
        try:
            inputs[key.strip()] = json.loads(value)
        except ValueError:
            inputs[key.strip()] = value
    try:
        written = factory_mod.add_job(_line(path), job_id, workflow=workflow, inputs=inputs,
                                      corpus_dir=str(corpus_dir.resolve()) if corpus_dir else None, after=list(after or []), note=note)
    except factory_mod.FactoryError as exc:
        raise CliError(str(exc)) from exc
    out.print(f"queued {job_id}: {written}", soft_wrap=True)


@factory_app.command("run")
@_guard
def factory_run(
    path: Path = typer.Argument(..., help="The line directory."),
    max_jobs: int = typer.Option(None, "--max-jobs", help="Start at most this many jobs, then return."),
    host: bool = typer.Option(False, "--host", help="Host mode: jobs pause for the assistant's answers instead of calling an API."),
    separate_agents: bool = typer.Option(False, "--separate-agents", help="Host mode with a team: each node must be answered by a different named agent (see `agent-forge handoff`)."),
    manager: str = typer.Option("", "--manager", help="With --separate-agents: the name of the agent that hands work out; it may not answer for a role."),
    as_json: bool = typer.Option(False, "--json", help="Print the board as JSON."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No progress lines."),
) -> None:
    """Work through the queue. Stops by itself when a stop rule trips; never approves anything.

    Before the first job of a workflow, that pack's eval suite is run on the offline stand-in (the
    canary): if a known bad case is accepted, the line does not start. Exit code 0 when nothing
    failed and the line is not stopped, 2 when a job failed, 8 when the line stopped itself."""
    def show(event: dict[str, Any]) -> None:
        if quiet or as_json:
            return
        if event["kind"] == "job":
            err.print(f"  {event['job']}: {event['state']}" + (f" ({event.get('status')})" if event.get("status") else ""))
        elif event["kind"] == "canary":
            err.print(f"  canary {event['workflow']}: {event['status']}")
        elif event["kind"] == "stopped":
            err.print(f"  [red]line stopped[/]: {escape(event['reason'])}")

    try:
        board = asyncio.run(factory_mod.run_line(_line(path).root, max_jobs=max_jobs, host=host, on_event=show,
                                                 separate_agents=separate_agents or None, manager=manager or None))
    except factory_mod.FactoryError as exc:
        raise CliError(str(exc)) from exc
    if as_json:
        _json_out(board)
    else:
        _print_board(board)
        waiting = board["counts"].get("waiting", 0)
        if waiting:
            out.print(f"{waiting} job(s) wait for a person or the host model: agent-forge factory inbox {board['root']}", soft_wrap=True)
    if board["stop"]:
        _exit(EXIT_LINE_STOPPED)
    if board["counts"].get("failed"):
        _exit(EXIT_BLOCKED)


@factory_app.command("status")
@_guard
def factory_status(path: Path = typer.Argument(...), as_json: bool = typer.Option(False, "--json")) -> None:
    """The board: every job, its state and cost, and whether the line is stopped. Read-only."""
    board = _line(path).board()
    _json_out(board) if as_json else _print_board(board)


@factory_app.command("inbox")
@_guard
def factory_inbox(path: Path = typer.Argument(...), as_json: bool = typer.Option(False, "--json")) -> None:
    """What waits for a person (approvals, checkpoints, failures, a stopped line) or for the host model."""
    items = _line(path).inbox()
    if as_json:
        _json_out({"inbox": items})
        return
    if not items:
        out.print("nothing is waiting")
        return
    for item in items:
        out.print(f"[bold]{item['kind']}[/]" + (f"  {item['job']}" if item["job"] else "") + (f"  {escape(item['reason'][:160])}" if item["reason"] else ""),
                  soft_wrap=True)
        if item.get("approval_package"):
            out.print(f"  read: {item['approval_package']}", soft_wrap=True)
        out.print(f"  {item['command']}", soft_wrap=True, markup=False)


@factory_app.command("restart")
@_guard
def factory_restart(
    path: Path = typer.Argument(...),
    reviewer: str = typer.Option(..., "--reviewer", help="Who decided to restart the line."),
    note: str = typer.Option("", "--note", help="Why it is safe to continue."),
) -> None:
    """Clear a line stop. A human decision: the failures that caused the stop stay on record."""
    try:
        cleared = factory_mod.restart_line(_line(path), reviewer, note)
    except factory_mod.FactoryError as exc:
        raise CliError(str(exc)) from exc
    out.print(f"line restarted by {escape(cleared['restarted_by'])} (was stopped: {escape(cleared['reason'])})", soft_wrap=True)


@factory_app.command("retry")
@_guard
def factory_retry(
    path: Path = typer.Argument(...),
    job_id: str = typer.Argument(..., metavar="JOB_ID"),
    reviewer: str = typer.Option(..., "--reviewer", help="Who decided to retry the job."),
) -> None:
    """Put a failed or skipped job back in the queue. The line never retries by itself."""
    try:
        factory_mod.retry_job(_line(path), job_id, reviewer)
    except factory_mod.FactoryError as exc:
        raise CliError(str(exc)) from exc
    out.print(f"{job_id} is queued again; its earlier run was kept under runs/_{job_id}.try<n>", soft_wrap=True)


project_app = typer.Typer(help="Manage a project: an approved plan, carried out as gated tasks, with computed status.",
                          no_args_is_help=True)
app.add_typer(project_app, name="project")

MILESTONE_STYLE = {"signed_off": "green", "awaiting_signoff": "yellow", "in_progress": "cyan", "not_started": "dim"}


def _project_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (project_mod.ProjectError, factory_mod.FactoryError) as exc:
        raise CliError(str(exc)) from exc


def _print_project(view: dict[str, Any]) -> None:
    out.print(f"[bold]{escape(view['project'])}[/]  {escape(view['goal'])}", soft_wrap=True)
    out.print(f"plan: {view['plan_run'] or 'none approved'}   phase: [bold]{view['phase']}[/]   cost ${view['cost_usd']:.4f}")
    if view["stop"]:
        out.print(f"[red]LINE STOPPED[/]: {escape(view['stop']['reason'])}")
    table = Table(box=None, pad_edge=False)
    for col in ("requirement", "served by", "state", "text"):
        table.add_column(col, overflow="fold")
    for r in view["requirements"]:
        table.add_row(r["id"], ", ".join(r["tasks"]) or "-", r["state"], escape(r["text"][:110]))
    out.print(table)
    for m in view["milestones"]:
        out.print(f"[{MILESTONE_STYLE.get(m['state'], 'white')}]{m['id']} {escape(m['title'])}: {m['state'].replace('_', ' ')}[/]")
        for t in m["tasks"]:
            out.print(f"  {t['id']:<5} {t['kind']:<12} {t['state']:<22} {escape(t['title'][:70])}", soft_wrap=True)
    for c in view["changes"][-3:]:
        out.print(f"changed: {c['requirement']} by {escape(c['by'])} at {c['at'][:16]}", soft_wrap=True)
    waiting = [p for p in view.get("proposals") or [] if not p["decision"]]
    if waiting:
        out.print(f"{len(waiting)} R&D proposal(s) wait for the owner: agent-forge project proposals {view['root']}", soft_wrap=True, markup=False)
    out.print(f"next: {view['next']}", soft_wrap=True, markup=False)


@project_app.command("init")
@_guard
def project_init(
    path: Path = typer.Argument(..., help="Directory of the new project."),
    goal: str = typer.Option(..., "--goal", help="What the project must achieve."),
    requirement: list[str] = typer.Option(..., "--requirement", "-r", help="Something that must be true at the end (repeatable)."),
    constraint: list[str] = typer.Option(None, "--constraint", help="A limit the plan must respect (repeatable)."),
    repo: Path = typer.Option(None, "--repo", help="A code repository: allows tested code changes as tasks."),
    sources: Path = typer.Option(None, "--sources", help="A folder of source documents as text (see `agent-forge ingest`): allows cited briefs as tasks."),
    audience: str = typer.Option("", "--audience", help="Who the project's documents are written for."),
    reference: list[Path] = typer.Option(None, "--reference", help="A file of facts or research every document task is shown (repeatable). Not checked by the gates."),
    web_research: bool = typer.Option(False, "--web-research", help="The agents that answer can open web pages: allows research tasks (sourced findings, re-checked by a second agent)."),
    name: str = typer.Option(None, "--name"),
) -> None:
    """Create a project: its goal and the requirements everything will be traced to."""
    project = _project_call(project_mod.init_project, path, name=name, goal=goal, requirements=list(requirement),
                            constraints=list(constraint or []), repo=str(repo) if repo else None,
                            sources=str(sources) if sources else None, audience=audience,
                            references=[str(r) for r in reference or []], web_research=web_research)
    out.print(f"created project {project.root}\nnext: agent-forge project plan {project.root}", soft_wrap=True)


@project_app.command("plan")
@_guard
def project_plan(
    path: Path = typer.Argument(...),
    host: bool = typer.Option(False, "--host", help="Host mode: the assistant writes the plan instead of an API model."),
    separate_agents: bool = typer.Option(False, "--separate-agents", help="Host mode with a team: each node must be answered by a different named agent (see `agent-forge handoff`)."),
    manager: str = typer.Option("", "--manager", help="With --separate-agents: the name of the agent that hands work out; it may not answer for a role."),
    profile: str = typer.Option(None, "--profile", help="Model profile."),
) -> None:
    """Ask for a plan. It is checked by the plan gate and then waits for your approval; nothing runs before that."""
    project = _project_call(project_mod.Project, path)
    result = _project_call(lambda: asyncio.run(project_mod.make_plan(project.root, host=host, profile=profile,
                                                                    separate_agents=separate_agents or None, manager=manager or None)))
    out.print(f"plan run {result.run_id}: {_status_text(result.status)}" + (f"  {escape(result.reason[:200])}" if result.status not in ("AWAITING_APPROVAL", "AWAITING_MODEL") else ""))
    out.print(f"next: {project_mod.status(project.root)['next']}", soft_wrap=True, markup=False)
    _exit(STATUS_EXIT.get(result.status, EXIT_FAILED))


@project_app.command("run")
@_guard
def project_run(
    path: Path = typer.Argument(...),
    host: bool = typer.Option(False, "--host", help="Host mode: tasks pause for the assistant's answers."),
    separate_agents: bool = typer.Option(False, "--separate-agents", help="Host mode with a team: each node must be answered by a different named agent (see `agent-forge handoff`)."),
    manager: str = typer.Option("", "--manager", help="With --separate-agents: the name of the agent that hands work out; it may not answer for a role."),
    max_jobs: int = typer.Option(None, "--max-jobs", help="Start at most this many tasks, then return."),
    as_json: bool = typer.Option(False, "--json"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """Carry out the open milestone of the approved plan. Stops at approvals, at the milestone's end, and when the line stops itself.

    Exit code 0 when nothing failed, 2 when a task failed, 8 when the line stopped itself."""
    def show(event: dict[str, Any]) -> None:
        if quiet or as_json:
            return
        if event["kind"] == "job":
            err.print(f"  {event['job']}: {event['state']}" + (f" ({event.get('status')})" if event.get("status") else ""))
        elif event["kind"] == "stale":
            err.print(f"  out of date and queued again: {', '.join(event['reset']) or '-'}" + (f"; removed: {', '.join(event['removed'])}" if event["removed"] else ""))
        elif event["kind"] == "stopped":
            err.print(f"  [red]line stopped[/]: {escape(event['reason'])}")

    view = _project_call(lambda: asyncio.run(project_mod.run_project(path, host=host, max_jobs=max_jobs, on_event=show,
                                                                      separate_agents=separate_agents or None, manager=manager or None)))
    _json_out(view) if as_json else _print_project(view)
    if view["stop"]:
        _exit(EXIT_LINE_STOPPED)
    if any(t["state"] == "failed" for m in view["milestones"] for t in m["tasks"]):
        _exit(EXIT_BLOCKED)


@project_app.command("status")
@_guard
def project_status(
    path: Path = typer.Argument(...),
    out_file: Path = typer.Option(None, "--out", help="Also write the status report as markdown to this file."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Requirements, milestones and tasks with their states, all computed from run records. Read-only."""
    view = _project_call(project_mod.status, path)
    if out_file:
        out_file.write_text(project_mod.render_status(view), encoding="utf-8")
    _json_out(view) if as_json else _print_project(view)


@project_app.command("signoff")
@_guard
def project_signoff(
    path: Path = typer.Argument(...),
    milestone: str = typer.Argument(..., metavar="MILESTONE"),
    reviewer: str = typer.Option(..., "--reviewer", help="Who accepts the milestone."),
    note: str = typer.Option("", "--note"),
) -> None:
    """Accept a milestone so that the next one may start. A human decision; only possible when all its tasks are done."""
    entry = _project_call(project_mod.sign_off, path, milestone, reviewer, note)
    out.print(f"{milestone} signed off by {escape(entry['reviewer'])}, covering {', '.join(entry['covers'])}")
    out.print(f"next: {project_mod.status(path)['next']}", soft_wrap=True, markup=False)


@project_app.command("change")
@_guard
def project_change(
    path: Path = typer.Argument(...),
    requirement_id: str = typer.Argument(..., metavar="REQUIREMENT_ID"),
    text: str = typer.Option(..., "--text", help="The new text of the requirement."),
    reviewer: str = typer.Option(..., "--reviewer", help="Who decided the change."),
) -> None:
    """Change a requirement. The tasks that serve it, and what depends on them, are run again on the next `project run`."""
    change = _project_call(project_mod.change_requirement, path, requirement_id, text, reviewer)
    out.print(f"{requirement_id} changed by {escape(change['by'])}. Tasks serving it: {', '.join(change['affected_tasks']) or 'none in the approved plan'}")
    out.print("their finished work is out of date; sign-offs that covered it will be withdrawn on the next run", soft_wrap=True)


@project_app.command("proposals")
@_guard
def project_proposals(
    path: Path = typer.Argument(...),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """The ideas the team's R&D member proposed, each with the challenger's strongest objection and the owner's decision."""
    rows = _project_call(project_mod.proposals, path)
    if as_json:
        _json_out({"proposals": rows})
        return
    if not rows:
        out.print("no proposals yet (they come from accepted tasks of kind `ideas`)")
    for p in rows:
        d = p["decision"]
        state = f"{d['decision']} by {d['by']}" + (f" as {d['requirement']}" if d.get("requirement") else "") if d else "waiting for the owner"
        out.print(f"[bold]{p['key']}[/]  {escape(str(p.get('title')))}  [{p.get('cost')}; challenger: {p.get('challenger_verdict')}]  {escape(state)}", soft_wrap=True)
        out.print(f"  {escape(str(p.get('idea')))}", soft_wrap=True)
        out.print(f"  against: {escape(str(p.get('strongest_objection')))}", soft_wrap=True)
    if any(not p["decision"] for p in rows):
        out.print(f"decide: agent-forge project adopt|decline {path} <proposal> --reviewer <name>", soft_wrap=True, markup=False)


@project_app.command("adopt")
@_guard
def project_adopt(
    path: Path = typer.Argument(...),
    proposal: str = typer.Argument(..., metavar="PROPOSAL", help="e.g. T6/I2 (see `project proposals`)."),
    reviewer: str = typer.Option(..., "--reviewer", help="The owner who adopts it."),
    note: str = typer.Option("", "--note"),
) -> None:
    """Adopt an R&D proposal: it becomes a new requirement. The plan must then be extended and approved again."""
    got = _project_call(project_mod.decide_proposal, path, proposal, "adopted", reviewer, note)
    out.print(f"{proposal} adopted by {escape(got['by'])} as requirement {got['requirement']}")
    out.print(f"next: agent-forge project plan {path}    (the approved plan does not cover {got['requirement']} yet)", soft_wrap=True, markup=False)


@project_app.command("decline")
@_guard
def project_decline(
    path: Path = typer.Argument(...),
    proposal: str = typer.Argument(..., metavar="PROPOSAL"),
    reviewer: str = typer.Option(..., "--reviewer", help="The owner who declines it."),
    note: str = typer.Option("", "--note", help="Why (kept on record)."),
) -> None:
    """Decline an R&D proposal. It stays on record with the reason."""
    got = _project_call(project_mod.decide_proposal, path, proposal, "declined", reviewer, note)
    out.print(f"{proposal} declined by {escape(got['by'])}")


@app.command("verify-trace")
@_guard
def verify_trace_cmd(
    run_id: str = typer.Argument(..., metavar="RUN_ID", help="Run whose trace.jsonl to verify."),
    runs_root: Path = typer.Option(None, "--runs-root", help="Where run directories live."),
) -> None:
    """Re-check a run's trace: the hash chain (edited, removed or reordered events) and, against the
    anchor in state.json, a cut-off tail. Exits 1 on any failure."""
    store = _open_run(run_id, runs_root)
    ok, message = store.verify_trace()
    if ok:
        out.print(f"[green]ok[/] {run_id}: {message}")
        return
    err.print(f"[bold red]FAILED[/] {run_id}: {escape(message)}")
    _exit(EXIT_ERROR)


# --------------------------------------------------------------------------- #
# validate
# --------------------------------------------------------------------------- #


def validate_pack(
    workflow: str | Path, *, models_path: Path | None = None, policy_path: Path | None = None,
    profile: str | None = None,
) -> tuple[list[str], list[str], Path | None]:
    """Statically check a pack. Returns (errors, warnings, pack_dir). Never runs a worker or a model."""
    errors: list[str] = []
    warnings: list[str] = []
    try:
        pack = engine.resolve_workflow_dir(workflow)
    except engine.EngineError as exc:
        return [str(exc)], [], None

    policy = contract = spec = cfg = None
    try:
        policy = load_policy(policy_path)
    except ContractError as exc:
        errors.append(f"policy: {exc}")
    try:
        contract = load_contract(pack, policy=policy)
    except ContractError as exc:
        errors.append(str(exc))
    try:
        spec = load_workflow(pack)
    except ContractError as exc:
        errors.append(str(exc))
    try:
        cfg = load_models_config(models_path)
        active = cfg.active_profile_name(profile)
    except ModelsConfigError as exc:
        errors.append(f"models: {exc}")
        cfg = None

    if contract is not None:
        for event, gates in contract.gates.items():
            for g in gates:
                where = f"contract.yaml gates.{event.value}.{g.name}"
                if g.type == "builtin":
                    name = g.target or g.name
                    if name not in BUILTIN_GATES:
                        errors.append(f"{where}: unknown builtin gate '{name}' (see `agent-forge gates`)")
                elif g.type == "python":
                    try:
                        resolve_callable(g.target, pack)
                    except ContractError as exc:
                        errors.append(f"{where}: {exc}")
                elif g.type == "command":
                    try:
                        program = shlex.split(g.target)[0]
                    except (ValueError, IndexError):
                        program = ""
                    if program and not (shutil.which(program) or (pack / program).exists()):
                        warnings.append(f"{where}: command '{program}' is not on PATH (the gate would fail closed)")
        for o in contract.required_outputs:
            if o.json_schema and not (pack / o.json_schema).is_file():
                errors.append(f"contract.yaml required_outputs.{o.name}: json_schema file '{o.json_schema}' not found")
        for tool in contract.allowed_tools:
            if tool not in BUILTIN_TOOL_NAMES:
                warnings.append(f"contract.yaml allowed_tools: '{tool}' is not a built-in tool "
                                "(fine if you register it yourself)")
        if not contract.gates.get(HookEvent.PRE_STOP):
            msg = "contract.yaml: no PreStop gates - nothing deterministic decides when the work is done"
            (warnings if contract.allow_ungated_nodes else errors).append(
                msg + ("" if contract.allow_ungated_nodes else
                       "; the runtime denies every ungated node (add a gate, or set allow_ungated_nodes: true)"))
        if not contract.definition_of_done:
            warnings.append("contract.yaml: definition_of_done is empty (it is shown to reviewers and MCP clients)")

    if spec is not None:
        if contract is not None and spec.name != contract.name:
            warnings.append(f"workflow.yaml name '{spec.name}' differs from contract.yaml name '{contract.name}'")
        for n in spec.nodes:
            try:
                fn = resolve_callable(n.worker, pack)
                if not asyncio.iscoroutinefunction(fn):
                    errors.append(f"workflow.yaml node '{n.id}': worker '{n.worker}' must be `async def`")
            except ContractError as exc:
                errors.append(f"workflow.yaml node '{n.id}': {exc}")
            if n.output_schema:
                try:
                    engine._resolve_model(n.output_schema, pack)  # same resolution the engine uses
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"workflow.yaml node '{n.id}': output_schema '{n.output_schema}': {exc}")
            if cfg is not None:
                resolved, _ = cfg.resolve_role(n.role, profile)
                if resolved != n.role:
                    warnings.append(f"workflow.yaml node '{n.id}': role '{n.role}' is not defined in profile "
                                    f"'{active}'; it falls back to '{resolved}'")
        unscoped = [n.id for n in spec.nodes if n.kind == "bounded" and not n.artifacts]
        if len(spec.nodes) > 1 and unscoped:
            warnings.append(
                f"workflow.yaml: bounded node(s) {', '.join(unscoped)} declare no `artifacts`; the engine then runs "
                "the workflow's bounded nodes one at a time (declare artifacts to get parallel fan-out)")
        if contract is not None:
            node_ids = [n.id for n in spec.nodes]

            def _hits(g: Any, node_id: str) -> bool:
                if g.matcher in (None, "", "*"):
                    return True
                try:
                    return re.search(g.matcher, node_id) is not None
                except re.error:
                    return True  # an invalid matcher fails closed at run time and is reported by load_contract

            for event in (HookEvent.PRE_STOP, HookEvent.ON_ERROR):
                for g in contract.gates.get(event, []):
                    if not any(_hits(g, nid) for nid in node_ids):
                        errors.append(
                            f"contract.yaml gates.{event.value}.{g.name}: matcher {g.matcher!r} matches none of the "
                            f"workflow's nodes ({', '.join(node_ids)}); the gate would never run")
            prestop = contract.gates.get(HookEvent.PRE_STOP, [])
            for n in spec.nodes:
                matching = [g for g in prestop if _hits(g, n.id)]
                if not matching:
                    if prestop or contract.allow_ungated_nodes:
                        msg = (f"workflow.yaml node '{n.id}': no PreStop gate matches it - nothing deterministic "
                               "decides whether its work is done")
                        (warnings if contract.allow_ungated_nodes else errors).append(
                            msg + ("" if contract.allow_ungated_nodes else
                                   "; the runtime denies it (fix a matcher, add a gate, or set allow_ungated_nodes: true)"))
                elif n.kind == "bounded" and all(g.type == "builtin" for g in matching):
                    warnings.append(
                        f"workflow.yaml node '{n.id}': only built-in PreStop gates check it "
                        f"({', '.join(g.name for g in matching)}); nothing pack-specific judges its content")
            declared = {p for n in spec.nodes for p in n.artifacts.values()}
            for o in contract.required_outputs:
                if declared and o.path not in declared:
                    warnings.append(f"contract.yaml required output '{o.name}' ({o.path}) is not declared as an "
                                    "artifact of any node")

    mock = pack / "mock.py"
    if mock.is_file():
        try:
            resolve_callable("mock.py:responder", pack)
        except ContractError as exc:
            errors.append(f"mock.py: {exc}")
    elif cfg is not None:
        _, role_cfg = cfg.resolve_role("worker", profile)
        if str(role_cfg.model).startswith("mock/"):
            warnings.append("no mock.py: under the mock profile, model calls return schema stubs, which will "
                            "rarely satisfy real gates")
    return errors, warnings, pack


@app.command()
@_guard
def validate(
    workflow: str = typer.Argument(..., metavar="WORKFLOW", help="Workflow name or path to a pack."),
    models: Path = typer.Option(None, "--models", help="Path to models.yaml."),
    policy: Path = typer.Option(None, "--policy", help="Path to policy.yaml."),
    profile: str = typer.Option(None, "--profile", help="Model profile to check role routing against."),
    strict: bool = typer.Option(False, "--strict", help="Treat warnings as errors."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Statically check a pack: contract, workflow graph, every worker and gate target, model routing."""
    errors, warnings, pack = validate_pack(workflow, models_path=models, policy_path=policy, profile=profile)
    failed = bool(errors) or (strict and bool(warnings))
    if as_json:
        _json_out({"workflow": str(workflow), "path": str(pack) if pack else None, "ok": not failed,
                   "errors": errors, "warnings": warnings})
    else:
        if pack:
            out.print(f"[dim]{pack}[/]", soft_wrap=True)
        for e in errors:
            out.print(f"[bold red]error[/]   {escape(e)}", soft_wrap=True)
        for w in warnings:
            out.print(f"[yellow]warning[/] {escape(w)}", soft_wrap=True)
        if failed:
            out.print(f"[bold red]invalid[/]: {len(errors)} error(s), {len(warnings)} warning(s)")
        else:
            out.print("[green]valid[/]" + (f" ({len(warnings)} warning(s))" if warnings else ""))
    if failed:
        _exit(EXIT_ERROR)


# --------------------------------------------------------------------------- #
# models / gates / version
# --------------------------------------------------------------------------- #


def _mask_url(url: str | None) -> str | None:
    """Hide credentials embedded in a URL (https://user:secret@host -> https://***@host)."""
    if not url:
        return url
    return re.sub(r"(?<=://)[^/@\s]+@", "***@", url)


def _key_status(model: str, api_key_env: str | None) -> tuple[str, str]:
    """(variable name shown, 'set' | 'NOT SET' | 'n/a'). Never returns or prints a key value."""
    vendor = model.split("/", 1)[0] if "/" in model else ""
    if api_key_env:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
            # not a variable name: possibly a pasted key. Never echo it.
            return "(invalid: not a variable name; value hidden)", "INVALID"
        return api_key_env, "set" if os.environ.get(api_key_env) else "NOT SET"
    if vendor in ("mock", "ollama", "ollama_chat"):
        return "-", "n/a"
    default = VENDOR_KEY_ENV.get(vendor or "openai")
    if not default:
        return "(provider default)", "unknown"
    return f"{default} (provider default)", "set" if os.environ.get(default) else "NOT SET"


@app.command()
@_guard
def models(
    models_path: Path = typer.Option(None, "--models", help="Path to models.yaml."),
    profile: str = typer.Option(None, "--profile", help="Show this profile instead of the active one."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Show the active model profile and role routing. Key values are never printed."""
    cfg = load_models_config(models_path)
    active = cfg.active_profile_name(profile)
    rows = []
    for role in cfg.profiles[active].roles:
        _, rc = cfg.resolve_role(role, profile)
        var, status = _key_status(rc.model, rc.api_key_env)
        rows.append({"role": role, "model": rc.model, "temperature": rc.temperature, "max_tokens": rc.max_tokens,
                     "api_base": _mask_url(rc.api_base), "api_key_env": var, "api_key": status,
                     "fallbacks": [f if isinstance(f, str) else f.get("model", "?") for f in rc.fallbacks]})
    needs_litellm = any(not r["model"].startswith("mock/") for r in rows)
    has_litellm = importlib.util.find_spec("litellm") is not None
    if as_json:
        _json_out({"source": cfg.source_path, "active_profile": active, "roles": rows,
                   "profiles": {k: v.description for k, v in cfg.profiles.items()},
                   "litellm_installed": has_litellm})
        return
    out.print(f"models file: {cfg.source_path}", soft_wrap=True)
    out.print(f"active profile: [bold]{active}[/]  {escape(cfg.profiles[active].description)}")
    table = Table(box=None, pad_edge=False, header_style="bold")
    for col in ("role", "model", "temp", "max tokens", "api base", "key variable", "key", "fallbacks"):
        table.add_column(col, overflow="fold")
    for r in rows:
        colour = {"set": "green", "NOT SET": "red"}.get(r["api_key"], "dim")
        table.add_row(r["role"], r["model"], "-" if r["temperature"] is None else f"{r['temperature']:g}",
                      str(r["max_tokens"] or "-"), r["api_base"] or "-", r["api_key_env"],
                      f"[{colour}]{r['api_key']}[/]", ", ".join(r["fallbacks"]) or "-")
    out.print(table)
    if needs_litellm and not has_litellm:
        out.print('[yellow]warning:[/] this profile calls real models but litellm is not installed: '
                  'pip install "agent-forge\\[llm]"', soft_wrap=True)
    others = [f"{k}{' - ' + v.description if v.description else ''}" for k, v in cfg.profiles.items() if k != active]
    if others:
        out.print("[dim]other profiles (select with --profile or $AGENT_FORGE_PROFILE):[/]")
        for line in others:
            out.print(f"  {escape(line)}", soft_wrap=True)


@app.command()
@_guard
def gates(as_json: bool = typer.Option(False, "--json", help="Print JSON.")) -> None:
    """List the built-in deterministic gates."""
    rows = []
    for name in sorted(BUILTIN_GATES):
        doc = (BUILTIN_GATES[name].__doc__ or "").strip().splitlines()
        rows.append({"name": name, "summary": doc[0].strip() if doc else ""})
    if as_json:
        _json_out(rows)
        return
    table = Table(box=None, pad_edge=False, header_style="bold")
    table.add_column("gate")
    table.add_column("what it checks", overflow="fold")
    for r in rows:
        table.add_row(r["name"], escape(r["summary"]))
    out.print(table)
    out.print("[dim]use in contract.yaml:  gates: {PreStop: [{name: x, type: builtin, target: <gate>, config: {...}}]}[/]",
              soft_wrap=True)


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


@app.command()
@_guard
def version() -> None:
    """Print versions of agent-forge and its optional extras."""
    typer.echo(f"agent-forge {_pkg_version()}")
    typer.echo(f"python      {sys.version.split()[0]}")
    typer.echo(f"mcp         {_dist_version('mcp')}   (extra: agent-forge[mcp])")
    typer.echo(f"litellm     {_dist_version('litellm')}   (extra: agent-forge[llm])")


# --------------------------------------------------------------------------- #
# init: scaffold a minimal, valid, runnable pack
# --------------------------------------------------------------------------- #

_SCAFFOLD: dict[str, str] = {
    "contract.yaml": '''\
# The contract is the boundary every runtime layer enforces. Nothing here is a prompt.
name: __NAME__
version: 0.1.0
description: >
  Write a short markdown note about a topic. A starter pack: replace the worker and the
  gate with your own, keep the shape.

inputs:
  topic:
    type: string
    required: true
    description: What the note is about.
  audience:
    type: string
    required: false
    default: a busy engineer
    description: Who will read it.

required_outputs:
  - name: note
    path: note.md
    description: The finished note.

# "<kind>:<glob>"  kinds: tool | write | read | network
forbidden_actions:
  - "tool:fetch_url"
  - "network:*"
allowed_tools: [read_file, write_file, list_dir]

max_attempts: 3        # bounded repair loop: generate -> gates -> repair, at most 3 times
max_resumes: 3         # how often `agent-forge resume` may grant a failed node fresh attempts
tool_budget: 10        # tool calls per run (cumulative across resumes)
cost_cap_usd: 0.25
timeout_s: 120

gates:
  PreStop:             # run after every attempt; all must allow before the node is ACCEPTED
    - name: outputs_exist
      type: builtin
      target: required_outputs_exist
      config: {use_contract_outputs: true}
    - name: no_placeholders
      type: builtin
      target: no_placeholder_text
    - name: note_quality
      type: python
      target: evals/check.py:check
      config: {path: note.md, min_words: 40, required_headings: ["## Summary", "## Next steps"]}

definition_of_done:
  - note.md exists in the workspace and contains no placeholder text
  - the note has at least 40 words
  - the note has a "## Summary" and a "## Next steps" section

approval:
  required: false      # true = the run ends AWAITING_APPROVAL until `agent-forge approve`
''',
    "workflow.yaml": '''\
name: __NAME__
nodes:
  - id: write
    worker: workers/work.py:run
    kind: bounded            # bounded = repair loop + PreStop gates; script = one attempt, same gates, no repair
    role: worker             # model role from models.yaml
    artifacts: {note: note.md}
final_node: write
''',
    "workers/work.py": '''\
"""Worker for the `__NAME__` pack.

A worker is `async def run(ctx: WorkerContext) -> dict | pydantic.BaseModel`. It may call the
model (`ctx.llm`) and the sandboxed tools (`ctx.harness`), and nothing else. On a repair
attempt `ctx.defects` holds the gates' work orders and `ctx.previous_output` the last output.
"""
from __future__ import annotations

from typing import Any

from agent_forge.runtime.types import WorkerContext

NOTE_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "body_markdown": {"type": "string"}},
    "required": ["title", "body_markdown"],
    "additionalProperties": False,
}


async def run(ctx: WorkerContext) -> dict[str, Any]:
    inputs = ctx.inputs["inputs"]
    user = (
        f"TOPIC: {inputs['topic']}\\n"
        f"AUDIENCE: {inputs.get('audience') or 'a general reader'}\\n"
        "Write a short markdown note with a '## Summary' section and a '## Next steps' section."
    )
    if ctx.defects:  # the gates said no: fix exactly what they asked for
        orders = "\\n".join(f"- {d.code} at {d.location}: {d.message} -> {d.remediation_action}" for d in ctx.defects)
        user += f"\\n\\nDEFECTS TO FIX from the previous attempt:\\n{orders}"
    response = await ctx.llm.complete(
        ctx.role,
        [{"role": "system", "content": "You write concise, concrete notes. Reply with JSON only."},
         {"role": "user", "content": user}],
        json_schema=NOTE_SCHEMA,
        node_id=ctx.node_id,
    )
    note = response.parsed
    text = f"# {note['title'].strip()}\\n\\n{note['body_markdown'].strip()}\\n"
    written = await ctx.harness.call_tool(
        "write_file", {"path": "note.md", "content": text}, node_id=ctx.node_id, attempt=ctx.attempt
    )
    if not written.ok:
        raise RuntimeError(f"write_file failed: {written.error}")
    return {"title": note["title"].strip(), "artifact": "note.md", "words": len(text.split())}
''',
    "evals/check.py": '''\
"""Deterministic gate for the `__NAME__` pack: the definition of done, as code.

A python gate is `def check(ctx: HookContext, config: dict) -> GateVerdict | dict`.
It never calls a model. Each defect is a work order: a stable code, where, what, how to fix.
This file is immutable during a run (contract.immutable_paths covers evals/**).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_forge.runtime.types import Defect, GateVerdict, HookContext


def check(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    rel = config.get("path", "note.md")
    path = Path(ctx.workspace) / rel
    if not path.is_file():
        return GateVerdict.repair(reason="note missing", defects=[Defect(
            code="NOTE_MISSING", location=rel, message=f"{rel} was not written",
            remediation_action=f"Write the note to {rel} with the write_file tool.")])
    text = path.read_text(encoding="utf-8")
    defects: list[Defect] = []
    words, min_words = len(text.split()), int(config.get("min_words", 40))
    if words < min_words:
        defects.append(Defect(
            code="NOTE_TOO_SHORT", location=rel, message=f"the note has {words} words; at least {min_words} are required",
            remediation_action=f"Expand the note to at least {min_words} words of concrete content."))
    for heading in config.get("required_headings", []):
        if heading.lower() not in text.lower():
            defects.append(Defect(
                code="SECTION_MISSING", location=rel, message=f"the section '{heading}' is missing",
                remediation_action=f"Add a '{heading}' section."))
    if defects:
        return GateVerdict.repair(reason=f"{len(defects)} quality defect(s)", defects=defects)
    return GateVerdict.allow(reason="note meets the definition of done")
''',
    "mock.py": '''\
"""Offline stand-in model for the `__NAME__` pack.

When the active model profile routes to `mock/...` models (the default), the engine calls
`responder(model, messages, params)` instead of a real provider, so the pack runs with no API
key, no network and no cost. It is deterministic on purpose: the first draft is deliberately
too thin, so you can watch the gate reject it and the repair attempt fix it.
"""
from __future__ import annotations

import re
from typing import Any


def responder(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any]:
    prompt = "\\n".join(str(m.get("content", "")) for m in messages)
    match = re.search(r"^TOPIC: (.+)$", prompt, re.MULTILINE)
    topic = match.group(1).strip() if match else "the topic"
    if "DEFECTS TO FIX" not in prompt:
        return {"title": f"Note on {topic}", "body_markdown": f"{topic} matters."}
    return {
        "title": f"Note on {topic}",
        "body_markdown": (
            "## Summary\\n\\n"
            f"This note covers {topic}. It states what the subject is, why it matters to the reader, "
            "and which constraints apply, in plain language that can be checked against the sources.\\n\\n"
            "## Next steps\\n\\n"
            "- Confirm the scope with the owner of the work.\\n"
            "- Collect the evidence that supports each statement above.\\n"
            "- Review the note with one person who was not involved in writing it.\\n"
        ),
    }
''',
    "tests/test_pack.py": '''\
"""Regression test for the `__NAME__` pack: run it offline and assert what the gates decided.

    pytest __DIR__/__NAME__/tests -q
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from agent_forge.engine import run_workflow

PACK = Path(__file__).resolve().parents[1]


def test_repairs_then_accepts(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FORGE_PROFILE", "mock")
    result = asyncio.run(run_workflow(PACK, {"topic": "release checklists"}, runs_root=tmp_path / "runs"))
    assert result.status == "ACCEPTED", result.reason
    assert result.nodes["write"]["attempts"] == 2  # thin first draft rejected, repair accepted
    assert "## Next steps" in (result.run_dir / "workspace" / "note.md").read_text()
''',
    "README.md": '''\
# __NAME__

A minimal agent-forge workflow pack, scaffolded by `agent-forge init`.

| File | Role |
| --- | --- |
| `contract.yaml` | inputs, required outputs, forbidden actions, budgets, gates, definition of done |
| `workflow.yaml` | the node graph (one bounded node here) |
| `workers/work.py` | the only code that talks to the model |
| `evals/check.py` | the deterministic gate that decides whether the work is done |
| `mock.py` | offline stand-in model so the pack runs with no API key |
| `tests/test_pack.py` | regression test: runs the pack offline and asserts the verdict |

```bash
agent-forge validate __DIR__/__NAME__
agent-forge run __DIR__/__NAME__ --input topic="release checklists"
pytest __DIR__/__NAME__/tests -q
```

Offline, the first attempt is rejected by `note_quality` (`NOTE_TOO_SHORT`, `SECTION_MISSING`)
and the second is accepted: that is the bounded repair loop working. To use a real model, set
`AGENT_FORGE_PROFILE` (see `agent-forge models`) and export the provider's API key.
''',
}
_PACK_NAME_RE = re.compile(r"[a-z][a-z0-9_]*\Z")


def scaffold_pack(name: str, parent: Path, *, force: bool = False) -> Path:
    """Write a new pack to ``parent/name`` and return its path."""
    if not _PACK_NAME_RE.match(name):
        raise CliError(f"invalid pack name {name!r}: use lowercase letters, digits and underscores, "
                       "starting with a letter (it becomes the MCP tool name run_<name>)")
    target = Path(parent) / name
    if target.exists() and any(target.iterdir()) and not force:
        raise CliError(f"{target} already exists and is not empty (use --force to overwrite the scaffold files)")
    shown = shlex.quote(Path(parent).as_posix().rstrip("/") or ".")
    for rel, template in _SCAFFOLD.items():
        path = target / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(template.replace("__NAME__", name).replace("__DIR__", shown), encoding="utf-8")
    return target


@app.command()
@_guard
def init(
    name: str = typer.Argument(..., metavar="NAME", help="Pack name (lowercase, digits, underscores)."),
    dir_: Path = typer.Option(Path("workflows"), "--dir", help="Parent directory for the new pack."),
    force: bool = typer.Option(False, "--force", help="Overwrite scaffold files in an existing directory."),
) -> None:
    """Scaffold a minimal workflow pack that validates and runs offline out of the box."""
    target = scaffold_pack(name, dir_, force=force)
    out.print(f"created {target}", soft_wrap=True)
    for rel in _SCAFFOLD:
        out.print(f"  {rel}")
    out.print("next:")
    shown = shlex.quote(str(target))
    out.print(f"  agent-forge validate {shown}", soft_wrap=True)
    out.print(f'  agent-forge run {shown} --input topic="release checklists"', soft_wrap=True)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
