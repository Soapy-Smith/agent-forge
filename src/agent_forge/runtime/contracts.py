"""Layer 2 - contracts: the declarative boundary every other layer enforces.

Loads and validates ``contract.yaml`` / ``workflow.yaml`` / ``policy.yaml``, builds the
immutability manifest (sha256 of every file a worker must never modify), answers
"is this action forbidden?", discovers workflow packs and resolves ``file.py:func`` references.

Nothing here talks to a model. Every failure is a :class:`ContractError` whose message names
the file and the field, so a broken pack is rejected before a single token is spent.
"""
from __future__ import annotations

import difflib
import fnmatch
import hashlib
import importlib
import importlib.util
import os
import re
import sys
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent_forge.runtime.state import file_sha256
from agent_forge.runtime.types import Contract, Defect, NodeSpec, WorkflowSpec

__all__ = [
    "ACTION_KINDS",
    "ContractError",
    "Policy",
    "build_manifest",
    "discover_workflows",
    "effective_cost_cap",
    "is_action_forbidden",
    "load_contract",
    "load_policy",
    "load_workflow",
    "match_path_glob",
    "resolve_callable",
    "validate_inputs",
    "verify_manifest",
]

ACTION_KINDS = ("tool", "write", "read", "network")
CONTRACT_FILE = "contract.yaml"
WORKFLOW_FILE = "workflow.yaml"
POLICY_FILE = "policy.yaml"
_PACKAGE_DIR = Path(__file__).resolve().parent.parent  # .../agent_forge
PACKAGED_POLICY = _PACKAGE_DIR / "policy.default.yaml"
PACKAGED_WORKFLOWS = _PACKAGE_DIR / "workflows"
# Never part of a manifest: interpreter by-products that change without anyone editing a source file.
_MANIFEST_SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache"}
_MANIFEST_SKIP_SUFFIXES = {".pyc", ".pyo"}


class ContractError(ValueError):
    """A contract, workflow, policy, input set or callable reference is invalid."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ContractError(f"{path}: file not found")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ContractError(f"{path}: invalid YAML: {exc}") from exc
    except OSError as exc:
        raise ContractError(f"{path}: cannot read: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ContractError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def _validation_message(path: Path, exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        parts.append(f"field '{loc}': {err['msg']}")
    return f"{path}: " + "; ".join(parts)


def _check_unknown_keys(path: Path, data: dict[str, Any], model: type[BaseModel], where: str = "") -> None:
    known = set(model.model_fields)
    for key in data:
        key_s = str(key)
        if key_s in known or key_s.startswith(("x-", "x_")) or key_s == "metadata":
            continue
        hint = difflib.get_close_matches(key_s, sorted(known), n=1)
        suffix = f" (did you mean '{hint[0]}'?)" if hint else ""
        raise ContractError(
            f"{path}: unknown field '{where}{key_s}'{suffix}; "
            "prefix custom keys with 'x-' or put them under 'metadata'"
        )


def parse_action_pattern(pattern: str) -> tuple[str, str]:
    """Split ``<kind>:<glob>`` into (kind, glob). Raises ValueError on a malformed pattern."""
    if not isinstance(pattern, str) or ":" not in pattern:
        raise ValueError(f"'{pattern}' is not of the form <kind>:<glob>")
    kind, _, glob = pattern.partition(":")
    kind = kind.strip()
    if kind not in ACTION_KINDS:
        raise ValueError(f"'{pattern}' has unknown kind '{kind}' (expected one of {', '.join(ACTION_KINDS)})")
    if not glob:
        raise ValueError(f"'{pattern}' has an empty glob")
    return kind, glob


def _is_safe_relative(p: str) -> bool:
    pp = PurePosixPath(p.replace("\\", "/"))
    return bool(p) and not pp.is_absolute() and ".." not in pp.parts and not p.startswith("~")


@lru_cache(maxsize=512)
def _glob_regex(pattern: str, ignore_case: bool = False) -> re.Pattern[str]:
    """Translate a path glob to a regex. ``*``/``?`` never cross ``/``; ``**`` does."""
    i, n, out = 0, len(pattern), []
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern[i : i + 3] == "**/":
                out.append("(?:.*/)?")
                i += 3
                continue
            if pattern[i : i + 2] == "**":
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = pattern.find("]", i + 2)
            if j == -1:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("".join(out) + r"\Z", re.DOTALL | (re.IGNORECASE if ignore_case else 0))


def match_path_glob(rel_path: str, pattern: str, *, ignore_case: bool = False) -> bool:
    """True if the POSIX relative path matches the glob.

    ``**`` spans directories, ``*`` and ``?`` do not. A pattern that matches a *directory*
    covers everything below it (``evals`` and ``evals/`` both cover ``evals/a/b.py``).
    ``ignore_case`` is for deny-lists (``x.PY`` must not slip past ``*.py``).
    """
    rel = rel_path.replace("\\", "/").lstrip("/")
    while rel.startswith("./"):
        rel = rel[2:]
    pat = pattern.replace("\\", "/")
    while pat.startswith("./"):
        pat = pat[2:]
    if pat.endswith("/"):
        pat += "**"
    rx = _glob_regex(pat, ignore_case)
    if rx.match(rel):
        return True
    parts = rel.split("/")
    return any(rx.match("/".join(parts[:i])) for i in range(1, len(parts)))


# --------------------------------------------------------------------------- #
# policy.yaml
# --------------------------------------------------------------------------- #


class Policy(BaseModel):
    """Organisation-wide policy. It never loosens a contract; it only adds restrictions."""

    model_config = ConfigDict(extra="forbid")

    forbidden_actions: list[str] = Field(default_factory=list)  # "<kind>:<glob>", same grammar as contracts
    network_allowlist: list[str] = Field(default_factory=list)  # host globs; EMPTY = network disabled
    allow_private_network: bool = False  # permit loopback / RFC1918 / link-local targets (SSRF guard off)
    max_file_bytes: int = Field(default=1_048_576, gt=0)  # per write_file call and per read
    max_fetch_bytes: int = Field(default=1_000_000, gt=0)  # response-size cap for fetch_url
    fetch_timeout_s: float = Field(default=15.0, gt=0)
    tool_timeout_s: float = Field(default=60.0, gt=0)  # wall-clock limit for one tool execution
    max_cost_cap_usd: float = Field(default=5.0, ge=0)  # hard ceiling on any contract's cost_cap_usd
    require_approval_for: list[str] = Field(default_factory=list)  # tool-name globs held for a human
    redact_patterns: list[str] = Field(default_factory=list)  # regexes scrubbed from everything traced

    @field_validator("forbidden_actions")
    @classmethod
    def _check_actions(cls, v: list[str]) -> list[str]:
        for p in v:
            parse_action_pattern(p)
        return v

    @field_validator("redact_patterns")
    @classmethod
    def _check_regexes(cls, v: list[str]) -> list[str]:
        for p in v:
            try:
                re.compile(p)
            except re.error as exc:
                raise ValueError(f"invalid regex {p!r}: {exc}") from exc
        return v

    def redact(self, obj: Any) -> Any:
        """Return a copy of a JSON-able object with every ``redact_patterns`` match replaced."""
        if not self.redact_patterns:
            return obj
        return _redact(obj, _compiled(tuple(self.redact_patterns)))


@lru_cache(maxsize=32)
def _compiled(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in patterns)


def _redact(obj: Any, patterns: tuple[re.Pattern[str], ...]) -> Any:
    if isinstance(obj, str):
        for rx in patterns:
            obj = rx.sub("[REDACTED]", obj)
        return obj
    if isinstance(obj, dict):
        return {(_redact(k, patterns) if isinstance(k, str) else k): _redact(v, patterns) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_redact(v, patterns) for v in obj]
    return obj


def load_policy(path: Path | None = None) -> Policy:
    """Load the policy. Search order: explicit path, ``$AGENT_FORGE_POLICY``, ``./policy.yaml``, packaged default.

    An explicit path or env var that does not exist is an error (a missing policy must never
    silently become a weaker one). With no file anywhere, the model defaults apply.
    """
    candidate: Path | None = None
    if path is not None:
        candidate = Path(path)
        if not candidate.is_file():
            raise ContractError(f"{candidate}: policy file not found")
    elif os.environ.get("AGENT_FORGE_POLICY"):
        candidate = Path(os.environ["AGENT_FORGE_POLICY"])
        if not candidate.is_file():
            raise ContractError(f"{candidate}: policy file from $AGENT_FORGE_POLICY not found")
    elif (Path.cwd() / POLICY_FILE).is_file():
        candidate = Path.cwd() / POLICY_FILE
    elif PACKAGED_POLICY.is_file():
        candidate = PACKAGED_POLICY
    if candidate is None:
        return Policy()
    data = _read_yaml(candidate)
    try:
        return Policy.model_validate(data)
    except ValidationError as exc:
        raise ContractError(_validation_message(candidate, exc)) from exc


def effective_cost_cap(contract: Contract, policy: Policy) -> float:
    """The cost cap a run may actually spend: the contract's cap, never above the policy ceiling."""
    return min(float(contract.cost_cap_usd), float(policy.max_cost_cap_usd))


# --------------------------------------------------------------------------- #
# contract.yaml
# --------------------------------------------------------------------------- #


def _contract_path(workflow_dir: Path, filename: str) -> Path:
    p = Path(workflow_dir)
    return p if p.is_file() else p / filename


def load_contract(workflow_dir: Path, *, policy: Policy | None = None, strict: bool = True) -> Contract:
    """Load and validate ``<workflow_dir>/contract.yaml``.

    ``policy`` (optional): clamp ``cost_cap_usd`` to ``policy.max_cost_cap_usd``.
    ``strict``: reject unknown top-level keys (a typo such as ``forbiden_actions`` must not
    silently disable a boundary). Custom keys are allowed as ``x-*`` or under ``metadata``.
    """
    path = _contract_path(workflow_dir, CONTRACT_FILE)
    data = _read_yaml(path)
    if strict:
        _check_unknown_keys(path, data, Contract)
    try:
        contract = Contract.model_validate(data)
    except ValidationError as exc:
        raise ContractError(_validation_message(path, exc)) from exc

    def fail(field: str, msg: str) -> None:
        raise ContractError(f"{path}: field '{field}': {msg}")

    if not contract.name.strip():
        fail("name", "must not be empty")
    if contract.max_attempts < 1:
        fail("max_attempts", f"must be >= 1, got {contract.max_attempts}")
    if contract.tool_budget < 0:
        fail("tool_budget", f"must be >= 0, got {contract.tool_budget}")
    if contract.cost_cap_usd < 0:
        fail("cost_cap_usd", f"must be >= 0, got {contract.cost_cap_usd}")
    if contract.timeout_s <= 0:
        fail("timeout_s", f"must be > 0, got {contract.timeout_s}")
    if contract.max_resumes < 0:
        fail("max_resumes", f"must be >= 0, got {contract.max_resumes}")
    for i, pattern in enumerate(contract.forbidden_actions):
        try:
            parse_action_pattern(pattern)
        except ValueError as exc:
            fail(f"forbidden_actions.{i}", str(exc))
    seen: set[str] = set()
    for i, out in enumerate(contract.required_outputs):
        if out.name in seen:
            fail(f"required_outputs.{i}.name", f"duplicate output name '{out.name}'")
        seen.add(out.name)
        if not _is_safe_relative(out.path):
            fail(f"required_outputs.{i}.path", f"'{out.path}' must be a relative path inside the workspace")
        if out.json_schema is not None and not _is_safe_relative(out.json_schema):
            fail(f"required_outputs.{i}.json_schema", f"'{out.json_schema}' must be relative to the workflow dir")
    for i, glob in enumerate(contract.immutable_paths):
        if not _is_safe_relative(glob):
            fail(f"immutable_paths.{i}", f"'{glob}' must be a relative glob inside the workflow dir")
    for name, spec in contract.inputs.items():
        if spec.default is not None and not _type_ok(spec.default, spec.type):
            fail(f"inputs.{name}.default", f"default {spec.default!r} is not of type {spec.type}")
    for event, specs in contract.gates.items():
        names: set[str] = set()
        for i, g in enumerate(specs):
            loc = f"gates.{event.value}.{i}"
            if g.name in names:
                fail(f"{loc}.name", f"duplicate gate name '{g.name}' for event {event.value}")
            names.add(g.name)
            if g.type in ("python", "command") and not g.target.strip():
                fail(f"{loc}.target", f"gate '{g.name}' of type {g.type} needs a target")
            if g.type == "python" and ":" not in g.target:
                fail(f"{loc}.target", f"'{g.target}' must be 'file.py:function' or 'package.module:function'")
            if g.timeout_s <= 0:
                fail(f"{loc}.timeout_s", f"must be > 0, got {g.timeout_s}")
            if g.matcher:
                try:
                    re.compile(g.matcher)
                except re.error as exc:
                    fail(f"{loc}.matcher", f"invalid regex {g.matcher!r}: {exc}")
    if policy is not None:
        contract.cost_cap_usd = effective_cost_cap(contract, policy)
    return contract


# --------------------------------------------------------------------------- #
# workflow.yaml
# --------------------------------------------------------------------------- #


def load_workflow(workflow_dir: Path) -> WorkflowSpec:
    """Load ``<workflow_dir>/workflow.yaml``; validate unique ids, known deps, no cycles, final_node."""
    path = _contract_path(workflow_dir, WORKFLOW_FILE)
    data = _read_yaml(path)
    # A typo such as `depend_on` or `artifact` must not silently drop a dependency or a scope.
    _check_unknown_keys(path, data, WorkflowSpec)
    for i, raw_node in enumerate(data.get("nodes") or []):
        if isinstance(raw_node, dict):
            _check_unknown_keys(path, raw_node, NodeSpec, where=f"nodes.{i}.")
    try:
        wf = WorkflowSpec.model_validate(data)
    except ValidationError as exc:
        raise ContractError(_validation_message(path, exc)) from exc
    if not wf.nodes:
        raise ContractError(f"{path}: field 'nodes': a workflow needs at least one node")
    ids: dict[str, int] = {}
    for i, node in enumerate(wf.nodes):
        if not node.id.strip():
            raise ContractError(f"{path}: field 'nodes.{i}.id': must not be empty")
        if node.id in ids:
            raise ContractError(
                f"{path}: field 'nodes.{i}.id': duplicate node id '{node.id}' (first used at nodes.{ids[node.id]})"
            )
        ids[node.id] = i
        if ":" not in node.worker:
            raise ContractError(
                f"{path}: field 'nodes.{i}.worker': '{node.worker}' must be 'file.py:function' or 'pkg.module:function'"
            )
        if node.max_attempts is not None and node.max_attempts < 1:
            raise ContractError(f"{path}: field 'nodes.{i}.max_attempts': must be >= 1, got {node.max_attempts}")
        for name, art in node.artifacts.items():
            if not _is_safe_relative(art):
                raise ContractError(
                    f"{path}: field 'nodes.{i}.artifacts.{name}': '{art}' must be a relative path inside the workspace"
                )
    for i, node in enumerate(wf.nodes):
        for dep in node.depends_on:
            if dep == node.id:
                raise ContractError(f"{path}: field 'nodes.{i}.depends_on': node '{node.id}' depends on itself")
            if dep not in ids:
                raise ContractError(
                    f"{path}: field 'nodes.{i}.depends_on': node '{node.id}' depends on unknown node '{dep}'"
                )
    final = wf.final_node or wf.nodes[-1].id
    by_id = {n.id: n for n in wf.nodes}
    for i, node in enumerate(wf.nodes):
        where = f"{path}: field 'nodes.{i}"
        if node.max_review_rounds < 0:
            raise ContractError(f"{where}.max_review_rounds': must be >= 0, got {node.max_review_rounds}")
        if node.kind != "review":
            if node.reviews:
                raise ContractError(f"{where}.reviews': only a node with kind 'review' may list nodes to review")
        else:
            if not node.reviews:
                raise ContractError(f"{where}.reviews': a review node must name the node(s) it reviews")
            for target in node.reviews:
                if target not in by_id or target == node.id:
                    raise ContractError(f"{where}.reviews': '{target}' is not another node of this workflow")
                if by_id[target].kind != "bounded":
                    raise ContractError(
                        f"{where}.reviews': '{target}' is a {by_id[target].kind} node; only bounded nodes can be "
                        "reviewed, because a finding sends the work back into that node's repair loop")
                if by_id[target].role == node.role:
                    raise ContractError(
                        f"{where}.role': reviewer '{node.id}' has the same model role ('{node.role}') as '{target}', "
                        "the node it reviews. A reviewer must run under a different role than the author.")
            if sorted(set(node.depends_on)) != sorted(set(node.reviews)):
                raise ContractError(
                    f"{where}.depends_on': a review node sees only what it reviews, so depends_on must list exactly "
                    f"the reviewed nodes ({', '.join(node.reviews)})")
            if node.input_keys is None:
                node.input_keys = []  # clean context: no run input reaches a reviewer unless it is declared
        if node.checkpoint and node.id == final:
            raise ContractError(
                f"{where}.checkpoint': '{node.id}' is the final node; to require sign-off on the finished run set "
                "approval.required in contract.yaml instead")
    cycle = _find_cycle({n.id: list(n.depends_on) for n in wf.nodes})
    if cycle:
        raise ContractError(f"{path}: field 'nodes': dependency cycle: {' -> '.join(cycle)}")
    if wf.final_node is not None and wf.final_node not in ids:
        raise ContractError(f"{path}: field 'final_node': unknown node '{wf.final_node}'")
    return wf


def _find_cycle(deps: dict[str, list[str]]) -> list[str] | None:
    WHITE, GREY, BLACK = 0, 1, 2
    colour = dict.fromkeys(deps, WHITE)
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        colour[n] = GREY
        stack.append(n)
        for d in deps.get(n, []):
            if colour.get(d) == GREY:
                return stack[stack.index(d) :] + [d]
            if colour.get(d) == WHITE:
                found = visit(d)
                if found:
                    return found
        stack.pop()
        colour[n] = BLACK
        return None

    for node in deps:
        if colour[node] == WHITE:
            found = visit(node)
            if found:
                return found
    return None


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #


def _type_ok(value: Any, type_name: str) -> bool:
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "array":
        return isinstance(value, (list, tuple))
    if type_name == "object":
        return isinstance(value, dict)
    return False


def validate_inputs(contract: Contract, inputs: dict[str, Any]) -> dict[str, Any]:
    """Return inputs with defaults applied. Raises ContractError listing every problem at once.

    Rules: unknown inputs are rejected; a required input with no default must be supplied
    (``None`` counts as missing); values are type-checked (bool is not an integer; an integer is
    a valid number); optional inputs that are absent appear in the result with their default.
    """
    if not isinstance(inputs, dict):
        raise ContractError(f"contract '{contract.name}': inputs must be a mapping, got {type(inputs).__name__}")
    problems: list[str] = []
    for key in inputs:
        if key not in contract.inputs:
            hint = difflib.get_close_matches(str(key), list(contract.inputs), n=1)
            problems.append(f"input '{key}': not declared in the contract" + (f" (did you mean '{hint[0]}'?)" if hint else ""))
    result: dict[str, Any] = {}
    for name, spec in contract.inputs.items():
        value = inputs.get(name)
        if value is None:
            if spec.default is not None:
                value = spec.default
            elif spec.required:
                problems.append(f"input '{name}': required ({spec.type}) but missing")
                continue
            else:
                result[name] = None
                continue
        if not _type_ok(value, spec.type):
            problems.append(f"input '{name}': expected {spec.type}, got {type(value).__name__} ({value!r:.80})")
            continue
        result[name] = value
    if problems:
        raise ContractError(f"contract '{contract.name}': invalid inputs: " + "; ".join(problems))
    return result


# --------------------------------------------------------------------------- #
# immutability manifest
# --------------------------------------------------------------------------- #


def build_manifest(workflow_dir: Path, contract: Contract) -> dict[str, str]:
    """Map POSIX relpath -> sha256 for every file under ``workflow_dir`` matching ``contract.immutable_paths``.

    Interpreter by-products (``__pycache__``, ``*.pyc``) are skipped; symlinks are hashed by
    their target content, so re-pointing a link is detected as a modification.
    """
    root = Path(workflow_dir).resolve()
    manifest: dict[str, str] = {}
    if not root.is_dir() or not contract.immutable_paths:
        return manifest
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _MANIFEST_SKIP_DIRS)
        for fname in sorted(filenames):
            full = Path(dirpath) / fname
            if full.suffix in _MANIFEST_SKIP_SUFFIXES or not full.is_file():
                continue
            rel = full.relative_to(root).as_posix()
            if any(match_path_glob(rel, g) for g in contract.immutable_paths):
                manifest[rel] = file_sha256(full)
    return dict(sorted(manifest.items()))


def verify_manifest(workflow_dir: Path, manifest: dict[str, str]) -> list[Defect]:
    """Re-hash every manifest entry. Defect codes: ``IMMUTABLE_MODIFIED``, ``IMMUTABLE_DELETED``."""
    root = Path(workflow_dir).resolve()
    defects: list[Defect] = []
    for rel, expected in sorted(manifest.items()):
        full = root / rel
        if not full.is_file():
            defects.append(
                Defect(
                    code="IMMUTABLE_DELETED",
                    location=rel,
                    message=f"immutable file '{rel}' no longer exists",
                    remediation_action=f"Restore '{rel}' from version control; workers must never delete contract files.",
                )
            )
            continue
        try:
            actual = file_sha256(full)
        except OSError as exc:
            actual = f"unreadable: {exc}"
        if actual != expected:
            defects.append(
                Defect(
                    code="IMMUTABLE_MODIFIED",
                    location=rel,
                    message=f"immutable file '{rel}' changed (expected sha256 {expected[:12]}..., found {actual[:12]}...)",
                    remediation_action=f"Revert '{rel}' to its original content; fix the artifact, never the evaluator.",
                )
            )
    return defects


# --------------------------------------------------------------------------- #
# forbidden actions
# --------------------------------------------------------------------------- #


def is_action_forbidden(contract: Contract, policy: Policy, kind: str, target: str) -> str | None:
    """Return the first ``<kind>:<glob>`` pattern (contract first, then policy) that forbids the action.

    Matching is case-INSENSITIVE ``fnmatch`` on the whole target (a deny-list must not be
    bypassed by ``x.PY``), and ``*`` also crosses ``/``: ``write:../*`` forbids ``../../etc/x``
    and ``network:*`` forbids every host.
    Callers pass the target in each form they want checked (e.g. the raw argument and the
    normalised path). Malformed patterns are skipped here; they are rejected at load time.
    """
    for pattern in [*contract.forbidden_actions, *policy.forbidden_actions]:
        try:
            p_kind, glob = parse_action_pattern(pattern)
        except ValueError:
            continue
        if p_kind == kind and fnmatch.fnmatchcase(str(target).lower(), glob.lower()):
            return pattern
    return None


# --------------------------------------------------------------------------- #
# workflow discovery
# --------------------------------------------------------------------------- #


def _pack_name(pack_dir: Path) -> str:
    try:
        data = yaml.safe_load((pack_dir / CONTRACT_FILE).read_text(encoding="utf-8"))
        name = data.get("name") if isinstance(data, dict) else None
        if isinstance(name, str) and name.strip():
            return name.strip()
    except (OSError, yaml.YAMLError):
        pass
    return pack_dir.name


def discover_workflows(extra_dirs: list[Path] | None = None) -> dict[str, Path]:
    """Find workflow packs: name -> pack directory.

    Sources, later overriding earlier on a name clash: the packaged ``agent_forge/workflows/``,
    ``./workflows/``, each directory in ``$AGENT_FORGE_WORKFLOWS`` (``os.pathsep`` separated),
    then ``extra_dirs``. A source may hold packs (``<src>/*/contract.yaml``) or be a pack itself.
    The name is the contract's ``name`` (directory name if the YAML cannot be read).
    """
    sources: list[Path] = [PACKAGED_WORKFLOWS, Path.cwd() / "workflows"]
    env = os.environ.get("AGENT_FORGE_WORKFLOWS", "")
    sources += [Path(p) for p in env.split(os.pathsep) if p.strip()]
    sources += [Path(p) for p in (extra_dirs or [])]
    found: dict[str, Path] = {}
    for src in sources:
        if not src.is_dir():
            continue
        packs = [src] if (src / CONTRACT_FILE).is_file() else []
        packs += sorted(p.parent for p in src.glob(f"*/{CONTRACT_FILE}"))
        for pack in packs:
            found[_pack_name(pack)] = pack.resolve()
    return found


# --------------------------------------------------------------------------- #
# callable references
# --------------------------------------------------------------------------- #


def resolve_callable(ref: str, base_dir: Path) -> Callable[..., Any]:
    """Resolve ``"rel/file.py:func"`` (relative to ``base_dir``) or ``"pkg.mod:func"``.

    File references are loaded with ``importlib.util`` under a unique module name derived from
    the path, the file's content hash and a fingerprint of every ``*.py`` file of the pack, so
    two packs can both ship ``workers/run.py`` and - in a long-lived process such as the MCP
    server - an edit to the file or to a sibling it imports loads fresh code instead of a stale
    module while the manifest already pins the new hash. The file must stay inside ``base_dir``. While the module body
    executes, ``base_dir`` and the file's directory are on ``sys.path`` (top-level sibling
    imports work; imports deferred into function bodies do not). ``func`` may be dotted
    (``Class.method``).
    """
    if not isinstance(ref, str) or ":" not in ref:
        raise ContractError(f"callable reference '{ref}': expected 'file.py:function' or 'package.module:function'")
    mod_part, _, attr = ref.rpartition(":")
    mod_part, attr = mod_part.strip(), attr.strip()
    if not mod_part or not attr:
        raise ContractError(f"callable reference '{ref}': both a module/file and a function name are required")
    if mod_part.endswith(".py"):
        base = Path(base_dir).resolve()
        file_path = (base / mod_part).resolve()
        if not file_path.is_relative_to(base):
            raise ContractError(f"callable reference '{ref}': {file_path} is outside {base}")
        if not file_path.is_file():
            raise ContractError(f"callable reference '{ref}': file not found: {file_path}")
        module = _load_file_module(file_path, base, ref)
    else:
        try:
            module = importlib.import_module(mod_part)
        except Exception as exc:
            raise ContractError(f"callable reference '{ref}': cannot import '{mod_part}': {exc}") from exc
    obj: Any = module
    for name in attr.split("."):
        if not hasattr(obj, name):
            raise ContractError(f"callable reference '{ref}': '{mod_part}' has no attribute '{attr}'")
        obj = getattr(obj, name)
    if not callable(obj):
        raise ContractError(f"callable reference '{ref}': '{attr}' is not callable")
    return obj


_FINGERPRINT_SKIP_DIRS = _MANIFEST_SKIP_DIRS | {"corpus", "runs", "node_modules", ".venv", "venv"}


def _pack_fingerprint(base: Path) -> str:
    """Cheap (stat-only) fingerprint of the pack's python files: changes when any of them changes."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in _FINGERPRINT_SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith(".py"):
                full = os.path.join(dirpath, name)
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                h.update(f"{full}|{st.st_mtime_ns}|{st.st_size}\n".encode())
    return h.hexdigest()


_DYN_MODULES: dict[str, str] = {}  # file path -> module name currently loaded for it


def _load_file_module(file_path: Path, base: Path, ref: str) -> Any:
    try:
        content_hash = file_sha256(file_path)
    except OSError as exc:
        raise ContractError(f"callable reference '{ref}': cannot read {file_path}: {exc}") from exc
    digest = hashlib.sha256(f"{file_path}|{content_hash}|{_pack_fingerprint(base)}".encode()).hexdigest()[:16]
    safe_stem = re.sub(r"\W", "_", file_path.stem)
    mod_name = f"_agent_forge_dyn_{safe_stem}_{digest}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise ContractError(f"callable reference '{ref}': cannot load {file_path}")
    module = importlib.util.module_from_spec(spec)
    stale = _DYN_MODULES.get(str(file_path))
    if stale and stale != mod_name:
        sys.modules.pop(stale, None)  # an older version of this file: do not let it pile up
    _DYN_MODULES[str(file_path)] = mod_name
    sys.modules[mod_name] = module
    added = [p for p in (str(base), str(file_path.parent)) if p not in sys.path]
    sys.path[:0] = added
    try:
        # Compile the source ourselves instead of spec.loader.exec_module(): the import system's
        # bytecode cache is validated by mtime (seconds) + size only, so a quick same-size edit
        # would silently run the OLD code while the manifest already pins the new hash.
        code = compile(file_path.read_bytes(), str(file_path), "exec", dont_inherit=True)
        exec(code, module.__dict__)  # noqa: S102 - loading a pack's own code is the purpose here
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        raise ContractError(f"callable reference '{ref}': error importing {file_path}: {type(exc).__name__}: {exc}") from exc
    finally:
        for p in added:
            try:
                sys.path.remove(p)
            except ValueError:
                pass
    return module
