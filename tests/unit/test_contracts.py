from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from agent_forge.runtime import contracts as C
from agent_forge.runtime.contracts import (
    ContractError,
    Policy,
    build_manifest,
    discover_workflows,
    effective_cost_cap,
    is_action_forbidden,
    load_contract,
    load_policy,
    load_workflow,
    match_path_glob,
    resolve_callable,
    validate_inputs,
    verify_manifest,
)
from agent_forge.runtime.types import Contract, HookEvent, InputSpec

REPO = Path(__file__).resolve().parents[2]


def write_pack(root: Path, contract: dict | None = None, workflow: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if contract is not None:
        (root / "contract.yaml").write_text(yaml.safe_dump(contract), encoding="utf-8")
    if workflow is not None:
        (root / "workflow.yaml").write_text(yaml.safe_dump(workflow), encoding="utf-8")
    return root


GOOD = {
    "name": "demo",
    "version": "1.2.0",
    "inputs": {"question": {"type": "string"}, "depth": {"type": "integer", "required": False, "default": 2}},
    "required_outputs": [{"name": "brief", "path": "out/brief.md"}],
    "forbidden_actions": ["tool:shell", "write:../*", "network:*"],
    "cost_cap_usd": 2.0,
    "immutable_paths": ["contract.yaml", "workflow.yaml", "policy.yaml", "evals/**"],
    "gates": {
        "PreStop": [{"name": "outputs", "type": "builtin", "target": "required_outputs_exist"}],
        "PreToolUse": [{"name": "secrets", "target": "no_secrets", "matcher": "^write_file$"}],
    },
    "approval": {"required": True, "high_consequence_tools": ["publish"]},
}


# ---- contract loading ------------------------------------------------------ #


def test_load_contract_ok(tmp_path):
    c = load_contract(write_pack(tmp_path, GOOD))
    assert c.name == "demo" and c.version == "1.2.0"
    assert c.inputs["depth"].default == 2
    assert c.gates[HookEvent.PRE_STOP][0].target == "required_outputs_exist"
    assert c.approval.high_consequence_tools == ["publish"]
    # accepts a direct file path too
    assert load_contract(tmp_path / "contract.yaml").name == "demo"


def test_load_contract_missing_file(tmp_path):
    with pytest.raises(ContractError, match=r"contract\.yaml: file not found"):
        load_contract(tmp_path)


def test_load_contract_invalid_yaml(tmp_path):
    (tmp_path / "contract.yaml").write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(ContractError, match="invalid YAML"):
        load_contract(tmp_path)


def test_load_contract_not_a_mapping(tmp_path):
    (tmp_path / "contract.yaml").write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ContractError, match="top level must be a mapping"):
        load_contract(tmp_path)


@pytest.mark.parametrize(
    ("patch", "needle"),
    [
        ({"max_attempts": "many"}, "field 'max_attempts'"),
        ({"name": None}, "field 'name'"),
        ({"inputs": {"q": {"type": "uuid"}}}, "field 'inputs.q.type'"),
        ({"max_attempts": 0}, "field 'max_attempts': must be >= 1"),
        ({"forbidden_actions": ["shell"]}, "field 'forbidden_actions.0'"),
        ({"forbidden_actions": ["exec:rm"]}, "unknown kind 'exec'"),
        ({"required_outputs": [{"name": "a", "path": "../a.md"}]}, "field 'required_outputs.0.path'"),
        ({"required_outputs": [{"name": "a", "path": "a"}, {"name": "a", "path": "b"}]}, "duplicate output name"),
        ({"immutable_paths": ["/etc/passwd"]}, "field 'immutable_paths.0'"),
        ({"gates": {"PreStop": [{"name": "g", "matcher": "(["}]}}, "field 'gates.PreStop.0.matcher'"),
        ({"gates": {"PreStop": [{"name": "g", "type": "command"}]}}, "field 'gates.PreStop.0.target'"),
        ({"gates": {"PreStop": [{"name": "g", "type": "python", "target": "nofunc.py"}]}}, "file.py:function"),
        ({"gates": {"Nope": []}}, "gates"),
        ({"inputs": {"n": {"type": "integer", "default": "x"}}}, "field 'inputs.n.default'"),
    ],
)
def test_load_contract_validation_errors_name_file_and_field(tmp_path, patch, needle):
    write_pack(tmp_path, {**GOOD, **patch})
    with pytest.raises(ContractError) as exc:
        load_contract(tmp_path)
    assert "contract.yaml" in str(exc.value)
    assert needle in str(exc.value)


def test_load_contract_unknown_key_is_rejected_with_hint(tmp_path):
    write_pack(tmp_path, {**GOOD, "forbiden_actions": ["tool:*"]})
    with pytest.raises(ContractError, match=r"unknown field 'forbiden_actions' \(did you mean 'forbidden_actions'\?\)"):
        load_contract(tmp_path)
    assert load_contract(tmp_path, strict=False).name == "demo"
    write_pack(tmp_path, {**GOOD, "x-owner": "research", "metadata": {"a": 1}})
    assert load_contract(tmp_path).name == "demo"


def test_policy_cost_ceiling(tmp_path):
    write_pack(tmp_path, {**GOOD, "cost_cap_usd": 50.0})
    policy = Policy(max_cost_cap_usd=3.0)
    assert load_contract(tmp_path).cost_cap_usd == 50.0
    assert load_contract(tmp_path, policy=policy).cost_cap_usd == 3.0
    assert effective_cost_cap(Contract(name="a", cost_cap_usd=50.0), policy) == 3.0
    assert effective_cost_cap(Contract(name="a", cost_cap_usd=0.5), policy) == 0.5


# ---- workflow -------------------------------------------------------------- #


def node(id_: str, *deps: str, **kw) -> dict:
    return {"id": id_, "worker": f"workers/{id_}.py:run", "depends_on": list(deps), **kw}


def test_load_workflow_ok(tmp_path):
    wf = load_workflow(
        write_pack(tmp_path, workflow={"name": "w", "nodes": [node("a"), node("b"), node("c", "a", "b")], "final_node": "c"})
    )
    assert [n.id for n in wf.nodes] == ["a", "b", "c"] and wf.final_node == "c"


@pytest.mark.parametrize(
    ("nodes", "extra", "needle"),
    [
        ([node("a"), node("a")], {}, "duplicate node id 'a'"),
        ([node("a", "ghost")], {}, "depends on unknown node 'ghost'"),
        ([node("a", "a")], {}, "depends on itself"),
        ([node("a", "c"), node("b", "a"), node("c", "b")], {}, "dependency cycle"),
        ([node("a")], {"final_node": "zzz"}, "field 'final_node'"),
        ([], {}, "at least one node"),
        ([{"id": "a", "worker": "no_colon"}], {}, "field 'nodes.0.worker'"),
        ([node("a", artifacts={"x": "../x"})], {}, "field 'nodes.0.artifacts.x'"),
        ([{"id": "a"}], {}, "nodes.0.worker"),
    ],
)
def test_load_workflow_errors(tmp_path, nodes, extra, needle):
    write_pack(tmp_path, workflow={"name": "w", "nodes": nodes, **extra})
    with pytest.raises(ContractError) as exc:
        load_workflow(tmp_path)
    assert "workflow.yaml" in str(exc.value) and needle in str(exc.value)


def test_workflow_cycle_message_names_the_cycle(tmp_path):
    write_pack(tmp_path, workflow={"name": "w", "nodes": [node("a", "c"), node("b", "a"), node("c", "b"), node("d")]})
    with pytest.raises(ContractError) as exc:
        load_workflow(tmp_path)
    msg = str(exc.value)
    cycle = msg.split("dependency cycle: ")[1].split(" -> ")
    assert cycle[0] == cycle[-1] and set(cycle) == {"a", "b", "c"}


# ---- inputs ---------------------------------------------------------------- #


def _contract(**inputs: InputSpec) -> Contract:
    return Contract(name="demo", inputs=inputs)


def test_validate_inputs_applies_defaults():
    c = _contract(
        q=InputSpec(type="string"),
        depth=InputSpec(type="integer", required=False, default=2),
        tags=InputSpec(type="array", required=False),
        ratio=InputSpec(type="number", default=0.5),
    )
    assert validate_inputs(c, {"q": "why?"}) == {"q": "why?", "depth": 2, "tags": None, "ratio": 0.5}
    assert validate_inputs(c, {"q": "why?", "depth": 5, "ratio": 1})["ratio"] == 1


def test_validate_inputs_reports_every_problem():
    c = _contract(q=InputSpec(type="string"), n=InputSpec(type="integer"), flag=InputSpec(type="boolean"))
    with pytest.raises(ContractError) as exc:
        validate_inputs(c, {"n": True, "flag": "yes", "qq": 1})
    msg = str(exc.value)
    assert "contract 'demo'" in msg
    assert "input 'q': required" in msg
    assert "input 'n': expected integer, got bool" in msg
    assert "input 'flag': expected boolean, got str" in msg
    assert "input 'qq': not declared" in msg and "did you mean 'q'" in msg


def test_validate_inputs_rejects_non_mapping():
    with pytest.raises(ContractError, match="must be a mapping"):
        validate_inputs(_contract(), ["a"])  # type: ignore[arg-type]


# ---- manifest -------------------------------------------------------------- #


def _immutable_pack(tmp_path: Path) -> tuple[Path, Contract]:
    pack = write_pack(tmp_path / "pack", GOOD, {"name": "w", "nodes": [node("a")]})
    (pack / "evals" / "deep").mkdir(parents=True)
    (pack / "evals" / "verify.py").write_text("def gate(ctx, config):\n    return {'decision': 'allow'}\n")
    (pack / "evals" / "deep" / "schema.json").write_text("{}")
    (pack / "evals" / "__pycache__").mkdir()
    (pack / "evals" / "__pycache__" / "verify.cpython-311.pyc").write_bytes(b"\x00\x01")
    (pack / "workers").mkdir()
    (pack / "workers" / "a.py").write_text("async def run(ctx):\n    return {}\n")
    return pack, load_contract(pack)


def test_build_manifest_covers_immutable_globs(tmp_path):
    pack, contract = _immutable_pack(tmp_path)
    manifest = build_manifest(pack, contract)
    assert sorted(manifest) == ["contract.yaml", "evals/deep/schema.json", "evals/verify.py", "workflow.yaml"]
    assert all(len(v) == 64 for v in manifest.values())
    assert verify_manifest(pack, manifest) == []


def test_verify_manifest_detects_modified_and_deleted(tmp_path):
    pack, contract = _immutable_pack(tmp_path)
    manifest = build_manifest(pack, contract)
    (pack / "evals" / "verify.py").write_text("def gate(ctx, config):\n    return {'decision': 'allow'}  # weakened\n")
    (pack / "evals" / "deep" / "schema.json").unlink()
    (pack / "workers" / "a.py").write_text("# workers are not immutable\n")
    defects = {d.location: d for d in verify_manifest(pack, manifest)}
    assert defects["evals/verify.py"].code == "IMMUTABLE_MODIFIED"
    assert defects["evals/deep/schema.json"].code == "IMMUTABLE_DELETED"
    assert set(defects) == {"evals/verify.py", "evals/deep/schema.json"}
    assert all(d.remediation_action for d in defects.values())


@pytest.mark.parametrize(
    ("path", "glob", "expected"),
    [
        ("evals/a.py", "evals/**", True),
        ("evals/x/y/a.py", "evals/**", True),
        ("evals/x/a.py", "evals/*", True),  # directory match covers its contents
        ("evals/x/a.py", "evals/*.py", False),
        ("evals2/a.py", "evals/**", False),
        ("a/b/c.md", "**/*.md", True),
        ("c.md", "**/*.md", True),
        ("a/b/c.md", "*.md", False),
        ("contract.yaml", "contract.yaml", True),
        ("sub/contract.yaml", "contract.yaml", False),
        ("evals/a.py", "evals", True),
        ("evals/a.py", "evals/", True),
        ("a1.txt", "a?.txt", True),
        ("a/1.txt", "a?1.txt", False),
        ("b.txt", "[ab].txt", True),
        ("c.txt", "[!ab].txt", True),
    ],
)
def test_match_path_glob(path, glob, expected):
    assert match_path_glob(path, glob) is expected


# ---- forbidden actions ----------------------------------------------------- #


def test_is_action_forbidden_checks_contract_and_policy():
    contract = Contract(name="c", forbidden_actions=["tool:shell", "write:../*", "network:*.internal"])
    policy = Policy(forbidden_actions=["tool:exec*", "read:*.env"])
    assert is_action_forbidden(contract, policy, "tool", "shell") == "tool:shell"
    assert is_action_forbidden(contract, policy, "tool", "exec_python") == "tool:exec*"
    assert is_action_forbidden(contract, policy, "tool", "read_file") is None
    assert is_action_forbidden(contract, policy, "write", "../../etc/passwd") == "write:../*"
    assert is_action_forbidden(contract, policy, "write", "out/brief.md") is None
    assert is_action_forbidden(contract, policy, "read", "config/.env") == "read:*.env"
    assert is_action_forbidden(contract, policy, "read", "../x") is None  # kind must match
    assert is_action_forbidden(contract, policy, "network", "db.internal") == "network:*.internal"
    assert is_action_forbidden(contract, policy, "network", "example.org") is None
    assert is_action_forbidden(contract, policy, "tool", "SHELL") == "tool:shell"  # deny-lists ignore case


# ---- policy ---------------------------------------------------------------- #


def test_load_policy_search_order(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("max_file_bytes: 11\n")
    env = tmp_path / "env.yaml"
    env.write_text("max_file_bytes: 22\n")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / "policy.yaml").write_text("max_file_bytes: 33\n")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("AGENT_FORGE_POLICY", str(env))
    assert load_policy(explicit).max_file_bytes == 11
    assert load_policy().max_file_bytes == 22
    monkeypatch.delenv("AGENT_FORGE_POLICY")
    assert load_policy().max_file_bytes == 33
    (cwd / "policy.yaml").unlink()
    packaged = load_policy()
    assert packaged.network_allowlist == [] and "tool:shell" in packaged.forbidden_actions


def test_load_policy_errors(tmp_path, monkeypatch):
    with pytest.raises(ContractError, match="policy file not found"):
        load_policy(tmp_path / "nope.yaml")
    monkeypatch.setenv("AGENT_FORGE_POLICY", str(tmp_path / "nope.yaml"))
    with pytest.raises(ContractError, match=r"\$AGENT_FORGE_POLICY"):
        load_policy()
    bad = tmp_path / "bad.yaml"
    bad.write_text("max_fil_bytes: 3\n")
    with pytest.raises(ContractError, match="max_fil_bytes"):
        load_policy(bad)
    bad.write_text("redact_patterns: ['([']\n")
    with pytest.raises(ContractError, match="redact_patterns"):
        load_policy(bad)
    bad.write_text("forbidden_actions: ['oops']\n")
    with pytest.raises(ContractError, match="forbidden_actions"):
        load_policy(bad)


def test_repo_policy_matches_packaged_default_and_is_conservative():
    assert (REPO / "policy.yaml").read_text() == C.PACKAGED_POLICY.read_text()
    policy = load_policy(REPO / "policy.yaml")
    assert policy.network_allowlist == []
    assert policy.allow_private_network is False
    assert is_action_forbidden(Contract(name="c"), policy, "write", "../escape.txt")
    assert is_action_forbidden(Contract(name="c"), policy, "tool", "shell")
    assert policy.max_file_bytes > 0 and policy.max_cost_cap_usd > 0


def test_policy_redact_common_key_shapes():
    policy = load_policy(REPO / "policy.yaml")
    secrets = [
        "AKIAIOSFODNN7EXAMPLE",
        "sk-ant-api03-abcdefghijklmnopqrstuvwxyz012345",
        "ghp_" + "a" * 36,
        "xoxb-1234567890-abcdefghij",
        "Bearer abcdefghijklmnopqrstuvwxyz",
        "api_key = 'abcdefghijklmnop1234'",
    ]
    out = policy.redact({"args": {"content": " | ".join(secrets), "n": 3}, "list": ["ok", secrets[0]]})
    flat = str(out)
    for s in secrets:
        assert s not in flat
    assert out["args"]["n"] == 3 and out["list"][0] == "ok" and "[REDACTED]" in flat


# ---- discovery ------------------------------------------------------------- #


def test_discover_workflows_precedence(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    write_pack(cwd / "workflows" / "alpha", {"name": "alpha"})
    write_pack(cwd / "workflows" / "shared_dir", {"name": "shared"})
    (cwd / "workflows" / "not_a_pack").mkdir()
    env1, env2, extra = tmp_path / "env1", tmp_path / "env2", tmp_path / "extra"
    write_pack(env1 / "shared", {"name": "shared"})
    write_pack(env1 / "beta", {"name": "beta"})
    write_pack(env2 / "beta_v2", {"name": "beta"})
    write_pack(extra / "shared_again", {"name": "shared"})
    write_pack(tmp_path / "single_pack", {"name": "solo"})
    (env1 / "broken").mkdir()
    (env1 / "broken" / "contract.yaml").write_text("name: [")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("AGENT_FORGE_WORKFLOWS", os.pathsep.join([str(env1), str(env2), str(tmp_path / "missing")]))

    found = discover_workflows()
    assert found["alpha"] == (cwd / "workflows" / "alpha").resolve()
    assert found["shared"] == (env1 / "shared").resolve()  # env overrides ./workflows
    assert found["beta"] == (env2 / "beta_v2").resolve()  # later env dir overrides earlier
    assert found["broken"] == (env1 / "broken").resolve()  # unreadable name falls back to the directory name
    assert "not_a_pack" not in found

    found = discover_workflows([extra, tmp_path / "single_pack"])
    assert found["shared"] == (extra / "shared_again").resolve()  # extra_dirs override everything
    assert found["solo"] == (tmp_path / "single_pack").resolve()  # a source may itself be a pack


def test_discover_workflows_includes_packaged_dir(tmp_path, monkeypatch):
    packaged = tmp_path / "packaged"
    write_pack(packaged / "bundled", {"name": "bundled"})
    write_pack(tmp_path / "cwd" / "workflows" / "bundled_local", {"name": "bundled"})
    monkeypatch.setattr(C, "PACKAGED_WORKFLOWS", packaged)
    monkeypatch.delenv("AGENT_FORGE_WORKFLOWS", raising=False)
    monkeypatch.chdir(tmp_path)
    assert discover_workflows()["bundled"] == (packaged / "bundled").resolve()
    monkeypatch.chdir(tmp_path / "cwd")
    assert discover_workflows()["bundled"] == (tmp_path / "cwd" / "workflows" / "bundled_local").resolve()


# ---- resolve_callable ------------------------------------------------------ #


def test_resolve_callable_file_reference(tmp_path):
    (tmp_path / "workers").mkdir()
    (tmp_path / "workers" / "helper.py").write_text("VALUE = 41\n")
    (tmp_path / "workers" / "run.py").write_text(
        "from helper import VALUE\n\ndef run():\n    return VALUE + 1\n\nclass K:\n    @staticmethod\n    def m():\n        return 'm'\n"
    )
    fn = resolve_callable("workers/run.py:run", tmp_path)
    assert fn() == 42
    assert resolve_callable("workers/run.py:K.m", tmp_path)() == "m"
    assert fn.__module__.startswith("_agent_forge_dyn_run_")
    assert str(tmp_path) not in __import__("sys").path  # sys.path is restored


def test_resolve_callable_same_relative_file_in_two_packs_does_not_collide(tmp_path):
    for name, value in (("p1", 1), ("p2", 2)):
        (tmp_path / name / "workers").mkdir(parents=True)
        (tmp_path / name / "workers" / "run.py").write_text(f"def run():\n    return {value}\n")
    f1 = resolve_callable("workers/run.py:run", tmp_path / "p1")
    f2 = resolve_callable("workers/run.py:run", tmp_path / "p2")
    assert (f1(), f2()) == (1, 2) and f1.__module__ != f2.__module__


def test_resolve_callable_package_reference(tmp_path):
    assert resolve_callable("json:dumps", tmp_path)({"a": 1}) == '{"a": 1}'
    assert resolve_callable("os.path:join", tmp_path)("a", "b") == os.path.join("a", "b")


@pytest.mark.parametrize(
    ("ref", "needle"),
    [
        ("no_colon", "expected 'file.py:function'"),
        ("workers/missing.py:run", "file not found"),
        ("../outside.py:run", "is outside"),
        ("ok.py:nope", "has no attribute 'nope'"),
        ("ok.py:CONST", "is not callable"),
        ("boom.py:run", "error importing"),
        ("not_a_real_pkg_xyz:run", "cannot import"),
        ("ok.py:", "both a module/file and a function name"),
    ],
)
def test_resolve_callable_errors(tmp_path, ref, needle):
    base = tmp_path / "base"
    base.mkdir()
    (base / "ok.py").write_text("CONST = 1\ndef run():\n    return 1\n")
    (base / "boom.py").write_text("raise RuntimeError('boom')\n")
    (tmp_path / "outside.py").write_text("def run():\n    return 1\n")
    with pytest.raises(ContractError) as exc:
        resolve_callable(ref, base)
    assert needle in str(exc.value) and ref in str(exc.value)
