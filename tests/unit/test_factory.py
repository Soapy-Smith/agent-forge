"""Phase 7: the factory layer (a line of jobs, canary, line stop, inbox)."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agent_forge.cli import app
from agent_forge.engine import resolve_workflow_dir
from agent_forge.runtime import audit, factory
from agent_forge.runtime.state import RunStore, read_trace

CODE = resolve_workflow_dir("code_change")
TASK = "apply_discount must clamp the percentage to 0..100 as its docstring says"
Q = "What was Northwind Robotics revenue in FY2025?"


def make_line(tmp_path: Path, *, canary: bool = False, **settings) -> factory.Line:
    line = factory.init_line(tmp_path / "line", workflow="code_change")
    cfg = yaml.safe_load(line.config_path.read_text())
    cfg["canary"] = canary
    cfg.update(settings)
    line.config_path.write_text(yaml.safe_dump(cfg))
    return line


@pytest.fixture
def hopeless(tmp_path) -> str:
    """A repository the offline stand-in cannot fix: every job on it fails honestly (NO_CHANGE)."""
    repo = tmp_path / "hopeless"
    (repo / "tests").mkdir(parents=True)
    (repo / "lib.py").write_text("def double(x):\n    return x * 3\n")
    (repo / "tests/test_lib.py").write_text("from lib import double\n\n\ndef test_double():\n    assert double(2) == 4\n")
    return str(repo)


def states(board: dict) -> dict[str, str]:
    return {j["id"]: j["state"] for j in board["jobs"]}


async def test_a_line_runs_its_jobs_and_never_approves_anything(tmp_path):
    line = make_line(tmp_path)
    factory.add_job(line, "fix", inputs={"task": TASK})
    factory.add_job(line, "brief", workflow="verified_brief", inputs={"question": Q})
    factory.add_job(line, "follow-up", inputs={"task": TASK}, after=["fix"])
    events = []
    board = await factory.run_line(line.root, on_event=events.append)
    assert states(board) == {"brief": "passed", "fix": "waiting", "follow-up": "queued"}
    assert board["stop"] is None and board["counts"] == {"passed": 1, "waiting": 1, "queued": 1}
    assert json.loads((line.runs / "fix/state.json").read_text())["status"] == "AWAITING_APPROVAL"
    inbox = line.inbox()
    assert [(i["kind"], i["job"]) for i in inbox] == [("awaiting_approval", "fix")]
    assert inbox[0]["command"].startswith("agent-forge approve fix --reviewer <name> --runs-root")

    # running the line again changes nothing: finished jobs are not run twice, and waiting is not passing
    before = len(read_trace(line.runs / "brief/trace.jsonl"))
    again = await factory.run_line(line.root)
    assert states(again) == states(board) and len(read_trace(line.runs / "brief/trace.jsonl")) == before

    # a person approves; only then does the job that depends on it start
    store = RunStore.open(line.runs, "fix")
    assert audit.decision_blockers(store, "approved") == []
    audit.record_decision(store, "approved", "dana")
    final = await factory.run_line(line.root)
    assert states(final) == {"brief": "passed", "fix": "passed", "follow-up": "waiting"}
    assert [e["job"] for e in events if e["kind"] == "job" and e["state"] == "running"].count("follow-up") == 0


async def test_three_failures_in_a_row_stop_the_line_until_a_person_restarts_it(tmp_path, hopeless):
    line = make_line(tmp_path, max_parallel=1, stop={"max_consecutive_failures": 2})
    for n in range(1, 6):
        factory.add_job(line, f"j{n}", inputs={"task": "double must return twice its argument", "repo": hopeless})
    board = await factory.run_line(line.root)
    assert states(board) == {"j1": "failed", "j2": "failed", "j3": "queued", "j4": "queued", "j5": "queued"}
    assert board["stop"]["reason"] == "2 jobs failed in a row (limit 2)" and board["stop"]["after_job"] == "j2"
    assert not (line.runs / "j3").exists(), "a stopped line starts nothing"

    stopped = await factory.run_line(line.root)
    assert states(stopped) == states(board), "running a stopped line again does not restart it"
    assert line.inbox()[0]["kind"] == "line_stopped" and {i["job"] for i in line.inbox()[1:]} == {"j1", "j2"}

    with pytest.raises(factory.FactoryError, match="name of the person"):
        factory.restart_line(line, " ")
    factory.restart_line(line, "dana", "looked at both, unrelated")
    resumed = await factory.run_line(line.root)
    # the earlier failures no longer count, but two new ones in a row stop it again
    assert states(resumed) == {"j1": "failed", "j2": "failed", "j3": "failed", "j4": "failed", "j5": "queued"}
    state = line.load()
    assert state["stop"]["after_job"] == "j4" and state["stops"][0]["restarted_by"] == "dana"
    with pytest.raises(factory.FactoryError, match="not stopped"):
        factory.restart_line(factory.Line(make_line(tmp_path / "other").root), "dana")


def test_stop_rules():
    def state(results, cost=0.0):
        return {"jobs": {f"j{i}": {"state": s, "finished_at": f"2026-01-01T00:00:{i:02d}", "cost_usd": cost}
                         for i, s in enumerate(results)}}

    order = [f"j{i}" for i in range(12)]
    rules = factory.StopRules(max_consecutive_failures=3, max_failure_rate=0.5, window=10, min_sample=6)
    assert factory._stop_reason(state(["failed", "failed", "passed", "failed", "failed"]), rules, order) is None
    assert "3 jobs failed in a row" in factory._stop_reason(state(["passed", "failed", "failed", "failed"]), rules, order)
    # never three in a row, but most of the recent jobs failed
    mixed = ["failed", "failed", "passed", "failed", "failed", "passed", "failed"]
    assert "71% of the last 7 jobs failed" in factory._stop_reason(state(mixed), rules, order)
    assert factory._stop_reason(state(mixed[:5]), rules, order) is None, "too few jobs to judge a rate"
    assert factory._stop_reason(state(["waiting", "waiting", "waiting", "waiting"]), rules, order) is None, "waiting is not failing"
    capped = factory.StopRules(cost_cap_usd=1.0)
    assert "at or above its cap" in factory._stop_reason(state(["passed", "passed"], cost=0.5), capped, order)
    assert factory._stop_reason(state(["passed"], cost=0.5), capped, order) is None
    after_restart = {**state(["failed", "failed", "failed"]), "counted_from": "2026-01-01T00:00:01"}
    assert factory._stop_reason(after_restart, rules, order) is None


async def test_a_failed_job_skips_what_depends_on_it_and_a_retry_is_a_persons_call(tmp_path, hopeless):
    line = make_line(tmp_path)
    factory.add_job(line, "base", inputs={"task": "double must return twice its argument", "repo": hopeless})
    factory.add_job(line, "next", inputs={"task": TASK}, after=["base"])
    factory.add_job(line, "last", inputs={"task": TASK}, after=["next"])
    board = await factory.run_line(line.root)
    assert states(board) == {"base": "failed", "next": "skipped", "last": "skipped"}
    assert not (line.runs / "next").exists()
    with pytest.raises(factory.FactoryError, match="not failed or skipped"):
        factory.retry_job(line, "nope", "dana")

    # the person fixes the cause (here: the code), then asks for the retry
    Path(hopeless, "lib.py").write_text("def double(x):\n    return x * 2\n")
    rec = factory.retry_job(line, "base", "dana")
    assert rec["state"] == "queued" and rec["retries"] == 1 and (line.runs / "_base.try1/state.json").is_file()
    assert line.load()["jobs"]["next"]["state"] == "queued" and line.load()["jobs"]["last"]["state"] == "skipped"
    again = await factory.run_line(line.root)
    # the stand-in still proposes nothing for this repository, so the job fails again: honestly, with its history kept
    assert states(again)["base"] == "failed" and states(again)["next"] == "skipped"


async def test_the_canary_refuses_to_start_a_line_on_a_pack_whose_gates_are_broken(tmp_path):
    broken = tmp_path / "broken_pack"
    shutil.copytree(CODE, broken, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    rules = broken / "evals/rules.py"
    good = rules.read_text()
    rules.write_text(good.replace("def is_test(rel: str) -> bool:\n    return _matches(rel, TEST_GLOBS)",
                                  "def is_test(rel: str) -> bool:\n    return False"))  # tests are no longer protected
    line = make_line(tmp_path, canary=True)
    factory.add_job(line, "fix", workflow=str(broken), inputs={"task": TASK})
    board = await factory.run_line(line.root)
    assert states(board) == {"fix": "queued"} and not (line.runs / "fix").exists()
    assert board["stop"]["rule"] == "canary" and "edits_the_test_always" in board["stop"]["reason"]
    canary = board["canary"][str(broken)]
    assert canary["status"] == "failed" and canary["false_accepts"] >= 1 and Path(canary["report"]).is_file()

    # repaired pack: its content hash changed, so it is checked again, passes, and the job runs
    rules.write_text(good)
    factory.restart_line(line, "dana", "gate restored")
    board = await factory.run_line(line.root)
    assert states(board) == {"fix": "waiting"} and board["canary"][str(broken)]["status"] == "passed"
    checked_at = board["canary"][str(broken)]["at"]
    factory.add_job(line, "fix2", workflow=str(broken), inputs={"task": TASK})
    board = await factory.run_line(line.root)
    assert board["canary"][str(broken)]["at"] == checked_at, "an unchanged pack is not checked twice"


async def test_host_mode_jobs_wait_for_the_model_and_show_up_in_the_inbox(tmp_path):
    line = make_line(tmp_path)
    factory.add_job(line, "fix", inputs={"task": TASK})
    board = await factory.run_line(line.root, host=True)
    assert states(board) == {"fix": "waiting"} and board["jobs"][0]["waiting_on"] == "model"
    assert line.inbox()[0]["kind"] == "awaiting_model" and "agent-forge pending fix" in line.inbox()[0]["command"]


async def test_an_interrupted_job_is_resumed_and_two_runners_cannot_share_a_line(tmp_path):
    line = make_line(tmp_path)
    factory.add_job(line, "brief", workflow="verified_brief", inputs={"question": Q})
    await factory.run_line(line.root)
    # as if the process had died mid-run: the line and the run both still say "running"
    state = line.load()
    state["jobs"]["brief"].update(state="running", status="RUNNING")
    line.save(state)
    run_state = json.loads((line.runs / "brief/state.json").read_text())
    run_state["status"] = "RUNNING"
    (line.runs / "brief/state.json").write_text(json.dumps(run_state))
    assert states(line.board()) == {"brief": "running"}
    board = await factory.run_line(line.root)
    assert states(board) == {"brief": "passed"}

    line.lock_path.write_text("123")
    with pytest.raises(factory.FactoryError, match="another process is running this line"):
        await factory.run_line(line.root)
    line.lock_path.unlink()
    assert not line.lock_path.exists()


async def test_max_jobs_and_parallelism(tmp_path):
    line = make_line(tmp_path, max_parallel=3)
    for n in range(4):
        factory.add_job(line, f"b{n}", workflow="verified_brief", inputs={"question": Q})
    first = await factory.run_line(line.root, max_jobs=3)
    assert sorted(states(first).values()) == ["passed", "passed", "passed", "queued"]
    rest = await factory.run_line(line.root)
    assert set(states(rest).values()) == {"passed"}
    for n in range(4):
        assert RunStore.open(line.runs, f"b{n}").verify_trace()[0], "parallel runs keep separate, intact audit trails"


def test_a_line_rejects_what_it_does_not_understand(tmp_path):
    with pytest.raises(factory.FactoryError, match="not a factory line"):
        factory.Line(tmp_path)
    line = make_line(tmp_path)
    with pytest.raises(factory.FactoryError, match="already is a factory line"):
        factory.init_line(line.root)
    with pytest.raises(factory.FactoryError, match="must match"):
        factory.add_job(line, "../escape", inputs={})
    factory.add_job(line, "a", inputs={"task": "x"})
    with pytest.raises(factory.FactoryError, match="already exists"):
        factory.add_job(line, "a")
    (line.queue / "b.yaml").write_text("after: [ghost]\n")
    with pytest.raises(factory.FactoryError, match="unknown job"):
        line.jobs()
    (line.queue / "b.yaml").write_text("retries: 99\n")
    with pytest.raises(factory.FactoryError, match="retries"):
        line.jobs()
    (line.queue / "b.yaml").unlink()
    line.config_path.write_text("auto_approve: true\n")
    with pytest.raises(factory.FactoryError, match="auto_approve"):
        line.config()
    nowf = factory.init_line(tmp_path / "nowf")
    with pytest.raises(factory.FactoryError, match="names no workflow"):
        factory.add_job(nowf, "a")


def test_commands(tmp_path, hopeless):
    cli = CliRunner()
    root = str(tmp_path / "line")
    assert cli.invoke(app, ["factory", "init", root, "--workflow", "code_change"]).exit_code == 0
    cfg = yaml.safe_load((tmp_path / "line/line.yaml").read_text())
    cfg.update(canary=False, max_parallel=1, stop={"max_consecutive_failures": 1})
    (tmp_path / "line/line.yaml").write_text(yaml.safe_dump(cfg))
    assert cli.invoke(app, ["factory", "add", root, "ok", "-i", f"task={TASK}", "-i", "check_timeout_s=60"]).exit_code == 0
    assert yaml.safe_load((tmp_path / "line/queue/ok.yaml").read_text())["inputs"]["check_timeout_s"] == 60
    assert cli.invoke(app, ["factory", "add", root, "bad", "-i", "task=double it", "-i", f"repo={hopeless}"]).exit_code == 0
    assert cli.invoke(app, ["factory", "add", root, "later", "-i", f"task={TASK}"]).exit_code == 0
    assert cli.invoke(app, ["factory", "add", root, "x", "-i", "novalue"]).exit_code == 1
    ran = cli.invoke(app, ["factory", "run", root, "-q"])
    assert ran.exit_code == 8 and "LINE STOPPED" in ran.output, ran.output
    board = json.loads(cli.invoke(app, ["factory", "status", root, "--json"]).output)
    # jobs run in queue order (by file name): "bad" fails first and, with a limit of one, stops the line at once
    assert states(board) == {"bad": "failed", "later": "queued", "ok": "queued"}
    inbox = cli.invoke(app, ["factory", "inbox", root]).output
    assert "line_stopped" in inbox and "failed  bad" in inbox and "factory retry" in inbox
    assert cli.invoke(app, ["factory", "restart", root, "--reviewer", "dana", "--note", "known"]).exit_code == 0
    assert cli.invoke(app, ["factory", "retry", root, "ok", "--reviewer", "dana"]).exit_code == 1
    again = cli.invoke(app, ["factory", "run", root, "-q"])
    assert again.exit_code == 2, "the line finished, one job had failed"
    after = states(json.loads(cli.invoke(app, ["factory", "status", root, "--json"]).output))
    assert after == {"bad": "failed", "later": "waiting", "ok": "waiting"}
    assert "awaiting_approval  ok" in cli.invoke(app, ["factory", "inbox", root]).output
    assert cli.invoke(app, ["factory", "status", str(tmp_path)]).exit_code == 1
    assert asyncio.run(factory.run_line(Path(root)))["stop"] is None
