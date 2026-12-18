"""Phase 4: delegation briefs, clean-context review with bounded rework, and human checkpoints."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agent_forge.cli import app
from agent_forge.engine import EngineError, resolve_workflow_dir, resume_run, run_workflow
from agent_forge.runtime import team
from agent_forge.runtime.contracts import ContractError, load_workflow, resolve_callable
from agent_forge.runtime.llm import MockProvider
from agent_forge.runtime.loop import attempt_output_path
from agent_forge.runtime.memory import DecisionLog, MemoryStore
from agent_forge.runtime.state import RunStore, read_trace
from agent_forge.runtime.types import HookContext, HookEvent

PACK = resolve_workflow_dir("verified_brief")
Q = "What was Northwind Robotics revenue in FY2025?"

# --------------------------------------------------------------------------- #
# a three-node toy pack: draft -> check (review) -> publish. No model: the "author" plays a script.
# --------------------------------------------------------------------------- #

CONTRACT = """
name: toy
version: 0.1.0
description: toy
inputs:
  plan: {type: string, required: true}
  enforce: {type: boolean, required: false, default: true}
  review_plan: {type: string, required: false, default: ""}
required_outputs: [{name: final, path: final.txt}]
allowed_tools: [write_file, read_file]
max_attempts: 2
tool_budget: 60
cost_cap_usd: 1.0
timeout_s: 60
gates:
  PreStop:
    - {name: draft_ok, type: python, target: "evals/g.py:draft_gate", matcher: "^draft$"}
    - {name: check_ok, type: python, target: "evals/g.py:allow", matcher: "^check$"}
    - {name: final_exists, type: builtin, target: required_outputs_exist, matcher: "^publish$", config: {use_contract_outputs: true}}
definition_of_done: [the draft has nothing the reviewer objects to]
"""

WORKFLOW = {
    "name": "toy", "final_node": "publish",
    "nodes": [
        {"id": "draft", "worker": "workers/w.py:draft", "role": "worker", "artifacts": {"draft": "draft.txt"},
         "brief": {"objective": "Write the draft.", "done_when": ["it contains no bad word"], "out_of_scope": ["publishing"]}},
        {"id": "check", "worker": "workers/w.py:check", "kind": "review", "reviews": ["draft"], "depends_on": ["draft"],
         "role": "verifier", "artifacts": {"report": "check.json"}},
        {"id": "publish", "worker": "workers/w.py:publish", "depends_on": ["draft", "check"], "role": "worker",
         "artifacts": {"final": "final.txt"}},
    ],
}

WORKERS = '''
import json

async def _write(ctx, path, content):
    res = await ctx.harness.call_tool("write_file", {"path": path, "content": content}, node_id=ctx.node_id, attempt=ctx.attempt)
    assert res.ok, res.error

async def draft(ctx):
    words = ctx.inputs["inputs"]["plan"].split("|")
    text = words[min(ctx.attempt, len(words)) - 1]
    await _write(ctx, "draft.txt", text)
    return {"text": text, "attempt": ctx.attempt, "saw_defects": [d.code for d in ctx.defects],
            "saw_findings": len(ctx.extra.get("review_findings") or []), "brief": (ctx.extra.get("brief") or {}).get("objective")}

async def check(ctx):
    plan = [p for p in str((ctx.inputs.get("inputs") or {}).get("review_plan") or "").split("|") if p]
    text = ctx.inputs["draft"]["text"]
    findings = []
    if "bad" in text:
        findings.append({"target_node": "draft", "location": "text", "problem": "the draft contains a bad word",
                         "evidence": "bad", "remedy": "remove it", "word": "bad"})
    if "meh" in text:
        findings.append({"target_node": "draft", "location": "text", "severity": "advisory", "problem": "meh"})
    if plan and ctx.attempt <= len(plan) and plan[ctx.attempt - 1] == "wrongtarget":
        findings = [{"target_node": "publish", "problem": "not mine to review"}]
    out = {"findings": findings, "saw_keys": sorted(ctx.inputs), "saw_inputs": ctx.inputs.get("inputs"),
           "saw_decisions": len(ctx.extra.get("decisions") or [])}
    await _write(ctx, "check.json", json.dumps(out))
    return out

async def publish(ctx):
    await _write(ctx, "final.txt", ctx.inputs["draft"]["text"])
    return {"published": ctx.inputs["draft"]["text"]}
'''

GATES = '''
from agent_forge.runtime.types import Defect, GateVerdict

def allow(ctx, config=None):
    return GateVerdict.allow(gate="allow")

def draft_gate(ctx, config=None):
    """While reworking after a review, the reviewer's objection must be gone (if the run asks for that)."""
    enforce = ctx.extra.get("run_inputs", {}).get("enforce", True)
    for f in ctx.extra.get("review_findings") or []:
        if enforce and f.get("word") and f["word"] in ctx.output.get("text", ""):
            return GateVerdict.repair(gate="draft_ok", reason="still bad", defects=[Defect(
                code="STILL_BAD", location="text", message="the word the reviewer objected to is still there",
                remediation_action="remove it")])
    return GateVerdict.allow(gate="draft_ok")
'''


def make_pack(root: Path, mutate=None) -> Path:
    pack = root / "toy"
    (pack / "workers").mkdir(parents=True)
    (pack / "evals").mkdir()
    (pack / "contract.yaml").write_text(textwrap.dedent(CONTRACT))
    wf = json.loads(json.dumps(WORKFLOW))
    if mutate:
        mutate(wf)
    (pack / "workflow.yaml").write_text(yaml.safe_dump(wf, sort_keys=False))
    (pack / "workers/w.py").write_text(WORKERS)
    (pack / "evals/g.py").write_text(GATES)
    return pack


def node(wf: dict, node_id: str) -> dict:
    return next(n for n in wf["nodes"] if n["id"] == node_id)


def kinds(run_dir: Path, prefix: str) -> list[str]:
    return [e["kind"] for e in read_trace(run_dir / "trace.jsonl") if e["kind"].startswith(prefix)]


# --------------------------------------------------------------------------- #
# review -> rework
# --------------------------------------------------------------------------- #


async def test_a_blocking_finding_sends_the_work_back_and_the_fix_is_accepted(tmp_path):
    r = await run_workflow(make_pack(tmp_path), {"plan": "bad|good"}, runs_root=tmp_path / "runs", run_id="r")
    assert r.status == "ACCEPTED", r.reason
    assert (r.run_dir / "workspace/final.txt").read_text() == "good", "nothing downstream ran on the rejected draft"
    assert {k: v["attempts"] for k, v in r.nodes.items()} == {"draft": 2, "check": 2, "publish": 1}
    draft = RunStore.open(tmp_path / "runs", "r").load_node_output("draft")
    assert draft["saw_defects"] == ["REVIEW_FINDING"] and draft["saw_findings"] == 1, "the finding is the work order"
    assert draft["brief"] == "Write the draft."
    assert kinds(r.run_dir, "review.") == ["review.independence", "review.verdict", "review.rework", "review.verdict"]
    sent_back = [d for d in DecisionLog(r.run_dir).read(node_id="draft") if d["source"] == "review"]
    assert len(sent_back) == 1 and "bad word" in sent_back[0]["statement"]
    package = (r.run_dir / "approval_package.md").read_text()
    assert "### Team" in package and "sent work back 1 time(s)" in package and "Write the draft." in package
    twin = json.loads((r.run_dir / "approval_package.json").read_text())["team"]
    assert twin["reviews"]["check"]["state"] == "PASSED" and len(twin["reviews"]["check"]["history"]) == 2


async def test_a_reviewer_sees_only_the_work_it_reviews(tmp_path):
    r = await run_workflow(make_pack(tmp_path), {"plan": "bad|good", "review_plan": ""}, runs_root=tmp_path / "runs")
    seen = RunStore.open(r.run_dir.parent, r.run_id).load_node_output("check")
    assert seen["saw_keys"] == ["draft", "inputs"], "only the reviewed node's output reaches the reviewer"
    assert seen["saw_inputs"] == {}, "no run input reaches a reviewer unless the workflow declares it"
    # its decision history holds only its own entries (here: its own first verdict), nothing of the author's
    own = [d for d in DecisionLog(r.run_dir).read(node_id="check")]
    assert seen["saw_decisions"] == len(own) - 1


async def test_advisory_findings_are_shown_but_block_nothing(tmp_path):
    r = await run_workflow(make_pack(tmp_path), {"plan": "meh"}, runs_root=tmp_path / "runs")
    assert r.status == "ACCEPTED" and r.nodes["draft"]["attempts"] == 1
    history = json.loads((r.run_dir / "approval_package.json").read_text())["team"]["reviews"]["check"]["history"]
    assert len(history) == 1 and history[0]["blocking"] == {} and history[0]["advisory"][0]["problem"] == "meh"


async def test_the_authors_own_gate_can_insist_that_the_finding_is_resolved(tmp_path):
    r = await run_workflow(make_pack(tmp_path), {"plan": "bad|bad again|still bad"}, runs_root=tmp_path / "runs")
    assert r.status in ("BLOCKED", "EXHAUSTED") and r.nodes["draft"]["status"] in ("BLOCKED", "EXHAUSTED")
    assert {d["code"] for d in r.nodes["draft"]["defects"]} == {"STILL_BAD"}
    assert r.nodes["publish"]["status"] == "SKIPPED" and not (r.run_dir / "workspace/final.txt").exists()


async def test_findings_that_survive_the_rework_rounds_block_the_run(tmp_path):
    # enforce=False: the author's gate lets the unchanged problem through, so only the reviewer stands in the way
    pack = make_pack(tmp_path)
    r = await run_workflow(pack, {"plan": "bad|worse and bad|good", "enforce": False}, runs_root=tmp_path / "runs", run_id="r")
    assert r.status == "BLOCKED" and "unresolved after 1 rework round" in r.nodes["check"]["reason"]
    assert [d["code"] for d in r.nodes["check"]["defects"]] == ["REVIEW_FINDING"]
    assert r.nodes["draft"]["status"] == "ACCEPTED" and r.nodes["draft"]["attempts"] == 2
    assert r.nodes["publish"]["status"] == "SKIPPED" and not (r.run_dir / "workspace/final.txt").exists()
    assert kinds(r.run_dir, "review.")[-1] == "review.unresolved"
    assert r.memory["status"] in ("off", "discarded")

    # resuming without a retry changes nothing: a reviewer cannot be outwaited
    same = await resume_run("r", runs_root=tmp_path / "runs", retry_blocked=False)
    assert same.status == "BLOCKED" and same.nodes["draft"]["attempts"] == 2

    # a human-granted retry allows one more round; the third draft is clean
    again = await resume_run("r", runs_root=tmp_path / "runs")
    assert again.status == "ACCEPTED", again.reason
    assert (again.run_dir / "workspace/final.txt").read_text() == "good" and again.nodes["draft"]["attempts"] == 3


async def test_an_unchanged_resubmission_does_not_get_past_the_reviewer(tmp_path):
    r = await run_workflow(make_pack(tmp_path), {"plan": "bad|bad", "enforce": False}, runs_root=tmp_path / "runs")
    assert r.status == "BLOCKED" and "unresolved" in r.nodes["check"]["reason"]
    assert r.nodes["publish"]["status"] == "SKIPPED"


async def test_zero_rounds_means_a_blocking_finding_ends_the_run(tmp_path):
    pack = make_pack(tmp_path, lambda wf: node(wf, "check").update(max_review_rounds=0))
    r = await run_workflow(pack, {"plan": "bad|good"}, runs_root=tmp_path / "runs")
    assert r.status == "BLOCKED" and r.nodes["draft"]["attempts"] == 1 and "after 0 rework round" in r.nodes["check"]["reason"]


async def test_a_review_that_names_a_node_it_does_not_review_is_not_a_review(tmp_path):
    # the reviewer's script comes in as a run input, so this workflow has to declare that the reviewer reads it
    pack = make_pack(tmp_path, lambda wf: node(wf, "check").update(input_keys=["review_plan"]))
    r = await run_workflow(pack, {"plan": "good", "review_plan": "wrongtarget|ok"}, runs_root=tmp_path / "runs")
    assert r.status == "ACCEPTED" and r.nodes["check"]["attempts"] == 2
    first = RunStore.open(r.run_dir.parent, r.run_id).get_node("check")["attempts"][0]
    assert first["defects"][0]["code"] == "WORKER_ERROR" and "not a node this reviewer reviews" in first["defects"][0]["message"]
    assert r.nodes["publish"]["attempts"] == 1


def test_workflow_rules_for_review_nodes(tmp_path):
    def bad(mutate, expect):
        pack = make_pack(tmp_path / expect.replace(" ", "_")[:20], mutate)
        with pytest.raises(ContractError, match=expect):
            load_workflow(pack)

    bad(lambda wf: node(wf, "check").update(role="worker"), "same model role")
    bad(lambda wf: node(wf, "check").update(depends_on=["draft", "publish"]), "sees only what it reviews")
    bad(lambda wf: node(wf, "check").update(reviews=[]), "must name the node")
    bad(lambda wf: node(wf, "check").update(reviews=["nope"]), "not another node")
    bad(lambda wf: node(wf, "publish").update(reviews=["draft"]), "only a node with kind 'review'")
    bad(lambda wf: node(wf, "draft").update(kind="script"), "only bounded nodes can be reviewed")
    bad(lambda wf: node(wf, "publish").update(checkpoint=True), "final node")
    bad(lambda wf: node(wf, "draft")["brief"].update(objectve="typo"), "objectve")
    wf = load_workflow(make_pack(tmp_path / "ok"))
    assert node({"nodes": [n.model_dump() for n in wf.nodes]}, "check")["input_keys"] == []


def test_brief_rendering():
    text = team.render_brief({"objective": "Do X.", "deliverable": "A list.", "done_when": ["a", "b"], "out_of_scope": ["c"]})
    assert text.splitlines() == ["OBJECTIVE: Do X.", "DELIVERABLE: A list.", "DONE WHEN:", "- a", "- b", "OUT OF SCOPE:", "- c"]
    assert team.render_brief(None) == ""


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #


def checkpointed(root: Path) -> Path:
    return make_pack(root, lambda wf: node(wf, "check").update(checkpoint=True))


async def test_nothing_downstream_of_a_checkpoint_runs_until_a_human_approves(tmp_path):
    runs = tmp_path / "runs"
    r = await run_workflow(checkpointed(tmp_path), {"plan": "good"}, runs_root=runs, run_id="c")
    assert r.status == "AWAITING_CHECKPOINT" and r.nodes["publish"]["status"] == "AWAITING_CHECKPOINT"
    assert r.nodes["check"]["status"] == "ACCEPTED" and not (r.run_dir / "workspace/final.txt").exists()
    store = RunStore.open(runs, "c")
    assert store.load_state()["pending_checkpoints"] == ["check"]
    package = (r.run_dir / "approval_package.md").read_text()
    assert "## Checkpoint: your decision is needed" in package and "agent-forge checkpoint c --reviewer" in package
    assert "paused at a checkpoint" in package

    # a resume is not an approval
    same = await resume_run("c", runs_root=runs, retry_blocked=False)
    assert same.status == "AWAITING_CHECKPOINT" and not (r.run_dir / "workspace/final.txt").exists()

    store = RunStore.open(runs, "c")  # as the CLI does: a fresh handle after the resume above wrote to the trace
    entry = team.record_checkpoint(store, "check", "approved", "dana", "looks right")
    assert entry["output_hash"] == store.get_node("check")["output_hash"]
    done = await resume_run("c", runs_root=runs, retry_blocked=False)
    assert done.status == "ACCEPTED" and (done.run_dir / "workspace/final.txt").read_text() == "good"
    assert done.executed == ["publish"]
    events = [e for e in read_trace(done.run_dir / "trace.jsonl") if e["kind"] == "checkpoint.decision"]
    assert len(events) == 1 and events[0]["reviewer"] == "dana" and events[0]["decision"] == "approved"
    assert "| check | approved | dana |" in (done.run_dir / "approval_package.md").read_text()
    assert RunStore.open(runs, "c").verify_trace()[0]


async def test_an_approval_covers_only_the_output_that_was_approved(tmp_path):
    runs = tmp_path / "runs"
    pack = make_pack(tmp_path, lambda wf: node(wf, "draft").update(checkpoint=True))
    await run_workflow(pack, {"plan": "one|two"}, runs_root=runs, run_id="c")
    store = RunStore.open(runs, "c")
    team.record_checkpoint(store, "draft", "approved", "dana")
    assert team.checkpoint_status(store.load_state(), "draft") == (True, "")
    # the draft is produced again and comes out different: the earlier approval does not carry over
    r = await resume_run("c", runs_root=runs, force={"draft"}, retry_blocked=False)
    assert r.status == "AWAITING_CHECKPOINT" and store.load_node_output("draft")["text"] == "two"
    assert team.checkpoint_status(store.load_state(), "draft") == (False, "the output changed after it was approved")
    assert r.nodes["check"]["status"] == "AWAITING_CHECKPOINT"


async def test_rejecting_a_checkpoint_ends_the_run(tmp_path):
    runs = tmp_path / "runs"
    await run_workflow(checkpointed(tmp_path), {"plan": "good"}, runs_root=runs, run_id="c")
    store = RunStore.open(runs, "c")
    team.record_checkpoint(store, "check", "rejected", "dana", "wrong direction")
    state = store.load_state()
    assert state["status"] == "REJECTED" and state["checkpoints"]["check"]["decision"] == "rejected"
    with pytest.raises(EngineError, match="already has a human decision"):
        await resume_run("c", runs_root=runs)
    assert not (runs / "c/workspace/final.txt").exists()


def test_checkpoint_command(tmp_path):
    runs = tmp_path / "runs"
    pack = checkpointed(tmp_path)
    cli = CliRunner()
    started = cli.invoke(app, ["run", str(pack), "--run-id", "c", "-i", "plan=good", "--runs-root", str(runs), "-q"])
    assert started.exit_code == 7, started.output
    assert "agent-forge checkpoint c --reviewer" in started.output

    # the final-approval command does not apply to a checkpoint, and a checkpoint needs a name
    assert cli.invoke(app, ["approve", "c", "--reviewer", "dana", "--runs-root", str(runs)]).exit_code == 1
    assert cli.invoke(app, ["checkpoint", "c", "--reviewer", " ", "--runs-root", str(runs)]).exit_code == 1
    wrong = cli.invoke(app, ["checkpoint", "c", "--reviewer", "dana", "--node", "draft", "--runs-root", str(runs)])
    assert wrong.exit_code == 1 and "not a waiting checkpoint" in wrong.output

    # a workspace edited while the run waits is not what the gates checked
    (runs / "c/workspace/draft.txt").write_text("edited by hand")
    dirty = cli.invoke(app, ["checkpoint", "c", "--reviewer", "dana", "--runs-root", str(runs)])
    assert dirty.exit_code == 1 and "workspace changed" in dirty.output
    (runs / "c/workspace/draft.txt").write_text("good")

    ok = cli.invoke(app, ["checkpoint", "c", "--reviewer", "dana", "--note", "fine", "--runs-root", str(runs), "-q"])
    assert ok.exit_code == 0, ok.output
    state = json.loads((runs / "c/state.json").read_text())
    assert state["status"] == "ACCEPTED" and state["checkpoints"]["check"]["note"] == "fine"
    assert (runs / "c/workspace/final.txt").read_text() == "good"
    again = cli.invoke(app, ["checkpoint", "c", "--reviewer", "dana", "--runs-root", str(runs)])
    assert again.exit_code == 1 and "not waiting at a checkpoint" in again.output

    cli.invoke(app, ["run", str(pack), "--run-id", "d", "-i", "plan=good", "--runs-root", str(runs), "-q"])
    no = cli.invoke(app, ["checkpoint", "d", "--reviewer", "dana", "--reject", "--note", "no", "--runs-root", str(runs)])
    assert no.exit_code == 4 and json.loads((runs / "d/state.json").read_text())["status"] == "REJECTED"


# --------------------------------------------------------------------------- #
# verified_brief: the fidelity review
# --------------------------------------------------------------------------- #

RULES = __import__("sys").modules[resolve_callable("evals/rules.py:words", PACK).__module__]
REVIEW = __import__("sys").modules[resolve_callable("evals/verify_review.py:gate", PACK).__module__]
QUOTE = "The auditor's restated FY2025 revenue for Northwind Robotics is $41.7 million."
SHORT = "The auditor's FY2025 revenue for Northwind Robotics is $41.7 million."


def scripted(name: str):
    return MockProvider(resolve_callable(f"eval_suite/responders.py:{name}", PACK)(PACK))


def packets(text: str = SHORT) -> dict:
    return {"discover": {"claims": [{"id": "C1", "text": text, "quote": QUOTE},
                                    {"id": "C2", "text": "A verbatim claim sentence.", "quote": "A verbatim claim sentence."}]},
            "challenge": {"claims": []}}


def review(*verdicts: dict) -> dict:
    findings = [{"target_node": v["node"], "location": f"claims/{v['claim_id']}", "problem": "x"}
                for v in verdicts if v["verdict"] == "distorts"]
    return {"verdicts": list(verdicts), "findings": findings}


def verdict(v: str, dropped: str = "", claim_id: str = "C1", node_id: str = "discover") -> dict:
    return {"node": node_id, "claim_id": claim_id, "verdict": v, "dropped": dropped}


def codes(defects) -> list[str]:
    return sorted(d.code for d in defects)


def test_the_review_gate_checks_the_reviewer():
    check = lambda out, text=SHORT: codes(REVIEW.check(out, packets(text), RULES))
    assert check(review(verdict("distorts", "restated"))) == []
    assert check(review()) == ["REVIEW_INCOMPLETE"], "a shortened claim cannot be skipped"
    assert check(review(verdict("faithful"))) == ["REVIEW_MISSED_QUALIFIER"], "a dropped qualifier cannot be waved through"
    assert check(review(verdict("distorts", "according to rumours"))) == ["FINDING_NOT_GROUNDED"], "not in the quote"
    assert check(review(verdict("distorts", "FY2025 revenue"))) == ["FINDING_NOT_GROUNDED"], "still in the claim"
    assert check(review(verdict("distorts", ""))) == ["FINDING_NOT_GROUNDED"]
    assert check(review(verdict("distorts", "restated"), verdict("faithful", claim_id="C2"))) == ["REVIEW_UNKNOWN_CLAIM"], \
        "a verbatim claim is not up for review"
    assert check(review(verdict("distorts", "restated"), verdict("distorts", "restated"))) == ["REVIEW_DUPLICATE"]
    assert check({"verdicts": [verdict("distorts", "restated")], "findings": []}) == ["FINDINGS_MISMATCH"]
    assert check("nonsense") == ["SCHEMA_INVALID"]
    # a shortening that drops no listed word is the reviewer's call either way
    harmless = QUOTE.rstrip(".")
    assert check(review(verdict("faithful")), harmless) == []
    assert check(review(verdict("distorts", "invented")), harmless) == ["FINDING_NOT_GROUNDED"]


def test_qualifier_rule():
    assert RULES.dropped_qualifiers(SHORT, QUOTE) == ["restated"]
    assert RULES.dropped_qualifiers(QUOTE, QUOTE) == [] and not RULES.is_shortened(QUOTE, QUOTE + " ")
    assert RULES.dropped_qualifiers("Revenue was $5 million.", "Revenue was approximately $5 million, subject to audit.") \
        == ["approximately", "subject"]


def test_the_evidence_gate_refuses_a_rework_that_ignores_the_finding(tmp_path):
    gate = __import__("sys").modules[resolve_callable("evals/verify_claims.py:gate", PACK).__module__]
    finding = {"target_node": "discover", "location": "claims/C3", "evidence": "restated", "quote": QUOTE}
    out = {"claims": [{"id": "C7", "text": SHORT, "quote": QUOTE}]}  # renumbered, still without the word
    assert codes(gate._review_defects(out, [finding])) == ["REVIEW_FINDING_UNRESOLVED"]
    out["claims"][0]["text"] = QUOTE
    assert gate._review_defects(out, [finding]) == []
    assert gate._review_defects({"claims": []}, [finding]) == [], "dropping the quote is judged by the recall rules, not here"
    assert gate._review_defects(out, []) == []
    ctx = HookContext(event=HookEvent.PRE_STOP, node_id="discover", output={"question": "q"}, extra={"review_findings": [finding]})
    assert ctx.extra["review_findings"]


async def test_a_claim_that_loses_a_qualifier_is_sent_back_and_restored(tmp_path):
    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, run_id="r", provider=scripted("drop_qualifier_once"))
    assert r.status == "ACCEPTED", r.reason
    assert {k: v["attempts"] for k, v in r.nodes.items()} == {"discover": 2, "challenge": 1, "review": 2, "synthesize": 1}
    store = RunStore.open(tmp_path, "r")
    first = json.loads(attempt_output_path(store, "discover", 1).read_text())
    final = store.load_node_output("discover")
    assert all(c["text"] == c["quote"] for c in final["claims"]), "the reworked packet is verbatim again"
    assert any(c["text"] == SHORT for c in first["claims"]), "attempt 1 passed every evidence check without 'restated'"
    assert store.get_node("discover")["attempts"][0]["decision"] == "allow"
    brief = (r.run_dir / "workspace/brief.md").read_text()
    assert QUOTE in brief and SHORT not in brief
    history = store.get_node("review")["review_history"]
    assert [sum(len(v) for v in h["blocking"].values()) for h in history] == [1, 0]
    assert history[0]["blocking"]["discover"][0]["evidence"] == "restated"
    # the reviewer's objection did not blacklist the quote for the author
    blacklisted = [d for d in DecisionLog(r.run_dir).read(node_id="discover") if d["source"] == "worker" and d["kind"] == "rejected"]
    assert blacklisted == []
    assert len(MemoryStore(tmp_path / "_memory").list()) == 2 and store.verify_trace()[0]


async def test_the_author_is_told_a_reviewer_sent_the_work_back_not_that_a_gate_failed(tmp_path):
    inner = resolve_callable("eval_suite/responders.py:drop_qualifier_once", PACK)(PACK)
    prompts: list[str] = []

    def recording(model, messages, params):
        prompts.append(messages[-1]["content"])
        return inner(model, messages, params)

    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, provider=MockProvider(recording))
    assert r.status == "ACCEPTED"
    rework = [p for p in prompts if "REWORK ORDER" in p]
    assert len(rework) == 1 and "[REVIEW_FINDING] at claims/C3" in rework[0] and '"restated"' in rework[0]
    assert "rejected by the deterministic checker" not in rework[0] and "rejected_earlier" not in rework[0]
    reviews = [p for p in prompts if "TASK: review_fidelity" in p]
    assert len(reviews) == 1, "after the rework every claim is verbatim again, so the second review asks the model nothing"
    assert "OBJECTIVE: Judge whether each shortened claim" in reviews[0], "the delegation brief is in the prompt"
    assert Q not in reviews[0] and "sources" not in RULES.parse_task_block(reviews[0]), "no question, no sources: a clean context"


async def test_an_author_who_never_restores_the_word_is_stopped(tmp_path):
    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, provider=scripted("drop_qualifier_always"))
    assert r.status in ("BLOCKED", "EXHAUSTED") and not (r.run_dir / "workspace/brief.md").exists()
    assert {d["code"] for d in r.nodes["discover"]["defects"]} == {"REVIEW_FINDING_UNRESOLVED"}
    assert r.nodes["synthesize"]["status"] == "SKIPPED" and MemoryStore(tmp_path / "_memory").list() == []


async def test_a_rubber_stamp_reviewer_does_not_pass_its_own_gate(tmp_path):
    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, provider=scripted("rubber_stamp_reviewer_always"))
    assert r.status in ("BLOCKED", "EXHAUSTED") and not (r.run_dir / "workspace/brief.md").exists()
    assert {d["code"] for d in r.nodes["review"]["defects"]} == {"REVIEW_MISSED_QUALIFIER"}
    assert r.nodes["discover"]["attempts"] == 1, "the author was never asked: the reviewer failed, not the review"


async def test_an_invented_finding_never_reaches_the_author(tmp_path):
    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, provider=scripted("reviewer_invents_finding_once"))
    assert r.status == "ACCEPTED" and r.nodes["discover"]["attempts"] == 1 and r.nodes["review"]["attempts"] == 2
    assert "review.rework" not in kinds(r.run_dir, "review.")


async def test_verbatim_claims_need_no_review_call_and_the_package_says_who_reviewed(tmp_path):
    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path)
    assert r.status == "ACCEPTED"
    calls = [e for e in read_trace(r.run_dir / "trace.jsonl") if e["kind"] == "llm.call" and e.get("node_id") == "review"]
    assert calls == [], "claims identical to their quotes leave nothing to judge"
    out = RunStore.open(tmp_path, r.run_id).load_node_output("review")
    assert out["reviewed"] == 0 and out["verbatim"] > 0 and out["findings"] == []
    twin = json.loads((r.run_dir / "approval_package.json").read_text())["team"]
    assert twin["reviews"]["review"]["distinct_model"] is True and set(twin["briefs"]) == {"discover", "challenge", "review", "synthesize"}


async def test_in_host_mode_the_reviewer_is_the_same_model_and_the_package_says_so(tmp_path):
    r = await run_workflow(PACK, {"question": Q}, runs_root=tmp_path, host=True)
    assert r.status == "AWAITING_MODEL"
    info = json.loads((r.run_dir / "state.json").read_text())["reviews"]["review"]
    assert info["distinct_model"] is False and info["model"] == "host assistant"
    assert "one assistant may have seen both" in (r.run_dir / "approval_package.md").read_text()
