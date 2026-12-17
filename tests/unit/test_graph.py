"""Unit tests for runtime/graph.py - offline, real RunStore on tmp_path."""
from __future__ import annotations

import asyncio
import itertools
from collections import Counter
from typing import Any

import pytest
from pydantic import BaseModel

from agent_forge.runtime.graph import (
    EDGE_SCHEMA_INVALID,
    Graph,
    GraphError,
    GraphNode,
    GraphResult,
    GraphRunner,
    NodeOutcome,
)
from agent_forge.runtime.state import RunStore, read_trace, verify_trace


class Packet(BaseModel):
    value: int
    note: str = ""


class Abort(BaseException):
    """Simulates a hard crash (not an Exception, so the runner must not swallow it)."""


@pytest.fixture
def store(tmp_path) -> RunStore:
    return RunStore.create(tmp_path / "runs", "r1")


class Calls:
    """Builds node fns that count calls and record the inputs they saw."""

    def __init__(self) -> None:
        self.count: Counter[str] = Counter()
        self.seen: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []

    def fn(self, name: str, compute=None):
        async def _fn(node_inputs: dict[str, Any]) -> Any:
            self.count[name] += 1
            self.seen[name] = node_inputs
            self.order.append(name)
            result = compute(node_inputs) if compute else name
            if asyncio.iscoroutine(result):
                result = await result
            return result

        return _fn


def diamond(calls: Calls, **overrides) -> Graph:
    """a -> (b, c) -> d"""
    fns = {
        "a": calls.fn("a", lambda i: {"q": i["inputs"].get("q")}),
        "b": calls.fn("b", lambda i: {"b_of": i["a"]["q"]}),
        "c": calls.fn("c", lambda i: {"c_of": i["a"]["q"]}),
        "d": calls.fn("d", lambda i: {"merged": [i["b"], i["c"]]}),
    }
    fns.update(overrides)
    return Graph(
        [
            GraphNode("a", fns["a"]),
            GraphNode("b", fns["b"], depends_on=["a"]),
            GraphNode("c", fns["c"], depends_on=["a"]),
            GraphNode("d", fns["d"], depends_on=["b", "c"]),
        ]
    )


def kinds(store: RunStore) -> list[str]:
    return [e["kind"] for e in read_trace(store.trace_path)]


# ---- structure ------------------------------------------------------------ #


def test_duplicate_id_rejected():
    g = Graph()
    g.add(GraphNode("a", Calls().fn("a")))
    with pytest.raises(GraphError, match="duplicate"):
        g.add(GraphNode("a", Calls().fn("a")))


def test_reserved_inputs_id_rejected():
    with pytest.raises(GraphError, match="reserved"):
        Graph([GraphNode("inputs", Calls().fn("x"))])


def test_unknown_dependency():
    g = Graph([GraphNode("a", Calls().fn("a"), depends_on=["ghost"])])
    with pytest.raises(GraphError, match="unknown node 'ghost'"):
        g.validate()


def test_cycle_reports_path():
    c = Calls()
    g = Graph(
        [
            GraphNode("root", c.fn("root")),
            GraphNode("a", c.fn("a"), depends_on=["root", "c"]),
            GraphNode("b", c.fn("b"), depends_on=["a"]),
            GraphNode("c", c.fn("c"), depends_on=["b"]),
        ]
    )
    with pytest.raises(GraphError) as err:
        g.validate()
    msg = str(err.value)
    assert "cycle" in msg
    path = msg.split(": ", 1)[1].split(" -> ")
    assert path[0] == path[-1] and set(path) == {"a", "b", "c"}
    for src, dst in itertools.pairwise(path):  # every hop is a real edge src -> dst
        assert src in g.nodes[dst].depends_on


def test_self_dependency_is_a_cycle():
    g = Graph([GraphNode("a", Calls().fn("a"), depends_on=["a"])])
    with pytest.raises(GraphError, match="a -> a"):
        g.validate()


async def test_run_validates_graph(store):
    g = Graph([GraphNode("a", Calls().fn("a"), depends_on=["nope"])])
    with pytest.raises(GraphError):
        await GraphRunner(store).run(g, {})


def test_topological_layers():
    g = diamond(Calls())
    assert g.topological_layers() == [["a"], ["b", "c"], ["d"]]
    assert g.descendants("b") == {"d"} and g.descendants("a") == {"b", "c", "d"}


def test_to_mermaid():
    c = Calls()
    g = Graph([GraphNode("find-evidence", c.fn("x")), GraphNode("end", c.fn("y"), depends_on=["find-evidence"])])
    text = g.to_mermaid()
    lines = text.splitlines()
    assert lines[0] == "flowchart TD"
    assert '    find_evidence["find-evidence"]' in lines
    assert '    n1_end["end"]' in lines  # "end" is a Mermaid keyword and must not be a bare id
    assert "    find_evidence --> n1_end" in lines

    styled = g.to_mermaid({"find-evidence": "ok", "end": "failed"}, direction="LR")
    assert styled.startswith("flowchart LR")
    assert "find-evidence<br/>ok" in styled
    assert "class n1_end failed" in styled and "classDef failed" in styled


# ---- execution ------------------------------------------------------------ #


async def test_diamond_fan_out_fan_in(store):
    c = Calls()
    result = await GraphRunner(store).run(diamond(c), {"q": "why"})
    assert isinstance(result, GraphResult)
    assert result.status == "ok"
    assert c.order[0] == "a" and c.order[-1] == "d" and set(c.order[1:3]) == {"b", "c"}
    assert c.seen["a"] == {"inputs": {"q": "why"}}
    assert c.seen["b"] == {"inputs": {"q": "why"}, "a": {"q": "why"}}
    assert c.seen["d"] == {"inputs": {"q": "why"}, "b": {"b_of": "why"}, "c": {"c_of": "why"}}
    assert result.output("d") == {"merged": [{"b_of": "why"}, {"c_of": "why"}]}
    assert sorted(result.executed) == ["a", "b", "c", "d"]
    assert result.reused == [] and result.skipped == []
    assert store.load_node_output("d") == result.output("d")
    with pytest.raises(KeyError):
        result.output("zzz")


async def test_branches_overlap_in_time(store):
    """b waits for c to start and c waits for b to start: only passes if they run concurrently."""
    started = {"b": asyncio.Event(), "c": asyncio.Event()}

    def branch(me: str, other: str):
        async def compute(_inputs):
            started[me].set()
            await asyncio.wait_for(started[other].wait(), timeout=2)
            return me

        return compute

    c = Calls()
    g = diamond(c, b=c.fn("b", branch("b", "c")), c=c.fn("c", branch("c", "b")))
    result = await GraphRunner(store).run(g, {"q": 1})
    assert result.status == "ok"


async def test_ready_node_not_delayed_by_slow_sibling(store):
    """Event-driven, not layer-by-layer: fast's child finishes while slow (same layer as fast) still runs."""
    release_slow = asyncio.Event()
    c = Calls()

    async def slow(_i):
        await asyncio.wait_for(release_slow.wait(), timeout=2)
        return "slow"

    async def child(_i):
        release_slow.set()  # slow can only finish after the child of its sibling has run
        return "child"

    g = Graph(
        [
            GraphNode("slow", c.fn("slow", slow)),
            GraphNode("fast", c.fn("fast")),
            GraphNode("child", c.fn("child", child), depends_on=["fast"]),
        ]
    )
    result = await GraphRunner(store).run(g, {})
    assert result.status == "ok"
    assert result.executed.index("child") < result.executed.index("slow")


async def test_max_parallel_respected(store):
    active = peak = 0

    async def work(_i):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        for _ in range(5):
            await asyncio.sleep(0)
        active -= 1
        return 1

    g = Graph([GraphNode(f"n{i}", work) for i in range(8)])
    result = await GraphRunner(store, max_parallel=2).run(g, {})
    assert result.status == "ok" and len(result.executed) == 8
    assert peak == 2


async def test_max_parallel_one_is_sequential(store):
    active = peak = 0

    async def work(_i):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1

    await GraphRunner(store, max_parallel=1).run(Graph([GraphNode(f"n{i}", work) for i in range(4)]), {})
    assert peak == 1
    with pytest.raises(ValueError):
        GraphRunner(store, max_parallel=0)


async def test_plain_and_model_return_values(store):
    async def model(_i):
        return Packet(value=3)

    async def none(_i):
        return None

    g = Graph([GraphNode("m", model), GraphNode("n", none)])
    result = await GraphRunner(store).run(g, {})
    assert result.outcomes["m"] == NodeOutcome(status="ok", output={"value": 3, "note": ""})
    assert result.outcomes["n"].status == "ok" and result.output("n") is None
    # a None output is still a persisted, reusable result
    again = await GraphRunner(store).run(g, {})
    assert sorted(again.reused) == ["m", "n"]


# ---- caching / invalidation ------------------------------------------------ #


async def test_second_run_reuses_everything(store):
    c = Calls()
    g = diamond(c)
    first = await GraphRunner(store).run(g, {"q": "x"})
    second = await GraphRunner(store).run(g, {"q": "x"})
    assert c.count == {"a": 1, "b": 1, "c": 1, "d": 1}
    assert second.status == "ok" and second.executed == []
    assert sorted(second.reused) == ["a", "b", "c", "d"]
    assert second.output("d") == first.output("d")
    assert second.output_hashes == first.output_hashes
    assert kinds(store).count("node.reused") == 4


def _keyed_graph(c: Calls) -> Graph:
    """a(reads x) -> a2 ;  b(reads y) -> b2 ;  (a2, b2) -> join"""
    return Graph(
        [
            GraphNode("a", c.fn("a", lambda i: i["inputs"]["x"]), input_keys=["x"]),
            GraphNode("a2", c.fn("a2", lambda i: f"a2:{i['a']}"), depends_on=["a"], input_keys=[]),
            GraphNode("b", c.fn("b", lambda i: i["inputs"]["y"]), input_keys=["y"]),
            GraphNode("b2", c.fn("b2", lambda i: f"b2:{i['b']}"), depends_on=["b"], input_keys=[]),
            GraphNode("join", c.fn("join", lambda i: [i["a2"], i["b2"]]), depends_on=["a2", "b2"], input_keys=[]),
        ]
    )


async def test_input_keys_selective_invalidation(store):
    c = Calls()
    g = _keyed_graph(c)
    await GraphRunner(store).run(g, {"x": 1, "y": 1})
    assert c.seen["a"] == {"inputs": {"x": 1}}  # only the declared keys are passed
    assert c.seen["a2"]["inputs"] == {}

    result = await GraphRunner(store).run(g, {"x": 2, "y": 1})
    assert sorted(result.executed) == ["a", "a2", "join"]
    assert sorted(result.reused) == ["b", "b2"]
    assert c.count == {"a": 2, "a2": 2, "join": 2, "b": 1, "b2": 1}
    assert result.output("join") == ["a2:2", "b2:1"]

    # an input nobody declared invalidates nothing
    result = await GraphRunner(store).run(g, {"x": 2, "y": 1, "unrelated": "noise"})
    assert result.executed == []


async def test_without_input_keys_any_input_change_invalidates(store):
    c = Calls()
    g = diamond(c)
    await GraphRunner(store).run(g, {"q": 1})
    result = await GraphRunner(store).run(g, {"q": 1, "extra": True})
    assert sorted(result.executed) == ["a", "b", "c", "d"]


async def test_early_cutoff_identical_upstream_output(store):
    c = Calls()

    def build() -> Graph:
        return Graph(
            [
                # output ignores the casing of the input -> identical output for "Hello" and "HELLO"
                GraphNode("norm", c.fn("norm", lambda i: i["inputs"]["text"].lower()), input_keys=["text"]),
                GraphNode("down", c.fn("down", lambda i: len(i["norm"])), depends_on=["norm"], input_keys=[]),
                GraphNode("leaf", c.fn("leaf", lambda i: i["down"] + 1), depends_on=["down"], input_keys=[]),
            ]
        )

    await GraphRunner(store).run(build(), {"text": "Hello"})
    result = await GraphRunner(store).run(build(), {"text": "HELLO"})
    assert result.executed == ["norm"]
    assert sorted(result.reused) == ["down", "leaf"]
    assert c.count == {"norm": 2, "down": 1, "leaf": 1}

    # and a genuinely different output cuts through
    result = await GraphRunner(store).run(build(), {"text": "Hello!!"})
    assert result.executed == ["norm", "down", "leaf"]


async def test_version_bump_invalidates_node(store):
    c = Calls()

    def build(version: str) -> Graph:
        return Graph(
            [
                GraphNode("a", c.fn("a", lambda i: "same"), version=version),
                GraphNode("b", c.fn("b"), depends_on=["a"]),
            ]
        )

    await GraphRunner(store).run(build("1"), {})
    result = await GraphRunner(store).run(build("2"), {})
    assert result.executed == ["a"] and result.reused == ["b"]  # early cutoff again


async def test_force(store):
    c = Calls()
    box = {"b": "one"}
    g = diamond(c, b=c.fn("b", lambda i: box["b"]))
    runner = GraphRunner(store)
    await runner.run(g, {"q": 1})

    # forced node re-runs; identical output -> dependents reused
    result = await runner.run(g, {"q": 1}, force={"b"})
    assert result.executed == ["b"] and sorted(result.reused) == ["a", "c", "d"]

    # forced node now yields a different output -> its dependent re-runs, sibling does not
    box["b"] = "two"
    result = await runner.run(g, {"q": 1}, force={"b"})
    assert result.executed == ["b", "d"] and sorted(result.reused) == ["a", "c"]
    assert c.count == {"a": 1, "b": 3, "c": 1, "d": 2}

    with pytest.raises(GraphError, match="unknown"):
        await runner.run(g, {"q": 1}, force={"zzz"})


async def test_missing_or_tampered_output_is_not_reused(store):
    c = Calls()
    g = diamond(c)
    runner = GraphRunner(store)
    await runner.run(g, {"q": 1})

    (store.nodes_dir / "b.json").unlink()
    assert runner.stale_nodes(g, {"q": 1}) == {"b", "d"}
    result = await runner.run(g, {"q": 1})
    assert result.executed == ["b"]  # same output regenerated -> d reused

    store.save_node_output("c", {"c_of": "tampered"})
    result = await runner.run(g, {"q": 1})
    assert result.executed == ["c"]
    assert store.load_node_output("c") == {"c_of": 1}


async def test_stale_nodes(store):
    c = Calls()
    g = _keyed_graph(c)
    runner = GraphRunner(store)
    everything = {"a", "a2", "b", "b2", "join"}
    assert runner.stale_nodes(g, {"x": 1, "y": 1}) == everything

    await runner.run(g, {"x": 1, "y": 1})
    assert runner.stale_nodes(g, {"x": 1, "y": 1}) == set()
    assert runner.stale_nodes(g, {"x": 1, "y": 1, "other": 9}) == set()
    assert runner.stale_nodes(g, {"x": 1, "y": 5}) == {"b", "b2", "join"}
    assert runner.stale_nodes(g, {"x": 1, "y": 1}, force={"a2"}) == {"a2", "join"}
    assert c.count["a"] == 1  # stale_nodes never executes anything


# ---- failure handling ------------------------------------------------------ #


async def test_failed_node_skips_only_dependents(store):
    c = Calls()

    async def bad(_i):
        return NodeOutcome(status="failed", detail={"error": "no evidence"})

    g = Graph(
        [
            GraphNode("a", c.fn("a")),
            GraphNode("bad", bad, depends_on=["a"]),
            GraphNode("after_bad", c.fn("after_bad"), depends_on=["bad"]),
            GraphNode("deep", c.fn("deep"), depends_on=["after_bad"]),
            GraphNode("ok_branch", c.fn("ok_branch"), depends_on=["a"]),
            GraphNode("ok_leaf", c.fn("ok_leaf"), depends_on=["ok_branch"]),
        ]
    )
    result = await GraphRunner(store).run(g, {})
    assert result.status == "failed"
    assert result.outcomes["bad"].status == "failed"
    assert result.outcomes["bad"].detail == {"error": "no evidence"}
    assert sorted(result.skipped) == ["after_bad", "deep"]
    assert result.outcomes["after_bad"].detail["blocked_by"] == "bad"
    assert result.outcomes["deep"].detail["blocked_by"] == "after_bad"
    assert result.outcomes["ok_leaf"].status == "ok"
    assert c.count["after_bad"] == 0 and c.count["deep"] == 0 and c.count["ok_leaf"] == 1

    skipped = [e for e in read_trace(store.trace_path) if e["kind"] == "node.skipped"]
    assert {(e["node_id"], e["blocked_by"]) for e in skipped} == {("after_bad", "bad"), ("deep", "after_bad")}
    assert store.get_node("after_bad")["graph_status"] == "skipped"
    assert store.get_node("bad")["graph_status"] == "failed"
    assert store.get_node("bad")["output_hash"] is None


async def test_blocked_propagates_to_overall(store):
    c = Calls()

    async def blocked(_i):
        return NodeOutcome(status="blocked", output={"partial": True}, detail={"reason": "awaiting approval"})

    async def failed(_i):
        return NodeOutcome(status="failed")

    g = Graph(
        [
            GraphNode("gate", blocked),
            GraphNode("after", c.fn("after"), depends_on=["gate"]),
            GraphNode("broken", failed),
            GraphNode("fine", c.fn("fine")),
        ]
    )
    result = await GraphRunner(store).run(g, {})
    assert result.status == "blocked"  # blocked outranks failed
    assert result.skipped == ["after"]
    assert result.output("gate") == {"partial": True}
    assert result.outcomes["fine"].status == "ok"
    assert read_trace(store.trace_path)[-1]["status"] == "blocked"


async def test_failed_node_reattempted_then_downstream_runs(store):
    c = Calls()
    healthy = {"on": False}

    async def flaky(_i):
        c.count["flaky"] += 1
        if not healthy["on"]:
            return NodeOutcome(status="failed", detail={"error": "upstream 503"})
        return "data"

    g = Graph(
        [
            GraphNode("a", c.fn("a")),
            GraphNode("flaky", flaky, depends_on=["a"]),
            GraphNode("down", c.fn("down", lambda i: i["flaky"].upper()), depends_on=["flaky"]),
        ]
    )
    runner = GraphRunner(store)
    first = await runner.run(g, {})
    assert first.status == "failed" and first.skipped == ["down"]
    assert runner.stale_nodes(g, {}) == {"flaky", "down"}

    # same inputs, still failing: re-attempted, never reused
    await runner.run(g, {})
    assert c.count["flaky"] == 2

    healthy["on"] = True
    third = await runner.run(g, {})
    assert third.status == "ok"
    assert third.reused == ["a"] and third.executed == ["flaky", "down"]
    assert third.output("down") == "DATA"
    assert c.count == {"a": 1, "flaky": 3, "down": 1}


async def test_exception_in_fn_becomes_failed(store):
    c = Calls()

    async def boom(_i):
        raise RuntimeError("kaput")

    g = Graph([GraphNode("boom", boom), GraphNode("next", c.fn("next"), depends_on=["boom"]), GraphNode("solo", c.fn("solo"))])
    result = await GraphRunner(store).run(g, {})
    assert result.status == "failed"
    assert result.outcomes["boom"].status == "failed"
    assert result.outcomes["boom"].detail["error"] == "RuntimeError: kaput"
    assert result.skipped == ["next"] and result.outcomes["solo"].status == "ok"


async def test_typed_edge_validates_and_normalises(store):
    c = Calls()

    async def produce(_i):
        return {"value": "42"}  # coercible -> normalised to int, default filled in

    g = Graph(
        [
            GraphNode("p", produce, output_model=Packet),
            GraphNode("use", c.fn("use", lambda i: i["p"]["value"] + 1), depends_on=["p"]),
        ]
    )
    result = await GraphRunner(store).run(g, {})
    assert result.output("p") == {"value": 42, "note": ""}
    assert store.load_node_output("p") == {"value": 42, "note": ""}
    assert result.output("use") == 43


async def test_typed_edge_validation_failure(store):
    c = Calls()

    async def produce(_i):
        return NodeOutcome(status="ok", output={"value": "not a number"})

    g = Graph(
        [
            GraphNode("p", produce, output_model=Packet),
            GraphNode("use", c.fn("use"), depends_on=["p"]),
            GraphNode("other", c.fn("other")),
        ]
    )
    result = await GraphRunner(store).run(g, {})
    assert result.status == "failed"
    detail = result.outcomes["p"].detail
    assert detail["code"] == EDGE_SCHEMA_INVALID == "EDGE_SCHEMA_INVALID"
    assert "Packet" in detail["error"] and detail["errors"][0]["loc"] == ["value"]
    assert result.skipped == ["use"] and c.count["use"] == 0
    assert result.outcomes["other"].status == "ok"
    assert store.get_node("p")["graph_detail"]["code"] == EDGE_SCHEMA_INVALID


async def test_cancellation_propagates_and_cancels_children(store):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang(_i):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.create_task(GraphRunner(store).run(Graph([GraphNode("hang", hang)]), {}))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()
    assert store.get_node("hang")["graph_status"] == "running"  # never marked ok -> re-runs on resume


# ---- crash-resume ---------------------------------------------------------- #


async def test_crash_resume_reexecutes_only_unfinished(store, tmp_path):
    c = Calls()
    crash = {"on": True}
    c_started = asyncio.Event()

    async def b_compute(_i):
        await asyncio.wait_for(c_started.wait(), timeout=2)  # make sure c is mid-flight when we die
        if crash["on"]:
            raise Abort("power cut")
        return "b"

    async def c_compute(_i):
        c_started.set()
        if crash["on"]:
            await asyncio.Event().wait()  # in flight forever; cancelled by the abort
        return "c"

    def build() -> Graph:
        return diamond(c, b=c.fn("b", b_compute), c=c.fn("c", c_compute), d=c.fn("d", lambda i: i["b"] + i["c"]))

    with pytest.raises(Abort):
        await GraphRunner(store).run(build(), {"q": 1})
    assert c.count == {"a": 1, "b": 1, "c": 1}
    assert store.get_node("a")["graph_status"] == "ok"
    assert store.get_node("b")["graph_status"] == "running"
    assert store.get_node("c")["graph_status"] == "running"
    assert store.get_node("d") is None
    assert read_trace(store.trace_path)[-1]["status"] == "aborted"

    # a new process: fresh store object on the same directory, fresh runner
    crash["on"] = False
    reopened = RunStore.open(tmp_path / "runs", "r1")
    runner = GraphRunner(reopened)
    assert runner.stale_nodes(build(), {"q": 1}) == {"b", "c", "d"}
    result = await runner.run(build(), {"q": 1})
    assert result.status == "ok"
    assert result.reused == ["a"] and sorted(result.executed) == ["b", "c", "d"]
    assert c.count == {"a": 1, "b": 2, "c": 2, "d": 1}
    assert result.output("d") == "bc"
    assert verify_trace(reopened.trace_path)[0]


# ---- shared node record / trace -------------------------------------------- #


async def test_foreign_record_keys_survive(store):
    """The loop layer writes status/attempts/defects into the same record; we must not clobber them."""

    async def looped(_i):
        store.set_node("a", status="ACCEPTED", attempts=2, reason="accepted", defects=[])
        return "out"

    store.set_node("a", status="RUNNING", owner="loop")
    g = Graph([GraphNode("a", looped)])
    await GraphRunner(store).run(g, {})
    rec = store.get_node("a")
    assert rec["status"] == "ACCEPTED" and rec["attempts"] == 2 and rec["reason"] == "accepted"
    assert rec["owner"] == "loop" and rec["defects"] == []
    assert rec["graph_status"] == "ok" and rec["graph_detail"] == {}
    assert rec["input_hash"] and rec["output_hash"] and rec["finished_at"]

    # reuse leaves the record alone too
    result = await GraphRunner(store).run(g, {})
    assert result.reused == ["a"]
    assert store.get_node("a") == rec


async def test_trace_events(store):
    c = Calls()
    await GraphRunner(store).run(diamond(c), {"q": 1})
    events = read_trace(store.trace_path)
    assert events[0]["kind"] == "graph.start"
    assert events[0]["nodes"] == ["a", "b", "c", "d"]
    assert events[0]["layers"] == [["a"], ["b", "c"], ["d"]]
    assert events[-1]["kind"] == "graph.end"
    assert events[-1]["status"] == "ok" and sorted(events[-1]["executed"]) == ["a", "b", "c", "d"]
    assert events[-1]["reused"] == [] and events[-1]["skipped"] == []
    ends = [e for e in events if e["kind"] == "node.end"]
    assert len(ends) == 4 and kinds(store).count("node.start") == 4
    for e in ends:
        assert e["status"] == "ok" and e["duration_ms"] >= 0 and len(e["output_hash"]) == 64


async def test_custom_tracer_is_used(store):
    class ListTracer:
        def __init__(self):
            self.events = []

        def emit(self, kind, **data):
            self.events.append((kind, data))

    tracer = ListTracer()
    await GraphRunner(store, tracer=tracer).run(Graph([GraphNode("a", Calls().fn("a"))]), {})
    assert [k for k, _ in tracer.events] == ["graph.start", "node.start", "node.end", "graph.end"]
    assert read_trace(store.trace_path) == []
