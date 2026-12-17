"""Layer 5: a small asyncio DAG runner with selective invalidation and early cutoff.

Design notes
------------
* Scheduling is event-driven: a node starts the moment its last dependency
  finishes (no layer barriers), bounded by a semaphore of ``max_parallel``.
* Every node has an ``input_hash`` built from its version, the run inputs it can
  see and the *output hashes* of its dependencies. A node whose stored record is
  ``ok`` with the same ``input_hash`` (and whose persisted output is intact) is
  reused. Because the key is made of dependency output hashes rather than "did
  the dependency run", an upstream re-run that reproduces the same output does
  not invalidate anything downstream (early cutoff).
* Each node is persisted the moment it finishes, so a crashed run resumes by
  re-executing only the nodes that never reached ``ok``.
* The node record in state.json is shared with other layers (the bounded loop
  writes ``status``, ``attempts``, ``defects``...). This module only ever writes
  the keys in ``RECORD_KEYS`` and never deletes anything.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from .state import RunStore, now_iso, stable_hash
from .types import Tracer

__all__ = [
    "EDGE_SCHEMA_INVALID",
    "RECORD_KEYS",
    "Graph",
    "GraphError",
    "GraphNode",
    "GraphResult",
    "GraphRunner",
    "NodeOutcome",
]

NodeStatus = Literal["ok", "failed", "blocked", "skipped"]

EDGE_SCHEMA_INVALID = "EDGE_SCHEMA_INVALID"

#: The only keys this layer writes into a node record (store.set_node merges).
RECORD_KEYS = ("graph_status", "input_hash", "output_hash", "graph_detail", "finished_at")

_VALID_STATUSES = ("ok", "failed", "blocked", "skipped")


class GraphError(ValueError):
    """Structural problem with a graph: duplicate id, unknown dependency, cycle, unknown forced node."""


@dataclass
class NodeOutcome:
    status: NodeStatus
    output: Any = None
    detail: dict[str, Any] = field(default_factory=dict)


NodeFn = Callable[[dict[str, Any]], Awaitable[Any]]


@dataclass
class GraphNode:
    id: str
    fn: NodeFn
    depends_on: list[str] = field(default_factory=list)
    output_model: type[BaseModel] | None = None
    version: str = "1"
    #: When set, only these run-input keys are passed under "inputs" and feed the input hash.
    input_keys: list[str] | None = None


@dataclass
class GraphResult:
    status: Literal["ok", "failed", "blocked"]
    outcomes: dict[str, NodeOutcome]
    executed: list[str] = field(default_factory=list)  # fn was called this run (completion order)
    reused: list[str] = field(default_factory=list)  # served from the store, fn not called
    skipped: list[str] = field(default_factory=list)  # final status "skipped"
    output_hashes: dict[str, str] = field(default_factory=dict)  # ok nodes only

    def output(self, node_id: str) -> Any:
        """Output of a node (None if it produced none). KeyError for an unknown node id."""
        return self.outcomes[node_id].output


class Graph:
    def __init__(self, nodes: Iterable[GraphNode] | None = None):
        self._nodes: dict[str, GraphNode] = {}
        for node in nodes or ():
            self.add(node)

    # ---- construction ---------------------------------------------------- #

    def add(self, node: GraphNode) -> GraphNode:
        if not isinstance(node.id, str) or not node.id:
            raise GraphError("node id must be a non-empty string")
        if node.id == "inputs":
            raise GraphError('node id "inputs" is reserved for the run inputs')
        if node.id in self._nodes:
            raise GraphError(f"duplicate node id: {node.id!r}")
        self._nodes[node.id] = node
        return node

    @property
    def nodes(self) -> dict[str, GraphNode]:
        return dict(self._nodes)

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def dependents(self) -> dict[str, list[str]]:
        """Direct dependents of every node (insertion order)."""
        out: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for node in self._nodes.values():
            for dep in dict.fromkeys(node.depends_on):
                if dep in out:
                    out[dep].append(node.id)
        return out

    def descendants(self, node_id: str) -> set[str]:
        """Transitive dependents of a node."""
        children = self.dependents()
        seen: set[str] = set()
        stack = list(children.get(node_id, ()))
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(children[cur])
        return seen

    # ---- validation ------------------------------------------------------ #

    def validate(self) -> None:
        for node in self._nodes.values():
            for dep in node.depends_on:
                if dep not in self._nodes:
                    raise GraphError(f"node {node.id!r} depends on unknown node {dep!r}")
        cycle = self._find_cycle()
        if cycle:
            raise GraphError("dependency cycle: " + " -> ".join(cycle))

    def _find_cycle(self) -> list[str] | None:
        white, grey, black = 0, 1, 2
        colour = dict.fromkeys(self._nodes, white)
        for root in self._nodes:
            if colour[root] != white:
                continue
            path = [root]
            stack = [iter(self._nodes[root].depends_on)]
            colour[root] = grey
            while stack:
                for dep in stack[-1]:
                    if colour[dep] == grey:
                        # path runs dependent -> dependency; report it in data-flow order
                        cyc = path[path.index(dep):] + [dep]
                        return list(reversed(cyc))
                    if colour[dep] == white:
                        colour[dep] = grey
                        path.append(dep)
                        stack.append(iter(self._nodes[dep].depends_on))
                        break
                else:
                    colour[path.pop()] = black
                    stack.pop()
        return None

    def topological_layers(self) -> list[list[str]]:
        """Nodes grouped by depth (for display; the runner itself is not layer-bound)."""
        self.validate()
        depth: dict[str, int] = {}

        def resolve(nid: str) -> int:
            stack = [nid]
            while stack:
                cur = stack[-1]
                if cur in depth:
                    stack.pop()
                    continue
                pending = [d for d in self._nodes[cur].depends_on if d not in depth]
                if pending:
                    stack.extend(pending)
                else:
                    depth[cur] = 1 + max((depth[d] for d in self._nodes[cur].depends_on), default=-1)
                    stack.pop()
            return depth[nid]

        layers: list[list[str]] = []
        for nid in self._nodes:
            d = resolve(nid)
            while len(layers) <= d:
                layers.append([])
            layers[d].append(nid)
        return layers

    def topological_order(self) -> list[str]:
        return [nid for layer in self.topological_layers() for nid in layer]

    # ---- rendering ------------------------------------------------------- #

    def to_mermaid(self, statuses: dict[str, str] | None = None, direction: str = "TD") -> str:
        """Mermaid flowchart of the graph. `statuses` (node id -> status) colours the nodes."""
        ids: dict[str, str] = {}
        used: set[str] = set()
        for i, nid in enumerate(self._nodes):
            safe = re.sub(r"\W", "_", nid)
            if not safe or safe[0].isdigit() or safe in used or safe.lower() in _MERMAID_RESERVED:
                safe = f"n{i}_{safe}"
            used.add(safe)
            ids[nid] = safe
        lines = [f"flowchart {direction}"]
        for nid in self._nodes:
            label = nid.replace('"', "#quot;")
            status = (statuses or {}).get(nid)
            if status:
                label += f"<br/>{status}"
            lines.append(f'    {ids[nid]}["{label}"]')
        for node in self._nodes.values():
            for dep in dict.fromkeys(node.depends_on):
                if dep in ids:
                    lines.append(f"    {ids[dep]} --> {ids[node.id]}")
        if statuses:
            seen = sorted({s for nid, s in statuses.items() if nid in ids and s in _MERMAID_STYLES})
            for status in seen:
                lines.append(f"    classDef {status} {_MERMAID_STYLES[status]}")
            for nid, status in statuses.items():
                if nid in ids and status in _MERMAID_STYLES:
                    lines.append(f"    class {ids[nid]} {status}")
        return "\n".join(lines)


_MERMAID_RESERVED = {"end", "graph", "subgraph", "flowchart", "class", "classdef", "click", "style", "default"}
_MERMAID_STYLES = {
    "ok": "fill:#d4edda,stroke:#28a745",
    "reused": "fill:#e2e3e5,stroke:#6c757d",
    "failed": "fill:#f8d7da,stroke:#dc3545",
    "blocked": "fill:#fff3cd,stroke:#d39e00",
    "skipped": "fill:#ffffff,stroke:#adb5bd,stroke-dasharray:4",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _json_default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    return str(obj)


def _normalise(output: Any) -> Any:
    """Round-trip through JSON so the value handed downstream equals what a resumed run reloads."""
    if isinstance(output, BaseModel):
        output = output.model_dump(mode="json")
    return json.loads(json.dumps(output, default=_json_default))


def _visible_inputs(node: GraphNode, inputs: dict[str, Any]) -> dict[str, Any]:
    if node.input_keys is None:
        return dict(inputs)
    return {k: inputs[k] for k in node.input_keys if k in inputs}


def _input_hash(node: GraphNode, inputs: dict[str, Any], dep_hashes: dict[str, str | None]) -> str:
    return stable_hash({"version": node.version, "inputs": _visible_inputs(node, inputs), "deps": dep_hashes})


def _overall(outcomes: dict[str, NodeOutcome]) -> Literal["ok", "failed", "blocked"]:
    statuses = {o.status for o in outcomes.values()}
    if "blocked" in statuses:
        return "blocked"
    if "failed" in statuses:
        return "failed"
    return "ok"


@dataclass
class _Run:
    graph: Graph
    inputs: dict[str, Any]
    force: set[str]
    sem: asyncio.Semaphore
    outcomes: dict[str, NodeOutcome] = field(default_factory=dict)
    output_hashes: dict[str, str] = field(default_factory=dict)
    executed: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #


class GraphRunner:
    def __init__(self, store: RunStore, tracer: Tracer | None = None, max_parallel: int = 8):
        if max_parallel < 1:
            raise ValueError("max_parallel must be >= 1")
        self.store = store
        self.tracer: Tracer = tracer if tracer is not None else store.tracer
        self.max_parallel = max_parallel

    # ---- public ---------------------------------------------------------- #

    async def run(
        self, graph: Graph, inputs: dict[str, Any], *, force: set[str] | None = None
    ) -> GraphResult:
        graph.validate()
        nodes = graph.nodes
        force = set(force or ())
        unknown = sorted(force - nodes.keys())
        if unknown:
            raise GraphError(f"cannot force unknown node(s): {', '.join(unknown)}")

        run = _Run(graph=graph, inputs=dict(inputs), force=force, sem=asyncio.Semaphore(self.max_parallel))
        self.tracer.emit(
            "graph.start", nodes=list(nodes), layers=graph.topological_layers(), force=sorted(force),
            max_parallel=self.max_parallel,
        )

        dependents = graph.dependents()
        waiting = {nid: len(set(node.depends_on)) for nid, node in nodes.items()}
        tasks: dict[asyncio.Task[None], str] = {}

        def launch(nid: str) -> None:
            task = asyncio.create_task(self._process(run, nodes[nid]), name=f"graph-node:{nid}")
            tasks[task] = nid

        for nid, count in waiting.items():
            if count == 0:
                launch(nid)
        try:
            while tasks:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    nid = tasks.pop(task)
                    task.result()  # re-raises anything _process did not convert (BaseException, store errors)
                    for child in dependents[nid]:
                        waiting[child] -= 1
                        if waiting[child] == 0:
                            launch(child)
        except BaseException as exc:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.tracer.emit(
                "graph.end", status="aborted", error=f"{type(exc).__name__}: {exc}",
                executed=run.executed, reused=run.reused, skipped=run.skipped,
            )
            raise

        status = _overall(run.outcomes)
        self.tracer.emit(
            "graph.end", status=status, executed=run.executed, reused=run.reused, skipped=run.skipped
        )
        return GraphResult(
            status=status,
            outcomes={nid: run.outcomes[nid] for nid in nodes},
            executed=run.executed,
            reused=run.reused,
            skipped=run.skipped,
            output_hashes=run.output_hashes,
        )

    def stale_nodes(
        self, graph: Graph, inputs: dict[str, Any], *, force: set[str] | None = None
    ) -> set[str]:
        """Node ids that would execute on the next run, judged from stored state only.

        Conservative: a stale upstream makes every transitive dependent stale, because its
        new output hash is unknown until it runs (early cutoff may still spare them).
        """
        nodes = graph.nodes
        force = set(force or ())
        stale: set[str] = set()
        stored: dict[str, str | None] = {}
        for nid in graph.topological_order():
            node = nodes[nid]
            rec = self.store.get_node(nid) or {}
            stored[nid] = rec.get("output_hash")
            deps = list(dict.fromkeys(node.depends_on))
            if nid in force or any(d in stale for d in deps):
                stale.add(nid)
                continue
            ihash = _input_hash(node, inputs, {d: stored[d] for d in deps})
            if self._load_reusable(nid, rec, ihash) is None:
                stale.add(nid)
        return stale

    # ---- internals ------------------------------------------------------- #

    def _load_reusable(self, node_id: str, rec: dict[str, Any] | None, input_hash: str) -> tuple[Any] | None:
        """Return (output,) if the stored result can stand in for a run, else None."""
        if not rec or rec.get("graph_status") != "ok" or rec.get("input_hash") != input_hash:
            return None
        if not (self.store.nodes_dir / f"{node_id}.json").exists():
            return None
        try:
            output = self.store.load_node_output(node_id)
        except (OSError, ValueError):
            return None
        if stable_hash(output) != rec.get("output_hash"):
            return None  # persisted payload was edited or belongs to a different execution
        return (output,)

    async def _process(self, run: _Run, node: GraphNode) -> None:
        nid = node.id
        deps = list(dict.fromkeys(node.depends_on))

        blocker = next((d for d in deps if run.outcomes[d].status != "ok"), None)
        if blocker is not None:
            detail = {"blocked_by": blocker, "dependency_status": run.outcomes[blocker].status}
            run.outcomes[nid] = NodeOutcome(status="skipped", detail=detail)
            run.skipped.append(nid)
            self.store.set_node(nid, graph_status="skipped", graph_detail=detail, finished_at=now_iso())
            self.tracer.emit("node.skipped", node_id=nid, **detail)
            return

        input_hash = _input_hash(node, run.inputs, {d: run.output_hashes[d] for d in deps})

        if nid not in run.force:
            hit = self._load_reusable(nid, self.store.get_node(nid), input_hash)
            if hit is not None:
                output = hit[0]
                run.outcomes[nid] = NodeOutcome(status="ok", output=output, detail={"reused": True})
                run.output_hashes[nid] = stable_hash(output)
                run.reused.append(nid)
                self.tracer.emit(
                    "node.reused", node_id=nid, input_hash=input_hash, output_hash=run.output_hashes[nid]
                )
                return

        node_inputs: dict[str, Any] = {"inputs": _visible_inputs(node, run.inputs)}
        for dep in deps:
            node_inputs[dep] = run.outcomes[dep].output

        async with run.sem:
            self.store.set_node(nid, graph_status="running", input_hash=input_hash)
            self.tracer.emit("node.start", node_id=nid, input_hash=input_hash, forced=nid in run.force)
            started = time.perf_counter()
            outcome = await self._execute(node, node_inputs)
            duration_ms = round((time.perf_counter() - started) * 1000, 3)

        output_hash = stable_hash(outcome.output) if outcome.status == "ok" else None
        # output first, record second: a crash in between leaves the record non-ok -> node re-runs
        self.store.save_node_output(nid, outcome.output)
        self.store.set_node(
            nid, graph_status=outcome.status, input_hash=input_hash, output_hash=output_hash,
            graph_detail=outcome.detail, finished_at=now_iso(),
        )
        run.outcomes[nid] = outcome
        run.executed.append(nid)
        if outcome.status == "skipped":
            run.skipped.append(nid)
        if output_hash is not None:
            run.output_hashes[nid] = output_hash
        self.tracer.emit(
            "node.end", node_id=nid, status=outcome.status, duration_ms=duration_ms,
            output_hash=output_hash, detail=outcome.detail,
        )

    async def _execute(self, node: GraphNode, node_inputs: dict[str, Any]) -> NodeOutcome:
        try:
            raw = await node.fn(node_inputs)
        except Exception as exc:  # noqa: BLE001 - a node boundary; CancelledError/BaseException propagate
            return NodeOutcome(
                status="failed", detail={"error": f"{type(exc).__name__}: {exc}", "code": "NODE_EXCEPTION"}
            )

        if isinstance(raw, NodeOutcome):
            if raw.status not in _VALID_STATUSES:
                return NodeOutcome(
                    status="failed",
                    detail={"error": f"node returned unknown status {raw.status!r}", "code": "NODE_STATUS_INVALID"},
                )
            outcome = NodeOutcome(status=raw.status, output=raw.output, detail=dict(raw.detail or {}))
        else:
            outcome = NodeOutcome(status="ok", output=raw)

        if outcome.status == "ok" and node.output_model is not None:
            try:
                outcome.output = node.output_model.model_validate(outcome.output).model_dump(mode="json")
            except ValidationError as exc:
                return NodeOutcome(
                    status="failed",
                    output=_safe_normalise(outcome.output),
                    detail={
                        "error": f"output does not match {node.output_model.__name__}: "
                        f"{exc.error_count()} validation error(s)",
                        "code": EDGE_SCHEMA_INVALID,
                        "errors": [
                            {"loc": [str(p) for p in e["loc"]], "msg": e["msg"], "type": e["type"]}
                            for e in exc.errors(include_url=False, include_context=False, include_input=False)
                        ],
                    },
                )
        try:
            outcome.output = _normalise(outcome.output)
            outcome.detail = _normalise(outcome.detail)
        except (TypeError, ValueError) as exc:
            return NodeOutcome(
                status="failed",
                detail={"error": f"output is not JSON-serialisable: {exc}", "code": "OUTPUT_NOT_SERIALISABLE"},
            )
        return outcome


def _safe_normalise(value: Any) -> Any:
    try:
        return _normalise(value)
    except (TypeError, ValueError):
        return repr(value)
