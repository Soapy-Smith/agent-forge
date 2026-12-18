# Authoring and distributing a workflow pack

A pack is the distributable unit: a directory the runtime can run, validate and expose as
an MCP tool. Start from `agent-forge init <name>` (the result is the same as the bundled
`hello_gate` pack) or copy `verified_brief`.

## Layout

```
my_pack/
  contract.yaml    boundaries, budgets, gates, definition of done
  workflow.yaml    nodes, dependencies, roles, typed outputs, artifacts
  workers/         async def run(ctx: WorkerContext)
  evals/           deterministic gates: the immutable definition of done
  mock.py          optional deterministic responder for offline runs and tests
  corpus/          optional read-only material
  tests/           regression tests for the pack
  README.md
```

## Rules that keep a pack reliable

1. **Put the definition of done in `evals/`, not in the prompt.** A worker can claim it is
   finished; only a gate can accept. Give every defect a stable `code` and a concrete
   `remediation_action`, because that text is what the next attempt receives.
2. **Declare `artifacts` for every node that writes files.** The engine scopes each node's
   checkpoint and discard to them, which is what makes parallel branches safe.
   `agent-forge validate` warns when they are missing.
3. **Type the edges.** Set `output_schema` on each node so a malformed hand-off fails at
   the edge instead of confusing the next node.
4. **Narrow `input_keys`.** A node re-runs only when an input it actually reads changes.
5. **Keep tools narrow.** List `allowed_tools`; forbid what the pack never needs. Mark
   irreversible tools in `approval.high_consequence_tools`.
6. **Ship a `mock.py` and regression tests.** Test the unhappy paths by wrapping the
   responder to inject one fault at a time (see `tests/regression/test_verified_brief.py`):
   a fabricated citation, a dropped contradiction, malformed JSON, a crash mid-run.
7. **Version the contract.** Bump `version` whenever a gate, budget or output changes. The
   version and a hash of every immutable file are recorded in each run's `state.json` and
   approval package, so a reviewer knows exactly which rules judged the artifact.

## Briefs, review nodes and checkpoints (optional)

- Give a node a `brief:` when its worker prompts a model: the worker gets it as `ctx.extra["brief"]`.
- Add a `kind: review` node for a judgement your gates cannot make in code. Gate the reviewer too:
  check in its PreStop gate that every finding points at something that is really there. In the
  reviewed node's gate, read `ctx.extra["review_findings"]` and require that each one is resolved.
- Put `checkpoint: true` on a node whose output a human must see before more budget is spent.

See [TEAM.md](TEAM.md).

## Memory (optional)

Add a `memory:` block to the contract and `note_decision`, `recall`, `remember` to `allowed_tools`.
Remember things that a later run must still verify (where to look), not conclusions. See
[MEMORY.md](MEMORY.md).

## Check before you ship

```bash
agent-forge validate ./my_pack     # contract, graph, every worker and gate target
agent-forge run ./my_pack --input ...
pytest my_pack/tests -q
```

## Distribution

- **Directory or zip.** Users drop it in `./workflows/` or add its parent directory to
  `$AGENT_FORGE_WORKFLOWS`, or pass the path to `agent-forge run`.
- **Python package.** Ship the directory as package data and tell users to point
  `$AGENT_FORGE_WORKFLOWS` at the installed location.
- **MCP.** Every discovered pack becomes a tool named `run_<pack name>` with an input
  schema generated from `contract.inputs`; nothing extra to write.

Workers and python gates are trusted code that runs in-process. Tell your users to run
packs from sources they do not trust inside the container image.
