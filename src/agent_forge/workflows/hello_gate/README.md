# hello_gate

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
agent-forge validate src/agent_forge/workflows/hello_gate
agent-forge run src/agent_forge/workflows/hello_gate --input topic="release checklists"
pytest src/agent_forge/workflows/hello_gate/tests -q
```

Offline, the first attempt is rejected by `note_quality` (`NOTE_TOO_SHORT`, `SECTION_MISSING`)
and the second is accepted: that is the bounded repair loop working. To use a real model, set
`AGENT_FORGE_PROFILE` (see `agent-forge models`) and export the provider's API key.
