# Memory and decision records

Two separate things, kept apart on purpose:

| | Decision record | Memory |
| --- | --- | --- |
| Lives | inside one run (`runs/<id>/decisions.jsonl`) | across runs (`runs/_memory/`, or `$AGENT_FORGE_MEMORY`) |
| Answers | "what has this run already tried, confirmed or rejected?" | "what did an earlier accepted run learn that still applies?" |
| Written by | the runtime after every attempt, and workers via `note_decision` | workers via `remember`, as proposals only |
| Trusted when | always (it is a log of what happened) | only after the run is ACCEPTED or a human approves it |

## Decision record

Append-only, one JSON line per entry: `kind` (`confirmed`, `rejected`, `assumed`, `unverified`,
`decided`), `statement`, `node_id`, `attempt`, `source` (`runtime` or `worker`), optional `evidence`
and `data`.

- The loop writes one entry per attempt by itself: `confirmed` when every gate passed, `rejected`
  with the defect codes when not. A worker cannot suppress these.
- A worker receives its node's earlier entries in `ctx.extra["decisions"]`, so a third attempt knows
  what the first two lost. `verified_brief` uses this to tell the model which quotes were already
  rejected (`rejected_earlier` in the repair request).
- The approval package prints the record under "Decision record".

## Memory

An entry has a `scope`, a `kind` (`lesson`, `fact`, `preference`), a `text`, optional `data`, and
always:

- **origin**: run id, workflow and version, workspace commit, node and attempt. No entry without one.
- **expires_at**: 90 days by default (`memory.ttl_days` in the contract).
- **valid_while**: conditions that must still hold. A `corpus` entry is tied to a fingerprint of the
  documents; change one file and the entry no longer applies.

Scopes a pack may use are declared in its contract and nothing else is reachable:

```yaml
memory:
  read: [corpus]       # global | workflow | corpus
  write: [corpus]
  max_proposals: 20
  ttl_days: 90
```

### The rule that matters

`remember` never writes to memory. It writes a proposal into the run directory. When the run ends:

| Run status | Proposals |
| --- | --- |
| ACCEPTED, APPROVED | committed, with the run as origin; only those from nodes that passed their gates |
| AWAITING_APPROVAL, AWAITING_MODEL | held |
| BLOCKED, EXHAUSTED, FAILED, REJECTED | dropped |

So a run that did not pass cannot teach later runs anything. `recall` is traced (`memory.recall`
with the entry ids), and the approval package lists which entries a run used and which it proposed.

### Commands

```bash
agent-forge memory list [--scope corpus:<fp>] [--all] [--json]
agent-forge memory show <id>
agent-forge memory retire <id> --reason "..."
agent-forge memory prune              # mark expired entries
agent-forge run <pack> --no-memory    # run with memory off
```

`agent-forge eval` gives every case its own empty memory, so cases cannot leak into each other and
numbers stay comparable between runs.

### What verified_brief remembers

For each evidence branch, the searches whose passages ended up cited in an accepted packet. A later
run on the same documents recalls up to three of them and adds them to its search plan
(`evidence/<branch>.retrieval.json` records `remembered` and `memory_ids`). It stores searches, not
claims: a remembered claim would bypass the quote check; a remembered search still has to produce
passages that pass it.

## Limits

- Recall is keyword matching over entry text. A lesson phrased differently from the new question may
  not be found.
- The corpus fingerprint is all-or-nothing: one edited document retires every lesson for that corpus,
  including lessons about untouched documents.
- Whether a recalled entry helped is measured, in a narrow sense, and entries that never help are
  retired: see [LEARNING.md](LEARNING.md).
- Memory is local files with a lock; it is not built for several machines sharing one store.
