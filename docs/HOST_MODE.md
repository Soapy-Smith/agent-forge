# Host mode: use agent-forge with an assistant instead of an API

In host mode agent-forge makes **no provider call and needs no API key**. The assistant that is
driving it (Claude in a chat, Claude Code, Claude Desktop, Cursor, or a person) is the model.
Everything else is unchanged: the contract, the tool sandbox, the budgets, the bounded loop and
the deterministic gates all still run in agent-forge. The assistant supplies words; code decides
whether they are accepted.

## How it works

1. A worker reaches a model call. Instead of calling a provider, the run **pauses** with status
   `AWAITING_MODEL` and writes a request: the exact messages and the JSON schema of the reply.
2. The assistant reads the request and submits one JSON answer.
3. The run continues: the interrupted attempt is replayed from its last checkpoint, the answer is
   used as the model's reply, and the output goes through the gates.
4. If a gate asks for a repair, the next request is the repair prompt, carrying the specific
   defect list and the previous output. If the gates pass, the run moves on to the next node.

Parallel branches pause together, so the assistant gets all of their requests at once.

```
run --host ──► AWAITING_MODEL (requests) ──► answer ──► gates ──┬─► next node's request
                                                                ├─► repair request (defects)
                                                                └─► ACCEPTED / BLOCKED / EXHAUSTED
```

## With Claude Code, Claude Desktop or Cursor (MCP)

Register the server with `--host-mode`:

```bash
claude mcp add agent-forge -- agent-forge-mcp --host-mode --runs-root /abs/path/runs
```

```json
{ "mcpServers": { "agent-forge": { "command": "agent-forge-mcp",
    "args": ["--host-mode", "--runs-root", "/abs/path/runs"] } } }
```

Then ask the assistant to run a workflow, for example "run verified_brief on: what was Northwind
Robotics revenue in FY2025?". The tools it uses:

| Tool | What it does |
|---|---|
| `run_<workflow>` / `run_workflow` | Starts the run. Returns `status: AWAITING_MODEL` and `pending` requests. |
| `host_submit_answers(run_id, {request_id: answer})` | Submits answers. Returns more requests or the final verdict. |
| `host_pending(run_id)` | Lists the requests a run is waiting on. |

The tool results tell the assistant what to do next, so no extra prompt is needed.

## From a shell (any assistant that can run commands)

```bash
agent-forge run verified_brief --host -i question="..."     # exit code 5 = waiting for the model
agent-forge pending <run_id> --json                         # the requests: messages + json_schema
agent-forge answer <run_id> <request_id> answer.json --by claude-code
```

`answer` continues the run as soon as every pending request has an answer, and prints the next
requests or the final verdict. Request files live in `runs/<run_id>/host/requests/`, answers in
`runs/<run_id>/host/answers/`.

## Rules the runtime keeps

- **Attempts are counted here.** Waiting for an answer costs no attempt; an answer the gates
  reject does. After `max_attempts` the node ends `EXHAUSTED` or `BLOCKED` and no further request
  is issued. The assistant cannot extend this; fresh attempts are a human `agent-forge resume`.
- **Schema first.** An answer that does not fit the request's JSON schema is returned with
  `validation_error` and is not counted as an attempt; three in a row fail the attempt.
- **Tool calls are not double-charged** when a paused attempt is replayed.
- **The trace says who answered.** Model calls are recorded as `host/<role>` with the answer's
  hash and the `--by` label, so an audit shows the run was host-driven. Cost and token counts are
  zero because agent-forge cannot see the assistant's usage.

## Limits

- The assistant's own plan or subscription usage pays for the thinking; the run's `cost_cap_usd`
  does not measure it.
- An assistant with file access could read the pack's evals before answering. That does not let
  it pass a gate it would otherwise fail, but it is not a blind test of the model.
- A pack whose workers make many model calls in one attempt needs one round trip per call.
- Use host mode for interactive work. For unattended or scheduled runs, use an API profile.
