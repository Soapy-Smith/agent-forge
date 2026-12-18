# Factory layer

Run a queue of jobs through gated workflows without watching each one, and still have code, not
hope, decide when to stop.

```bash
agent-forge factory init ./line --workflow verified_brief
agent-forge factory add ./line q1 -i question="What was FY2025 revenue?" --corpus-dir ./docs
agent-forge factory add ./line q2 -i question="Did it hold up under audit?" --corpus-dir ./docs --after q1
agent-forge factory run ./line          # add --host to answer the model requests yourself
agent-forge factory status ./line
agent-forge factory inbox ./line        # what waits for a person, with the command for each
```

A line is a directory: `line.yaml` (settings), `queue/<job>.yaml` (one job each), `runs/<job>/`
(a normal run directory per job, so `inspect`, `approve`, `replay` and `learn` work with
`--runs-root ./line/runs`), and `line_state.json`.

## What keeps an unattended line honest

| Mechanism | What it does |
| --- | --- |
| Canary | Before the first job of a workflow, that pack's eval suite runs on the offline stand-in. If a known bad case is accepted (or a good one blocked), the line does not start. Cached per pack content, so an edited pack is checked again. |
| Line stop | After every job the stop rules are checked. A stopped line starts nothing more until a person restarts it. |
| No self-approval | Jobs that end awaiting approval, a checkpoint or the host model stay there. The line moves on and lists them in the inbox. |
| No self-retry | A failed job stays failed. `factory retry` is a person's decision and keeps the earlier run. |
| One job at a time per slot | A job starts only when a slot is free and the line is not stopped at that moment, so a stop always holds back the next job. |

### Stop rules (`line.yaml`)

```yaml
max_parallel: 2
canary: true
stop:
  max_consecutive_failures: 3   # this many failed jobs in a row
  max_failure_rate: 0.5         # more than this share of the last `window` finished jobs failed
  window: 10
  min_sample: 6                 # the rate rule needs at least this many finished jobs
  cost_cap_usd: null            # total spend of the line
```

```bash
agent-forge factory restart ./line --reviewer "<name>" --note "why it is safe to continue"
agent-forge factory retry ./line <job> --reviewer "<name>"
```

A restart is recorded with the name and the note. The failures that caused the stop stay failed;
the rules then count only jobs that finish after the restart.

### Jobs

```yaml
# queue/q2.yaml
workflow: verified_brief        # default: the line's
inputs: {question: "Did it hold up under audit?"}
corpus_dir: /path/to/docs
after: [q1]                     # runs only after q1 passed (ACCEPTED or APPROVED)
```

- A job whose dependency failed is skipped, and so is everything after it.
- A job that needs approval blocks what depends on it until a person approves: an approval-gated chain.
- Unknown keys in `line.yaml` or a job file are errors. There is no setting that approves or retries
  automatically.

Exit codes of `factory run`: 0 nothing failed, 2 a job failed, 8 the line stopped itself.

## Limits

- The canary runs the pack's scripted fault cases on the stand-in. It shows the gates still catch
  those cases. It says nothing about how a real model behaves, and a pack without an eval suite is
  not checked at all (the board says so).
- The cost cap is checked between jobs, not inside one. A single job can overshoot it by up to that
  job's own cost cap from its contract.
- One process runs a line at a time (a lock file). There is no distributed queue, no scheduler and
  no priorities: jobs run in file-name order as slots free up.
- A job counts as failed when its run ends BLOCKED, EXHAUSTED, FAILED or REJECTED. The stop rules do
  not look at why.
- Jobs of one line share its memory store. A lesson learned by one job can be recalled by the next.
