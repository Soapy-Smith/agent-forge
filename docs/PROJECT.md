# Project layer

Manage a project of any kind as an approved plan carried out by gated tasks, with a status that is
computed rather than reported.

```bash
agent-forge project init ./proj --goal "Introduce a 30-day returns policy by the end of January" \
    -r "Customer service staff have a written procedure for handling a return" \
    -r "The policy text customers see on the website is ready to publish" \
    --constraint "Refunds go back to the original payment method"
agent-forge project plan ./proj                 # add --host to have the assistant write the plan
agent-forge approve plan-1 --reviewer "<name>" --runs-root ./proj/planning
agent-forge project run ./proj                  # carries out the open milestone
agent-forge project signoff ./proj M1 --reviewer "<name>"
agent-forge project run ./proj                  # next milestone
agent-forge project status ./proj --out status.md
```

Optional at `init`: `--repo DIR` (allows tested code changes as tasks), `--sources DIR` (a folder of
source documents as text, see `agent-forge ingest`; allows cited briefs as tasks), `--audience`.

## How it fits together

| Step | What happens | Who decides |
| --- | --- | --- |
| Plan | The `project_plan` workflow turns goal and requirements into milestones and tasks. | The plan gate, then you (approval) |
| Execute | Each task is a job on a factory line, run by the workflow of its kind. | That workflow's gates |
| Milestone | When every task of the open milestone is done, the project waits. | You (sign-off) |
| Change | Editing a requirement, or approving a new plan, marks the affected work stale. | Code (which tasks), you (the change) |

Five kinds of task, each with its own definition of done:

| Kind | Workflow | Done when |
| --- | --- | --- |
| `deliverable` | `deliverable` | The document meets its acceptance criteria (see below) |
| `brief` | `verified_brief` | Every statement is tied to a verbatim quote of the sources |
| `code` | `code_change` | The repository's tests pass on the change, and you approved the patch |
| `research` | `research` | Every question has a sourced finding or a recorded gap, and a second agent re-opened each source (needs `--web-research`) |
| `ideas` | `ideas` | Each proposal is complete, traced, testable and scored; a challenger argued against it. Nothing is adopted without you |

A later task can build on an earlier one: a deliverable that depends on other tasks is shown their
accepted output as context.

## What the plan gate refuses

- A requirement that no task serves, or a task that serves no requirement.
- A task that does not say how "done" is decided, or a document whose acceptance rests on judgement
  alone (at least one criterion must be decided by code).
- A code task without a repository, a brief without sources.
- Dependencies that do not exist, run in a circle, or wait on a later milestone; an empty milestone.

It proves the plan is complete and checkable in that sense. It does not prove the plan is wise, so
nothing runs until you approve it. An approved plan that was edited afterwards is not executed.

## Acceptance criteria for documents

A criterion is `{id, text, check}`. Code decides `sections`, `contains`, `absent`, `min_words`,
`max_words` and `table`. A `judged` criterion goes to a reviewer that sees only the document, the
brief and the judged criteria; a "met" verdict must quote the passage that meets it, and the quote
is checked against the document. Every run writes `acceptance.md`: each criterion, how it was
checked, the result and the evidence, plus the assumptions the author declared.

## Status means one thing

- A task is **done** when its run passed its gates and, where its workflow requires approval, a
  person approved it.
- A requirement is **delivered** when every task serving it is done, and **delivered and signed
  off** when the milestones of those tasks are signed off.
- A milestone can be signed off only when all its tasks are done; the sign-off records exactly which
  results it covers.

`project status` derives all of it from run records each time. There is no field to type a status
into.

## Change control

```bash
agent-forge project change ./proj R2 --text "..." --reviewer "<name>"
```

Each task's work is identified by a hash of its specification and the text of the requirements it
serves. After a change, `project status` shows the affected tasks as stale; the next `project run`
runs exactly those again, plus what depends on them, keeps their earlier results aside, and
withdraws any sign-off that covered them. Tasks the change does not touch keep their results. If a
requirement is added that the plan does not cover, the project refuses to run until a new plan is
approved; tasks that are identical in the new plan keep their results too.

## Limits

- The gates check form, traceability and grounding. They do not check that a document's content is
  true or that a plan is good. Facts that matter should come from a `brief` task.
- A `judged` criterion is a model's opinion with a checked quote. In host mode the reviewer is the
  same model as the author, with a clean context.
- All tasks are done by the tool. There are no tasks assigned to people, no dates, no effort or
  cost estimates, and no critical path. Deadlines in a goal are text, not something that is tracked.
- A sign-off is one named person's decision; there is no second approver.
- The offline stand-in writes a mechanical plan (one document per requirement plus a summary) and
  mechanical documents. Real planning needs a real model or host mode.
- Editing a task's title does not make it stale; editing its objective, criteria or dependencies does.

## Reference files

`project init --reference <file>` (repeatable), or a `references:` list in `project.yaml`, attaches
owner-supplied files, such as research notes, to the project. Every deliverable task receives them
as context, and they are part of each task's hash, so editing a reference makes the tasks that used
it stale. The gates do not check a reference: a document may cite it, but whether the reference
itself is right is for the owner to judge.

## Research, round tables and proposals in a project

- A `research` task (`questions: [...]`) needs `project init --web-research`. Tasks that list it in
  `after` are shown its notes. See [RESEARCH.md](RESEARCH.md).
- A `deliverable` task may carry `panel: [{seat, lens}]` and `panel_rounds`: a round table of up to
  three critics. See [TEAM.md](TEAM.md).
- An `ideas` task produces R&D proposals, scored against weights the system sets from the goal
  before any idea exists (or `idea_weights` / `idea_min_score` in `project.yaml`).
  `agent-forge project proposals <dir>` lists them; only `project adopt ... --reviewer <owner>`
  turns one into a requirement, and the project then waits for a new approved plan.
- `--separate-agents --manager <name>` on `project plan` and `project run` makes each role's
  answer come from a different named agent.
