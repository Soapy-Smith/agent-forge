# Team harness: briefs, review, checkpoints

Three mechanisms for workflows where more than one model (or one model in more than one role) works
on the same result. Each is enforced by the runtime, not by prompt wording.

| Mechanism | In workflow.yaml | What the runtime guarantees |
| --- | --- | --- |
| Delegation brief | `brief:` on a node | The task statement reaches the worker, is traced, and is printed in the approval package. |
| Review node | `kind: review`, `reviews: [...]` | The reviewer sees only the work it reviews, runs under another role, and can send work back but never accept it. |
| Checkpoint | `checkpoint: true` on a node | Nothing that depends on the node runs until a human approved exactly that output. |

## Delegation brief

```yaml
- id: discover
  worker: workers/discover.py:run
  brief:
    objective: Find the statements in the corpus that directly answer the question.
    deliverable: An evidence packet of claims, each tied to a verbatim quote.
    done_when:
      - Every sentence that addresses the question is a claim, or a gap says so.
    constraints: []
    out_of_scope:
      - Weighing the evidence or answering the question.
```

The worker receives it as `ctx.extra["brief"]`; `agent_forge.runtime.team.render_brief` turns it
into prompt text. Unknown keys are rejected when the workflow is loaded. A brief does not replace a
gate: `done_when` tells the worker what finished means, the gates decide whether it is.

## Review node

```yaml
- id: review
  worker: workers/review.py:run
  kind: review
  reviews: [discover, challenge]
  depends_on: [discover, challenge]   # must be exactly the reviewed nodes
  role: orchestrator                  # must differ from every reviewed node's role
  max_review_rounds: 1
```

The worker returns a `ReviewReport`: a list of findings, each with `target_node`, `location`,
`severity` (`blocking` or `advisory`), `problem`, `evidence`, `remedy`.

What happens, in order:

1. **Clean context.** The reviewer's inputs are the accepted outputs of the nodes it reviews and
   nothing else. Run inputs reach it only if the node lists them in `input_keys`.
2. **The reviewer is checked first.** Its output goes through its own PreStop gates and repair loop
   like any node. This is where a pack should check that findings are grounded, so that an invented
   objection is thrown out instead of being sent to the author.
3. **Blocking findings send the work back.** The reviewed node is re-opened: the findings are the
   defects of its next attempt, and they are passed to its gates as
   `ctx.extra["review_findings"]`, so a pack gate can require in code that each one was resolved.
   The node's own gates decide again whether the reworked output passes.
4. **The reviewer looks again.** Nodes downstream of the reviewer run only after a pass with no
   blocking finding.
5. **Bounded.** After `max_review_rounds` rework rounds, findings that are still blocking end the
   run as BLOCKED. `agent-forge resume` (a human action, limited by `max_resumes`) grants the
   rounds once more.

Advisory findings are recorded and shown; they block nothing.

A reviewer cannot accept anything. The deterministic gates of the reviewed node stay the only thing
that can pass its output; the reviewer can only add a reason to stop.

### How independent is the reviewer?

The loader requires a different *role*. Whether that is also a different *model* depends on your
models file, and in host mode it never is: one assistant answers every request. The approval package
states which it was ("a different model" or "the same model, separate context"). A separate context
removes the author's reasoning from the reviewer's view; it does not remove a blind spot both share.

## Checkpoint

```yaml
- id: review
  checkpoint: true
```

When the node's output has passed its gates, every node that depends on it waits. The run ends with
status `AWAITING_CHECKPOINT` (exit code 7) and the approval package opens with the node's artifacts
and the command:

```bash
agent-forge checkpoint <run-id> --reviewer "<name>"            # approve and continue
agent-forge checkpoint <run-id> --reject --note "..."          # end the run as REJECTED
```

- The approval is bound to the hash of the output. If the node runs again and produces something
  else, the approval no longer applies.
- It is refused if the audit trace fails its integrity check or the workspace was edited while the
  run waited.
- It is CLI-only. No MCP tool records it, and `agent-forge resume` without it stops at the same
  place.
- It is not the final sign-off. A contract with `approval.required: true` still ends in
  `AWAITING_APPROVAL`. The final node cannot be a checkpoint for that reason.
- Memory proposals stay held while a run waits and are dropped if the checkpoint is rejected.

## What verified_brief uses it for

The evidence gates prove that a quote is real and that a claim adds nothing to it. They cannot prove
that a claim which leaves words out still means the same. The `review` node judges exactly that:

- It sees claim and quote pairs only: no question, no sources, nothing of the authors' reasoning.
- Claims identical to their quote are not reviewed, so a run with only verbatim claims makes no
  model call here.
- For a distortion the reviewer must name the left-out words. `evals/verify_review.py` checks that
  the words are in the quote and missing from the claim, that every shortened claim got a verdict,
  and that no claim which drops a listed qualifying word ("restated", "preliminary", "approximately",
  "subject", ...) was marked faithful.
- A finding goes back to the branch that wrote the claim; that branch's gate refuses the rework
  until the words are back in the text (`REVIEW_FINDING_UNRESOLVED`).

Four eval cases cover it (`agent-forge eval verified_brief`): a dropped qualifier that is repaired,
an author who never repairs it, a reviewer who waves it through, and a reviewer who invents a
finding.

## Limits

- Beyond the qualifier list, whether a shortened claim is faithful is a model's judgement. A reviewer
  that wrongly says "faithful" about a distortion the list does not cover is not caught by code. The
  claim-to-quote table in the approval package is there for a human.
- The qualifier list is blunt. In a live run it forced the claim "accounts for 38% of FY2025 revenue"
  back to its full quote because the quote went on ", which is a concentration risk". That costs a
  rework round, never correctness: the remedy is always to restore words of the quote.
- A rework re-runs the whole reviewed node, not only the claim in question.
- One human decides a checkpoint. There is no second approver and no role check on who may approve.

## Separate agents in host mode

In plain host mode one assistant answers every role from one conversation, so the "reviewer" has
seen what the "author" wrote. `--separate-agents` changes that:

```bash
agent-forge run deliverable --host --separate-agents --manager lead ...
agent-forge handoff <run>                      # writes one work order per pending request
# give each work order file, and nothing else, to a fresh agent; it writes the reply file
agent-forge answer <run> <request> <reply file> --by writer-1
```

* **The manager hands work out and answers for no role.** An answer `--by` the manager's name is refused.
* **One named agent serves one node per run.** `writer-1` may repair its own draft; it may not answer
  the review. A second answer under a name already used for another node is refused and traced
  (`host.answer_refused`).
* **The work order is written by the runtime, not by the manager.** It holds the request's own
  messages and reply schema; its hash and the answer's hash are in the trace (`host.handoff`, `host.answer`).
* The approval package states who answered each role ("separate agents as declared: reviewer ...; author ...").

What this does not prove: the names are declared by whoever submits the answers. The runtime sees a
name, not a context. If the manager gives two names to one agent, or edits a reply before submitting
it, the trace will not show it. Separate agents are the same underlying model unless the manager
starts them on different models; they do not share each other's reasoning, they may share blind spots.

The same options exist on `factory run`, `project plan` and `project run`.

## The round table

A document task can be read by up to three critics before it is accepted, each through its own lens:

```bash
agent-forge run deliverable --host --separate-agents --manager lead \
    -i brief="..." -i 'criteria=[...]' \
    -i 'panel=[{"seat":"reader","lens":"can a newcomer follow it"},{"seat":"skeptic","lens":"claims that are not backed up"}]' \
    -i panel_rounds=2
```

* The seats look at the accepted draft in parallel. Each returns objections; every objection must
  **quote the passage** it is about (`OBJECTION_NOT_GROUNDED` otherwise), and a seat may mark at most
  three as must-fix per look (`TOO_MANY_MUST_FIX`).
* While rounds remain, a must-fix sends the draft back once, with the objections of all seats
  together. The reworked draft goes through the deterministic checks again, and a passage that was
  objected to has to have changed (`REVIEW_FINDING_UNRESOLVED`): that is decided by code, not by
  whether the critics are now content.
* From the second look on, each seat is shown what every seat said before. That is the dialogue.
* After `panel_rounds` (1 to 3, default 2) nothing is sent back any more. Objections still standing
  are listed in `acceptance.md` under "Objections left for the owner". They do not block.
* `acceptance.md` shows, per seat and look, how many objections were raised and whether the draft
  was sent back, so a reader can see whether the rounds converged.

Why it is bounded: critics that agree with each other have proved nothing, a critic that never
agrees would stop all work, and each extra round can make a document worse as well as better. The
table improves the text against stated concerns; it does not make it true.

In a project plan a deliverable task may carry `panel` and `panel_rounds`.
