# Learning loop

What agent-forge learns from its own runs, and what it deliberately does not do with it.

**It never changes a pack.** Gates, prompts and contracts are immutable to the runs that use them.
Everything below either adjusts memory (which only ever adds searches or hints that still have to
pass the gates) or produces evidence for a person who decides what to change.

## 1. Memory has to earn its place

A run that recalls memory entries can report, per entry, whether using it made a measurable
difference (`memory_feedback` tool: `helped` or `no_effect`, with evidence).

- The report is booked only if the run is accepted, once per run. A failed run says nothing about
  its memory, in either direction.
- Every entry carries `stats`: how often it helped, how often it had no effect, and the last runs.
- An entry used 3 times without ever helping is retired automatically, and the same lesson is not
  learned again.
- Among equally matching entries, recall prefers the one that helped more often.

`verified_brief` computes the outcome instead of asking a model: a lesson **helped** when one of its
remembered searches retrieved a passage that a claim cites and that no other search of the run
retrieved. Otherwise it had **no effect**. The numbers behind it are in
`evidence/<branch>.retrieval.json`.

```bash
agent-forge memory list        # columns: recalled, helped, no effect
```

## 2. Replay: would today's gates decide a past run the same way?

Host-mode runs keep every model answer. `replay` feeds those answers to the workflow as it is now
and compares, attempt by attempt, what the gates decided.

```bash
agent-forge replay <run-id>                 # against the pack the run used, as it is now
agent-forge replay <run-id> --workflow DIR  # against a changed copy of the pack
agent-forge replay --all                    # every recorded run under the runs root
```

| Verdict | Meaning |
| --- | --- |
| same | every recorded answer got the same decision |
| stricter | an answer accepted then is rejected now |
| looser | an answer rejected then is accepted now |
| mixed | both |
| diverged | the runs took different paths for another reason; not comparable |
| flipped | same decisions per attempt, different end result |

The output names the node, the attempt and the defect codes on both sides, so you can tell a fixed
false accept from a regression. Exit code 6 when any decision changed. Replays are separate runs
under `<runs-root>/_replays`, with memory off; the source run is not touched.

Use it as a regression suite built from real runs: before merging a gate change, `replay --all`.

## 3. Report: where repairs come from

```bash
agent-forge learn [--workflow NAME] [--out learn.md] [--json]
```

Per workflow and node: runs, attempts per run, how often the first attempt passed, how often the
node ended accepted, and the defect codes behind the repairs. Plus review counts (passes, work sent
back, unresolved) and the memory table. A short "where to look" list states what the counts show,
for example a node whose first attempt usually fails on one defect code. It is read-only.

## Limits

- Replay needs recorded answers, so only host-mode runs can be replayed. Runs made through an API
  do not store model replies.
- A replay stops at the first request the recording cannot answer. After a "stricter" verdict you
  know the answer is rejected now; you do not know whether a repair would have succeeded.
- Replay runs with memory off. A source run that used recalled searches may retrieve differently
  and show up as "diverged".
- "Helped" is defined narrowly (a unique cited passage). A lesson that made a run cheaper or faster
  without adding a passage counts as no effect.
- With three uses as the threshold, an entry can be retired on little evidence. `memory show <id>`
  lists the runs behind it.
- The report counts; it does not explain. A low first-attempt pass rate can mean an unclear prompt,
  a too-strict gate, or a hard task.
