# Research: the R&D worker

`research` answers a list of questions from outside sources and hands the result to later work.

```bash
agent-forge run research --host --separate-agents --manager lead \
    -i 'questions=["What share of adults over 65 use chatbots?"]' -i purpose="market summary"
```

| step | who | what |
| --- | --- | --- |
| investigate | researcher (an agent with web tools) | short findings: statement in its own words, the page, publisher, date, the day it was read, at most 14 quoted words; a gap for what it could not establish |
| gate | code | every question has a finding or a gap; the address is a public web page; dates are well formed; every figure in a statement is in its quote; enough independent sites (`min_sources`) |
| check | a second agent, given only the findings | opens each source again: confirmed, not supported, contradicted or unreachable, with what it saw in its own words |
| rework | researcher | a finding that was not confirmed must change, get another source, or be dropped and recorded as a gap |
| package | code | `notes.md` and `sources.json`: only confirmed findings |

In a project, `agent-forge project init --web-research` allows tasks of kind `research`
(`questions: [...]`). Tasks that list a research task in `after` are shown its notes.

## What it proves and what it does not

The runtime has no web access; the answering agents do. So:

* Code proves the **form** of a finding. It cannot open a page and cannot tell a real source from an invented one.
* The second agent is the check on that. It is a model. In separate-agents mode it has not seen the
  researcher's searches or reasoning, which makes agreeing by habit less likely, not impossible.
* Nothing checks that a source is right, is the best source, or that nothing was missed.
* The figure rule treats every number in a statement as a figure, ages and years included, unless it
  is the publication year. Researchers work around it by writing such numbers in words.
* Run on the offline stand-in, the pack produces placeholder findings at example domains and labels
  the notes "STAND-IN DATA". That exercises the gates; it is not research.

Quotes are limited to 14 words on purpose: enough to find the place on the page, never a passage.

# Ideas: R&D proposes, the owner decides

`ideas` asks the R&D member for ideas the project does not already contain.

```bash
agent-forge run ideas --host --separate-agents --manager lead \
    -i goal="..." -i 'requirements=["R1: ...","R2: ..."]' -i 'existing=["what is already planned", "..."]' \
    -i focus="where to look" -i 'context=["notes.md"]'
```

| step | who | what |
| --- | --- | --- |
| ideate | R&D (may use web tools to look for what exists) | ideas, each with: what, why, the requirement it serves or `widens_scope`, how it differs from the plan, the closest existing thing, a first test, what success looks like, cost |
| gate | code | complete (`IDEA_INCOMPLETE`), traced (`NOT_TRACED`), names prior art (`PRIOR_ART_MISSING`), testable (`UNTESTABLE`), not the same idea twice (`DUPLICATE_IDEA`), not already planned (`ALREADY_PLANNED`) |
| challenge | a second agent, given only the ideas | the strongest objection to each, in its own words, and keep / revise / drop |
| rework | R&D | an idea sent back must change or be withdrawn (`CHALLENGE_UNRESOLVED`); this happens once |
| package | code | `proposals.md`: every idea with the objection that travels with it |

"Nothing worth proposing, because ..." is an accepted result.

In a project, a task of kind `ideas` produces proposals. They are never adopted by the team:

```bash
agent-forge project proposals <dir>
agent-forge project adopt <dir> T6/I2 --reviewer "<owner>"      # becomes a new requirement
agent-forge project decline <dir> T6/I3 --reviewer "<owner>" --note "why"
agent-forge project plan <dir>                                   # the plan must now cover the new requirement
```

An adopted proposal is a new requirement the approved plan does not cover, so the project goes to
its `replan` phase: nothing is built on the idea until a person has approved a plan that includes it.

What the gates do not show: whether an idea is good, feasible, or new to the world. "Not already
planned" and "not a duplicate" are word-overlap checks that a rewording can defeat. The challenger
argues a side; it is not a judge. A new plan is written from scratch, so task numbers may change
and finished work may be redone.
