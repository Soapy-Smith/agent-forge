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
