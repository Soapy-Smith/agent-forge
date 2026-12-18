# deliverable

One written document, accepted only when it meets stated acceptance criteria.

```bash
agent-forge run deliverable --inputs-file inputs.json     # {brief, criteria, audience?, requirements?, context?}
```

Criteria that code can decide (`sections`, `contains`, `absent`, `min_words`, `max_words`, `table`)
are checked deterministically. `judged` criteria go to a reviewer that sees only the document, the
brief and those criteria and must quote the passage it relies on. Outputs: `deliverable.md` and
`acceptance.md` (each criterion, how it was checked, result, evidence, and the author's stated
assumptions). The gates do not check that the content is true. Used by the project layer for
document tasks: see `docs/PROJECT.md`. Measure it with `agent-forge eval deliverable` (10 cases).
