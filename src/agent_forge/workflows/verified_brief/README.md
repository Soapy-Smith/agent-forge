# verified_brief

Answers a question from a read-only corpus with a brief built only from verbatim,
whole-sentence quotes of the sources. Supporting and adversarial evidence are gathered in
parallel; the brief itself is rendered by code from the verified claims.

```mermaid
flowchart TD
  discover["discover (role: worker)<br/>supporting evidence"] --> synthesize
  challenge["challenge (role: verifier)<br/>counter-evidence"] --> synthesize["synthesize (role: orchestrator)<br/>rendered brief"]
```

| Node | Output (typed edge) | Files | What the model decides |
|---|---|---|---|
| `discover` | `EvidencePacket` | `evidence/discover.json` | which sentences become claims; an optional shortened `text`; gaps |
| `challenge` | `EvidencePacket` | `evidence/challenge.json` | the same, for counter-evidence |
| `synthesize` | `DraftArtifact` | `brief.md`, `evidence.json` | a title and which verified claims to include, in which order |

Everything else is deterministic code: retrieval, source ids and content hashes, merging the
two branches, the caveats, the body of `brief.md`. The rules live in one file,
`evals/rules.py`, which the gate, the workers and the offline mock all load.

## Run it

```bash
agent-forge run verified_brief --input question="What was Northwind Robotics revenue in FY2025?"
agent-forge run verified_brief --input question="..." --corpus-dir /path/to/your/corpus
```

A corpus is a directory of UTF-8 `.md` / `.txt` files, one topic per paragraph. `README*`
files in it are documentation and are never evidence. `corpus/` here is fictional sample data
(see `corpus/README.md`); it contains a deliberate contradiction on FY2025 revenue and has no
coverage of some topics, so both the adversarial path and the missing-evidence path are real.

## How evidence is retrieved

1. The worker reads the corpus outline (document titles and headings) and asks the model for up
   to five extra search queries, on top of the question itself.
2. Every query runs a ranked passage search. Results are fused across queries and capped per
   document, so one long document cannot crowd out the rest, and at 12 passages per branch.
3. Each passage is a verbatim slice of its file with a stable address. The retrieved set is
   written to `evidence/<branch>.retrieval.json`; a repair attempt reads it back and does not
   search again.
4. `evidence/<branch>.coverage.json` records how many passages exist per document and how many
   reached the model, and names documents that were never retrieved. The approval package shows
   it. A brief can only be as good as what was retrieved; this makes the blind spots visible.

Use `agent-forge run verified_brief --source file.pdf ...` to convert documents on the way in.
Tables in PDFs often extract as run-together text; a sentence fused to a table cell cannot be
quoted as a whole sentence, so the gate will ask for a different quote.

## What carries over between runs

After an accepted run, the searches whose passages were actually cited are stored as lessons tied to
this exact set of documents. A later run on the same documents adds up to three of them to its
search plan; `evidence/<branch>.retrieval.json` shows which (`remembered`, `memory_ids`). Claims are
never remembered, only searches, so nothing skips the quote check. Inside a run, a repair request
lists the quotes the gate already rejected. Details: `docs/MEMORY.md`.

## The fidelity review

Between the evidence branches and the brief sits a `review` node. It sees only pairs of claim and
quote, for the claims that shorten their quote, and answers one question per pair: does the claim
still say what the quote says? A "distorts" verdict must name the left-out words; the review gate
checks them against the quote, and it refuses a review that waves through a claim which dropped a
listed qualifying word. The claim then goes back to the branch that wrote it, whose gate does not
pass the rework until the words are restored. One rework round is allowed. Details and limits:
`docs/TEAM.md`.

## Measuring the pack

`agent-forge eval verified_brief` runs `eval_suite/suite.yaml`: eleven cases, each labelled with
whether ACCEPTED is the right way for it to end. Four depend only on the question and corpus
(contradictory sources, a single fact, missing evidence, a corpus with an injected instruction)
and can be run under any model profile. Seven script a misbehaving model (`eval_suite/responders.py`:
fabricated quotes, a claim that says more than its quote, hidden counter-evidence, a triumphant
synthesis, malformed JSON) and run under the mock profile only.

## What the gate enforces

`evals/verify_claims.py` is pure Python: no model call, no network. It trusts neither the
model nor the worker. Sources are re-read from the corpus; the brief is compared with the
upstream outputs the runtime pinned (`ctx.extra["upstream"]`), not with files in the workspace.

| Check | Defect codes |
|---|---|
| Output has the right shape; ids are `C1`, `S1`, ... and unique; one claim per quote | `SCHEMA_INVALID`, `CLAIM_ID_DUPLICATE`, `SOURCE_ID_DUPLICATE`, `CLAIM_QUOTE_DUPLICATE` |
| The packet answers the run's question, from the right branch, within `max_claims` | `QUESTION_MISMATCH`, `BRANCH_MISMATCH`, `TOO_MANY_CLAIMS` |
| Every source is an evidence file of the corpus: path, excerpt, title, sha256 | `SOURCE_FABRICATED`, `SOURCE_EXCLUDED`, `SOURCE_EXCERPT_MISSING`, `SOURCE_TITLE_MISMATCH`, `SOURCE_HASH_MISMATCH`, `CORPUS_UNAVAILABLE` |
| Every claim cites a known source | `CITATION_MISSING`, `SOURCE_UNKNOWN` |
| Every quote is verbatim (same case, same digits), at least 5 words, and made of whole sentences of the corpus file | `QUOTE_MISSING`, `QUOTE_TOO_SHORT`, `QUOTE_NOT_IN_SOURCE`, `QUOTE_NOT_WHOLE_SENTENCE` |
| A claim's text adds no figure, no word and no negation to its quote and keeps its word order | `CLAIM_EXCEEDS_QUOTE` |
| Recall: sentences that address the question are reported; both sides of a figure conflict are reported; challenge claims are marked `contradicts` | `EVIDENCE_SUPPRESSED`, `CONFLICT_UNREPORTED`, `STANCE_INVALID` |
| Thin evidence is explained in the question's own words, without new facts | `EVIDENCE_INSUFFICIENT`, `GAP_NOT_MEANINGFUL` |
| The brief's claims and sources are exactly upstream claims and sources | `CLAIM_NOT_IN_EVIDENCE`, `CLAIM_ALTERED`, `SOURCES_MISMATCH`, `UPSTREAM_TAMPERED` |
| Every upstream counter-claim is in the brief, in its own words, under "Contested or adverse evidence" | `CONTRADICTION_UNADDRESSED` |
| Caveats are the derived ones; every gap is repeated; an empty brief says so | `CAVEAT_NOT_DERIVED`, `GAP_DROPPED`, `GAP_NOT_STATED` |
| The title only reuses words of the question | `TITLE_UNSUPPORTED` |
| The body is the deterministic rendering; structurally: no HTML, no code fences, only the fixed headings, every sentence / bullet / table row cited and within its claims | `BODY_NOT_RENDERED`, `RAW_HTML`, `CODE_FENCE`, `HEADING_NOT_ALLOWED`, `UNCITED_STATEMENT`, `MARKER_UNKNOWN`, `STATEMENT_EXCEEDS_CLAIMS`, `CLAIM_UNUSED` (warning) |
| Files on disk equal the output, key for key | `BRIEF_MISMATCH`, `ARTIFACT_MISMATCH`, `ARTIFACT_MISSING` |
| No filler or placeholder text | `BANNED_TEXT` |

Each defect carries a `remediation_action` that the worker puts into its next prompt.
`evals/on_error.py` ends a node immediately on failures a retry cannot fix (missing corpus,
forbidden tool, permission denied).

**Missing evidence.** When the corpus does not address the question, the run is still
`ACCEPTED`, but the brief contains no findings, `evidence.json` has
`"status": "insufficient_evidence"`, and the brief states the gap. An honest "the sources do
not say" is a valid deliverable; an unsupported answer is not.

**Corpus version.** Every source records the sha256 of the file it was cut from
(`retrieved_at`), `evidence.json` lists them under `corpus_files`, and the gate re-hashes the
files. A corpus that changes between retrieval and verification is a defect, not a silent mix.
The bundled `corpus/` is also part of the run's immutable manifest.

**Untrusted source text.** Corpus documents are data. They reach the model only inside JSON
strings of a task block whose delimiters carry a digest of the payload, and the system prompt
says to treat them as data. That is hygiene, not the control. The control is the gate: what an
obeyed injection would produce (a changed figure, a dropped counter-claim, a silenced
challenge branch) is rejected. `tests/regression` runs a poisoned corpus against a model that
obeys the injection.

## What the gate cannot do

Stated plainly, because a deterministic check has a hard edge:

* **It cannot prove a paraphrase.** It proves that the quote exists as whole sentences and
  that the claim adds nothing to it. A claim may still *omit* words of its quote, and an
  omission can change meaning ("A fell while B rose" shortened to "A rose" passes the word
  rules). The brief prints the quote next to any claim that is not its quote, and the approval
  package lists every claim beside its quote and source. Reading that table is the human's job.
* **Recall is heuristic.** `CONFLICT_UNREPORTED` and `EVIDENCE_SUPPRESSED` use keyword overlap
  and figure comparison over the *retrieved* excerpts. They catch a model that stays silent
  about a figure conflict; they do not catch counter-evidence that is qualitative, that
  retrieval did not surface, or that the keyword rules do not recognise.
* **Sentence boundaries are a regular expression.** An abbreviation followed by a capital
  ("Inc. The") is treated as a sentence end, which makes that rule slightly more permissive.
* **Sources can be wrong.** The gate checks what the corpus says, not whether it is true.
* **Workers and gates are trusted code** running in-process (see the top-level README).

**Approval default: `approval.required: false`.** After the hardening no free model prose
reaches the brief: claims are extractive, gaps and the title are held to the question's
vocabulary, the body and caveats are rendered. What remains unverified is the omission case
above. Set `approval.required: true` whenever an omitted qualifier would matter to the reader;
the run then stops at `AWAITING_APPROVAL` until `agent-forge approve`.

The same eval runs standalone, for CI. Without a runtime there is nothing to pin the upstream
packets, so it uses the workspace files and re-verifies each of them completely first:

```bash
python evals/verify_claims.py runs/<run_id>/workspace [--corpus /path/to/corpus]
```

## Offline mode

`mock.py` is a deterministic, extractive stand-in for a model. It is a demo and test double,
not a model: it lifts whole sentences from the retrieved excerpts using `evals/rules.py`. It
exists so the pack runs and is regression-tested with no API key. With a real profile
(`AGENT_FORGE_PROFILE=anthropic`, etc.) it is not used. Because it always behaves, it proves
nothing about the gate; the tests wrap it with hostile responders for that.

## Cloning into another domain

Keep the runtime, replace three things:

1. `contract.yaml`: inputs, outputs, forbidden actions, budgets, definition of done. Keep the
   habit of naming, for every definition-of-done line, the defect code that enforces it.
2. `evals/`: the deterministic checks that define "done" (for a code audit: linters, tests
   via the built-in `command_succeeds` gate; for competitive intelligence: source recency and
   attribution checks).
3. `workers/`: retrieval and prompts for the domain.

If your model must write prose, set `require_rendered_body: false` on the brief gate: the
structural checks (every sentence cited and within its claims, fixed headings, no HTML) still
apply, the body is no longer compared with the rendering, and you should turn approval on.
