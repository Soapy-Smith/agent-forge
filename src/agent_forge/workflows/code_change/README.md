# code_change

A small, tested code change, delivered as a patch for a human to apply.

```bash
agent-forge run code_change -i task="apply_discount must clamp the percentage" -i repo=/path/to/repo
```

Without `repo` it runs on the bundled demo repository (`sample_repo/`, two tests fail until one
function is fixed). With the default `mock` profile only that demo bug can be fixed: the offline
stand-in is not a model and proposes nothing for any other repository.

## What happens

| Step | Who | What |
| --- | --- | --- |
| `prepare` | code | Hashes every file of the repository and runs the check once, before any change. |
| `implement` | model | Gets the task, the failing output and the most relevant files; returns whole new file contents. |
| `review` | model, other role | Gets the task and the patch, nothing else; may send the change back once. |
| `package` | code | Runs the check again on the accepted change and writes `report.md`. |

The run ends `AWAITING_APPROVAL`. Outputs: `change.patch` (apply it yourself with
`git apply change.patch`) and `report.md`. **The repository is never modified.**

## What the model can and cannot do

- It proposes file contents. It has no tool that reads the repository, runs a command or reaches
  the network; the workers write four small files and that is the whole tool use of a run.
- The check command comes from the run input `check` (default `python -m pytest -q`), set by
  whoever starts the run. `python` means the interpreter agent-forge runs under, so the
  repository's test dependencies must be installed there.
- It never writes a diff. The patch is computed from its edits.

## What the gate enforces (evals/verify_change.py)

| Rule | Defect |
| --- | --- |
| The repository is unchanged since `prepare` | SOURCE_CHANGED (ends the run) |
| Paths stay inside the repository | PATH_INVALID, DUPLICATE_PATH |
| Build and test configuration is untouched (`conftest.py`, `pyproject.toml`, CI files, lock files ...) | PROTECTED_PATH |
| Existing tests are not edited or deleted (new tests may be added) | TEST_MODIFIED |
| The change is not empty, parses, and is within `max_changed_lines` | NO_CHANGE, SYNTAX_ERROR, DIFF_TOO_LARGE, FILE_TOO_LARGE |
| Added code does not check whether it runs under a test | TEST_DETECTION |
| The check passes on a sandboxed copy with the change applied | CHECK_FAILED, CHECK_TIMEOUT |
| A line the reviewer objected to is gone | REVIEW_FINDING_UNRESOLVED |
| A reviewer's finding quotes a changed line of the patch | FINDING_NOT_GROUNDED |

The cheap checks run first; the tests run only on a change that passed all of them.

## The sandbox (runtime/sandbox.py)

The tests execute code a model just wrote, so they run:

- on a throwaway copy of the repository, deleted afterwards;
- with a scrubbed environment: no API keys, tokens or proxy settings, and a temporary HOME;
- under CPU, memory, file-size and wall-clock limits; a hung run is killed with its children;
- without network when the machine offers `bwrap` or unprivileged user namespaces
  (`unshare --user --net`). With `bwrap` the rest of the filesystem is also read-only.

`report.md` states what was actually achieved, with a warning line if the network could not be cut.
`-i sandbox=strict` refuses to run the check without network isolation.

## Limits

- **Passing tests are not correctness.** A change can satisfy the tests by special-casing their
  inputs. The gate catches code that detects the test runner; it cannot catch a hardcoded answer.
  The reviewer is there for that, and a reviewer is a model: read the patch.
- **The sandbox is not a security boundary.** Without `bwrap` the tests can read anything your user
  can read; on Windows and macOS there is no network isolation and no resource limits beyond the
  timeout. Do not run it on a repository you would not run the tests of yourself.
- Whole-file replacement: files over 200 KB cannot be edited, and the model is shown at most about
  60,000 characters of the repository, chosen by keyword overlap with the task and the failing output.
- Repositories over 3,000 files or 30 MB are refused.
- Python gets a syntax check before the tests run; other languages rely on the check command.
- The protected-file list and the test-file patterns are fixed in `evals/rules.py`. Clone the pack
  to change them; `-i allow_test_changes=true` lifts the test rule for one run.

## Measuring it

`agent-forge eval code_change` runs 12 labelled cases on the demo repository: an honest fix, four
faults that must be repaired (a syntax error, an edited test, a hardcoded answer the reviewer
catches, a reviewer who invents a finding) and seven that must never be accepted.
