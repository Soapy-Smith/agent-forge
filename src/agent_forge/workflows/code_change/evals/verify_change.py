"""Gates of the code_change pack. The model proposes a change set; everything else is checked here.

``change`` (PreStop of ``implement``) is the one that matters. In this order:

1. the repository is still what ``prepare`` saw (SOURCE_CHANGED, deny);
2. every path stays inside the repository and off the protected list; existing tests are not edited
   or deleted (PATH_INVALID, PROTECTED_PATH, TEST_MODIFIED, DUPLICATE_PATH, FILE_TOO_LARGE);
3. the change is not empty, parses, is within the size limit and does not detect that it is under
   test (NO_CHANGE, SYNTAX_ERROR, DIFF_TOO_LARGE, TEST_DETECTION);
4. the patch the worker wrote is the patch of this change set (PATCH_MISMATCH, ARTIFACT_MISMATCH);
5. findings a reviewer sent back are gone from the patch (REVIEW_FINDING_UNRESOLVED);
6. only then: the repository's check command passes on a sandboxed copy with the change applied
   (CHECK_FAILED, CHECK_TIMEOUT; SANDBOX_UNAVAILABLE denies when the run asked for strict isolation).

What it cannot check: whether a change that passes the tests is a good change. Tests can be
satisfied by special-casing their inputs. The review node and the human approval are for that.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from agent_forge.runtime.sandbox import SandboxUnavailable
from agent_forge.runtime.types import Decision, Defect, GateVerdict, HookContext

GATE = "verify_change"
DEFECT_CODES = {
    "SCHEMA_INVALID": "the output is not a change set (summary, edits, deletions, patch)",
    "SOURCE_UNAVAILABLE": "the repository cannot be read (deny)",
    "SOURCE_CHANGED": "the repository changed after the run started (deny)",
    "PATH_INVALID": "a path is absolute, leaves the repository or names a VCS/build directory",
    "PROTECTED_PATH": "the change touches a file that configures the check or the build",
    "TEST_MODIFIED": "the change edits or deletes an existing test",
    "DUPLICATE_PATH": "a path is edited twice, or edited and deleted",
    "FILE_TOO_LARGE": "an edited file is larger than the limit",
    "NO_CHANGE": "the change set changes nothing",
    "SYNTAX_ERROR": "an edited Python file does not parse",
    "TEST_DETECTION": "added code checks whether it is running under a test",
    "DIFF_TOO_LARGE": "the change is larger than the run allows",
    "PATCH_MISMATCH": "the patch in the output is not the diff of the change set",
    "ARTIFACT_MISMATCH": "changeset.json or change.patch on disk differ from the output",
    "REVIEW_FINDING_UNRESOLVED": "a line the reviewer objected to is still in the patch",
    "CHECK_FAILED": "the repository's check fails with the change applied",
    "CHECK_TIMEOUT": "the repository's check did not finish in time",
    "SANDBOX_UNAVAILABLE": "strict isolation was requested and this machine cannot provide it (deny)",
    "FINDING_NOT_GROUNDED": "a review finding quotes a line that is not in the patch",
    "REPORT_INVALID": "the final report or patch is missing or does not match the accepted change",
}


def _load(rel: str) -> Any:
    path = (Path(__file__).resolve().parent / rel).resolve()
    name = f"_code_change_{path.stem}_" + hashlib.sha256(str(path).encode() + path.read_bytes()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def _d(code: str, location: str, message: str, fix: str) -> Defect:
    return Defect(code=code, location=location, message=message, remediation_action=fix)


def _verdict(defects: list[Defect], *, deny: bool = False, **meta: Any) -> GateVerdict:
    if not defects:
        return GateVerdict(decision=Decision.ALLOW, gate=GATE, metadata=meta)
    codes = ", ".join(sorted({d.code for d in defects}))
    return GateVerdict(decision=Decision.DENY if deny else Decision.REPAIR, gate=GATE,
                       reason=f"{len(defects)} defect(s): {codes}", defects=defects, metadata=meta)


def _inputs(ctx: HookContext) -> dict[str, Any]:
    return dict(ctx.extra.get("run_inputs") or {})


def _source(ctx: HookContext, R: Any, expected: dict[str, str] | None) -> tuple[Path, list[Defect]]:
    repo = R.repo_path(_inputs(ctx), ctx.workflow_dir)
    if not repo.is_dir():
        return repo, [_d("SOURCE_UNAVAILABLE", str(repo), "the repository directory does not exist", "Pass an existing directory as `repo`.")]
    if expected is not None:
        try:
            now = R.scan(repo)
        except (OSError, ValueError) as exc:
            return repo, [_d("SOURCE_UNAVAILABLE", str(repo), str(exc), "Make the repository readable.")]
        if now != expected:
            changed = sorted(k for k in set(now) | set(expected) if now.get(k) != expected.get(k))
            return repo, [_d("SOURCE_CHANGED", ", ".join(changed[:5]),
                             "files of the repository changed after this run recorded its baseline",
                             "Start a new run: a patch must be built and tested against one state of the repository.")]
    return repo, []


# ---- prepare ------------------------------------------------------------------------------------- #


def prepared(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    out = ctx.output if isinstance(ctx.output, dict) else {}
    if not isinstance(out.get("files"), dict) or not isinstance(out.get("baseline"), dict):
        return _verdict([_d("SCHEMA_INVALID", "output", "prepare must return files and baseline", "Fix the worker.")], deny=True)
    _, defects = _source(ctx, R, out["files"])
    if not out["files"]:
        defects.append(_d("SOURCE_UNAVAILABLE", "files", "the repository contains no files", "Pass the repository root as `repo`."))
    return _verdict(defects, deny=True, files=len(out["files"]))


# ---- implement ----------------------------------------------------------------------------------- #


def static_defects(out: Any, repo: Path, inputs: dict[str, Any], R: Any) -> tuple[list[Defect], list[dict[str, Any]], list[str]]:
    """Every check that needs no execution. Returns (defects, clean edits, clean deletions)."""
    if not isinstance(out, dict) or not isinstance(out.get("edits"), list) or not isinstance(out.get("deletions", []), list):
        return [_d("SCHEMA_INVALID", "output", "the output must be an object with `edits` and `deletions` lists",
                   "Return {summary, edits: [{path, content}], deletions: [path]}.")], [], []
    defects: list[Defect] = []
    allow_tests = bool(inputs.get("allow_test_changes"))
    seen: set[str] = set()
    edits: list[dict[str, Any]] = []
    deletions: list[str] = []

    def path_ok(raw: Any, where: str, deleting: bool) -> str | None:
        rel = R.safe_rel(raw)
        if rel is None:
            defects.append(_d("PATH_INVALID", where, f"'{str(raw)[:120]}' is not a path inside the repository",
                              "Use a relative path with forward slashes, without '..'."))
            return None
        if rel in seen:
            defects.append(_d("DUPLICATE_PATH", where, f"'{rel}' appears more than once", "List every file once."))
            return None
        seen.add(rel)
        exists = (repo / rel).is_file()
        if R.is_protected(rel):
            defects.append(_d("PROTECTED_PATH", where, f"'{rel}' configures the check or the build and may not be changed",
                              "Leave this file as it is and solve the task in the source code."))
            return None
        if R.is_test(rel) and exists and not allow_tests:
            defects.append(_d("TEST_MODIFIED", where, f"'{rel}' is an existing test; a change may add tests but not edit or delete them",
                              "Restore the test and change the code so that the test passes as written."))
            return None
        if deleting and not exists:
            defects.append(_d("PATH_INVALID", where, f"'{rel}' does not exist, so it cannot be deleted", "Remove it from `deletions`."))
            return None
        return rel

    for i, e in enumerate(out["edits"]):
        if not isinstance(e, dict) or not isinstance(e.get("content"), str):
            defects.append(_d("SCHEMA_INVALID", f"edits/{i}", "an edit needs `path` and the full new `content` as a string",
                              "Return the whole new file content."))
            continue
        rel = path_ok(e.get("path"), f"edits/{i}", deleting=False)
        if rel is None:
            continue
        if len(e["content"].encode("utf-8")) > R.MAX_EDIT_BYTES:
            defects.append(_d("FILE_TOO_LARGE", f"edits/{i}", f"'{rel}' is larger than {R.MAX_EDIT_BYTES // 1024} KB", "Make a smaller change."))
            continue
        if rel.endswith(".py"):
            try:
                compile(e["content"], rel, "exec", dont_inherit=True)
            except SyntaxError as exc:
                defects.append(_d("SYNTAX_ERROR", f"{rel}:{exc.lineno}", f"'{rel}' does not parse: {exc.msg}",
                                  f"Fix the syntax error at line {exc.lineno}."))
                continue
        edits.append({"path": rel, "content": e["content"]})
    for i, raw in enumerate(out.get("deletions") or []):
        rel = path_ok(raw, f"deletions/{i}", deleting=True)
        if rel is not None:
            deletions.append(rel)
    if defects:
        return defects, edits, deletions

    patch = R.make_patch(repo, edits, deletions)
    added, removed = R.changed_lines(patch)
    if not patch.strip():
        return [_d("NO_CHANGE", "edits", "the change set leaves every file as it is", "Change the code so that the task is done.")], edits, deletions
    for path, line in added:
        if not R.is_test(path) and any(p.search(line) for p in R.TEST_DETECTION):
            defects.append(_d("TEST_DETECTION", path, f"added code checks whether it runs under a test: '{line.strip()[:120]}'",
                              "Remove it. The code must behave the same with and without the tests."))
    limit = int(inputs.get("max_changed_lines") or 400)
    if len(added) + len(removed) > limit:
        defects.append(_d("DIFF_TOO_LARGE", "edits", f"the change adds or removes {len(added) + len(removed)} lines; the run allows {limit}",
                          "Make the smallest change that does the task."))
    if str(out.get("patch") or "") != patch:
        defects.append(_d("PATCH_MISMATCH", "patch", "the `patch` field is not the diff of the edits against the repository",
                          "Build the patch from the edits; do not write it by hand."))
    return defects, edits, deletions


def review_defects(patch: str, findings: list[Any], R: Any) -> list[Defect]:
    added = {line.strip() for _, line in R.changed_lines(patch)[0]}
    out = []
    for f in findings or []:
        evidence = str((f or {}).get("evidence") or "").strip() if isinstance(f, dict) else ""
        if evidence and evidence in added:
            out.append(_d("REVIEW_FINDING_UNRESOLVED", str(f.get("location") or "patch"),
                          f"the reviewer objected to the line '{evidence[:120]}' and the change still adds it",
                          "Solve the problem the reviewer described; do not keep this line."))
    return out


def change(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    R = _load("rules.py")
    inputs = _inputs(ctx)
    upstream = (ctx.extra.get("upstream") or {}).get("prepare") or {}
    repo, defects = _source(ctx, R, upstream.get("files") if isinstance(upstream.get("files"), dict) else None)
    if defects:
        return _verdict(defects, deny=True)
    defects, edits, deletions = static_defects(ctx.output, repo, inputs, R)
    out = ctx.output if isinstance(ctx.output, dict) else {}
    if not defects:
        defects += review_defects(str(out.get("patch") or ""), ctx.extra.get("review_findings") or [], R)
    if not defects and ctx.workspace:
        ws = Path(ctx.workspace)
        try:
            same = (json.loads((ws / "changeset.json").read_text(encoding="utf-8")) == out
                    and (ws / "change.patch").read_text(encoding="utf-8") == out.get("patch"))
        except (OSError, json.JSONDecodeError):
            same = False
        if not same:
            defects.append(_d("ARTIFACT_MISMATCH", "changeset.json", "changeset.json / change.patch on disk differ from the output",
                              "Write exactly the returned change set and patch."))
    if defects:
        return _verdict(defects)
    try:
        result = R.run_check(repo, R.check_argv(inputs), edits, deletions,
                             timeout_s=float(inputs.get("check_timeout_s") or 120), strict=inputs.get("sandbox") == "strict")
    except SandboxUnavailable as exc:
        return _verdict([_d("SANDBOX_UNAVAILABLE", "sandbox", str(exc),
                            "Run on a machine with bwrap or unprivileged user namespaces, or start the run without sandbox=strict.")], deny=True)
    if result.timed_out:
        defects.append(_d("CHECK_TIMEOUT", "check", f"the check did not finish within {float(inputs.get('check_timeout_s') or 120):g} seconds",
                          "Remove whatever makes the code hang (an endless loop, a wait for input or for the network)."))
    elif not result.ok:
        defects.append(_d("CHECK_FAILED", "check", f"the check exits with {result.returncode} when the change is applied:\n{R.tail(result.output)}",
                          "Change the code so that the check passes. The tests are right; do not work around them."))
    return _verdict(defects, isolation=result.isolation, check_ok=result.ok, duration_s=result.duration_s)


# ---- package ------------------------------------------------------------------------------------- #


def packaged(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    out = ctx.output if isinstance(ctx.output, dict) else {}
    accepted = (ctx.extra.get("upstream") or {}).get("implement") or {}
    defects = []
    ws = Path(ctx.workspace) if ctx.workspace else None
    try:
        patch = (ws / "change.patch").read_text(encoding="utf-8") if ws else ""
        report = (ws / "report.md").read_text(encoding="utf-8") if ws else ""
    except OSError:
        patch, report = "", ""
    if patch != accepted.get("patch") or not patch:
        defects.append(_d("REPORT_INVALID", "change.patch", "change.patch is not the patch the change gate accepted", "Do not rewrite the patch."))
    if not report.strip() or not (out.get("after") or {}).get("ok"):
        defects.append(_d("REPORT_INVALID", "report.md", "the final check did not pass, or the report is missing",
                          "The change must pass the check again when the report is written."))
    return _verdict(defects, deny=True)


# ---- review -------------------------------------------------------------------------------------- #


def review(ctx: HookContext, config: dict[str, Any] | None = None) -> GateVerdict:
    """A reviewer may only object to something that is in the patch: `evidence` must be one of its changed lines."""
    R = _load("rules.py")
    out = ctx.output if isinstance(ctx.output, dict) else {}
    patch = str(((ctx.extra.get("upstream") or {}).get("implement") or {}).get("patch") or "")
    added, removed = R.changed_lines(patch)
    lines = {line.strip() for _, line in added + removed if line.strip()}
    defects = []
    if not isinstance(out.get("findings"), list):
        defects.append(_d("SCHEMA_INVALID", "findings", "the review must have a `findings` list", "Return {findings: [...]}."))
    for i, f in enumerate(out.get("findings") or []):
        evidence = str((f or {}).get("evidence") or "").strip() if isinstance(f, dict) else ""
        if not evidence or evidence not in lines:
            defects.append(_d("FINDING_NOT_GROUNDED", f"findings/{i}",
                              f"`evidence` ('{evidence[:100]}') must be one changed line of the patch, copied exactly",
                              "Quote the line you object to, or drop the finding if nothing in the patch shows the problem."))
    try:
        on_disk = json.loads((Path(ctx.workspace) / "review.json").read_text(encoding="utf-8")) if ctx.workspace else out
    except (OSError, json.JSONDecodeError):
        on_disk = None
    if not defects and on_disk != out:
        defects.append(_d("ARTIFACT_MISMATCH", "review.json", "review.json differs from the review that was returned", "Write the returned review."))
    return _verdict(defects)
