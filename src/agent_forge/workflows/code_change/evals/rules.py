"""Deterministic rules shared by the workers, the gates and the offline stand-in of code_change.

Pure functions over paths and text, plus the one place where the repository's check command is
run (always in a throwaway sandboxed copy, never in the repository itself).
"""
from __future__ import annotations

import difflib
import fnmatch
import hashlib
import json
import re
import shlex
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from agent_forge.runtime.sandbox import COPY_IGNORE, SandboxResult, resolve_python, run_sandboxed

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules", ".venv", "venv",
             ".tox", "dist", "build", ".idea", ".vscode"}
MAX_FILES = 3000
MAX_REPO_BYTES = 30 * 1024 * 1024
MAX_EDIT_BYTES = 200 * 1024
CONTEXT_BUDGET = 60_000  # characters of file content shown to the model
#: Existing files matching these are tests: a change may add tests but not edit or delete them.
TEST_GLOBS = ("tests/*", "test/*", "*/tests/*", "*/test/*", "test_*.py", "*/test_*.py", "*_test.py", "*/*_test.py",
              "*.test.*", "*.spec.*", "*/__tests__/*")
#: Files that decide what the check runs or how. A change may never touch them.
PROTECTED_GLOBS = ("conftest.py", "*/conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml", "setup.py",
                   "noxfile.py", "Makefile", "package.json", ".github/*", ".gitlab-ci.yml", ".pre-commit-config.yaml",
                   "*.lock", "requirements*.txt")
#: Code that behaves differently when it notices it is under test.
TEST_DETECTION = (re.compile(r"PYTEST_CURRENT_TEST"), re.compile(r"""["'](pytest|unittest|_pytest)["']\s+in\s+sys\.modules"""),
                  re.compile(r"sys\.modules\.get\(\s*[\"'](pytest|unittest)"), re.compile(r"_called_from_test"),
                  re.compile(r"process\.env\.(JEST_WORKER_ID|NODE_ENV)\s*===?\s*[\"']test"))
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
OPEN, CLOSE = "<<<TASK_JSON", "TASK_JSON>>>"


# ---- paths ------------------------------------------------------------------------------------- #


def safe_rel(path: Any) -> str | None:
    """The path as a clean repository-relative posix path, or None if it could leave the repository."""
    if not isinstance(path, str) or not path.strip() or "\\" in path or "\x00" in path:
        return None
    p = PurePosixPath(path.strip())
    if p.is_absolute() or any(part in ("..", "") for part in p.parts) or p.parts[0] in SKIP_DIRS:
        return None
    return str(p)


def _matches(rel: str, globs: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(rel, g) for g in globs)


def is_test(rel: str) -> bool:
    return _matches(rel, TEST_GLOBS)


def is_protected(rel: str) -> bool:
    return _matches(rel, PROTECTED_GLOBS)


def file_hash(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def scan(repo: Path) -> dict[str, str]:
    """rel path -> content hash for every file of the repository (build and VCS directories skipped)."""
    repo = Path(repo)
    out: dict[str, str] = {}
    total = 0
    for path in sorted(repo.rglob("*")):
        rel = path.relative_to(repo)
        if any(part in SKIP_DIRS for part in rel.parts) or path.suffix == ".pyc" or not path.is_file() or path.is_symlink():
            continue
        data = path.read_bytes()
        total += len(data)
        out[rel.as_posix()] = file_hash(data)
        if len(out) > MAX_FILES or total > MAX_REPO_BYTES:
            raise ValueError(f"the repository is too large for this pack (more than {MAX_FILES} files or "
                             f"{MAX_REPO_BYTES // (1024 * 1024)} MB)")
    return out


def repo_path(run_inputs: dict[str, Any], workflow_dir: str | Path) -> Path:
    given = str(run_inputs.get("repo") or "").strip()
    return Path(given).expanduser().resolve() if given else Path(workflow_dir) / "sample_repo"


def check_argv(run_inputs: dict[str, Any]) -> list[str]:
    return resolve_python(shlex.split(str(run_inputs.get("check") or "python -m pytest -q -p no:cacheprovider")))


# ---- change sets ------------------------------------------------------------------------------- #


def read_text(repo: Path, rel: str) -> str | None:
    path = Path(repo) / rel
    try:
        return path.read_text(encoding="utf-8") if path.is_file() else None
    except (OSError, UnicodeDecodeError):
        return None


def make_patch(repo: Path, edits: list[dict[str, Any]], deletions: list[str]) -> str:
    """Unified diff of the change set against the repository (a/ and b/ prefixes, sorted by path)."""
    parts: list[str] = []
    new = {str(e.get("path")): str(e.get("content") or "") for e in edits}
    for rel in sorted(set(new) | set(deletions)):
        before = read_text(repo, rel)
        after = None if rel in deletions else new.get(rel)
        a = (before or "").splitlines(keepends=True)
        b = (after or "").splitlines(keepends=True)
        diff = list(difflib.unified_diff(a, b, f"a/{rel}" if before is not None else "/dev/null",
                                         f"b/{rel}" if after is not None else "/dev/null", n=3))
        if diff:
            parts.append("".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in diff))
    return "".join(parts)


def changed_lines(patch: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(added, removed) as (path, line text) pairs."""
    added, removed, path = [], [], ""
    for line in patch.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else path
        elif line.startswith("--- "):
            path = line[6:] if line.startswith("--- a/") else path
        elif line.startswith("+"):
            added.append((path, line[1:]))
        elif line.startswith("-"):
            removed.append((path, line[1:]))
    return added, removed


def run_check(repo: Path, argv: list[str], edits: list[dict[str, Any]] | None = None, deletions: list[str] | None = None,
              *, timeout_s: float = 120, strict: bool = False) -> SandboxResult:
    """Copy the repository, lay the change set over the copy, run the check there, delete the copy."""
    with tempfile.TemporaryDirectory(prefix="af-change-") as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(repo, work, ignore=COPY_IGNORE, symlinks=True)
        for rel in deletions or []:
            (work / rel).unlink(missing_ok=True)
        for e in edits or []:
            target = work / str(e["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(e.get("content") or ""), encoding="utf-8")
        return run_sandboxed(argv, work, timeout_s=timeout_s, require_network_isolation=strict)


def tail(text: str, lines: int = 60, chars: int = 3500) -> str:
    """The end of a check's output, with run times blanked: "5 passed in 0.03s" differs from run to run, and a prompt
    that carries it makes two identical runs look different (a replay then reports a changed prompt)."""
    out = "\n".join(text.splitlines()[-lines:])
    return re.sub(r"\bin \d+(?:\.\d+)?\s?(?:s|ms|seconds?)\b(?: \(\d+:\d+:\d+\))?", "in <time>", out)[-chars:]


# ---- what the model is shown --------------------------------------------------------------------- #


def select_files(task: str, check_output: str, files: list[str], repo: Path, budget: int = CONTEXT_BUDGET) -> list[dict[str, str]]:
    """The files most likely to matter: named in the task or the failing output, then by shared identifiers."""
    words = {w.lower() for w in _WORD.findall(task)} | {w.lower() for w in _WORD.findall(tail(check_output, 80, 6000))}
    scored = []
    for rel in files:
        text = read_text(repo, rel)
        if text is None or len(text) > MAX_EDIT_BYTES:
            continue
        named = 6 if rel in task or rel in check_output or PurePosixPath(rel).name in check_output else 0
        overlap = len(words & {w.lower() for w in _WORD.findall(text)})
        scored.append((-(named + min(overlap, 40) / 8), rel, text))
    out, used = [], 0
    for _, rel, text in sorted(scored):
        if used + len(text) > budget:
            continue
        out.append({"path": rel, "content": text})
        used += len(text)
    return out


def task_block(payload: dict[str, Any]) -> str:
    """Machine-readable part of a prompt. File text sits inside JSON strings, so it cannot close the block."""
    return f"{OPEN}\n{json.dumps(payload, indent=1, ensure_ascii=False)}\n{CLOSE}"


def parse_task_block(content: str) -> dict[str, Any] | None:
    start = (content or "").find(OPEN + "\n")
    end = (content or "").rfind("\n" + CLOSE)
    if start < 0 or end < start:
        return None
    try:
        task = json.loads(content[start + len(OPEN) + 1:end])
    except json.JSONDecodeError:
        return None
    return task if isinstance(task, dict) else None
