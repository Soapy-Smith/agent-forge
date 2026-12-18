"""Run a fixed command over untrusted code with as much isolation as this machine offers.

A code-change workflow has to execute code a model just wrote (its tests). The command line is
never the model's: it comes from the run inputs or the contract. What the model controls is the
code that command loads, so the command runs here:

* in a **throwaway copy** of the directory (the caller's files are never touched by the run);
* with a **scrubbed environment** (no API keys, tokens or proxy settings reach it; HOME is a
  temporary directory);
* under **resource limits** (CPU seconds, address space, file size, wall-clock timeout; the whole
  process group is killed on timeout);
* with **no network** when the machine can provide that: ``bwrap`` (also makes the rest of the
  filesystem read-only) or ``unshare --user --net``.

What was actually achieved is returned with every result (``isolation``) and is meant to be shown
to the human who approves the change. ``require_network_isolation=True`` turns "could not isolate"
into :class:`SandboxUnavailable`, so a gate can fail closed instead of running unisolated.

This is defence in depth, not a security boundary against a determined attacker: without bwrap the
process can still read whatever the calling user can read. Review the isolation line.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = ["SandboxResult", "SandboxUnavailable", "capabilities", "run_in_copy", "run_sandboxed", "scrubbed_env"]

MAX_OUTPUT = 200_000
#: Environment variables that are passed through. Everything else (keys, tokens, proxies) is dropped.
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM", "SYSTEMROOT", "TMPDIR")
COPY_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules",
                                     ".venv", "venv", "*.pyc")


class SandboxUnavailable(RuntimeError):
    """The isolation the caller required cannot be provided on this machine."""


@dataclass
class SandboxResult:
    argv: list[str]
    returncode: int | None
    output: str  # stdout and stderr interleaved, capped
    timed_out: bool
    duration_s: float
    isolation: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _works(argv: list[str]) -> bool:
    try:
        return subprocess.run(argv, capture_output=True, timeout=10, check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@lru_cache(maxsize=1)
def capabilities() -> dict[str, Any]:
    """What this machine can do. Probed once per process by actually running each wrapper."""
    posix = os.name == "posix"
    bwrap = shutil.which("bwrap") if posix else None
    unshare = shutil.which("unshare") if posix else None
    true = shutil.which("true") or "/bin/true"
    has_bwrap = bool(bwrap) and _works([bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                                        "--unshare-net", true])
    has_unshare = bool(unshare) and _works([unshare, "--user", "--map-root-user", "--net", "--", true])
    method = "bwrap" if has_bwrap else "unshare" if has_unshare else "none"
    return {"method": method, "network_isolation": method != "none", "filesystem_readonly": method == "bwrap",
            "resource_limits": posix, "bwrap": bwrap if has_bwrap else None, "unshare": unshare if has_unshare else None}


def scrubbed_env(home: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
    env.update(HOME=str(home), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", NO_COLOR="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1")
    env.update(extra or {})
    return env


def _limits(cpu_s: int, memory_mb: int, file_mb: int):
    def apply() -> None:  # runs in the child, before exec
        import resource

        for what, value in ((resource.RLIMIT_CPU, cpu_s), (resource.RLIMIT_AS, memory_mb * 1024 * 1024),
                            (resource.RLIMIT_FSIZE, file_mb * 1024 * 1024), (resource.RLIMIT_CORE, 0)):
            with contextlib.suppress(ValueError, OSError):
                resource.setrlimit(what, (value, value))

    return apply


def run_sandboxed(
    argv: list[str], cwd: Path, *, timeout_s: float = 120, memory_mb: int = 2048, file_mb: int = 64,
    require_network_isolation: bool = False, env: dict[str, str] | None = None, home: Path | None = None,
) -> SandboxResult:
    """Run ``argv`` in ``cwd`` (which the command may modify) under the isolation described above."""
    if not argv or not all(isinstance(a, str) for a in argv):
        raise ValueError("argv must be a non-empty list of strings")
    cwd = Path(cwd).resolve()
    caps = capabilities()
    if require_network_isolation and not caps["network_isolation"]:
        raise SandboxUnavailable(
            "network isolation was required, but neither bwrap nor `unshare --user --net` works on this machine")
    own_home = home is None
    home = Path(tempfile.mkdtemp(prefix="af-home-")) if own_home else Path(home)
    if caps["method"] == "bwrap":
        wrapped = [caps["bwrap"], "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                   "--bind", str(cwd), str(cwd), "--bind", str(home), str(home), "--unshare-net", "--unshare-pid",
                   "--die-with-parent", "--chdir", str(cwd), *argv]
    elif caps["method"] == "unshare":
        wrapped = [caps["unshare"], "--user", "--map-root-user", "--net", "--", *argv]
    else:
        wrapped = list(argv)
    isolation = {"method": caps["method"], "network": "none" if caps["network_isolation"] else "host",
                 "filesystem": "read-only outside the working copy" if caps["filesystem_readonly"] else "working copy only by convention",
                 "environment": "scrubbed", "limits": {"timeout_s": timeout_s, "memory_mb": memory_mb, "file_mb": file_mb}
                 if caps["resource_limits"] else "timeout only"}
    kwargs: dict[str, Any] = {}
    if caps["resource_limits"]:
        kwargs.update(preexec_fn=_limits(int(timeout_s) + 5, memory_mb, file_mb), start_new_session=True)
    started = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.Popen(
            wrapped, cwd=str(cwd), env=scrubbed_env(home, env), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)
    except OSError as exc:
        if own_home:
            shutil.rmtree(home, ignore_errors=True)
        return SandboxResult(list(argv), None, f"could not start: {exc}", False, 0.0, isolation)
    try:
        raw, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(OSError):
            if caps["resource_limits"]:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        raw, _ = proc.communicate()
    finally:
        if own_home:
            shutil.rmtree(home, ignore_errors=True)
    text = (raw or b"").decode("utf-8", errors="replace")
    if len(text) > MAX_OUTPUT:
        text = text[: MAX_OUTPUT // 2] + "\n... [output cut] ...\n" + text[-MAX_OUTPUT // 2:]
    return SandboxResult(list(argv), proc.returncode, text, timed_out, round(time.monotonic() - started, 3), isolation)


def run_in_copy(argv: list[str], source: Path, **kwargs: Any) -> SandboxResult:
    """Copy ``source`` to a temporary directory, run ``argv`` there, delete the copy.

    The command can write whatever it likes into the copy; ``source`` stays exactly as it was.
    """
    source = Path(source).resolve()
    if not source.is_dir():
        raise ValueError(f"not a directory: {source}")
    with tempfile.TemporaryDirectory(prefix="af-sandbox-") as tmp:
        work = Path(tmp) / "work"
        shutil.copytree(source, work, ignore=COPY_IGNORE, symlinks=True)
        return run_sandboxed(argv, work, **kwargs)


def resolve_python(argv: list[str]) -> list[str]:
    """``python ...`` means the interpreter agent-forge itself runs under."""
    if argv and argv[0] in ("python", "python3"):
        return [sys.executable, *argv[1:]]
    return list(argv)
