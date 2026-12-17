"""OnError gate: decide whether a worker failure is worth another attempt.

The bounded loop retries a failed attempt by default. Some failures cannot be repaired by
trying again - the corpus is missing, a tool is forbidden by the contract, a write was refused
by the permission boundary. Retrying those only burns budget, so this gate turns them into a
hard ``deny`` and the node ends BLOCKED on the spot with a precise reason.

The workers raise ``ToolFailure("<CODE>: <message>")`` (see workers/common.py); the code is the
harness defect code of the failed tool call.

Config:
  fatal_codes: list[str]   tool defect codes that end the node (default ``FATAL_CODES``)
"""
from __future__ import annotations

import re
from typing import Any

from agent_forge.runtime.types import Defect, GateVerdict, HookContext

FATAL_CODES = [
    "CORPUS_MISSING",
    "TOOL_FORBIDDEN",
    "TOOL_NOT_ALLOWED",
    "TOOL_UNKNOWN",
    "NETWORK_DISABLED",
    "NETWORK_FORBIDDEN",
    "PERMISSION_DENIED",
    "FORBIDDEN_PATH",
    "SECRET_DETECTED",
    "APPROVAL_REQUIRED",
    "FILE_TOO_LARGE",  # a corpus file over the read limit: retrieval cannot hash it
]
_CODE_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]{2,})\s*:")


def classify(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    if ctx.tool_name:  # a tool's own exception: the harness already turned it into a typed result
        return GateVerdict.allow(gate="on_error")
    fatal = [str(c) for c in (config.get("fatal_codes") or FATAL_CODES)]
    m = _CODE_RE.match(ctx.error or "")
    code = m.group(1) if m else ""
    if code in fatal:
        return GateVerdict.deny(
            gate="on_error",
            reason=f"non-retryable tool failure {code}",
            defects=[Defect(
                code="TOOL_FAILURE_FATAL",
                location=ctx.node_id,
                message=f"node '{ctx.node_id}' cannot continue: {ctx.error}",
                remediation_action=(
                    f"{code} cannot be fixed by another attempt. An operator must change the run's "
                    "configuration (corpus, contract or policy) and resume the run."
                ),
            )],
        )
    return GateVerdict.allow(gate="on_error", reason="retryable")


gate = classify  # entry point referenced by contract.yaml
