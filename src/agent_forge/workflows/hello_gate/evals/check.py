"""Deterministic gate for the `hello_gate` pack: the definition of done, as code.

A python gate is `def check(ctx: HookContext, config: dict) -> GateVerdict | dict`.
It never calls a model. Each defect is a work order: a stable code, where, what, how to fix.
This file is immutable during a run (contract.immutable_paths covers evals/**).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_forge.runtime.types import Defect, GateVerdict, HookContext


def check(ctx: HookContext, config: dict[str, Any]) -> GateVerdict:
    rel = config.get("path", "note.md")
    path = Path(ctx.workspace) / rel
    if not path.is_file():
        return GateVerdict.repair(reason="note missing", defects=[Defect(
            code="NOTE_MISSING", location=rel, message=f"{rel} was not written",
            remediation_action=f"Write the note to {rel} with the write_file tool.")])
    text = path.read_text(encoding="utf-8")
    defects: list[Defect] = []
    words, min_words = len(text.split()), int(config.get("min_words", 40))
    if words < min_words:
        defects.append(Defect(
            code="NOTE_TOO_SHORT", location=rel, message=f"the note has {words} words; at least {min_words} are required",
            remediation_action=f"Expand the note to at least {min_words} words of concrete content."))
    for heading in config.get("required_headings", []):
        if heading.lower() not in text.lower():
            defects.append(Defect(
                code="SECTION_MISSING", location=rel, message=f"the section '{heading}' is missing",
                remediation_action=f"Add a '{heading}' section."))
    if defects:
        return GateVerdict.repair(reason=f"{len(defects)} quality defect(s)", defects=defects)
    return GateVerdict.allow(reason="note meets the definition of done")
