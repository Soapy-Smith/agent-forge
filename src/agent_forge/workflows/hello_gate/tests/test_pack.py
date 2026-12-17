"""Regression test for the `hello_gate` pack: run it offline and assert what the gates decided.

    pytest src/agent_forge/workflows/hello_gate/tests -q
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from agent_forge.engine import run_workflow

PACK = Path(__file__).resolve().parents[1]


def test_repairs_then_accepts(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FORGE_PROFILE", "mock")
    result = asyncio.run(run_workflow(PACK, {"topic": "release checklists"}, runs_root=tmp_path / "runs"))
    assert result.status == "ACCEPTED", result.reason
    assert result.nodes["write"]["attempts"] == 2  # thin first draft rejected, repair accepted
    assert "## Next steps" in (result.run_dir / "workspace" / "note.md").read_text()
