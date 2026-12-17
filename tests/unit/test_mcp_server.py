"""MCP server: service layer plus a real stdio round trip (initialize, tools/list, tools/call)."""
from __future__ import annotations

import json
import sys

import pytest

from agent_forge.engine import resolve_workflow_dir
from agent_forge.mcp_server import ForgeService, ServiceError, input_schema_for, tool_name_for
from agent_forge.runtime.contracts import load_contract

QUESTION = "What was Northwind Robotics revenue in FY2025?"


def test_tool_schema_comes_from_the_contract():
    contract = load_contract(resolve_workflow_dir("verified_brief"))
    schema = input_schema_for(contract)
    assert schema["required"] == ["question"] and schema["properties"]["max_claims"]["type"] == "integer"
    assert tool_name_for("verified_brief") == "run_verified_brief"


async def test_service_runs_and_reads_back(tmp_path):
    svc = ForgeService(runs_root=tmp_path)
    assert "verified_brief" in json.dumps(await svc.list_workflows())
    out = await svc.run_workflow("verified_brief", {"question": QUESTION})
    assert out["status"] == "ACCEPTED"
    art = await svc.get_artifact(out["run_id"], "brief.md")
    assert "[C1]" in json.dumps(art)
    with pytest.raises(ServiceError):
        await svc.get_artifact(out["run_id"], "../state.json")
    assert (await svc.verify_trace(out["run_id"]))["ok"]


async def test_stdio_round_trip(tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable, args=["-m", "agent_forge.mcp_server", "--runs-root", str(tmp_path)]
    )
    async with stdio_client(params) as (read, write), mcp.ClientSession(read, write) as session:
        await session.initialize()
        names = {t.name for t in (await session.list_tools()).tools}
        assert {"run_verified_brief", "list_workflows", "get_run", "get_artifact", "verify_trace"} <= names
        assert not any("approve" in n for n in names), "approval is a human action, not an MCP tool"
        res = await session.call_tool("run_verified_brief", {"question": QUESTION})
        text = json.dumps([getattr(c, "text", "") for c in res.content]) + json.dumps(res.structured_content or {}, default=str)
        assert "ACCEPTED" in text
