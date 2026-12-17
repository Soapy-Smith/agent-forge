"""Worker for the `hello_gate` pack.

A worker is `async def run(ctx: WorkerContext) -> dict | pydantic.BaseModel`. It may call the
model (`ctx.llm`) and the sandboxed tools (`ctx.harness`), and nothing else. On a repair
attempt `ctx.defects` holds the gates' work orders and `ctx.previous_output` the last output.
"""
from __future__ import annotations

from typing import Any

from agent_forge.runtime.types import WorkerContext

NOTE_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "body_markdown": {"type": "string"}},
    "required": ["title", "body_markdown"],
    "additionalProperties": False,
}


async def run(ctx: WorkerContext) -> dict[str, Any]:
    inputs = ctx.inputs["inputs"]
    user = (
        f"TOPIC: {inputs['topic']}\n"
        f"AUDIENCE: {inputs.get('audience') or 'a general reader'}\n"
        "Write a short markdown note with a '## Summary' section and a '## Next steps' section."
    )
    if ctx.defects:  # the gates said no: fix exactly what they asked for
        orders = "\n".join(f"- {d.code} at {d.location}: {d.message} -> {d.remediation_action}" for d in ctx.defects)
        user += f"\n\nDEFECTS TO FIX from the previous attempt:\n{orders}"
    response = await ctx.llm.complete(
        ctx.role,
        [{"role": "system", "content": "You write concise, concrete notes. Reply with JSON only."},
         {"role": "user", "content": user}],
        json_schema=NOTE_SCHEMA,
        node_id=ctx.node_id,
    )
    note = response.parsed
    text = f"# {note['title'].strip()}\n\n{note['body_markdown'].strip()}\n"
    written = await ctx.harness.call_tool(
        "write_file", {"path": "note.md", "content": text}, node_id=ctx.node_id, attempt=ctx.attempt
    )
    if not written.ok:
        raise RuntimeError(f"write_file failed: {written.error}")
    return {"title": note["title"].strip(), "artifact": "note.md", "words": len(text.split())}
