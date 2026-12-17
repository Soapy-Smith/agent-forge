"""Offline stand-in model for the `hello_gate` pack.

When the active model profile routes to `mock/...` models (the default), the engine calls
`responder(model, messages, params)` instead of a real provider, so the pack runs with no API
key, no network and no cost. It is deterministic on purpose: the first draft is deliberately
too thin, so you can watch the gate reject it and the repair attempt fix it.
"""
from __future__ import annotations

import re
from typing import Any


def responder(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any]:
    prompt = "\n".join(str(m.get("content", "")) for m in messages)
    match = re.search(r"^TOPIC: (.+)$", prompt, re.MULTILINE)
    topic = match.group(1).strip() if match else "the topic"
    if "DEFECTS TO FIX" not in prompt:
        return {"title": f"Note on {topic}", "body_markdown": f"{topic} matters."}
    return {
        "title": f"Note on {topic}",
        "body_markdown": (
            "## Summary\n\n"
            f"This note covers {topic}. It states what the subject is, why it matters to the reader, "
            "and which constraints apply, in plain language that can be checked against the sources.\n\n"
            "## Next steps\n\n"
            "- Confirm the scope with the owner of the work.\n"
            "- Collect the evidence that supports each statement above.\n"
            "- Review the note with one person who was not involved in writing it.\n"
        ),
    }
