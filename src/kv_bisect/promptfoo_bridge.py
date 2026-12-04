"""Promptfoo Python provider and assertion. This module is copied unchanged by suite export-promptfoo."""
import json
import os
from pathlib import Path

from kv_bisect.chat_http import chat_client


def _entry(context):
    records = json.loads(Path(__file__).with_name("requests.json").read_text(encoding="utf-8"))
    return records[context["vars"]["target"]]


def call_api(prompt, options, context):
    url = os.environ.get("OPENAI_BASE_URL")
    if not url:
        return {"error": "Set OPENAI_BASE_URL to the intended Chat Completions endpoint."}
    body = _entry(context)["request"]
    try:
        return {"output": chat_client(url)(body)}
    except (ValueError, OSError) as exc:
        return {"error": str(exc)}


def get_assert(output, context):
    expected = _entry(context)["expected"]
    ok = isinstance(output, str) and output.strip().casefold() == expected.strip().casefold()
    return {"pass": ok, "score": int(ok), "reason": f"Expected {expected!r}; observed {output!r}."}
