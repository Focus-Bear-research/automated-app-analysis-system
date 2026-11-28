"""Tolerant extraction of one JSON object from an LLM reply.

Handles the usual mess (code fences, prose around the JSON, trailing commas)
with a small string-aware scanner instead of regex recursion, which Python's
``re`` does not support. Anything that still cannot be parsed, including a
reply cut off mid-object, raises ``LlmParseError``: callers must record that as
an error, never as "no features found".
"""
from __future__ import annotations

import json
from typing import Any

OBJECT_OPEN = "{"
OBJECT_CLOSE = "}"
ARRAY_CLOSE = "]"
STRING_QUOTE = '"'
ESCAPE = "\\"
COMMA = ","
CLOSERS = (OBJECT_CLOSE, ARRAY_CLOSE)


class LlmParseError(ValueError):
    """The reply did not contain a complete, valid JSON object."""


def find_first_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` span, or None if it never closes."""
    start = text.find(OBJECT_OPEN)
    if start == -1:
        return None
    depth = 0
    in_string = False
    is_escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if is_escaped:
                is_escaped = False
            elif char == ESCAPE:
                is_escaped = True
            elif char == STRING_QUOTE:
                in_string = False
            continue
        if char == STRING_QUOTE:
            in_string = True
        elif char == OBJECT_OPEN:
            depth += 1
        elif char == OBJECT_CLOSE:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def strip_trailing_commas(json_text: str) -> str:
    """Drop commas that directly precede ``}`` or ``]``, outside strings."""
    kept: list[str] = []
    in_string = False
    is_escaped = False
    for index, char in enumerate(json_text):
        if in_string:
            kept.append(char)
            if is_escaped:
                is_escaped = False
            elif char == ESCAPE:
                is_escaped = True
            elif char == STRING_QUOTE:
                in_string = False
            continue
        if char == STRING_QUOTE:
            in_string = True
        if char == COMMA and json_text[index + 1 :].lstrip().startswith(CLOSERS):
            continue
        kept.append(char)
    return "".join(kept)


def extract_json_object(reply: str) -> dict[str, Any]:
    """Parse the first JSON object in an LLM reply.

    Raises:
        LlmParseError: no complete object, invalid JSON, or not an object.
    """
    candidate = find_first_json_object(reply or "")
    if candidate is None:
        raise LlmParseError("no complete JSON object in reply (missing or truncated)")
    for attempt in (candidate, strip_trailing_commas(candidate)):
        try:
            parsed = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise LlmParseError("reply contains braces but not valid JSON")
