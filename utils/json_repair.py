"""Repair truncated JSON from LLM responses (caused by max_tokens cutoff)."""

import json
import re


def repair_json(raw: str) -> dict:
    """Try to parse JSON, repairing common truncation issues if needed."""
    if not raw or not raw.strip():
        raise json.JSONDecodeError("Empty response from API", "", 0)

    # First try normal parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strip markdown fences
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    # Try again after stripping
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Truncated string: close any open quotes, brackets, braces
    repaired = text.rstrip()

    # If ends mid-string, close the string and truncate the value
    if repaired.count('"') % 2 == 1:
        repaired += '..."'

    # Close any open structures
    open_braces = repaired.count("{") - repaired.count("}")
    open_brackets = repaired.count("[") - repaired.count("]")

    # Add missing closing brackets/braces
    repaired += "]" * max(0, open_brackets)
    repaired += "}" * max(0, open_braces)

    # Remove trailing commas before closing braces/brackets
    repaired = re.sub(r',\s*([}\]])', r'\1', repaired)

    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        raise
