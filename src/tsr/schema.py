"""Convert BFCL function docs to Claude API tool definitions.

BFCL uses a JSON-Schema dialect ("dict", "float"). Only the type names are
mapped; names and description text are passed through unchanged, so the live
search indexes the same text as the offline BM25. The BFCL "response" field (the
return schema) is dropped: tool definitions have no place for it, and the offline
index never used it.
"""
from __future__ import annotations

_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": None}
_KEEP = {"type", "properties", "required", "description", "items", "enum", "default"}


def _convert(node):
    if isinstance(node, list):
        return [_convert(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k not in _KEEP:
            continue
        if k == "type":
            t = _TYPES.get(v, v)
            if t is not None:
                out["type"] = t
        elif k == "properties":
            out["properties"] = {name: _convert(spec) for name, spec in v.items()}
        else:
            out[k] = _convert(v)
    return out


def to_api_tool(fn: dict, defer: bool = True) -> dict:
    schema = _convert(fn.get("parameters") or {"type": "object", "properties": {}})
    schema["type"] = "object"
    schema.setdefault("properties", {})
    tool = {"name": fn["name"], "description": fn.get("description", ""), "input_schema": schema}
    if defer:
        tool["defer_loading"] = True
    return tool
