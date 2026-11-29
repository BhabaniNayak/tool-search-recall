"""Convert BFCL function docs to API tool definitions (Claude and OpenAI shapes).

Only type names are mapped and malformed bits repaired; names and description
text pass through unchanged (except tool names with characters the APIs reject,
see `api_name`), so the live search indexes the same text as the offline BM25.
BFCL's "response" (return schema) is dropped.
"""
from __future__ import annotations

import re

_TYPES = {"dict": "object", "float": "number", "double": "number", "long": "integer", "int": "integer",
          "tuple": "array", "list": "array", "bool": "boolean", "str": "string", "any": None,
          "hashmap": "object", "map": "object", "char": "string", "byte": "integer", "short": "integer"}
_VALID = {"object", "number", "integer", "array", "boolean", "string", "null"}
_KEEP = {"type", "properties", "required", "description", "items", "enum", "default"}
_NAME_OK = re.compile(r"[^a-zA-Z0-9_-]")
_PROP_OK = re.compile(r"[^a-zA-Z0-9_.-]")


def _prop_key(k: str, used: set) -> str:
    """Property keys must match ^[a-zA-Z0-9_.-]{1,64}$ (unchanged when already valid)."""
    base = _PROP_OK.sub("_", str(k))[:64] or "arg"
    key, i = base, 2
    while key in used:
        key = f"{base[:60]}_{i}"
        i += 1
    used.add(key)
    return key


def _map_type(v):
    if isinstance(v, list):
        v = next((x for x in v if x != "null"), "string")
    t = str(v).strip().lower()
    t = _TYPES.get(t, t)
    if t is None:
        return None
    return t if t in _VALID else "string"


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
            t = _map_type(v)
            if t is not None:
                out["type"] = t
        elif k == "properties":
            used: set = set()
            renamed = {}
            props = {}
            for n, sp in (v.items() if isinstance(v, dict) else []):
                key = _prop_key(n, used)
                renamed[str(n)] = key
                props[key] = _convert(sp) if isinstance(sp, dict) else {"type": "string"}
            out["properties"] = props
            out["_renamed"] = renamed
        elif k == "items":
            out["items"] = _convert(v) if isinstance(v, dict) else {"type": "string"}
        elif k == "enum":
            if isinstance(v, list) and v:
                out["enum"] = v
        elif k == "description":
            out["description"] = str(v)
        else:
            out[k] = _convert(v)
    if out.get("type") == "array" and "items" not in out:
        out["items"] = {"type": "string"}
    renamed = out.pop("_renamed", {})
    if "required" in out:
        if isinstance(out["required"], list):  # keep [] as-is: native defs must stay byte-identical
            req = [renamed.get(str(r), r) for r in out["required"]]
            out["required"] = [r for r in req if r in out.get("properties", {})]
        else:
            out.pop("required")
    if "enum" in out and out.get("type") in ("number", "integer", "boolean"):
        out.pop("enum")  # BFCL sometimes lists string enums on numeric fields
    return out


def api_name(name: str) -> str:
    """Tool names must match ^[a-zA-Z0-9_-]{1,64}$ (both vendors)."""
    return _NAME_OK.sub("_", name)[:64] or "tool"


def input_schema(fn: dict) -> dict:
    schema = _convert(fn.get("parameters") or {})
    schema["type"] = "object"
    if not isinstance(schema.get("properties"), dict):
        schema["properties"] = {}
    return schema


def to_api_tool(fn: dict, defer: bool = True, name: str | None = None) -> dict:
    tool = {"name": name or fn["name"], "description": str(fn.get("description", "")), "input_schema": input_schema(fn)}
    if defer:
        tool["defer_loading"] = True
    return tool
