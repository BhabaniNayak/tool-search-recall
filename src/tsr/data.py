"""Load BFCL multi-turn tasks, their per-task tool catalogues, and a distractor pool.

BFCL data is pinned to gorilla commit 6ea5797 (see scripts/fetch_data.sh). The
multi-turn split was introduced in BFCL v3; the files now carry a v4 prefix.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

CLASS_FILES = {
    "GorillaFileSystem": "gorilla_file_system",
    "MathAPI": "math_api",
    "MessageAPI": "message_api",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "VehicleControlAPI": "vehicle_control",
}
# BFCL v4 memory / web classes are never "involved" in the multi-turn splits we
# score; they join the distractor pool. memory_vector duplicates memory_kv's names,
# so only memory_kv is used.
EXTRA_CLASS_FILES = {"MemoryKV": "memory_kv", "MemoryRecSum": "memory_rec_sum", "WebSearch": "web_search"}
SINGLE_TURN_FILES = [
    "BFCL_v4_live_multiple", "BFCL_v4_live_simple", "BFCL_v4_live_parallel",
    "BFCL_v4_live_parallel_multiple", "BFCL_v4_live_irrelevance", "BFCL_v4_live_relevance",
    "BFCL_v4_simple_python", "BFCL_v4_simple_java", "BFCL_v4_simple_javascript",
    "BFCL_v4_multiple", "BFCL_v4_parallel", "BFCL_v4_parallel_multiple", "BFCL_v4_irrelevance",
]

# "Plumbing": prerequisite / lookup calls that the user almost never asks for by name
# (navigate, log in, resolve an id). Reported separately so the headline "intent"
# recall is not dragged down by calls no retriever could infer from the utterance.
# Editable and versioned on purpose: every figure is also produced for ALL tools.
PLUMBING = frozenset({
    "GorillaFileSystem.cd", "GorillaFileSystem.ls", "GorillaFileSystem.pwd",
    "MessageAPI.get_user_id", "MessageAPI.list_users", "MessageAPI.message_login",
    "MessageAPI.message_get_login_status",
    "TwitterAPI.authenticate_twitter", "TwitterAPI.posting_get_login_status",
    "TicketAPI.ticket_login", "TicketAPI.ticket_get_login_status",
    "TradingBot.trading_login", "TradingBot.trading_get_login_status",
    "TradingBot.get_symbol_by_name", "TradingBot.get_current_time",
    "TravelAPI.authenticate_travel", "TravelAPI.travel_get_login_status",
    "TravelAPI.get_nearest_airport_by_city",
    "VehicleControlAPI.get_zipcode_based_on_city", "VehicleControlAPI.pressBrakePedal",
})

BFCL_PREFIX = re.compile(r"^This tool belongs to the .*?Tool description:\s*", re.S)


@dataclass
class Tool:
    id: str            # "Class.name" for multi-turn tools, "st:<file>:<name>" for distractors
    name: str
    description: str
    params: list[tuple[str, str]]  # (argument name, argument description), flattened
    source: str        # class name or single-turn file
    raw: dict | None = field(default=None, repr=False, compare=False)  # original BFCL function doc

    def text(self, strip_prefix: bool = False) -> str:
        d = BFCL_PREFIX.sub("", self.description) if strip_prefix else self.description
        parts = [self.name, d]
        for n, pd in self.params:
            parts += [n, pd]
        return " ".join(parts)


def _flatten_params(schema: dict | None, prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if not isinstance(schema, dict):
        return out
    for name, spec in (schema.get("properties") or {}).items():
        if not isinstance(spec, dict):
            continue
        out.append((name, str(spec.get("description", ""))))
        if spec.get("type") in ("dict", "object"):
            out += _flatten_params(spec, prefix + name + ".")
        items = spec.get("items")
        if isinstance(items, dict) and items.get("type") in ("dict", "object"):
            out += _flatten_params(items, prefix + name + ".")
    return out


def _tool(fn: dict, tid: str, source: str) -> Tool:
    return Tool(tid, fn["name"], str(fn.get("description", "")), _flatten_params(fn.get("parameters")), source, raw=fn)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def load_class_tools() -> dict[str, list[Tool]]:
    out = {}
    for cls, f in {**CLASS_FILES, **EXTRA_CLASS_FILES}.items():
        out[cls] = [_tool(fn, f"{cls}.{fn['name']}", cls) for fn in _jsonl(RAW / "multi_turn_func_doc" / f"{f}.json")]
    return out


def load_single_turn_pool(exclude_names: set[str]) -> list[Tool]:
    """Unique single-turn BFCL functions. Dedup key = (name, description). Any function
    whose name equals a multi-turn tool name is dropped, so an exact-name twin can
    never be scored as a 'miss' that was really a correct equivalent."""
    seen, pool, dropped = set(), [], 0
    for f in SINGLE_TURN_FILES:
        for e in _jsonl(RAW / f"{f}.json"):
            for fn in e.get("function", []):
                key = (fn["name"], str(fn.get("description", "")))
                if key in seen:
                    continue
                seen.add(key)
                if fn["name"].split(".")[-1] in exclude_names:
                    dropped += 1
                    continue
                pool.append(_tool(fn, f"st:{f}:{len(pool)}:{fn['name']}", f))
    load_single_turn_pool.dropped = dropped  # type: ignore[attr-defined]
    return pool


@dataclass
class Turn:
    entry_id: str
    split: str
    turn: int
    query: str
    gold: list[str]                 # tool ids required this turn (deduped, order kept)
    catalogue: list[str]            # native catalogue tool ids for this turn
    missing: list[str] = field(default_factory=list)  # miss_func: required tool withheld this turn


def _gt_names(calls: list[str]) -> list[str]:
    names = []
    for c in calls:
        n = c.split("(", 1)[0].strip()
        if n not in names:
            names.append(n)
    return names


def load_turns(split: str, class_tools: dict[str, list[Tool]]) -> list[Turn]:
    qs = _jsonl(RAW / f"BFCL_v4_multi_turn_{split}.json")
    ans = {a["id"]: a["ground_truth"] for a in _jsonl(RAW / "possible_answer" / f"BFCL_v4_multi_turn_{split}.json")}
    turns: list[Turn] = []
    for e in qs:
        excluded = set(e.get("excluded_function", []))
        native = [t.id for c in e["involved_classes"] for t in class_tools[c] if t.name not in excluded]
        name2id = {tid.split(".", 1)[1]: tid for tid in native}
        # miss_func: {"k": [names]} -> the function is absent for the user request at
        # turn k-1 (ground truth there is []), and restored on the (empty) turn k.
        miss = {int(k) - 1: v for k, v in (e.get("missed_function") or {}).items()}
        withheld: set[str] = set()
        for k, v in sorted(miss.items()):
            withheld |= set(v)
        gts = ans[e["id"]]
        for ti, msgs in enumerate(e["question"]):
            # tools withheld until their restore turn
            pending = {n for k, v in miss.items() if ti <= k for n in v}
            cat = [tid for tid in native if tid.split(".", 1)[1] not in pending]
            q = " ".join(m["content"] for m in msgs if m.get("role") == "user").strip()
            if not q:
                continue  # restore turns carry no user text
            gold_names = _gt_names(gts[ti]) if ti < len(gts) else []
            gold = [name2id[n] for n in gold_names if n in name2id]
            missing = [name2id[n] for n in miss.get(ti, []) if n in name2id]
            turns.append(Turn(e["id"], split, ti, q, gold, cat, missing))
    return turns
