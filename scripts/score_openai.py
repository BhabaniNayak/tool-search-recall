"""Score live tool-search runs (OpenAI conditions and the Claude Arm B run) on the
same footing, from what each search actually loaded:

  hit_loaded   gold tool was among the tools the search loaded that turn
  hit_first    ... loaded by the first search alone
  n_loaded     distinct tools loaded that turn (the cost side of recall)
  ns_hit       (OpenAI namespaced) the gold tool's namespace was in `paths`
  first_call_is_gold

Writes results/live_comparison.csv.gz (per gold tool) and prints a summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.data import CLASS_FILES, EXTRA_CLASS_FILES, PLUMBING, ROOT  # noqa: E402

NS_OF = {f: c for c, f in {**CLASS_FILES, **EXTRA_CLASS_FILES}.items()}
CLAUDE_SELF = "tool_search_tool_bm25"


def openai_searches(raw: list[dict]) -> list[dict]:
    """Pair each tool_search_call with the tools its output loaded (names only)."""
    out, pending = [], None
    for it in raw:
        if it["type"] == "tool_search_call":
            pending = dict(args=it.get("arguments") or {}, loaded=[])
            out.append(pending)
        elif it["type"] == "tool_search_output" and pending is not None:
            for tool in it.get("tools") or []:
                if tool.get("type") == "namespace" or tool.get("tools"):
                    pending["loaded"] += [x["name"] for x in tool.get("tools") or []]
                else:
                    pending["loaded"].append(tool["name"])
            pending = None
    return out


def score_openai(path: Path) -> list[dict]:
    rows = []
    for r in map(json.loads, path.read_text().splitlines()):
        if not r.get("ok"):
            continue
        ss = openai_searches(r["raw_output"])
        loaded = {n for s in ss for n in s["loaded"]}
        first = set(ss[0]["loaded"]) if ss else set()
        paths = {p for s in ss for p in (s["args"].get("paths") or [])}
        call = (r.get("first_call") or "::").split("::")[-1] or None
        for g in r["gold"]:
            cls, name = g.split(".", 1)
            rows.append(dict(system="openai", condition=r["condition"], model=r["model"], split=r["split"],
                             entry=r["entry"], turn=r["turn"], tool=g, plumbing=g in PLUMBING,
                             hit_loaded=name in loaded, hit_first=name in first, n_loaded=len(loaded),
                             n_searches=len(ss), ns_hit=CLASS_FILES.get(cls) in paths if r["condition"] != "bare" else None,
                             first_call_is_gold=call is not None and any(x.endswith("." + call) for x in r["gold"])))
        if not r["gold"]:
            rows.append(dict(system="openai", condition=r["condition"], model=r["model"], split=r["split"],
                             entry=r["entry"], turn=r["turn"], tool=None, n_loaded=len(loaded), n_searches=len(ss),
                             first_call=call, missing=r.get("missing")))
    return rows


def score_claude(path: Path, condition: str = "bm25_native") -> list[dict]:
    rows = []
    for r in map(json.loads, path.read_text().splitlines()):
        if not r.get("ok"):
            continue
        ss = [s for s in r["searches"] if isinstance(s.get("returned"), list)]
        loaded = {n for s in ss for n in s["returned"] if n != CLAUDE_SELF}
        first = {n for n in ss[0]["returned"] if n != CLAUDE_SELF} if ss else set()
        call = r.get("first_call")
        for g in r["gold"]:
            name = g.split(".", 1)[1]
            rows.append(dict(system="anthropic", condition=condition, model=r["model"], split=r["split"],
                             entry=r["entry"], turn=r["turn"], tool=g, plumbing=g in PLUMBING,
                             hit_loaded=name in loaded, hit_first=name in first, n_loaded=len(loaded),
                             n_searches=len(r["searches"]), ns_hit=None,
                             first_call_is_gold=call is not None and any(x.endswith("." + call) for x in r["gold"])))
    return rows


def live_summaries() -> None:
    """Per-condition turn-level summary (tokens, searches) and miss-turn behaviour."""
    runs = [("Anthropic BM25", "base", ROOT / "results/arm_b/base_claude-sonnet-5-5.jsonl", "claude"),
            ("Anthropic BM25", "miss", ROOT / "results/arm_b/miss_func_claude-sonnet-5-5.jsonl", "claude")]
    names = {"ns_native": "OpenAI namespaced", "ns_all": "OpenAI namespaced, all 11", "bare": "OpenAI bare functions"}
    for c, label in names.items():
        runs.append((label, "base", ROOT / f"results/openai/base_{c}_gpt-6.2-sol.jsonl", "openai"))
        runs.append((label, "miss", ROOT / f"results/openai/miss_func_{c}_gpt-6.2-sol.jsonl", "openai"))
    rows = []
    for label, kind, path, sysname in runs:
        if not path.exists():
            continue
        R = [r for r in map(json.loads, path.read_text().splitlines()) if r.get("ok")]
        for r in R:
            if sysname == "claude":
                # executed searches only (a search issued alongside a client tool call is never run)
                ss = [[n for n in s["returned"] if n != CLAUDE_SELF] for s in r["searches"] if isinstance(s.get("returned"), list)]
            else:
                ss = [x["loaded"] for x in openai_searches(r["raw_output"])]
            rows.append(dict(system=label, kind=kind, input_tokens=r.get("input_tokens", 0), output_tokens=r.get("output_tokens", 0),
                             n_searches=len(ss), empty_searches=sum(len(x) == 0 for x in ss),
                             any_empty=any(len(x) == 0 for x in ss), all_empty=bool(ss) and all(len(x) == 0 for x in ss),
                             called_tool=bool(r.get("first_call")), searched=bool(ss)))
    d = pd.DataFrame(rows)
    out = d.groupby(["system", "kind"]).mean(numeric_only=True).reset_index()
    out["n"] = d.groupby(["system", "kind"]).size().values
    g = d.groupby(["system", "kind"])[["empty_searches", "n_searches"]].sum()
    out["empty_search_share"] = (g.empty_searches / g.n_searches).values
    out.to_csv(ROOT / "results" / "live_summary.csv", index=False)
    print(out.round(3).to_string(index=False))


def main() -> None:
    rows = score_claude(ROOT / "results" / "arm_b" / "base_claude-sonnet-5-5.jsonl")
    for p in sorted((ROOT / "results" / "openai").glob("base_*_gpt-6.2-sol.jsonl")):
        rows += score_openai(p)
    d = pd.DataFrame([r for r in rows if r.get("tool")])
    d.to_csv(ROOT / "results" / "live_comparison.csv.gz", index=False)
    turn = d.groupby(["condition", "entry", "turn"]).agg(n_loaded=("n_loaded", "first"), n_searches=("n_searches", "first"),
                                                         first_ok=("first_call_is_gold", "first")).groupby("condition").mean()
    rec = d.groupby(["condition", "plumbing"])[["hit_loaded", "hit_first"]].mean().unstack("plumbing")
    print(rec.round(3)); print(turn.round(2))
    if d.ns_hit.notna().any():
        print("namespace chosen correctly:", d[d.ns_hit.notna()].groupby("condition").ns_hit.mean().round(3).to_dict())
    live_summaries()


if __name__ == "__main__":
    main()
