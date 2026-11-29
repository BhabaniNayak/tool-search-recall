"""Join recall with tokens and latency; measure run-to-run variance.

Inputs: live runs (results/arm_b, results/openai), counted baselines
(results/token_counts.json), calibrated replay (results/arm_b/*_calibrated_scored.csv.gz).

Writes
  results/tokens_recall_points.csv  recall vs input tokens saved: live points at native
                                    size + Anthropic BM25 curve 50..2,000 tools
  results/latency.csv               per-call latency by condition (100-turn sample)
  results/variance.csv              recall per repeat, and turn-level agreement
  results/end_to_end.csv            first call correct, with vs without search (sample)
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_openai import CLAUDE_SELF, openai_searches  # noqa: E402
from tsr.data import PLUMBING, ROOT, load_turns  # noqa: E402
from tsr.eval import Universe, sample_distractors  # noqa: E402
from tsr.live import sample_turns  # noqa: E402

RES = ROOT / "results"
SIZES = ["native", "50", "100", "250", "500", "1000", "2000"]


def load(p: Path) -> list[dict]:
    return [r for r in map(json.loads, p.read_text().splitlines()) if r.get("ok")] if p.exists() else []


def loaded_names(r: dict) -> set:
    if "raw_output" in r:
        return {n for s in openai_searches(r["raw_output"]) for n in s["loaded"]}
    return {n for s in r.get("searches", []) if isinstance(s.get("returned"), list) for n in s["returned"] if n != CLAUDE_SELF}


def intent_recall(recs: list[dict]) -> tuple[float, int]:
    hits = [g.split(".", 1)[1] in loaded_names(r) for r in recs for g in r["gold"] if g not in PLUMBING]
    return (float(np.mean(hits)) if hits else float("nan")), len(hits)


def first_call_ok(r: dict) -> bool:
    c = r.get("first_call")
    if c and "::" in c:
        c = c.split("::")[-1]
    return bool(c) and any(g.endswith("." + c) for g in r["gold"])


def main() -> None:
    tc = json.loads((RES / "token_counts.json").read_text())
    key = lambda r: f"{r['entry']}|{r['turn']}"  # noqa: E731

    # ---------- tokens vs recall, live, native size
    pts = []
    a_base = tc["anthropic_baseline_turn"]
    o_base = {k: tc["openai_text_turn"][k] for k in tc["openai_text_turn"]}
    o_cat = tc["openai_catalogue_tools"]
    live = [("Anthropic BM25 (Claude query)", RES / "arm_b/base_claude-sonnet-5-5.jsonl", "anthropic"),
            ("OpenAI namespaced", RES / "openai/base_ns_native_gpt-6.2-sol.jsonl", "openai"),
            ("OpenAI namespaced, all 11", RES / "openai/base_ns_all_gpt-6.2-sol.jsonl", "openai"),
            ("OpenAI bare functions", RES / "openai/base_bare_gpt-6.2-sol.jsonl", "openai")]
    for label, path, vendor in live:
        recs = load(path)
        rec, n = intent_recall(recs)
        used = np.array([r["input_tokens"] for r in recs], float)
        if vendor == "anthropic":
            base = np.array([a_base[key(r)] for r in recs], float)
        else:
            base = np.array([o_base[key(r)] + o_cat["|".join(r["catalogue"])] for r in recs], float)
        pts.append(dict(kind="live", system=label, size="native", recall=rec, n_gold=n,
                        tokens_with_search=used.mean(), tokens_baseline=base.mean(),
                        saved=1 - used.sum() / base.sum(), output_tokens=np.mean([r["output_tokens"] for r in recs])))

    # ---------- Anthropic BM25 curve across sizes: counted baseline + measured search cost
    u = Universe.build()
    pred = tc["anthropic_tool_tokens_pred"]
    turns = load_turns("base", u.class_tools)
    by_entry: dict[str, list] = {}
    for t in turns:
        by_entry.setdefault(t.entry_id, []).append(t)
    scored = pd.read_csv(RES / "arm_b/base_claude-sonnet-5-5_calibrated_scored.csv.gz")
    scored["size"] = scored["size"].astype(str)
    claude = load(RES / "arm_b/base_claude-sonnet-5-5.jsonl")
    with_search_native = np.mean([r["input_tokens"] for r in claude])
    live2000 = load(RES / "arm_b/base_claude-sonnet-5-5_search_2000_s100_r1.jsonl")
    with_search_2000 = np.mean([r["input_tokens"] for r in live2000]) if live2000 else with_search_native
    for size in SIZES:
        extra = []
        for eid, ets in by_entry.items():
            native = list(dict.fromkeys(x for t in ets for x in t.catalogue))
            if size == "native":
                add = 0.0
            else:
                rng = np.random.default_rng(zlib.crc32(f"{eid}|{size}|0|uniform".encode()))
                add = sum(pred[x] for x in sample_distractors(u, native, int(size) - len(native), "uniform", rng))
            extra += [add] * len(ets)
        base = np.array([a_base[f"{t.entry_id}|{t.turn}"] for ets in by_entry.values() for t in ets]) + np.array(extra)
        w = with_search_native if size == "native" else np.interp(np.log(int(size)), [np.log(28), np.log(2000)], [with_search_native, with_search_2000])
        x = scored[(scored["size"] == size) & (~scored.plumbing)]
        pts.append(dict(kind="replay", system="Anthropic BM25 (Claude query)", size=size, recall=x.hit_union.mean(),
                        n_gold=len(x), tokens_with_search=w, tokens_baseline=base.mean(), saved=1 - w / base.mean()))
    pd.DataFrame(pts).to_csv(RES / "tokens_recall_points.csv", index=False)
    print(pd.DataFrame(pts)[["kind", "system", "size", "recall", "tokens_with_search", "tokens_baseline", "saved"]].round(3).to_string(index=False))

    # ---------- latency, variance, end-to-end on the fixed 100-turn sample
    sample = {(t.entry_id, t.turn) for t in sample_turns(turns, 100)}
    runs = {
        ("Anthropic BM25", "search", 0): [r for r in claude if (r["entry"], r["turn"]) in sample],
        ("Anthropic BM25", "search", 1): load(RES / "arm_b/base_claude-sonnet-5-5_search_native_s100_r1.jsonl"),
        ("Anthropic BM25", "search", 2): load(RES / "arm_b/base_claude-sonnet-5-5_search_native_s100_r2.jsonl"),
        ("Anthropic BM25", "no search (all tools loaded)", 1): load(RES / "arm_b/base_claude-sonnet-5-5_baseline_native_s100_r1.jsonl"),
        ("Anthropic BM25", "search, 2,000 tools", 1): live2000,
        ("OpenAI namespaced", "search", 0): [r for r in load(RES / "openai/base_ns_native_gpt-6.2-sol.jsonl") if (r["entry"], r["turn"]) in sample],
        ("OpenAI namespaced", "search", 1): load(RES / "openai/base_ns_native_gpt-6.2-sol_s100_r1.jsonl"),
        ("OpenAI namespaced", "search", 2): load(RES / "openai/base_ns_native_gpt-6.2-sol_s100_r2.jsonl"),
        ("OpenAI bare functions", "search", 1): load(RES / "openai/base_bare_gpt-6.2-sol_s100_r1.jsonl"),
        ("OpenAI", "no search (all tools loaded)", 1): load(RES / "openai/base_baseline_gpt-6.2-sol_s100_r1.jsonl"),
    }
    lat, var, e2e = [], [], []
    for (system, cond, rep), recs in runs.items():
        if not recs:
            continue
        ls = [r["latency_s"] for r in recs if r.get("latency_s")]
        if ls:
            lat.append(dict(system=system, condition=cond, rep=rep, n=len(ls), median_s=np.median(ls), p90_s=np.quantile(ls, 0.9),
                            mean_input=np.mean([r["input_tokens"] for r in recs]), mean_output=np.mean([r["output_tokens"] for r in recs])))
        e2e.append(dict(system=system, condition=cond, rep=rep, n=len(recs), first_call_correct=np.mean([first_call_ok(r) for r in recs]),
                        called_any=np.mean([bool(r.get("first_call")) for r in recs])))
        if cond.startswith("search") and "2,000" not in cond:
            rec, n = intent_recall(recs)
            var.append(dict(system=system, rep=rep, n_gold=n, intent_recall=rec,
                             hits={f"{r['entry']}|{r['turn']}|{g}": g.split(".", 1)[1] in loaded_names(r)
                                   for r in recs for g in r["gold"] if g not in PLUMBING}))
    lat, e2e = pd.DataFrame(lat), pd.DataFrame(e2e)
    lat.to_csv(RES / "latency.csv", index=False)
    e2e.to_csv(RES / "end_to_end.csv", index=False)
    vrows = []
    for system in {v["system"] for v in var}:
        reps = [v for v in var if v["system"] == system]
        common = set.intersection(*[set(v["hits"]) for v in reps])
        same = np.mean([len({v["hits"][k] for v in reps}) == 1 for k in common]) if len(reps) > 1 else np.nan
        for v in reps:
            vrows.append(dict(system=system, rep=v["rep"], intent_recall=v["intent_recall"], n_gold=v["n_gold"],
                              reps=len(reps), items_same_outcome_all_reps=same))
    pd.DataFrame(vrows).to_csv(RES / "variance.csv", index=False)

    # ---------- scale check: live recall at 2,000 tools vs the replay, same turns, same catalogue (seed 0)
    sc_rows = []
    for size, recs in [("native", runs[("Anthropic BM25", "search", 1)] + runs[("Anthropic BM25", "search", 2)]), ("2000", live2000)]:
        if not recs:
            continue
        live_rec, n = intent_recall(recs)
        keys = {(r["entry"], r["turn"]) for r in recs}
        rp = scored[(scored["size"] == size) & (scored.seed == 0) & (~scored.plumbing)]
        rp = rp[[(e, t) in keys for e, t in zip(rp.entry, rp.turn)]]
        sc_rows.append(dict(size=size, live_recall=live_rec, n_live=n, replay_recall=rp.hit_union.mean(), n_replay=len(rp)))
    pd.DataFrame(sc_rows).to_csv(RES / "scale_check.csv", index=False)
    print(pd.DataFrame(sc_rows).round(3).to_string(index=False))
    print(lat.round(2).to_string(index=False))
    print(e2e.round(3).to_string(index=False))
    print(pd.DataFrame(vrows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
