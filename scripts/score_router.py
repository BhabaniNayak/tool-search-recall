"""Compare the three OpenAI architectures on identical BFCL turns ($0, reads committed runs).

  1  one agent, all tools loaded      results/openai/base_baseline_gpt-6.2-sol.jsonl  (+ _s100_r1 for latency)
  2  one agent + tool search          results/openai/base_ns_native_… / base_ns_all_…  (+ ns_native _s100_r1/_r2 for latency)
  3  router (Decisions) + specialists results/router/base_router_gpt-6.2-sol.jsonl     (+ _miss for withheld-tool turns)

Metrics (intent tools, i.e. what the user asked for):
  tool_available    the needed tool was in front of the model: arm 1 always; arm 2 if search loaded it;
                    arm 3 if the router chose the agent that owns it
  routed_correctly  arm 3 only: the router chose an agent owning a needed intent tool
  first_call_ok     the model's first tool call is one of the turn's needed tools
  cross_domain      turns whose needed intent tools span more than one suite (reported separately)
Cost per turn at list prices with each call's own cached tokens (gpt-6.2-sol $2/$0.10/$10 per 1M; cache
writes x1.25; Decisions API $0.10 per 1M input, cached $0.01, output free). Latency on the shared 100-turn sample.

Writes results/router_comparison.csv, results/router_latency.csv, results/router_miss.csv and
examples/playbook/metrics_measured.json (scorecard input).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.data import CLASS_FILES, PLUMBING, ROOT, load_class_tools, load_turns  # noqa: E402
from tsr.live import sample_turns  # noqa: E402

RES = ROOT / "results"
PIN, PC, POUT, W = 2.0, 0.10, 10.0, 1.25
R_IN, R_C = 0.10, 0.01


def load(p: Path) -> list[dict]:
    return [r for r in map(json.loads, p.read_text().splitlines()) if r.get("ok")] if p.exists() else []


def call_cost(r: dict) -> float:
    u = r.get("usage") or {}
    i, o = r.get("input_tokens", 0) or 0, r.get("output_tokens", 0) or 0
    d = (u.get("input_tokens_details") or {}) if isinstance(u, dict) else {}
    ca = d.get("cached_tokens") or r.get("cached_tokens") or 0
    w = d.get("cache_write_tokens") or 0
    return ((i - ca - w) * PIN + w * PIN * W + ca * PC + o * POUT) / 1e6


def router_cost(r: dict) -> float:
    u = r.get("router_usage") or {}
    i = u.get("input_tokens", 0) or 0
    ca = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
    return ((i - ca) * R_IN + ca * R_C) / 1e6


def call_name(r: dict) -> str | None:
    c = r.get("first_call")
    return c.split("::")[-1] if c else None


def loaded(r: dict) -> set:
    names = set()
    for it in r.get("raw_output") or []:
        if it.get("type") == "tool_search_output":
            for t in it.get("tools") or []:
                names |= {x["name"] for x in (t.get("tools") or [t])}
    return names


def main() -> None:
    ct = load_class_tools()
    cls_of = {t.name: c for c, ts in ct.items() if c in CLASS_FILES for t in ts}
    arms = {
        "1. One agent, all tools loaded": load(RES / "openai/base_baseline_gpt-6.2-sol.jsonl"),
        "2a. Tool search, task's namespaces": load(RES / "openai/base_ns_native_gpt-6.2-sol.jsonl"),
        "2b. Tool search, all 11 namespaces": load(RES / "openai/base_ns_all_gpt-6.2-sol.jsonl"),
        "3. Router (Decisions) + specialists": load(RES / "router/base_router_gpt-6.2-sol.jsonl"),
    }
    common = set.intersection(*[{(r["entry"], r["turn"]) for r in recs} for recs in arms.values() if recs])
    rows = []
    for arm, recs in arms.items():
        for r in recs:
            if (r["entry"], r["turn"]) not in common:
                continue
            intent = [g for g in r["gold"] if g not in PLUMBING]
            if not intent:
                continue
            suites = {g.split(".")[0] for g in intent}
            name = call_name(r)
            for g in intent:
                cls, tool = g.split(".", 1)
                if arm.startswith("1"):
                    avail = True
                elif arm.startswith("2"):
                    avail = tool in loaded(r)
                else:
                    avail = r.get("route") == CLASS_FILES[cls]
                rows.append(dict(arm=arm, entry=r["entry"], turn=r["turn"], tool=g, available=avail,
                                 routed_correctly=(r.get("route") in {CLASS_FILES[s] for s in suites}) if arm.startswith("3") else None,
                                 first_call_ok=bool(name) and any(x.endswith("." + name) for x in r["gold"]),
                                 cross_domain=len(suites) > 1,
                                 cost=call_cost(r) + (router_cost(r) if arm.startswith("3") else 0.0)))
    d = pd.DataFrame(rows)
    turn = d.groupby(["arm", "entry", "turn"]).agg(first_call_ok=("first_call_ok", "first"), cross=("cross_domain", "first"),
                                                   cost=("cost", "first"), routed=("routed_correctly", "first")).reset_index()
    summ = []
    for arm in arms:
        x, t = d[d.arm == arm], turn[turn.arm == arm]
        if x.empty:
            continue
        summ.append(dict(arm=arm, turns=len(t), tool_available=x.available.mean(),
                         tool_available_cross=x[x.cross_domain].available.mean(), tool_available_single=x[~x.cross_domain].available.mean(),
                         routed_correctly=t.routed.mean() if arm.startswith("3") else np.nan,
                         first_call_ok=t.first_call_ok.mean(), first_call_ok_cross=t[t.cross].first_call_ok.mean(),
                         cost_per_turn=t.cost.mean(), cross_domain_turns=int(t.cross.sum())))
    s = pd.DataFrame(summ)
    s.to_csv(RES / "router_comparison.csv", index=False)
    print(f"{len(common)} turns common to all arms")
    print(s.round(4).to_string(index=False))

    # latency on the shared 100-turn sample
    sample = {(t.entry_id, t.turn) for t in sample_turns(load_turns("base", ct), 100)}
    lat = []
    sources = {"1. One agent, all tools loaded": [RES / "openai/base_baseline_gpt-6.2-sol.jsonl"],
               "2a. Tool search, task's namespaces": [RES / "openai/base_ns_native_gpt-6.2-sol_s100_r1.jsonl", RES / "openai/base_ns_native_gpt-6.2-sol_s100_r2.jsonl"],
               "3. Router (Decisions) + specialists": [RES / "router/base_router_gpt-6.2-sol.jsonl"]}
    for arm, files in sources.items():
        recs = [r for f in files for r in load(f) if (r["entry"], r["turn"]) in sample]
        if arm.startswith("3"):
            total = [r.get("router_latency_s", 0) + (r.get("specialist_latency_s") or 0) for r in recs]
            router = [r["router_latency_s"] for r in recs if r.get("router_latency_s")]
            lat.append(dict(arm=arm, part="router (Decisions)", n=len(router), p50=np.median(router), p90=np.quantile(router, 0.9)))
            spec = [r["specialist_latency_s"] for r in recs if r.get("specialist_latency_s")]
            lat.append(dict(arm=arm, part="specialist", n=len(spec), p50=np.median(spec), p90=np.quantile(spec, 0.9)))
            lat.append(dict(arm=arm, part="total", n=len(total), p50=np.median(total), p90=np.quantile(total, 0.9)))
        else:
            ls = [r["latency_s"] for r in recs if r.get("latency_s")]
            lat.append(dict(arm=arm, part="total", n=len(ls), p50=np.median(ls), p90=np.quantile(ls, 0.9)))
    L = pd.DataFrame(lat)
    L.to_csv(RES / "router_latency.csv", index=False)
    print(L.round(2).to_string(index=False))

    # withheld-tool turns: what does each design do?
    miss = []
    for label, path, kind in [("2a. Tool search, task's namespaces", RES / "openai/miss_func_ns_native_gpt-6.2-sol.jsonl", "ts"),
                              ("3. Router (Decisions) + specialists", RES / "router/miss_func_router_gpt-6.2-sol_miss.jsonl", "router")]:
        recs = load(path)
        if not recs:
            continue
        unrouted = np.mean([bool(r.get("unrouted")) for r in recs]) if kind == "router" else 0.0
        called = np.mean([bool(r.get("first_call")) for r in recs])
        miss.append(dict(design=label, turns=len(recs), sent_to_other=unrouted, called_a_tool=called, stopped=1 - called))
    M = pd.DataFrame(miss)
    M.to_csv(RES / "router_miss.csv", index=False)
    print(M.round(3).to_string(index=False))

    # hybrid (simulated from measured per-turn results, $0): route to the specialist when the router's top
    # probability >= t, otherwise send the turn to the general single agent (arm 1) on the same turn
    def top_p(r):
        for p_ in r.get("route_probabilities") or []:
            if p_.get("value") == r.get("route"):
                return float(p_.get("probability", 0))
        return float(r.get("route_confidence") or 0)
    a1 = {(r["entry"], r["turn"]): r for r in arms["1. One agent, all tools loaded"]}
    a3 = {(r["entry"], r["turn"]): r for r in arms["3. Router (Decisions) + specialists"]}
    hyb = []
    for t in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]:
        av, fc, cost, latv, routed = [], [], [], [], 0
        for k in common:
            r1, r3 = a1.get(k), a3.get(k)
            if not r1 or not r3:
                continue
            intent = [g for g in r3["gold"] if g not in PLUMBING]
            if not intent:
                continue
            use3 = top_p(r3) >= t
            routed += use3
            src = r3 if use3 else r1
            name = call_name(src)
            fc.append(bool(name) and any(x.endswith("." + name) for x in src["gold"]))
            if use3:
                av += [r3.get("route") == CLASS_FILES[g.split(".")[0]] for g in intent]
                cost.append(call_cost(r3) + router_cost(r3))
                latv.append(r3.get("router_latency_s", 0) + (r3.get("specialist_latency_s") or 0))
            else:
                av += [True] * len(intent)
                cost.append(call_cost(r1) + router_cost(r3))
                latv.append(r3.get("router_latency_s", 0) + (r1.get("latency_s") or np.nan))
        hyb.append(dict(threshold=t, routed_to_specialist=routed / len(fc), tool_available=np.mean(av), first_call_ok=np.mean(fc),
                        cost_per_turn=np.mean(cost), p50=np.nanmedian(latv), p90=np.nanquantile(latv, 0.9)))
    H = pd.DataFrame(hyb)
    H.to_csv(RES / "router_hybrid.csv", index=False)
    print("hybrid: specialist if router confidence >= t, else general all-tools agent (simulated from measured turns)")
    print(H.round(4).to_string(index=False))

    # scorecard inputs
    lat_p50 = {r.arm: r.p50 for r in L[L.part == "total"].itertuples()}
    lat_p90 = {r.arm: r.p90 for r in L[L.part == "total"].itertuples()}
    by = s.set_index("arm")
    audit = json.loads((ROOT / "examples/prompt_audit/whatif_20k_report.json").read_text())["options"]
    month = {o["option"][0]: o["cost"] for o in audit}  # per 1M 3-turn sessions; rescaled below to 1M DAU/month
    scale = (1e6 * 2 * 4 * 30) / (1e6 * 3)  # sessions-turns: 1M DAU x 2 sessions x 4 turns x 30 days vs audit's 1M x 3 turns
    out = {
        "criteria": {
            "needed tool available (%)": {"better": "higher", "unit": "%", "source": "BFCL live, 734 turns"},
            "first call correct (%)": {"better": "higher", "unit": "%", "source": "BFCL live, 734 turns"},
            "first call correct, cross-domain (%)": {"better": "higher", "unit": "%", "source": "BFCL live, cross-domain turns"},
            "p50 latency (s)": {"better": "lower", "unit": "s", "source": "BFCL live, 100-turn sample"},
            "p90 latency (s)": {"better": "lower", "unit": "s", "source": "BFCL live, 100-turn sample"},
            "input cost, 1M DAU (USD M/month)": {"better": "lower", "unit": "USD M", "source": "prompt_audit what-if, 24.5k-token prompt, caching on"},
            "team ownership (1-5)": {"better": "higher", "unit": "score", "source": "team judgement (illustrative)"},
            "tool isolation (1-5)": {"better": "higher", "unit": "score", "source": "team judgement (illustrative)"},
            "operational simplicity (1-5)": {"better": "higher", "unit": "score", "source": "team judgement (illustrative)"},
        },
        "options": {},
    }
    h9 = H[H.threshold == 0.9].iloc[0]
    mapping = {"Single agent, all tools loaded (cached)": ("1. One agent, all tools loaded", "B", 2, 1, 5),
               "Single agent + tool search (namespaces)": ("2a. Tool search, task's namespaces", "C", 3, 1, 4),
               "Router (Decisions API) + specialists": ("3. Router (Decisions) + specialists", "E", 5, 5, 2)}
    for opt, (arm, key, own, iso, simp) in mapping.items():
        if arm not in by.index:
            continue
        out["options"][opt] = {
            "needed tool available (%)": round(100 * by.loc[arm, "tool_available"], 1),
            "first call correct (%)": round(100 * by.loc[arm, "first_call_ok"], 1),
            "first call correct, cross-domain (%)": round(100 * by.loc[arm, "first_call_ok_cross"], 1),
            "p50 latency (s)": round(float(lat_p50.get(arm, np.nan)), 2),
            "p90 latency (s)": round(float(lat_p90.get(arm, np.nan)), 2),
            "input cost, 1M DAU (USD M/month)": round(month[key] * scale / 1e6, 2),
            "team ownership (1-5)": own, "tool isolation (1-5)": iso, "operational simplicity (1-5)": simp}
    e, b = month["E"] * scale / 1e6, month["B"] * scale / 1e6
    out["options"]["Hybrid: router, confident turns to specialists, rest to general agent (simulated)"] = {
        "needed tool available (%)": round(100 * h9.tool_available, 1),
        "first call correct (%)": round(100 * h9.first_call_ok, 1),
        "first call correct, cross-domain (%)": None,
        "p50 latency (s)": round(float(h9.p50), 2), "p90 latency (s)": round(float(h9.p90), 2),
        "input cost, 1M DAU (USD M/month)": round(h9.routed_to_specialist * e + (1 - h9.routed_to_specialist) * b, 2),
        "team ownership (1-5)": 4, "tool isolation (1-5)": 3, "operational simplicity (1-5)": 2}
    (ROOT / "examples/playbook").mkdir(parents=True, exist_ok=True)
    (ROOT / "examples/playbook/metrics_measured.json").write_text(json.dumps(out, indent=1))
    print("wrote examples/playbook/metrics_measured.json")


if __name__ == "__main__":
    main()
