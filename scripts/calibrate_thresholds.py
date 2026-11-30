"""Pick decision thresholds from labelled data ($0, offline).

Two modes
  --router FILE.jsonl    router runs (scripts/run_router.py output, or your own) with the router's top choice,
                         its probability/confidence and the correct agent. Policy: route when the top
                         probability >= t, otherwise fall back (general agent, or ask a clarifying question).
                         Reports, per threshold: share routed, accuracy among routed, overall accuracy if every
                         fallback is answered correctly by the general agent (upper bound) or not at all (lower bound).
  --predicates FILE.jsonl  {"name": "minor", "probability": 0.93, "label": true} per line (guardrail checks).
                         Reports precision / recall / F1 per threshold and per predicate, and the lowest threshold that
                         meets --target-precision (block/escalate) and the one that meets --target-recall (flag for review).

The Decisions API docs recommend exactly this: set thresholds from labelled examples of your own traffic,
weighing the cost of false positives against false negatives. No default threshold is universally right.

  python scripts/calibrate_thresholds.py --router results/router/base_router_gpt-6.2-sol.jsonl
  python scripts/calibrate_thresholds.py --predicates guardrail_labels.jsonl --target-precision 0.95 --target-recall 0.98
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

THRESHOLDS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]


def gold_agents(rec: dict) -> set[str]:
    """For BFCL router runs: the agents (suite files) that own an intent gold tool this turn."""
    if "expected_agent" in rec:
        return {rec["expected_agent"]}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tsr.data import CLASS_FILES, PLUMBING
    gold = [g for g in rec.get("gold", []) if g not in PLUMBING] or rec.get("gold", [])
    return {CLASS_FILES[g.split(".")[0]] for g in gold if g.split(".")[0] in CLASS_FILES}


def top_prob(rec: dict) -> float:
    probs = rec.get("route_probabilities") or []
    for p in probs:
        if p.get("value") == rec.get("route"):
            return float(p.get("probability", 0))
    return float(rec.get("route_confidence") or 0)


def router_mode(path: str) -> list[dict]:
    recs = [r for r in map(json.loads, Path(path).read_text().splitlines()) if r.get("ok")]
    recs = [r for r in recs if gold_agents(r)]  # turns with a known correct agent
    rows = []
    print(f"router decisions with a known correct agent: {len(recs)}")
    print(f"  {'thr':>5} {'routed':>7} {'acc|routed':>11} {'overall (fallback ok)':>22} {'overall (fallback fails)':>25}")
    for t in THRESHOLDS:
        routed = [r for r in recs if top_prob(r) >= t]
        ok = sum(r.get("route") in gold_agents(r) for r in routed)
        share = len(routed) / len(recs)
        acc = ok / max(len(routed), 1)
        hi = (ok + len(recs) - len(routed)) / len(recs)
        lo = ok / len(recs)
        rows.append(dict(threshold=t, routed=share, accuracy_routed=acc, overall_if_fallback_ok=hi, overall_if_fallback_fails=lo))
        print(f"  {t:5.2f} {share:7.1%} {acc:11.1%} {hi:22.1%} {lo:25.1%}")
    # second-choice coverage: would routing to the top-2 agents have helped?
    top2 = 0
    for r in recs:
        probs = sorted(r.get("route_probabilities") or [], key=lambda p: -p.get("probability", 0))[:2]
        top2 += bool({p["value"] for p in probs} & gold_agents(r))
    print(f"  correct agent within the top 2 choices: {top2 / len(recs):.1%} (top 1: {rows[0]['accuracy_routed']:.1%})")
    return rows


def predicate_mode(path: str, target_p: float, target_r: float) -> list[dict]:
    by = defaultdict(list)
    for r in map(json.loads, Path(path).read_text().splitlines()):
        by[r["name"]].append((float(r["probability"]), bool(r["label"])))
    rows = []
    for name, xs in sorted(by.items()):
        pos = sum(l for _, l in xs)
        print(f"\n{name}: {len(xs)} labelled, {pos} positive")
        print(f"  {'thr':>5} {'precision':>10} {'recall':>8} {'F1':>6} {'flagged':>8}")
        best_p = best_r = None
        for t in THRESHOLDS[1:]:
            tp = sum(p >= t and l for p, l in xs)
            fp = sum(p >= t and not l for p, l in xs)
            fn = sum(p < t and l for p, l in xs)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            rows.append(dict(name=name, threshold=t, precision=prec, recall=rec, f1=f1, flagged=(tp + fp) / len(xs)))
            print(f"  {t:5.2f} {prec:10.1%} {rec:8.1%} {f1:6.2f} {(tp + fp) / len(xs):8.1%}")
            if best_p is None and prec >= target_p and tp:
                best_p = t
            if rec >= target_r:
                best_r = t
        print(f"  -> block/escalate at >= {best_p} (precision >= {target_p:.0%}); flag for review at >= {best_r} (recall >= {target_r:.0%})")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--router")
    src.add_argument("--predicates")
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--target-recall", type=float, default=0.98)
    ap.add_argument("--json", help="write the table as JSON")
    a = ap.parse_args()
    rows = router_mode(a.router) if a.router else predicate_mode(a.predicates, a.target_precision, a.target_recall)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
