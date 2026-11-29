"""Arm A: raw user utterance as the BM25 query. No model, no API, deterministic.

Writes results/arm_a_<config>.csv.gz, one row per (turn, gold tool, catalogue size, seed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.bm25 import CONFIGS  # noqa: E402
from tsr.data import ROOT, load_turns  # noqa: E402
from tsr.eval import Universe, run_split  # noqa: E402

SIZES = ["native", 50, 100, 250, 500, 1000, 2000]
SEEDS = [0, 1, 2, 3, 4]

BM25 = CONFIGS
CONFIGS = {
    # name: (splits, regimes, strip_prefix)
    "main": (["base", "long_context", "miss_func"], ["uniform", "in_domain_first"], False),
    "strip_prefix": (["base"], ["uniform", "in_domain_first"], True),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), default="main")
    ap.add_argument("--bm25", choices=list(BM25), default="calibrated")
    args = ap.parse_args()
    splits, regimes, strip = CONFIGS[args.config]
    bm = BM25[args.bm25]
    tok = bm.tok
    u = Universe.build()
    tm = u.matrix(tok, strip_prefix=strip)
    print(f"universe: {len(u.tools)} tools ({len(u.mt_ids)} multi-turn, {len(u.st_ids)} single-turn), vocab {len(tm.vocab)}")
    rows = []
    for split in splits:
        turns = load_turns(split, u.class_tools)
        for regime in regimes:
            t0 = time.time()
            rows += list(run_split(u, tm, turns, SIZES, SEEDS, regime, tok, k1=bm.k1, b=bm.b,
                                  tag={"config": args.config, "bm25": bm.name}))
            print(f"  {split:13s} {regime:16s} {time.time() - t0:6.1f}s")
    out = ROOT / "results" / f"arm_a_{args.config}_{bm.name}.csv.gz"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
