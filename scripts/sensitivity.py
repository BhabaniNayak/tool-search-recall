"""Sensitivity of Arm A to the parts of the vendor spec that are NOT documented:
BM25 k1/b, stop-words, stemming, identifier splitting.

base split, uniform distractors, catalogue sizes native and 1000, seeds 0-2.
Writes results/sensitivity.csv (aggregated intent recall@5 per setting).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.bm25 import TokenizerConfig  # noqa: E402
from tsr.data import ROOT, load_turns  # noqa: E402
from tsr.eval import Universe, run_split  # noqa: E402

SIZES, SEEDS = ["native", 1000], [0, 1, 2]


def recall5(rows) -> dict:
    g = pd.DataFrame([r for r in rows if r["kind"] == "gold" and not r["plumbing"]])
    g["hit"] = g["rank"] <= 5
    return g.groupby(g["size"].astype(str))["hit"].mean().to_dict()


def main() -> None:
    u = Universe.build()
    turns = None
    out = []
    # 1) k1 x b grid, default tokenizer
    tok = TokenizerConfig()
    tm = u.matrix(tok, strip_prefix=False)
    turns = load_turns("base", u.class_tools)
    for k1, b in itertools.product([0.5, 0.9, 1.2, 1.5, 2.0], [0.0, 0.25, 0.5, 0.75, 1.0]):
        r = recall5(run_split(u, tm, turns, SIZES, SEEDS, "uniform", tok, k1=k1, b=b))
        out += [dict(sweep="k1_b", k1=k1, b=b, tokenizer="default", size=s, recall5=v) for s, v in r.items()]
        print(f"k1={k1} b={b} {r}")
    # 2) tokenizer variants at k1=1.2, b=0.75
    variants = {
        "default": TokenizerConfig(),
        "+stopwords": TokenizerConfig(stopwords=True),
        "+stem": TokenizerConfig(stem=True),
        "+stopwords+stem": TokenizerConfig(stopwords=True, stem=True),
        "no identifier split": TokenizerConfig(split_identifiers=False),
    }
    for name, tok in variants.items():
        tm = u.matrix(tok, strip_prefix=False)
        r = recall5(run_split(u, tm, turns, SIZES, SEEDS, "uniform", tok))
        out += [dict(sweep="tokenizer", k1=1.2, b=0.75, tokenizer=name, size=s, recall5=v) for s, v in r.items()]
        print(f"{name}: {r}")
    pd.DataFrame(out).to_csv(ROOT / "results" / "sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
