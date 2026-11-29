"""Score Arm B: replay the model-written search queries through the offline BM25 at
every catalogue size, using exactly the Arm A catalogues (same distractor seeds).

A turn's retrieved set is the union over all searches the model made that turn,
each truncated to the model's own `limit` (default 5) - this is what the model saw.
Also reported:
  * first-query-only recall at k=5 (comparable to Arm A's single raw-utterance query)
  * live vs offline agreement on the native catalogue, same query
  * end-to-end: was the first tool the model called a gold tool?

Usage: score_arm_b.py results/arm_b/<run>.jsonl  ->  results/arm_b/<run>_scored.csv.gz
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.bm25 import CONFIGS, Catalogue, tokenize  # noqa: E402
from tsr.data import PLUMBING, load_turns  # noqa: E402
from tsr.eval import Universe, sample_distractors  # noqa: E402

SIZES = ["native", 50, 100, 250, 500, 1000, 2000]
SEEDS = [0, 1, 2, 3, 4]
REGIME = "uniform"


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    """Pessimistic ties, identical to Arm A's rank_of: a tool counts as returned only
    if at most k tools score >= it. Zero-score tools are never returned."""
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    n_ge = np.searchsorted(-s, -s, side="right")  # count of scores >= each score
    keep = (n_ge <= k) & (s > 0)
    return order[keep]


def main(path: str, bm25: str = "calibrated") -> None:
    bm = CONFIGS[bm25]
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    recs = {(r["entry"], r["turn"]): r for r in recs if r.get("ok")}
    split = next(iter(recs.values()))["split"]
    tok = bm.tok
    u = Universe.build()
    tm = u.matrix(tok, strip_prefix=False)
    turns = [t for t in load_turns(split, u.class_tools) if (t.entry_id, t.turn) in recs]
    by_entry: dict[str, list] = {}
    for t in turns:
        by_entry.setdefault(t.entry_id, []).append(t)
    rows, agree = [], []
    for eid, ets in by_entry.items():
        native_full = list(dict.fromkeys(x for t in ets for x in t.catalogue + t.missing))
        for size in SIZES:
            for seed in (SEEDS if size != "native" else [0]):
                n_extra = 0 if size == "native" else max(0, int(size) - len(native_full))
                rng = np.random.default_rng(zlib.crc32(f"{eid}|{size}|{seed}|{REGIME}".encode()))
                ids = native_full + sample_distractors(u, native_full, n_extra, REGIME, rng)
                cat = Catalogue(tm, np.array([u.index[x] for x in ids]))
                for t in ets:
                    r = recs[(t.entry_id, t.turn)]
                    active = np.array([(x in t.catalogue) or x not in native_full for x in ids])
                    got_all, got_first = set(), set()
                    for qi, s in enumerate(r["searches"]):
                        q = s.get("query") or ""
                        sc = cat.scores(tm.query_ids(tokenize(q, tok)), active, bm.k1, bm.b)
                        hits = {ids[i] for i in topk(sc, int(s.get("limit") or 5))}
                        got_all |= hits
                        if qi == 0:
                            got_first = {ids[i] for i in topk(sc, 5)}
                            if size == "native" and isinstance(s.get("returned"), list):
                                live = [f"{c}.{n}" for n in s["returned"] for c in [x.split(".")[0] for x in t.catalogue if x.endswith("." + n)][:1]]
                                off = [ids[i] for i in topk(sc, int(s.get("limit") or 5))]
                                agree.append(dict(entry=eid, turn=t.turn, query=q, limit=s.get("limit"),
                                                  live=live, offline=off, top1_same=bool(live[:1] == off[:1]),
                                                  jaccard=len(set(live) & set(off)) / max(len(set(live) | set(off)), 1),
                                                  set_same=set(live) == set(off)))
                    first_call = r.get("first_call")
                    for g in t.gold:
                        rows.append(dict(split=t.split, size=str(size), seed=seed, entry=eid, turn=t.turn,
                                         tool=g, plumbing=g in PLUMBING, n_searches=len(r["searches"]),
                                         hit_union=g in got_all, hit_first5=g in got_first,
                                         first_call_is_gold=(first_call is not None and any(g2.endswith("." + first_call) for g2 in t.gold)),
                                         first_call=first_call, bm25=bm.name))
    out = Path(path).with_name(f"{Path(path).stem}_{bm.name}_scored.csv.gz")
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(agree).to_csv(out.with_name(f"{Path(path).stem}_{bm.name}_agreement.csv"), index=False)
    d = pd.DataFrame(rows)
    i = d[~d.plumbing]
    print(f"wrote {out}")
    print("intent recall (union of searches / first query @5) by size:")
    print(i.groupby("size")[["hit_union", "hit_first5"]].mean().reindex([str(s) for s in SIZES]).round(3))
    if agree:
        a = pd.DataFrame(agree)
        print(f"live vs offline (native, same query): top-1 same {a.top1_same.mean():.3f}, "
              f"same set {a.set_same.mean():.3f}, mean Jaccard {a.jaccard.mean():.3f}  (n={len(a)})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "calibrated")
