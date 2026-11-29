"""Failure taxonomy (offline, $0): *how* retrieval misses an intent tool.

BM25 (Arm B model-written queries replayed with the calibrated config, every
search of the turn; native catalogue and 2,000 tools, seed 0). Per missed gold
tool, using the query where it ranked best:
  no shared words      the gold tool scores 0 for every query (vocabulary gap)
  just below cut-off   best rank within the model's limit+5 (e.g. 6-10 for limit 5)
  buried               ranked lower than that
and what took the top slot of that query:
  near-synonym sibling a same-suite tool whose text is >= 0.5 cosine-similar (results/collisions.csv)
  other same-suite tool
  tool from another domain (a distractor)

Live OpenAI: namespaced -> wrong namespace | right namespace, not among the tools
it loaded; bare -> not selected by the model.

Also writes results/collisions.csv (within-suite tool pairs by TF-IDF cosine).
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
from score_openai import openai_searches  # noqa: E402
from tsr.bm25 import CALIBRATED, Catalogue, tokenize  # noqa: E402
from tsr.data import BFCL_PREFIX, CLASS_FILES, PLUMBING, ROOT, load_turns  # noqa: E402
from tsr.eval import Universe, sample_distractors  # noqa: E402

COLLIDE = 0.5


def collisions(u: Universe) -> pd.DataFrame:
    rows = []
    for cls in CLASS_FILES:
        ts = u.class_tools[cls]
        docs = [tokenize(f"{t.name} {BFCL_PREFIX.sub('', t.description)} " + " ".join(f"{n} {d}" for n, d in t.params), CALIBRATED.tok) for t in ts]
        vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
        m = np.zeros((len(ts), len(vocab)))
        for i, d in enumerate(docs):
            for w in d:
                m[i, vocab[w]] += 1
        idf = np.log((1 + len(ts)) / (1 + (m > 0).sum(0))) + 1
        v = m * idf
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        s = v @ v.T
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                rows.append(dict(suite=cls, a=ts[i].id, b=ts[j].id, cosine=float(s[i, j])))
    return pd.DataFrame(rows).sort_values("cosine", ascending=False)


def bm25_taxonomy(u, col: pd.DataFrame) -> pd.DataFrame:
    pairs = col[col.cosine >= COLLIDE]
    partner = {}
    for r in pairs.itertuples():
        partner.setdefault(r.a, set()).add(r.b)
        partner.setdefault(r.b, set()).add(r.a)
    tm = u.matrix(CALIBRATED.tok, strip_prefix=False)
    recs = {(r["entry"], r["turn"]): r for r in map(json.loads, (ROOT / "results/arm_b/base_claude-sonnet-5-5.jsonl").read_text().splitlines()) if r.get("ok")}
    turns = [t for t in load_turns("base", u.class_tools) if (t.entry_id, t.turn) in recs]
    by_entry: dict[str, list] = {}
    for t in turns:
        by_entry.setdefault(t.entry_id, []).append(t)
    rows = []
    for size in ["native", 2000]:
        for eid, ets in by_entry.items():
            native = list(dict.fromkeys(x for t in ets for x in t.catalogue))
            n_extra = 0 if size == "native" else size - len(native)
            rng = np.random.default_rng(zlib.crc32(f"{eid}|{size}|0|uniform".encode()))
            ids = native + sample_distractors(u, native, n_extra, "uniform", rng)
            cat = Catalogue(tm, np.array([u.index[x] for x in ids]))
            pos = {x: i for i, x in enumerate(ids)}
            for t in ets:
                r = recs[(t.entry_id, t.turn)]
                qs = [(s.get("query") or "", int(s.get("limit") or 5)) for s in r["searches"]]
                scored = [(cat.scores(tm.query_ids(tokenize(q, CALIBRATED.tok)), None, CALIBRATED.k1, CALIBRATED.b), k) for q, k in qs]
                for g in t.gold:
                    if g in PLUMBING:
                        continue
                    best = None
                    for sc, k in scored:
                        sg = sc[pos[g]]
                        rank = int((sc >= sg).sum()) if sg > 0 else None
                        top = ids[int(np.argmax(sc))]
                        if best is None or (rank or 10**9) < (best[0] or 10**9):
                            best = (rank, k, top, sg)
                    if best is None:  # the model made no search this turn
                        rows.append(dict(size=str(size), entry=eid, turn=t.turn, tool=g, hit=False, mode="no search", outranked_by=None))
                        continue
                    rank, k, top, sg = best
                    if rank is not None and rank <= k:
                        rows.append(dict(size=str(size), entry=eid, turn=t.turn, tool=g, hit=True, mode=None, outranked_by=None))
                        continue
                    mode = "no shared words" if rank is None else ("just below cut-off" if rank <= k + 5 else "buried")
                    if top.split(".")[0] == g.split(".")[0] and not top.startswith("st:"):
                        by = "near-synonym sibling" if top in partner.get(g, set()) else "other same-suite tool"
                    else:
                        by = "tool from another domain"
                    rows.append(dict(size=str(size), entry=eid, turn=t.turn, tool=g, hit=False, mode=mode,
                                     outranked_by=by if mode != "no shared words" else None, best_rank=rank, top1=top))
    return pd.DataFrame(rows)


def openai_taxonomy() -> pd.DataFrame:
    rows = []
    for cond in ["ns_native", "ns_all", "bare"]:
        for r in map(json.loads, (ROOT / f"results/openai/base_{cond}_gpt-6.2-sol.jsonl").read_text().splitlines()):
            if not r.get("ok"):
                continue
            ss = openai_searches(r["raw_output"])
            loaded = {n for s in ss for n in s["loaded"]}
            paths = {p for s in ss for p in (s["args"].get("paths") or [])}
            for g in r["gold"]:
                if g in PLUMBING:
                    continue
                cls, name = g.split(".", 1)
                if name in loaded:
                    mode = None
                elif not ss:
                    mode = "no search"
                elif cond == "bare":
                    mode = "not selected by the model"
                elif CLASS_FILES[cls] not in paths:
                    mode = "wrong namespace"
                else:
                    mode = "right namespace, not loaded"
                rows.append(dict(condition=cond, entry=r["entry"], turn=r["turn"], tool=g, hit=mode is None, mode=mode))
    return pd.DataFrame(rows)


def main() -> None:
    u = Universe.build()
    col = collisions(u)
    col.to_csv(ROOT / "results" / "collisions.csv", index=False)
    print(f"within-suite pairs with cosine >= {COLLIDE}: {(col.cosine >= COLLIDE).sum()} of {len(col)}")
    b = bm25_taxonomy(u, col)
    b.to_csv(ROOT / "results" / "taxonomy_bm25.csv", index=False)
    o = openai_taxonomy()
    o.to_csv(ROOT / "results" / "taxonomy_openai.csv", index=False)
    for size in ["native", "2000"]:
        x = b[(b["size"] == size) & (~b.hit)]
        print(f"\nBM25 replay, {size}: {len(x)} misses of {len(b[b['size'] == size])}")
        print(x["mode"].value_counts(normalize=True).round(3).to_string())
        print(x["outranked_by"].value_counts(normalize=True).round(3).to_string())
    print("\nOpenAI live:")
    print(o[~o.hit].groupby("condition")["mode"].value_counts().to_string())
    # recall of tools that have a near-synonym sibling vs those that don't
    partners = set(col[col.cosine >= COLLIDE].a) | set(col[col.cosine >= COLLIDE].b)
    b["has_twin"] = b.tool.isin(partners)
    print("\nrecall by twin status (BM25 replay):")
    print(b.groupby(["size", "has_twin"]).hit.agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
