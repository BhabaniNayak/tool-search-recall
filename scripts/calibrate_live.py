"""Calibrate the offline BM25 against the live `tool_search_tool_bm25_20251119`.

Arm B gives ~1,000 (query, live top-5) pairs on native catalogues. For every
offline configuration we compute, on identical queries and catalogues:
  * top1  - offline top-1 == live top-1
  * overlap - |offline top-n  ∩  live| / n, n = len(live)
The live tool also indexes the search tool itself (it sometimes returns
`tool_search_tool_bm25`); that reference is dropped from the live list before
comparing, since its indexed text is not published.

Writes results/calibration.csv; prints the best configurations.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.bm25 import Catalogue, TermMatrix, TokenizerConfig, tokenize  # noqa: E402
from tsr.data import BFCL_PREFIX, ROOT, load_class_tools  # noqa: E402

SELF = "tool_search_tool_bm25"


def field_text(t, fields: str, strip: bool) -> str:
    d = BFCL_PREFIX.sub("", t.description) if strip else t.description
    parts = {"name": [t.name], "desc": [d], "argn": [n for n, _ in t.params], "argd": [x for _, x in t.params]}
    use = {"all": ["name", "desc", "argn", "argd"], "name+desc": ["name", "desc"], "name+desc+argn": ["name", "desc", "argn"]}[fields]
    return " ".join(x for f in use for x in parts[f])


def main(path: str) -> None:
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    pairs = []
    for r in recs:
        if not r.get("ok"):
            continue
        for s in r["searches"]:
            if isinstance(s.get("returned"), list) and s.get("query"):
                live = [n for n in s["returned"] if n != SELF]
                if live:
                    pairs.append((r["catalogue"], s["query"], live))
    ct = load_class_tools()
    tools = [t for v in ct.values() for t in v]
    idx = {t.id: i for i, t in enumerate(tools)}
    names = [t.name for t in tools]
    print(f"{len(pairs)} live searches")
    rows = []
    toks = {"default": TokenizerConfig(), "+stopwords": TokenizerConfig(stopwords=True), "+stem": TokenizerConfig(stem=True),
            "+stopwords+stem": TokenizerConfig(stopwords=True, stem=True), "no identifier split": TokenizerConfig(split_identifiers=False),
            "+snowball": TokenizerConfig(stemmer="snowball"), "+stopwords+snowball": TokenizerConfig(stopwords=True, stemmer="snowball")}
    for (tname, tok), fields, strip in itertools.product(toks.items(), ["all", "name+desc", "name+desc+argn"], [False, True]):
        tm = TermMatrix([tokenize(field_text(t, fields, strip), tok) for t in tools])
        cats = {}
        for k1, b in itertools.product([0.9, 1.2, 1.5, 2.0], [0.0, 0.25, 0.5, 0.75, 1.0]):
            t1 = ov = 0.0
            for cat_ids, q, live in pairs:
                key = tuple(cat_ids)
                if key not in cats:
                    cats[key] = Catalogue(tm, np.array([idx[c] for c in cat_ids]))
                cat = cats[key]
                sc = cat.scores(tm.query_ids(tokenize(q, tok)), k1=k1, b=b)
                order = np.argsort(-sc, kind="stable")
                off = [names[cat.rows[i]] for i in order[: len(live)] if sc[i] > 0]
                t1 += bool(off) and off[0] == live[0]
                ov += len(set(off) & set(live)) / len(live)
            rows.append(dict(tokenizer=tname, fields=fields, strip_prefix=strip, k1=k1, b=b,
                             top1=t1 / len(pairs), overlap=ov / len(pairs)))
    df = pd.DataFrame(rows).sort_values(["overlap", "top1"], ascending=False)
    df.to_csv(ROOT / "results" / "calibration.csv", index=False)
    print(df.head(10).round(3).to_string(index=False))
    d = df[(df.tokenizer == "default") & (df.fields == "all") & (~df.strip_prefix) & (df.k1 == 1.2) & (df.b == 0.75)]
    print("\ncurrent default:\n", d.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
