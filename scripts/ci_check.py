"""tool-recall CI check: does BM25 tool search find the right tool in YOUR catalogue?

Offline and free: the retriever is this repo's BM25, calibrated to Anthropic's
live tool_search_tool_bm25_20251119 (92% top-1 agreement, see README). It is a
proxy for that product and a reasonable lexical baseline for others; it does not
model OpenAI's namespace selection.

Inputs
  --tools   JSON list of tool definitions. Accepted shapes per item:
            Anthropic  {"name", "description", "input_schema"}
            OpenAI     {"type": "function", "name", "description", "parameters"}
                       (or {"type": "function", "function": {...}})
            MCP        {"name", "description", "inputSchema"}
  --cases   JSONL, one labelled request per line:
            {"query": "<what the model would search for, or the user's words>",
             "expected": ["tool_name", ...],  "id": "optional"}
            or {"queries": ["search 1", "search 2"], ...} - an agent that searches
            several times per turn; a tool counts as found if any search returns it
Checks
  recall@k of expected tools; optional growth test (--grow N pads the catalogue
  with N BFCL distractors, seeded) so you see the curve before your catalogue gets
  there. Exits 1 if recall@k < --min-recall.

Example
  python scripts/ci_check.py --tools examples/ci/tools.json --cases examples/ci/cases.jsonl \
      --k 5 --min-recall 0.8 --grow 500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.bm25 import CONFIGS, Catalogue, TermMatrix, tokenize  # noqa: E402


def normalise(t: dict) -> dict:
    if t.get("type") == "function" and isinstance(t.get("function"), dict):
        t = t["function"]
    schema = t.get("input_schema") or t.get("parameters") or t.get("inputSchema") or {}
    params = []

    def walk(s):
        for n, sp in ((s or {}).get("properties") or {}).items():
            if isinstance(sp, dict):
                params.append((n, str(sp.get("description", ""))))
                walk(sp)
                if isinstance(sp.get("items"), dict):
                    walk(sp["items"])
    walk(schema)
    return dict(name=t["name"], description=str(t.get("description", "")), params=params)


def text(t: dict) -> str:
    return " ".join([t["name"], t["description"]] + [x for p in t["params"] for x in p])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tools", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--min-recall", type=float, default=0.0)
    ap.add_argument("--config", choices=list(CONFIGS), default="calibrated")
    ap.add_argument("--grow", type=int, default=0, help="also test with N BFCL distractor tools added")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write a machine-readable report here")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]

    tools = [normalise(t) for t in json.loads(Path(args.tools).read_text())]
    names = [t["name"] for t in tools]
    cases = [json.loads(l) for l in Path(args.cases).read_text().splitlines() if l.strip()]
    unknown = sorted({e for c in cases for e in c["expected"]} - set(names))
    if unknown:
        print(f"error: expected tools not in catalogue: {unknown}", file=sys.stderr)
        return 2

    docs = [text(t) for t in tools]
    labels = list(names)
    if args.grow:
        from tsr.eval import Universe
        u = Universe.build()
        rng = np.random.default_rng(args.seed)
        pool = [t for t in u.tools if t.name not in set(names)]
        for t in rng.choice(len(pool), size=min(args.grow, len(pool)), replace=False):
            docs.append(pool[t].text())
            labels.append(f"[distractor] {pool[t].name}")
    tm = TermMatrix([tokenize(d, cfg.tok) for d in docs])
    report = {}
    for label, rows in [("your catalogue", np.arange(len(names))), (f"+{args.grow} distractors", np.arange(len(docs)))][: 2 if args.grow else 1]:
        cat = Catalogue(tm, rows)
        hits = total = 0
        misses = []
        for c in cases:
            qs = c.get("queries") or [c["query"]]
            scs = [cat.scores(tm.query_ids(tokenize(q, cfg.tok)), None, cfg.k1, cfg.b) for q in qs]
            for e in c["expected"]:
                i = names.index(e)
                ranks = [int((sc >= sc[i]).sum()) if sc[i] > 0 else None for sc in scs]
                best = min((r for r in ranks if r is not None), default=None)
                ok = best is not None and best <= args.k
                hits += ok
                total += 1
                if not ok:
                    sc = scs[0]
                    top = [labels[rows[j]] for j in np.argsort(-sc, kind="stable")[: args.k] if sc[j] > 0]
                    misses.append(dict(id=c.get("id"), query=" | ".join(qs), expected=e, rank=best, returned=top))
        rec = hits / max(total, 1)
        report[label] = dict(n_tools=len(rows), recall_at_k=rec, k=args.k, misses=misses)
        print(f"{label:28s} {len(rows):5d} tools   recall@{args.k} = {rec:.1%}   ({hits}/{total})")
        for m in misses[:10]:
            print(f"   miss  {m['expected']:28s} rank={m['rank']}  query={m['query'][:60]!r}  got={m['returned'][:3]}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    worst = min(r["recall_at_k"] for r in report.values())
    if worst < args.min_recall:
        print(f"FAIL: recall@{args.k} {worst:.1%} < {args.min_recall:.0%}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
