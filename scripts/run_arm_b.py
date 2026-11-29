"""Arm B (+ live calibration): one Claude API call per user turn using the real
`tool_search_tool_bm25_20251119` server tool, with the task's native tools
deferred. From each response we record:

  * every search query (and `limit`) the model wrote          -> Arm B
  * the tool_references the live search returned             -> live vs offline agreement
  * the first client tool the model then chose to call        -> end-to-end selection

Only the first assistant response is taken. No client tool is executed, so the
model's search happens before it sees any tool output, as on a fresh turn.

Context: BFCL has no reference assistant replies, so earlier user requests in the
same task are given as a numbered "already handled" list ahead of the current
request. The model is fixed (no refusal fallback) so every query is written by the
same model; refusals are recorded, not retried elsewhere.

Resumable: responses are appended to results/arm_b/<run>.jsonl, keyed by turn.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.data import CLASS_FILES, RAW, ROOT, load_class_tools, load_turns  # noqa: E402
from tsr.eval import Universe  # noqa: E402
from tsr.live import catalogue_ids, sample_turns, unique_api_names  # noqa: E402
from tsr.schema import to_api_tool  # noqa: E402

MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
SEARCH_TOOL = {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
SYSTEM = (
    "You are an assistant that operates the user's applications through tools. "
    "Carry out the user's current request using the available tools."
)
PRICE = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}


def raw_fn_docs() -> dict[str, dict]:
    docs = {}
    for cls, f in CLASS_FILES.items():
        for line in (RAW / "multi_turn_func_doc" / f"{f}.json").read_text().splitlines():
            if line.strip():
                fn = json.loads(line)
                docs[f"{cls}.{fn['name']}"] = fn
    return docs


def build_request(turn, history: list[str], docs: dict[str, dict], mode: str = "search",
                  extra_tools: list[dict] | None = None) -> dict:
    """mode="search": search tool + deferred native tools (+ deferred distractors);
    mode="baseline": every native tool loaded up front, no search tool."""
    if mode == "baseline":
        tools = [to_api_tool(docs[tid], defer=False) for tid in turn.catalogue]
    else:
        tools = [SEARCH_TOOL] + [to_api_tool(docs[tid]) for tid in turn.catalogue] + (extra_tools or [])
    if history:
        earlier = "\n".join(f"{i}. {h}" for i, h in enumerate(history, 1))
        text = f"Earlier requests in this session (already handled):\n{earlier}\n\nCurrent request:\n{turn.query}"
    else:
        text = turn.query
    return dict(
        model=MODEL, max_tokens=8000, system=SYSTEM, tools=tools,
        output_config={"effort": EFFORT},
        messages=[{"role": "user", "content": text}],
    )


def parse(resp: dict) -> dict:
    searches, refs, first_call, text = [], {}, None, []
    for b in resp.get("content", []):
        t = b.get("type")
        if t == "server_tool_use" and b.get("name", "").startswith("tool_search"):
            searches.append(dict(id=b["id"], query=b["input"].get("query"), limit=b["input"].get("limit")))
        elif t == "tool_search_tool_result":
            c = b.get("content", {})
            refs[b["tool_use_id"]] = (
                [r["tool_name"] for r in c.get("tool_references", [])] if "tool_references" in c
                else {"error": c.get("error_code")}
            )
        elif t == "tool_use" and first_call is None:
            first_call = b["name"]
        elif t == "text":
            text.append(b.get("text", ""))
    for s in searches:
        s["returned"] = refs.get(s["id"])
    u = resp.get("usage", {})
    order = [b.get("type") for b in resp.get("content", [])]
    return dict(searches=searches, first_call=first_call, block_order=order, text=" ".join(text)[:500],
                stop_reason=resp.get("stop_reason"), input_tokens=u.get("input_tokens", 0),
                output_tokens=u.get("output_tokens", 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="base")
    ap.add_argument("--limit", type=int, default=0, help="first N turns only (pilot)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--run", default=None, help="output name (default: <split>_<model>)")
    ap.add_argument("--dry-run", action="store_true", help="print one request, call nothing")
    ap.add_argument("--only-miss", action="store_true", help="miss_func: only turns whose required tool is withheld")
    ap.add_argument("--mode", choices=["search", "baseline"], default="search")
    ap.add_argument("--size", default="native", help="catalogue size (deferred BFCL distractors added, same seeds as the replay)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="fixed random sample of N turns (tsr.live.sample_turns)")
    ap.add_argument("--rep", type=int, default=0, help="repeat index (for run-to-run variance)")
    args = ap.parse_args()

    ct = load_class_tools()
    docs = raw_fn_docs()
    turns = load_turns(args.split, ct)
    history: dict[tuple[str, int], list[str]] = {}
    by_entry: dict[str, list] = {}
    for t in turns:
        by_entry.setdefault(t.entry_id, []).append(t)
    for eid, ts in by_entry.items():
        for i, t in enumerate(ts):
            history[(eid, t.turn)] = [x.query for x in ts[:i]]
    if args.only_miss:
        turns = [t for t in turns if t.missing]
    if args.sample:
        turns = sample_turns(turns, args.sample)
    if args.limit:
        turns = turns[: args.limit]
    extra: dict[str, list[dict]] = {}
    if args.size != "native":
        u = Universe.build()
        for eid in {t.entry_id for t in turns}:
            ids = catalogue_ids(u, by_entry[eid], eid, args.size, args.seed)
            native = set(x for t in by_entry[eid] for x in t.catalogue + t.missing)
            dist = [x for x in ids if x not in native]
            names = unique_api_names(u, ids)
            extra[eid] = [to_api_tool(u.tools[u.index[x]].raw, defer=True, name=names[x]) for x in dist]

    def req_for(t):
        return build_request(t, history[(t.entry_id, t.turn)], docs, args.mode, extra.get(t.entry_id))

    if args.dry_run:
        t = next(t for t in turns if history[(t.entry_id, t.turn)])
        req = req_for(t)
        req["tools"] = req["tools"][:3] + [f"... {len(req['tools']) - 3} more deferred tools"]
        print(json.dumps(req, indent=2)[:4000])
        return

    import anthropic  # imported late so --dry-run needs no SDK or key

    client = anthropic.Anthropic(max_retries=6)
    out_dir = ROOT / "results" / "arm_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    default = f"{args.split}_{MODEL}" + ("" if (args.mode, args.size, args.sample, args.rep) == ("search", "native", 0, 0)
                                          else f"_{args.mode}_{args.size}_s{args.sample}_r{args.rep}")
    out = out_dir / f"{args.run or default}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("ok"):
                done.add((r["entry"], r["turn"]))
    todo = [t for t in turns if (t.entry_id, t.turn) not in done]
    print(f"{len(turns)} turns, {len(done)} already done, {len(todo)} to run -> {out}")
    lock = threading.Lock()
    tot = dict(inp=0, out=0, n=0, err=0)

    def one(t):
        req = req_for(t)
        rec = dict(entry=t.entry_id, turn=t.turn, split=t.split, model=MODEL, effort=EFFORT,
                   query_raw=t.query, gold=t.gold, catalogue=t.catalogue, missing=t.missing,
                   mode=args.mode, size=args.size, seed=args.seed, rep=args.rep, n_tools=len(req["tools"]),
                   run_started=datetime.now(timezone.utc).isoformat())
        try:
            t_start = time.perf_counter()
            resp = client.messages.create(**req)
            latency = time.perf_counter() - t_start
            d = resp.to_dict()
            rec.update(ok=True, request_id=resp._request_id, latency_s=latency, served_model=d.get("model"),
                       usage=d.get("usage"), **parse(d))
        except anthropic.BadRequestError as e:  # not retryable: record and move on
            rec.update(ok=False, error=f"400: {e.message}")
        except anthropic.APIStatusError as e:
            rec.update(ok=False, error=f"{e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            rec.update(ok=False, error=f"connection: {e}")
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            tot["n"] += 1
            tot["inp"] += rec.get("input_tokens", 0)
            tot["out"] += rec.get("output_tokens", 0)
            tot["err"] += 0 if rec["ok"] else 1
        return rec

    pin, pout = PRICE[MODEL]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(one, t) for t in todo]), 1):
            r = fut.result()
            if not r["ok"] and tot["err"] <= 3:
                print("  error:", r["error"][:300])
            if i % 25 == 0 or i == len(todo):
                cost = tot["inp"] / 1e6 * pin + tot["out"] / 1e6 * pout
                print(f"  {i}/{len(todo)}  errors={tot['err']}  tokens in={tot['inp']:,} out={tot['out']:,}  "
                      f"cost=${cost:.2f}  ({cost / max(tot['n'] - tot['err'], 1):.4f}/turn)  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
