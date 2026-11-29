"""OpenAI arm: hosted `tool_search` in the Responses API on the same BFCL turns,
the same tool text and the same context as Arm B.

Conditions (--condition):
  ns_native  each involved BFCL class is a namespace (BFCL file stem as name, the
             class sentence BFCL puts in every description as its description);
             every function deferred. OpenAI's recommended pattern.
  ns_all     all 11 BFCL classes as namespaces (~150 tools): the model must pick
             the right namespace among 11.
  bare       the task's functions as bare deferred functions: the model sees each
             name + description up front (OpenAI's bare-function case; Google's
             setting).

From each response we record the search calls (raw arguments), the tools the
search loaded, and the first function call. Only the first response is taken; no
function is executed. Resumable, like run_arm_b.py.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.data import CLASS_FILES, EXTRA_CLASS_FILES, RAW, ROOT, load_class_tools, load_turns  # noqa: E402
from tsr.live import sample_turns  # noqa: E402
from tsr.schema import to_api_tool  # noqa: E402

SYSTEM = (
    "You are an assistant that operates the user's applications through tools. "
    "Carry out the user's current request using the available tools."
)
ALL_CLASSES = {**CLASS_FILES, **EXTRA_CLASS_FILES}
NS_DESC_RE = re.compile(r"^(This tool belongs to .*?)\s*Tool description:", re.S)


def load_docs() -> tuple[dict[str, dict], dict[str, str]]:
    docs, ns_desc = {}, {}
    for cls, f in ALL_CLASSES.items():
        for line in (RAW / "multi_turn_func_doc" / f"{f}.json").read_text().splitlines():
            if line.strip():
                fn = json.loads(line)
                docs[f"{cls}.{fn['name']}"] = fn
                if cls not in ns_desc:
                    m = NS_DESC_RE.match(fn["description"])
                    ns_desc[cls] = m.group(1).strip() if m else ""
    return docs, ns_desc


def fn_tool(fn: dict) -> dict:
    t = to_api_tool(fn, defer=False)
    return {"type": "function", "name": t["name"], "description": t["description"],
            "parameters": t["input_schema"], "defer_loading": True}


def build_tools(condition: str, turn, docs, ns_desc) -> list[dict]:
    if condition == "baseline":  # every native function loaded up front, no tool_search
        return [{k: v for k, v in fn_tool(docs[tid]).items() if k != "defer_loading"} for tid in turn.catalogue]
    if condition == "bare":
        return [fn_tool(docs[tid]) for tid in turn.catalogue] + [{"type": "tool_search"}]
    classes = list(dict.fromkeys(tid.split(".")[0] for tid in turn.catalogue))
    if condition == "ns_all":
        classes = list(ALL_CLASSES)
    tools = []
    for cls in classes:
        fns = [docs[tid] for tid in docs if tid.startswith(cls + ".")]
        if condition == "ns_native" or cls in {t.split(".")[0] for t in turn.catalogue}:
            allowed = {tid for tid in turn.catalogue if tid.startswith(cls + ".")}
            fns = [docs[tid] for tid in allowed] if allowed else fns
        tools.append({"type": "namespace", "name": ALL_CLASSES[cls], "description": ns_desc[cls],
                      "tools": [fn_tool(f) for f in fns]})
    return tools + [{"type": "tool_search"}]


def user_text(turn, history: list[str]) -> str:
    if not history:
        return turn.query
    earlier = "\n".join(f"{i}. {h}" for i, h in enumerate(history, 1))
    return f"Earlier requests in this session (already handled):\n{earlier}\n\nCurrent request:\n{turn.query}"


def parse(out: list[dict]) -> dict:
    searches, loaded, first_call = [], [], None
    for it in out:
        t = it.get("type")
        if t == "tool_search_call":
            searches.append(it.get("arguments"))
        elif t == "tool_search_output":
            for tool in it.get("tools") or []:
                if tool.get("type") == "namespace":
                    loaded += [f"{tool['name']}::{x.get('name')}" for x in tool.get("tools") or []]
                else:
                    loaded.append(f"::{tool.get('name')}")
        elif t == "function_call" and first_call is None:
            first_call = f"{it.get('namespace') or ''}::{it.get('name')}"
    return dict(searches=searches, loaded=loaded, first_call=first_call,
                item_types=[it.get("type") for it in out])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["ns_native", "ns_all", "bare", "baseline"], required=True)
    ap.add_argument("--sample", type=int, default=0, help="fixed random sample of N turns (tsr.live.sample_turns)")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--split", default="base")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--run", default=None)
    ap.add_argument("--price", default="2.0,10.0", help="input,output $/1M tokens, for the running cost estimate")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-miss", action="store_true", help="miss_func: only turns whose required tool is withheld")
    args = ap.parse_args()

    ct = load_class_tools()
    docs, ns_desc = load_docs()
    turns = load_turns(args.split, ct)
    by_entry: dict[str, list] = {}
    for t in turns:
        by_entry.setdefault(t.entry_id, []).append(t)
    history = {(e, t.turn): [x.query for x in ts[:i]] for e, ts in by_entry.items() for i, t in enumerate(ts)}
    if args.only_miss:
        turns = [t for t in turns if t.missing]
    if args.sample:
        turns = sample_turns(turns, args.sample)
    if args.limit:
        turns = turns[: args.limit]

    def request(t):
        return dict(model=args.model, instructions=SYSTEM, input=user_text(t, history[(t.entry_id, t.turn)]),
                    tools=build_tools(args.condition, t, docs, ns_desc),
                    reasoning={"effort": args.effort}, max_output_tokens=8000, store=False)

    if args.dry_run:
        t = next(t for t in turns if history[(t.entry_id, t.turn)])
        req = request(t)
        for tool in req["tools"]:
            if tool.get("tools"):
                tool["tools"] = [tool["tools"][0], f"... {len(tool['tools']) - 1} more"]
        if args.condition == "bare":
            req["tools"] = req["tools"][:2] + [f"... {len(req['tools']) - 2} more"]
        print(json.dumps(req, indent=1)[:5000])
        return

    import openai

    client = openai.OpenAI(max_retries=6)
    pin, pout = map(float, args.price.split(","))
    out_dir = ROOT / "results" / "openai"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if (args.sample, args.rep) == (0, 0) else f"_s{args.sample}_r{args.rep}"
    out = out_dir / f"{args.run or f'{args.split}_{args.condition}_{args.model}{suffix}'}.jsonl"
    done = set()
    if out.exists():
        done = {(r["entry"], r["turn"]) for r in map(json.loads, out.read_text().splitlines()) if r.get("ok")}
    todo = [t for t in turns if (t.entry_id, t.turn) not in done]
    print(f"{len(turns)} turns, {len(done)} done, {len(todo)} to run -> {out}")
    lock, tot = threading.Lock(), dict(inp=0, out=0, n=0, err=0)

    def one(t):
        rec = dict(entry=t.entry_id, turn=t.turn, split=t.split, model=args.model, effort=args.effort,
                   condition=args.condition, query_raw=t.query, gold=t.gold, catalogue=t.catalogue,
                   missing=t.missing, rep=args.rep, run_started=datetime.now(timezone.utc).isoformat())
        try:
            t_start = time.perf_counter()
            r = client.responses.create(**request(t))
            latency = time.perf_counter() - t_start
            d = r.model_dump()
            rec.update(latency_s=latency, served_model=d.get("model"), usage=d.get("usage"))
            u = d.get("usage") or {}
            out_items = [it for it in d.get("output", []) if it.get("type") != "reasoning"]
            rec.update(ok=True, response_id=d.get("id"), status=d.get("status"), **parse(out_items),
                       input_tokens=u.get("input_tokens", 0), output_tokens=u.get("output_tokens", 0),
                       cached_tokens=(u.get("input_tokens_details") or {}).get("cached_tokens", 0),
                       raw_output=out_items)
        except openai.BadRequestError as e:
            rec.update(ok=False, error=f"400: {e.message}")
        except openai.APIStatusError as e:
            rec.update(ok=False, error=f"{e.status_code}: {e.message}")
        except openai.APIConnectionError as e:
            rec.update(ok=False, error=f"connection: {e}")
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            tot["n"] += 1
            tot["inp"] += rec.get("input_tokens", 0)
            tot["out"] += rec.get("output_tokens", 0)
            tot["err"] += 0 if rec["ok"] else 1
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(one, t) for t in todo]), 1):
            r = fut.result()
            if not r["ok"] and tot["err"] <= 3:
                print("  error:", r["error"][:400])
            if i % 25 == 0 or i == len(todo):
                cost = tot["inp"] / 1e6 * pin + tot["out"] / 1e6 * pout
                print(f"  {i}/{len(todo)} errors={tot['err']} in={tot['inp']:,} out={tot['out']:,} "
                      f"~${cost:.2f} (${cost / max(tot['n'] - tot['err'], 1):.4f}/turn) {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
