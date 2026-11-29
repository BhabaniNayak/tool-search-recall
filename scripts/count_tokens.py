"""Count no-search baseline tokens with the vendors' token-counting endpoints
(no model inference). Writes results/token_counts.json.

Anthropic (`messages.count_tokens`, free):
  * baseline per turn: the Arm B request with every native tool loaded up front
    and no search tool (exact)
  * marginal tokens per tool for a stratified sample (all 150 multi-turn tools +
    250 single-turn): count([anchor, t]) - count([anchor]); a linear fit on the
    definition's JSON length predicts the rest (the account's counting limit is
    100 requests/min)
  * check: direct counts of whole 250 / 1,000 / 2,000-tool catalogues vs the fit
OpenAI (`responses.input_tokens.count`):
  * text tokens per turn (instructions + input, no tools)
  * tool tokens per unique native catalogue: count(tools=C) - count(no tools)
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_arm_b import MODEL as CLAUDE, SYSTEM, raw_fn_docs  # noqa: E402
from tsr.data import ROOT, load_turns  # noqa: E402
from tsr.eval import Universe  # noqa: E402
from tsr.live import catalogue_ids, unique_api_names  # noqa: E402
from tsr.schema import to_api_tool  # noqa: E402

GPT = "gpt-6.2-sol"
OUT = ROOT / "results" / "token_counts.json"


class Throttle:
    """At most `per_min` calls per minute across threads."""
    def __init__(self, per_min: int):
        self.gap, self.next, self.lock = 60.0 / per_min, time.monotonic(), threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


A_THROTTLE = Throttle(90)


def user_text(t, hist):
    if not hist:
        return t.query
    earlier = "\n".join(f"{i}. {h}" for i, h in enumerate(hist, 1))
    return f"Earlier requests in this session (already handled):\n{earlier}\n\nCurrent request:\n{t.query}"


def main() -> None:
    import anthropic
    import openai
    ac, oc = anthropic.Anthropic(max_retries=8), openai.OpenAI(max_retries=8)
    u = Universe.build()
    names = unique_api_names(u, [t.id for t in u.tools])
    turns = load_turns("base", u.class_tools)
    by_entry: dict[str, list] = {}
    for t in turns:
        by_entry.setdefault(t.entry_id, []).append(t)
    hist = {(e, t.turn): [x.query for x in ts[:i]] for e, ts in by_entry.items() for i, t in enumerate(ts)}
    res = json.loads(OUT.read_text()) if OUT.exists() else {}

    def a_count(tools, msg="x", system=None):
        kw = dict(model=CLAUDE, messages=[{"role": "user", "content": msg}], tools=tools)
        if system:
            kw["system"] = system
        A_THROTTLE.wait()
        return ac.messages.count_tokens(**kw).input_tokens

    def tool(tid, defer=False):
        return to_api_tool(u.tools[u.index[tid]].raw, defer=defer, name=names[tid])

    # --- Anthropic per-tool marginal tokens (+ schema validation)
    if "anthropic_tool_tokens" not in res:
        anchor = tool("GorillaFileSystem.cd")
        b0 = a_count([anchor])

        def one(tid):
            if tid == "GorillaFileSystem.cd":
                return tid, b0 - a_count([tool("GorillaFileSystem.pwd")]) + a_count([tool("GorillaFileSystem.pwd"), anchor]) - b0, None
            try:
                return tid, a_count([anchor, tool(tid)]) - b0, None
            except anthropic.BadRequestError as e:
                return tid, None, e.message[:200]
        rng = np.random.default_rng(0)
        st = [t.id for t in u.tools if t.id.startswith("st:")]
        sample = [t.id for t in u.tools if not t.id.startswith("st:")] + list(rng.choice(st, 250, replace=False))
        with ThreadPoolExecutor(6) as ex:
            out = list(ex.map(one, sample))
        res["anthropic_tool_tokens"] = {tid: n for tid, n, _ in out if n is not None}
        res["anthropic_invalid_tools"] = {tid: err for tid, _, err in out if err}
        res["anthropic_anchor_count"] = b0
        print(f"anthropic per-tool sample: {len(res['anthropic_tool_tokens'])} ok, {len(res['anthropic_invalid_tools'])} invalid")
        OUT.write_text(json.dumps(res))
    # linear fit: tokens ~ a + b * len(json(definition))
    if "anthropic_fit" not in res:
        ids = list(res["anthropic_tool_tokens"])
        x = np.array([len(json.dumps(tool(i))) for i in ids], float)
        y = np.array([res["anthropic_tool_tokens"][i] for i in ids], float)
        b, a = np.polyfit(x, y, 1)
        r2 = 1 - ((y - (a + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        res["anthropic_fit"] = dict(a=a, b=b, r2=r2, n=len(ids))
        res["anthropic_tool_tokens_pred"] = {t.id: res["anthropic_tool_tokens"].get(t.id, a + b * len(json.dumps(tool(t.id)))) for t in u.tools}
        OUT.write_text(json.dumps(res))
        print("fit:", res["anthropic_fit"])

    # --- Anthropic per-turn baseline (all native tools loaded, no search) and the search request's static size
    docs = raw_fn_docs()
    if "anthropic_baseline_turn" not in res:
        def base(t):
            msg = user_text(t, hist[(t.entry_id, t.turn)])
            tools_full = [to_api_tool(docs[x], defer=False) for x in t.catalogue]
            return f"{t.entry_id}|{t.turn}", a_count(tools_full, msg, SYSTEM)
        with ThreadPoolExecutor(6) as ex:
            res["anthropic_baseline_turn"] = dict(ex.map(base, turns))
        OUT.write_text(json.dumps(res))
        print("anthropic per-turn baselines:", len(res["anthropic_baseline_turn"]))

    # --- check the fit against direct counts of whole catalogues
    if "anthropic_linearity" not in res:
        rows = []
        pred = res["anthropic_tool_tokens_pred"]
        overhead = res["anthropic_anchor_count"] - pred["GorillaFileSystem.cd"]
        for size in (250, 1000, 2000):
            for eid in list(by_entry)[:3]:
                ids = catalogue_ids(u, by_entry[eid], eid, size, 0)
                try:
                    direct = a_count([tool(x) for x in ids])
                except anthropic.BadRequestError as e:
                    rows.append(dict(entry=eid, size=size, error=e.message[:200]))
                    continue
                rows.append(dict(entry=eid, size=size, n=len(ids), direct=direct, estimate=overhead + sum(pred[x] for x in ids)))
        res["anthropic_linearity"] = rows
        OUT.write_text(json.dumps(res))
        for r in rows:
            print("check:", r)

    # --- OpenAI: text per turn, tools per unique native catalogue
    def o_count(inp, tools=None, instructions=SYSTEM):
        kw = dict(model=GPT, input=inp, instructions=instructions)
        if tools:
            kw["tools"] = tools
        return oc.responses.input_tokens.count(**kw).input_tokens

    def o_tool(tid):
        t = to_api_tool(docs[tid], defer=False)
        return {"type": "function", "name": t["name"], "description": t["description"], "parameters": t["input_schema"]}

    if "openai_text_turn" not in res:
        with ThreadPoolExecutor(8) as ex:
            res["openai_text_turn"] = dict(ex.map(lambda t: (f"{t.entry_id}|{t.turn}", o_count(user_text(t, hist[(t.entry_id, t.turn)]))), turns))
        OUT.write_text(json.dumps(res))
    if "openai_catalogue_tools" not in res:
        cats = {"|".join(t.catalogue): t.catalogue for t in turns}
        x0 = o_count("x")
        with ThreadPoolExecutor(8) as ex:
            res["openai_catalogue_tools"] = dict(ex.map(lambda kv: (kv[0], o_count("x", [o_tool(i) for i in kv[1]]) - x0), cats.items()))
        OUT.write_text(json.dumps(res))
        print("openai: text turns", len(res["openai_text_turn"]), "catalogues", len(res["openai_catalogue_tools"]))
    a = np.array(list(res["anthropic_baseline_turn"].values()))
    print(f"anthropic baseline per turn: mean {a.mean():.0f}, median {np.median(a):.0f}")


if __name__ == "__main__":
    main()
