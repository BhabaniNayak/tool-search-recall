"""Prompt audit: where do your per-request tokens go, and what would each architecture
option save?  Offline by default ($0, no API calls).

Two ways to describe your agent
  1. --prompt + --tools   your real system prompt (markdown, sections tagged in the heading) and tool definitions
  2. --what-if            category sizes only, e.g. "core=1500,guardrails=1200,disambiguation=9000,domain=6000,
                          tools=25x220,domains=5"  (no prompt text needed)

Tag prompt sections in their markdown heading with an HTML comment:
  ## Guardrails <!-- category: guardrails; agent: shared -->
  ## Booking rules <!-- category: domain; agent: bookings -->
Categories: core (persona, workflow, tone) · guardrails (safety, PII, age, content) · disambiguation (text that keeps
similar tools/intents apart) · domain (policies and rules for one area) · reference (static facts) · dynamic
(per-user/per-session; not cacheable).  agent: "shared" or the name of the domain/specialist agent it belongs to.

Token counting (--counter)
  estimate   chars / 4 (default; offline; typically within ~15% for English prose)
  anthropic  messages.count_tokens   (free, rate-limited; needs ANTHROPIC_API_KEY)
  openai     responses.input_tokens  (pricing not published at time of writing; needs OPENAI_API_KEY)

Options compared (input tokens per model call, and $ per N sessions)
  A  today, no caching
  B  today with caching working (static prefix cached; see docs/PRODUCTION_GUIDE.md section 7)
  C  B + deferred tools (tool search): schemas leave the prompt, only loaded tools come back
  D  C + move disambiguation text into namespace/tool descriptions (it becomes the search surface)
  E  router (Decisions API) + specialist agents: each specialist carries shared core + guardrails + its own domain
     text + its own tools; plus one router call per user turn

What this does NOT estimate: accuracy and latency. Use the measured numbers in docs/RESULTS.md (tool search: 91-95% of
needed tools found at ~28 tools, ~2x first-response latency) and measure your own with scripts/ci_check.py.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

CATEGORIES = ["core", "guardrails", "disambiguation", "domain", "reference", "dynamic"]
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*(?:<!--(.*?)-->)?\s*$")


# ----------------------------------------------------------------------------- inputs
def parse_prompt(text: str) -> list[dict]:
    """Split markdown into sections at headings; read category/agent tags from <!-- ... -->."""
    sections, cur = [], dict(name="(preamble)", category="core", agent="shared", lines=[])
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            if cur["lines"] or cur["name"] != "(preamble)":
                sections.append(cur)
            tags = dict(kv.split(":", 1) for kv in (m.group(3) or "").split(";") if ":" in kv)
            tags = {k.strip(): v.strip() for k, v in tags.items()}
            cur = dict(name=m.group(2), category=tags.get("category", "untagged"), agent=tags.get("agent", "shared"), lines=[line])
        else:
            cur["lines"].append(line)
    sections.append(cur)
    for s in sections:
        s["text"] = "\n".join(s.pop("lines")).strip()
    return [s for s in sections if s["text"]]


def flatten_tools(raw) -> list[dict]:
    """Accept OpenAI (flat, nested `function`, namespaces), Anthropic and MCP tool definitions."""
    out = []
    for t in raw:
        if t.get("type") == "namespace":
            for f in t.get("tools", []):
                out.append(dict(name=f.get("name"), domain=t["name"], text=json.dumps(f)))
            continue
        if t.get("type") in ("tool_search",) or (t.get("type", "").startswith("tool_search")):
            continue
        f = t.get("function", t)
        out.append(dict(name=f.get("name"), domain=t.get("x-domain") or f.get("x-domain") or "shared", text=json.dumps(t)))
    return out


def what_if(spec: str) -> tuple[list[dict], list[dict]]:
    kv = dict(p.split("=", 1) for p in spec.split(","))
    domains = int(kv.pop("domains", 5))
    n_tools, per_tool = (int(x) for x in kv.pop("tools", "20x220").split("x"))
    sections, tools = [], []
    for cat, n in kv.items():
        n = int(n)
        if cat in ("domain", "disambiguation"):  # spread across domains (disambiguation: half shared, half per domain)
            if cat == "disambiguation":
                sections.append(dict(name="disambiguation (cross-domain)", category=cat, agent="shared", tokens=n // 2))
                n -= n // 2
            for d in range(domains):
                sections.append(dict(name=f"{cat} (domain {d + 1})", category=cat, agent=f"domain{d + 1}", tokens=n // domains))
        else:
            sections.append(dict(name=cat, category=cat, agent="shared", tokens=n))
    for i in range(n_tools):
        tools.append(dict(name=f"tool{i + 1}", domain=f"domain{i % domains + 1}", tokens=per_tool))
    return sections, tools


# ----------------------------------------------------------------------------- counting
def make_counter(kind: str):
    if kind == "estimate":
        return lambda text: max(1, round(len(text) / 4))
    if kind == "anthropic":
        import anthropic
        c = anthropic.Anthropic()
        base = c.messages.count_tokens(model="claude-sonnet-5-5", messages=[{"role": "user", "content": "x"}]).input_tokens
        return lambda text: c.messages.count_tokens(model="claude-sonnet-5-5", messages=[{"role": "user", "content": "x\n" + text}]).input_tokens - base
    if kind == "openai":
        import openai
        c = openai.OpenAI()
        base = c.responses.input_tokens.count(model="gpt-6.2-sol", input="x").input_tokens
        return lambda text: c.responses.input_tokens.count(model="gpt-6.2-sol", input="x\n" + text).input_tokens - base
    raise ValueError(kind)


# ----------------------------------------------------------------------------- model
def estimate(sections, tools, a) -> list[dict]:
    tok = lambda xs: sum(x["tokens"] for x in xs)  # noqa: E731
    static = [s for s in sections if s["category"] != "dynamic"]
    dynamic = tok([s for s in sections if s["category"] == "dynamic"])
    disamb = tok([s for s in sections if s["category"] == "disambiguation"])
    tools_t = tok(tools)
    per_tool = tools_t / max(len(tools), 1)
    domains = sorted({s["agent"] for s in sections if s["agent"] != "shared"} | {t["domain"] for t in tools if t["domain"] != "shared"})
    hist = a.history_tokens  # conversation tokens per call (same for every option)
    calls = a.sessions * a.turns_per_session * a.calls_per_turn
    turns = a.sessions * a.turns_per_session

    def dollars(static_tokens, uncached_tokens, hit, n_calls, price_in=a.price_in, price_cached=a.price_cached):
        per_call = static_tokens * (hit * price_cached + (1 - hit) * price_in) + uncached_tokens * price_in
        return per_call / 1e6 * n_calls

    rows = []
    s_all = tok(static)
    rows.append(dict(option="A  today, no caching", tokens_per_call=s_all + tools_t + dynamic + hist,
                     cost=dollars(s_all + tools_t + dynamic + hist, 0, 0.0, calls)))
    rows.append(dict(option="B  today, caching working", tokens_per_call=s_all + tools_t + dynamic + hist,
                     cost=dollars(s_all + tools_t, dynamic + hist * (1 - a.history_cached), a.cache_hit, calls)
                     + hist * a.history_cached * a.price_cached / 1e6 * calls))
    ns_desc = a.namespace_desc_tokens * max(len(domains), 1)
    loaded = min(a.loaded_tools, len(tools)) * per_tool
    # Loaded tools enter at the end of the context: uncached on the call after the search (once per turn),
    # then part of the cached history for the remaining calls of that session (measured in the production example).
    first = 1 / a.calls_per_turn
    loaded_price = first * a.price_in + (1 - first) * a.price_cached

    def with_loaded(static_t, loaded_t):
        return (dollars(static_t, dynamic + hist * (1 - a.history_cached), a.cache_hit, calls)
                + hist * a.history_cached * a.price_cached / 1e6 * calls + loaded_t * loaded_price / 1e6 * calls)
    c_static = s_all + ns_desc
    rows.append(dict(option="C  B + deferred tools (tool search)", tokens_per_call=c_static + loaded + dynamic + hist,
                     cost=with_loaded(c_static, loaded)))
    d_static = c_static - disamb
    d_loaded = loaded + disamb * (a.loaded_tools / max(len(tools), 1))  # moved text travels with the tools it describes
    rows.append(dict(option="D  C + disambiguation moved into tool/namespace text", tokens_per_call=d_static + d_loaded + dynamic + hist,
                     cost=with_loaded(d_static, d_loaded)))
    # E: router + specialists (uniform traffic across domains unless --traffic given)
    traffic = json.loads(a.traffic) if a.traffic else {d: 1 / len(domains) for d in domains} if domains else {}
    shared = tok([s for s in static if s["agent"] == "shared" and s["category"] != "disambiguation"])
    shared_disamb = tok([s for s in static if s["agent"] == "shared" and s["category"] == "disambiguation"])
    spec_tokens, spec_cost = 0.0, 0.0
    for d, w in traffic.items():
        own = tok([s for s in static if s["agent"] == d])
        own_tools = tok([t for t in tools if t["domain"] in (d, "shared")])
        prefix = shared + own + own_tools + shared_disamb * a.disamb_kept_in_specialists
        spec_tokens += w * (prefix + dynamic + hist)
        spec_cost += w * (dollars(prefix, dynamic + hist * (1 - a.history_cached), a.cache_hit, calls)
                          + hist * a.history_cached * a.price_cached / 1e6 * calls)
    router_prompt = a.router_prompt_tokens if a.router_prompt_tokens is not None else shared_disamb + 600
    router_in = router_prompt + hist + dynamic
    router_cost = router_in * a.price_router / 1e6 * turns
    rows.append(dict(option="E  router (Decisions API) + specialist agents", tokens_per_call=spec_tokens,
                     cost=spec_cost + router_cost, note=f"+ router: ~{router_in:,.0f} tokens/turn at ${a.price_router}/M, one extra hop per turn"))
    return rows


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="system prompt file (markdown with tagged headings)")
    src.add_argument("--what-if", help='category sizes, e.g. "core=1500,guardrails=1200,disambiguation=9000,domain=6000,tools=25x220,domains=5"')
    ap.add_argument("--tools", help="JSON list of tool definitions (OpenAI, Anthropic or MCP shape; namespaces allowed)")
    ap.add_argument("--counter", choices=["estimate", "anthropic", "openai"], default="estimate")
    ap.add_argument("--sessions", type=float, default=1e6)
    ap.add_argument("--turns-per-session", type=float, default=3)
    ap.add_argument("--calls-per-turn", type=float, default=2.3, help="model calls per user turn incl. tool round-trips (measured: 2.3)")
    ap.add_argument("--history-tokens", type=float, default=900, help="average conversation tokens per call")
    ap.add_argument("--history-cached", type=float, default=0.85, help="share of history tokens served from cache")
    ap.add_argument("--cache-hit", type=float, default=0.95, help="share of calls whose static prefix is cached")
    ap.add_argument("--loaded-tools", type=float, default=6, help="tools loaded by search per turn (measured: 2.6-8.1)")
    ap.add_argument("--namespace-desc-tokens", type=float, default=40)
    ap.add_argument("--router-prompt-tokens", type=float, default=None,
                    help="router prompt size; default = cross-domain disambiguation text + ~600 for choice descriptions and guardrail predicates")
    ap.add_argument("--disamb-kept-in-specialists", type=float, default=0.0, help="share of cross-domain disambiguation each specialist still needs")
    ap.add_argument("--traffic", help='JSON share of turns per domain, e.g. {"bookings":0.4,"listings":0.6}')
    ap.add_argument("--price-in", type=float, default=2.0, help="$ per 1M uncached input tokens (gpt-6.2-sol list price)")
    ap.add_argument("--price-cached", type=float, default=0.10, help="$ per 1M cached input tokens")
    ap.add_argument("--price-router", type=float, default=0.10, help="$ per 1M input tokens for the router (Decisions API: $0.10, output free)")
    ap.add_argument("--json", help="write the report as JSON")
    a = ap.parse_args()

    if a.what_if:
        sections, tools = what_if(a.what_if)
    else:
        count = make_counter(a.counter)
        sections = parse_prompt(Path(a.prompt).read_text())
        for s in sections:
            s["tokens"] = count(s["text"])
        tools = flatten_tools(json.loads(Path(a.tools).read_text())) if a.tools else []
        for t in tools:
            t["tokens"] = count(t["text"])

    total = sum(s["tokens"] for s in sections) + sum(t["tokens"] for t in tools)
    print(f"\nWhere the tokens go  (counter: {'what-if' if a.what_if else a.counter})")
    by_cat = defaultdict(int)
    for s in sections:
        by_cat[s["category"]] += s["tokens"]
    by_cat["tool schemas"] = sum(t["tokens"] for t in tools)
    for cat, n in sorted(by_cat.items(), key=lambda kv: -kv[1]):
        print(f"  {cat:16s} {n:8,.0f} tokens  {n / total:6.1%}")
    print(f"  {'TOTAL':16s} {total:8,.0f} tokens  (per model call, before conversation history)")
    if not a.what_if:
        print("\n  sections:")
        for s in sections:
            print(f"    {s['tokens']:6,.0f}  {s['category']:14s} {s['agent']:12s} {s['name'][:60]}")
        untagged = [s for s in sections if s["category"] == "untagged"]
        if untagged:
            print(f"  note: {len(untagged)} untagged section(s); tag them to get a sharper estimate")

    rows = estimate(sections, tools, a)
    base = rows[0]["cost"]
    print(f"\nOptions, {a.sessions:,.0f} sessions x {a.turns_per_session:g} turns x {a.calls_per_turn:g} calls/turn "
          f"(input tokens only; output is similar across options)")
    for r in rows:
        print(f"  {r['option']:52s} {r['tokens_per_call']:8,.0f} tok/call   ${r['cost']:>10,.0f}   {r['cost'] / base:6.1%} of A"
              + (f"\n  {'':52s} {r['note']}" if r.get("note") else ""))
    print("\nNot modelled here: accuracy and latency. Measured on BFCL: tool search finds 91-95% of needed tools at ~28 tools and "
          "~2x first-response latency; a router adds one hop and its errors multiply with the specialist's. See docs/ENTERPRISE_DECISION_GUIDE.md.")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(sections=[{k: v for k, v in s.items() if k != "text"} for s in sections],
                                                tools=[{k: v for k, v in t.items() if k != "text"} for t in tools], options=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
