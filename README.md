# Deferred-Tool Recall (DTR): does tool search find the right tool?

*A case study of the "tool search" feature that Anthropic, OpenAI and Google
shipped for AI agents: what it saves, what it misses, and why.*

> **In one paragraph.** Agents that can call many tools pay for every tool's
> definition on every request. Vendors now let you *defer* tools and have a search
> step fetch only the few that look relevant. We measured how often that search
> actually returns the tool the user needed, on a public benchmark, with live API
> calls to Anthropic and OpenAI.
> - On a small catalogue (~28 tools) it finds **91–95%** of needed tools.
> - At **2,000 tools** it saves **99%** of the definition tokens, but misses about
>   **1 needed tool in 6**, and it roughly **doubles** response latency.
> - When the right tool doesn't exist, search almost never says so. It returns
>   *something*, and the model has to notice.

**Contents:** [Background](#1-background) · [The use case](#2-the-use-case-being-validated) ·
[How tool search works](#3-how-tool-search-works) · [Hypotheses](#4-what-we-set-out-to-test) ·
[How we tested it](#5-how-we-tested-it) · [Outcome](#6-outcome) ·
[What to do about it](#7-what-this-means-in-practice) · [Test your own catalogue](#8-test-your-own-catalogue) ·
[Go deeper](#9-go-deeper)

---

## 1. Background

An AI agent "calls tools": `send_message`, `book_flight`, `get_stock_info`. Before
it can call one, the model must be shown the tool's **definition**: its name, a
description and the parameters it takes. Every definition is sent with every
request, so:

- **The cost grows with the catalogue.** 20 tools might be 5k tokens per request;
  2,000 tools are about 475k, which is more than most context windows.
- **Accuracy can fall.** Anthropic's docs say a model's ability to pick the right
  tool "degrades once you exceed 30–50 available tools".

In late 2025 and 2026 all three major vendors shipped the same fix, **tool search**.
You mark tools as *deferred*, so their full definitions are no longer sent up
front. When the model needs a tool, a search step finds a few candidates and loads
only those.

The vendors differ in one design choice: **how much the model sees before it
searches**.

| Vendor | What the model sees before searching | How the search matches | Published accuracy |
|---|---|---|---|
| **Anthropic** | nothing but the search tool | BM25 keyword ranking over tool text; top 5 by default | none for retrieval |
| **OpenAI** | the name and description of each *namespace* (a group of tools), or of each tool if not grouped | the model picks namespaces; the matching is undocumented | none |
| **Google** | the name and description of every deferred tool | the model names the tool it wants | none |

**The vendors sell the token savings. None publishes how often the search finds the
right tool.** That number is what this repo measures. We call it **DTR@k(N)**,
*Deferred-Tool Recall*: the share of needed tools that the search puts in front of
the model, when the catalogue has N tools and a search returns up to k.

## 2. The use case being validated

> *"We're building an assistant with a growing set of tools: internal APIs, MCP
> servers, partner integrations. Should we adopt vendor tool search instead of
> loading every tool or building our own router? At what catalogue size does it
> stop being safe?"*

That is a build-versus-buy decision, and it needs three numbers that no vendor
provides:

1. **Recall:** how often the needed tool is retrieved, at our catalogue size.
2. **Cost:** the tokens and latency saved or spent.
3. **Failure mode:** what happens when retrieval misses, and whether the agent
   notices.

## 3. How tool search works

```mermaid
flowchart LR
    U["User request<br/><i>'Move final_report.pdf to temp'</i>"] --> M1["Model"]
    M1 -- "search query<br/><i>'move file directory'</i>" --> S{{"Tool search"}}
    C[("Deferred catalogue<br/>N tool definitions<br/>(not in the prompt)")] --> S
    S -- "top-k matches<br/>(e.g. mv, mkdir, cp, rm, touch)" --> M2["Model, now seeing<br/>k full definitions"]
    M2 -- "tool call<br/>mv(source, destination)" --> T["Tool runs"]
    S -. "miss: the needed tool<br/>is not in the top k" .-> X["Model picks a wrong tool,<br/>asks the user, or gives up"]
```

The question this repo answers is how often the right tool comes out of that
search step, and what it costs when it doesn't.

## 4. What we set out to test

| # | Hypothesis | Why it matters | Verdict |
|---|---|---|---|
| H1 | Recall falls as the catalogue grows | Tool search is sold for *large* catalogues | **Supported:** 93% → 83% from ~28 to 2,000 tools (82% live) |
| H2 | The token savings come with a recall cost | The vendors' headline is savings alone | **Supported:** the advertised "85% saved" ≈ 100 tools at 91% recall; 99% saved at 2,000 tools costs 1 miss in 6 |
| H3 | Letting the model write the search query beats searching with the user's raw words | Deciding whether the model should be in the loop | **Supported, mostly at scale:** +2 points at ~28 tools, +13 at 2,000 |
| H4 | The more the model sees before searching, the better it selects | This is the design dial the vendors set differently | **Partly:** seeing every tool name gives the same recall from **2.6** loaded tools instead of 5.9, but not higher recall |
| H5 | When the needed tool doesn't exist, search returns nothing, as Anthropic's docs describe | An agent relies on that signal to avoid guessing | **Rejected:** at most 1 of 200 such turns per system had every search come back empty |
| H6 | Misses come from near-synonym tools (`cp` vs `mv`) | Tells you whether to rename tools or reduce the catalogue | **Rejected on this benchmark:** under 1% of misses. At 2,000 tools, 94% are dilution: the right tool ranked just below the cut-off or further down |
| H7 | Search adds latency | Hidden cost of the savings | **Supported:** median first-response time roughly doubles (1.3s → 2.6s) |
| H8 | A fast router (OpenAI Decisions API) plus specialist agents can replace one big agent | The multi-agent rebuild many teams are considering | **Not on its own:** it misroutes about 11% of turns (needed tool available 87.5% vs 100%). **Routing only its confident turns (≥ 0.9) and sending the rest to a general agent works:** 98% available, about 1 point off on accuracy, cheaper ([playbook](docs/DECISION_PLAYBOOK.md)) |

## 5. How we tested it

```mermaid
flowchart TB
    subgraph DATA["1 · Public benchmark (BFCL multi-turn)"]
        B["734 user turns from 200 tasks<br/>each labelled with the tools it needs"]
    end
    subgraph CAT["2 · Catalogues of growing size"]
        N["the task's own ~28 tools"] --> G["+ random BFCL tools<br/>→ 50 · 100 · 250 · 500 · 1,000 · 2,000"]
    end
    subgraph RUN["3 · Who writes the query, and which search runs"]
        A["Arm A · the user's raw words<br/>→ BM25 offline ($0)"]
        BB["Arm B · Claude writes the query<br/>→ Anthropic's live BM25 search"]
        O["OpenAI · GPT picks namespaces or tools<br/>→ OpenAI's live hosted search"]
    end
    subgraph MEASURE["4 · Measure"]
        R["DTR: was the needed tool returned?"]
        K["Tokens saved vs loading every tool"]
        L["Latency with vs without search"]
        F["How each miss happened"]
    end
    DATA --> CAT --> RUN --> MEASURE
    BB -. "1,001 live searches calibrate<br/>the offline BM25 (92% agreement)" .-> REPLAY["Offline replay of Claude's queries<br/>at every catalogue size"]
    REPLAY --> MEASURE
```

- **Live API calls (about $28 in total):**
  - Claude (`claude-sonnet-5-5`) with Anthropic's `tool_search_tool_bm25_20251119`.
  - GPT (`gpt-6.2-sol`) with OpenAI's hosted `tool_search`.
  - Both see identical tool text and context.
- **The "growing catalogue" curve** replays Claude's live queries through a BM25
  calibrated to Anthropic's live tool. That keeps 2,000-tool experiments cheap, and
  a live 2,000-tool run checks it: 81.9% live against 85.8% replayed, so the replay
  is slightly optimistic.
- **Full details:** [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## 6. Outcome

**Live, on each task's own ~28 tools:**

| Setting | Model sees first | DTR (needed tool found) | Tools loaded / turn | Tokens saved |
|---|---|---|---|---|
| Anthropic BM25 (Claude writes the query) | nothing | 91.0% | 5.9 | 36% |
| OpenAI, tools grouped in namespaces | 2–4 group descriptions | **95.4%** | 7.8 | 41% |
| OpenAI, all 11 groups offered | 11 group descriptions | 94.2% | 8.1 | 23% |
| OpenAI, ungrouped tools (Google's setting) | every tool name + description | 93.6% | **2.6** | −1% |

**The trade-off as the catalogue grows** (Anthropic): savings rise toward 100%
while recall falls.

![DTR against tokens saved](figures/fig14_recall_vs_tokens_saved.png)

| Tools in catalogue | ~28 | 100 | 500 | 2,000 |
|---|---|---|---|---|
| Input tokens saved | 36% | **85%** | 97% | **99.3%** |
| DTR, needed tool found | 93% | **91%** | 88% | **83%** (82% live) |
| Median latency | 2.6s with search vs 1.3s without | | | 3.9s |

**How misses happen:** mostly the right tool ranks just below the cut-off or
further down. Near-synonym confusion is rare.

![How retrieval misses](figures/fig16_failure_taxonomy.png)

More results, with a figure for each, are in [docs/RESULTS.md](docs/RESULTS.md):
the per-suite breakdown, the hardest tools, miss behaviour, latency and repeat-run
stability.

## 7. What this means in practice

1. **Under about 30 tools, tool search buys little.** It saves about a third of the
   tokens, doubles latency and still misses 5–9% of needed tools. Loading
   everything is simpler.
2. **Between 100 and 2,000 tools it is the only affordable option.** Budget for
   1 miss in 10 at 100 tools and 1 in 6 at 2,000, and plan what the agent does
   then.
3. **Do not treat "the search returned results" as "the tool exists".** Search
   almost never comes back empty. The agent needs its own check that a result
   actually fits the request.
4. **Grouping and visible names help.** OpenAI-style namespaces had the highest
   recall. Showing names up front got the same recall from fewer loaded tools.
5. **Descriptions are the retrieval surface.** Most misses were ranking dilution,
   so improving a tool's description raises its rank.
6. **Wire it in correctly.** Send the tools on every request, keep the system prompt
   and tool list identical for all users, and put per-user context after a cache
   breakpoint. A walkthrough with real OpenAI traffic is in
   [docs/PRODUCTION_GUIDE.md](docs/PRODUCTION_GUIDE.md).
7. **Measure your own catalogue.** This benchmark has no tools that look alike but
   mean different things, so real catalogues will likely do *worse*. Section 8 is a
   free way to check.

## 8. Test your own catalogue

A free, offline check you can put in CI. It uses the BM25 calibrated to
Anthropic's live tool:

```bash
python scripts/ci_check.py --tools your_tools.json --cases your_requests.jsonl --k 5 --min-recall 0.8 --grow 500
```

- **`your_tools.json`:** your tool definitions, in Anthropic, OpenAI or MCP format.
- **`your_requests.jsonl`:** 50–100 real requests, each labelled with the tool
  that should handle it.
- **`--grow 500`:** also tests with 500 extra tools, to show where you'll be after
  growth.
- **Result:** it prints every miss and fails the build below the threshold.

A GitHub Actions workflow is included. See
[docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md#ci-check).

## 9. Go deeper

| If you want to… | Read |
|---|---|
| See every result and figure | [docs/RESULTS.md](docs/RESULTS.md) |
| Check the method, threats to validity and reproducibility contract | [docs/METHODOLOGY.md](docs/METHODOLOGY.md) |
| Reproduce it, or follow the code from question to figure | [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) |
| **Decide:** single agent vs tool search vs a Decisions-API router with specialist agents; guardrails; a staged migration path for an existing in-house agent | [docs/ENTERPRISE_DECISION_GUIDE.md](docs/ENTERPRISE_DECISION_GUIDE.md) |
| **Decision playbook:** the three architectures measured on the same turns, plus a scorecard, eval-set builder, threshold calibration, rollout plan, capacity planning and total cost of ownership | [docs/DECISION_PLAYBOOK.md](docs/DECISION_PLAYBOOK.md) |
| **Build it:** what each request looks like in a production agent (OpenAI), from new session to multi-turn to returning users, with real traffic and cost per session | [docs/PRODUCTION_GUIDE.md](docs/PRODUCTION_GUIDE.md) |

**Quick reproduce.** The offline steps are free; every live response is committed,
so re-running the API calls is optional:

```bash
make venv && make data
make arm-a score-b calibrate score-live analyze figures
```

**Snapshot:** run on 2026-11-29 with `claude-sonnet-5-5`, `gpt-6.2-sol` and
`gpt-6-luna` (Decisions API); re-running everything live costs about $35. Data is
BFCL at gorilla commit `6ea5797`.

### Glossary

| Term | Meaning |
|---|---|
| Tool / tool definition | A function the model can call, and the name, description and parameters describing it |
| Catalogue | All tools an agent could use |
| Deferred tool | A tool whose definition is not sent up front; it is loaded only if search returns it |
| DTR@k(N) | Deferred-Tool Recall: share of needed tools returned by search, with N tools in the catalogue and k returned per search |
| Intent vs plumbing tool | Intent: the tool the user asked for. Plumbing: a prerequisite the user never names (`cd`, login, ID lookup) |
| Namespace | OpenAI's named group of tools; the model sees only the group's description before searching |
| BM25 | A classic keyword-ranking formula; what Anthropic's BM25 search variant uses |
| Replay / calibration | Re-scoring the model's live queries offline at larger catalogue sizes, using a BM25 tuned to match the live tool |
| BFCL | Berkeley Function-Calling Leaderboard, a public benchmark of tool-calling tasks |

## License and citation

Code and docs are under the [MIT License](LICENSE). BFCL-derived content in
`results/` and `figures/` stays under BFCL's Apache License 2.0; see the note in
[LICENSE](LICENSE).

If you use this work, please cite it with [CITATION.cff](CITATION.cff); GitHub's
"Cite this repository" button generates APA and BibTeX from it.
