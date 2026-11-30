# Results

Every number here comes from files in `results/`, and every figure has its plotted
data in `figures/data/<name>.csv`. Back to the [case study](../README.md).

**Terms:**
- **DTR:** the share of needed tools that the search returned.
- **Intent tool:** the tool the user asked for.
- **Plumbing tool:** a prerequisite the user never names, such as `cd`, a login or
  an ID lookup.
- **~28 tools:** each task's own catalogue.

**Contents:** [1. Live comparison](#1-live-comparison-of-the-shipped-systems) ·
[2. Growing catalogue](#2-growing-catalogue) · [3. Tokens saved](#3-tokens-saved-vs-recall) ·
[4. Latency](#4-latency) · [5. Correctness](#5-end-to-end-correctness) ·
[6. When the tool is missing](#6-when-the-needed-tool-does-not-exist) ·
[7. Failure taxonomy](#7-failure-taxonomy) · [8. Query writing](#8-who-writes-the-query) ·
[9. Stability](#9-stability-across-repeat-runs) · [10. Calibration](#10-calibration-against-the-live-tool) ·
[11. Router](#11-router--specialist-agents-vs-one-agent-vs-tool-search) · [12. Detail](#12-more-detail-raw-query-baseline)

---

## 1. Live comparison of the shipped systems

The same 734 turns, the same tool text and the same context, all live.

| Setting | Model sees first | DTR, intent | DTR, plumbing | Tools loaded / turn | First call correct |
|---|---|---|---|---|---|
| Anthropic BM25 (Claude writes the query) | nothing | 91.0% | 45.1% | 5.9 | 57% |
| OpenAI namespaced | 2–4 namespace descriptions | **95.4%** | 59.1% | 7.8 | 48% |
| OpenAI namespaced, all 11 suites | 11 namespace descriptions | 94.2% | 57.3% | 8.1 | 47% |
| OpenAI bare functions (Google's setting) | every tool's name + description | 93.6% | **64.0%** | **2.6** | 48% |

![Live settings](../figures/fig12_live_settings.png)

- **OpenAI's hosted search works in two stages, but only one is documented.** Each
  call carries `paths` (the namespaces chosen) *and an undocumented `query`*. The
  server then returns up to 8 tools from inside those namespaces. The model picked
  the right namespace 98% of the time (96% when offered all 11).
- **With bare functions, `paths` are function names.** The model selects tools
  directly; no retriever is involved.
- **Different models.** Claude and GPT differ, so this compares *shipped systems*.
  GPT's lower first-call figure is largely its habit of calling `pwd` or `ls`
  first.

## 2. Growing catalogue

Recall falls steadily as random BFCL tools are added (Anthropic-style BM25, 5
distractor seeds, cluster-bootstrap confidence intervals):

| Tools in catalogue | ~28 | 50 | 100 | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| Raw user turn as query (Arm A) | 79.7% | 75.8% | 73.5% | 69.7% | 66.3% | 62.6% | 59.0% |
| Model's first query (Arm B) | 81.4% | 80.1% | 79.0% | 78.3% | 77.2% | 74.7% | 72.0% |
| All of the model's searches that turn | **93.4%** | 91.9% | 90.8% | 89.7% | 88.2% | 86.0% | **83.3%** |
| Live, 100-turn sample | 92.5% | | | | | | **81.9%** |

![Arm A vs Arm B](../figures/fig9_arm_a_vs_arm_b.png)

Supporting figures:
- [fig1](../figures/fig1_recall5_vs_catalogue.png): intent vs plumbing.
- [fig2](../figures/fig2_recall_at_k.png): recall@k for k = 1–20.
- [fig3](../figures/fig3_turn_level_success.png): share of turns that get every
  tool they need.
- [fig5](../figures/fig5_per_suite.png): per tool suite. Every suite loses 8–34
  points.
- [fig6](../figures/fig6_hardest_tools.png): tools missed even with no
  distractors.

## 3. Tokens saved vs recall

- **Tokens with search:** measured live.
- **Baseline (every tool loaded):** counted with the vendors' token-counting
  endpoints, with no inference.

| Tools in catalogue | ~28 | 50 | 100 | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| Baseline input tokens / turn | 5.2k | 10.6k | 22.6k | 58.5k | 118k | 237k | 476k |
| With search | 3.3k | 3.3k | 3.4k | 3.4k | 3.5k | 3.5k | 3.6k |
| **Saved** | 36% | 69% | **85%** | 94% | 97% | 99% | **99.3%** |
| DTR (all searches) | 93% | 92% | 91% | 90% | 88% | 86% | 83% |

![DTR vs tokens saved](../figures/fig14_recall_vs_tokens_saved.png)

- **Deferred tools are not billed.** With 2,000 deferred tools, input is 3.6k
  tokens per turn, against 3.3k at ~28.
- **Anthropic's "over 85% saved" (on ~55k tokens)** falls at about 100 BFCL tools.
- **On ~28 tools:** OpenAI namespaces save 41%. Bare functions save nothing (−1%),
  because the names and descriptions are sent anyway.

## 4. Latency

Client-side wall clock for the first response: a fixed sample of 100 turns, 3
concurrent requests.

| | Median | p90 |
|---|---|---|
| Anthropic, no search (all tools loaded) | 1.3s | 1.9s |
| Anthropic, search | 2.6s | 5.8s |
| Anthropic, search, 2,000 tools | 3.9s | 7.4s |
| OpenAI, no search | 1.2s | 1.9s |
| OpenAI namespaced, search | 2.4s | 3.7s |
| OpenAI bare functions, search | 2.2s | 3.3s |

![Latency](../figures/fig15_latency.png)

## 5. End-to-end correctness

The share of turns where the model's first tool call is one of the needed tools,
on the 100-turn sample:

| | Without search | With search |
|---|---|---|
| Claude | 52% | 54–55% (3 runs); 54% at 2,000 tools |
| GPT | 48% | 46–52% namespaced (3 runs); 47% bare |

At this size, search does not cost end-to-end correctness. The metric is strict:
a reasonable `pwd` before `ls` counts as wrong.

## 6. When the needed tool does not exist

These are BFCL's `miss_func` turns: the tool needed is withheld. 200 live turns
per system:

| | Stopped and told the user | Called another tool | Searches that came back empty |
|---|---|---|---|
| Anthropic BM25 | **32%** | 68% | 5.2% |
| OpenAI namespaced | 16% | 84% | 13.4% |
| OpenAI bare functions | 14% | 86% | 1.0% |

![Miss behaviour](../figures/fig13_live_miss_behaviour.png)

- **An empty result is rare, and a fully empty turn rarer.** At most 1 turn in 200
  per system came back empty on every search. The model rephrases until something
  is returned.
- **Claude searches more on these turns,** about 2.3 searches against 1.4
  normally, which roughly doubles its cost per turn.
- **Offline,** the top BM25 score barely separates "tool present" from "tool
  withheld" on the same query: AUC 0.60, where 0.5 is chance
  ([fig7](../figures/fig7_miss_detection.png)).

## 7. Failure taxonomy

Why each needed tool was missed (`results/taxonomy_bm25.csv`,
`results/taxonomy_openai.csv`):

| Cause, BM25 | Meaning | ~28 tools | 2,000 tools |
|---|---|---|---|
| buried | ranked more than 5 places below the cut-off | 48% of misses | 59% |
| just below cut-off | ranked within 5 places of the cut-off | 37% | 35% |
| no shared words | the query and the tool share no indexed term | 13% | 5% |
| no search | the model did not search | 2% | 1% |

At 2,000 tools, the tool that took the top slot was from another domain (54%), a
different tool from the same suite (45%), or a near-synonym sibling (0.7%).

| OpenAI miss counts | Wrong namespace | Right namespace, not loaded | Not selected | No search |
|---|---|---|---|---|
| Namespaced | 17 | 22 | – | 4 |
| Namespaced, all 11 | 35 | 19 | – | – |
| Bare functions | – | – | 55 | 5 |

![Failure taxonomy](../figures/fig16_failure_taxonomy.png)

**Near-synonyms.** BFCL has 29 within-suite pairs with TF-IDF cosine ≥ 0.5
(`results/collisions.csv`), mostly lexical opposites such as `gallon_to_liter` /
`liter_to_gallon`. Tools *with* such a twin were found more often: 96% vs 91% at
~28 tools.

## 8. Who writes the query

- **The model compresses requests.** A median 27-word request becomes a 5-word
  keyword query. The model searches once on 68% of turns, and 2–4 times on the
  rest ([fig11](../figures/fig11_query_behaviour.png)).
- **Its query beats the raw request by +2 points at ~28 tools and +13 at 2,000**
  (fig 9, above).

## 9. Stability across repeat runs

The same 100 turns, run 3 times:

| | DTR range across runs | Tool outcomes identical in all 3 runs |
|---|---|---|
| Anthropic BM25 | 91.3–92.9% | 97.6% |
| OpenAI namespaced | 93.7–96.9% | 92.1% |

## 10. Calibration against the live tool

There were 1,001 live searches with known queries, catalogues and results. Every
offline BM25 configuration was scored against them (840 in the grid,
`results/calibration.csv`):

| Offline configuration | Same top-1 as live | Overlap with live set |
|---|---|---|
| Documented default (no stemming or stop-words, k1=1.2, b=0.75) | 82.2% | 76.1% |
| **Calibrated: stop-words + Snowball stemming, k1=1.2, b=1.0** | **92.4%** | **90.3%** |

![Calibration](../figures/fig10_live_calibration.png)

- **The live tool indexes itself.** It returned `tool_search_tool_bm25` in 86 of
  its result lists.
- **The appendix** [`figures/appendix_default_bm25/`](../figures/appendix_default_bm25)
  repeats every offline figure with the documented-default configuration,
  including the k1 × b and tokeniser sweep (fig 8). The conclusions are the same.

## 11. Router + specialist agents vs one agent vs tool search

Live OpenAI, the same 734 turns. Full method and the playbook are in
[DECISION_PLAYBOOK.md](DECISION_PLAYBOOK.md).

| Same 708 turns | Needed tool available | First call correct | p50 / p90 latency | Cost/turn |
|---|---|---|---|---|
| One agent, all tools loaded | 100% | 45.5% | 1.19s / 1.86s | $0.0014 |
| Tool search (task's namespaces) | 95.4% | 47.5% | 2.37s / 3.72s | $0.0037 |
| Router (Decisions API) + specialists | 87.5% | 40.3% | 1.59s / 2.19s | $0.0011 |
| Hybrid, router ≥ 0.9, else general agent (simulated) | 98.3% | 44.5% | 1.58s / 2.24s | $0.0012 |

![Router vs alternatives](../figures/fig17_router_vs_alternatives.png)
![Router threshold](../figures/fig18_router_threshold.png)

## 12. More detail: raw-query baseline

Arm A uses the raw user turn as the query, with no model involved:
- **Distractor type and namespace prefix.** Random vs same-suite distractors, and
  removing BFCL's "This tool belongs to…" prefix, each move recall by only 2–4
  points ([fig4](../figures/fig4_distractors_and_prefix.png)).
- **Long context.** The `long_context` split matches `base` within 0.5 points.
