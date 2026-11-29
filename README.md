# Deferred-Tool Recall (DTR): does tool search find the tool?

**DTR@k(N)** is the share of required tools that a tool-search step puts in front
of the model, when the catalogue holds N tools and a search returns up to k. This
repo measures it live for Anthropic's and OpenAI's shipped tool search on the
public BFCL multi-turn benchmark. It plots DTR against catalogue size, **against
the tokens the search saves**, and against latency, and it classifies every miss.

Anthropic, Google and OpenAI all ship "tool search": tool schemas are deferred and
retrieved on demand. They differ in how much the selecting step sees before it
searches. Vendors sell the token savings; this repo measures what those savings
cost in recall.

> **Snapshot:** run on **2026-11-29**. Models: `claude-sonnet-5-5` and
> `gpt-6.2-sol`. Tools: `tool_search_tool_bm25_20251119` and OpenAI hosted
> `tool_search`. Total live API spend: **$28.17**. See the
> [reproducibility contract](#reproducibility-contract).

## Headline numbers

BFCL multi-turn `base`: 200 tasks, 734 user turns. "Intent" means the tool the
user asked for. "Plumbing" means calls the user never names (`cd`, logins, ID
lookups).

**Live, on each task's own ~28 tools:**

| Setting | What the selector sees first | DTR, intent | DTR, plumbing | Tools loaded / turn | Input tokens saved |
|---|---|---|---|---|---|
| Anthropic BM25 (Claude writes the query) | nothing | 91.0% | 45.1% | 5.9 | 36% |
| OpenAI namespaced | 2–4 namespace descriptions | **95.4%** | 59.1% | 7.8 | 41% |
| OpenAI namespaced, all 11 suites | 11 namespace descriptions | 94.2% | 57.3% | 8.1 | 23% |
| OpenAI bare functions (Google's setting) | every tool's name + description | 93.6% | **64.0%** | **2.6** | −1% |

**As the catalogue grows (Anthropic BM25, Claude's live queries):**

| Tools in catalogue | ~28 | 50 | 100 | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| Input tokens saved | 36% | 69% | **85%** | 94% | 97% | 99% | **99.3%** |
| DTR, intent (replay) | 93.4% | 91.9% | **90.8%** | 89.7% | 88.2% | 86.0% | **83.3%** |
| DTR, intent (live, 100-turn sample) | 92.5% | | | | | | **81.9%** |

![Recall vs tokens saved](figures/fig14_recall_vs_tokens_saved.png)

## Findings

1. **The savings are real, and so is the trade.**
   - Anthropic's "over 85% saved" corresponds to about **100 tools**, where DTR is
     91%.
   - At 2,000 tools search saves 99.3% of input tokens (476k → 3.6k per turn), but
     about **one requested tool in six is not found** (82% live, 83% replay).
   - On a small catalogue (~28 tools) the saving is only 36%. With bare functions
     it is nothing at all (−1%), because the names and descriptions are sent anyway.
2. **Search roughly doubles the latency of the first response** (fig 15).
   - Anthropic: median 1.3s → 2.6s, p90 1.9s → 5.8s.
   - OpenAI: median 1.2s → 2.3s.
   - At 2,000 tools Anthropic's median is 3.9s and p90 7.4s.
3. **On ~28 tools, search does not cost end-to-end correctness.** The model's first
   call is a required tool on 52% of turns without search and 54–55% with it
   (Claude); 48% and 46–52% for GPT. This strict metric counts a sensible `pwd`
   before `ls` as wrong.
4. **Seeing the names buys precision.** OpenAI bare functions reach 94% DTR while
   loading 2.6 tools, against 91% from 5.9 for blind BM25, and find more plumbing
   tools (64% vs 45%).
5. **Misses are dilution, not near-synonyms** ([failure taxonomy](#failure-taxonomy),
   fig 16).
   - At 2,000 tools, 59% of BM25 misses are buried more than 5 places below the
     cut-off, and 35% sit just below it.
   - The tool that took the top slot came from another domain 54% of the time.
     A near-synonym sibling took it in **under 1%** of misses.
6. **On a miss, search almost never comes back empty** (fig 13). At most 1 of 200
   withheld-tool turns per system had every search return nothing. Claude stops and
   tells the user 32% of the time, GPT 14–16%.
7. **Letting the model write the query is worth +2 points of DTR on small
   catalogues and +13 at 2,000 tools** (fig 9). The model compresses a median
   27-word request into a 5-word query.
8. **Results are stable across repeat runs.** Across 3 repeats of 100 turns, DTR
   ranges over 1.6 points (Claude) and 3.2 points (GPT). 97.6% and 92.1% of
   individual tool outcomes were identical in all three runs.

## Failure taxonomy

How each miss happened, for intent tools (`scripts/taxonomy.py`,
`results/taxonomy_*.csv`):

| Cause | Meaning | BM25 ~28 tools | BM25 2,000 tools |
|---|---|---|---|
| buried | ranked more than 5 places below the cut-off | 48% of misses | 59% |
| just below cut-off | ranked within 5 places of the cut-off | 37% | 35% |
| no shared words | the query and the tool share no indexed term | 13% | 5% |
| no search | the model did not search | 2% | 1% |

At 2,000 tools, the tool that took the top slot was from another domain (54%), a
different tool from the same suite (45%), or a near-synonym sibling (0.7%).

**OpenAI** (live, ~28 tools), by miss count:

| Condition | Wrong namespace | Right namespace, not loaded | Not selected by the model | No search |
|---|---|---|---|---|
| Namespaced | 17 | 22 | – | 4 |
| Namespaced, all 11 | 35 | 19 | – | – |
| Bare functions | – | – | 55 | 5 |

The undocumented two-stage behaviour explains the "right namespace, not loaded"
column. Hosted search carries `paths` **and an undocumented `query`**, and the
server returns up to 8 tools from inside the chosen namespaces.

## All figures

Each figure is in `figures/` as PNG, SVG and PDF, with its numbers in
`figures/data/<name>.csv`.

| # | File | Shows |
|---|---|---|
| 1 | `fig1_recall5_vs_catalogue` | Arm A (raw user turn as query): DTR@5 vs size, intent vs plumbing |
| 2 | `fig2_recall_at_k` | DTR@k for k = 1–20 at ~28 / 100 / 2,000 tools |
| 3 | `fig3_turn_level_success` | Share of turns whose search returns any / all intent tools |
| 4 | `fig4_distractors_and_prefix` | Distractor source; namespace-prefix ablation |
| 5 | `fig5_per_suite` | Per tool suite, ~28 vs 2,000 tools |
| 6 | `fig6_hardest_tools` | Tools missed even with no distractors |
| 7 | `fig7_miss_detection` | Offline: does the top score reveal a missing tool? (AUC 0.60) |
| 9 | `fig9_arm_a_vs_arm_b` | Raw-turn query vs model-written query vs all searches |
| 10 | `fig10_live_calibration` | Offline BM25 agreement with the live tool |
| 11 | `fig11_query_behaviour` | Searches per turn; query length vs request length |
| 12 | `fig12_live_settings` | Live comparison of the four settings |
| 13 | `fig13_live_miss_behaviour` | Live: what each system does when the tool is missing |
| **14** | `fig14_recall_vs_tokens_saved` | **DTR vs input tokens saved** |
| **15** | `fig15_latency` | **Latency with and without search** |
| **16** | `fig16_failure_taxonomy` | **How retrieval misses** |
| 8 | `appendix_default_bm25/fig8_sensitivity` | BM25 k1 × b and tokeniser sweep |

## Method

**Data.** BFCL multi-turn `base`, `long_context` and `miss_func` (introduced in v3,
shipped with a `BFCL_v4_` prefix). Pinned to gorilla commit `6ea5797`, with
checksums in `data/SHA256SUMS`. Each task's native catalogue is its involved API
classes minus `excluded_function`, about 28 tools on average. Distractors come
from a pool of 2,823 BFCL tools; any function sharing a name with a native tool is
dropped. Catalogue seeds are a CRC of (task, size, seed, regime), so every arm sees
identical catalogues.

**What counts as correct.**
- **DTR:** the gold tool is among the tools the search returned or loaded that
  turn. All searches in the turn count, each cut at the model's own `limit`
  (default 5); OpenAI loads up to 8 per namespace.
- **Gold:** the function names in BFCL's ground-truth call sequence for the turn.
- **Intent vs plumbing:** plumbing is a hand-written list in
  [`src/tsr/data.py`](src/tsr/data.py), and both groups are always reported.
- **First call correct:** the model's first client tool call is one of the
  turn's gold tools.

**Arms.**
- **A:** the raw user turn as the BM25 query.
- **B:** Claude (`claude-sonnet-5-5`, effort `medium`) using the live
  `tool_search_tool_bm25_20251119`, with every task tool deferred.
- **OpenAI:** `gpt-6.2-sol`, reasoning effort `medium`, hosted `tool_search`, in
  three conditions.
- **Shared setup:** the tool text and context are identical across vendors. Earlier
  user turns are given as an "already handled" list. Only the first response is
  recorded, and no tool is executed.

**Offline replay and calibration.**
- The model-written queries are replayed at every catalogue size through this
  repo's BM25.
- The BM25 is **calibrated to the live tool**: stop-words, Snowball stemming,
  k1=1.2, b=1.0. On 1,001 identical searches it gives the same top-1 as the live
  tool 92.4% of the time, with 90.3% overlap in the returned set.
- **Measured bias:** the replay runs 2–4 points optimistic. At ~28 tools it gives
  94.5% against 92.5% live; at 2,000 tools, 85.8% against 81.9%. That is mostly
  because it counts searches the live API never executed.

**Tokens and latency.**
- **Tokens with search:** `usage.input_tokens` measured live.
- **No-search baseline:** counted with each vendor's counting endpoint, with no
  inference: Anthropic `messages.count_tokens` and OpenAI
  `responses.input_tokens`.
- **Larger catalogues:** per-tool token costs were counted for 400 tools and fitted
  against definition length (R² 0.98). The fit is within 0.8% of direct counts of
  whole 250-, 1,000- and 2,000-tool catalogues.
- **Deferred tools are not billed:** 2,000 deferred tools cost 3.6k input tokens
  per turn, against 3.3k at ~28.
- **Latency:** client-side wall clock including network, on a fixed sample of 100
  turns with 3 concurrent requests.

## Threats to validity

- **BFCL was not built for retrieval evaluation.** It labels the tools a task
  requires, not which tools are confusable. It contains *lexical* near-pairs: 29
  within-suite pairs at TF-IDF cosine ≥ 0.5, such as `gallon_to_liter` /
  `liter_to_gallon`, `pressBrakePedal` / `releaseBrakePedal`, `fund_account` /
  `withdraw_funds` and `cp` / `mv`. It has **no semantic twins of the kind that
  break production routers**, such as the same request phrased as a knowledge
  question vs an account action. Tools with a lexical twin were found *more*
  often (96% vs 91%). DTR here is therefore likely an upper bound for catalogues
  with real collisions.
- **Descriptions are clean and consistently written.** Real catalogues are messier.
- **Distractors come from BFCL only.** The scale is capped at about 2,800 tools,
  and the single-turn distractors are a different domain from the tasks.
- **One model per vendor, one effort level, first response only.** A model that
  refines its search after seeing results could score higher. Claude and GPT also
  differ, so vendor comparisons compare *shipped systems*, not retrieval algorithms.
- **Replay bias.** Replayed numbers beyond ~28 tools are 2–4 points optimistic,
  measured live at 2,000 tools.
- **Variance.**
  - Distractor seeds (5) and task bootstraps give the confidence intervals.
  - Live repeat variance was measured on 100 turns × 3 runs (DTR range 1.6–3.2
    points). The full 734-turn live runs were done once.
  - Latency was measured once per condition, from one client location.
- **Tokenisers differ across vendors**, so cross-vendor token counts are
  indicative. OpenAI costs above ignore prompt-caching discounts and are an upper
  bound.
- **Plumbing labels and the "first call correct" metric are strict**, so a
  reasonable `pwd` counts as wrong.

## Reproducibility contract

| Item | Value |
|---|---|
| Run date | 2026-11-29 (all live runs) |
| Models (requested = served, per the API response) | `claude-sonnet-5-5`, `gpt-6.2-sol`. `gpt-6.2-sol` has no dated snapshot ID, so OpenAI may update it in place |
| Tools | `tool_search_tool_bm25_20251119`; OpenAI hosted `{"type": "tool_search"}` (Responses API) |
| API / SDK | Anthropic API version `2026-10-21`, `anthropic==2.14.0`, `openai==3.60.0` (all versions in `requirements.txt`) |
| Data | BFCL at gorilla `6ea5797`, checksummed |
| Raw outputs | every live response is committed (`results/arm_b/`, `results/openai/`) |
| Cost to reproduce everything live | **$28.17** at list prices: $13.25 Anthropic + $14.92 OpenAI. Offline replays, calibration and figures cost $0 |
| Re-run policy | Re-run `make live` when either vendor changes a tool version, a model, or tool-search behaviour or docs, and at least every 6 months. Each re-run is committed as a new dated snapshot, never overwriting this one |

## CI bridge: test your own catalogue

`scripts/ci_check.py` measures DTR for **your** tool catalogue, offline and for
free, using the BM25 calibrated to Anthropic's live tool:

```bash
python scripts/ci_check.py --tools tools.json --cases cases.jsonl --k 5 --min-recall 0.8 --grow 500
```

- **`tools.json`:** your tool definitions, in Anthropic, OpenAI or MCP shape.
- **`cases.jsonl`:** labelled requests, one per line, e.g.
  `{"queries": ["…"], "expected": ["tool_name"]}`. Use the queries your agent
  actually writes; it may search several times per turn.
- **`--grow N`:** adds N BFCL distractor tools, so you see the curve before your
  catalogue reaches that size.
- **Result:** it prints each miss, with rank and what came back instead, and exits
  1 below the threshold.

`.github/workflows/tool-recall.yml` runs it on every pull request; the example in
`examples/ci/` gives 87.8% on its own catalogue and 84.7% with 500 extra tools.

How to use it:
1. Collect 50–100 real requests with the tool that should handle each.
2. Gate on DTR@k at your current size *and* at your planned size.
3. Re-run whenever a tool description changes: descriptions are the retrieval
   surface.

The CI check is a proxy. It does not model OpenAI's namespace selection, and it
cannot replace a live check for semantic collisions.

## Reproduce

```bash
make venv && make data
make arm-a score-b calibrate sensitivity score-live   # offline, $0
python scripts/count_tokens.py                         # free counting endpoints (rate-limited)
python scripts/taxonomy.py && python scripts/analyze_live.py
make figures
```

Live runs are optional, because every raw response is committed. They need
`ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in `.env`:

```bash
make arm-b arm-b-miss openai live-sample   # ~$28 in total
```

## Related numbers (single points, for context)

- Anthropic, *Advanced tool use* (Nov 2025): end-to-end MCP-eval accuracy with Tool
  Search went from 49% to 74% (Opus 4) and from 79.5% to 88.1% (Opus 4.5).
  Catalogue size not stated.
- Arcade: 64% retrieval accuracy for BM25 and 56% for regex, across 4,027 tools.
- Stacklok (a competing vendor): 34% at 2,792 tools.
- Shi et al., *Retrieval Models Aren't Tool-Savvy* (ToolRet), ACL Findings 2025.

## Layout

```
src/tsr/        bm25.py (retriever + configs), data.py (BFCL, plumbing list), eval.py, schema.py, live.py
scripts/        run_arm_a / run_arm_b / run_openai (live), score_arm_b / score_openai, calibrate_live,
                count_tokens, taxonomy, analyze_live, sensitivity, make_figures, ci_check, fetch_data.sh
results/        raw live responses (arm_b/, openai/), replays, calibration, token counts, latency,
                variance, taxonomy, collisions, summaries
figures/        png/svg/pdf + data/*.csv; appendix_default_bm25/
examples/ci/    example catalogue + labelled cases for the CI check
```
