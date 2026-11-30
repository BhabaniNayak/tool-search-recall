# Methodology, threats to validity, reproducibility

Back to the [case study](../README.md) · [Results](RESULTS.md) ·
[Code walkthrough](CODE_WALKTHROUGH.md)

## The metric

**DTR@k(N), Deferred-Tool Recall:** of the tools a turn needs, the share that the
search step returned during that turn. N is the number of tools in the catalogue;
k is how many a search returns.
- **Anthropic:** k is 5 by default, and the model may set its own `limit`.
- **OpenAI:** up to 8 tools per namespace.
- **A turn with several searches:** a tool counts as found if *any* search returned
  it.

DTR is reported separately for **intent** tools (what the user asked for) and
**plumbing** tools (prerequisites the user never names). The plumbing list is
hand-written, explicit, and versioned in [`src/tsr/data.py`](../src/tsr/data.py).

**Also reported:**
- **First call correct:** the model's first tool call is one of the turn's needed
  tools.
- **Tokens saved:** input tokens with search, against the same request with every
  tool loaded.
- **Latency:** client wall clock for the first response.
- **Behaviour when the needed tool is missing.**

## Data

- **Source:** BFCL (Berkeley Function-Calling Leaderboard) multi-turn: `base`
  (200 tasks, 734 user turns), `long_context`, and `miss_func` (the needed tool is
  withheld until the turn after it's requested). The split was introduced in BFCL
  v3 and ships with a `BFCL_v4_` prefix.
- **Pinning:** gorilla commit `6ea5797`, with checksums in `data/SHA256SUMS`.
- **Gold labels:** the function names in each turn's ground-truth call sequence.
- **Native catalogue:** each task's involved API classes minus
  `excluded_function`, about 28 tools.
- **Distractor pool (2,823 tools):** the other BFCL multi-turn classes, BFCL's
  memory and web-search classes, and every unique single-turn BFCL function. Any
  function sharing a name with a native tool is dropped (51), so an exact-name twin
  can never count as a miss.
- **Catalogue sizes:** 50, 100, 250, 500, 1,000 and 2,000, filled by uniform random
  sampling.
- **Seeds:** a CRC of (task, size, seed, regime), so every arm sees identical
  catalogues.

## Arms

| Arm | Who writes the query | Which search | Cost |
|---|---|---|---|
| A | nobody: the raw user turn is the query | this repo's BM25, offline | $0 |
| B | `claude-sonnet-5-5` (effort `medium`) | Anthropic's live `tool_search_tool_bm25_20251119`, task tools deferred | $6.40 |
| OpenAI | `gpt-6.2-sol` (reasoning effort `medium`) | OpenAI's live hosted `tool_search`: namespaced / all 11 namespaces / bare functions | ~$13 |
| Miss runs | both | live, on 200 withheld-tool turns | ~$5.50 |
| Live sample | both | 100 fixed turns: 3 repeats, no-search baselines, 2,000 tools | $5.60 |
| Router arm | Decisions API router (`gpt-6-luna`) + `gpt-6.2-sol` specialists | 734 turns + 200 withheld-tool turns; all-tools arm completed to 734 turns | ~$7.00 (list) |

**Shared setup:**
- **Tool text** is identical across arms and vendors.
- **Context:** BFCL has no reference assistant replies, so earlier user turns are
  given as a numbered "already handled" list.
- **Only the first response is recorded,** and no tool is executed.
- **No refusal fallback,** so each vendor's queries are written by one model.

**OpenAI namespaces:**
- **Names:** BFCL's own file names (`gorilla_file_system`, `travel_booking`, …).
- **Descriptions:** the one-sentence suite summary BFCL already puts at the start
  of every tool description.

## Offline replay and calibration

The 2,000-tool curve would be expensive to run live at every size, so Claude's
live queries are **replayed** through this repo's BM25 at every catalogue size.

- **Calibration.** Anthropic documents which fields are indexed (name,
  description, argument names, argument descriptions) and the default top 5. It
  does not document tokenisation, stemming, stop-words, k1 or b. The 1,001 live
  searches give the exact query, catalogue and result each time. Every offline
  configuration (840 settings) was scored against them.
- **Best fit:** stop-words + Snowball stemming, k1=1.2, b=1.0. It gives the same
  top-1 as the live tool 92.4% of the time, with 90.3% overlap in the returned set.
- **Replay bias, measured live:** the replay is optimistic by 2–4 points. At ~28
  tools it gives 94.5% against 92.5% live; at 2,000 tools, 85.8% against 81.9%.
  This is mostly because it scores searches that the live API never executed
  (searches issued alongside a tool call).
- **Tie-breaking** is pessimistic: a needed tool tied with others ranks after all
  of them.
- **Zero score** means "not returned".

## Tokens and latency

- **Tokens with search:** `usage.input_tokens` from each live response.
- **No-search baseline:** the same request with every tool loaded and no search,
  counted without inference.
  - **Anthropic:** `messages.count_tokens` (free) gives an exact baseline for
    every turn.
  - **OpenAI:** `responses.input_tokens` gives text per turn plus tools per unique
    catalogue.
- **Larger catalogues:** Anthropic's counting endpoint is limited to 100 requests a
  minute on this account. Per-tool token costs were therefore counted for 400 tools
  (all 150 native, 250 sampled) and fitted against definition length (R² 0.98).
  The fit is within 0.8% of direct counts of whole 250-, 1,000- and 2,000-tool
  catalogues.
- **With-search tokens at size N:** measured live at ~28 and 2,000 tools,
  interpolated on a log scale in between. The range is narrow (3.3k–3.6k), because
  deferred tools are not billed.
- **Latency:** `time.perf_counter()` around each API call, including network.
  Fixed 100-turn sample, 3 concurrent requests, one client location, one run per
  condition.

## Threats to validity

1. **BFCL was not built for retrieval evaluation.**
   - It labels the tools a task needs, not which tools are confusable.
   - It has *lexical* near-pairs: 29 within-suite pairs at TF-IDF cosine ≥ 0.5,
     such as `gallon_to_liter` / `liter_to_gallon`, `pressBrakePedal` /
     `releaseBrakePedal`, `fund_account` / `withdraw_funds` and `cp` / `mv`.
   - It has **no semantic twins of the kind that break production routers**, such
     as the same request phrased as a knowledge question versus an account action.
   - Tools with a lexical twin were found *more* often (96% vs 91%). Treat DTR here
     as an **upper bound** for catalogues with real collisions.
2. **Clean descriptions.** BFCL descriptions are consistent and well written. Real
   catalogues are messier.
3. **Distractors from one source.** Scale is capped at about 2,800 BFCL tools, and
   single-turn distractors are mostly off-domain.
4. **One model per vendor, one effort level, first response only.** A model that
   searches again after seeing results may score higher. Vendor comparisons
   compare *shipped systems*, not retrieval algorithms.
5. **Replay bias.** Replayed numbers beyond ~28 tools run 2–4 points high,
   measured live.
6. **Variance.**
   - Distractor seeds (5) and task-level bootstraps give the confidence intervals.
   - Live repeat variance was measured on 100 turns × 3 runs: a DTR range of
     1.6–3.2 points.
   - The full 734-turn live runs were done once.
7. **Tokenisers differ across vendors,** so cross-vendor token counts are
   indicative. OpenAI costs ignore prompt-caching discounts, so they are an upper
   bound.
8. **Strict labels.** Plumbing tools and "first call correct" count reasonable
   alternatives (such as `pwd`) as wrong.

## Reproducibility contract

| Item | Value |
|---|---|
| Run date | 2026-11-29 (all live runs) |
| Models (requested = served, per the API response) | `claude-sonnet-5-5`, `gpt-6.2-sol`, `gpt-6-luna` (Decisions API). The OpenAI IDs have no dated snapshot, so OpenAI may update them in place |
| Tools | `tool_search_tool_bm25_20251119`; OpenAI hosted `{"type": "tool_search"}` (Responses API) |
| API / SDK | Anthropic API version `2026-10-21`; `anthropic==2.14.0`, `openai==3.60.0`; all versions in `requirements.txt` |
| Data | BFCL at gorilla `6ea5797`, checksummed |
| Raw outputs | every live response is committed (`results/arm_b/`, `results/openai/`) |
| Cost to reproduce everything live | **$35.06** at list prices, before cache discounts ($13.25 Anthropic + $21.81 OpenAI). Offline steps cost $0 |
| Determinism | Offline steps re-run byte-for-byte. Live steps vary within the measured repeat variance |
| Re-run policy | Re-run when either vendor changes a tool version, a model, or tool-search behaviour or docs, and at least every 6 months. Each re-run is committed as a new dated snapshot, never overwriting this one |

## Related numbers

Single points, for context:
- Anthropic, *Advanced tool use* (Nov 2025): end-to-end MCP-eval accuracy with Tool
  Search went from 49% to 74% (Opus 4) and from 79.5% to 88.1% (Opus 4.5).
  Catalogue size not stated.
- Arcade: 64% retrieval accuracy for BM25 and 56% for regex, across 4,027 tools.
- Stacklok (a competing vendor): 34% at 2,792 tools.
- Shi et al., *Retrieval Models Aren't Tool-Savvy* (ToolRet), ACL Findings 2025.
