# What the router is allowed to see: recall of BM25 tool search

An open, reproducible measurement of **recall@k for vendor-style BM25 tool search**
as a function of catalogue size, on the public BFCL multi-turn benchmark. The
retriever is calibrated against Anthropic's live `tool_search_tool_bm25_20251119`.

Anthropic, Google and OpenAI all ship "tool search": tool schemas are deferred and
retrieved on demand. Each lets the selecting step see a different amount of the
catalogue. Published accuracy figures so far are single points: vendor-run,
end-to-end, or at an unstated catalogue size. This repo produces the **curve**, and
separates the retriever's losses from the losses in writing the query.

| Arm | Query | Status | API cost |
|---|---|---|---|
| A | raw user turn | done | $0 |
| B | written by Claude (Sonnet 5.5) using the live search tool | done | $6.40 |
| C | live tool vs this repo's BM25 on identical queries | done for native catalogues (from Arm B) | included above |

## Headline

BFCL multi-turn `base`: 200 tasks, 734 user turns, 1,100 required-tool instances.
Catalogues grow from the task's own ~28 tools to 2,000 by adding random BFCL
distractors (5 seeds). Recall is measured for the **intent tool**, the tool the
user asked for. Bands in the figures are 95% cluster-bootstrap CIs over tasks.

| Tools in catalogue | native (~28) | 50 | 100 | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| **A** raw user turn, top 5 | 79.7% | 75.8% | 73.5% | 69.7% | 66.3% | 62.6% | **59.0%** |
| **B** model's first query, top 5 | 81.4% | 80.1% | 79.0% | 78.3% | 77.2% | 74.7% | **72.0%** |
| **B** all the model's searches that turn | **93.4%** | 91.9% | 90.8% | 89.7% | 88.2% | 86.0% | **83.3%** |

![Arm A vs Arm B](figures/fig9_arm_a_vs_arm_b.png)

### Findings

1. **The model writing the query adds little on small catalogues and a lot on
   large ones.** It adds +2 points on the task's own tools and +13 at 2,000. The
   model compresses a median 27-word request into a 5-word keyword query, and
   searches again on 32% of turns ([fig 11](figures/fig11_query_behaviour.png)).
   With every search counted, 93% of intent tools are found natively and 83% at
   2,000 tools.
2. **Even so, one intent tool in six is missed at 2,000 tools.** Raw-query
   retrieval falls from 80% to 59% ([fig 1](figures/fig1_recall5_vs_catalogue.png)),
   and only 54% of turns get *every* intent tool in one top-5 search
   ([fig 3](figures/fig3_turn_level_success.png)).
3. **Plumbing tools are effectively invisible.** These are calls the user never
   names, such as `cd`, logins and ID lookups. Recall@5 is 44% falling to 36%
   (Arm A), and model-written queries don't fix it: 35% for the first query, 48%
   across all searches at native size.
4. **On a miss, search still returns something.** On 98.5% of `miss_func` turns,
   where the needed tool is withheld, the search returned a non-empty result. The
   top-1 score separates "tool present" from "tool withheld" barely better than
   chance (AUC 0.60, paired on the same utterance). The "empty `tool_references`"
   case in the docs is close to unreachable
   ([fig 7](figures/fig7_miss_detection.png)).
5. **Size is the driver.** Random and same-suite distractors converge by 250
   tools. Removing BFCL's `"This tool belongs to the X API"` prefix changes recall
   by 2–3 points ([fig 4](figures/fig4_distractors_and_prefix.png)). Every tool
   suite loses 8–34 points between native and 2,000
   ([fig 5](figures/fig5_per_suite.png)).
6. **A larger k helps but doesn't close the gap.** Recall@20 is 96% native, 90% at
   100 tools and 77% at 2,000 ([fig 2](figures/fig2_recall_at_k.png)).
7. **End to end, the model's first tool call is a required tool on 57% of turns.**
   This is a strict metric: a sensible `pwd` before `ls` counts as wrong.

### Calibration against the live tool (Arm C on native catalogues)

Anthropic documents which fields are indexed (name, description, argument names,
argument descriptions) and the default of 5 results. It does not document
tokenisation, stemming, stop-words, k1 or b. Arm B produced 1,001 live searches,
each with the exact query, catalogue and returned tools. Every offline
configuration was scored against them (`results/calibration.csv`, 840 settings):

| Offline configuration | same top-1 as live | overlap with live set |
|---|---|---|
| Documented default (no stemming or stop-words, k1=1.2, b=0.75) | 82.2% | 76.1% |
| **Calibrated: stop-words + Snowball stemmer, k1=1.2, b=1.0** | **92.4%** | **90.3%** |

All four indexed fields fit best, which matches the docs. Two independent checks:
- **Recall.** On native catalogues, intent recall of the model's first query is
  **81.1% from the live tool and 81.4% from the offline replay.**
- **Self-indexing.** The live tool also indexes *itself*: `tool_search_tool_bm25`
  appears in 86 of its result lists.

All headline numbers use the calibrated configuration. The documented-default
results are in [`figures/appendix_default_bm25/`](figures/appendix_default_bm25),
including the k1 × b and tokeniser sensitivity sweep (fig 8). The conclusions are
the same under both.

![Calibration](figures/fig10_live_calibration.png)

## Figures

Each figure is in `figures/` as PNG (web), SVG and PDF (print), with its plotted
numbers in `figures/data/<name>.csv`.

| # | File | Shows |
|---|---|---|
| 1 | `fig1_recall5_vs_catalogue` | Arm A recall@5 vs size, intent vs plumbing |
| 2 | `fig2_recall_at_k` | Recall@k, k = 1–20, at native / 100 / 2,000 |
| 3 | `fig3_turn_level_success` | Share of turns whose search returns any / all intent tools |
| 4 | `fig4_distractors_and_prefix` | Distractor source; namespace prefix ablation |
| 5 | `fig5_per_suite` | Per tool suite, native vs 2,000 |
| 6 | `fig6_hardest_tools` | Tools missed even with no distractors |
| 7 | `fig7_miss_detection` | Withheld-tool turns: score distributions and ROC |
| 9 | `fig9_arm_a_vs_arm_b` | **Raw turn vs model-written queries vs all searches** |
| 10 | `fig10_live_calibration` | Offline BM25 agreement with the live tool |
| 11 | `fig11_query_behaviour` | Searches per turn; query length vs request length |
| 8 | `appendix_default_bm25/fig8_sensitivity` | k1 × b and tokeniser sweep (default config) |

## Method

**Data.** BFCL multi-turn (`base`, `long_context`, `miss_func`), introduced in
BFCL v3 and shipped under a `BFCL_v4_` prefix. Pinned to gorilla commit
`6ea5797`, with checksums in `data/SHA256SUMS`. Each task's native catalogue is
its involved API classes minus `excluded_function`.

**Gold labels.** The function names in each turn's ground-truth call sequence.
Each is tagged as either:
- *intent*: the tool the user asked for, or
- *plumbing*: a prerequisite or lookup the user rarely names (`cd`, `ls`, logins,
  login-status checks, `get_user_id`, `get_symbol_by_name`,
  `get_zipcode_based_on_city`, `pressBrakePedal`, …).

The list is explicit in [`src/tsr/data.py`](src/tsr/data.py) and both groups are
always reported.

**Catalogues.** The native catalogue plus distractors up to N ∈ {50, 100, 250,
500, 1,000, 2,000}. The pool (2,823 tools) has two parts:
- the other BFCL multi-turn classes, plus BFCL's memory and web-search classes;
- every unique single-turn BFCL function. Any function sharing a name with a
  multi-turn tool is dropped (51 removed), so an exact-name twin can never count
  as a miss.

Seeds are a CRC of (task, size, seed, regime), so every arm sees identical
catalogues.

**Retrieval.** BM25 in [`src/tsr/bm25.py`](src/tsr/bm25.py), unit-tested against a
hand calculation:
- Lucene-style IDF, recomputed for each catalogue.
- Pessimistic tie-breaking: a gold tool tied with others ranks after all of them.
- A zero score counts as "not retrieved".

**Arm A.** The raw text of the user's turn is the query. No model, no history.

**Arm B.** One API call per turn to `claude-sonnet-5-5` (effort `medium`, adaptive
thinking):
- **Tools:** the real `tool_search_tool_bm25_20251119` plus the task's tools, all
  `defer_loading: true`. The tool text is identical to the offline index.
- **Context:** earlier user turns are given as an "already handled" list, because
  BFCL has no reference assistant replies.
- **What's recorded:** only the first response. That captures every search query
  and its `limit`, the live results, and the first client tool called. No tool is
  executed.
- **No refusal fallback**, so one model writes every query.
- **Replay:** the queries are replayed offline at every catalogue size. A turn's
  retrieved set is the union of its searches, each cut at the model's `limit`
  (default 5).
- **Not executed:** 24 searches were issued in the same response as a client tool
  call, so the live API never ran them. They still count in the replay.

**`miss_func`.** BFCL withholds one tool until the turn after the user asks for it.
That turn is scored with the tool withheld and with it put back.

## Reproduce

```bash
make data          # fetch + checksum-verify BFCL (pinned commit)
make arm-a         # ~4 min, no API key
make score-b       # replay committed Arm B queries offline (~6 min)
make calibrate     # live-vs-offline agreement grid (~3 min)
make figures       # calibrated set + default-config appendix
make test
```

Re-running the Arm B API calls (about $6.50, needs `ANTHROPIC_API_KEY` in `.env`)
is optional, because the raw responses are committed in
`results/arm_b/base_claude-sonnet-5-5.jsonl`:

```bash
make arm-b
```

All offline steps are deterministic, and a re-run gives byte-identical results.
Tested with the versions in `requirements.txt`.

## Caveats

- **Offline replay at larger sizes is a model of the live tool.** It matches the
  live tool on the top result 92% of the time, and its recall matches live recall
  within 0.3 points at native size. Larger live catalogues were not run.
- **One model, one effort level, first response only.** A model that refines its
  search after seeing results would score higher. Arm B is a lower bound on
  multi-step search.
- BFCL descriptions are clean and consistently written, so real catalogues are
  likely harder. Distractors come from BFCL only, which caps the scale at about
  2,800 tools.
- The intent/plumbing split is a hand-written heuristic. Both groups are always
  reported.

## Related numbers (single points, for context)

- Anthropic, *Advanced tool use* (Nov 2025): end-to-end MCP-eval accuracy with Tool
  Search went from 49% to 74% (Opus 4) and from 79.5% to 88.1% (Opus 4.5).
  Catalogue size not stated.
- Arcade: 64% retrieval accuracy for BM25 and 56% for regex, across 4,027 tools.
- Stacklok (a competing vendor): 34% at 2,792 tools.
- Shi et al., *Retrieval Models Aren't Tool-Savvy* (ToolRet), ACL Findings 2025.

## Roadmap

- Live Arm C at 1,000–2,000 tools on a subsample, to check the replay at scale.
- OpenAI and Google tool-search arms (the other two columns of the comparison).
- Multi-step Arm B: return the search results and let the model search again.
- A larger distractor corpus (ToolRet, 43k tools) to test "thousands of tools".
- Phase 2: hand-labelled twin utterances (knowledge phrasing vs account phrasing).

## Layout

```
src/tsr/        bm25.py (retriever + configs), data.py (BFCL, plumbing list), eval.py (Arm A), schema.py (BFCL -> API tools)
scripts/        fetch_data.sh, run_arm_a.py, run_arm_b.py, score_arm_b.py, calibrate_live.py, sensitivity.py, make_figures.py
results/        per-instance ranks (csv.gz), Arm B raw responses (jsonl), calibration grid, summaries
figures/        png/svg/pdf + data/*.csv; appendix_default_bm25/
tests/          BM25 / tokeniser unit tests
```
