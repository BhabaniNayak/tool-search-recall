# What the router is allowed to see: recall of BM25 tool search

An open, reproducible measurement of **recall@k for vendor-style BM25 tool search**,
as a function of catalogue size, on the public BFCL multi-turn benchmark.

Anthropic, Google and OpenAI all ship "tool search" (defer tool schemas, retrieve
them on demand). Each lets the selecting step see a different amount of the
catalogue. Published accuracy figures so far are single points: vendor-run,
end-to-end, or at an unstated catalogue size. This repo produces the **curve**, and
separates retrieval quality from query writing.

> Status: **Arm A complete** (raw user turn as the query, no model in the loop,
> $0). Arms B (model-written queries) and C (live vendor tool, for calibration)
> are next. See [Roadmap](#roadmap).

## Headline (Arm A)

BFCL multi-turn `base`, 200 tasks, 734 user turns, 1,100 required-tool instances.
BM25 (k1=1.2, b=0.75) over tool name, description, argument names and argument
descriptions, as Anthropic documents for `tool_search_tool_bm25_20251119`.
Distractors are drawn uniformly at random; 5 seeds; 95% CIs from a cluster
bootstrap over tasks.

| Tools in catalogue | native (~28) | 50 | 100 | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| Recall@5, **intent** tool | **77.8%** | 69.8% | 67.5% | 64.4% | 62.0% | 58.7% | **55.2%** |
| Recall@5, plumbing tool | 47.0% | 44.5% | 43.4% | 41.0% | 39.5% | 37.1% | 36.0% |
| Turns with **every** intent tool in top 5 | 73% | 66% | 63% | 59% | 56% | 53% | 49% |

![Recall@5 vs catalogue size](figures/fig1_recall5_vs_catalogue.png)

Findings:

1. **One in five requested tools is missed even with no distractors at all**
   (77.8% at ~28 tools). By 2,000 tools almost half are missed (55.2%).
2. **The drop is mostly about size, not the type of distractor.** Random
   distractors and same-suite distractors converge by 250 tools. Stripping BFCL's
   `"This tool belongs to the X API"` namespace prefix costs about 3 points at
   2,000 tools and nothing below 100 ([fig 4](figures/fig4_distractors_and_prefix.png)).
3. **A larger k helps but never closes the gap.** Recall@20 is 97% native, 88%
   at 100 tools and 73% at 2,000 ([fig 2](figures/fig2_recall_at_k.png)).
4. **On a miss, BM25 still returns tools.** On all 200 `miss_func` turns, where the
   needed tool is withheld, the search returned a non-empty result. The top-1
   score separates "tool present" from "tool withheld" barely better than chance
   (AUC 0.59, paired on the same utterance). The "empty `tool_references`" case in
   the docs is effectively unreachable for natural-language queries
   ([fig 7](figures/fig7_miss_detection.png)).
5. **The result holds across the parameters the vendor doesn't document.** Across
   k1 ∈ [0.5, 2], b ∈ [0, 1], stop-words, stemming and identifier splitting, native
   recall@5 stays between 75% and 80%. At 1,000 tools it ranges from 47% to 61%.
   Only b=0 (no length normalisation) is a clear outlier
   ([fig 8](figures/fig8_sensitivity.png)).
6. `long_context` (same tasks, much larger environment state) matches `base`
   within 0.5 points. That is expected, because the user turns barely change.

## Figures

Each figure is in `figures/` as PNG (web), SVG and PDF (print), with its plotted
numbers in `figures/data/<name>.csv`.

| # | File | Shows |
|---|---|---|
| 1 | `fig1_recall5_vs_catalogue` | Headline: recall@5 vs size, intent vs plumbing, bootstrap CI |
| 2 | `fig2_recall_at_k` | Recall@k for k = 1–20 at native / 100 / 2,000 tools |
| 3 | `fig3_turn_level_success` | Share of turns where one search returns any / all intent tools |
| 4 | `fig4_distractors_and_prefix` | Distractor source; namespace prefix ablation |
| 5 | `fig5_per_suite` | Per tool suite, native vs 2,000 |
| 6 | `fig6_hardest_tools` | Tools missed even with no distractors (e.g. `get_account_info` 14%, `cat` 21%) |
| 7 | `fig7_miss_detection` | Withheld-tool turns: score distributions and ROC |
| 8 | `fig8_sensitivity` | k1 × b heatmap; tokeniser variants |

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

The plumbing list is explicit in [`src/tsr/data.py`](src/tsr/data.py) and every
figure reports both groups, so you can disagree with the list and still check the
numbers.

**Catalogue sizes.** The native catalogue plus distractors, up to N ∈ {50, 100,
250, 500, 1,000, 2,000}. The distractor pool (2,823 tools) has two parts:
- the other BFCL multi-turn classes plus BFCL's memory and web-search classes;
- every unique BFCL single-turn function schema. Any function sharing a name with
  a multi-turn tool is dropped (51 removed), so an exact-name twin can never count
  as a miss.

There are two regimes: `uniform`, and `in_domain_first`, which adds the other
multi-turn suites before any single-turn tool.

**Retrieval.** BM25 in [`src/tsr/bm25.py`](src/tsr/bm25.py), unit-tested against a
hand calculation:
- Lucene-style IDF, recomputed for each catalogue.
- Pessimistic tie-breaking: a gold tool tied with others ranks after all of them.
- A zero score counts as "not retrieved".

**Arm A query.** The raw text of the user's turn, with no history and no model.
This is a baseline. In the shipped products the *model* writes the search query,
which is Arm B.

**`miss_func`.** BFCL withholds one tool until the turn after the user asks for it.
We score that turn's utterance twice, with the tool withheld and with it put back,
which gives a paired test of whether a miss is detectable.

## Reproduce

```bash
make data          # fetch + checksum-verify BFCL (pinned commit)
make arm-a         # ~3 min on a laptop CPU, no API key, no GPU
make sensitivity   # ~2 min
make figures
make test
```

Runs are deterministic: distractor samples are seeded from a CRC of
(task, size, seed, regime), and a re-run gives byte-identical output. Results were
produced with the versions in `requirements.txt`. BFCL raw files are not committed:
`make data` fetches them. Result tables (`results/*.csv.gz`) are committed, so the
figures can be rebuilt without re-running.

## Caveats

- **This is not the vendor system.** The vendor's model writes the query, and its
  BM25 settings and tokeniser are not published. Fig 8 bounds how much the settings
  could matter. Arm C will measure how often this implementation's top 5 matches
  the live tool's.
- BFCL tool descriptions are clean and consistently written. Messier real-world
  catalogues are likely harder.
- Distractors come from BFCL only, which caps the scale at about 2,800 tools.
  Testing the "thousands of tools" claim properly needs a larger corpus, such as
  ToolRet's (43k tools).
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

- **Arm B:** the model writes the query from the conversation plus the search
  tool's description (Claude Sonnet 5.5; about $4 for 734 turns). The gap between
  Arms A and B separates query-writing loss from retrieval loss.
- **Arm C:** the live `tool_search_tool_bm25_20251119` with `defer_loading`, on a
  subsample, to measure how often this implementation's top 5 matches the live
  tool's (about $10).
- **Google-style arm:** the model sees every deferred tool's name and description
  and picks one.
- **Phase 2:** hand-labelled twin utterances (knowledge phrasing vs account
  phrasing).

## Layout

```
src/tsr/        bm25.py (retriever), data.py (BFCL loading, plumbing list), eval.py (Arm A harness)
scripts/        fetch_data.sh, run_arm_a.py, sensitivity.py, make_figures.py
results/        raw per-instance ranks (csv.gz) + summary tables
figures/        png/svg/pdf + data/*.csv
tests/          BM25 / tokeniser unit tests
```
