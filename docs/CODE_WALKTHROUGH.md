# Code walkthrough: from question to figure

Back to the [case study](../README.md) · [Results](RESULTS.md) ·
[Methodology](METHODOLOGY.md)

This page is for readers who want to re-run the study, check a number, or adapt
it. The order below matches the order of the pipeline.

## The pipeline at a glance

```mermaid
flowchart TB
    F["scripts/fetch_data.sh<br/>BFCL, pinned + checksummed"] --> D["src/tsr/data.py<br/>tasks, gold tools, catalogues"]
    D --> A["scripts/run_arm_a.py<br/>raw-turn BM25 · offline"]
    D --> B["scripts/run_arm_b.py<br/>Claude + live tool search"]
    D --> O["scripts/run_openai.py<br/>GPT + hosted tool_search"]
    B --> SB["scripts/score_arm_b.py<br/>replay Claude's queries at 50…2,000 tools"]
    B --> CAL["scripts/calibrate_live.py<br/>offline BM25 vs live results"]
    B --> SL["scripts/score_openai.py<br/>live DTR for both vendors"]
    O --> SL
    D --> CT["scripts/count_tokens.py<br/>no-search baselines (free counting endpoints)"]
    SB --> TX["scripts/taxonomy.py<br/>how each miss happened"]
    SL --> TX
    SB --> AN["scripts/analyze_live.py<br/>tokens · latency · repeats · end to end"]
    CT --> AN
    A --> MF["scripts/make_figures.py<br/>figures/*.png|svg|pdf + data/*.csv"]
    SB --> MF
    CAL --> MF
    SL --> MF
    TX --> MF
    AN --> MF
    CAL -. "calibrated BM25 config" .-> CI["scripts/ci_check.py<br/>test YOUR catalogue"]
```

The shared library is [`src/tsr/`](../src/tsr):

| Module | What it does | Key names |
|---|---|---|
| [`data.py`](../src/tsr/data.py) | Loads BFCL tasks, gold tools and tool definitions; defines the plumbing list | `load_turns`, `load_class_tools`, `load_single_turn_pool`, `PLUMBING` |
| [`bm25.py`](../src/tsr/bm25.py) | The retriever: tokeniser, BM25 scoring, the two configurations | `tokenize`, `Catalogue.scores`, `rank_of`, `DEFAULT`, `CALIBRATED` |
| [`eval.py`](../src/tsr/eval.py) | The tool universe, distractor sampling, the Arm A loop | `Universe`, `sample_distractors`, `run_split` |
| [`schema.py`](../src/tsr/schema.py) | Converts BFCL definitions into valid API tool definitions | `to_api_tool`, `api_name` |
| [`live.py`](../src/tsr/live.py) | Fixed turn sample; catalogues at any size that match the replay exactly | `sample_turns`, `catalogue_ids`, `unique_api_names` |

## Setup

```bash
make venv          # .venv with the exact versions in requirements.txt
make data          # fetch BFCL at gorilla 6ea5797 and verify checksums
make test          # BM25 unit tests (checked against a hand calculation)
```

Live steps need keys in `.env`, which is gitignored: `ANTHROPIC_API_KEY=…` and
`OPENAI_API_KEY=…`. **They are optional,** because every raw live response is
committed under `results/`.

## Step by step

### 1. Tasks, gold tools and catalogues: `src/tsr/data.py`

- **`load_turns(split)`:** returns one `Turn` per user turn, with the query text,
  the gold tool IDs (parsed from BFCL's ground-truth calls) and the task's native
  catalogue.
- **`miss_func` turns:** these also carry `missing`, the withheld tool.
- **Tool IDs:** `Class.name` for multi-turn tools and `st:<file>:<i>:<name>` for
  distractors.
- **Distractors:** `sample_distractors` in `eval.py` adds them, seeded by a CRC of
  (task, size, seed, regime). That's why the offline replay, the token counting and
  the live 2,000-tool run all see **the same catalogue**.

### 2. Arm A, the raw user turn as the query (offline, $0): `scripts/run_arm_a.py`

```bash
python scripts/run_arm_a.py --config main --bm25 calibrated   # → results/arm_a_main_calibrated.csv.gz
```

For every turn, catalogue size and seed, it scores the catalogue with BM25 and
records the rank of each gold tool (`eval.run_split`).

### 3. Arm B, Claude with Anthropic's live tool search: `scripts/run_arm_b.py`

```bash
python scripts/run_arm_b.py                                  # 734 turns   → results/arm_b/base_claude-sonnet-5-5.jsonl
python scripts/run_arm_b.py --sample 100 --mode baseline --rep 1        # no search, all tools loaded
python scripts/run_arm_b.py --sample 100 --size 2000 --rep 1            # 2,000 deferred tools
python scripts/run_arm_b.py --split miss_func --only-miss               # needed tool withheld
```

- **The request:** `build_request` sends `tool_search_tool_bm25_20251119` plus
  every task tool with `defer_loading: true`.
- **The record (`parse`):** each search's `query` and `limit`, the
  `tool_references` returned, the first tool called, tokens, latency and the
  served model.
- **Resumable:** finished turns are skipped on re-run.

### 4. OpenAI with hosted tool search: `scripts/run_openai.py`

```bash
python scripts/run_openai.py --condition ns_native   # or ns_all · bare · baseline
```

- **`build_tools`** builds each condition:
  - `ns_native`: namespaces (BFCL file name plus the suite summary).
  - `ns_all`: all 11 namespaces.
  - `bare`: ungrouped deferred functions.
  - `baseline`: everything loaded, no search.
- **The raw output items are stored.** `score_openai.openai_searches` pairs each
  `tool_search_call` with what it loaded.

### 5. Replay at every catalogue size: `scripts/score_arm_b.py`

```bash
python scripts/score_arm_b.py results/arm_b/base_claude-sonnet-5-5.jsonl calibrated
```

- **What it does:** re-runs Claude's live queries through the calibrated BM25 at
  ~28 tools and at 50 through 2,000, with the same catalogues as step 2.
- **Self-check:** feeding it the raw user turns reproduces Arm A exactly.
- **Output:** `results/arm_b/*_calibrated_scored.csv.gz`.

### 6. Calibration: `scripts/calibrate_live.py`

- **What it does:** scores 840 BM25 settings (tokeniser × fields × prefix × k1 × b)
  against 1,001 live searches.
- **Output:** `results/calibration.csv`.
- **Where it lands:** the winner is written into `bm25.CALIBRATED`.

### 7. Live DTR for both vendors: `scripts/score_openai.py`

- **What it does:** scores every live run the same way, from the tools each search
  actually loaded.
- **Outputs:** `results/live_comparison.csv.gz` and `results/live_summary.csv`
  (including behaviour when the tool is missing).

### 8. Token baselines: `scripts/count_tokens.py`

- **What it does:** uses the vendors' token-counting endpoints (no inference) to
  count the same requests with every tool loaded.
- **Throttled to 90 requests a minute** for Anthropic's 100-per-minute counting
  limit.
- **Larger catalogues:** a linear fit of tokens against definition length, checked
  against direct counts of 250-, 1,000- and 2,000-tool catalogues (within 0.8%).
- **Output:** `results/token_counts.json`.

### 9. Failure taxonomy: `scripts/taxonomy.py`

- **What it does:** classifies every intent-tool miss.
  - BM25: buried / just below cut-off / no shared words / no search, plus what
    took the top slot.
  - OpenAI: wrong namespace / right namespace not loaded / not selected.
- **Also:** finds near-synonym pairs within each suite.
- **Outputs:** `results/taxonomy_*.csv` and `results/collisions.csv`.

### 10. Tokens, latency, stability, correctness: `scripts/analyze_live.py`

- **What it does:** joins recall with tokens saved, latency, repeat-run variance,
  first-call correctness, and the live-vs-replay check at 2,000 tools.
- **Outputs:** `results/tokens_recall_points.csv`, `latency.csv`, `variance.csv`,
  `end_to_end.csv` and `scale_check.csv`.

### 11. Figures: `scripts/make_figures.py`

```bash
python scripts/make_figures.py calibrated   # → figures/
python scripts/make_figures.py default      # → figures/appendix_default_bm25/
```

- **Output:** each figure as PNG, SVG and PDF, plus its numbers in
  `figures/data/<name>.csv`.
- **Palette:** colourblind-validated, and every series is direct-labelled.

## Which script answers which question

| Question | Script → output | Figure |
|---|---|---|
| Does recall fall as the catalogue grows? | `run_arm_a`, `score_arm_b` → `arm_a_*`, `*_scored.csv.gz` | fig1, fig9 |
| How do the shipped systems compare? | `run_arm_b`, `run_openai`, `score_openai` → `live_comparison.csv.gz` | fig12 |
| What do the token savings cost in recall? | `count_tokens`, `analyze_live` → `tokens_recall_points.csv` | **fig14** |
| What does search cost in latency? | `run_* --sample 100`, `analyze_live` → `latency.csv` | fig15 |
| How do misses happen? | `taxonomy` → `taxonomy_*.csv`, `collisions.csv` | fig16 |
| What happens when the tool doesn't exist? | `run_* --only-miss`, `score_openai` → `live_summary.csv` | fig13, fig7 |
| Does the model's query help? | `score_arm_b` | fig9, fig11 |
| Can the offline replay be trusted? | `calibrate_live`, `analyze_live` → `calibration.csv`, `scale_check.csv` | fig10 |
| Is it stable across runs? | `run_* --rep`, `analyze_live` → `variance.csv` | — |
| Where do *our* prompt tokens go, and what would each architecture save? | `prompt_audit` (offline) → report | [enterprise guide](ENTERPRISE_DECISION_GUIDE.md) |
| Router + specialists vs one agent vs tool search? | `run_router`, `run_openai --condition baseline`, `score_router` → `router_*.csv` | fig17, fig18 |
| Which architecture for *our* priorities? | `scorecard` ← `examples/playbook/metrics_measured.json` + weights | [playbook](DECISION_PLAYBOOK.md) |
| Labelled eval set from production logs | `build_eval_set` (redacts PII) | — |
| Router and guardrail thresholds | `calibrate_thresholds` | fig18 |
| Rate limits needed at our scale | `capacity_plan` | — |

## Checking a number

Every figure's plotted values are in `figures/data/<figure>.csv`. Every live
number traces back to a line in `results/arm_b/*.jsonl` or
`results/openai/*.jsonl`. For example, to recompute live DTR for Claude:

```python
import json
recs = [json.loads(l) for l in open("results/arm_b/base_claude-sonnet-5-5.jsonl")]
# a needed tool is "found" if any search that turn returned it
```

`score_openai.score_claude` is the reference implementation.

## CI check

Test your own catalogue: free, offline, with the calibrated BM25.

```bash
python scripts/ci_check.py --tools examples/ci/tools.json --cases examples/ci/cases.jsonl \
    --k 5 --min-recall 0.75 --grow 500 --json report.json
```

- **`tools.json`:** a list of tool definitions, in Anthropic
  (`name / description / input_schema`), OpenAI (`type: function`, flat or nested)
  or MCP (`inputSchema`) format.
- **`cases.jsonl`:** one labelled request per line, as
  `{"query": "..."}` or `{"queries": ["...", "..."]}`, plus
  `{"expected": ["tool_name"], "id": "..."}`. Use the queries your agent actually
  writes; the user's raw words understate recall.
- **`--grow N`:** pads the catalogue with N BFCL distractors, to preview the curve.
- **Output:** each miss is printed with its rank and what came back instead. The
  exit code is 1 below `--min-recall`.
- **Workflow:** `.github/workflows/tool-recall.yml` runs it on every pull request.

The CI check is a proxy for Anthropic's BM25 search. It does not model OpenAI's
namespace selection, and it cannot detect semantic collisions that share no words.

## Extending the study

- **Another model:** change `MODEL` in `run_arm_b.py` or pass `--model` to
  `run_openai.py`. Then re-run `score_openai.py` and `analyze_live.py`.
- **Another benchmark or catalogue:**
  1. Write a loader that returns `Turn` objects with gold tool IDs and a native
     catalogue.
  2. Add its tools to `Universe`.
  3. Every downstream script works unchanged.
- **Semantic twins (the open threat):** hand-label pairs of requests (a knowledge
  question vs an account action) against tools that collide, and run them through
  steps 3–9.
