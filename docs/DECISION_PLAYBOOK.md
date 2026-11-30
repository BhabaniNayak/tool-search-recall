# Decision playbook: choosing an agent architecture for production

Back to the [case study](../README.md) · [Enterprise guide](ENTERPRISE_DECISION_GUIDE.md) ·
[Production guide](PRODUCTION_GUIDE.md) · [Results](RESULTS.md)

**For:** teams running an in-house conversational agent in production (one agent,
20+ tools, a long system prompt) who must choose between:
- keeping a single agent;
- adding tool search;
- moving to a router with specialist agents.

**What it gives you:** a measured comparison of all three on the same tasks,
plus six tools to make the same decision on your own traffic. All six are
offline and free.

```mermaid
flowchart LR
    A["1 · Build an eval set<br/>from your logs<br/><i>build_eval_set.py</i>"] --> B["2 · Find where tokens go<br/>and fix caching<br/><i>prompt_audit.py</i>"]
    B --> C["3 · Measure the options<br/>on your eval set<br/><i>ci_check · run_* · score_router</i>"]
    C --> D["4 · Pick thresholds<br/>for routing and guardrails<br/><i>calibrate_thresholds.py</i>"]
    D --> E["5 · Score the options<br/>with your weights<br/><i>scorecard.py</i>"]
    E --> F["6 · Check capacity<br/>and total cost<br/><i>capacity_plan.py · TCO</i>"]
    F --> G["7 · Roll out<br/>shadow → canary → A/B"]
```

---

## 1. The experiment: three architectures on the same 734 turns

Every arm used the same BFCL multi-turn turns and the same context ("earlier
requests" plus the current request). It also used the same system instruction
and tool text, and the same main model, `gpt-6.2-sol` (reasoning effort
`medium`). Only the model's **first response** per turn is recorded; no tool is
executed. All calls were live, on 2026-11-29.

| # | Architecture | What one turn does | Script and output | Cost |
|---|---|---|---|---|
| 1 | **One agent, all tools loaded** | One Responses call. The task's ~28 tools are sent up front; no search | `run_openai.py --condition baseline` → `results/openai/base_baseline_gpt-6.2-sol.jsonl` | $3.46 + $0.53 (list) |
| 2 | **One agent + tool search** | One Responses call. Tools grouped into namespaces (one per BFCL suite) and deferred; hosted `tool_search`. Variants: the task's 2–4 namespaces (2a) or all 11 (2b) | `run_openai.py --condition ns_native / ns_all` → `results/openai/base_ns_*` | $2.74 / $3.40 |
| 3 | **Router + specialists** | **(a)** One Decisions API call (`gpt-6-luna`) with the same context: a `choice` over 11 agents (descriptions = 2b's namespace descriptions, plus "other") and 5 guardrail `predicate` checks. **(b)** One Responses call to the chosen specialist with **only its suite's tools**, loaded up front. "other" → no specialist | `run_router.py` → `results/router/base_router_gpt-6.2-sol.jsonl` | $2.70 |
| H | **Hybrid** (simulated) | If the router's top probability ≥ t, the specialist answers; otherwise the general all-tools agent (arm 1) answers the same turn | `score_router.py` → `results/router_hybrid.csv` | $0: recombines measured turns |

**Also run:**
- **Withheld-tool turns:** 200 BFCL turns whose needed tool is missing, for arms 2a
  and 3 (`--only-miss`).
- **Latency sample:** a fixed 100-turn sample with latency logged on every call.

**Scoring:** `score_router.py`, on the 708 turns that have an intent tool, all
common to every arm.
- **Needed tool available:** arm 1 always; arm 2 if search loaded it; arm 3 if the
  router chose the agent that owns it.
- **First call correct:** the model's first call is one of the turn's needed tools.
- **Cost:** each call's own cached tokens, at list prices.

**Reproduce:**

```bash
python scripts/run_openai.py --condition baseline      # arm 1
python scripts/run_openai.py --condition ns_native     # arm 2a   (ns_all for 2b)
python scripts/run_router.py                           # arm 3
python scripts/run_router.py --split miss_func --only-miss
python scripts/score_router.py                         # comparison, latency, hybrid, scorecard inputs
python scripts/calibrate_thresholds.py --router results/router/base_router_gpt-6.2-sol.jsonl
```

## 2. Results

| Same 708 turns, live | Needed tool available | First call correct | Cross-domain turns: first call | Cost/turn (BFCL) | p50 / p90 latency |
|---|---|---|---|---|---|
| 1. One agent, all tools | 100% | 45.5% | 70.6% | $0.0014 | **1.19s** / 1.86s |
| 2a. Tool search (task's namespaces) | 95.4% | **47.5%** | 58.8% | $0.0037 | 2.37s / 3.72s |
| 2b. Tool search (all 11 namespaces) | 94.2% | 46.5% | 70.6% | $0.0046 | — |
| 3. Router + specialists | 87.5% | 40.3% | 52.9% | **$0.0011** | 1.59s / 2.19s |
| **H. Hybrid, threshold 0.9** | **98.3%** | 44.5% | — | $0.0012 | 1.58s / 2.24s |

![Router vs alternatives](../figures/fig17_router_vs_alternatives.png)

What the numbers say:
- **The router is fast and cheap but misroutes.**
  - The Decisions call took **0.20s** at the median (0.37s p90); OpenAI's "about
    10× faster" claim holds up in practice.
  - It chose the right agent on **88.7%** of turns, and the correct agent was in
    its top 2 on only 90.4%. Misroutes are usually confident ones, not near-ties.
  - Cross-domain turns are where it suffers most: 52% of needed tools available,
    against 75–82% for tool search. That is expected, since one specialist owns one
    suite.
- **Its confidence is informative** ([fig 18](../figures/fig18_router_threshold.png)).
  Above 0.9 it routes 75% of turns with 97.8% accuracy.
- **So the practical design is the hybrid.** Confident turns go to specialists, the
  rest to a general agent. It keeps 98% tool availability and is within 1 point of
  the single agent on first-call correctness, at lower cost.
- **On BFCL's small prompt, tool search is the most expensive option.** Its prefix
  falls below OpenAI's 1,024-token caching minimum (0% cached). That is a property
  of prompt size, so check yours with `prompt_audit.py`.
- **When the needed tool is missing:** the router sent 6% of those turns to "other",
  and the specialists stopped and told the user on 21.5%, against 16% with tool
  search. A narrower toolset makes "I can't do that" slightly more likely.
- **Guardrail checks** (5 predicates) were scored in the same router call at no
  extra latency. BFCL has no unsafe requests, so their accuracy is **not measured**
  here. Calibrate them on your own labelled data (section 5).

### At your scale: 1M daily users × 2 sessions × 4 turns

This combines the enterprise profile (24.5k-token prompt, 25 tools, 5 domains,
caching on, ~100 output tokens per call) with the measured routing share. It is a
model, not a measurement.

| Option | $/day | $/month | Notes |
|---|---|---|---|
| Single agent, caching working | $124.8k | $3.74M | best accuracy and latency on BFCL |
| Single agent + tool search | $128.2k | $3.85M | no cost win at 25 tools once cached |
| Router + specialists | $69.5k | $2.08M | about 11% of turns misrouted |
| **Hybrid (router ≥ 0.9, else general agent)** | **~$84k** | **~$2.53M** | **≈ −32% vs single agent, ~1 point accuracy cost** |

## 3. Playbook tool 1: decision scorecard

`scripts/scorecard.py` ranks the options on measured criteria with your weights. It
also rules out any option that fails a minimum you set, for example "needed tool
available ≥ 95%".

```bash
python scripts/scorecard.py --metrics examples/playbook/metrics_measured.json \
  --weights examples/playbook/weights_balanced.json examples/playbook/weights_cost_first.json \
            examples/playbook/weights_latency_first.json examples/playbook/weights_regulated.json
```

| Viewpoint (weights file) | Winner | Runner-up | Ruled out |
|---|---|---|---|
| Balanced | **Hybrid** (0.65) | Single agent (0.64) | router alone (tool availability < 95%) |
| Cost first | **Hybrid** (0.67) | Single agent (0.52) | router alone (first call < 43%) |
| Latency first | **Single agent** (0.85) | Hybrid (0.72) | router alone |
| Regulated (isolation and ownership) | **Hybrid** (0.65) | — | router alone |

Full output: [`examples/playbook/scorecard_output.txt`](../examples/playbook/scorecard_output.txt).
Scores for ownership, isolation and operational simplicity are **team judgements,
marked as illustrative**. Replace them with your own and write down why.
`metrics_measured.json` is regenerated by `score_router.py`.

## 4. Playbook tool 2: build an eval set from production logs

You cannot choose between architectures without a labelled set of *your* requests.

```bash
python scripts/build_eval_set.py --logs prod_turns.jsonl --out eval/ --per-label 40
python scripts/build_eval_set.py --sample-size --accuracy 0.9 --margin 0.025 --confidence 0.95
```

- **Redacts PII before writing anything:** emails, phone numbers, Luhn-valid card
  numbers, IBANs, SSNs and long ID numbers.
- **Cleans and balances:** drops duplicates, and samples evenly across tools or
  agents so rare ones are represented.
- **Writes:**
  - `cases.jsonl` for `ci_check.py`;
  - `router_cases.jsonl` for router evaluation;
  - `labelling.csv` for humans to confirm labels.
- **Weak vs strong labels.** What production *called* is a weak label: it is biased
  toward today's behaviour. Confirm a sample, and prefer turns whose outcome was
  "resolved".

How many labelled cases you need (from `--sample-size`):

| Accuracy near | ± margin | 90% confidence | 95% confidence |
|---|---|---|---|
| 90% | 5 pts | 98 | 139 |
| 90% | 2.5 pts | 390 | 554 |
| 95% | 2.5 pts | 206 | 292 |

Comparing two architectures **on the same cases** (paired) needs fewer.

## 5. Playbook tool 3: calibrate routing and guardrail thresholds

`scripts/calibrate_thresholds.py` turns probabilities into a policy, as the Decisions
API docs recommend ("use labeled examples … choose thresholds based on the cost of
false positives and false negatives").

**Router** (`--router`): measured on our run.

| Threshold | Turns routed | Accuracy among routed |
|---|---|---|
| none | 100% | 88.1% |
| 0.8 | 83% | 95.1% |
| **0.9** | **75%** | **97.8%** |
| 0.95 | 67% | 99.0% |

**Policy:**
- Top probability ≥ threshold: route to the specialist.
- Otherwise, send to the general agent, or ask a clarifying question.
- Use hysteresis on follow-up turns: stay with the current agent unless another
  wins by a margin.

**Guardrails** (`--predicates`, one `{"name", "probability", "label"}` line per
labelled message). For each check it reports precision and recall by threshold,
and suggests two cut-offs:
- a **block/escalate** threshold that meets the target precision;
- a **flag-for-review** threshold that meets the target recall.

Gather 100–300 labelled positives per check from red-team and real traffic. BFCL has
none, so this repo cannot calibrate them for you.

## 6. Playbook tool 4: rollout plan

```mermaid
flowchart LR
    S["Shadow (1–2 weeks)<br/>new path runs silently;<br/>compare decisions offline"] --> C["Canary (1–5%)<br/>real answers from the new path;<br/>tight rollback triggers"]
    C --> AB["A/B (10–50%)<br/>until differences are<br/>statistically clear"]
    AB --> F["Full rollout<br/>old path kept<br/>as instant fallback"]
    C -. "trigger fired" .-> R["Roll back<br/>(feature flag)"]
    AB -. "trigger fired" .-> R
```

| Stage | Watch | Roll back if |
|---|---|---|
| Shadow | router agreement with today's tool choice; would-be misroute rate; guardrail flag rate; added latency | misroutes > your eval-set rate + 2 points |
| Canary | task success / resolution rate; "user corrected the assistant" rate; fallback-to-general rate; p90 latency; cost per session; guardrail incidents | resolution drops > 1 point; p90 latency > budget; any severe guardrail miss |
| A/B | the same, with confidence intervals; hand-off and cross-domain failure rate | the treatment is worse on resolution with confidence |
| Full | weekly drift: router confidence distribution, fallback share, DTR proxy (turns ending in "I can't…"), cache-hit rate | sustained drift beyond baseline bands → re-calibrate thresholds |

**Operational rules:**
- **Kill switch:** one feature flag routes everything back to the single agent.
- **Versioning:** version the system prompt, tool set, router choices and thresholds
  together, and log the version on every turn.
- **Re-baselining:** re-run the eval set whenever a model, prompt, tool description
  or vendor feature changes. Vendors change behaviour without notice.

## 7. Playbook tool 5: capacity planning

`scripts/capacity_plan.py` converts traffic into the rate limits you must hold.
Defaults: 1M daily users, 2.3 calls per turn, 3× peak.

| Option | Main model, peak requests/min | Main model, peak tokens/min | Router, peak tokens/min |
|---|---|---|---|
| Single agent (25.7k tokens per call) | 38,333 | **~989M** | — |
| Single agent + tool search | 38,333 | ~836M | — |
| Router + specialists | 38,333 | **~337M** | ~118M (on `gpt-6-luna`) |

- **Cached tokens still count toward tokens-per-minute limits.** At 1M daily users
  with a 25k-token prompt, the main model needs on the order of **1B tokens a
  minute at peak**. Rate limits, not price, may force the decision.
- **Spreading the load helps.** Smaller specialist prompts, plus routing to a
  separate model family, divide traffic across rate-limit pools.
- **Plan for limits early:** limit increases, per-region and per-project splits, and
  backoff with graceful degradation (a cheaper model or a queue).

## 8. Playbook tool 6: total cost of ownership

Tokens are only part of the cost. Score these with your team, as the scorecard's
1–5 criteria:

| | Single agent | + Tool search | Router + specialists | Hybrid |
|---|---|---|---|---|
| Token cost (1M daily users, modelled) | $3.74M/mo | $3.85M/mo | $2.08M/mo | ~$2.53M/mo |
| Build effort | none (exists) | low: group tools, move disambiguation text into descriptions | high: N prompts, router, hand-offs, shared state | high, plus the fallback path |
| Run effort | one prompt, one eval | + monitor search misses | N prompts × N evals, router calibration, more incidents to triage | the router's plus the general agent's |
| Team ownership | one prompt, many owners: conflicts | namespaces give some seams | **each team owns an agent** | mostly |
| Tool isolation / blast radius | none | none | **strong** | strong for routed turns |
| Model flexibility | one model | one model | **per-domain model choice** | per domain |
| Vendor lock-in | low (plain tool calling) | medium (vendor tool search) | medium (Decisions API is OpenAI-only) | medium |
| Compliance | standard | standard | Decisions supports **zero data retention, HIPAA and data residency** for eligible customers (per its docs) | same |
| Change risk | prompt edits affect everything | + search behaviour can shift | per-agent changes are contained; router changes affect all | contained |

**Re-run policy:**
- Every number in this playbook is a dated snapshot (2026-11-29).
- Re-run on any model, tool or vendor-feature change, and at least every 6 months.
- Commit each re-run as a new snapshot.
- Re-running everything live costs about $35 at list prices.

## What this playbook cannot tell you

- **Accuracy on your traffic.** BFCL has clean tools and few semantic look-alikes;
  measure on your eval set.
- **Guardrail accuracy.** Measure it on your labelled red-team data.
- **Multi-turn hand-off quality in a real specialist system.** This experiment
  routes each turn independently and executes no tools.
- **Long-term operational cost.** The TCO table is a structure for your estimates,
  not data.
