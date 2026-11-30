PY ?= .venv/bin/python

.PHONY: all venv data arm-a arm-b score-b calibrate sensitivity figures test
all: data arm-a score-b calibrate sensitivity score-live analyze figures

venv:            ## create .venv with pinned deps
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

data:            ## fetch BFCL files pinned to one gorilla commit, verify checksums
	./scripts/fetch_data.sh

arm-a:           ## Arm A: raw-utterance BM25 under both configs (~8 min, no API)
	for b in calibrated default; do \
	  $(PY) scripts/run_arm_a.py --config main --bm25 $$b; \
	  $(PY) scripts/run_arm_a.py --config strip_prefix --bm25 $$b; done

arm-b:           ## Arm B live API calls (~$6.50; needs ANTHROPIC_API_KEY in .env). Optional: raw responses are committed.
	set -a && . ./.env && set +a && $(PY) scripts/run_arm_b.py --workers 6

score-b:         ## replay Arm B queries offline at every catalogue size
	for b in calibrated default; do $(PY) scripts/score_arm_b.py results/arm_b/base_claude-sonnet-5-5.jsonl $$b; done

calibrate:       ## offline-vs-live agreement grid
	$(PY) scripts/calibrate_live.py results/arm_b/base_claude-sonnet-5-5.jsonl

sensitivity:     ## k1/b/tokeniser sweep (default config)
	$(PY) scripts/sensitivity.py

figures:         ## PNG + SVG + PDF + CSV table per figure
	$(PY) scripts/make_figures.py calibrated
	$(PY) scripts/make_figures.py default

test:
	$(PY) -m pytest -q tests

openai:          ## OpenAI hosted tool_search arm, 3 conditions + miss turns (~$13; needs OPENAI_API_KEY in .env). Optional: raw responses are committed.
	set -a && . ./.env && set +a && for c in ns_native ns_all bare; do $(PY) scripts/run_openai.py --condition $$c --workers 8; done
	set -a && . ./.env && set +a && for c in ns_native bare; do $(PY) scripts/run_openai.py --split miss_func --only-miss --condition $$c --workers 8; done

arm-b-miss:      ## Claude live miss-turn run (~$3.20)
	set -a && . ./.env && set +a && $(PY) scripts/run_arm_b.py --split miss_func --only-miss --workers 6

score-live:      ## score all live runs on the same footing (what each search actually loaded)
	$(PY) scripts/score_openai.py

live-sample:     ## fixed 100-turn sample: repeats, no-search baselines, 2,000 tools, latency (~$5.60)
	set -a && . ./.env && set +a && for r in 1 2; do $(PY) scripts/run_arm_b.py --sample 100 --rep $$r --workers 3; done
	set -a && . ./.env && set +a && $(PY) scripts/run_arm_b.py --sample 100 --mode baseline --rep 1 --workers 3
	set -a && . ./.env && set +a && $(PY) scripts/run_arm_b.py --sample 100 --size 2000 --rep 1 --workers 3
	set -a && . ./.env && set +a && for r in 1 2; do $(PY) scripts/run_openai.py --condition ns_native --sample 100 --rep $$r --workers 3; done
	set -a && . ./.env && set +a && $(PY) scripts/run_openai.py --condition bare --sample 100 --rep 1 --workers 3
	set -a && . ./.env && set +a && $(PY) scripts/run_openai.py --condition baseline --sample 100 --rep 1 --workers 3

count:           ## no-search token baselines via the vendors' free counting endpoints (rate-limited)
	set -a && . ./.env && set +a && $(PY) scripts/count_tokens.py

analyze:         ## failure taxonomy + tokens/latency/variance/end-to-end
	$(PY) scripts/taxonomy.py
	$(PY) scripts/analyze_live.py

ci-example:      ## run the CI check on the bundled example
	$(PY) scripts/ci_check.py --tools examples/ci/tools.json --cases examples/ci/cases.jsonl --k 5 --min-recall 0.75 --grow 500

audit-example:   ## prompt audit on the example agent and a 20k-token what-if ($0, offline)
	$(PY) scripts/prompt_audit.py --prompt examples/prompt_audit/stayfinder_prompt.md --tools examples/prompt_audit/stayfinder_tools.json
	$(PY) scripts/prompt_audit.py --what-if "core=1500,guardrails=1200,disambiguation=10000,domain=4500,reference=1500,dynamic=300,tools=25x220,domains=5"

router:          ## live: router (Decisions API) + specialists on 734 turns + 200 withheld-tool turns (~$3.40)
	set -a && . ./.env && set +a && $(PY) scripts/run_router.py --workers 4
	set -a && . ./.env && set +a && $(PY) scripts/run_router.py --split miss_func --only-miss --workers 4

playbook:        ## offline: compare arms, hybrid, thresholds, scorecard, capacity ($0)
	$(PY) scripts/score_router.py
	$(PY) scripts/calibrate_thresholds.py --router results/router/base_router_gpt-6.2-sol.jsonl --json results/router_thresholds.json
	$(PY) scripts/scorecard.py --metrics examples/playbook/metrics_measured.json --weights examples/playbook/weights_*.json
	$(PY) scripts/capacity_plan.py
