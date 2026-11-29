PY ?= .venv/bin/python

.PHONY: all venv data arm-a arm-b score-b calibrate sensitivity figures test
all: data arm-a score-b calibrate sensitivity figures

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
