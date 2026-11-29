PY ?= python3

.PHONY: all data arm-a sensitivity figures test clean
all: data arm-a sensitivity figures

data:            ## fetch BFCL files pinned to one gorilla commit, verify checksums
	./scripts/fetch_data.sh

arm-a:           ## Arm A: raw-utterance BM25 (~3 min on a laptop, no API)
	$(PY) scripts/run_arm_a.py --config main
	$(PY) scripts/run_arm_a.py --config strip_prefix

sensitivity:     ## sweep the undocumented BM25 knobs (~2 min)
	$(PY) scripts/sensitivity.py

figures:         ## PNG + SVG + PDF + CSV table per figure
	$(PY) scripts/make_figures.py

test:
	$(PY) -m pytest -q tests
