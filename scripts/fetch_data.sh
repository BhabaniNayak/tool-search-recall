#!/usr/bin/env bash
# Fetch the exact BFCL files used in this study, pinned to one gorilla commit,
# and verify them against data/SHA256SUMS.
set -euo pipefail
SHA=6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
BASE="https://raw.githubusercontent.com/ShishirPatil/gorilla/$SHA/berkeley-function-call-leaderboard/bfcl_eval/data"
cd "$(dirname "$0")/../data/raw"
mkdir -p possible_answer multi_turn_func_doc

QUESTION=(multi_turn_base multi_turn_long_context multi_turn_miss_func
  live_multiple live_simple live_parallel live_parallel_multiple live_irrelevance live_relevance
  simple_python simple_java simple_javascript multiple parallel parallel_multiple irrelevance)
for f in "${QUESTION[@]}"; do curl -sfL -o "BFCL_v4_$f.json" "$BASE/BFCL_v4_$f.json"; done
for f in multi_turn_base multi_turn_long_context multi_turn_miss_func; do
  curl -sfL -o "possible_answer/BFCL_v4_$f.json" "$BASE/possible_answer/BFCL_v4_$f.json"; done
for f in gorilla_file_system math_api message_api posting_api ticket_api trading_bot travel_booking \
         vehicle_control memory_kv memory_rec_sum memory_vector web_search; do
  curl -sfL -o "multi_turn_func_doc/$f.json" "$BASE/multi_turn_func_doc/$f.json"; done

if [[ -f ../SHA256SUMS ]]; then
  shasum -a 256 -c ../SHA256SUMS --quiet && echo "checksums OK"
else
  find . -name '*.json' | sort | xargs shasum -a 256 > ../SHA256SUMS && echo "wrote data/SHA256SUMS"
fi
