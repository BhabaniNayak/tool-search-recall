"""Decision scorecard: rank architecture options by weighted criteria ($0, offline).

  python scripts/scorecard.py --metrics examples/playbook/metrics_measured.json --weights examples/playbook/weights_balanced.json

metrics.json  {"criteria": {"<criterion>": {"better": "higher"|"lower", "unit": "...", "source": "..."}},
               "options":  {"<option>": {"<criterion>": value, ...}, ...}}
weights.json  {"<criterion>": weight, ...}            (any scale; normalised to sum to 1)
              optional "_minimums": {"<criterion>": value}  -> an option failing a minimum is ruled out (a gate,
              e.g. end-to-end accuracy must not drop below today's)

Each criterion is min-max normalised across options to 0..1 (1 = best), multiplied by its weight and summed.
Qualitative criteria (ownership, isolation, compliance) are scored 1-5 by the team; write down why.
The ranking is only as good as the inputs: measure them on your own traffic (docs/DECISION_PLAYBOOK.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--weights", required=True, nargs="+", help="one or more weight files (compare viewpoints)")
    a = ap.parse_args()
    m = json.loads(Path(a.metrics).read_text())
    crit, opts = m["criteria"], m["options"]
    names = list(opts)
    norm = {}
    for c, spec in crit.items():
        vals = [opts[o].get(c) for o in names]
        present = [v for v in vals if v is not None]
        lo, hi = min(present), max(present)
        for o, v in zip(names, vals):
            if v is None:
                s = 0.0
            elif hi == lo:
                s = 1.0
            else:
                s = (v - lo) / (hi - lo)
                s = s if spec["better"] == "higher" else 1 - s
            norm[(o, c)] = s

    print("Measured inputs")
    print("  " + f"{'criterion':28s}" + "".join(f"{o[:22]:>24s}" for o in names))
    for c, spec in crit.items():
        cells = "".join(f"{(str(opts[o].get(c)) if opts[o].get(c) is not None else '—'):>24s}" for o in names)
        print(f"  {c[:28]:28s}{cells}   ({spec['better']} is better; {spec.get('unit', '')})")

    for wf in a.weights:
        w = json.loads(Path(wf).read_text())
        mins = w.pop("_minimums", {})
        total = sum(v for k, v in w.items() if k in crit) or 1
        scores = {}
        for o in names:
            ruled_out = [c for c, mv in mins.items() if opts[o].get(c) is not None and
                         ((crit[c]["better"] == "higher" and opts[o][c] < mv) or (crit[c]["better"] == "lower" and opts[o][c] > mv))]
            scores[o] = (sum(norm[(o, c)] * v / total for c, v in w.items() if c in crit), ruled_out)
        print(f"\nWeights: {Path(wf).stem}  " + ", ".join(f"{c}={v}" for c, v in w.items()))
        for o, (s, out) in sorted(scores.items(), key=lambda kv: -kv[1][0]):
            print(f"  {s:5.2f}  {o}" + (f"   RULED OUT (fails minimum: {', '.join(out)})" if out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
