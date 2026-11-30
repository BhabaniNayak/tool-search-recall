"""Build a labelled evaluation set from production logs ($0, offline).

Input: JSONL, one user turn per line. Field names are configurable; defaults:
  {"session_id": "...", "turn": 3, "user_message": "...", "history": ["earlier user messages", ...],
   "tool_calls": ["get_booking", ...],      # what the production agent called (a weak label)
   "expected_tools": ["get_booking"],        # optional human label (strong label; wins over tool_calls)
   "expected_agent": "bookings",             # optional, for router evaluation
   "outcome": "resolved" | "escalated" | "user_corrected" | ...}   # optional

What it does
  1. Redacts PII before anything is written: emails, phone numbers, payment card numbers (Luhn-checked),
     IBANs, US SSNs, long ID-like digit runs; replaces them with typed placeholders.
  2. Drops empty/duplicate messages (normalised text), keeps one per near-identical message.
  3. Stratified sample: up to --per-label cases per expected tool (or agent), so rare tools are represented.
  4. Writes
       cases.jsonl        for scripts/ci_check.py   {"id", "queries":[...], "expected":[...]}
       router_cases.jsonl for router evaluation      {"id", "input", "expected_agent"}     (if agent labels exist)
       labelling.csv      for human review: confirm / fix the weak labels before trusting the set
  5. Prints how many cases you need for a given precision (sample-size calculator).

Weak labels (what production called) are biased towards what the current system already does. Have humans
confirm them, at least for a sample, and prefer turns whose outcome shows the user was satisfied.

  python scripts/build_eval_set.py --logs logs.jsonl --out eval/ --per-label 40
  python scripts/build_eval_set.py --sample-size --accuracy 0.9 --margin 0.025 --confidence 0.95
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}(?!\d)")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
LONG_ID = re.compile(r"(?<!\d)\d{9,}(?!\d)")


def luhn_ok(digits: str) -> bool:
    s, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        s += n
        alt = not alt
    return s % 10 == 0


def redact(text: str) -> tuple[str, dict]:
    counts: dict[str, int] = defaultdict(int)

    def sub(pattern, label, check=None):
        nonlocal text

        def repl(m):
            if check and not check(m.group(0)):
                return m.group(0)
            counts[label] += 1
            return f"[{label}]"
        text = pattern.sub(repl, text)
    sub(EMAIL, "EMAIL")
    sub(IBAN, "IBAN")
    sub(CARD, "CARD", lambda s: luhn_ok(re.sub(r"\D", "", s)))
    sub(SSN, "SSN")
    sub(LONG_ID, "ID_NUMBER")
    sub(PHONE, "PHONE", lambda s: len(re.sub(r"\D", "", s)) >= 8)
    return text, dict(counts)


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def sample_size(accuracy: float, margin: float, confidence: float) -> int:
    z = {0.80: 1.282, 0.90: 1.645, 0.95: 1.960, 0.99: 2.576}.get(confidence, 1.960)
    return math.ceil(z * z * accuracy * (1 - accuracy) / (margin * margin))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--per-label", type=int, default=40, help="max cases per expected tool/agent (stratified)")
    ap.add_argument("--max-history", type=int, default=3, help="earlier user messages to keep as context")
    ap.add_argument("--only-outcomes", default="", help="comma list of outcomes to keep, e.g. resolved")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-size", action="store_true", help="just print the sample-size table")
    ap.add_argument("--accuracy", type=float, default=0.9)
    ap.add_argument("--margin", type=float, default=0.025)
    ap.add_argument("--confidence", type=float, default=0.95)
    a = ap.parse_args()

    if a.sample_size or not a.logs:
        print("Labelled cases needed to measure an accuracy near p within ± margin:")
        print(f"  {'p':>5} {'±margin':>8} {'90% conf':>9} {'95% conf':>9}")
        for p in (0.8, 0.9, 0.95):
            for m in (0.05, 0.03, 0.025, 0.02):
                print(f"  {p:5.2f} {m:8.3f} {sample_size(p, m, 0.90):9d} {sample_size(p, m, 0.95):9d}")
        print(f"\nRequested: p={a.accuracy}, ±{a.margin}, {a.confidence:.0%} -> {sample_size(a.accuracy, a.margin, a.confidence)} cases."
              " Comparing two systems on the same cases (paired) needs fewer than comparing on different cases.")
        if not a.logs:
            return 0

    keep_outcomes = {o for o in a.only_outcomes.split(",") if o}
    rows, seen, redactions = [], set(), defaultdict(int)
    for line in Path(a.logs).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if keep_outcomes and r.get("outcome") not in keep_outcomes:
            continue
        msg, c = redact(str(r.get("user_message", "")))
        for k, v in c.items():
            redactions[k] += v
        if not msg.strip() or norm(msg) in seen:
            continue
        seen.add(norm(msg))
        hist = []
        for h in (r.get("history") or [])[-a.max_history:]:
            h2, c2 = redact(str(h))
            hist.append(h2)
            for k, v in c2.items():
                redactions[k] += v
        expected = r.get("expected_tools") or r.get("tool_calls") or []
        rows.append(dict(id=f"{r.get('session_id', 's')}:{r.get('turn', len(rows))}", message=msg, history=hist,
                         expected=expected, strong=bool(r.get("expected_tools")), agent=r.get("expected_agent"),
                         outcome=r.get("outcome")))

    rng = random.Random(a.seed)
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["agent"] or (r["expected"][0] if r["expected"] else "(no tool)")].append(r)
    picked = []
    for label, rs in sorted(by_label.items()):
        rng.shuffle(rs)
        picked += rs[: a.per_label]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cases.jsonl").open("w") as f:
        for r in picked:
            if r["expected"]:
                q = r["message"] if not r["history"] else "Earlier: " + " | ".join(r["history"]) + "\nNow: " + r["message"]
                f.write(json.dumps(dict(id=r["id"], queries=[q], expected=r["expected"])) + "\n")
    if any(r["agent"] for r in picked):
        with (out / "router_cases.jsonl").open("w") as f:
            for r in picked:
                if r["agent"]:
                    f.write(json.dumps(dict(id=r["id"], input=r["message"], history=r["history"], expected_agent=r["agent"])) + "\n")
    with (out / "labelling.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "message (redacted)", "history (redacted)", "label_source", "expected_tools", "expected_agent",
                    "outcome", "confirm_or_fix_tools", "confirm_or_fix_agent"])
        for r in picked:
            w.writerow([r["id"], r["message"], " | ".join(r["history"]), "human" if r["strong"] else "production (weak)",
                        ";".join(r["expected"]), r["agent"] or "", r["outcome"] or "", "", ""])
    print(f"read {len(rows)} unique turns; wrote {len(picked)} cases across {len(by_label)} labels to {out}/")
    print(f"redacted: {dict(redactions) or 'nothing'}")
    weak = sum(not r["strong"] for r in picked)
    if weak:
        print(f"note: {weak} of {len(picked)} cases carry weak labels (what production called). Review labelling.csv before trusting results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
