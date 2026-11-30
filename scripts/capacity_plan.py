"""Capacity planning: requests and tokens per minute you must be provisioned for ($0, offline).

Traffic is converted to average and peak load per model, for each architecture option, and compared with
your rate limits (if given). Defaults: 1M daily active users, 2 sessions/user/day, 4 turns/session,
2.3 model calls per turn (measured in examples/openai_production), a 3x peak-to-average factor, and the
per-call token sizes of the enterprise what-if profile (scripts/prompt_audit.py).

  python scripts/capacity_plan.py
  python scripts/capacity_plan.py --dau 250000 --peak-factor 4 --main-tpm-limit 30000000 --main-rpm-limit 30000
"""
from __future__ import annotations

import argparse
import sys

OPTIONS = {
    # name: (main-model input tokens/call, router calls/turn, router input tokens/call)
    "Single agent (cached or not; same traffic)": (25_700, 0, 0),
    "Single agent + tool search": (21_720, 0, 0),
    "Router (Decisions API) + specialists": (8_700, 1, 7_100),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dau", type=float, default=1_000_000)
    ap.add_argument("--sessions-per-user", type=float, default=2)
    ap.add_argument("--turns-per-session", type=float, default=4)
    ap.add_argument("--calls-per-turn", type=float, default=2.3)
    ap.add_argument("--output-tokens-per-call", type=float, default=100)
    ap.add_argument("--peak-factor", type=float, default=3.0, help="peak-minute load / average-minute load")
    ap.add_argument("--main-rpm-limit", type=float, default=None)
    ap.add_argument("--main-tpm-limit", type=float, default=None)
    ap.add_argument("--router-rpm-limit", type=float, default=None)
    ap.add_argument("--router-tpm-limit", type=float, default=None)
    a = ap.parse_args()

    turns_day = a.dau * a.sessions_per_user * a.turns_per_session
    turns_min = turns_day / 1440
    print(f"{a.dau:,.0f} DAU x {a.sessions_per_user:g} sessions x {a.turns_per_session:g} turns = {turns_day:,.0f} turns/day "
          f"= {turns_min:,.0f} turns/min average, {turns_min * a.peak_factor:,.0f} at peak ({a.peak_factor:g}x)")
    print("Cached tokens still count toward tokens-per-minute limits (OpenAI prompt-caching docs).\n")
    print(f"  {'option':44s} {'model':7s} {'RPM avg':>10} {'RPM peak':>10} {'TPM avg':>14} {'TPM peak':>14}  limit check")
    for name, (main_in, r_calls, r_in) in OPTIONS.items():
        rpm = turns_min * a.calls_per_turn
        tpm = rpm * (main_in + a.output_tokens_per_call)
        check = []
        if a.main_rpm_limit:
            check.append(f"RPM {'OK' if rpm * a.peak_factor <= a.main_rpm_limit else 'OVER'}")
        if a.main_tpm_limit:
            check.append(f"TPM {'OK' if tpm * a.peak_factor <= a.main_tpm_limit else 'OVER'}")
        print(f"  {name:44s} {'main':7s} {rpm:10,.0f} {rpm * a.peak_factor:10,.0f} {tpm:14,.0f} {tpm * a.peak_factor:14,.0f}  {' '.join(check)}")
        if r_calls:
            rrpm = turns_min * r_calls
            rtpm = rrpm * r_in
            check = []
            if a.router_rpm_limit:
                check.append(f"RPM {'OK' if rrpm * a.peak_factor <= a.router_rpm_limit else 'OVER'}")
            if a.router_tpm_limit:
                check.append(f"TPM {'OK' if rtpm * a.peak_factor <= a.router_tpm_limit else 'OVER'}")
            print(f"  {'':44s} {'router':7s} {rrpm:10,.0f} {rrpm * a.peak_factor:10,.0f} {rtpm:14,.0f} {rtpm * a.peak_factor:14,.0f}  {' '.join(check)}")
    print("\nPlan for: peak TPM per model and region, a per-key/project split, retries with backoff, and graceful degradation"
          " (e.g. route to a cheaper model or a queue) when a limit is hit. Ask your account team for limits above the self-serve tiers early.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
