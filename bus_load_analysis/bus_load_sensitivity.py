#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bus_load_sensitivity.py

Model3 CAN simulation project -- Simulink Direction 1, Part B: sensitivity
analysis. Answers "how does total bus load change if we add N new
messages at period T", as a general parameter sweep (the "general
solution"), NOT by picking a few hand-chosen hypothetical scenarios
first (per project discussion: scenario-first would bake in arbitrary,
hard-to-defend choices -- e.g. "why 3 new messages, why 100ms period" --
before any data justified those specific numbers; sweeping the full
parameter grid first, then reading off specific scenarios as needed for
a report narrative, avoids that).

Baseline: this project's own 8 core messages' real bus load, taken
DIRECTLY from bus_load_core_messages.py's output (not recomputed here --
single source of truth for that number). New hypothetical messages are
assumed worst-case 8-byte (DLC=8, the maximum for classic CAN) so this
sensitivity analysis reports a conservative (not optimistic) picture --
if you assumed smaller messages, load would be lower than shown here.

Sweep grid:
    n_new_messages: 1 to 20 (integer)
    period_ms: [10, 20, 50, 100, 200, 500, 1000, 2000]
      (chosen to bracket AND align with this project's own real message
      periods -- 10ms matches ID108DIR_torque, 100/200ms match several
      core messages, 1000ms matches ID312BMSthermal -- plus one faster
      (10ms already covered) and one slower (2000ms) bound beyond the
      project's existing range)

Usage:
    python bus_load_sensitivity.py --core-load-csv output/bus_load_out/core_messages_bus_load.csv --outdir output/bus_load_out
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

CAN_STANDARD_FRAME_OVERHEAD_BITS = 47
BUS_BITRATE_BPS = 500_000
BIT_STUFFING_UPPER_BOUND_MARGIN = 0.20
NEW_MESSAGE_DLC_BYTES = 8  # worst-case assumption, see module docstring

N_NEW_MESSAGES_RANGE = range(1, 21)  # 1..20 inclusive
PERIOD_GRID_MS = [10, 20, 50, 100, 200, 500, 1000, 2000]

# Common industry rule-of-thumb safety thresholds for CAN bus load --
# reported as reference lines on the sensitivity output, NOT as a
# definitive pass/fail (different organizations/standards use different
# numbers; both are shown so the reader can judge against whichever
# convention is relevant to them).
SAFETY_THRESHOLD_CONSERVATIVE_PCT = 30.0  # commonly cited conservative design target
SAFETY_THRESHOLD_TYPICAL_PCT = 50.0        # commonly cited typical/looser target


def load_baseline(core_load_csv: str) -> tuple[float, float]:
    """Reads the ALREADY-COMPUTED core-8-message baseline load from
    bus_load_core_messages.py's own output CSV, rather than
    recalculating it here -- single source of truth, avoids the two
    scripts' numbers ever silently drifting apart if one is edited and
    the other isn't."""
    df = pd.read_csv(core_load_csv)
    baseline_lower_pct = df["load_fraction_lower_pct"].sum()
    baseline_upper_pct = df["load_fraction_upper_pct"].sum()
    return baseline_lower_pct, baseline_upper_pct


def new_message_load_pct(period_ms: int) -> tuple[float, float]:
    """Load contribution of ONE new hypothetical 8-byte message at the
    given period, both bit-stuffing bounds. Same formula as
    bus_load_core_messages.py, kept in sync manually (small enough
    formula that duplicating it here is clearer than importing across
    scripts for this one-liner)."""
    data_bits = NEW_MESSAGE_DLC_BYTES * 8
    total_bits_lower = CAN_STANDARD_FRAME_OVERHEAD_BITS + data_bits
    total_bits_upper = total_bits_lower * (1 + BIT_STUFFING_UPPER_BOUND_MARGIN)
    period_s = period_ms / 1000.0
    load_lower = (total_bits_lower / period_s) / BUS_BITRATE_BPS * 100
    load_upper = (total_bits_upper / period_s) / BUS_BITRATE_BPS * 100
    return load_lower, load_upper


def sweep(baseline_lower_pct: float, baseline_upper_pct: float) -> pd.DataFrame:
    rows = []
    for period_ms in PERIOD_GRID_MS:
        per_msg_lower, per_msg_upper = new_message_load_pct(period_ms)
        for n_new in N_NEW_MESSAGES_RANGE:
            added_lower = per_msg_lower * n_new
            added_upper = per_msg_upper * n_new
            total_lower = baseline_lower_pct + added_lower
            total_upper = baseline_upper_pct + added_upper
            rows.append({
                "n_new_messages": n_new,
                "new_message_period_ms": period_ms,
                "added_load_lower_pct": added_lower,
                "added_load_upper_pct": added_upper,
                "total_load_lower_pct": total_lower,
                "total_load_upper_pct": total_upper,
                "exceeds_30pct_conservative": total_upper > SAFETY_THRESHOLD_CONSERVATIVE_PCT,
                "exceeds_50pct_typical": total_upper > SAFETY_THRESHOLD_TYPICAL_PCT,
            })
    return pd.DataFrame(rows)


def find_critical_points(df: pd.DataFrame) -> pd.DataFrame:
    """For each period in the grid, find the SMALLEST n_new_messages at
    which the upper-bound total load first crosses each safety
    threshold -- the "critical point" a reader most wants to know (not
    the full grid, a condensed summary of it)."""
    rows = []
    for period_ms, group in df.groupby("new_message_period_ms"):
        group = group.sort_values("n_new_messages")

        over_30 = group[group["exceeds_30pct_conservative"]]
        crit_30 = int(over_30["n_new_messages"].iloc[0]) if len(over_30) > 0 else None

        over_50 = group[group["exceeds_50pct_typical"]]
        crit_50 = int(over_50["n_new_messages"].iloc[0]) if len(over_50) > 0 else None

        rows.append({
            "new_message_period_ms": period_ms,
            "critical_n_for_30pct": crit_30 if crit_30 is not None else "not reached within 1-20 range",
            "critical_n_for_50pct": crit_50 if crit_50 is not None else "not reached within 1-20 range",
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-load-csv", required=True,
                         help="Path to core_messages_bus_load.csv (bus_load_core_messages.py's output)")
    parser.add_argument("--outdir", default="bus_load_out")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    baseline_lower, baseline_upper = load_baseline(args.core_load_csv)
    print(f"[bus_load_sensitivity] baseline (from {args.core_load_csv}): "
          f"{baseline_lower:.3f}% (lower) / {baseline_upper:.3f}% (upper)")

    df = sweep(baseline_lower, baseline_upper)
    out_csv = outdir / "sensitivity_full_grid.csv"
    df.to_csv(out_csv, index=False)
    print(f"[bus_load_sensitivity] wrote full sweep grid ({len(df)} rows): {out_csv}")

    critical = find_critical_points(df)
    critical_csv = outdir / "sensitivity_critical_points.csv"
    critical.to_csv(critical_csv, index=False)

    print(f"\n[bus_load_sensitivity] Critical points (smallest n_new_messages at which "
          f"upper-bound total load first exceeds each threshold, per new-message period):")
    print(critical.to_string(index=False))
    print(f"\n[bus_load_sensitivity] wrote: {critical_csv}")

    print(f"\n[bus_load_sensitivity] NOTE: 'upper-bound' uses the +20% bit-stuffing margin "
          f"AND assumes every new message is worst-case 8 bytes -- this is a conservative "
          f"(not optimistic) reading. The 30%/50% thresholds are common industry rules of "
          f"thumb, not a specific standard's mandated limit -- shown as reference lines, "
          f"not a pass/fail verdict.")


if __name__ == "__main__":
    main()
