#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bus_load_real_measurement.py

Model3 CAN simulation project -- Simulink Direction 1, Part A: measure
REAL bus load directly from real .asc-derived timestamps, as a
cross-check against bus_load_core_messages.py's theoretical calculation
(Part B). See that script's docstring for why both are needed:
theoretical calculation from CAPL-defined periods can answer "what if we
add new messages" (no real data exists for hypothetical messages), but
only real measurement can confirm the CURRENT baseline is accurate
without relying on any bit-stuffing assumption at all.

Usage:
    python bus_load_real_measurement.py --long-csv output/decoded_long.csv

Requires decoded_long.csv (parse_asc.py's output) -- NOT the resampled
uniform_100ms.csv or anchor_wide.csv, since those have already discarded
the real per-frame arrival timestamps this measurement needs. If you no
longer have decoded_long.csv from a prior run, re-run parse_asc.py
against your .asc log first (see run_all.py / the project's existing
Python pipeline).

Method: for each message name, count how many real frames were
transmitted and over what real elapsed time window (using the message's
OWN first-to-last timestamp span, not the whole log's span, so a
message that only appears during e.g. Phase3 isn't diluted by being
divided over the full multi-hour log). This gives an EMPIRICAL average
period per message, compared directly against the CAPL-defined period
used in bus_load_core_messages.py -- a mismatch would mean either the
CAPL timer isn't behaving as coded (worth investigating) or this
project's assumption that CAPL periods are ground truth needs
re-examining for that specific message.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

CAN_STANDARD_FRAME_OVERHEAD_BITS = 47
BUS_BITRATE_BPS = 500_000

# CAPL-defined periods, copied from bus_load_core_messages.py so this
# script's comparison table is self-contained (not requiring that script
# to have been run first / its CSV to exist).
CAPL_DEFINED_PERIODS_MS = {
    "ID212BMS_status": 100,
    "ID332BattBrickMinMax": 200,
    "ID312BMSthermal": 1000,
    "ID252BMS_powerAvailable": 100,
    "ID1D6DI_limits": 200,
    "ID241VCFRONT_coolant": 100,
    "ID227CMP_state": 200,
    "ID108DIR_torque": 10,
}


def measure_real_periods(df: pd.DataFrame, time_col: str, name_col: str) -> pd.DataFrame:
    rows = []
    for name, group in df.groupby(name_col):
        times = group[time_col].sort_values().values
        n = len(times)
        if n < 2:
            # can't compute an interval from a single sample
            continue
        span_s = times[-1] - times[0]
        avg_period_s = span_s / (n - 1)
        rows.append({
            "message": name,
            "n_real_frames": n,
            "first_time_s": times[0],
            "last_time_s": times[-1],
            "avg_measured_period_ms": avg_period_s * 1000.0,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-csv", required=True,
                         help="Path to decoded_long.csv (parse_asc.py's raw output, "
                              "NOT the resampled uniform_100ms.csv)")
    parser.add_argument("--time-col", default="timestamp_s",
                         help="Column name for the per-frame timestamp (confirmed default "
                              "matches this project's real decoded_long.csv header)")
    parser.add_argument("--name-col", default="message_name",
                         help="Column name for the message name (confirmed default "
                              "matches this project's real decoded_long.csv header)")
    parser.add_argument("--outdir", default="bus_load_out")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.long_csv)
    if args.time_col not in df.columns or args.name_col not in df.columns:
        print(f"[bus_load_real] ERROR: expected columns '{args.time_col}' and "
              f"'{args.name_col}' not both found. Actual columns in {args.long_csv}:")
        print(f"    {list(df.columns)}")
        print(f"[bus_load_real] Re-run with --time-col / --name-col matching your file's "
              f"actual header before proceeding.")
        return

    # CRITICAL: decoded_long.csv is in LONG format -- one row per SIGNAL,
    # not per FRAME (confirmed against this project's real file: the same
    # (timestamp_s, frame_id) pair appears multiple times, once per signal
    # within that frame, e.g. ID108DIR_torque's single 0.010246s frame
    # produces 5 rows -- DIR_torqueChecksum, DIR_torqueCounter,
    # DIR_torqueCommand, DIR_axleSpeedQF, DIR_torqueActual). Counting rows
    # directly would count each frame's arrival multiple times (once per
    # signal it carries), badly overstating the real transmission
    # frequency. Must de-duplicate down to one row per REAL frame
    # (unique timestamp_s + frame_id pair) before measuring periods.
    n_before = len(df)
    df = df.drop_duplicates(subset=[args.time_col, "frame_id"]).reset_index(drop=True)
    n_after = len(df)
    print(f"[bus_load_real] de-duplicated long-format signal rows down to real frame "
          f"arrivals: {n_before} rows -> {n_after} unique (timestamp, frame_id) pairs "
          f"({n_before - n_after} duplicate signal-rows removed)")

    measured = measure_real_periods(df, args.time_col, args.name_col)

    # cross-check against CAPL-defined periods for the 8 core messages
    measured["capl_defined_period_ms"] = measured["message"].map(CAPL_DEFINED_PERIODS_MS)
    measured["period_match"] = (
        (measured["avg_measured_period_ms"] - measured["capl_defined_period_ms"]).abs()
        < measured["capl_defined_period_ms"] * 0.05  # within 5% tolerance
    )

    core_only = measured[measured["message"].isin(CAPL_DEFINED_PERIODS_MS.keys())].copy()

    print("[bus_load_real] Measured periods for the 8 core messages (real .asc-derived data):")
    print(core_only[["message", "n_real_frames", "avg_measured_period_ms",
                      "capl_defined_period_ms", "period_match"]].to_string(index=False))

    if not core_only["period_match"].all():
        print("\n[bus_load_real] WARNING: at least one core message's measured period "
              "deviates >5% from its CAPL-defined value -- worth investigating why "
              "before trusting bus_load_core_messages.py's theoretical numbers as "
              "representative of this project's actual simulation behavior.")
    else:
        print("\n[bus_load_real] All 8 core messages' measured periods match their "
              "CAPL-defined values within 5% tolerance -- confirms the theoretical "
              "calculation in bus_load_core_messages.py is representative of this "
              "project's actual simulated bus traffic, not just a paper calculation.")

    # real measured load, using ACTUAL average period (may include stuffing
    # naturally since it's derived from real elapsed time between real
    # frames -- though this method still needs the frame's bit-length from
    # the theoretical DLC-based calculation, since decoded_long.csv doesn't
    # carry raw per-frame bit-stuffing counts)
    out_csv = outdir / "real_measured_periods.csv"
    measured.to_csv(out_csv, index=False)
    print(f"\n[bus_load_real] wrote: {out_csv}")


if __name__ == "__main__":
    main()