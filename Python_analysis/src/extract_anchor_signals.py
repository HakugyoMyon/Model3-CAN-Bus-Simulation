#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_anchor_signals.py

Take the long-format decoded signal DataFrame produced by parse_asc.py and:
  1. Filter down to the project's anchor signals (data/anchor_signals.csv)
  2. Pivot into a wide time-indexed DataFrame (one column per signal)
  3. Attach a `scenario` label to every row based on scenario_windows.csv

The anchor signal list mixes a few naming conventions (a handful of Brick*
mux signals are recorded as a single "Brick0~Brick110(113 channels)" row in
the CSV rather than one row per signal) -- this module expands that into the
concrete signal names actually present in the decoded data.

Usage (as a library):
    from extract_anchor_signals import load_anchor_signal_names, build_wide_table
    anchor_names = load_anchor_signal_names("data/anchor_signals.csv")
    wide = build_wide_table(long_df, anchor_names, scenario_windows_df)

Usage (as a script):
    python extract_anchor_signals.py \
        --long-csv output/decoded_long.csv \
        --anchor-csv data/anchor_signals.csv \
        --scenario-csv output/scenario_windows.csv \
        --out output/anchor_wide.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd


def load_anchor_signal_names(anchor_csv: str) -> set[str]:
    """Read the anchor signal list and return the set of concrete signal
    names to keep. Handles the one row that uses a "Brick0~Brick110" range
    shorthand by expanding it to Brick0..Brick110.
    """
    names: set[str] = set()
    with open(anchor_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sig_field = row["信号名"].strip()
            if sig_field.startswith("Brick0~"):
                # Expand "Brick0~Brick110(113路)" into Brick0..Brick110
                names.update(f"Brick{i}" for i in range(111))
                continue
            names.add(sig_field)
    return names


def build_wide_table(
    long_df: pd.DataFrame,
    anchor_signal_names: set[str],
    scenario_windows: pd.DataFrame,
) -> pd.DataFrame:
    """Filter the long-format DataFrame to anchor signals, pivot to wide
    (index=timestamp_s, columns=signal_name), and attach a `scenario`
    column derived from scenario_windows (rows outside any known scenario
    window -- e.g. the recovery gaps between test cases, or the lead-in
    before the first scenario -- are labeled "recovery_or_pretest").
    """
    filtered = long_df[long_df["signal_name"].isin(anchor_signal_names)].copy()
    if filtered.empty:
        raise ValueError(
            "No rows matched the anchor signal list -- check that "
            "anchor_signals.csv signal names match the DBC signal names "
            "used during decoding."
        )

    wide = filtered.pivot_table(
        index="timestamp_s",
        columns="signal_name",
        values="value",
        aggfunc="last",  # a handful of signals could in principle share a
                         # timestamp at microsecond resolution collapsed by
                         # the string->float parse; "last" keeps behavior
                         # deterministic without silently averaging
                         # categorical/enum-like values
    )
    wide = wide.sort_index()

    wide["scenario"] = "recovery_or_pretest"
    for _, row in scenario_windows.iterrows():
        mask = (wide.index >= row["start_s"]) & (wide.index < row["end_s"])
        wide.loc[mask, "scenario"] = row["testcase"]

    return wide.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-csv", required=True)
    parser.add_argument("--anchor-csv", default="data/anchor_signals.csv")
    parser.add_argument("--scenario-csv", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    long_df = pd.read_csv(args.long_csv)
    anchor_names = load_anchor_signal_names(args.anchor_csv)
    scenario_windows = pd.read_csv(args.scenario_csv)

    wide = build_wide_table(long_df, anchor_names, scenario_windows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out_path, index=False)

    print(f"[extract_anchor_signals] anchor signals requested: {len(anchor_names)}")
    present = set(wide.columns) - {"timestamp_s", "scenario"}
    missing = anchor_names - present
    print(f"[extract_anchor_signals] anchor signals found in log: {len(present)}")
    if missing:
        print(f"[extract_anchor_signals] anchor signals NOT found in log "
              f"({len(missing)}, likely not sent by the current CAPL nodes): "
              f"{sorted(missing)}")
    print(f"[extract_anchor_signals] wide table shape: {wide.shape}")
    print(f"[extract_anchor_signals] wrote to {out_path}")


if __name__ == "__main__":
    main()
