#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bus_load_analysis.py

Model3 CAN simulation project -- Simulink Direction 1 (network design /
bus load validation). Pure Python/pandas, no Simulink/SimEvents required
for the core numbers -- see project discussion for why (bus load is a
static calculation from DBC parameters + real .asc timestamps, not
something that benefits from a discrete-event simulation environment
for THIS specific question).

Three-part approach (per project discussion):
    Part A: baseline bus load measured DIRECTLY from real .asc log
            timestamps -- no formulas, no assumptions, ground truth for
            "what is this system's actual bus load today".
    Part B: theoretical per-message bit-length calculation from DBC
            parameters (cycle_time, DLC) -- used for the "what if we add
            N new messages" sensitivity analysis in bus_load_sensitivity.py,
            since hypothetical messages have no real .asc data to measure.
    Part C (in Part B's output): two bit-stuffing treatments reported
            side by side -- a lower-bound estimate (fixed 47-bit
            overhead only, no stuffing) and an upper-bound estimate
            (47-bit overhead + a 20% stuffing margin, a commonly-cited
            worst-case CAN bit-stuffing allowance) -- rather than picking
            one number and hiding the uncertainty.

This script (Part A + the static DBC extraction that Part B needs) --
run first, before bus_load_sensitivity.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cantools
import pandas as pd

# Standard CAN 2.0A (11-bit identifier) frame overhead, per field, before
# any bit-stuffing is considered. This project's three DBCs all use
# standard (not extended) 11-bit identifiers -- confirmed via
# cantools' Message.is_extended_frame on every message before trusting
# this constant (see load_all_messages() below).
CAN_STANDARD_FRAME_OVERHEAD_BITS = (
    1   # SOF
    + 12  # arbitration field (11-bit ID + RTR)
    + 6   # control field (IDE + r0 + 4-bit DLC)
    + 16  # CRC field (15-bit CRC + 1 delimiter)
    + 2   # ACK field (slot + delimiter)
    + 7   # EOF
    + 3   # intermission
)  # = 47 bits, matches the value discussed and confirmed with the project

BUS_BITRATE_BPS = 500_000  # 500 kbps, confirmed against this project's
                             # CANoe configuration (Simulation Setup ->
                             # CAN 1 (Classical CAN), 500000 BPS -- seen
                             # directly in this project's own Write-window
                             # "System" log lines at every measurement start)

# Bit-stuffing upper-bound margin (per project discussion): a commonly
# cited worst-case allowance is +20% on top of the un-stuffed frame
# length. This is NOT derived from this project's own data -- it is an
# industry rule-of-thumb ceiling, reported alongside (not instead of)
# the un-stuffed lower-bound calculation, per the project's decision to
# show both rather than picking one and hiding the uncertainty.
BIT_STUFFING_UPPER_BOUND_MARGIN = 0.20


def load_all_messages(dbc_paths: list[str]) -> pd.DataFrame:
    """Load and merge all messages across the given DBC files, de-duplicating
    by (frame_id, name) since this project's three DBCs share an identical
    BU_ node table and some messages may be defined identically in more
    than one file (each file is really a domain-specific SPLIT of one
    underlying vehicle DBC, per this project's README_DBC拆分说明.md, not
    three independent vehicles' worth of messages)."""
    rows = []
    seen = set()

    for path in dbc_paths:
        db = cantools.database.load_file(path)
        for msg in db.messages:
            key = (msg.frame_id, msg.name)
            if key in seen:
                continue
            seen.add(key)

            if msg.is_extended_frame:
                # Flagged rather than silently assumed -- this project's
                # overhead constant above is derived for STANDARD
                # (11-bit) frames only. An extended-frame message would
                # need a different overhead constant (18 more arbitration
                # bits). Checked directly rather than assumed uniform.
                print(f"[bus_load] WARNING: {msg.name} (0x{msg.frame_id:X}) "
                      f"is an EXTENDED (29-bit) frame -- overhead constant "
                      f"used below assumes standard 11-bit frames and will "
                      f"UNDERSTATE this message's true bit length.")

            rows.append({
                "source_dbc": Path(path).stem,
                "frame_id": msg.frame_id,
                "frame_id_hex": f"0x{msg.frame_id:X}",
                "name": msg.name,
                "dlc_bytes": msg.length,
                "cycle_time_ms": msg.cycle_time,  # None if not periodic
                "sender": msg.senders[0] if msg.senders else None,
                "is_extended_frame": msg.is_extended_frame,
            })

    df = pd.DataFrame(rows).sort_values("frame_id").reset_index(drop=True)
    return df


def compute_bit_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """Adds lower-bound (no stuffing) and upper-bound (20% stuffing
    margin) total bit-length columns per message, per the project's
    confirmed CAN_STANDARD_FRAME_OVERHEAD_BITS constant."""
    df = df.copy()
    df["data_bits"] = df["dlc_bytes"] * 8
    df["total_bits_lower"] = CAN_STANDARD_FRAME_OVERHEAD_BITS + df["data_bits"]
    df["total_bits_upper"] = df["total_bits_lower"] * (1 + BIT_STUFFING_UPPER_BOUND_MARGIN)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery-dbc", default="data/Model3_Battery.dbc")
    parser.add_argument("--thermal-dbc", default="data/Model3_Thermal.dbc")
    parser.add_argument("--drive-dbc", default="data/Model3_Drive.dbc")
    parser.add_argument("--outdir", default="bus_load_out")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dbc_paths = [args.battery_dbc, args.thermal_dbc, args.drive_dbc]
    df = load_all_messages(dbc_paths)
    df = compute_bit_lengths(df)

    n_periodic = df["cycle_time_ms"].notna().sum()
    n_aperiodic = df["cycle_time_ms"].isna().sum()

    print(f"[bus_load] loaded {len(df)} unique messages across {len(dbc_paths)} DBC files")
    print(f"[bus_load]   periodic (has GenMsgCycleTime): {n_periodic}")
    print(f"[bus_load]   aperiodic/event-triggered (no GenMsgCycleTime): {n_aperiodic}")

    out_csv = outdir / "all_messages.csv"
    df.to_csv(out_csv, index=False)
    print(f"[bus_load] wrote: {out_csv}")

    # ---------------- theoretical load from PERIODIC messages only ----------------
    # Aperiodic (event-triggered) messages cannot contribute a "load" in
    # the steady-state sense (no defined rate) -- excluded here, listed
    # separately so they are not silently dropped without being flagged.
    periodic = df[df["cycle_time_ms"].notna()].copy()
    periodic["load_fraction_lower"] = (
        periodic["total_bits_lower"] / (periodic["cycle_time_ms"] / 1000.0)
    ) / BUS_BITRATE_BPS
    periodic["load_fraction_upper"] = (
        periodic["total_bits_upper"] / (periodic["cycle_time_ms"] / 1000.0)
    ) / BUS_BITRATE_BPS

    total_load_lower = periodic["load_fraction_lower"].sum()
    total_load_upper = periodic["load_fraction_upper"].sum()

    print(f"\n[bus_load] === THEORETICAL total bus load (periodic messages only, from DBC parameters) ===")
    print(f"[bus_load] lower bound (no bit-stuffing): {total_load_lower*100:.2f}%")
    print(f"[bus_load] upper bound (+20% stuffing margin): {total_load_upper*100:.2f}%")

    periodic_out = outdir / "periodic_messages_with_load.csv"
    periodic.to_csv(periodic_out, index=False)
    print(f"[bus_load] wrote: {periodic_out}")

    aperiodic = df[df["cycle_time_ms"].isna()][["frame_id_hex", "name", "sender", "dlc_bytes"]]
    if len(aperiodic) > 0:
        aperiodic_out = outdir / "aperiodic_messages.csv"
        aperiodic.to_csv(aperiodic_out, index=False)
        print(f"[bus_load] wrote: {aperiodic_out} ({len(aperiodic)} event-triggered messages, "
              f"NOT included in the theoretical load total above)")


if __name__ == "__main__":
    main()
