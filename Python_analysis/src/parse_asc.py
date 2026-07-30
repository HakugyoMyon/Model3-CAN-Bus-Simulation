#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
parse_asc.py

Parse a Vector ASCII (.asc) CAN log file and decode every frame using the
project's three domain DBC files (Battery / Thermal / Drive).

This module only depends on `cantools` for DBC decoding and the Python
standard library for text parsing (no CANoe / Vector-specific tooling
required), so it can run anywhere -- including on a GitHub Actions runner --
once cantools is installed.

Output: a long-format pandas DataFrame with one row per (timestamp, signal):
    timestamp_s, frame_id, message_name, signal_name, value, domain

Usage (as a library):
    from parse_asc import load_databases, parse_asc_file
    dbs = load_databases("data/Model3_Battery.dbc",
                          "data/Model3_Thermal.dbc",
                          "data/Model3_Drive.dbc")
    df = parse_asc_file("data/Model3_Scenarios.asc", dbs)

Usage (as a script):
    python parse_asc.py --asc data/Model3_Scenarios.asc --out output/decoded_long.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cantools
import pandas as pd

# Matches a standard CAN data frame line in Vector ASCII format, e.g.:
#   0.010246 1  108             Tx   d 8 00 40 09 A8 04 00 00 00  Length = ... ID = 264
# Group 1: timestamp (seconds, float)
# Group 2: channel number
# Group 3: CAN ID in hex, as printed by CANoe (no 0x prefix)
# Group 4: Tx/Rx direction
# Group 5: DLC (data length code)
# Group 6: the raw data bytes (space-separated hex), possibly empty for DLC=0
FRAME_RE = re.compile(
    r"""^\s*
    (?P<ts>\d+\.\d+)\s+
    (?P<channel>\d+)\s+
    (?P<can_id>[0-9A-Fa-f]+)\s+
    (?P<dir>Tx|Rx)\s+
    d\s+
    (?P<dlc>\d+)\s*
    (?P<databytes>(?:[0-9A-Fa-f]{2}\s*)*)
    """,
    re.VERBOSE,
)

# Matches a CAPL Test Module test-case boundary marker, e.g.:
#   5.750408 TFS: [00000001,00000004] Test module 'TestScenarios': Test case 'TC_Light_Anomaly' started.
#   30.750408 TFS: [00000001,00000004] Passed: Test module 'TestScenarios': Test case 'TC_Light_Anomaly' finished.
TFS_TESTCASE_RE = re.compile(
    r"""^\s*
    (?P<ts>\d+\.\d+)\s+
    TFS:\s*\[[^\]]*\]\s*
    (?:(?P<verdict>Passed|Failed):\s*)?
    Test\ module\ '(?P<module>[^']+)':\s*
    Test\ case\ '(?P<testcase>[^']+)'\s+
    (?P<event>started|finished)\.
    """,
    re.VERBOSE,
)

# Matches a System Variable value-change line, e.g.:
#   5.750408    SV: 1 0 1 ::Anomaly::CellTempRiseRate = 0.3
SV_RE = re.compile(
    r"""^\s*
    (?P<ts>\d+\.\d+)\s+
    SV:\s*\S+\s+\S+\s+\S+\s+
    ::(?P<namespace>[^:]+)::(?P<varname>\S+)\s*=\s*(?P<value>\S+)
    """,
    re.VERBOSE,
)


@dataclass
class DomainDatabases:
    """Bundles the three domain DBCs with a lookup from frame_id -> (db, domain_name)."""
    battery: "cantools.database.can.database.Database"
    thermal: "cantools.database.can.database.Database"
    drive: "cantools.database.can.database.Database"

    def __post_init__(self) -> None:
        self._frame_id_to_msg: dict[int, tuple[object, str]] = {}
        for domain_name, db in (
            ("battery", self.battery),
            ("thermal", self.thermal),
            ("drive", self.drive),
        ):
            for msg in db.messages:
                # If the same frame_id ever appears in two domain DBCs, the
                # first one registered wins; this should not happen given
                # the whitelist-based split, but we guard against silent
                # overwrites so a data bug surfaces immediately.
                if msg.frame_id in self._frame_id_to_msg:
                    existing_domain = self._frame_id_to_msg[msg.frame_id][1]
                    raise ValueError(
                        f"frame_id 0x{msg.frame_id:X} defined in both "
                        f"'{existing_domain}' and '{domain_name}' DBCs; "
                        f"domain split is expected to be non-overlapping."
                    )
                self._frame_id_to_msg[msg.frame_id] = (msg, domain_name)

    def lookup(self, frame_id: int):
        """Return (message_definition, domain_name) for a frame_id, or (None, None)."""
        return self._frame_id_to_msg.get(frame_id, (None, None))


def load_databases(battery_dbc: str, thermal_dbc: str, drive_dbc: str) -> DomainDatabases:
    """Load the three domain DBC files with cantools (strict=False to tolerate
    the same minor DBC quirks we already worked around during the split)."""
    return DomainDatabases(
        battery=cantools.database.load_file(battery_dbc, strict=False),
        thermal=cantools.database.load_file(thermal_dbc, strict=False),
        drive=cantools.database.load_file(drive_dbc, strict=False),
    )


def parse_testcase_boundaries(asc_path: str) -> pd.DataFrame:
    """Extract CAPL Test Module test-case start/finish events from the .asc
    file. These give us ground-truth scenario boundaries (Light/Moderate/
    Severe) directly from the CANoe test execution log, which is more
    reliable than inferring segment boundaries from the temperature curve.

    Returns a DataFrame with columns: timestamp_s, module, testcase, event,
    verdict (verdict is only populated on 'finished' rows).
    """
    records: list[dict] = []
    with open(asc_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TFS_TESTCASE_RE.match(line)
            if not m:
                continue
            records.append(
                {
                    "timestamp_s": float(m.group("ts")),
                    "module": m.group("module"),
                    "testcase": m.group("testcase"),
                    "event": m.group("event"),
                    "verdict": m.group("verdict"),
                }
            )
    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df = df.sort_values("timestamp_s").reset_index(drop=True)
    return df


def build_scenario_windows(testcase_df: pd.DataFrame) -> pd.DataFrame:
    """Convert the raw start/finished event rows into one row per scenario
    with a [start_s, end_s) window, ready for slicing the signal DataFrame.

    Handles the case where testcase_df is empty (no CAPL Test Module TFS
    markers were present in the .asc file at all -- e.g. a manual/ad-hoc
    CANoe run without a Test Module, as used for several validation runs
    earlier in this project) by returning an empty DataFrame with the
    correct column structure, rather than raising a KeyError when trying
    to index a column that does not exist on a truly empty DataFrame.
    This was a long-standing bug (present since this function was first
    written) that was never fixed because every prior caller happened to
    supply a non-empty testcase_df; it surfaces now that this module is
    being used more broadly, including on validation runs with no Test
    Module scenario structure at all.
    """
    empty_columns = ["testcase", "start_s", "end_s", "duration_s", "verdict"]
    if testcase_df.empty:
        return pd.DataFrame(columns=empty_columns)

    windows = []
    starts = testcase_df[testcase_df["event"] == "started"]
    finishes = testcase_df[testcase_df["event"] == "finished"]
    for _, srow in starts.iterrows():
        match = finishes[finishes["testcase"] == srow["testcase"]]
        match = match[match["timestamp_s"] >= srow["timestamp_s"]]
        if match.empty:
            end_s = float("inf")
            verdict = None
        else:
            frow = match.iloc[0]
            end_s = frow["timestamp_s"]
            verdict = frow["verdict"]
        windows.append(
            {
                "testcase": srow["testcase"],
                "start_s": srow["timestamp_s"],
                "end_s": end_s,
                "duration_s": end_s - srow["timestamp_s"],
                "verdict": verdict,
            }
        )
    if not windows:
        return pd.DataFrame(columns=empty_columns)
    return pd.DataFrame(windows)


def parse_system_variables(asc_path: str) -> pd.DataFrame:
    """Extract System Variable value-change events from the .asc file.
    Returns columns: timestamp_s, namespace, varname, value (value kept as
    string; caller can cast per-variable as needed since SV lines mix
    integers and floats).
    """
    records: list[dict] = []
    with open(asc_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = SV_RE.match(line)
            if not m:
                continue
            records.append(
                {
                    "timestamp_s": float(m.group("ts")),
                    "namespace": m.group("namespace"),
                    "varname": m.group("varname"),
                    "value": m.group("value"),
                }
            )
    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df = df.sort_values("timestamp_s").reset_index(drop=True)
    return df


def _parse_data_bytes(databytes_str: str, dlc: int) -> bytes:
    """Convert the space-separated hex byte string into a bytes object,
    truncated/padded to the declared DLC (CANoe sometimes pads trailing
    whitespace inconsistently, so we trust DLC over token count when they
    disagree by padding with zeros -- this mirrors how a real bus would
    behave with a short frame rather than silently dropping data)."""
    tokens = databytes_str.split()
    values = [int(tok, 16) for tok in tokens]
    if len(values) < dlc:
        values.extend([0] * (dlc - len(values)))
    return bytes(values[:dlc])


def parse_asc_file_streaming(
    asc_path: str,
    dbs: DomainDatabases,
    out_csv_path: str,
    verbose: bool = True,
    progress_every: int = 200_000,
) -> dict:
    """Streaming version of the parser for large (multi-hour, potentially
    multi-GB) .asc files: writes each decoded signal row directly to a CSV
    file as it is produced, instead of accumulating every row in memory
    as a Python list before building a DataFrame.

    Why this matters: at Phase 5's ~2-hour scenario duration, the fastest
    signal (DIR_torqueCommand/Actual at 10ms) alone produces on the order
    of 1.4 million rows, and total signal-row counts across all anchor
    signals can reach into the tens of millions. Holding that many Python
    dict objects in a list (the original parse_asc_file() approach) can
    exhaust memory on an ordinary laptop or become prohibitively slow;
    this streaming version's memory footprint stays roughly constant
    regardless of input file size, bounded by pandas' own CSV-writing
    buffers rather than by the row count.

    Returns a dict of summary counters (same fields that parse_asc_file's
    verbose printout reports), so callers can inspect them programmatically
    without re-parsing.
    """
    n_lines_total = 0
    n_frames_matched = 0
    n_frames_decoded = 0
    n_frames_unknown_id = 0
    n_frames_decode_error = 0
    n_rows_written = 0
    unknown_ids: set[int] = set()
    decode_error_examples: list[str] = []

    out_path = Path(out_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(asc_path, "r", encoding="utf-8", errors="replace") as f_in, \
         open(out_path, "w", newline="", encoding="utf-8") as f_out:

        writer = csv.writer(f_out)
        writer.writerow(["timestamp_s", "frame_id", "message_name", "signal_name", "value", "domain"])

        for line in f_in:
            n_lines_total += 1
            if verbose and progress_every and n_lines_total % progress_every == 0:
                print(f"[parse_asc] ... {n_lines_total:,} lines read, "
                      f"{n_rows_written:,} signal rows written so far")

            m = FRAME_RE.match(line)
            if not m:
                continue
            n_frames_matched += 1

            ts = float(m.group("ts"))
            can_id = int(m.group("can_id"), 16)
            dlc = int(m.group("dlc"))
            data = _parse_data_bytes(m.group("databytes"), dlc)

            msg_def, domain_name = dbs.lookup(can_id)
            if msg_def is None:
                n_frames_unknown_id += 1
                unknown_ids.add(can_id)
                continue

            try:
                decoded = msg_def.decode(data, decode_choices=False, allow_truncated=True)
            except Exception as exc:  # noqa: BLE001
                n_frames_decode_error += 1
                if len(decode_error_examples) < 5:
                    decode_error_examples.append(f"0x{can_id:X} {msg_def.name}: {exc}")
                continue

            n_frames_decoded += 1
            for sig_name, value in decoded.items():
                writer.writerow([ts, can_id, msg_def.name, sig_name, value, domain_name])
                n_rows_written += 1

    summary = {
        "n_lines_total": n_lines_total,
        "n_frames_matched": n_frames_matched,
        "n_frames_decoded": n_frames_decoded,
        "n_frames_unknown_id": n_frames_unknown_id,
        "n_frames_decode_error": n_frames_decode_error,
        "n_rows_written": n_rows_written,
        "unknown_ids": unknown_ids,
        "decode_error_examples": decode_error_examples,
    }

    if verbose:
        print(f"[parse_asc] lines read:            {n_lines_total:,}")
        print(f"[parse_asc] frame lines matched:    {n_frames_matched:,}")
        print(f"[parse_asc] frames decoded OK:      {n_frames_decoded:,}")
        print(f"[parse_asc] frames unknown CAN ID:  {n_frames_unknown_id:,} "
              f"(ids: {sorted(hex(i) for i in unknown_ids) if unknown_ids else '-'})")
        print(f"[parse_asc] frames decode errors:   {n_frames_decode_error:,}")
        if decode_error_examples:
            print("[parse_asc] decode error examples:")
            for ex in decode_error_examples:
                print(f"    {ex}")
        print(f"[parse_asc] signal-value rows written: {n_rows_written:,}")
        print(f"[parse_asc] output written directly to: {out_path}")

    return summary


def parse_asc_file(
    asc_path: str,
    dbs: DomainDatabases,
    verbose: bool = True,
) -> pd.DataFrame:
    """Original in-memory parser: returns a pandas DataFrame directly.

    Kept for small files / interactive/notebook use and for backward
    compatibility with existing callers (e.g. correlation_lag_analysis.py
    imports and calls this indirectly via the CLI pipeline for shorter
    validation runs). For anything from Phase 5 onward (multi-hour scenario
    logs), use parse_asc_file_streaming() instead -- see its docstring for
    why. As a rule of thumb: if the .asc file is bigger than a few hundred
    MB, or you are not sure, use the streaming version.
    """
    records: list[dict] = []
    n_lines_total = 0
    n_frames_matched = 0
    n_frames_decoded = 0
    n_frames_unknown_id = 0
    n_frames_decode_error = 0
    unknown_ids: set[int] = set()
    decode_error_examples: list[str] = []

    with open(asc_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            n_lines_total += 1
            m = FRAME_RE.match(line)
            if not m:
                continue  # header lines, TriggerBlock markers, blank lines, etc.
            n_frames_matched += 1

            ts = float(m.group("ts"))
            can_id = int(m.group("can_id"), 16)
            dlc = int(m.group("dlc"))
            data = _parse_data_bytes(m.group("databytes"), dlc)

            msg_def, domain_name = dbs.lookup(can_id)
            if msg_def is None:
                n_frames_unknown_id += 1
                unknown_ids.add(can_id)
                continue

            try:
                decoded = msg_def.decode(data, decode_choices=False, allow_truncated=True)
            except Exception as exc:  # noqa: BLE001 - we want to catch and log any cantools error
                n_frames_decode_error += 1
                if len(decode_error_examples) < 5:
                    decode_error_examples.append(f"0x{can_id:X} {msg_def.name}: {exc}")
                continue

            n_frames_decoded += 1
            for sig_name, value in decoded.items():
                records.append(
                    {
                        "timestamp_s": ts,
                        "frame_id": can_id,
                        "message_name": msg_def.name,
                        "signal_name": sig_name,
                        "value": value,
                        "domain": domain_name,
                    }
                )

    if verbose:
        print(f"[parse_asc] lines read:            {n_lines_total}")
        print(f"[parse_asc] frame lines matched:    {n_frames_matched}")
        print(f"[parse_asc] frames decoded OK:      {n_frames_decoded}")
        print(f"[parse_asc] frames unknown CAN ID:  {n_frames_unknown_id} "
              f"(ids: {sorted(hex(i) for i in unknown_ids) if unknown_ids else '-'})")
        print(f"[parse_asc] frames decode errors:   {n_frames_decode_error}")
        if decode_error_examples:
            print("[parse_asc] decode error examples:")
            for ex in decode_error_examples:
                print(f"    {ex}")
        print(f"[parse_asc] signal-value rows emitted: {len(records)}")

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df = df.sort_values("timestamp_s").reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asc", required=True, help="Path to the .asc log file")
    parser.add_argument("--battery-dbc", default="data/Model3_Battery.dbc")
    parser.add_argument("--thermal-dbc", default="data/Model3_Thermal.dbc")
    parser.add_argument("--drive-dbc", default="data/Model3_Drive.dbc")
    parser.add_argument("--out", required=True, help="Output CSV path (long format signals)")
    parser.add_argument(
        "--scenarios-out",
        default=None,
        help="Optional output CSV path for scenario start/end windows "
             "(defaults to <out_dir>/scenario_windows.csv)",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use the original in-memory parser instead of the streaming "
             "one. Only recommended for small (<~200MB) .asc files -- for "
             "anything from Phase 5 onward (multi-hour scenario logs), the "
             "default streaming mode is strongly recommended to avoid "
             "exhausting memory. See parse_asc_file_streaming()'s docstring.",
    )
    args = parser.parse_args()

    dbs = load_databases(args.battery_dbc, args.thermal_dbc, args.drive_dbc)

    out_path = Path(args.out)

    if args.in_memory:
        df = parse_asc_file(args.asc, dbs)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"[parse_asc] wrote {len(df)} signal rows to {out_path}")
    else:
        parse_asc_file_streaming(args.asc, dbs, str(out_path))

    testcase_df = parse_testcase_boundaries(args.asc)
    windows_df = build_scenario_windows(testcase_df)
    scenarios_out = Path(args.scenarios_out) if args.scenarios_out else out_path.parent / "scenario_windows.csv"
    windows_df.to_csv(scenarios_out, index=False)
    print(f"[parse_asc] wrote {len(windows_df)} scenario windows to {scenarios_out}")
    if not windows_df.empty:
        print(windows_df.to_string(index=False))


if __name__ == "__main__":
    main()
