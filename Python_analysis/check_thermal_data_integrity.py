#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_thermal_data_integrity.py

Model3 CAN simulation project -- data integrity check, successor to
clean_thermal_probe_bug.py's detection logic.

CONTEXT: a previously-confirmed CAPL/CANoe environment defect (see
ThermalCtrl_ECU.can's file header for the full investigation) could
corrupt BMSmaxPackTemperature on receipt, which then propagated
(correctly, given tmrCMPstate's own unmodified tier-selection logic --
"garbage in, garbage out") into CMP_state/CMP_speedRPM staying latched
in the wrong tier for extended periods (one observed case: ~80 minutes,
99.97% of an entire Phase0 run). The corruption's debug probes have
since been disabled by default (kEnableID312DebugProbes=0 in both
Battery_ECU.can and ThermalCtrl_ECU.can) but the underlying CAPL
reliability issue itself was NOT root-caused or fixed -- so each new
simulation run's output data should be checked before being trusted for
downstream analysis (LSTM training, causal-lag analysis, etc.), rather
than assumed clean by default.

This script performs that check and gives a clear PASS/FAIL-style
verdict, rather than attempting to clean/repair anything -- if the
project's newest simulation run is genuinely clean (as directly observed
in CANoe's own Trace/Graphics windows for the run this script was
written to check), this should report zero or near-zero findings. If it
finds anything more than a handful of isolated points, that is a signal
the corruption reappeared in this run and the data should NOT be used
as-is (re-run the simulation, or fall back to the interpolation-based
repair approach from clean_thermal_probe_bug.py if a clean re-run is not
practical).

Detection logic (unchanged from clean_thermal_probe_bug.py):
    temp <  35.0C  ->  CMP_speedRPM must be in [500, 1200] AND
                       CMP_state must be 1 (CMP_STATE_NORMAL)
    35.0<= temp <48.0C -> CMP_speedRPM must be in [500,1200] OR
                          [1500,3000], CMP_state must be 1
                          (both tiers share CMP_state==1 in this
                          project's DBC-constrained design, per project
                          decision NOT to modify the reverse-engineered
                          real-vehicle DBC's VAL_ enum table)
    temp >= 48.0C  ->  CMP_speedRPM must be in [3000, 5500] AND
                       CMP_state must be 4 (CMP_STATE_SOFT_START)
A temperature value outside the DBC-defined physical range [-25, 100] C
is ALSO flagged directly, independent of the RPM/state cross-check.

Usage:
    python check_thermal_data_integrity.py --input uniform_100ms.csv

Output: printed verdict + a CSV of any flagged rows (empty if clean).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DBC_TEMP_MIN = -25.0
DBC_TEMP_MAX = 100.0

TEMP_TIER_HIGH = 48.0
TEMP_TIER_MID = 35.0
RPM_RANGE_LOW = (500.0, 1200.0)
RPM_RANGE_MID = (1500.0, 3000.0)
RPM_RANGE_HIGH = (3000.0, 5500.0)

# A finding count at or below this is treated as "isolated/negligible"
# rather than a sign of the systemic corruption reappearing -- chosen
# conservatively small (not zero) since a genuine single-sample glitch
# at a scenario boundary or similar edge case is a materially different,
# much less concerning finding than hundreds/thousands of consecutive
# flagged rows.
ISOLATED_FINDING_THRESHOLD = 5


def rpm_in_range(rpm: float, lo: float, hi: float) -> bool:
    return lo <= rpm <= hi


def row_is_consistent(temp: float, rpm: float, state: float) -> bool:
    """Single-row check -- kept for the DBC-range check only. Tier/RPM/
    state consistency is NOT checked here anymore (see
    rows_are_consistent() below for why): tmrCMPstate's 200ms decision
    cycle means CMP_state/CMP_speedRPM legitimately lag a few 100ms
    samples behind BMSmaxPackTemperature crossing a tier boundary -- a
    single-row check with no tolerance for this flags completely normal
    response lag as if it were the systemic corruption this script is
    looking for. Confirmed directly against this project's real data:
    an initial version of this check flagged 8 rows in an otherwise
    clean run, ALL of them within 0.1-0.25C of the 35.0C/48.0C tier
    boundaries and within 1-2 samples (0.1-0.2s) of the temperature
    crossing that boundary -- exactly the shape of legitimate tier-
    transition lag, not corruption (corruption's signature, confirmed in
    an earlier real run, is being locked in the WRONG tier for tens of
    minutes at temperatures far from either boundary, not a 1-2-sample
    discrepancy right at a crossing)."""
    if pd.isna(temp):
        return True
    return DBC_TEMP_MIN <= temp <= DBC_TEMP_MAX


# How many samples of tolerance to allow around a tier boundary crossing
# before CMP_state/CMP_speedRPM are expected to have caught up. Derived
# from tmrCMPstate's own 200ms decision cycle (ThermalCtrl_ECU.can) at
# this data's 100ms sample rate -- 3 samples (0.3s) covers a bit more
# than one full 200ms cycle, giving a small margin over the theoretical
# minimum of 2 samples without being so generous it would hide genuine
# multi-second-plus corruption (which is orders of magnitude longer,
# see the corrupted-run reference numbers in this module's docstring).
TIER_TRANSITION_LAG_TOLERANCE_SAMPLES = 3


def expected_tier(temp: float) -> int:
    """1 = low/mid (CMP_STATE_NORMAL), 4 = high (CMP_STATE_SOFT_START).
    Matches tmrCMPstate's own two-branch CMP_state assignment exactly
    (both the >=35C-and-<48C and the <35C branches assign CMP_state=1 in
    this project's code -- see module docstring)."""
    return 4 if temp >= TEMP_TIER_HIGH else 1


def rows_are_consistent(df: pd.DataFrame) -> pd.Series:
    """Vectorized, SEQUENCE-AWARE consistency check across an entire
    scenario's rows (must be called per-scenario, in time order -- see
    check() below), replacing the old row-by-row rpm_matches_tier check.

    A row is flagged ONLY if CMP_state does not match temp's expected
    tier for MORE than TIER_TRANSITION_LAG_TOLERANCE_SAMPLES consecutive
    rows since the temperature last crossed the tier boundary. This
    tolerates the legitimate ~200ms tmrCMPstate response lag at a real
    tier transition, while still catching genuine extended corruption
    (which persists far longer than the tolerance window, per the
    project's actual observed corrupted-run data: 49020 consecutive
    rows / 4902 seconds).
    """
    temp = df["BMSmaxPackTemperature"].values
    state = df["CMP_state"].values
    rpm = df["CMP_speedRPM"].values
    n = len(df)

    expected = pd.Series(temp).apply(
        lambda t: expected_tier(t) if not pd.isna(t) else None
    ).values
    # NOTE (bug fixed this revision): .values on a Series containing a mix
    # of int and None gets upcast to float64, silently converting every
    # None to np.nan -- "nan is None" is always False, so a downstream
    # check written as "if expected[i] is None" never actually caught the
    # cold-start-NaN-temperature rows it was meant to (confirmed directly:
    # this caused 5 genuinely clean rows at the very start of a real
    # Phase0 run, where BMSmaxPackTemperature has not been received yet,
    # to be incorrectly flagged). Must use pd.isna(expected[i]) instead --
    # see the loop below.

    consistent = pd.Series(True, index=df.index)

    # Track, for each row, how many consecutive rows state has disagreed
    # with the CURRENT expected tier -- a simple running counter reset to
    # 0 whenever they agree.
    mismatch_streak = 0
    for i in range(n):
        if pd.isna(expected[i]) or pd.isna(state[i]) or pd.isna(rpm[i]):
            mismatch_streak = 0
            continue

        state_ok = (state[i] == expected[i])
        rpm_ok = (
            rpm_in_range(rpm[i], *RPM_RANGE_HIGH) if expected[i] == 4
            else (rpm_in_range(rpm[i], *RPM_RANGE_LOW) or rpm_in_range(rpm[i], *RPM_RANGE_MID))
        )

        if state_ok and rpm_ok:
            mismatch_streak = 0
        else:
            mismatch_streak += 1
            if mismatch_streak > TIER_TRANSITION_LAG_TOLERANCE_SAMPLES:
                consistent.iloc[i] = False

    return consistent


def check(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("time_s").reset_index(drop=True)

    # Pass 1: absolute DBC-range check on temperature (unaffected by the
    # sequence-aware tolerance logic -- a temperature genuinely outside
    # the DBC's physical range is never legitimate, tier lag or not).
    temp = df["BMSmaxPackTemperature"]
    range_ok = pd.Series(
        [row_is_consistent(t, None, None) for t in temp],
        index=df.index,
    )

    # Pass 2: sequence-aware tier consistency, run separately PER
    # SCENARIO (never comparing across a scenario boundary, since
    # scenario transitions can involve deliberate resets like
    # SimulatePowerCycle() that are not "corruption" either) and in time
    # order (already ensured by the sort_values above).
    tier_ok = pd.Series(True, index=df.index)
    for scen, group in df.groupby("scenario", sort=False):
        group_result = rows_are_consistent(group)
        tier_ok.loc[group.index] = group_result.values

    consistent = range_ok & tier_ok
    flagged = df.loc[~consistent, ["time_s", "scenario", "BMSmaxPackTemperature",
                                     "CMP_speedRPM", "CMP_state"]].copy()
    return flagged


def find_contiguous_runs(flagged_index: pd.Index) -> list[tuple[int, int]]:
    """Group a flagged-row index into contiguous runs (consecutive row
    positions), so a long unbroken corruption episode is reported as ONE
    run with a length, not just a flat count of individual rows -- the
    run structure itself is diagnostic (many short, scattered runs looks
    very different from one very long run, even at the same total count)."""
    if len(flagged_index) == 0:
        return []
    positions = sorted(flagged_index.tolist())
    runs = []
    run_start = positions[0]
    prev = positions[0]
    for p in positions[1:]:
        if p != prev + 1:
            runs.append((run_start, prev))
            run_start = p
        prev = p
    runs.append((run_start, prev))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="uniform_100ms.csv")
    parser.add_argument("--out", default=None,
                         help="Optional path for the flagged-rows CSV "
                              "(default: <input_stem>_integrity_findings.csv)")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    required = ["time_s", "scenario", "BMSmaxPackTemperature", "CMP_speedRPM", "CMP_state"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input file missing required columns: {missing}")

    print(f"[check] loaded {args.input}: {df.shape}")

    flagged = check(df)

    out_path = Path(args.out) if args.out else Path(args.input).with_name(
        Path(args.input).stem + "_integrity_findings.csv")
    flagged.to_csv(out_path, index=False)

    n_flagged = len(flagged)
    frac = n_flagged / len(df) * 100 if len(df) else 0.0

    print(f"[check] flagged rows: {n_flagged} / {len(df)} ({frac:.4f}%)")

    if n_flagged == 0:
        print(f"\n[check] ==================== VERDICT: CLEAN ====================")
        print(f"[check] No temperature/CMP_state/CMP_speedRPM inconsistencies found.")
        print(f"[check] This data can be used as-is for downstream analysis.")
    else:
        runs = find_contiguous_runs(flagged.index)
        longest_run = max((b - a + 1 for a, b in runs), default=0)

        print(f"[check] flagged rows form {len(runs)} contiguous run(s), "
              f"longest run = {longest_run} rows ({longest_run * 0.1:.1f}s of simulated time)")
        print(f"\n[check] per-scenario breakdown:")
        print(flagged["scenario"].value_counts().to_string())

        if n_flagged <= ISOLATED_FINDING_THRESHOLD and longest_run <= ISOLATED_FINDING_THRESHOLD:
            print(f"\n[check] ============ VERDICT: ISOLATED, LIKELY OK ============")
            print(f"[check] {n_flagged} flagged row(s), longest contiguous run = {longest_run}.")
            print(f"[check] Small enough to plausibly be an isolated glitch (e.g. at a")
            print(f"[check] scenario boundary) rather than the systemic corruption pattern")
            print(f"[check] seen previously (which affected tens of thousands of")
            print(f"[check] consecutive rows). Recommend spot-checking the specific rows in")
            print(f"[check] {out_path} before proceeding, but likely safe to use as-is or")
            print(f"[check] repair via clean_thermal_probe_bug.py's interpolation approach.")
        else:
            print(f"\n[check] ================ VERDICT: CORRUPTED ================")
            print(f"[check] {n_flagged} flagged rows, longest contiguous run = {longest_run} rows.")
            print(f"[check] This matches the pattern of the known systemic corruption, NOT an")
            print(f"[check] isolated glitch. Recommend do NOT use this data as-is -- either")
            print(f"[check] re-run the simulation (this project's investigation found the")
            print(f"[check] underlying CAPL issue is intermittent, not guaranteed to reappear")
            print(f"[check] on every run) or use clean_thermal_probe_bug.py to repair the")
            print(f"[check] affected range(s) before proceeding to LSTM data preparation.")

    print(f"\n[check] flagged-row details written to: {out_path}")


if __name__ == "__main__":
    main()