#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
correlation_lag_analysis.py

Cross-domain causal-chain analysis for the Model3 CAN simulation project.

Takes the wide-format anchor signal table (from extract_anchor_signals.py)
and produces:
  1. A resampled, forward-filled, uniformly-sampled signal matrix
     (signals arrive at different periods: 10ms torque vs 1000ms BMSthermal,
     so a common time base is required before any correlation math)
  2. Pearson correlation matrix across the causal-chain signals,
     computed per scenario and over the full log
  3. Cross-correlation lag analysis for the key cause->effect pairs:
        BMSflowRequest312            -> VCFRONT_coolantFlowBatActual
        BMSmaxPackTemperature        -> VCFRONT_coolantFlowBatActual
        BMS_maxDischargePower        -> DIR_torqueCommand
     reporting the lag (in seconds) at which |cross-correlation| peaks --
     i.e. how long the effect trails the cause in the recorded data.
  4. Per-scenario summary statistics for the report.

Usage:
    python correlation_lag_analysis.py \
        --wide-csv output/anchor_wide_final.csv \
        --out-dir output/analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# The causal chain pairs we designed the CAPL simulation around.
# (cause_signal, effect_signal, human-readable link description)
CAUSAL_PAIRS = [
    ("BMSflowRequest312", "VCFRONT_coolantFlowBatActual",
     "battery coolant-flow request -> thermal actual coolant flow"),
    ("BMSmaxPackTemperature", "VCFRONT_coolantFlowBatActual",
     "battery pack temperature -> thermal actual coolant flow"),
    ("BMSmaxPackTemperature", "CMP_speedRPM",
     "battery pack temperature -> compressor speed"),
    ("BMS_maxDischargePower", "DIR_torqueCommand",
     "battery max discharge power -> drive torque command"),
    ("BMSmaxPackTemperature", "BMS_maxDischargePower",
     "battery pack temperature -> battery power derate (intra-domain)"),
]

# Signals to include in the correlation matrix (continuous-valued only;
# enums/flags excluded because Pearson correlation is not meaningful there).
# Discrete/enum signals like BMS_state, BMS_contactorState, BMS_hvState are
# intentionally NOT listed here -- see hard_cutoff_event_analysis() and
# detect_state_transitions() below for the event-driven analysis approach
# used for those instead (Phase 5/6 addition).
CONTINUOUS_SIGNALS = [
    "BattBrickTempMax332",
    "BMSmaxPackTemperature",
    "BMSminPackTemperature",
    "BMSdissipation312",
    "BMSflowRequest312",
    "BMS_maxDischargePower",
    "BMS_maxRegenPower",
    "VCFRONT_coolantFlowBatActual",
    "VCFRONT_coolantFlowBatTarget",
    "CMP_speedRPM",
    "DIR_torqueCommand",
    "DIR_torqueActual",
]

RESAMPLE_PERIOD_S = 0.1  # 100ms common time base: coarse enough that every
                          # signal has at least one sample per bin except the
                          # 1s BMSthermal (forward-filled), fine enough to
                          # resolve the ~500ms thermal response delay.


def build_uniform_matrix(wide_df: pd.DataFrame) -> pd.DataFrame:
    """Resample the irregular wide table onto a uniform 100ms grid.

    Each signal column is forward-filled after taking the last value in each
    bin -- appropriate here because CAN signals are state-holding (the last
    transmitted value remains valid until the next frame).
    """
    df = wide_df.copy()
    df["time_bin"] = (df["timestamp_s"] // RESAMPLE_PERIOD_S) * RESAMPLE_PERIOD_S

    agg = df.groupby("time_bin").agg(
        {c: "last" for c in df.columns if c not in ("timestamp_s", "time_bin", "scenario")}
    )
    # scenario label: take the most common label in the bin (bins never span
    # a scenario boundary at 100ms resolution given scenarios are >=10s long)
    scen = df.groupby("time_bin")["scenario"].agg(lambda s: s.mode().iat[0])
    agg["scenario"] = scen

    full_index = np.arange(agg.index.min(), agg.index.max() + RESAMPLE_PERIOD_S / 2,
                           RESAMPLE_PERIOD_S)
    agg = agg.reindex(full_index)
    agg[["scenario"]] = agg[["scenario"]].ffill()
    signal_cols = [c for c in agg.columns if c != "scenario"]
    agg[signal_cols] = agg[signal_cols].ffill()

    agg.index.name = "time_s"
    return agg.reset_index()


def detect_state_transitions(uniform_df: pd.DataFrame, signal: str) -> pd.DataFrame:
    """Detect discrete state-change events for a categorical/enum-valued
    signal (e.g. BMS_contactorState, BMS_state) -- returns one row per
    transition, with the time and the before/after values.

    Why this exists separately from the continuous-signal correlation
    analysis above: Pearson correlation and cross-correlation lag are
    designed for continuous, roughly-stationary signals. A latching,
    one-way event like the hard cutoff (BMS_contactorState jumping from
    CLOSED to OPEN and staying there) produces a step function, not an
    oscillating or periodic signal -- computing a Pearson correlation
    against a step function is not meaningful (the "correlation" would
    mostly reflect how much of the signal happens to be before/after the
    single step, not any real linear relationship), and the very
    definition of cross-correlation lag (which searches for a periodic
    alignment across many cycles) does not apply to a single one-off
    event. Discrete event timestamps and time-differences between
    linked events are what should be reported instead, computed here.
    """
    if signal not in uniform_df.columns:
        return pd.DataFrame(columns=["time_s", "from_value", "to_value"])

    s = uniform_df[["time_s", signal]].dropna(subset=[signal]).reset_index(drop=True)
    changed = s[signal] != s[signal].shift(1)
    changed.iloc[0] = False  # the first sample is the initial state, not a "transition"
    transitions = s[changed].copy()
    transitions["from_value"] = s[signal].shift(1)[changed]
    transitions = transitions.rename(columns={signal: "to_value"})
    return transitions[["time_s", "from_value", "to_value"]].reset_index(drop=True)


def hard_cutoff_event_analysis(uniform_df: pd.DataFrame) -> pd.DataFrame:
    """Event-driven analysis of the hard-cutoff causal chain, replacing
    Pearson/cross-correlation for this discrete, one-way event.

    Reports, for each hard-cutoff event found in BMS_contactorState:
      - the time it was detected (transition INTO the OPEN state, value 1,
        confirmed from the DBC)
      - the time BMS_state transitioned to FAULT (value 6) -- expected to
        be simultaneous or very close to the contactor transition, per
        Battery_ECU.can's design (both driven from the same
        tmrTemperatureDerivedLogic cycle)
      - the time DIR_torqueCommand first reaches (numerically close to) 0
        after the cutoff, and the resulting delay -- this is the
        cross-domain response time of the drive domain to the hard
        cutoff, directly comparable to the ~1-2s design target for
        kHardCutoffTau
      - the time VCFRONT_coolantFlowBatActual (or another thermal signal)
        stops changing (freezes) after the cutoff, as a check that
        ThermalCtrl_ECU's freeze response is also captured
    """
    contactor_transitions = detect_state_transitions(uniform_df, "BMS_contactorState")
    # BMS_CTRSET_OPEN = 1, confirmed from the DBC (see Battery_ECU.can
    # design notes) -- NOT assumed from memory here either, this matches
    # the same value used throughout Battery_ECU.can / DriveInverter_ECU.can.
    cutoff_events = contactor_transitions[contactor_transitions["to_value"] == 1]

    records = []
    for _, event in cutoff_events.iterrows():
        cutoff_time = event["time_s"]
        record = {"hard_cutoff_time_s": cutoff_time}

        # BMS_state -> FAULT (value 6) timing
        state_transitions = detect_state_transitions(uniform_df, "BMS_state")
        fault_events = state_transitions[
            (state_transitions["to_value"] == 6) & (state_transitions["time_s"] >= cutoff_time - 1.0)
        ]
        if not fault_events.empty:
            fault_time = fault_events.iloc[0]["time_s"]
            record["bms_state_fault_time_s"] = fault_time
            record["bms_state_vs_contactor_delay_s"] = fault_time - cutoff_time
        else:
            record["bms_state_fault_time_s"] = None
            record["bms_state_vs_contactor_delay_s"] = None

        # DIR_torqueCommand: time to first reach near-zero after cutoff
        if "DIR_torqueCommand" in uniform_df.columns:
            after = uniform_df[uniform_df["time_s"] >= cutoff_time]
            near_zero = after[after["DIR_torqueCommand"].abs() <= 1.0]
            if not near_zero.empty:
                zero_time = near_zero.iloc[0]["time_s"]
                record["torque_zero_time_s"] = zero_time
                record["torque_response_delay_s"] = zero_time - cutoff_time
            else:
                record["torque_zero_time_s"] = None
                record["torque_response_delay_s"] = None

        # VCFRONT_coolantFlowBatActual: time it stops changing (freezes)
        # after the cutoff -- reported as the last timestamp at which it
        # was still observed to change, i.e. the freeze should happen at
        # essentially the same time as the contactor transition itself.
        if "VCFRONT_coolantFlowBatActual" in uniform_df.columns:
            thermal_transitions = detect_state_transitions(uniform_df, "VCFRONT_coolantFlowBatActual")
            after_cutoff_changes = thermal_transitions[thermal_transitions["time_s"] >= cutoff_time]
            if not after_cutoff_changes.empty:
                last_change_time = after_cutoff_changes.iloc[-1]["time_s"]
                record["thermal_last_change_time_s"] = last_change_time
                record["thermal_freeze_delay_s"] = last_change_time - cutoff_time
            else:
                record["thermal_last_change_time_s"] = cutoff_time
                record["thermal_freeze_delay_s"] = 0.0

        records.append(record)

    return pd.DataFrame(records)


def correlation_matrix(uniform_df: pd.DataFrame, signals: list[str]) -> pd.DataFrame:
    """Pearson correlation across the requested continuous signals."""
    present = [s for s in signals if s in uniform_df.columns]
    return uniform_df[present].corr(method="pearson")


def cross_correlation_lag(
    cause: np.ndarray,
    effect: np.ndarray,
    period_s: float,
    max_lag_s: float = 10.0,
) -> tuple[float, float]:
    """Return (best_lag_seconds, correlation_at_best_lag).

    Positive lag means the EFFECT trails the CAUSE by that many seconds --
    the physically meaningful direction for a causal chain. We only search
    non-negative lags because a negative "best lag" for a designed
    cause->effect pair would indicate either a modeling error or a spurious
    correlation, which the caller can detect by comparing against the
    zero-lag correlation we also report.
    """
    cause = np.asarray(cause, dtype=float)
    effect = np.asarray(effect, dtype=float)

    # de-mean to make the dot product a covariance estimate
    c = cause - np.nanmean(cause)
    e = effect - np.nanmean(effect)
    c = np.nan_to_num(c)
    e = np.nan_to_num(e)

    max_lag_steps = int(max_lag_s / period_s)
    best_lag = 0
    best_corr = -np.inf
    denom = (np.linalg.norm(c) * np.linalg.norm(e)) or 1.0

    for lag in range(0, max_lag_steps + 1):
        if lag == 0:
            corr = float(np.dot(c, e) / denom)
        else:
            # effect shifted back by `lag` steps aligns effect[t] with cause[t-lag]
            corr_num = float(np.dot(c[:-lag], e[lag:]))
            corr_den = (np.linalg.norm(c[:-lag]) * np.linalg.norm(e[lag:])) or 1.0
            corr = corr_num / corr_den
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    return best_lag * period_s, best_corr


def analyze(wide_csv: str, out_dir: str) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    wide_df = pd.read_csv(wide_csv)
    uniform = build_uniform_matrix(wide_df)
    uniform.to_csv(out_path / "uniform_100ms.csv", index=False)
    print(f"[analysis] uniform matrix: {uniform.shape}, saved to uniform_100ms.csv")

    # ---------- correlation matrices ----------
    results: dict = {"scenarios": {}}

    corr_full = correlation_matrix(uniform, CONTINUOUS_SIGNALS)
    corr_full.to_csv(out_path / "correlation_full.csv")
    print("[analysis] full-log correlation matrix saved.")

    for scen, group in uniform.groupby("scenario"):
        corr_s = correlation_matrix(group, CONTINUOUS_SIGNALS)
        safe_name = scen.replace("/", "_")
        corr_s.to_csv(out_path / f"correlation_{safe_name}.csv")

    # ---------- cross-correlation lag per causal pair ----------
    # max_lag_s is now adaptive: min(a generous absolute cap, ~40% of the
    # scope's own duration) rather than a fixed 10.0s for every scope.
    # A fixed 10s cap was fine for the short validation runs used earlier
    # in this project, but silently truncates the search for the real
    # Phase 1/2 scenarios (each 1200s long): several results in that
    # earlier run landed EXACTLY at 10.0s, which is the tell-tale sign of
    # hitting the search boundary rather than finding a genuine local
    # optimum -- not a real 10-second lag, just "the true answer is
    # somewhere past where we stopped looking." The 40% cap avoids
    # searching a lag longer than the data segment can meaningfully
    # support (correlating on very few overlapping samples at the tail
    # is not reliable either).
    ABSOLUTE_MAX_LAG_S = 120.0
    MIN_RELIABLE_ABS_CORR = 0.5  # threshold discussed and confirmed after
                                   # reviewing the first Phase 0-3 analysis
                                   # run: several "large lag" results (60-80s)
                                   # had |r| in the 0.05-0.44 range and were
                                   # judged not to reflect a genuine physical
                                   # relationship, just a coincidentally
                                   # higher correlation found somewhere in a
                                   # long search window. 0.5 is a reasonably
                                   # conservative cutoff for "worth reporting
                                   # as a real causal-chain finding" in this
                                   # analysis, not a universal statistical
                                   # standard.

    def adaptive_max_lag(n_samples: int) -> float:
        duration_s = n_samples * RESAMPLE_PERIOD_S
        return max(RESAMPLE_PERIOD_S, min(ABSOLUTE_MAX_LAG_S, duration_s * 0.4))

    def confidence_label(hit_boundary: bool, corr_at_best_lag: float) -> str:
        """Single source of truth for how a lag result should be read,
        combining both failure modes discovered while reviewing the first
        Phase 0-3 analysis run: hitting the adaptive search boundary (the
        true lag is beyond where the search stopped), and a low |r| even
        when the search did NOT hit the boundary (the "best" lag found is
        likely just a coincidental peak in a long search window, not a
        real physical relationship)."""
        if hit_boundary:
            return "LOW (hit search boundary)"
        if abs(corr_at_best_lag) < MIN_RELIABLE_ABS_CORR:
            return "LOW (weak correlation)"
        return "HIGH"

    lag_records = []
    for cause_sig, effect_sig, desc in CAUSAL_PAIRS:
        if cause_sig not in uniform.columns or effect_sig not in uniform.columns:
            print(f"[analysis] skip pair (missing signal): {cause_sig} -> {effect_sig}")
            continue

        # full log
        full_max_lag = adaptive_max_lag(len(uniform))
        lag_s, corr_at_lag = cross_correlation_lag(
            uniform[cause_sig].values, uniform[effect_sig].values,
            RESAMPLE_PERIOD_S, max_lag_s=full_max_lag)
        zero_lag_corr = float(uniform[[cause_sig, effect_sig]].corr().iloc[0, 1])
        hit_boundary = abs(lag_s - full_max_lag) < RESAMPLE_PERIOD_S / 2
        lag_records.append({
            "scope": "full_log",
            "cause": cause_sig,
            "effect": effect_sig,
            "description": desc,
            "best_lag_s": lag_s,
            "corr_at_best_lag": corr_at_lag,
            "corr_at_zero_lag": zero_lag_corr,
            "search_max_lag_s": full_max_lag,
            "hit_search_boundary": hit_boundary,
            "confidence": confidence_label(hit_boundary, corr_at_lag),
        })

        # per-scenario
        for scen, group in uniform.groupby("scenario"):
            if scen == "recovery_or_pretest":
                continue
            scen_max_lag = adaptive_max_lag(len(group))
            lag_s, corr_at_lag = cross_correlation_lag(
                group[cause_sig].values, group[effect_sig].values,
                RESAMPLE_PERIOD_S, max_lag_s=scen_max_lag)
            zero_lag_corr = float(group[[cause_sig, effect_sig]].corr().iloc[0, 1])
            hit_boundary = abs(lag_s - scen_max_lag) < RESAMPLE_PERIOD_S / 2
            lag_records.append({
                "scope": scen,
                "cause": cause_sig,
                "effect": effect_sig,
                "description": desc,
                "best_lag_s": lag_s,
                "corr_at_best_lag": corr_at_lag,
                "corr_at_zero_lag": zero_lag_corr,
                "search_max_lag_s": scen_max_lag,
                "hit_search_boundary": hit_boundary,
                "confidence": confidence_label(hit_boundary, corr_at_lag),
            })

    lag_df = pd.DataFrame(lag_records)
    lag_df.to_csv(out_path / "causal_lag_analysis.csv", index=False)
    print("[analysis] causal lag analysis saved (all results, including LOW confidence).")
    print(lag_df.to_string(index=False))

    high_confidence_df = lag_df[lag_df["confidence"] == "HIGH"].copy()
    high_confidence_df.to_csv(out_path / "causal_lag_analysis_HIGH_CONFIDENCE_ONLY.csv", index=False)
    print(f"\n[analysis] {len(high_confidence_df)}/{len(lag_df)} results are HIGH confidence "
          f"(|r|>={MIN_RELIABLE_ABS_CORR} and did not hit the search boundary) -- "
          f"saved separately to causal_lag_analysis_HIGH_CONFIDENCE_ONLY.csv. "
          f"Only these should be cited as genuine causal-chain lag findings; "
          f"the remaining rows in causal_lag_analysis.csv are kept for "
          f"completeness/debugging but should not be reported as real "
          f"response-time results.")
    if not high_confidence_df.empty:
        print(high_confidence_df[["scope", "description", "best_lag_s", "corr_at_best_lag"]]
              .to_string(index=False))

    # ---------- hard-cutoff event analysis (discrete, not correlation-based) ----------
    hard_cutoff_df = hard_cutoff_event_analysis(uniform)
    hard_cutoff_df.to_csv(out_path / "hard_cutoff_events.csv", index=False)
    if hard_cutoff_df.empty:
        print("[analysis] no hard-cutoff events found in this log "
              "(expected if the scenario sequence did not include Phase 3 "
              "/ any scenario reaching the 65C hard-cutoff threshold).")
    else:
        print(f"[analysis] hard-cutoff event analysis saved "
              f"({len(hard_cutoff_df)} event(s) found):")
        print(hard_cutoff_df.to_string(index=False))

    # ---------- per-scenario summary statistics ----------
    summary = []
    for scen, group in uniform.groupby("scenario"):
        row = {"scenario": scen, "n_samples": len(group),
               "duration_s": round(len(group) * RESAMPLE_PERIOD_S, 1)}
        for sig in ["BMSmaxPackTemperature", "BMSflowRequest312",
                     "VCFRONT_coolantFlowBatActual", "BMS_maxDischargePower",
                     "DIR_torqueCommand"]:
            if sig in group.columns:
                row[f"{sig}_min"] = round(float(group[sig].min()), 2)
                row[f"{sig}_max"] = round(float(group[sig].max()), 2)
        summary.append(row)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_path / "scenario_summary.csv", index=False)
    print("[analysis] scenario summary saved.")
    print(summary_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    analyze(args.wide_csv, args.out_dir)


if __name__ == "__main__":
    main()
