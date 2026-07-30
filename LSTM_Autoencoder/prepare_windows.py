"""
prepare_windows.py
Model3 CAN simulation project -- LSTM Autoencoder, Step 1: data preparation

Purpose
-------
Reads uniform_100ms.csv (already resampled to a uniform 100ms grid by the
existing analysis_project/src/parse_asc.py + extract_anchor_signals.py
pipeline), selects the LSTM feature subset, cleans a small number of
leading NaN rows, applies Z-score normalization (fit ONLY on Phase0 to
avoid leaking any anomaly-period statistics into the "what is normal"
baseline), and slices sliding windows for both the training split
(Phase0) and the evaluation splits (Phase1/2/3).

This script does NOT touch PyTorch or any model code -- it is a pure
data-prep step, run independently first so its output (window counts,
shapes, a couple of sanity plots) can be checked before any model
training happens.

Usage
-----
    python prepare_windows.py --input uniform_100ms.csv --outdir windows_out

Output (written to --outdir)
-----------------------------
    windows_out/
        train_windows.npy        float32 array [N_train, T, F]  (Phase0 only)
        eval_windows.npy         float32 array [N_eval,  T, F]  (Phase1+2+3)
        eval_meta.csv            per-eval-window metadata: scenario label,
                                  start_time_s, end_time_s (for plotting the
                                  reconstruction-error curve against known
                                  scenario boundaries later)
        norm_stats.csv           per-feature mean/std used for Z-score
                                  (fit on Phase0 only) -- the eval/inference
                                  script MUST reuse these exact values,
                                  never recompute its own
        feature_columns.txt      the exact feature list + column order,
                                  so downstream scripts never have to guess
        window_summary.txt       human-readable summary (counts, NaN
                                  handling, per-scenario window counts)
"""

import argparse
import os
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Feature selection: 5 continuous anchor signals spanning all 3 domains,
# confirmed with the user (battery / thermal / drive). Kept as a module-
# level constant (not a CLI flag) so every downstream script that needs
# to know "what are the LSTM features, in what order" imports the same
# single source of truth instead of each guessing/duplicating the list.
# ----------------------------------------------------------------------
FEATURE_COLUMNS = [
    "BMSmaxPackTemperature",        # battery domain
    "BMS_maxDischargePower",        # battery domain
    "VCFRONT_coolantFlowBatActual", # thermal domain
    "CMP_speedRPM",                 # thermal domain
    "DIR_torqueCommand",            # drive domain
]

TRAIN_SCENARIO = "Phase0_NormalOperation"
EVAL_SCENARIOS = [
    "Phase1_PassiveCold",
    "Phase2_PassiveHotSoftLimit",
    "Phase3_ActiveHotHardCutoff",
]

WINDOW_LEN_STEPS = 600   # 60 seconds at 100ms/step
STRIDE_STEPS = 100       # 10 seconds -- overlapping windows for more
                          # training samples than a non-overlapping cut
                          # would give (see project discussion: ~78
                          # non-overlapping windows from Phase0 vs 400+
                          # with this overlap).


def load_and_clean(input_path: str) -> pd.DataFrame:
    """Load uniform_100ms.csv and handle the small number of leading NaN
    rows found in the 5 feature columns (confirmed: 1-10 rows per column,
    all at the very start of the log, before that signal's message has
    been sent for the first time in the simulation -- a cold-start
    artifact of the simulation itself, not a data-quality problem with
    the resampling pipeline). Forward-fill is used rather than dropping
    rows: dropping would misalign the uniform 100ms time grid, which the
    windowing step below depends on being contiguous."""
    df = pd.read_csv(input_path)

    missing_cols = [c for c in FEATURE_COLUMNS + ["scenario", "time_s"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Expected columns not found in {input_path}: {missing_cols}")

    nan_before = df[FEATURE_COLUMNS].isna().sum()

    # Forward-fill first (handles the "signal not yet sent" cold start).
    # Backward-fill as a fallback ONLY for the pathological case where a
    # feature's very first value in the entire file is NaN (forward-fill
    # alone cannot repair that, since there is nothing earlier to carry
    # forward). Confirmed via the NaN counts checked with the user that
    # this only ever affects the first few rows of Phase0, never a run
    # of NaNs in the middle of the log.
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].ffill().bfill()

    nan_after = df[FEATURE_COLUMNS].isna().sum()
    if nan_after.sum() > 0:
        raise ValueError(
            f"NaNs remain after ffill/bfill, this should not happen given "
            f"the confirmed data profile -- investigate before proceeding:\n"
            f"{nan_after[nan_after > 0]}"
        )

    return df, nan_before


def compute_norm_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score stats fit ONLY on Phase0 (the training scenario). Fitting
    on the full log (including Phase1/2/3) would leak anomaly-period
    statistics -- e.g. Phase1's -20C excursion -- into what is supposed
    to represent 'normal', which would silently make anomalies look
    smaller/less surprising to the model than they should. This is the
    same data-leakage discipline already applied elsewhere in this
    project's Python pipeline (e.g. train/test separation for the
    causal-lag analysis)."""
    train_df = df[df["scenario"] == TRAIN_SCENARIO]
    if len(train_df) == 0:
        raise ValueError(f"No rows found for training scenario '{TRAIN_SCENARIO}'")

    stats = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean": [train_df[c].mean() for c in FEATURE_COLUMNS],
        "std": [train_df[c].std() for c in FEATURE_COLUMNS],
    })

    # Guard against a theoretically-possible zero-variance feature (would
    # produce a division-by-zero during normalization). Not expected given
    # the known signal behavior (all 5 features vary over Phase0), but
    # checked explicitly rather than assumed.
    zero_std = stats[stats["std"] == 0]
    if len(zero_std) > 0:
        raise ValueError(
            f"Zero-variance feature(s) found in Phase0, cannot Z-score "
            f"normalize: {zero_std['feature'].tolist()}"
        )

    return stats


def normalize(df: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Apply Z-score using the given (Phase0-fit) stats. Returns a new
    DataFrame with only the normalized feature columns plus time_s/scenario
    passed through unchanged, so downstream code can still slice/label by
    scenario after normalization."""
    out = df[["time_s", "scenario"]].copy()
    for _, row in stats.iterrows():
        col = row["feature"]
        out[col] = (df[col] - row["mean"]) / row["std"]
    return out


def slice_windows(df: pd.DataFrame, scenario_filter, window_len: int, stride: int):
    """Slide a fixed-length window across the rows matching scenario_filter
    (a single scenario name, or a list of scenario names to concatenate).
    Windows are NOT allowed to cross a scenario boundary when multiple
    scenarios are concatenated (e.g. Phase1 ending and Phase2 beginning) --
    each scenario's contiguous block is windowed independently and the
    results concatenated afterward, so a window can never contain a mix
    of two different Phases. This matters because a window straddling
    e.g. the Phase1->Phase2 transition would contain a large artificial
    jump (ambient temperature snapping from 25C back down... actually
    from -20C recovery back to 25C, then immediately to the Phase2 setup)
    that has nothing to do with either scenario's actual anomaly pattern,
    and would just add label-ambiguous noise to the eval set.

    Returns
    -------
    windows : np.ndarray, shape [N, window_len, F]
    meta    : list of dicts (scenario, start_time_s, end_time_s) per window,
              only meaningful/returned for the eval path (train windows
              don't need per-window metadata since they're all Phase0).
    """
    if isinstance(scenario_filter, str):
        scenario_list = [scenario_filter]
    else:
        scenario_list = list(scenario_filter)

    all_windows = []
    all_meta = []

    for scen in scenario_list:
        block = df[df["scenario"] == scen].reset_index(drop=True)
        n_rows = len(block)
        if n_rows < window_len:
            print(f"[prepare_windows] WARNING: scenario '{scen}' has only "
                  f"{n_rows} rows, shorter than window_len={window_len} -- "
                  f"skipping (0 windows from this scenario).")
            continue

        feature_arr = block[FEATURE_COLUMNS].values.astype(np.float32)
        time_arr = block["time_s"].values

        start = 0
        n_windows_this_scenario = 0
        while start + window_len <= n_rows:
            end = start + window_len
            all_windows.append(feature_arr[start:end])
            all_meta.append({
                "scenario": scen,
                "start_time_s": float(time_arr[start]),
                "end_time_s": float(time_arr[end - 1]),
            })
            n_windows_this_scenario += 1
            start += stride

        print(f"[prepare_windows] scenario '{scen}': {n_rows} rows -> "
              f"{n_windows_this_scenario} windows")

    if len(all_windows) == 0:
        raise ValueError(f"No windows produced for scenario_filter={scenario_filter} "
                          f"-- check window_len/stride against available row counts.")

    windows = np.stack(all_windows, axis=0)
    return windows, all_meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="uniform_100ms.csv",
                         help="Path to uniform_100ms.csv")
    parser.add_argument("--outdir", default="windows_out",
                         help="Output directory for prepared windows")
    parser.add_argument("--window-len", type=int, default=WINDOW_LEN_STEPS,
                         help="Window length in 100ms steps (default 600 = 60s)")
    parser.add_argument("--stride", type=int, default=STRIDE_STEPS,
                         help="Stride in 100ms steps (default 100 = 10s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print(f"[prepare_windows] loading {args.input} ...")
    df, nan_before = load_and_clean(args.input)
    print(f"[prepare_windows] loaded {len(df)} rows, scenarios: "
          f"{df['scenario'].value_counts().to_dict()}")

    print(f"[prepare_windows] NaN counts before ffill/bfill (feature columns only):")
    for col, count in nan_before.items():
        if count > 0:
            print(f"    {col}: {count} rows")

    print(f"[prepare_windows] fitting Z-score stats on '{TRAIN_SCENARIO}' only ...")
    stats = compute_norm_stats(df)
    print(stats.to_string(index=False))

    print(f"[prepare_windows] applying normalization to full dataframe ...")
    df_norm = normalize(df, stats)

    print(f"\n[prepare_windows] slicing TRAIN windows (scenario='{TRAIN_SCENARIO}') ...")
    train_windows, _ = slice_windows(df_norm, TRAIN_SCENARIO, args.window_len, args.stride)
    print(f"[prepare_windows] train_windows shape: {train_windows.shape}")

    print(f"\n[prepare_windows] slicing EVAL windows (scenarios={EVAL_SCENARIOS}) ...")
    eval_windows, eval_meta = slice_windows(df_norm, EVAL_SCENARIOS, args.window_len, args.stride)
    print(f"[prepare_windows] eval_windows shape: {eval_windows.shape}")

    # ---------------- write outputs ----------------
    train_path = os.path.join(args.outdir, "train_windows.npy")
    eval_path = os.path.join(args.outdir, "eval_windows.npy")
    meta_path = os.path.join(args.outdir, "eval_meta.csv")
    stats_path = os.path.join(args.outdir, "norm_stats.csv")
    features_path = os.path.join(args.outdir, "feature_columns.txt")
    summary_path = os.path.join(args.outdir, "window_summary.txt")

    np.save(train_path, train_windows)
    np.save(eval_path, eval_windows)
    pd.DataFrame(eval_meta).to_csv(meta_path, index=False)
    stats.to_csv(stats_path, index=False)
    with open(features_path, "w") as f:
        f.write("\n".join(FEATURE_COLUMNS) + "\n")

    with open(summary_path, "w") as f:
        f.write("Model3 LSTM Autoencoder -- window preparation summary\n")
        f.write("=" * 60 + "\n")
        f.write(f"Input file: {args.input}\n")
        f.write(f"Window length: {args.window_len} steps ({args.window_len * 0.1:.0f}s)\n")
        f.write(f"Stride: {args.stride} steps ({args.stride * 0.1:.0f}s)\n")
        f.write(f"Feature columns ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}\n\n")
        f.write(f"Train windows (scenario={TRAIN_SCENARIO}): {train_windows.shape}\n")
        f.write(f"Eval windows (scenarios={EVAL_SCENARIOS}): {eval_windows.shape}\n\n")
        f.write("Normalization stats (fit on Phase0 ONLY, reused for eval):\n")
        f.write(stats.to_string(index=False) + "\n\n")
        f.write("Per-scenario eval window counts:\n")
        eval_meta_df = pd.DataFrame(eval_meta)
        f.write(eval_meta_df["scenario"].value_counts().to_string() + "\n")

    print(f"\n[prepare_windows] === DONE ===")
    print(f"[prepare_windows] wrote:")
    print(f"    {train_path}")
    print(f"    {eval_path}")
    print(f"    {meta_path}")
    print(f"    {stats_path}")
    print(f"    {features_path}")
    print(f"    {summary_path}")
    print(f"\n[prepare_windows] Please check window_summary.txt and confirm the "
          f"train/eval window counts look reasonable before proceeding to model training.")


if __name__ == "__main__":
    main()