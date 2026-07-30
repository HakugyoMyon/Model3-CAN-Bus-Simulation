"""
evaluate.py
Model3 CAN simulation project -- LSTM Autoencoder, Step 4: evaluation

Loads a trained checkpoint (frozen, no further training) and runs it on
the Phase1/2/3 eval windows produced by Step 1. For each window, computes
ONE reconstruction-error scalar (per-window MSE, via the same
per_window_reconstruction_error() helper used nowhere else but here and
in model.py, so training and evaluation always agree on how "error" is
defined). Plots the resulting error curve against time, with each
scenario's known boundaries shaded, and overlays the two ground-truth
timestamps you already have from the earlier causal-lag/hard-cutoff
analysis (Phase1 start at 4680s, and the hard-cutoff trigger at 7107.8s
from hard_cutoff_events.csv) so the error curve's rises can be checked
against known events, not just eyeballed.

Also computes a training-set reference: reconstructs the (held-out, per
Step 3's block-based split) validation windows from Phase0 itself, giving
a "what does normal-on-normal error look like" baseline distribution to
compare the eval-window errors against, and to derive a threshold line
(default: the 95th percentile of that baseline) for visual reference on
the plot. This threshold is NOT used to make any automatic binary
anomaly/not-anomaly classification in this script -- per the project's
evaluation design, the goal is to see whether the error curve rises in
the right places, not to produce a precision/recall number from three
scenarios' worth of eval data.

Usage
-----
    python evaluate.py --data-dir windows_out --checkpoint checkpoints_v3/model_latest.pt --outdir eval_out

Output (written to --outdir)
------------------------------
    eval_out/window_errors.csv       one row per eval window: scenario,
                                      start_time_s, end_time_s,
                                      reconstruction_error
    eval_out/error_curve.png         reconstruction error vs time, shaded
                                      by scenario, with the Phase0-baseline
                                      threshold line and the hard-cutoff
                                      trigger time marked
    eval_out/per_feature_errors.csv  same but broken out per-feature (not
                                      just the combined scalar), useful for
                                      seeing WHICH signal drove a window's
                                      error up
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import LSTMAutoencoder

# Kept in sync with train.py's split_train_val default -- if you trained
# with a non-default --val-fraction/--block-size, pass matching values
# here via CLI so the Phase0 baseline is computed on the SAME held-out
# windows the model never trained on (using train-set windows for the
# baseline instead would understate normal-on-normal error, since the
# model has directly memorized some of those exact windows).
from train import split_train_val

FEATURE_NAMES = [
    "BMSmaxPackTemperature",
    "BMS_maxDischargePower",
    "VCFRONT_coolantFlowBatActual",
    "CMP_speedRPM",
    "DIR_torqueCommand",
]

# Known ground-truth event times (seconds), carried over from the
# project's earlier causal-lag/hard-cutoff analysis (hard_cutoff_events.csv
# and scenario_summary.csv) -- used only to draw reference lines on the
# plot for visual cross-checking, not read from those CSVs directly since
# this script does not assume they're present in --data-dir.
HARD_CUTOFF_TRIGGER_TIME_S = 7107.8
PHASE_BOUNDARIES = {
    "Phase1_PassiveCold": (4680.0, 5880.2),
    "Phase2_PassiveHotSoftLimit": (5880.2, 7080.4),
    "Phase3_ActiveHotHardCutoff": (7080.4, 7290.6),
}
SCENARIO_COLORS = {
    "Phase1_PassiveCold": "tab:blue",
    "Phase2_PassiveHotSoftLimit": "tab:orange",
    "Phase3_ActiveHotHardCutoff": "tab:red",
}


def load_model(checkpoint_path: str, device: torch.device) -> LSTMAutoencoder:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = LSTMAutoencoder(
        feature_size=checkpoint["feature_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"[evaluate] loaded checkpoint: {checkpoint_path} "
          f"(trained to epoch {checkpoint['epoch']}, "
          f"hidden_size={checkpoint['hidden_size']}, num_layers={checkpoint['num_layers']})")
    return model


def compute_errors(model: LSTMAutoencoder, windows: np.ndarray, device: torch.device,
                    batch_size: int = 32):
    """Returns (per_window_error [N], per_feature_error [N, F]) -- both
    computed in a single pass so the combined and per-feature numbers are
    guaranteed consistent with each other (per_window is just the mean of
    per_feature across the feature axis)."""
    model.eval()
    all_scalar = []
    all_per_feature = []

    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = windows[start:start + batch_size]
            batch_t = torch.from_numpy(batch).float().to(device)
            recon = model(batch_t)
            sq_err = (recon - batch_t) ** 2  # [batch, T, F]

            per_feature = sq_err.mean(dim=1)          # [batch, F] -- mean over time
            per_window = sq_err.mean(dim=(1, 2))       # [batch]    -- mean over time+feature

            all_scalar.append(per_window.cpu().numpy())
            all_per_feature.append(per_feature.cpu().numpy())

    return np.concatenate(all_scalar), np.concatenate(all_per_feature, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="windows_out",
                         help="Directory with eval_windows.npy / eval_meta.csv / train_windows.npy (Step 1 output)")
    parser.add_argument("--checkpoint", default="checkpoints/model_latest.pt",
                         help="Path to trained model checkpoint (Step 3 output)")
    parser.add_argument("--outdir", default="eval_out")
    parser.add_argument("--val-fraction", type=float, default=0.15,
                         help="MUST match the value used during training (Step 3), so the "
                              "Phase0 baseline is computed on windows the model never trained on")
    parser.add_argument("--block-size", type=int, default=20,
                         help="MUST match the value used during training (Step 3)")
    parser.add_argument("--seed", type=int, default=0,
                         help="MUST match the value used during training (Step 3)")
    parser.add_argument("--threshold-percentile", type=float, default=95.0,
                         help="Percentile of the Phase0 held-out baseline error used to draw "
                              "the reference threshold line on the plot")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[evaluate] device: {device}")

    model = load_model(args.checkpoint, device)

    # ---------------- Phase0 baseline (held-out val split, same as training) ----------------
    train_windows_all = np.load(os.path.join(args.data_dir, "train_windows.npy"))
    _, baseline_windows = split_train_val(
        train_windows_all, args.val_fraction, seed=args.seed, block_size=args.block_size
    )
    if baseline_windows is None or len(baseline_windows) == 0:
        raise ValueError(
            "No held-out Phase0 validation windows available for the baseline -- "
            "check --val-fraction/--block-size/--seed match what train.py used."
        )
    baseline_errors, _ = compute_errors(model, baseline_windows, device)
    threshold = float(np.percentile(baseline_errors, args.threshold_percentile))
    print(f"[evaluate] Phase0 held-out baseline: {len(baseline_windows)} windows, "
          f"mean_error={baseline_errors.mean():.4f}, "
          f"p{args.threshold_percentile:.0f}={threshold:.4f} (reference threshold line)")

    # ---------------- eval windows (Phase1/2/3) ----------------
    eval_windows = np.load(os.path.join(args.data_dir, "eval_windows.npy"))
    eval_meta = pd.read_csv(os.path.join(args.data_dir, "eval_meta.csv"))
    if len(eval_windows) != len(eval_meta):
        raise ValueError(
            f"eval_windows.npy has {len(eval_windows)} windows but eval_meta.csv has "
            f"{len(eval_meta)} rows -- these must correspond 1:1 (both from the same "
            f"Step 1 run). Re-run prepare_windows.py if they came from different runs."
        )

    scalar_errors, per_feature_errors = compute_errors(model, eval_windows, device)
    eval_meta = eval_meta.copy()
    eval_meta["reconstruction_error"] = scalar_errors
    eval_meta["mid_time_s"] = (eval_meta["start_time_s"] + eval_meta["end_time_s"]) / 2.0

    print(f"\n[evaluate] per-scenario reconstruction error summary:")
    print(eval_meta.groupby("scenario")["reconstruction_error"]
          .agg(["mean", "std", "min", "max"]).to_string())

    # ---------------- save CSVs ----------------
    errors_path = os.path.join(args.outdir, "window_errors.csv")
    eval_meta.to_csv(errors_path, index=False)

    per_feature_df = pd.DataFrame(per_feature_errors, columns=FEATURE_NAMES)
    per_feature_df.insert(0, "scenario", eval_meta["scenario"].values)
    per_feature_df.insert(1, "mid_time_s", eval_meta["mid_time_s"].values)
    per_feature_path = os.path.join(args.outdir, "per_feature_errors.csv")
    per_feature_df.to_csv(per_feature_path, index=False)

    # ---------------- plot ----------------
    fig, ax = plt.subplots(figsize=(13, 6))

    for scen, (t_start, t_end) in PHASE_BOUNDARIES.items():
        ax.axvspan(t_start, t_end, alpha=0.12, color=SCENARIO_COLORS[scen], label=f"{scen} (region)")

    for scen in PHASE_BOUNDARIES:
        sub = eval_meta[eval_meta["scenario"] == scen].sort_values("mid_time_s")
        ax.plot(sub["mid_time_s"], sub["reconstruction_error"],
                marker="o", markersize=3, linewidth=1.2,
                color=SCENARIO_COLORS[scen], label=f"{scen} (error)")

    ax.axhline(threshold, color="black", linestyle="--", linewidth=1,
               label=f"Phase0 held-out p{args.threshold_percentile:.0f} threshold ({threshold:.3f})")
    ax.axvline(HARD_CUTOFF_TRIGGER_TIME_S, color="darkred", linestyle=":", linewidth=1.5,
               label=f"hard-cutoff trigger (t={HARD_CUTOFF_TRIGGER_TIME_S}s, from hard_cutoff_events.csv)")

    ax.set_xlabel("time [s]")
    ax.set_ylabel("per-window reconstruction error (MSE, normalized feature space)")
    ax.set_title("LSTM Autoencoder reconstruction error vs time (Phase1/2/3 eval windows)\n"
                 "trained ONLY on Phase0 (normal) data -- model has never seen these windows")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    plot_path = os.path.join(args.outdir, "error_curve.png")
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)

    print(f"\n[evaluate] === DONE ===")
    print(f"[evaluate] wrote:")
    print(f"    {errors_path}")
    print(f"    {per_feature_path}")
    print(f"    {plot_path}")
    print(f"\n[evaluate] Please look at {plot_path}: does the error curve rise where the "
          f"known anomalies are (Phase1 cold derate, Phase2 hot soft-limit, and especially "
          f"the Phase3 hard-cutoff trigger marked with the dotted red line)? If a scenario's "
          f"error stays near the Phase0 baseline despite a real anomaly being present there, "
          f"that itself is a finding worth reporting (see per_feature_errors.csv for a possible "
          f"'which signal actually moved' explanation), not necessarily a bug.")


if __name__ == "__main__":
    main()
