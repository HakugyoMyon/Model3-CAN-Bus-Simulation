"""
plot_timestep_heatmap.py
Model3 CAN simulation project -- LSTM Autoencoder, Step 4 supplement:
per-timestep reconstruction error heatmaps

Purpose
-------
error_curve.png (evaluate.py's main output) collapses each 60s window down
to ONE error scalar, which is the right view for the "does the model
detect the anomaly at all" question but throws away exactly the thing
that would show whether the LSTM has learned anything about TIME ORDER
within a window -- e.g. whether the causal chain's known lag pattern
(battery temperature moves first, drive torque responds several seconds
later) shows up as a visible lag in per-timestep reconstruction error,
not just in the raw signal values themselves (which was already
established by the earlier Python causal-lag analysis).

This script picks ONE representative window per scenario (Phase1/2/3),
keeps the FULL [T=600, F=5] per-timestep squared-error matrix (instead of
averaging it down to a scalar), and plots it as a heatmap: time within
the window on the x-axis, the 5 features on the y-axis, color = error
magnitude at that instant.

Design notes (learned from an earlier failed attempt, kept here so this
doesn't get re-broken by a future edit)
--------------------------------------------------------------------------
- Do NOT independently min-max normalize each feature's row. Tried this
  first; it stretches even noise-level fluctuations (a feature whose
  error only varies by <1% across the whole window) to fill the entire
  0-1 color range, visually manufacturing a "response" that isn't
  physically real. Confirmed via a numerical cross-check: the naive
  per-row-normalized version made VCFRONT_coolantFlowBatActual and
  CMP_speedRPM appear to react BEFORE BMSmaxPackTemperature, which
  contradicts the known causal direction (temperature is upstream).
- Instead: split the 5 features into two magnitude-based GROUPS and plot
  each group as its own subplot with its own shared log-scale color
  bar (log1p, so a true-zero error at some instant doesn't blow up).
  Within a group, features ARE genuinely comparable on the shared scale
  since they're grouped by having similar absolute error magnitudes to
  begin with (checked per-window, not assumed fixed across scenarios --
  see GROUP ASSIGNMENT below).
- The group split is determined PER SCENARIO/window from actual data
  (by each feature's peak error in that specific window), not hard-coded
  once from a single earlier sample -- a different scenario's dominant
  signal is not guaranteed to be the same one every time (e.g. Phase3's
  torque signal moves much more than Phase1/2's).

Usage
-----
    python plot_timestep_heatmap.py --data-dir windows_out --checkpoint checkpoints_v3/model_latest.pt --outdir eval_out

Output (written to --outdir)
------------------------------
    eval_out/heatmap_phase1_sample.png
    eval_out/heatmap_phase2_sample.png
    eval_out/heatmap_phase3_sample.png
    eval_out/heatmap_window_selection.csv   which window index/time range
                                             was used for each scenario,
                                             so the choice is documented
                                             and reproducible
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

FEATURE_NAMES = [
    "BMSmaxPackTemperature",
    "BMS_maxDischargePower",
    "VCFRONT_coolantFlowBatActual",
    "CMP_speedRPM",
    "DIR_torqueCommand",
]

HARD_CUTOFF_TRIGGER_TIME_S = 7107.8

# Manually chosen representative window START TIMES (seconds, global) per
# scenario -- picked to fall within each scenario's active
# rise/response period (not the flat post-settling tail), so the heatmap
# actually has interesting time-structure to show. See project discussion
# for why each was picked:
#   Phase1: ~120s into the cold hold, temperature still dropping steeply
#   Phase2: ~50s into the hot hold, temperature still ramping up
#   Phase3: window that straddles the actual hard-cutoff trigger instant
REPRESENTATIVE_WINDOW_START = {
    "Phase1_PassiveCold": 4800.0,
    "Phase2_PassiveHotSoftLimit": 5930.2,
    "Phase3_ActiveHotHardCutoff": 7100.4,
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
    return model


def per_timestep_error(model, window: np.ndarray, device: torch.device) -> np.ndarray:
    """window: [T, F]. Returns squared error, same shape [T, F] (NOT
    averaged over time, unlike evaluate.py's per-window scalar)."""
    with torch.no_grad():
        x = torch.from_numpy(window).float().unsqueeze(0).to(device)
        recon = model(x)
        sq_err = ((recon - x) ** 2).squeeze(0).cpu().numpy()
    return sq_err


def assign_groups(sq_err: np.ndarray):
    """Split the 5 features into two magnitude-based groups using each
    feature's peak error WITHIN THIS SPECIFIC WINDOW, so the grouping
    adapts per scenario rather than assuming one fixed split. Splits at
    the largest gap (in log space) between consecutive sorted peak
    magnitudes -- a simple, data-driven cut point rather than a fixed
    threshold that might not generalize across scenarios with very
    different dominant signals."""
    peak = sq_err.max(axis=0)  # [F]
    order = np.argsort(peak)  # ascending
    log_peak_sorted = np.log1p(peak[order])

    gaps = np.diff(log_peak_sorted)
    if len(gaps) == 0:
        split_at = 1
    else:
        split_at = np.argmax(gaps) + 1  # index into `order` where the big gap is

    low_group_idx = sorted(order[:split_at].tolist())
    high_group_idx = sorted(order[split_at:].tolist())

    # Degenerate case: everything landed in one group (e.g. all peaks
    # nearly identical) -- fall back to a fixed even split so the plot
    # still has two panels rather than one being empty.
    if len(low_group_idx) == 0 or len(high_group_idx) == 0:
        order_desc = np.argsort(peak)[::-1]
        high_group_idx = sorted(order_desc[:2].tolist())
        low_group_idx = sorted(order_desc[2:].tolist())

    return low_group_idx, high_group_idx


def plot_scenario_heatmap(sq_err: np.ndarray, scenario: str, window_start_global: float,
                           outpath: str):
    T = sq_err.shape[0]
    time_axis = np.arange(T) * 0.1

    low_idx, high_idx = assign_groups(sq_err)
    log_err = np.log1p(sq_err)

    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True,
                              gridspec_kw={"height_ratios": [len(high_idx), len(low_idx)]})

    for ax, idx_group, label in [(axes[0], high_idx, "larger-magnitude group"),
                                   (axes[1], low_idx, "smaller-magnitude group")]:
        sub = log_err[:, idx_group].T  # [n_in_group, T]
        im = ax.imshow(sub, aspect="auto", cmap="inferno",
                        extent=[time_axis[0], time_axis[-1], -0.5, len(idx_group) - 0.5],
                        origin="lower")
        ax.set_yticks(range(len(idx_group)))
        ax.set_yticklabels([FEATURE_NAMES[i] for i in idx_group])
        ax.set_title(f"{label} (shared log color scale within this panel only)", fontsize=9, loc="left")
        cbar = fig.colorbar(im, ax=ax, pad=0.01)
        cbar.set_label("log(1+sq.err)", fontsize=8)

        # mark the hard-cutoff trigger if it falls within this window's time range
        trigger_local = HARD_CUTOFF_TRIGGER_TIME_S - window_start_global
        if 0 <= trigger_local <= time_axis[-1]:
            ax.axvline(trigger_local, color="cyan", linestyle="--", linewidth=1.5)

    axes[1].set_xlabel("time within window [s]")
    trigger_local = HARD_CUTOFF_TRIGGER_TIME_S - window_start_global
    trigger_note = (f", hard-cutoff trigger at local t={trigger_local:.1f}s (cyan dashed line)"
                     if 0 <= trigger_local <= time_axis[-1] else "")
    fig.suptitle(f"Per-timestep reconstruction error -- {scenario}\n"
                 f"sample window: global t={window_start_global:.1f}s to {window_start_global+time_axis[-1]:.1f}s"
                 f"{trigger_note}",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="windows_out")
    parser.add_argument("--checkpoint", default="checkpoints/model_latest.pt")
    parser.add_argument("--outdir", default="eval_out")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.checkpoint, device)
    print(f"[heatmap] loaded checkpoint: {args.checkpoint}")

    eval_windows = np.load(os.path.join(args.data_dir, "eval_windows.npy"))
    eval_meta = pd.read_csv(os.path.join(args.data_dir, "eval_meta.csv"))

    selection_records = []

    for scenario, target_start in REPRESENTATIVE_WINDOW_START.items():
        sub = eval_meta[eval_meta["scenario"] == scenario].copy()
        sub["dist"] = (sub["start_time_s"] - target_start).abs()
        best_row = sub.sort_values("dist").iloc[0]
        window_idx = best_row.name  # index into eval_meta / eval_windows (row-aligned)

        window = eval_windows[window_idx]
        sq_err = per_timestep_error(model, window, device)

        outpath = os.path.join(args.outdir, f"heatmap_{scenario.lower()}_sample.png")
        plot_scenario_heatmap(sq_err, scenario, best_row["start_time_s"], outpath)

        print(f"[heatmap] {scenario}: window_idx={window_idx}, "
              f"start_time_s={best_row['start_time_s']:.1f}, "
              f"end_time_s={best_row['end_time_s']:.1f} -> {outpath}")

        selection_records.append({
            "scenario": scenario,
            "window_index": window_idx,
            "start_time_s": best_row["start_time_s"],
            "end_time_s": best_row["end_time_s"],
        })

    selection_path = os.path.join(args.outdir, "heatmap_window_selection.csv")
    pd.DataFrame(selection_records).to_csv(selection_path, index=False)
    print(f"[heatmap] window selection log saved: {selection_path}")


if __name__ == "__main__":
    main()
