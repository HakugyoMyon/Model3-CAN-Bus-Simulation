"""
plot_per_feature_error_curves.py
Model3 CAN simulation project -- LSTM Autoencoder, Step 4 supplement:
per-feature reconstruction error curves (addresses a real limitation in
error_curve.png)

Why this script exists
-----------------------
error_curve.png (evaluate.py's main output) plots ONE combined scalar per
window (mean squared error averaged across all 5 features together).
Reviewing per_feature_errors.csv side by side with that plot surfaced a
real problem, not just a cosmetic one: BMSmaxPackTemperature's error is
1-2 orders of magnitude larger than every other feature's (confirmed on
this project's actual eval run: temperature error reaches ~10^5, while
BMS_maxDischargePower tops out ~10^4, VCFRONT_coolantFlowBatActual ~10^3,
and CMP_speedRPM/DIR_torqueCommand stay under 30). Averaging all 5
features into one number means the combined curve is, in practice,
almost entirely a plot of the temperature error alone -- the other 4
signals' own dynamics (which is what the project's "cross-domain causal
chain" narrative is actually about) are effectively invisible in that
single combined curve, even though they ARE present and meaningful in
their own right.

This does NOT mean error_curve.png is wrong or should be discarded -- it
correctly answers "does the model detect that something is off" (the
combined/overall anomaly-detection question). This script answers a
different, complementary question: "what does EACH signal's own
reconstruction-error dynamic look like over time, on its own terms."

Design choice: 5 separate subplots (one per feature), sharing the time
x-axis, each with its OWN y-axis scale (log, since squared-error values
span orders of magnitude even within a single feature's own curve, e.g.
between the Phase0 baseline and an active anomaly). This deliberately
avoids the failure mode already discovered once in this project (the
first heatmap attempt): per-feature MIN-MAX normalization onto a shared
0-1 scale stretches even noise-level fluctuations to fill the whole
range, manufacturing apparent "responses" that aren't physically real.
Keeping each feature's own absolute (log-scaled) values, in its own
panel, avoids that trap while still making each signal's OWN time-shape
clearly visible regardless of how small it is relative to temperature.

Usage
-----
    python plot_per_feature_error_curves.py --input eval_out/per_feature_errors.csv --outdir eval_out

(Reads the per_feature_errors.csv that evaluate.py already produces --
no model/checkpoint needed, this is a pure re-plotting step.)

Output
------
    eval_out/per_feature_error_curves.png
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEATURE_NAMES = [
    "BMSmaxPackTemperature",
    "BMS_maxDischargePower",
    "VCFRONT_coolantFlowBatActual",
    "CMP_speedRPM",
    "DIR_torqueCommand",
]

HARD_CUTOFF_TRIGGER_TIME_S = 7107.8
SCENARIO_COLORS = {
    "Phase1_PassiveCold": "tab:blue",
    "Phase2_PassiveHotSoftLimit": "tab:orange",
    "Phase3_ActiveHotHardCutoff": "tab:red",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="eval_out/per_feature_errors.csv",
                         help="per_feature_errors.csv produced by evaluate.py")
    parser.add_argument("--outdir", default="eval_out")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.input)
    missing = [c for c in FEATURE_NAMES + ["scenario", "mid_time_s"] if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found in {args.input}: {missing}")

    scenarios = [s for s in SCENARIO_COLORS if s in df["scenario"].unique()]

    fig, axes = plt.subplots(len(FEATURE_NAMES), 1, figsize=(13, 3 * len(FEATURE_NAMES)),
                              sharex=True)

    for ax, feat in zip(axes, FEATURE_NAMES):
        for scen in scenarios:
            sub = df[df["scenario"] == scen].sort_values("mid_time_s")
            # log1p keeps zero-or-near-zero error values plottable on a log
            # axis (plain log would go to -inf at error=0, which does occur
            # for CMP_speedRPM/DIR_torqueCommand in some Phase0-like windows).
            ax.plot(sub["mid_time_s"], np.log1p(sub[feat]),
                    marker="o", markersize=3, linewidth=1.2,
                    color=SCENARIO_COLORS[scen], label=scen)

        ax.axvline(HARD_CUTOFF_TRIGGER_TIME_S, color="darkred", linestyle=":", linewidth=1.3)
        ax.set_ylabel(f"{feat}\nlog(1+MSE)", fontsize=8)
        ax.grid(alpha=0.3)

    axes[0].legend(loc="upper left", fontsize=8, ncol=3)
    axes[0].set_title(
        "Per-feature reconstruction error vs time (each feature its own log-scale y-axis)\n"
        "supplements error_curve.png -- that plot's combined score is dominated by "
        "BMSmaxPackTemperature (1-2 orders of magnitude larger than the other 4 features); "
        "this view keeps each signal's own dynamics visible on its own terms",
        fontsize=10)
    axes[-1].set_xlabel("time [s]")

    fig.tight_layout()
    outpath = os.path.join(args.outdir, "per_feature_error_curves.png")
    fig.savefig(outpath, dpi=130)
    plt.close(fig)

    print(f"[plot_per_feature] saved: {outpath}")

    # ---------------- print a quick magnitude-gap sanity summary ----------------
    print(f"\n[plot_per_feature] peak error per feature per scenario (for reference):")
    print(df.groupby("scenario")[FEATURE_NAMES].max().to_string())


if __name__ == "__main__":
    main()
