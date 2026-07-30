#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize.py

Generate the report figures for the Model3 cross-domain causal-chain analysis:
  1. causal_chain_timeline.png -- the money shot: temperature, coolant flow,
     discharge power and torque on one shared time axis with scenario shading,
     visually demonstrating "battery anomaly -> thermal response -> torque derate"
  2. correlation_heatmap.png   -- Pearson correlation across anchor signals
  3. lag_bars.png              -- best cross-correlation lag per causal pair,
     per scenario

Usage:
    python visualize.py --analysis-dir output/analysis --out-dir output/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCENARIO_COLORS = {
    "Phase1_PassiveCold": "#bbdefb",
    "Phase2_PassiveHotSoftLimit": "#ffe0b2",
    "Phase3_ActiveHotHardCutoff": "#ffcdd2",
}

TIMELINE_PANELS = [
    ("BMSmaxPackTemperature", "Pack temp max [C]", "#d32f2f"),
    ("BMSflowRequest312", "BMS flow request [LPM]", "#f57c00"),
    ("VCFRONT_coolantFlowBatActual", "Coolant flow actual [LPM]", "#1976d2"),
    ("BMS_maxDischargePower", "Max discharge power [kW]", "#7b1fa2"),
    ("DIR_torqueCommand", "Torque command [Nm]", "#388e3c"),
    ("BMS_contactorState", "Contactor state (0=SNA..6=BLOCKED)", "#c2185b"),
]


def plot_timeline(uniform: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(len(TIMELINE_PANELS), 1, figsize=(14, 12),
                             sharex=True)
    # scenario shading spans
    scen_spans = []
    cur_scen = None
    start_t = None
    for _, row in uniform.iterrows():
        if row["scenario"] != cur_scen:
            if cur_scen in SCENARIO_COLORS:
                scen_spans.append((cur_scen, start_t, row["time_s"]))
            cur_scen = row["scenario"]
            start_t = row["time_s"]
    if cur_scen in SCENARIO_COLORS:
        scen_spans.append((cur_scen, start_t, uniform["time_s"].iloc[-1]))

    for ax, (sig, label, color) in zip(axes, TIMELINE_PANELS):
        for scen, t0, t1 in scen_spans:
            ax.axvspan(t0, t1, color=SCENARIO_COLORS[scen], alpha=0.6, zorder=0)
        if sig in uniform.columns:
            ax.plot(uniform["time_s"], uniform[sig], color=color, lw=1.2, zorder=2)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("time [s]")
    # scenario legend once, at the top
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.6)
               for c in SCENARIO_COLORS.values()]
    axes[0].legend(handles, list(SCENARIO_COLORS.keys()),
                   loc="upper left", fontsize=8, framealpha=0.9)
    fig.suptitle("Battery anomaly -> Thermal response -> Torque derate: full causal chain",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[visualize] wrote {out_path}")


def plot_heatmap(corr_csv: Path, out_path: Path) -> None:
    corr = pd.read_csv(corr_csv, index_col=0)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index, fontsize=8)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            v = corr.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=6.5,
                        color="white" if abs(v) > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Anchor signal correlation matrix (full log)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[visualize] wrote {out_path}")


def plot_lag_bars(lag_csv: Path, out_path: Path) -> None:
    lag_df = pd.read_csv(lag_csv)
    scenarios = ["Phase1_PassiveCold", "Phase2_PassiveHotSoftLimit",
                 "Phase3_ActiveHotHardCutoff"]
    lag_df = lag_df[lag_df["scope"].isin(scenarios)]
    pairs = lag_df["description"].unique()

    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.25
    x = np.arange(len(pairs))
    for i, scen in enumerate(scenarios):
        sub = lag_df[lag_df["scope"] == scen].set_index("description")
        vals = [sub.loc[p, "best_lag_s"] if p in sub.index else np.nan for p in pairs]
        corrs = [sub.loc[p, "corr_at_best_lag"] if p in sub.index else np.nan for p in pairs]
        confidences = [sub.loc[p, "confidence"] if p in sub.index else "HIGH" for p in pairs]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=scen)
        for bar, corr, confidence in zip(bars, corrs, confidences):
            if np.isnan(corr):
                continue
            label = f"r={corr:.2f}"
            if confidence != "HIGH":
                # Covers BOTH low-confidence failure modes uniformly: hit
                # the adaptive search boundary, or a weak correlation even
                # though the search did not hit its boundary (a
                # coincidental peak somewhere in a long search window is
                # not a genuine physical relationship either -- see
                # confidence_label()'s docstring in
                # correlation_lag_analysis.py for the reasoning).
                label += f"\n(LOW conf.:\n{confidence.split('(')[-1].rstrip(')')})"
                bar.set_hatch("//")
                bar.set_alpha(0.5)
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    label, ha="center", fontsize=6, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([p.replace(" -> ", "\n-> ") for p in pairs], fontsize=8)
    ax.set_ylabel("best cross-correlation lag [s]")
    ax.set_title("Cause->effect response lag per scenario\n"
                 "(hatched bars = LOW confidence: either hit the adaptive "
                 "search boundary, or |r| below the reliability threshold)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[visualize] wrote {out_path}")


def plot_hard_cutoff_timeline(hard_cutoff_csv: Path, out_path: Path) -> None:
    """Bar chart of the response delay for each downstream signal relative
    to the hard-cutoff trigger moment (BMS_contactorState reaching OPEN),
    read from hard_cutoff_events.csv (correlation_lag_analysis.py's
    event-driven analysis, not Pearson/cross-correlation -- see that
    module's docstring for why a discrete one-way event needs a different
    analysis approach than the continuous causal-chain signals).
    """
    if not hard_cutoff_csv.exists():
        print(f"[visualize] {hard_cutoff_csv} not found, skipping hard-cutoff plot.")
        return

    df = pd.read_csv(hard_cutoff_csv)
    if df.empty:
        print("[visualize] hard_cutoff_events.csv is empty (no hard-cutoff "
              "event in this log), skipping hard-cutoff plot.")
        return

    # One event expected per run (Phase 3 triggers exactly one); if there
    # happen to be more, plot each as its own group of bars.
    delay_cols = [c for c in df.columns if c.endswith("_delay_s")]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(delay_cols))
    width = 0.8 / max(len(df), 1)

    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[c] if pd.notna(row[c]) else np.nan for c in delay_cols]
        bars = ax.bar(x + i * width, vals, width,
                       label=f"event @ t={row['hard_cutoff_time_s']:.1f}s")
        for bar, c, v in zip(bars, delay_cols, vals):
            if pd.isna(v):
                # Explicitly mark "no value" rather than silently drawing
                # a bar of height 0, which would be visually
                # indistinguishable from a genuine zero-delay response.
                ax.text(bar.get_x() + bar.get_width() / 2, 0.05,
                        "N/A\n(not reached\nin this log)",
                        ha="center", va="bottom", fontsize=6, color="gray")

    ax.set_xticks(x + width * (len(df) - 1) / 2)
    ax.set_xticklabels([c.replace("_delay_s", "").replace("_", " ")
                         for c in delay_cols], fontsize=9, rotation=15)
    ax.set_ylabel("delay after hard-cutoff trigger [s]")
    ax.set_title("Hard-cutoff response delay by downstream signal\n"
                 "(0 = simultaneous with contactor OPEN transition)")
    ax.grid(axis="y", alpha=0.3)
    if len(df) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[visualize] wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    analysis = Path(args.analysis_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    uniform = pd.read_csv(analysis / "uniform_100ms.csv")
    plot_timeline(uniform, out / "causal_chain_timeline.png")
    plot_heatmap(analysis / "correlation_full.csv", out / "correlation_heatmap.png")
    plot_lag_bars(analysis / "causal_lag_analysis.csv", out / "lag_bars.png")
    plot_hard_cutoff_timeline(analysis / "hard_cutoff_events.csv", out / "hard_cutoff_delays.png")


if __name__ == "__main__":
    main()
