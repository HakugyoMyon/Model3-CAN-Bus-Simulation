#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py -- one-shot pipeline entry point.

Runs the full analysis chain:
    .asc log -> decode -> anchor extraction -> correlation/lag analysis -> figures

Usage:
    python run_all.py --asc data/Model3_Scenarios.asc

All intermediate and final outputs go to ./output/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).parent / "src"


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asc", required=True, help="Path to the CANoe .asc log")
    parser.add_argument("--battery-dbc", default="data/Model3_Battery.dbc")
    parser.add_argument("--thermal-dbc", default="data/Model3_Thermal.dbc")
    parser.add_argument("--drive-dbc", default="data/Model3_Drive.dbc")
    parser.add_argument("--anchor-csv", default="data/anchor_signals.csv")
    args = parser.parse_args()

    py = sys.executable

    run([py, str(SRC / "parse_asc.py"),
         "--asc", args.asc,
         "--battery-dbc", args.battery_dbc,
         "--thermal-dbc", args.thermal_dbc,
         "--drive-dbc", args.drive_dbc,
         "--out", "output/decoded_long.csv"])

    run([py, str(SRC / "extract_anchor_signals.py"),
         "--long-csv", "output/decoded_long.csv",
         "--anchor-csv", args.anchor_csv,
         "--scenario-csv", "output/scenario_windows.csv",
         "--out", "output/anchor_wide.csv"])

    run([py, str(SRC / "correlation_lag_analysis.py"),
         "--wide-csv", "output/anchor_wide.csv",
         "--out-dir", "output/analysis"])

    run([py, str(SRC / "visualize.py"),
         "--analysis-dir", "output/analysis",
         "--out-dir", "output/figures"])

    print("\nPipeline complete. Outputs in ./output/")


if __name__ == "__main__":
    main()
