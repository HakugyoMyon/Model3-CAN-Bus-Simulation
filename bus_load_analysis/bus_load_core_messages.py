#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bus_load_core_messages.py

Model3 CAN simulation project -- Simulink Direction 1, refined scope.

CONTEXT (per project discussion): an initial full-DBC scan
(bus_load_analysis.py) found that 45 of this project's 67 unique DBC
messages have NO GenMsgCycleTime attribute defined -- a data limitation
of the original reverse-engineered DBC (not something this project can
or should try to "fix" by guessing), confirmed to affect even messages
this project's own CAPL simulation treats as fixed-period (e.g.
ID1D6DI_limits / msgDIlimits, sent every 200ms per Battery_ECU.can's
own tmrDIlimits timer, yet absent from the DBC's periodic-message list
entirely).

DECISION: rather than analyze the full (partially-undefined) 67-message
DBC, or guess at periods for messages this project doesn't actually use,
this script analyzes ONLY the 8 messages this project's own CAPL
simulation actually transmits, using the CYCLE TIMES DEFINED IN THE
CAPL CODE ITSELF (via setTimer()) as ground truth -- not the DBC's
GenMsgCycleTime attribute, per the project's stated engineering-
consistency principle: the CAPL code is what actually runs in this
project's simulation, so it is the authoritative source, regardless of
what the DBC does or doesn't say. This keeps every number in this
analysis traceable back to a specific, verifiable line of this
project's own source code -- no external assumptions, no filled-in
guesses for messages never used here.

The 8 messages (all periodic sends confirmed via source-code review --
timers with NO output() call in their handler, e.g. tmrPowerCycleCheck/
tmrPassiveThermal/tmrAnomalyStep/tmrResponseTimeout, are internal-state-
only and do NOT transmit a message, and are correctly excluded):

    message           | source file            | timer                        | period(ms)
    ID212BMS_status    | Battery_ECU.can        | tmrTemperatureDerivedLogic    | 100
    ID332BattBrickMinMax| Battery_ECU.can       | tmrBrickMinMax                | 200
    ID312BMSthermal     | Battery_ECU.can       | tmrBMSthermal                 | 1000
    ID252BMS_powerAvailable | Battery_ECU.can   | tmrPowerAvailable             | 100
    ID1D6DI_limits      | Battery_ECU.can       | tmrDIlimits                   | 200
    ID241VCFRONT_coolant| ThermalCtrl_ECU.can   | tmrCoolant                    | 100
    ID227CMP_state       | ThermalCtrl_ECU.can  | tmrCMPstate                   | 200
    ID108DIR_torque      | DriveInverter_ECU.can| tmrTorque                     | 10

Any DBC-declared cycle time for these same messages, if present and
different from the above, is NOT used -- the CAPL timer values above
are the single source of truth for this analysis, per project decision.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cantools
import pandas as pd

CAN_STANDARD_FRAME_OVERHEAD_BITS = 47  # see bus_load_analysis.py for the
                                          # field-by-field derivation of
                                          # this constant (SOF+arbitration+
                                          # control+CRC+ACK+EOF+intermission)
BUS_BITRATE_BPS = 500_000
BIT_STUFFING_UPPER_BOUND_MARGIN = 0.20

# The 8 core messages this project's CAPL simulation actually transmits,
# with CAPL-code-confirmed periods (see module docstring table above --
# every value here traces to a specific setTimer() call, cited in the
# "capl_source" column of this script's own output for auditability).
CORE_MESSAGES = [
    {"name": "ID212BMS_status", "period_ms": 100,
     "capl_source": "Battery_ECU.can: setTimer(tmrTemperatureDerivedLogic, 100)"},
    {"name": "ID332BattBrickMinMax", "period_ms": 200,
     "capl_source": "Battery_ECU.can: setTimer(tmrBrickMinMax, 200)"},
    {"name": "ID312BMSthermal", "period_ms": 1000,
     "capl_source": "Battery_ECU.can: setTimer(tmrBMSthermal, 1000)"},
    {"name": "ID252BMS_powerAvailable", "period_ms": 100,
     "capl_source": "Battery_ECU.can: setTimer(tmrPowerAvailable, 100)"},
    {"name": "ID1D6DI_limits", "period_ms": 200,
     "capl_source": "Battery_ECU.can: setTimer(tmrDIlimits, 200) -- NOTE: "
                     "this message has NO GenMsgCycleTime in the DBC at all "
                     "(one of the 45 undocumented-period messages found in "
                     "the full-DBC scan); CAPL's 200ms is the only period "
                     "definition that exists anywhere for this message in "
                     "this project."},
    {"name": "ID241VCFRONT_coolant", "period_ms": 100,
     "capl_source": "ThermalCtrl_ECU.can: setTimer(tmrCoolant, 100)"},
    {"name": "ID227CMP_state", "period_ms": 200,
     "capl_source": "ThermalCtrl_ECU.can: setTimer(tmrCMPstate, 200) -- NOTE: "
                     "also absent from the DBC's periodic list, same "
                     "situation as ID1D6DI_limits above."},
    {"name": "ID108DIR_torque", "period_ms": 10,
     "capl_source": "DriveInverter_ECU.can: setTimer(tmrTorque, 10)"},
]


def load_dlc_lookup(dbc_paths: list[str]) -> dict[str, int]:
    """DLC (data length) is NOT something CAPL code redefines -- it's a
    DBC/message-format property this project's own msgXxx.dlc assignments
    in each on start block already match the DBC (confirmed during Step 8
    UDS work's static self-checks) -- so unlike cycle_time, DLC IS taken
    from the DBC here, not re-derived from CAPL."""
    lookup = {}
    for path in dbc_paths:
        db = cantools.database.load_file(path)
        for msg in db.messages:
            lookup[msg.name] = msg.length
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery-dbc", default="data/Model3_Battery.dbc")
    parser.add_argument("--thermal-dbc", default="data/Model3_Thermal.dbc")
    parser.add_argument("--drive-dbc", default="data/Model3_Drive.dbc")
    parser.add_argument("--outdir", default="bus_load_out")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dlc_lookup = load_dlc_lookup([args.battery_dbc, args.thermal_dbc, args.drive_dbc])

    rows = []
    for m in CORE_MESSAGES:
        name = m["name"]
        if name not in dlc_lookup:
            raise ValueError(f"{name} not found in any DBC -- cannot determine DLC. "
                              f"Check the message name matches exactly.")
        dlc_bytes = dlc_lookup[name]
        data_bits = dlc_bytes * 8
        total_bits_lower = CAN_STANDARD_FRAME_OVERHEAD_BITS + data_bits
        total_bits_upper = total_bits_lower * (1 + BIT_STUFFING_UPPER_BOUND_MARGIN)

        period_s = m["period_ms"] / 1000.0
        load_lower = (total_bits_lower / period_s) / BUS_BITRATE_BPS
        load_upper = (total_bits_upper / period_s) / BUS_BITRATE_BPS

        rows.append({
            "message": name,
            "period_ms": m["period_ms"],
            "dlc_bytes": dlc_bytes,
            "total_bits_lower": total_bits_lower,
            "total_bits_upper": round(total_bits_upper, 1),
            "load_fraction_lower_pct": load_lower * 100,
            "load_fraction_upper_pct": load_upper * 100,
            "capl_source": m["capl_source"],
        })

    df = pd.DataFrame(rows)
    total_lower = df["load_fraction_lower_pct"].sum()
    total_upper = df["load_fraction_upper_pct"].sum()

    print("[bus_load_core] Per-message load (core 8 messages, CAPL-defined periods):")
    print(df[["message", "period_ms", "dlc_bytes", "load_fraction_lower_pct",
              "load_fraction_upper_pct"]].to_string(index=False))
    print()
    print(f"[bus_load_core] TOTAL load, core messages only:")
    print(f"[bus_load_core]   lower bound (no stuffing): {total_lower:.3f}%")
    print(f"[bus_load_core]   upper bound (+20% stuffing margin): {total_upper:.3f}%")
    print()
    print(f"[bus_load_core] NOTE: this is the load contribution of ONLY the 8 messages")
    print(f"[bus_load_core] this project's CAPL simulation actually transmits -- NOT the")
    print(f"[bus_load_core] full vehicle bus, which has 67 unique messages total (59 more")
    print(f"[bus_load_core] beyond these 8, most without a usable period definition anywhere")
    print(f"[bus_load_core] in this project -- see bus_load_analysis.py's aperiodic_messages.csv).")

    out_csv = outdir / "core_messages_bus_load.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[bus_load_core] wrote: {out_csv}")


if __name__ == "__main__":
    main()
