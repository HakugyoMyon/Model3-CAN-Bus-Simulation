# Model3 CAN Bus Simulation — Usage Guide

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

Repository layout referenced below (paths are relative to the `Model3/` project root):

```
Model3/
├── CANdb/                             # Model3_Battery.dbc, Model3_Drive.dbc, Model3_Thermal.dbc
├── Nodes/                             # CANoe/CAPL simulation nodes (see section 0)
│   ├── Battery_ECU.can
│   ├── ThermalCtrl_ECU.can
│   ├── DriveInverter_ECU.can
│   ├── TestScenarios.can
│   ├── SafetyMonitor_ECU.can
│   ├── SafetyMonitor_FaultInjectionTest.can
│   ├── UDS_DiagnosticsTest.can
│   ├── DoIP_Gateway.can
│   └── EthTester_UdsValidation.can
├── Model3.cfg                         # CANoe project file
├── Python_analysis/
│   ├── data/
│   ├── src/                          # parse_asc.py, extract_anchor_signals.py,
│   │                                  # correlation_lag_analysis.py, visualize.py
│   ├── check_thermal_data_integrity.py
│   └── run_all.py
├── LSTM_Autoencoder/
│   ├── prepare_windows.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── plot_per_feature_error_curves.py
│   └── plot_timestep_heatmap.py
├── bus_load_analysis/
│   ├── bus_load_analysis.py
│   ├── bus_load_core_messages.py
│   ├── bus_load_real_measurement.py
│   └── bus_load_sensitivity.py
├── delay_analysis/
│   ├── delay_analysis.py
│   ├── CAN.asc
│   └── Eth.asc
└── simulink/
    ├── CANBusMinTest.slx             # Simulink model (Distributed_Architecture,
    │                                  # Centralized_Architecture, Shared_Stimulus)
    ├── Verify_key_metrics.m          # post-simulation verification script
    ├── Model3_Battery.dbc
    ├── Model3_Drive.dbc
    └── Model3_Thermal.dbc
```

---

## 0. Nodes — CANoe/CAPL Simulation Nodes

### Dependencies

Vector CANoe (this project's own `.cfg` was built and verified in CANoe with Vehicle Network Toolbox-equivalent CAN/Ethernet support). The three DBCs in `CANdb/` must be mounted on the CAN channel; the Ethernet nodes additionally require the `DOIP` and `OSEK_TP` Node Layer DLLs to be attached in Simulation Setup.

### What's in `Nodes/`

This is the primary CANoe/CAPL simulation this whole project is built around — the Python/LSTM/bus-load/delay/Simulink modules documented below all consume data this layer produces (`.asc` logs) or model the causal chain it implements in CAPL.

**Three business ECUs** (implement the core causal chain: battery anomaly → thermal response → torque derate):

- **`Battery_ECU.can`** — passive one-order thermal drift (`kThermalTau=90s`) + active anomaly injection (linear ramp), symmetric hot/cold soft-limit power derate, hard-cutoff protection (65°C threshold, 200ms OPENING→OPEN transition, Freeze-Frame-style signal freeze rather than zeroing), simulated power-cycle reset (`SimulatePowerCycle()`, triggered via `Anomaly::RequestPowerCycle`). Also hosts the UDS diagnostic service stack: `0x19 ReadDTCInformation` (sub-functions 0x02/0x04), `0x14 ClearDiagnosticInformation`, `0x22 ReadDataByIdentifier` (5 DIDs, including a diagnostic-gateway pattern for two DIDs owned by other ECUs — passively cached from their bus broadcasts), and `0x7F` negative responses (7 NRC scenarios). Migrated from raw-frame diagnostic handling to standard ISO-TP (CanTp) transport for DoIP-gateway compatibility (see below).
- **`ThermalCtrl_ECU.can`** — cooling-flow/compressor response state machine (three-tier compressor speed, 500ms response-delay gating), freezes all thermal signals on `BMS_contactorState==1` (hard cutoff observed via bus).
- **`DriveInverter_ECU.can`** — torque soft-limit tracking from `BMS_maxDischargePower`, plus hard-cutoff exponential torque decay (`kHardCutoffTau=0.4s`) to near-zero.

**Test drivers**:

- **`TestScenarios.can`** — CAPL Test Module driving the ~121.5-minute, four-phase automated scenario sequence (Phase0 normal baseline / Phase1 cold passive / Phase2 hot passive soft-limit / Phase3 hot active hard-cutoff) used to generate the `.asc` logs consumed by `Python_analysis` and `LSTM_Autoencoder`.
- **`UDS_DiagnosticsTest.can`** — standalone Test Module validating `Battery_ECU.can`'s UDS stack end-to-end over CAN; 14 checkpoints covering the full DTC lifecycle (pre/post hard-cutoff, post power-cycle persistence, post-`0x14` clearance), all 5 DIDs, Freeze Frame (empty and populated), and negative-response scenarios.

**Independent safety monitor** (ISO 26262-inspired plausibility monitoring — see `SafetyMonitor_ISO26262_Reference.md` for the design rationale):

- **`SafetyMonitor_ECU.can`** — a fourth node, physically and logically independent from the three business ECUs (avoids common-cause failure), passively listening to the bus only. Three rules, each covering a different fault-mode category: **Rule 1** plausibility check (temperature↔compressor-tier consistency, 300ms tolerance window against normal response lag); **Rule 4** communication-timeout supervision (5 core messages, alarms if not received within 3× each message's own period); **Rule 5** cross-domain response-time monitoring (hard-cutoff → torque-command decay, threshold = `kHardCutoffTau × 8` ≈ 3.2s, derived from `DriveInverter_ECU.can`'s own time constant rather than a hand-picked number).
- **`SafetyMonitor_FaultInjectionTest.can`** — standalone Test Module injecting one real fault per rule (forged `ID227CMP_state` frame / suppressed `ID312BMSthermal` broadcast / suppressed torque-decay response) to confirm each rule actually fires under fault conditions, not just stays silent during normal runs.

**DoIP gateway / Ethernet diagnostics** (car-network extension direction — CAN-side diagnostics reachable via a DoIP tester over Ethernet):

- **`DoIP_Gateway.can`** — hand-rolled (no `CCI_DoIP.cin`/`CCI_CanTP.cin`, both of which declare conflicting same-named hook functions if combined) transport-layer gateway using low-level `DoIP_DataReq`/`CanTpSendData` calls, forwarding UDS requests from the Ethernet/DoIP side to `Battery_ECU.can` on CAN and relaying responses back. Includes a CanTp-connection-handle filter so CAN-side-only diagnostic traffic (e.g. a direct `UDS_DiagnosticsTest.can` run) isn't mistakenly re-forwarded to Ethernet.
- **`EthTester_UdsValidation.can`** — standalone Test Module mirroring `UDS_DiagnosticsTest.can`'s 14 checkpoints byte-for-byte, sent over the Ethernet/DoIP path through `DoIP_Gateway` instead of directly on CAN — validates the full tester → gateway → `Battery_ECU` → gateway → tester round trip.

A further CAN↔Ethernet **signal-forwarding** gateway (`CanEthSignalGateway.can`/`CanEthSignalReceiver.can`, simplified 14-byte UDP payload, not SOME/IP) is referenced by `delay_analysis/delay_analysis.py`'s `Eth.asc` input (see section 4) but its `.can` source is not included in this snapshot of `Nodes/`.

### How to run

1. Open `Model3.cfg` in CANoe (or mount the three `CANdb/*.dbc` files and the `Nodes/*.can` files into a new CAN 500kBaud project, adding an Ethernet channel + `DOIP`/`OSEK_TP` Node Layer DLLs for the Ethernet nodes).
2. Pick the desired Test Module as the active Test Configuration — `TestScenarios.can` for the full 4-phase data-generating run, `UDS_DiagnosticsTest.can`/`SafetyMonitor_FaultInjectionTest.can`/`EthTester_UdsValidation.can` for the respective focused validation runs — and start the measurement.
3. Read PASS/FAIL and violation output from the Write window (this project does not rely on CANoe's automated Test Report verdicts, which were found unreliable in this environment — see the in-file comments in `UDS_DiagnosticsTest.can`).
4. Export CAN/Ethernet Logging Blocks as `.asc` for downstream consumption by `Python_analysis`, `bus_load_analysis`, and `delay_analysis`.

### Known issue

`Battery_ECU.can` internally uses two independent, unsynchronized 100ms `msTimer`s (`tmrPowerCycleCheck` / `tmrTemperatureDerivedLogic`) whose relative firing order is undefined by CAPL — under a narrow timing coincidence, this can cause `SafetyMonitor_ECU.can`'s Rule 1 to re-fire briefly right after a simulated power cycle, even though the underlying unfreeze logic in `ThermalCtrl_ECU.can`/`DriveInverter_ECU.can` itself works correctly. Root cause is analyzed (not yet confirmed against timestamped evidence) and **recorded as an open, unfixed issue** — low priority, narrow impact — in `KnownIssue_ThermalCtrl_PowerCycle_Desync_Part2_CrossTimer.md`.

---

## 1. Python_analysis — Cross-Domain Causal & Lag Analysis

### Dependencies

```bash
pip install cantools pandas numpy matplotlib
```

### One-shot pipeline

```bash
cd Python_analysis
python run_all.py --asc data/Model3_Scenarios.asc
```

Runs parse_asc → extract_anchor_signals → correlation_lag_analysis → visualize in sequence; all outputs go to `./output/`. Default DBC paths are `data/Model3_Battery.dbc` / `data/Model3_Thermal.dbc` / `data/Model3_Drive.dbc`; default anchor signal list is `data/anchor_signals.csv`.

### Running steps individually

#### 1.1 `src/parse_asc.py` — Parse and decode the .asc log

```bash
cd Python_analysis
python src/parse_asc.py --asc data/Model3_Scenarios.asc --out output/decoded_long.csv
```

Full options:
```bash
python src/parse_asc.py \
    --asc data/Model3_Scenarios.asc \
    --battery-dbc data/Model3_Battery.dbc \
    --thermal-dbc data/Model3_Thermal.dbc \
    --drive-dbc data/Model3_Drive.dbc \
    --out output/decoded_long.csv \
    --scenarios-out output/scenario_windows.csv
```

Streaming parsing is the default (suited to large / multi-hour logs). For smaller files (<200MB), add `--in-memory` to use the in-memory parser instead:

```bash
python src/parse_asc.py --asc data/small_test.asc --out output/decoded_long.csv --in-memory
```

Output: long-format signal table `decoded_long.csv` (timestamp_s, frame_id, message_name, signal_name, value, domain) + scenario window table `scenario_windows.csv`.

#### 1.2 `src/extract_anchor_signals.py` — Extract anchor signals, pivot to wide format

```bash
python src/extract_anchor_signals.py \
    --long-csv output/decoded_long.csv \
    --anchor-csv data/anchor_signals.csv \
    --scenario-csv output/scenario_windows.csv \
    --out output/anchor_wide.csv
```

`--long-csv`, `--scenario-csv`, and `--out` are all required (`--anchor-csv` has a default).

#### 1.3 `src/correlation_lag_analysis.py` — Causal lag & correlation analysis

```bash
python src/correlation_lag_analysis.py \
    --wide-csv output/anchor_wide.csv \
    --out-dir output/analysis
```

Both parameters are required. Outputs go to `output/analysis/`:

- `correlation_full.csv` / `correlation_<scenario>.csv` — global and per-scenario Pearson correlation matrices
- `causal_lag_analysis.csv` — all causal-pair lag results (including LOW confidence)
- `causal_lag_analysis_HIGH_CONFIDENCE_ONLY.csv` — HIGH-confidence results only — **cite only this file's conclusions**
- `hard_cutoff_events.csv` — discrete response-delay analysis for hard-cutoff events
- `scenario_summary.csv` — per-scenario signal summary statistics
- `uniform_100ms.csv` — resampled 100ms uniform grid (consumed by visualize.py)

#### 1.4 `check_thermal_data_integrity.py` — Data integrity check

```bash
python check_thermal_data_integrity.py --input output/analysis/uniform_100ms.csv
```

Optional:
```bash
python check_thermal_data_integrity.py --input output/analysis/uniform_100ms.csv --out findings.csv
```

Recommended before LSTM training or citing any causal-lag conclusion — checks whether the known CAPL/CANoe signal-decoding defect reappeared in this simulation run. Three verdicts: **CLEAN** (safe to use as-is), **ISOLATED, LIKELY OK** (≤5 isolated flagged points, spot-check recommended), **CORRUPTED** (large contiguous anomaly range, do not use as-is).

#### 1.5 `src/visualize.py` — Generate report figures

```bash
python src/visualize.py --analysis-dir output/analysis --out-dir output/figures
```

Both parameters are required; depends on step 1.3's output (reads fixed filenames like `output/analysis/uniform_100ms.csv` — there is no separate flag to rename the inputs).

Outputs (`output/figures/`):
- `causal_chain_timeline.png` — core causal-chain timeline
- `correlation_heatmap.png` — anchor-signal correlation heatmap
- `lag_bars.png` — per-scenario causal-pair lag bar chart
- `hard_cutoff_delays.png` — post-hard-cutoff downstream response delays

---

## 2. LSTM_Autoencoder — LSTM Autoencoder Anomaly Detection

### Dependencies

```bash
pip install torch numpy pandas matplotlib
```

### Pipeline overview

```
uniform_100ms.csv
    │  Step 1: prepare_windows.py
    ▼
windows_out/  (train_windows.npy, eval_windows.npy, norm_stats.csv ...)
    │  Step 3: train.py  (Step 2 model.py is the model definition, imported not run directly)
    ▼
checkpoints/model_latest.pt
    │  Step 4: evaluate.py
    ▼
eval_out/  (window_errors.csv, error_curve.png ...)
    │  Supplementary plots
    ▼
eval_out/per_feature_error_curves.png, heatmap_phase*.png
```

### Step 1: `prepare_windows.py` — Data preparation

```bash
cd LSTM_Autoencoder
python prepare_windows.py --input uniform_100ms.csv --outdir windows_out
```

`--input` should point to `Python_analysis/output/analysis/uniform_100ms.csv` — since this crosses module folders, copy the file over or adjust the relative path yourself.

Optional (window length / stride, in 100ms steps):
```bash
python prepare_windows.py \
    --input uniform_100ms.csv \
    --outdir windows_out \
    --window-len 600 \
    --stride 100
```

Function: selects 5 cross-domain anchor signals (BMSmaxPackTemperature, BMS_maxDischargePower, VCFRONT_coolantFlowBatActual, CMP_speedRPM, DIR_torqueCommand), fits Z-score normalization on Phase0 data only (to avoid leaking anomaly-period statistics into the "normal" baseline), and slices training windows (Phase0) and evaluation windows (Phase1/2/3) — windows never cross a scenario boundary.

Output: `train_windows.npy`, `eval_windows.npy`, `eval_meta.csv`, `norm_stats.csv`, `feature_columns.txt`, `window_summary.txt`. **Check `window_summary.txt` and confirm the window counts look reasonable before proceeding to training.**

### Step 3: `train.py` — Model training

(Step 2 `model.py` is a model-definition module imported by the other scripts — it is not run directly from the command line.)

First run:
```bash
python train.py --data-dir windows_out --epochs 50
```

Full options:
```bash
python train.py \
    --data-dir windows_out \
    --outdir checkpoints \
    --epochs 50 \
    --batch-size 16 \
    --hidden-size 32 \
    --num-layers 1 \
    --lr 1e-3 \
    --val-fraction 0.15 \
    --seed 0
```

Resume training an existing checkpoint:
```bash
python train.py --data-dir windows_out --epochs 30 --resume checkpoints/model_latest.pt
```

Deliberately not a one-click black box — trains a fixed number of epochs then stops; look at `loss_curve.png` and decide whether to resume, tune hyperparameters, or move on to evaluation.

Output: `checkpoints/model_latest.pt`, `loss_curve.png`, `loss_history.csv`.

### Step 4: `evaluate.py` — Evaluation

```bash
python evaluate.py --data-dir windows_out --checkpoint checkpoints/model_latest.pt --outdir eval_out
```

Full options:
```bash
python evaluate.py \
    --data-dir windows_out \
    --checkpoint checkpoints/model_latest.pt \
    --outdir eval_out \
    --val-fraction 0.15 \
    --block-size 20 \
    --seed 0 \
    --threshold-percentile 95.0
```

> **⚠️ Important**: `--val-fraction`, `--block-size`, and `--seed` **must exactly match** the values used during training — otherwise the Phase0 baseline will be computed on windows the model has already trained on, silently understating the baseline error.

Output: `window_errors.csv` (per-window reconstruction error), `error_curve.png` (error-vs-time curve, scenario boundaries and hard-cutoff trigger marked), `per_feature_errors.csv` (error broken out per signal).

### Supplementary visualizations (depend on evaluate.py's output)

#### `plot_per_feature_error_curves.py` — Per-feature error curves

```bash
python plot_per_feature_error_curves.py --input eval_out/per_feature_errors.csv --outdir eval_out
```

A pure re-plotting script, no model/checkpoint needed. Since the temperature signal's error is 1-2 orders of magnitude larger than the other 4 features, this uses 5 separate subplots with independent log-scale axes to keep every feature's own dynamics visible.

Output: `eval_out/per_feature_error_curves.png`

#### `plot_timestep_heatmap.py` — Per-timestep error heatmap

```bash
python plot_timestep_heatmap.py --data-dir windows_out --checkpoint checkpoints/model_latest.pt --outdir eval_out
```

Reloads the model and, for one representative window per scenario (Phase1/2/3), plots the full per-timestep error matrix (rather than a single collapsed scalar), to check whether the causal chain's known lag pattern is also visible in the reconstruction error itself.

Output: `eval_out/heatmap_phase1_sample.png`, `heatmap_phase2_sample.png`, `heatmap_phase3_sample.png`, `heatmap_window_selection.csv`.

---

## 3. bus_load_analysis — Bus Load & Network Capacity Assessment

### Dependencies

```bash
pip install cantools pandas
```

### Pipeline overview

```
                    ┌─ bus_load_analysis.py       (full 67-message theoretical scan, surfaces data gaps)
DBC files ──┐       │
            ├───────┤
decoded_long.csv ───┤
            │       └─ bus_load_core_messages.py  (8 core messages, CAPL-defined periods)
            │                    │
            │                    ├──→ bus_load_real_measurement.py (real .asc period cross-check)
            │                    │
            │                    └──→ bus_load_sensitivity.py      (sensitivity grid sweep)
```

**Run order**: `bus_load_analysis.py` → `bus_load_core_messages.py` → `bus_load_real_measurement.py` / `bus_load_sensitivity.py` (the last two are independent of each other, but both depend on `bus_load_core_messages.py`'s output).

### 3.1 `bus_load_analysis.py` — Full-DBC theoretical scan

```bash
cd bus_load_analysis
python bus_load_analysis.py --outdir bus_load_out
```

All three DBC path arguments have defaults; to override:
```bash
python bus_load_analysis.py \
    --battery-dbc ../Python_analysis/data/Model3_Battery.dbc \
    --thermal-dbc ../Python_analysis/data/Model3_Thermal.dbc \
    --drive-dbc ../Python_analysis/data/Model3_Drive.dbc \
    --outdir bus_load_out
```

Function: merges all messages across the three DBCs (de-duplicated), computes per-message bit length using the CAN 2.0A standard-frame 47-bit overhead, reports both an un-stuffed lower bound and a +20% stuffing upper bound. **Surfaces that 45 of 67 messages have no GenMsgCycleTime** — a data limitation of the original reverse-engineered DBC, flagged explicitly rather than silently ignored.

Output: `all_messages.csv`, `periodic_messages_with_load.csv`, `aperiodic_messages.csv`.

### 3.2 `bus_load_core_messages.py` — Core 8-message analysis (CAPL-defined periods)

```bash
python bus_load_core_messages.py --outdir bus_load_out
```

Function: analyzes only the 8 core messages this project's CAPL simulation actually transmits, using the period **defined in the CAPL code's `setTimer()` calls as ground truth, not the DBC's GenMsgCycleTime** — two of these messages have no DBC period at all, so the CAPL code is the only period definition that exists. Every output row cites the corresponding CAPL source line for traceability.

Output: `core_messages_bus_load.csv` (**both remaining scripts depend on this file**).

### 3.3 `bus_load_real_measurement.py` — Real-data cross-check

```bash
python bus_load_real_measurement.py --long-csv ../Python_analysis/output/decoded_long.csv --outdir bus_load_out
```

`--long-csv` is required and must point to `parse_asc.py`'s output (**not** the resampled `uniform_100ms.csv`, which has already lost the real per-frame timestamps this needs).

Optional (column names; defaults already match this project's actual headers):
```bash
python bus_load_real_measurement.py \
    --long-csv ../Python_analysis/output/decoded_long.csv \
    --time-col timestamp_s \
    --name-col message_name \
    --outdir bus_load_out
```

Function: groups by message name, computes the real average period from each message's own first-to-last timestamp span, cross-checks against the CAPL-defined period (5% tolerance). Includes a critical de-duplication step: `decoded_long.csv` is long-format (one row per signal, not per frame) — rows must be de-duplicated on `(timestamp_s, frame_id)` first, or frame arrivals get counted once per signal, badly overstating the real transmission frequency.

Output: `real_measured_periods.csv`.

### 3.4 `bus_load_sensitivity.py` — Sensitivity grid sweep

```bash
python bus_load_sensitivity.py --core-load-csv bus_load_out/core_messages_bus_load.csv --outdir bus_load_out
```

`--core-load-csv` is required and reuses step 3.2's output directly (not recomputed, to avoid the two numbers silently drifting apart).

Function: sweeps a full parameter grid of "N new messages at period T" against the core-8 baseline (N=1–20, T∈{10,20,50,100,200,500,1000,2000}ms), assuming worst-case 8-byte DLC for every new message (conservative). Also reports the critical "smallest N that first exceeds 30%/50%" per period as a condensed summary. **30%/50% are common industry rules of thumb, not a mandated standard** — explicitly noted as such.

Output: `sensitivity_full_grid.csv` (full 160-row grid), `sensitivity_critical_points.csv` (critical-point summary).

---

## 4. delay_analysis — CAN–Ethernet End-to-End Delay Analysis

### Dependencies

No third-party dependencies — standard library only (`re`, `dataclasses`).

### `delay_analysis.py`

> **Note**: This script **takes no command-line arguments** — input filenames are hardcoded to `CAN.asc` and `Eth.asc` in the current directory. Make sure both `.asc` files sit alongside the script before running (already the case in this project's `delay_analysis/` folder).

```bash
cd delay_analysis
python delay_analysis.py
```

Prerequisites:
- `CAN.asc` — CANoe **CAN-only** Logging Block export (Logging 3 → "CAN" folder), containing ID312BMSthermal (decimal 786) and ID252BMS_powerAvailable (decimal 594)
- `Eth.asc` — CANoe **Ethernet-only** Logging Block export (Logging 2 → "Eth" folder), containing CanEthSignalGateway.can's UDP forwarding frames to 192.168.0.4:30500

### What it does

Independently parses both raw `.asc` logs rather than trusting the CAPL nodes' own printed Write-window log lines — timestamps from both files (same simulation clock, same measurement run) are used to recompute the delay from scratch, producing a third-party-verifiable statistic rather than repeating numbers the CAPL code already printed.

Ethernet frame parsing uses **no external PCAP/scapy dependency** — manual byte-offset parsing (dest/src MAC + EtherType + IP header + UDP header + payload), consistent with this project's established practice of hand-verified manual decoding where correctness matters. CAN-side decoding reuses the exact factor/offset formulas already verified in the project's CAPL source, ported byte-for-byte.

**Matching method**: matches on exact RawValue equality, breaking ties by nearest-preceding-in-time — explicitly documented as a best-effort (not guaranteed-unique) match: when a signal value stays static for several consecutive cycles, the method cannot distinguish which specific cycle a given frame corresponds to. A known, stated limitation, not a hidden one.

**Delay definition**: computed by subtracting the two `.asc` files' own timestamps directly (same measurement run, same simulation clock) rather than trusting the UDP payload's embedded Timestamp field. The script separately reports a cross-check against that embedded field and explains the ~0.5ms systematic offset (an integer-millisecond truncation on the CAPL side, with an expected truncation loss of ~0.5ms) — a confirmed, understood artifact, not a measurement problem.

### Output

All results print to the terminal — no CSV or image files are produced:

- Parsed CAN/Ethernet frame counts, broken down by signal
- Matched CAN→Ethernet pair count, unmatched-frame count with explanation
- Per-signal (temperature, power) sections: physical-value cross-check, delay statistics (mean/median/min/max, ms), embedded-timestamp cross-check

---

## 5. simulink — Distributed vs. Centralized Architecture Modeling & Comparison

### Dependencies

MATLAB with Simulink and Stateflow (developed on MATLAB with Vehicle Network Toolbox for CAN communication blocks). No command-line pipeline — this module is run interactively inside MATLAB/Simulink.

### What's in `CANBusMinTest.slx`

The model contains two parallel architectures modeling the same causal chain (battery anomaly → thermal response → torque derate), sharing the same external stimulus source, the same core state-machine logic per domain, and the same Stateflow-based implementation style — the only variable between them is **how domains exchange data**:

- **`Distributed_Architecture`** — three independent Stateflow charts (Battery / Thermal / Drive), communicating over a virtual CAN bus (Pack/Transmit/Receive/Unpack), each domain reading the bus at its own sampling period.
- **`Centralized_Architecture`** — a single Stateflow chart with an AND-parallel decomposition into three branches (`ExecutionOrder` 1/2/3), sharing domain data via Local variables with zero communication delay, modeling a central-compute platform's single execution cadence instead of a domain-controller topology.

### How to run it

1. Open `CANBusMinTest.slx` in Simulink and run the simulation (both architectures execute in the same run).
2. Run `Verify_key_metrics.m` afterward to check the simulation output against known reference values (hard-cutoff `Opening` state duration, `bmsContactorState` trigger timing across both architectures).

### Key findings

- **State-machine correctness**: both architectures produce an identical, exact 200ms `HardCutoff.Opening` duration and an identical steady-state `targetPower` (40.0000) — confirming the centralized architecture's AND-parallel restructuring and 10ms-cadence parameter rescaling preserve the original logic exactly.
- **Response determinism — the core finding**: across 11 independent repeated simulation runs, the centralized architecture's `bmsContactorState` (hard-cutoff trigger) reaches the Thermal domain at an identical, fully reproducible **80.500s** every time (zero variance). The distributed architecture's same signal lands anywhere in a **0–110ms, 10ms-grid** delay window depending on the run — not just slower, but *unpredictably* so.
- **Root cause isolated via controlled variable testing**: varying the solver step size (10ms→5ms) left the delay unchanged (ruling out simulation resolution as the cause); changing the CAN Receive block's own sampling period (10ms→100ms) shifted the delay by exactly the same amount (confirming the receiving domain's own sampling cadence — not the message's bus broadcast period — is what determines the delay). This isolates the delay's physical source to an inherent synchronization cost of any sampled, discrete-event distributed architecture, one the centralized architecture's single execution sequence eliminates by design.

### Known limitations

- Stateflow's embedded random-walk function (`RandomWalkBoundedD`, used by the Drive branch) reproduces an identical random sequence across independent `sim()` calls — confirmed not caused by MATLAB's global `rng` state, chart initialization settings, or model-level random-stream reset parameters, but the root mechanism was not pinned down. This affects only the random-walk-driven signals (`gCompressorRPM`, `gTorqueCommand`); it does **not** affect the deterministic findings above.
- `Stateflow.Data.Props.Array.IsDynamic` intermittently failed to persist as set via the API during chart construction — workaround applied, trigger condition not fully understood.
- The 1000ms-period `gFlowRequest` signal chain shows delay/quantization behavior (up to ~1.92s) inconsistent with the 0–110ms pattern seen elsewhere; investigated but not fully root-caused — deprioritized as a low-value-for-effort side finding rather than pursued to completion.

---

## Cross-Module Path Notes

The module folders are independent (no shared `src/` or common library) — some scripts consume another module's output and their paths will need adjusting to your actual layout (the `../Python_analysis/...`-style relative paths above are illustrative, not guaranteed to match your setup):

- `LSTM_Autoencoder/prepare_windows.py`'s `--input` needs `uniform_100ms.csv` produced by `Python_analysis`
- `bus_load_analysis/bus_load_real_measurement.py`'s `--long-csv` needs `decoded_long.csv` produced by `Python_analysis`
- `delay_analysis/delay_analysis.py`'s `CAN.asc`/`Eth.asc` are independently captured CANoe Logging Block exports, with no output dependency on the other modules
- `simulink/CANBusMinTest.slx` shares the same three DBC files as `Python_analysis/data/` (copied into `simulink/` for the model's own use) but is otherwise self-contained — no dependency on any other module's output
