# Model3 CAN总线仿真项目 —— 使用文档

*[English version: README.md](README.md)*

以下路径均相对于项目根目录 `Model3/`：

```
Model3/
├── CANdb/                             # Model3_Battery.dbc、Model3_Drive.dbc、Model3_Thermal.dbc
├── Nodes/                             # CANoe/CAPL仿真节点（见第0节）
│   ├── Battery_ECU.can
│   ├── ThermalCtrl_ECU.can
│   ├── DriveInverter_ECU.can
│   ├── TestScenarios.can
│   ├── SafetyMonitor_ECU.can
│   ├── SafetyMonitor_FaultInjectionTest.can
│   ├── UDS_DiagnosticsTest.can
│   ├── DoIP_Gateway.can
│   └── EthTester_UdsValidation.can
├── Model3.cfg                         # CANoe工程文件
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
    ├── CANBusMinTest.slx             # Simulink模型（Distributed_Architecture、
    │                                  # Centralized_Architecture、Shared_Stimulus）
    ├── Verify_key_metrics.m          # 仿真后指标验证脚本
    ├── Model3_Battery.dbc
    ├── Model3_Drive.dbc
    └── Model3_Thermal.dbc
```

---

## 0. Nodes —— CANoe/CAPL仿真节点

### 依赖安装

Vector CANoe（本项目`.cfg`工程本身在CANoe中搭建并验证，需支持CAN与以太网双通道）。三份DBC（`CANdb/`）需挂载到CAN通道；以太网侧节点还需在Simulation Setup里挂载`DOIP`与`OSEK_TP`两个Node Layer DLL组件。

### `Nodes/`里有什么

这是整个项目的核心仿真层——下面文档记录的Python/LSTM/总线负载/延迟分析/Simulink各模块，要么消费这一层产出的`.asc`日志，要么复现这一层用CAPL实现的因果链逻辑。

**三个业务ECU节点**（实现核心因果链：电池异常→热管理响应→扭矩降额）：

- **`Battery_ECU.can`** —— 被动一阶热漂移(`kThermalTau=90s`)+主动异常线性爬升注入，双向对称冷/热软限降额，硬断保护（65℃阈值，200ms OPENING→OPEN过渡，Freeze Frame式信号冻结而非归零），模拟电源循环重置(`SimulatePowerCycle()`，由`Anomaly::RequestPowerCycle`触发)。同时承载UDS诊断服务栈：`0x19 ReadDTCInformation`（子功能0x02/0x04）、`0x14 ClearDiagnosticInformation`、`0x22 ReadDataByIdentifier`（5个DID，其中2个采用"诊断网关"模式——被动缓存其他ECU的总线广播来代查）、`0x7F`负响应（覆盖7种NRC场景）。已从裸帧诊断收发迁移到标准ISO-TP（CanTp）协议栈，以兼容DoIP网关（见下）。
- **`ThermalCtrl_ECU.can`** —— 冷却流量/压缩机响应状态机（三档控速，500ms响应延迟门控），监听总线`BMS_contactorState==1`（硬断）后冻结全部热管理信号。
- **`DriveInverter_ECU.can`** —— 根据`BMS_maxDischargePower`做扭矩软限跟随，硬断后按`kHardCutoffTau=0.4s`一阶指数衰减扭矩至近零。

**测试驱动模块**：

- **`TestScenarios.can`** —— CAPL Test Module，驱动约121.5分钟的四阶段自动化场景序列（Phase0正常基线/Phase1低温被动/Phase2高温被动软限/Phase3高温主动硬断），用于生成`Python_analysis`与`LSTM_Autoencoder`所需的`.asc`日志。
- **`UDS_DiagnosticsTest.can`** —— 独立Test Module，端到端验证`Battery_ECU.can`的UDS诊断栈（CAN侧直连），14个检查点覆盖完整DTC生命周期（硬断前后/电源循环后存续/`0x14`清除后）、全部5个DID、Freeze Frame（空/有内容）及负响应场景。

**独立安全监控节点**（参考ISO 26262思路的合理性监控，设计说明详见`SafetyMonitor_ISO26262_Reference.md`）：

- **`SafetyMonitor_ECU.can`** —— 第四个节点，与三个业务ECU物理/逻辑独立（避免共因失效），仅被动监听总线。三条规则各覆盖不同故障类别：**规则1**合理性检查（温度↔压缩机档位一致性，300ms容忍窗口应对正常响应滞后）；**规则4**通信超时监督（5条核心报文，超过各自周期3倍未收到即报警）；**规则5**跨域响应时序监控（硬断→扭矩指令衰减，阈值=`kHardCutoffTau × 8`≈3.2秒，直接复用`DriveInverter_ECU.can`已有时间常数而非拍脑袋数字）。
- **`SafetyMonitor_FaultInjectionTest.can`** —— 独立Test Module，针对三条规则各注入一次真实故障（伪造`ID227CMP_state`报文/抑制`ID312BMSthermal`广播/抑制扭矩衰减响应），验证每条规则在故障条件下确实报警，而不只是正常场景下保持沉默。

**DoIP网关/以太网诊断**（车载以太网扩展方向——通过以太网DoIP tester访问CAN侧诊断）：

- **`DoIP_Gateway.can`** —— 手写（不用`CCI_DoIP.cin`/`CCI_CanTP.cin`，两者若同时引入会因声明同名钩子函数冲突而编译失败）传输层网关，用底层`DoIP_DataReq`/`CanTpSendData`调用把以太网/DoIP侧的UDS请求转发给CAN侧的`Battery_ECU.can`并转发回响应。内置CanTp连接句柄过滤机制，避免CAN侧直连的诊断流量（如单独运行`UDS_DiagnosticsTest.can`）被误判为待转发响应。
- **`EthTester_UdsValidation.can`** —— 独立Test Module，逐字节复用`UDS_DiagnosticsTest.can`的14个检查点，但改为经`DoIP_Gateway`走以太网/DoIP路径发送（而非CAN侧直连），验证tester→网关→`Battery_ECU`→网关→tester完整往返链路。

另有一个CAN↔以太网**信号转发**网关（`CanEthSignalGateway.can`/`CanEthSignalReceiver.can`，14字节简化UDP载荷，非SOME/IP），被`delay_analysis/delay_analysis.py`的`Eth.asc`输入间接引用（见第4节），但其`.can`源文件未包含在本次`Nodes/`快照中。

### 如何运行

1. 在CANoe中打开`Model3.cfg`（或新建CAN 500kBaud工程，挂载`CANdb/`下三份DBC与`Nodes/`下全部`.can`文件，并为以太网节点新增以太网通道+`DOIP`/`OSEK_TP`两个Node Layer DLL组件）。
2. 选择目标Test Module作为当前Test Configuration——`TestScenarios.can`用于完整四阶段数据生成跑批，`UDS_DiagnosticsTest.can`/`SafetyMonitor_FaultInjectionTest.can`/`EthTester_UdsValidation.can`用于对应的专项验证跑批——启动测量。
3. 从Write窗口读取PASS/FAIL与违规告警输出（本项目不依赖CANoe自动化Test Report判定机制，该机制在本环境下被验证不可靠，详见`UDS_DiagnosticsTest.can`文件内注释）。
4. 导出CAN/以太网Logging Block为`.asc`，供`Python_analysis`、`bus_load_analysis`、`delay_analysis`下游使用。

### 已知问题

`Battery_ECU.can`内部两个独立、无同步机制的100ms `msTimer`（`tmrPowerCycleCheck`/`tmrTemperatureDerivedLogic`）相对触发顺序未定义——在特定时序巧合下，可能导致`SafetyMonitor_ECU.can`的规则1在一次模拟电源循环后短暂复现告警，尽管`ThermalCtrl_ECU.can`/`DriveInverter_ECU.can`本身的解冻逻辑工作正常。根因已完成理论分析（尚未经实测时间戳最终坐实），**记录为未修复的已知问题**（低优先级、影响面窄），详见`KnownIssue_ThermalCtrl_PowerCycle_Desync_Part2_CrossTimer.md`。

---

## 1. Python_analysis —— 跨域因果关系与时序分析

### 依赖安装

```bash
pip install cantools pandas numpy matplotlib
```

### 一键运行完整流水线

```bash
cd Python_analysis
python run_all.py --asc data/Model3_Scenarios.asc
```

依次执行 parse_asc → extract_anchor_signals → correlation_lag_analysis → visualize，所有产物输出到 `./output/`。默认DBC路径为 `data/Model3_Battery.dbc`、`data/Model3_Thermal.dbc`、`data/Model3_Drive.dbc`，默认锚点信号清单为 `data/anchor_signals.csv`。

### 分步运行

#### 1.1 `src/parse_asc.py` —— 解析.asc日志并解码

```bash
cd Python_analysis
python src/parse_asc.py --asc data/Model3_Scenarios.asc --out output/decoded_long.csv
```

完整参数：
```bash
python src/parse_asc.py \
    --asc data/Model3_Scenarios.asc \
    --battery-dbc data/Model3_Battery.dbc \
    --thermal-dbc data/Model3_Thermal.dbc \
    --drive-dbc data/Model3_Drive.dbc \
    --out output/decoded_long.csv \
    --scenarios-out output/scenario_windows.csv
```

默认使用流式解析（适合大文件/多小时日志）。文件较小（<200MB）时可加 `--in-memory` 使用内存解析：

```bash
python src/parse_asc.py --asc data/small_test.asc --out output/decoded_long.csv --in-memory
```

输出：长格式信号表 `decoded_long.csv`（timestamp_s, frame_id, message_name, signal_name, value, domain）+ 场景时间窗口表 `scenario_windows.csv`。

#### 1.2 `src/extract_anchor_signals.py` —— 提取锚点信号并转宽表

```bash
python src/extract_anchor_signals.py \
    --long-csv output/decoded_long.csv \
    --anchor-csv data/anchor_signals.csv \
    --scenario-csv output/scenario_windows.csv \
    --out output/anchor_wide.csv
```

`--long-csv`、`--scenario-csv`、`--out` 均为必填参数（`--anchor-csv` 有默认值）。

#### 1.3 `src/correlation_lag_analysis.py` —— 因果滞后与相关性分析

```bash
python src/correlation_lag_analysis.py \
    --wide-csv output/anchor_wide.csv \
    --out-dir output/analysis
```

两个参数均为必填。输出到 `output/analysis/`：

- `correlation_full.csv` / `correlation_<场景名>.csv` —— 全局与分场景皮尔逊相关矩阵
- `causal_lag_analysis.csv` —— 全部因果对滞后分析结果（含低置信度）
- `causal_lag_analysis_HIGH_CONFIDENCE_ONLY.csv` —— 仅高置信度结果，**建议仅引用此文件的结论**
- `hard_cutoff_events.csv` —— 硬断事件离散响应延迟分析
- `scenario_summary.csv` —— 分场景信号统计摘要
- `uniform_100ms.csv` —— 重采样后的100ms统一时间网格数据（供visualize.py使用）

#### 1.4 `check_thermal_data_integrity.py` —— 数据完整性校验

```bash
python check_thermal_data_integrity.py --input output/analysis/uniform_100ms.csv
```

可选参数：
```bash
python check_thermal_data_integrity.py --input output/analysis/uniform_100ms.csv --out findings.csv
```

在做LSTM训练或引用因果滞后结论前，建议先跑这一步，检测CAPL/CANoe环境已知的信号解码缺陷是否在本次仿真中出现。三种判定：**CLEAN**（可直接使用）、**ISOLATED, LIKELY OK**（≤5个孤立异常点，建议抽查）、**CORRUPTED**（大范围连续异常，不建议直接使用）。

#### 1.5 `src/visualize.py` —— 生成报告图表

```bash
python src/visualize.py --analysis-dir output/analysis --out-dir output/figures
```

两个参数均为必填，依赖 1.3 步的输出（读取 `output/analysis/uniform_100ms.csv` 等固定文件名，无独立参数控制输入文件名）。

输出（`output/figures/`）：
- `causal_chain_timeline.png` —— 核心因果链时间线图
- `correlation_heatmap.png` —— 锚点信号相关性热力图
- `lag_bars.png` —— 各因果对分场景滞后柱状图
- `hard_cutoff_delays.png` —— 硬断触发后各下游信号响应延迟

---

## 2. LSTM_Autoencoder —— 基于LSTM Autoencoder的异常检测

### 依赖安装

```bash
pip install torch numpy pandas matplotlib
```

### 流水线概览

```
uniform_100ms.csv
    │  Step 1: prepare_windows.py
    ▼
windows_out/  (train_windows.npy, eval_windows.npy, norm_stats.csv ...)
    │  Step 3: train.py（Step 2 model.py是模型定义，被import，不单独运行）
    ▼
checkpoints/model_latest.pt
    │  Step 4: evaluate.py
    ▼
eval_out/  (window_errors.csv, error_curve.png ...)
    │  补充可视化
    ▼
eval_out/per_feature_error_curves.png, heatmap_phase*.png
```

### Step 1: `prepare_windows.py` —— 数据准备

```bash
cd LSTM_Autoencoder
python prepare_windows.py --input uniform_100ms.csv --outdir windows_out
```

`--input` 建议指向 `Python_analysis/output/analysis/uniform_100ms.csv`（跨模块引用需自行拷贝或调整相对路径）。

可选参数（窗口长度/步长，单位100ms步数）：
```bash
python prepare_windows.py \
    --input uniform_100ms.csv \
    --outdir windows_out \
    --window-len 600 \
    --stride 100
```

功能：选取5个跨域锚点信号（BMSmaxPackTemperature、BMS_maxDischargePower、VCFRONT_coolantFlowBatActual、CMP_speedRPM、DIR_torqueCommand），仅用Phase0数据拟合Z-score标准化统计量（避免异常场景统计量泄漏进"正常"基线），按场景切分训练窗口（Phase0）与评估窗口（Phase1/2/3），场景边界不允许窗口跨越。

输出：`train_windows.npy`、`eval_windows.npy`、`eval_meta.csv`、`norm_stats.csv`、`feature_columns.txt`、`window_summary.txt`。**建议先查看 `window_summary.txt` 确认窗口数量合理，再进入训练。**

### Step 3: `train.py` —— 模型训练

（Step 2 `model.py` 是模型定义模块，被其他脚本import，不单独通过命令行运行）

首次训练：
```bash
python train.py --data-dir windows_out --epochs 50
```

完整参数：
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

继续训练已有checkpoint：
```bash
python train.py --data-dir windows_out --epochs 30 --resume checkpoints/model_latest.pt
```

设计上刻意不做自动早停——每轮固定epoch数跑完后停止，需人工查看 `loss_curve.png` 决定继续训练、调整超参数还是进入评估。

输出：`checkpoints/model_latest.pt`、`loss_curve.png`、`loss_history.csv`。

### Step 4: `evaluate.py` —— 模型评估

```bash
python evaluate.py --data-dir windows_out --checkpoint checkpoints/model_latest.pt --outdir eval_out
```

完整参数：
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

> **⚠️ 重要**：`--val-fraction`、`--block-size`、`--seed` 三个参数必须和训练时的值完全一致，否则Phase0基线会计算在模型训练时已见过的窗口上，导致基线误差被低估。

输出：`window_errors.csv`（每窗口重构误差）、`error_curve.png`（误差-时间曲线，标注场景边界与硬断触发时刻）、`per_feature_errors.csv`（按信号拆分误差）。

### 补充可视化（依赖evaluate.py的输出）

#### `plot_per_feature_error_curves.py` —— 分信号误差曲线

```bash
python plot_per_feature_error_curves.py --input eval_out/per_feature_errors.csv --outdir eval_out
```

纯重绘脚本，不需要模型/checkpoint。因为温度信号误差比其他4个信号大1-2个数量级，此脚本用5个独立子图+各自对数坐标轴，避免合并成单一标量后其余信号动态不可见的问题。

输出：`eval_out/per_feature_error_curves.png`

#### `plot_timestep_heatmap.py` —— 窗口内逐时间步误差热力图

```bash
python plot_timestep_heatmap.py --data-dir windows_out --checkpoint checkpoints/model_latest.pt --outdir eval_out
```

需要重新加载模型，对Phase1/2/3各挑一个代表性窗口，展示窗口内完整的逐时间步误差矩阵（而非压缩成单一标量），用于观察因果链滞后模式是否在重构误差中体现。

输出：`eval_out/heatmap_phase1_sample.png`、`heatmap_phase2_sample.png`、`heatmap_phase3_sample.png`、`heatmap_window_selection.csv`。

---

## 3. bus_load_analysis —— 总线负载与网络容量评估

### 依赖安装

```bash
pip install cantools pandas
```

### 流水线概览

```
                    ┌─ bus_load_analysis.py       （全量67报文理论扫描，发现数据局限）
DBC files ──┐       │
            ├───────┤
decoded_long.csv ───┤
            │       └─ bus_load_core_messages.py  （8核心报文，CAPL周期为准）
            │                    │
            │                    ├──→ bus_load_real_measurement.py （真实.asc周期交叉验证）
            │                    │
            │                    └──→ bus_load_sensitivity.py      （敏感度网格扫描）
```

**运行顺序**：`bus_load_analysis.py` → `bus_load_core_messages.py` → `bus_load_real_measurement.py` / `bus_load_sensitivity.py`（后两者相互独立，但都依赖 `bus_load_core_messages.py` 的输出）。

### 3.1 `bus_load_analysis.py` —— 全量DBC理论扫描

```bash
cd bus_load_analysis
python bus_load_analysis.py --outdir bus_load_out
```

三个DBC路径参数均有默认值，如需自定义：
```bash
python bus_load_analysis.py \
    --battery-dbc ../Python_analysis/data/Model3_Battery.dbc \
    --thermal-dbc ../Python_analysis/data/Model3_Thermal.dbc \
    --drive-dbc ../Python_analysis/data/Model3_Drive.dbc \
    --outdir bus_load_out
```

功能：合并三份DBC全部报文（去重），按CAN 2.0A标准帧47位固定开销计算比特长度，给出无填充下界与+20%位填充上界。**会发现67个报文中45个缺少GenMsgCycleTime周期标注**（原始逆向DBC本身的数据局限，脚本打印警告而非静默忽略）。

输出：`all_messages.csv`、`periodic_messages_with_load.csv`、`aperiodic_messages.csv`。

### 3.2 `bus_load_core_messages.py` —— 核心8报文分析（CAPL周期为准）

```bash
python bus_load_core_messages.py --outdir bus_load_out
```

功能：只分析CAPL仿真实际发送的8个核心报文，周期**以CAPL代码`setTimer()`的实际值为准，不采用DBC的GenMsgCycleTime**——其中两个报文（ID1D6DI_limits、ID227CMP_state）在DBC里完全没有周期标注，CAPL代码是唯一的周期定义来源。每一行输出都标注了对应CAPL源码位置，可追溯。

输出：`core_messages_bus_load.csv`（**后两个脚本均依赖此文件**）。

### 3.3 `bus_load_real_measurement.py` —— 真实数据交叉验证

```bash
python bus_load_real_measurement.py --long-csv ../Python_analysis/output/decoded_long.csv --outdir bus_load_out
```

`--long-csv` 为必填，指向 `parse_asc.py` 的输出（**不是**重采样后的 `uniform_100ms.csv`，因为后者已丢失逐帧真实时间戳）。

可选参数（列名，默认值已匹配本项目实际表头）：
```bash
python bus_load_real_measurement.py \
    --long-csv ../Python_analysis/output/decoded_long.csv \
    --time-col timestamp_s \
    --name-col message_name \
    --outdir bus_load_out
```

功能：按报文名分组，用首帧-末帧时间跨度计算真实平均周期，与CAPL定义周期做5%容差交叉比对。内置关键去重处理——`decoded_long.csv`是长表格式（一帧多信号对应多行），必须先按`(timestamp_s, frame_id)`去重，否则会按信号数重复计算帧到达次数，严重高估发送频率。

输出：`real_measured_periods.csv`。

### 3.4 `bus_load_sensitivity.py` —— 敏感度网格扫描

```bash
python bus_load_sensitivity.py --core-load-csv bus_load_out/core_messages_bus_load.csv --outdir bus_load_out
```

`--core-load-csv` 为必填，直接复用3.2步的输出（不重新计算，避免两处数字漂移）。

功能：以核心8报文真实负载为基线，扫描"新增N条报文、每条周期T"全参数网格（N=1–20，T∈{10,20,50,100,200,500,1000,2000}ms），新报文统一按最坏情况8字节DLC计算。同时给出"负载首次超过30%/50%阈值时的临界新增报文数"压缩摘要。**30%/50%为行业经验参考阈值，非强制标准**，脚本明确注明。

输出：`sensitivity_full_grid.csv`（完整160组网格）、`sensitivity_critical_points.csv`（临界点摘要）。

---

## 4. delay_analysis —— CAN-以太网端到端延迟分析

### 依赖安装

无第三方依赖，仅用Python标准库（`re`、`dataclasses`）。

### `delay_analysis.py`

> **注意**：该脚本**没有命令行参数**，输入文件名硬编码为当前目录下的 `CAN.asc` 和 `Eth.asc`。运行前请确保两份.asc文件与脚本在同一目录（本项目结构下即 `delay_analysis/` 文件夹内，已满足）。

```bash
cd delay_analysis
python delay_analysis.py
```

运行前准备：
- `CAN.asc` —— CANoe **CAN-only** Logging Block导出（Logging 3 → "CAN"文件夹），需包含 ID312BMSthermal（十进制786）和 ID252BMS_powerAvailable（十进制594）
- `Eth.asc` —— CANoe **Ethernet-only** Logging Block导出（Logging 2 → "Eth"文件夹），需包含 CanEthSignalGateway.can 发往 192.168.0.4:30500 的UDP转发帧

### 功能说明

独立解析CAN侧和以太网侧两份原始.asc日志，**不复用CAPL节点自己打印的Write窗口日志**，从两份日志各自的原始时间戳重新计算延迟——目的是产出第三方可验证的统计结果，而非简单转述CAPL自己算出的数字。

以太网帧解析**不依赖PCAP/scapy等外部库**，手动按字节偏移解析（目的MAC+源MAC+EtherType+IP头+UDP头+UDP负载），与本项目一贯坚持的"关键正确性问题手动核验"原则一致。CAN侧解码复用CAPL源码中已验证的factor/offset公式，逐字节手动移植。

**匹配方法**：以RawValue精确相等为主要依据，同值情况下取时间最近的CAN帧配对——文档中明确说明这是尽力而为、非绝对唯一保证的匹配方式（信号值连续多周期不变时无法进一步区分对应哪次发送），这是已知局限而非隐藏问题。

**延迟定义**：直接用两份.asc各自的时间戳相减（同一次测量、同一仿真时钟），而非依赖UDP负载内嵌的Timestamp字段。脚本额外报告内嵌字段的交叉核对结果，并解释了两者约0.5ms系统性差异的原因（CAPL侧整数毫秒截断，期望截断损失约0.5ms）——这是已排查确认的现象，非测量问题。

### 输出

结果全部打印到终端，无CSV/图片文件产出：

- 解析到的CAN帧数/以太网帧数（按信号分类计数）
- 匹配成功的CAN→以太网配对数，未匹配帧数及原因说明
- 每个信号（温度、功率）的独立统计段：物理值交叉核验、延迟统计（mean/median/min/max，ms）、内嵌时间戳交叉核对

---

## 5. simulink —— 分布式与集中式架构建模及对比

### 依赖安装

MATLAB（含Simulink和Stateflow，CAN通信积木依赖Vehicle Network Toolbox）。本模块无命令行流水线，在MATLAB/Simulink中交互式运行。

### `CANBusMinTest.slx` 包含什么

模型内包含两套并行架构，复现同一条因果链（电池异常→热管理响应→扭矩降额），共享同一外部激励源、同一套各域核心状态机逻辑、同一种Stateflow实现范式——唯一的变量是**域间数据如何传递**：

- **`Distributed_Architecture`**（分布式架构）—— 三个独立Stateflow Chart（Battery/Thermal/Drive），通过虚拟CAN总线（Pack/Transmit/Receive/Unpack）通信，各域按自己的采样周期读取总线。
- **`Centralized_Architecture`**（集中式架构）—— 单一Stateflow Chart，AND并行分解出三个分支（`ExecutionOrder` 1/2/3），域间数据通过Local变量共享、零通信延迟，对应中央计算平台的单一执行节拍，而非域控制器拓扑。

### 如何运行

1. 在Simulink中打开 `CANBusMinTest.slx` 并运行仿真（两套架构在同一次仿真中同步执行）。
2. 运行 `Verify_key_metrics.m` 校验仿真输出与已知参考值（硬断`Opening`状态持续时长、`bmsContactorState`在两种架构下的触发时刻）。

### 核心结论

- **状态机逻辑正确性**：两种架构下`HardCutoff.Opening`持续时长均精确为200ms，`targetPower`稳态值完全一致（40.0000）——证明集中式架构的AND并行改造与10ms节拍参数换算未破坏原始逻辑。
- **响应确定性差异（本模块核心发现）**：11次独立重复仿真中，集中式架构的`bmsContactorState`（硬断触发信号）到达Thermal域的时刻**100%精确复现于80.500s**（方差为零）；分布式架构同一信号的到达时刻则落在**0–110ms、10ms网格化**的延迟区间内，不仅更慢，而且**不可预测**。
- **延迟物理来源已通过控制变量法定位**：将求解器步长从10ms改为5ms，延迟量不变（排除仿真分辨率导致的假设）；将CAN Receive模块自身的采样周期从10ms改为100ms，延迟精确同步偏移（证实是接收端自身采样节拍、而非消息总线广播周期决定了延迟）。这将延迟的物理来源精确定位为任何离散事件驱动的分布式系统固有的同步开销，集中式架构通过单一执行序列从架构层面消除了这一开销。

### 已知局限

- Stateflow内嵌随机游走函数（`RandomWalkBoundedD`，Drive分支使用）在多次独立`sim()`调用间产生完全相同的随机序列——已排除MATLAB全局`rng`状态、chart初始化设置、模型级随机流重置参数等假设，但根本机制未查明。仅影响随机游走驱动的信号（`gCompressorRPM`、`gTorqueCommand`），**不影响**上述确定性结论。
- `Stateflow.Data.Props.Array.IsDynamic` 在建模过程中通过API设置后偶发未能持久生效，已有workaround但触发条件未完全查明。
- 1000ms周期的`gFlowRequest`信号链路存在与其他链路（0–110ms量级）不一致的延迟/量化现象（最高约1.92秒），已排查但未完全定位根因——判断为排查成本高于收益，未继续深挖。

---

## 跨模块引用提示

四个模块文件夹相互独立（无共享 `src/` 或公共库），部分脚本需要引用其他模块的产物，使用时请根据自己的实际路径调整（示例中的相对路径 `../Python_analysis/...` 仅供参考，以你本地实际目录为准）：

- `LSTM_Autoencoder/prepare_windows.py` 的 `--input` 需要 `Python_analysis` 产出的 `uniform_100ms.csv`
- `bus_load_analysis/bus_load_real_measurement.py` 的 `--long-csv` 需要 `Python_analysis` 产出的 `decoded_long.csv`
- `delay_analysis/delay_analysis.py` 的 `CAN.asc`/`Eth.asc` 是独立采集的CANoe Logging Block导出文件，与其他模块无产物依赖关系
- `simulink/CANBusMinTest.slx` 与 `Python_analysis/data/` 共用同一批DBC文件（复制了一份到`simulink/`供模型自身使用），除此之外自成一体，不依赖其他模块的产出
