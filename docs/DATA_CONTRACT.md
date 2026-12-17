# EEG–fNIRS data contract

_Active measured-data, alignment, mask, geometry, and split rules. For native
dataset formats and source documentation see
[`DATASETS_DESCRIPTION.md`](DATASETS_DESCRIPTION.md). Full Sept–Nov 2026
migration logs and superseded cache histories are archived in
[`archive/20261203_legacy/DATA_CONTRACT.md`](archive/20261203_legacy/DATA_CONTRACT.md)._

## 1. Registered measured datasets

| Registry ID | Main task surface | EEG | fNIRS | Key boundary |
| --- | --- | --- | --- | --- |
| `eeg_fnirs_single_trial` | motor imagery; mental arithmetic | 200 Hz analysis view | released dual-wavelength intensity → canonical 10 Hz Hb | 29 subjects; preserve native trial/session identity |
| `refed` | continuous valence/arousal video response | released 64-ch EEG | released HbO/HbR (51 native positions) | native 1 Hz continuous `[2,30]` targets, not video classes (see frozen binary arousal view below) |
| `visual_cognitive_motivation` | RR/RF/FF/FR | 31 scalp channels (incl. A64/FCz) | released Oxy/Deoxy (paired `Exception Ch=0`) | reject `unknown`; `S06 Part1` remains excluded |
| `simultaneous_eeg_nirs` | n-back; word generation; DSR | 28 scalp channels (HEOG/VEOG auxiliary only) | released HbO/HbR (µM after cache conversion) | DSR is EEG-native Go/No-go; fNIRS is synchronized context |

- `croce_local_cache` is derived teacher evidence, not a fifth measured dataset.
- **REFED frozen binary arousal view** (`src/data/downstream_benchmark.py:refed_arousal_binary_targets`): derives low (`<=128`) vs. high (`>128`) arousal from each 30 s window's valid arousal mean, preserving partial-tail masks without replacing native continuous targets.
- Every analysis must preserve the canonical join identity tuple:
  `(dataset_id, subject_id, record_id/session_id, task_id, condition/event_id, window_start/window_end, modality_branch)`. Joins by array order alone are invalid.

## 2. fNIRS 协议与缓存版本

<a id="active-default-cache-baseline"></a>
### Active default cache baseline (measurement v6 / downstream v2)

本节描述通用读取器默认使用的历史缓存。复现原实验时沿用这些版本。
采用[新版 fNIRS 协议](#fnirs-um)的实验应显式指定[测量 v7 或下游 v3](#fnirs-cache-migration)。

Generic readers default to:
- **Measurement root**: `data/cache/physiology_semantic_clean_v6/` (measurement coordinates, schema `clean_eeg_fnirs_cache_v2`, processing `physiology_measurement_alignment_v5` / `none`).
- **Downstream input root**: `data/cache/physiology_downstream_v2/` (contract [`downstream_input_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/downstream_input_v2.yaml), producer `build_clean_eeg_fnirs_cache.py`).
- **Tak reconstruction cache default**: `v4` contract; **long-window S/O reader default**: verified `v3`.
- Legacy `clean_eeg_fnirs_cache_v1` is deprecated and rejected by current readers.

Key verified properties of `v6 / v2`:
- **Visual EEG repair**: native `Raw_EEG_channel_reference.xls` owns amplifier `A*` → electrode mapping (all 31 channels including `A64/FCz`); `Location.ced` joins by electrode name only. Old Visual v5 caches without `visual_raw_channel_identity_v2` are rejected by general EEG readers.
- **Visual Hb repair**: Hitachi `Exception Ch=1` marks device-excluded channels. Measurement `v6` physically retains only paired Oxy/Deoxy `Exception Ch=0` channels with valid support (channel counts vary across records; align by channel identity, never column index). Downstream `v2` applies one subject-level positive `subject_normalized_Hb` factor (target SD `0.025`, recorded in `normalization/<subject>.json`), and measurement Hb readers reject already-normalized downstream records.
- **REFED Hb in v6/v2**: retains all 51 channel identities without applying `fNIRS_reservations.csv`. These caches store REFED and Visual measurements in dataset-relative units. Visual downstream v2 has the additional scaling above.
- **Downstream windowing**: EEG is decoded from native voltage and bandpass-filtered 1–45 Hz at 200 Hz (`raw_with_ocular_artifact`, no EOG regression or window centering); Hb uses float64 `v5/none` 10 Hz (0.01–0.2 Hz), with the Visual scaling above. MI/MA/WG/n-back/Visual use `[-5, +25) s`; DSR uses `[0, 2) s`; REFED uses consecutive 30 s video windows with partial-tail masks. Report DSR and REFED metrics separately due to task/duration differences.

<a id="fnirs-um"></a>
### 2.1 新版 fNIRS 测量协议（2026-12-17 定稿）

四套数据的共同测量量为相对参考的氧合、脱氧血红蛋白浓度变化
$\Delta\mathrm{HbO},\Delta\mathrm{HbR}$，以 µM（µmol/L）表示。
保留设备、原始单位及证据等级。固定光程给出条件估计，不代表逐人实测光程。
原始发布格式与来源见[数据集说明](DATASETS_DESCRIPTION.md)。EEG 处理、事件对齐、任务窗口和分区沿用原合同。

| 数据集 | 进入测量缓存前的唯一换算 | 依据与限制 |
| --- | --- | --- |
| Single-Trial | 同位置 760/850 nm 光强 → 光密度 → 下式的修正 Beer–Lambert 定律（MBLL） | [OMLC 消光系数](https://omlc.org/spectra/hemoglobin/summary.html)，两波长均用 30 mm × 6 |
| REFED | 从六类导出中仅取设备 HbO/HbR，按 mM·cm 乘 $1000/18$ | 30 mm 源探距，三波长吸光度与逐光源系数复核支持厘米尺度。保留设备的光源差异，吸光度仅用于审计 |
| Visual | 从未做被试缩放的设备 Oxy/Deoxy 取值，按 mM·mm 乘 $1000/180$ | ETG-7100 设备资料及同型号布局支持的假设。CSV 未直接声明单位，30 mm 为名义间距，保留推定标记 |
| Simultaneous | 发布的 `oxy/deoxy` 字段有 `yUnit=mmol/L` 时乘 1000。已核实的 µM 数组原值复用 | 保留发布方的色团反演，不另外施加 DPF |

前三项使用差分光程因子 DPF = 6，对应有效光程 $L=18\,\mathrm{cm}=180\,\mathrm{mm}$。
对 Single-Trial，每个通道、每个波长的 $I_0$ 取整条记录有效、有限且为正的光强中位数。
矩阵 $E$ 的行依次对应 760、850 nm，列依次对应 HbO、HbR，单位为 $\mathrm{M}^{-1}\mathrm{cm}^{-1}$。

$$
D_\lambda=-\ln(I_\lambda/I_{0,\lambda}),\quad
E=\begin{bmatrix}586&1548.52\\1058&691.32\end{bmatrix},\qquad
\begin{bmatrix}\Delta\mathrm{HbO}\\\Delta\mathrm{HbR}\end{bmatrix}_{\mu\mathrm{M}}
=\frac{10^6}{18\ln 10} E^{-1}\begin{bmatrix}D_{760}\\D_{850}\end{bmatrix}.
$$

$\ln 10$ 处理自然对数光密度和十进制消光系数的差异。仅在光强入口执行 MBLL。
保留设备已发布的 Hb，不重复反演或再除以设备增益。单位或来源与表中条件不符时，保留原始身份并拒绝作为本协议的 µM 输入。

**处理顺序与有效性**

1. 用注册加载器按原始通道身份配对，保留探头、时钟和来源。先判断原始记录支持和恒定信号，
   再插值、换算及滤波。任一色团或所需波长缺失、无效，或原始 Hb 在记录内恒定时，成对排除该位置。
   数值插值不增加实测支持。Visual 仍按第 4 节校验原生时间轴。
2. REFED 用 `sub_id` 和 `ch-1` 至 `ch-51` 读取每人的 `fNIRS_reservations.csv`，
   标记 1 才可用，0 排除。保留 51 个位置身份，逐记录将被试标记与配对支持取交集。
   缺行、重复、通道错位或非二值标记均须拒绝。跨被试按位置报告有效人数。
   左右差值分析要求同一被试的对应两侧都有效，中线单列，常规分析保留单侧有效通道。
3. Visual 保留两文件一致且 `Exception Ch=0` 的有效对，以 Probe 和原始 CH 联合定位。
   延续 `S06 Part1` 排除。单个 Hb 位置失效不自动删除同位置 EEG。
4. 整条连续记录在发布数据采样率下进行三阶 Butterworth SOS 双向带通（0.01–0.2 Hz），
   然后按既有多相重采样规则统一为 10 Hz，保存 float64，再按任务切窗。维持
   `motion_method=none`，不启用 TDDR、全局均值扣除、分色团 Z-score 或 Visual 的被试目标 SD 缩放。
   任务参考、窗口 QC 和模型尺度属于后续处理，按第 5、7 节执行，模型缩放须保留逆变换。
5. 记录源文件、原始量与单位证据、转换矩阵或因子、适用的波长与光程假设、滤波和重采样参数、
   通道顺序及排除原因。保持时间支持、通道可用性、目标掩码和补齐掩码分离。

[单位与光源审计](../experiments/configs/physiology_semantic_tokenizer/fnirs_unit_audit_v1.yaml)、
[通道筛选复核](../experiments/configs/physiology_semantic_tokenizer/fnirs_refed_replication_v1.yaml)和
[四数据集 SD 核对](../experiments/configs/physiology_semantic_tokenizer/fnirs_sd_census_v1.yaml)
给出审计口径。保留结果见[光源复核](../experiments/runs/physiology_semantic_tokenizer/data_quality_audit/20261217_fnirs_unit_audit_v1/sources-2/summary.json)、
[通道复核](../experiments/runs/physiology_semantic_tokenizer/data_quality_audit/20261217_fnirs_refed_replication_v1/pilot-2/summary.json)和
[全量测量统计](../experiments/runs/physiology_semantic_tokenizer/data_quality_audit/20261217_fnirs_sd_census_v1/census-2/summary.json)。
分波长 DPF、0.1 Hz 低通及按光源重算均仅用于对照。

<a id="fnirs-cache-migration"></a>
### 2.2 缓存迁移范围

[生产合同](../experiments/configs/physiology_semantic_tokenizer/downstream_input_v3.yaml)指定两层输入。
`CleanPhysiologyCacheIndex` 显式传入 `data/cache/physiology_semantic_clean_v7`，
处理版本为 `physiology_measurement_alignment_v6`，运动校正为 `none`。
`DownstreamInputDataset` 显式传入 `data/cache/physiology_downstream_v3`。
下游直接引用测量层的 Hb 数值与配对掩码。两层 EEG 分别引用各自的旧版数组，按只读方式使用。
旧缓存、冻结配置、排除表和已完成实验原地保留。

通过 [原生产入口](../experiments/build_clean_eeg_fnirs_cache.py) 的
`--downstream-config` 指定上述合同，`--downstream-stage` 支持 `plan`、`pilot`、`build`、`verify`。
`build` 包含回读检查，`verify` 可单独复核。核验清单见下游目录的
[`verification.json`](../data/cache/physiology_downstream_v3/verification.json)，
逐记录核对见 `build_subjects.json`。库存中的 `S06 Part1` 保留全假 Hb 掩码，无可用样本。

迁移起点为已核验的 v6 测量值。Single-Trial 按原光强口径计算，允许使用
[全量核对实现](../experiments/scripts/fnirs_unit_audit.py)中的等价矩阵变换。仅在旧矩阵可逆、
光密度参考、配对支持和线性滤波一致且通过原光强回放核对时，将旧数组作为换算输入。
REFED 先核对原始 Hb 恒定对，再按身份筛选、缩放。Visual 从 v6 未归一化测量值缩放。
已带通的输入不再滤波。迁移清单保留 `S06 Part1` 的排除身份，统计时分开核对库存与可用记录。

| 依赖 | 采用新版协议时的处理 |
| --- | --- |
| [测量层](../src/data/clean_physiology_cache.py) | 重制 Single-Trial、REFED、Visual 的 Hb 数组。Simultaneous 已为 µM，经核验可复用。更新各记录单位、来源、配对掩码及清单，使用独立的处理版本。 |
| [下游输入](../src/data/downstream_input_cache.py) | 重建 Hb 引用、支持、记录清单和输入计划，直接复用新测量层的 Hb。移除 Visual v2 的 `fnirs_normalization` 依赖，不继承旧校准因子。保留原事件、标签、分区、窗口与依赖身份，复核通道映射、有效样本和评分分母。 |
| [窗口排除与训练尺度](../src/data/window_exclusions.py) | 按新支持与允许的训练分区重算受影响的 Hb 尺度、近恒定判据及相交窗口。既有 V3 排除表只服务原版本。独立 EEG 质控结果可复用，涉及联合窗口的索引须复核。 |
| [Tak 被试缓存 v4](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_subject_cache_v4.yaml) → [长窗 S/O v3](../experiments/configs/physiology_semantic_tokenizer/long_so_supervision_v3.yaml) | 仅在新分析需要相应产物时重建。更新受影响的 Hb 参考、尺度、有效位置及联合拟合，再生成观测、预测、残差、教师掩码和编译缓存。S/O v3 还继承 v2 的 Hb，换代时须替换这条输入。联合拟合生成的 EEG 分量也受影响。 |
| 其他衍生物 | 只有继续使用且依赖变化的 Hb、联合样本或训练统计时，才重新生成相应特征、目标、token 和模型输入。跨数据集共享统计涉及的全部使用方重新核验。独立原始数据、EEG 数组、事件时钟、标签、分区和几何模板无需重算。 |

[缓存读取器](../src/data/unified_physiology.py)与生产入口须识别同一代处理版本。
切换前逐记录核验换算只执行一次、有效对与原始身份一致、下游与测量层的有效 Hb 数值一致，
并核对未变化数组、时间支持和排除清单。禁止混合旧相对量、已归一化 Hb 与新版 µM 值。
受保护分区和历史实验仍遵守各自的访问与复现边界。

## 3. Signal branches & modeling coordinates

### 新 EEG 代理目标统一为 10 Hz — 2026-10-27

Subsequent SSM/shared-driver experiments unify EEG power proxy, shared driver,
and observation grid at **10 Hz** (executable contract
[`shared_driver_tak_10hz_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml),
shared transforms in `src/inference/observation_baselines.py`):
- Within each 90 s continuous native EEG window (`load_native_eeg_record`),
  apply 4th-order bidirectional Butterworth SOS bandpasses for 1–4, 4–8, 8–13,
  13–30, and 30–45 Hz, compute non-overlapping 100 ms mean-square power, take
  `log`, subtract the first 5 s reference, and apply fit-fold-only PCA and
  scales (`eeg_log_bandpower_10hz_v1`).
- 30 s targets slice the middle of the 90 s filtered support and re-reference;
  the last 100 ms Hb bin is excluded per contract.
- Optimization data terms scale standardized SSE by `dt / 0.25 s` (`0.4` at
  10 Hz) to preserve per-second weighting; reported NRMSE never includes this
  optimization weight.
- Higher output rate (10 Hz vs. historical 4 Hz) is an engineering estimator
  choice, not more independent samples or proof of physiological identifiability.

### 新 Hb 建模输入统一使用带通缓存 — 2026-10-27

[新版测量协议](#fnirs-um)沿用带通和时间支持规则，版本切换见[缓存迁移范围](#fnirs-cache-migration)。

For the existing v6 generation, Hb modeling, supervision, evaluation, and plotting read verified `v5/none`
bandpass caches through `src.data.unified_physiology.load_cached_fnirs_record`
(`unified_cached_fnirs_v1`):
- Reads float64 HbO/HbR on the 10 Hz grid, paired channel identities, and
  support masks (verifying 0.01–0.2 Hz bandpass; never silently falls back to
  raw MAT/CSV or repeats MBLL/filtering).
- Support masks override finite placeholder values; unsupported channels remain
  missing.
- Full-record offline preprocessing precedes windowing/masking, so cached-input
  models describe offline processed-feature completion rather than strict
  real-time or raw-sample-isolated causal prediction.
- `load_native_fnirs_record` is retained only for native-vs-processed audits,
  source verification, and explicit historical replay.

**Native fNIRS provenance rule**: every continuous target or derived cache must
retain `(source_family, source_path/record, native_rate_and_units, transformation_contract, model_coordinate, channel_identity)` before any fold scaling.

## 4. Time & event alignment (Timing repair v2)

Owned by `src/data/event_alignment.py` (`physiology_event_alignment_v2`):
- Physical clock drift is fitted within each offset segment on actual EEG ms;
  intervals spanning unverified offset jumps are excluded (including pre-event
  offsets).
- Single missing markers are matched only with label consistency; ambiguous,
  non-monotonic, or larger mismatches are rejected rather than truncated.
- Visual fNIRS signals and markers share native CSV `Time` and interpolate to a
  regular grid before filtering (gaps > 1.5 sample periods rejected).
- REFED retains its published 1 Hz annotation rate; EEG/fNIRS duration mismatch
  > 1 native fNIRS sample excludes the segment.
- Full-window offline encoding and strict-cutoff future prediction are distinct
  estimands and must never be conflated.

## 5. Masks & V3 dynamic-waveform QC exclusions

Keep mask concepts strictly separate: `valid_mask` (recorded support),
`channel/component_mask` (channel/pair availability), `target_valid_mask`
(observed target support), `padding_mask` (batch padding), and
`artifact/QC annotation` (diagnostic unless explicitly promoted). Never equate
zero, missing, excluded, and padded values.

**Downstream v3 的观测质量控制**。保留原计划中的样本身份和分区，使用
[原质控网格](../experiments/configs/physiology_semantic_tokenizer/tokenizer_observation_qc_census_v1.yaml)
的训练和验证记录、各探头 Hb 起点及不重叠 30 秒窗口。仅读取网格元数据。
在新配对掩码下，缺失位置不参与统计，其余位置仍可用。每个父窗用起始 5 秒均值作参考。
按数据集和位置，仅用训练数据汇总各记录的一、二阶矩，先在被试内等权平均记录，
再等权平均被试，取两色团方差均值的平方根作为配对尺度。Visual 位置包含 Probe 与 CH。
没有训练支持的位置保留缺失标记，仅检查恒定，不借用验证数据。

任一色团恒定或 SD 低于该尺度的 0.0001 倍时，标记该 30 秒位置窗。
联合旧表中独立的 EEG 工频标记，按两路各自的采样时钟剔除相交样本，同一 Visual 事件的探头同步处理。
尺度和标记保存于下游 `observation_qc.json`，`input_plan.json` 的 `qc_excluded_ids` 供读取器使用。
这些尺度仅用于质控，不改写测量值或代替模型训练尺度。

**Historical downstream v2 and S/O V3 operational QC exclusions**
([`v3_window_exclusions_v1.csv`](../src/data/assets/v3_window_exclusions_v1.csv)):
- Flag/exclude fully observed 30 s EEG electrode windows where 49–51 Hz
  accounts for > 50% of total one-sided FFT voltage energy;
- Exclude Hb windows with non-finite support, constant signal (`max == min`),
  or near-flat Hb (`SD < 1e-4 × frozen position scale`), keeping HbO/HbR paired;
- Downstream-v2 drops synchronized samples intersecting any marker; V3 S/O and
  G0 apply position-local exclusion in memory (`historical_replay=True` restores
  unfiltered historical denominators when explicitly requested).
- `cross masking` is not a frozen mask type and cannot be introduced without a
  versioned intervention contract.

## 6. Geometry

- Channel geometry sidecars are versioned template/projection metadata (useful
  for neighborhood adjacency, not individual 3D co-registration or exact mm
  distances). Missing geometry must stay visible; channel mirroring/copying is
  forbidden in primary benchmarks.
- **REFED planar layout**: [`refed_paper_layout_v1.json`](../src/data/assets/refed_paper_layout_v1.json)
  (`refed_paper_layout_2d_v1`, `z=0`, Hb sites at source–detector drawing
  midpoints) is extracted via `experiments/scripts/extract_refed_paper_layout.py`
  and passed explicitly via `geometry_root`.

## 7. Splits and protected data

### Current public-subject policy — 2026-09-17

- The legacy Single-Trial subject `24–29` project-wide embargo is **retired**
  for general public signal, event, geometry, and cache loading; all published
  subjects `01–29` are ordinary public inputs.
- Each experiment contract independently defines its own `train / validation / test`
  (and any protected) partition. Group strictly by subject and record/video/probe
  dependency; fit all normalizers, PCA, codebooks, and selections on the
  authorized fitting partition only.
- Note on unlabelled subject-level calibration (e.g., Tak subject cache / Visual
  v2 Hb scaling): when applied across public validation/test subjects without
  labels, it must be labeled explicitly as offline unlabelled subject adaptation,
  never strict zero-shot preprocessing.
- Historical comparison protocols retain their own protected-fold locks; file
  presence is never permission to dereference protected arrays.

## 8. Validation entrypoints

```bash
.venv/bin/python -m pytest -q \
  tests/test_dataset_registry.py \
  tests/test_unified_physiology.py \
  tests/test_event_alignment.py \
  tests/test_fnirs_standardization.py \
  tests/test_channel_geometry.py \
  tests/test_channel_adjacency.py
```
