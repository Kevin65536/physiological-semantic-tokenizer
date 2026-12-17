# 共享合同与生理表征实验配置

本目录保留共用的测量和动力学合同、第二章封存配置，以及早期回放所需的文件。
第一章使用[独立融合工作区](../../README.md#fusion)。实验判断见[项目状态](../../../docs/PROJECT_STATUS.md)。

| 用途 | 合同与索引 |
| --- | --- |
| 新测量与下游输入 | [v7/v3 生产合同](downstream_input_v3.yaml) · [数据迁移规则](../../../docs/DATA_CONTRACT.md#fnirs-cache-migration) |
| 动力学设置 | [Tak 10 Hz](shared_driver_tak_10hz_v2.yaml) · [可复用的模型部分](../../../docs/ARCHITECTURE.md#tak-hemodynamic-baseline) |
| 第二章封存 | [四流、全通道读出与审计](../../README.md#representation) · [保留证据](../../RESULTS_INDEX.md) |

## 早期设计和命令（历史回放）

以下命令和计划链接指向 2026-12-03 的历史快照。保留各版本的数据、保护边界和输出身份。

| Scientific responsibility | Entrypoint, config and test owner |
| --- | --- |
| Measurement preparation, coordinates, scale and preprocessing | [Data and observation checks](../../../docs/archive/20261203_legacy/EXPERIMENTS_README.md#data-preparation-and-observation-checks) |
| Shared dynamics, reconstruction and parameter reliability | [Shared-driver diagnostics](../../../docs/archive/20261203_legacy/EXPERIMENTS_README.md#shared-driver-reconstruction-and-reliability) |
| Data/prior observability, spatial information, cross-modal information and mechanism attribution | [Four independent fit/recovery contracts](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#拟合观测信息与生理恢复的四套独立诊断2026-10-21); command/test mapping stays in [shared-driver diagnostics](../../../docs/archive/20261203_legacy/EXPERIMENTS_README.md#shared-driver-reconstruction-and-reliability) |
| Conditional Hb constraints and observation effects | [Hb diagnostics](../../../docs/archive/20261203_legacy/EXPERIMENTS_README.md#hb-conditional-diagnostics) |
| Response/component semantics and conditional tokenizer development | [Semantic and tokenizer entries](../../../docs/archive/20261203_legacy/EXPERIMENTS_README.md#semantic-and-tokenizer-development) |
| Figure, report and parameter-explanation exports | [Visualization entries](../../../docs/archive/20261203_legacy/EXPERIMENTS_README.md#visualization-and-report-exports) |
| T3, Step5 and overnight replay | [Recorded diagnostic entries](../../../docs/archive/20261203_legacy/EXPERIMENTS_README.md#t3-step5-and-overnight-diagnostic-replay) |

These groups identify scientific responsibilities; a shared directory does not
merge their protocols, splits or claims. Downstream task-label benchmarking uses
the separate [rebenchmark design](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#downstream-rebench-v1),
[retained comparison protocol](../../../docs/comparisons/PROTOCOL.md) and
[method-owned configurations](../../../comparative_methods/README.md).
The [result index](../../RESULTS_INDEX.md) locates retained evidence; this page
owns configuration boundaries rather than results or execution state.

早期条件功能分词器使用[原合同](functional_tokenizer_v1.yaml)和[历史设计](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#条件功能监督与-hard-token-开发矩阵2026-10-10)。
E0–E2、已停止的 R 系列和未实施的观测编码候选见[历史架构](../../../docs/archive/architecture_changelog/2026-12-17_tokenizer_interfaces.md)。
旧 YAML 保持原始实验身份，新增实验独立版本化。

## Earlier SSM, T3, Step5 and R-series contracts

The retained contract table below complements the task navigation above. Each
file keeps its recorded scientific and data boundary:

| File | Purpose | Contract / reading boundary |
| --- | --- | --- |
| `ssm_band_geometry_v1.yaml` | Local multichannel, merged/split bands, geometry/permutation, matched lagged linear controls | [Structure protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#分频带与空间软约束测试2026-09-17); same six-state Gaussian MAP, training-only loading regression and nested selection, no teacher qualification |
| `ssm_measurement_retest_v1.yaml` | Fixed W, explicit Hb loading, single-chromophore attribution, W curves and paired nulls on repaired measurement inputs | [A–E retest protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#新测量链固定模型w-曲线与配对增量重测2026-09-17); original 72 diagnostic identities, conditional gain/Q probes, no teacher qualification |
| `ssm_overnight_v3.yaml` | Observation-layer and missing-feature comparisons with independent adaptation panels | [Observation protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#观测合同修复后的下一轮实验设计2026-09-10); design retained in the historical plan |
| `ssm_overnight_v1.yaml` / `ssm_overnight_v2.yaml` | Retained N1–N6 / N1–N7 diagnostic panels | [Retained v2 protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#bounded-overnight-ssm-diagnostics-retained-v2-contract); their literal `plan: ssm_next.md` records the removed short-term note and is not a live documentation link |
| `t3a_balloon_robust_p0.yaml` | Synthetic physics, identifiability, corruption, null, calibration and visualization contract | Synthetic qualification contract; measured/protected inputs disabled |
| `t3_measured_reconstruction_null_v1.yaml` | Real EEG/fNIRS center-mask reconstruction and independent/pairing/time-shift null diagnostic | Exploratory subjects 01–23; protected 24–29 closed |
| `t3_identifiability_v1.yaml` | Known-truth synthetic plus fit-only M2 multistart/profile/bound/SVD diagnostic | Fit-only subjects 01–18; no subject 19–29 arrays/window samples |
| `t3_multisession_loso_v1.yaml` | Fit-only three-session LOSO with a shared effective-κ center, zero-sum training-session deviations, and target-masked nominal recovery scoring | Fit-only subjects 01–18 and records 01/03/05; no subject 19–29 arrays |
| `t3c_hierarchical_composite_admission_v1.yaml` | Array-free gain/time composite map, shrinkage smoke, and Step 2/3 prerequisite audit | Array-free prerequisite checks; no measured hierarchy launcher |
| `t3c_composite_synthetic_t2_v1.yaml` | Known-truth C1 gain/time SBC, profile, multistart, confounding, SVD, and held-out screen | Synthetic-only composite screen; [dated result interpretation](../../../docs/archive/analysis/20260903_T3C_COMPOSITE_SYNTHETIC_TP2_REPORT.md) |
| `step5a_inference_consistency_v1.yaml` | Matched discrete-model calibration diagnostics, known-driver likelihood, short particle reference, and mismatch stress | Synthetic localization only; [protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#step5a0-inference-consistency-diagnostic), no teacher admission |
| `step5_v1.yaml` | Joint-likelihood calibration, independent held-out minimal teachers, state uncertainty, sensitivity and cross-modal nulls | [Staged protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#full-step5-staged-continuation); measured/UQ depend on core teacher qualification; no protected access |
| `step5b_v1.yaml` / `step5b_v2.yaml` | Native trial masking, train-only projection and noise, W parameter mixture, subject-cluster nulls; v2 retains support while resolving boundary mass and training channel eligibility | Pins the synthetic contract; subjects 01–18 only, new trials within existing sessions; v1 failures remain historical evidence |
| `step5_observation_diagnostic_v1.yaml` | Observation coordinates, joint/single-modality likelihood curves, bridge and nested linear controls | [Observation diagnostic protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#step5-observation-adaptation-diagnostic-retained-v1-contract) |
| `step5_observation_repair_v1.yaml` | Scale invariance, temporal reference and paired replay | [Repair v1 protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#step5-observation-contract-repair-and-regression-retained-v1) |
| `step5_observation_repair_v2.yaml` | Flow-domain diagnosis and mask-specific feature bridge | [Mask-bridge protocol](../../../docs/archive/20261203_legacy/EXPERIMENT_PLAN.md#step5-flow-domain-and-mask-specific-observation-experiment) |
| `r0p_raw_lag_baseline.yaml` | Preregistered raw EEG–fNIRS lag benchmark | Retained R0-P preregistration |
| `r1p_population_frozen_teacher.yaml` | Fit on subjects 01–18 and pure-apply on 19–23 | Retained R1-P population fit/apply contract |
| `r1p_teacher_qualification_registry.json` | Frozen G1–G6 gate definitions | Retained R1-P G1–G6 qualification definitions |
| `r1p_teacher_perturbation_registry.json` | Three finite train-only G4 stress bundles | Retained R1-P perturbation panel |
| `r2d_continuous_observability.yaml` | One-seed development continuous observability | Retained R2-D observability contract |
| `token_physiology_atlas.yaml` | Versioned descriptive analysis contract for an already trained tokenizer | Retained Atlas replay; no new VQ or coupling experiment |

Two matching evidence contracts live under
`docs/physiology_semantic_tokenizer/architecture/`:
`r0p_raw_lag_baseline_preregistry.json` and
`r1p_prevalidation_seal.json`. They are required to replay the corresponding
formal scripts and must not be edited retrospectively.

## Retired execution contract

The following requirements describe the stopped R-series replay surface. They do
not authorize a new run or define the clean flow's future contract. Any replacement
must carry its own parser test, shape and split assertions, synthetic path, and
output namespace below:

```text
experiments/runs/physiology_semantic_tokenizer/<suite>/<run>/
```

The retained R-series snapshot used subjects 01–18 as the development-fit cohort,
subjects 19–23 as development pure-apply, and subjects 24–29 as protected. A
config flag could not relax that boundary. Teacher-supervised replay requires the
exact registry and seal identities; teacher-free replay sets all teacher-derived
loss weights to zero.

The consolidated methods, results, interpretation and stop decision are in
[`20260728_R_SERIES_EXPERIMENT_REPORT.md`](../../../docs/physiology_semantic_tokenizer/analysis/20260728_R_SERIES_EXPERIMENT_REPORT.md).

Short-term planning notes are not configuration owners. Keep frozen YAML content
unchanged; use the stable protocol sections above when navigating retained
versions. New contracts name a maintained protocol rather than a scratch file.
