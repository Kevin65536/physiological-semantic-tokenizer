# 实验结果与归档索引

[项目状态](../docs/PROJECT_STATUS.md)给出执行记录与科学结论。[论文证据索引](../docs/PAPER_EVIDENCE_INDEX.md)说明各结果可用于回答哪些问题。

<a id="retention"></a>
## 按用途定位证据

| 用途 | 查阅位置与保留方式 |
| --- | --- |
| 第一章监督式融合 | [候选与基线](../docs/EXPERIMENT_PLAN.md#chapter-1) · [独立工作区](README.md#fusion)。运行记录按 `runs/fusion/<suite>/<run>/` 组织。 |
| 共享数据生产 | [测量 v7 与下游 v3](../docs/DATA_CONTRACT.md#fnirs-cache-migration)和[生产合同](configs/physiology_semantic_tokenizer/downstream_input_v3.yaml)。重建依赖本机旧版缓存、`census` 的记录清单与 `qc.grid` 的窗口计划，保留原路径。 |
| 共享模型依据 | [Tak 迁移与合成对照](#tak-hemodynamic-migration--2026-10-27) · [电压分解和 Hb 优先拟合](#eeg-spatialtemporal-voltage-separation--2026-11-05)。各版本沿用自己的测量单位和样本。 |
| 第二章封存 | [四流与图谱](#representation) · [NVC v2 公开分区审计](#nvc-v2)。回放按原始输入、检查点、训练范围及掩码进行。 |
| 历史回放 | [旧路线与早期试跑](#history) · [对比实验](#comparison-methods) · [2026-12-03 结果快照](../docs/archive/20261203_legacy/RESULTS_INDEX.md)。快照中的相对路径按原 `experiments/` 目录解析。 |

**保留原则**。Git 保存登记所需的摘要与精选证据。本地材料按原路径查阅，
包括未跟踪的逐记录表、回放数组、检查点和旧导出。保留失败、中断、负结果及其运行身份。
可重新生成的重复导出和调参中间文件留在所属运行目录，默认不加入阅读包。
清理前须核对引用、封存边界及实时进程。[历次保留与迁移记录](../docs/archive/20261203_legacy/RESULTS_INDEX.md#retention-and-migration-history)记录早期处理。

<a id="nvc-v2"></a>
## 第二章 · 神经血管耦合审计（本机证据）

[审计合同](configs/physiology_semantic_tokenizer/nvc_coupling_audit_v2.yaml)沿用测量 v6 和下游 v2。
[公开分区报告](runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2/public_dev/REPORT.md)与
[模型和训练队列](runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2/public_dev/model_cohorts.json)
用于核对比较范围，具体表格与解释见[第二章方法依据](../docs/METHOD_RATIONALE.md#chapter-2)。

<a id="representation"></a>
<a id="recent-milestones-octdec-2026"></a>
## 第二章 · 四流预训练及前期表征实验

| Milestone | Date | Primary evidence |
| --- | --- | --- |
| **Four-stream dynamics & $\theta$ assignment (v5)** | 2026-12-03 | [Scientific report](runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/REPORT.md) · [36-cell dev confirmation](runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/theta_shared_teacher/deployment/confirmation/review_20261203.json) · [Cell contrasts CSV](runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/theta_shared_teacher/deployment/confirmation/cell_contrasts_20261203.csv) |
| **Four-stream iterations v1–v4** | 2026-12-01/02 | [v1](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v1/summary.json) · [v2](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v2/summary.json) · [v3](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v3/summary.json) · [v4 report](runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v4/REPORT.md) |
| **48-view frozen physiology & sequence atlas** | 2026-11-30 | [Atlas PDF](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/REPORT.pdf) · [View index](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/views.csv) |
| **Frozen science screen, two-seed ablations & EEG architecture diagnostics** | 2026-11-26/27 | [Frozen screen summary](runs/physiology_semantic_tokenizer/frozen_science_screen/20261126_v1/summary.json) · [Four-stream evidence v3 report](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/analysis_v1/REPORT.pdf) · [Three-task pattern report](runs/physiology_semantic_tokenizer/task_pattern_expansion/20261127_v1/report_v1/REPORT.pdf) |
| **Native voltage dual-vocab & Hb continuity** | 2026-10-29 | [v2 voltage summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/voltage_summary.json) · [Boundary audit, local](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/boundary_neighborhood_audit_v1.json) |

## EEG spatial/temporal voltage separation — 2026-11-05

Contract: [`dual_component_voltage_separation_v1.yaml`](configs/physiology_semantic_tokenizer/dual_component_voltage_separation_v1.yaml).
Retained numerical summaries (local):
[summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/summary.json) ·
[subject interventions](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/intervention_subjects.csv) ·
[paired physical contrasts](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/paired_physical.csv).
Hb-prioritized working setting (`0.1/10/10`) contract:
[`dual_component_voltage_power_cap_hb_weighted_v4.yaml`](configs/physiology_semantic_tokenizer/dual_component_voltage_power_cap_hb_weighted_v4.yaml).

## Tak hemodynamic migration — 2026-10-27

Contract: [`shared_driver_tak_v1.yaml`](configs/physiology_semantic_tokenizer/shared_driver_tak_v1.yaml)
(subsequent 10 Hz baseline: [`shared_driver_tak_10hz_v2.yaml`](configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml)).
Retained package (`runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/`):
[plan](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/plan.json) ·
[measured comparisons](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/measured_summary.json) ·
[sensitivity](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/sensitivity_summary.json) ·
[synthetic controls](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/synthetic_summary.json) ·
[PDF report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/report_v4/REPORT.pdf).

## Comparison methods

- Completed 2026-08-14 protected comparison campaign: [`docs/comparisons/PROTECTED_CAMPAIGN_RESULTS_20260814.md`](../docs/comparisons/PROTECTED_CAMPAIGN_RESULTS_20260814.md) · [`docs/comparisons/METRIC_ACCEPTANCE.md`](../docs/comparisons/METRIC_ACCEPTANCE.md).
- Aborted 2026-11-06 v5 downstream rebenchmark: see [`docs/comparisons/STATUS.md`](../docs/comparisons/STATUS.md) and [`docs/archive/20261203_legacy/RESULTS_INDEX.md`](../docs/archive/20261203_legacy/RESULTS_INDEX.md).

<a id="history"></a>
## 历史路线与回放

- **E0–E2 & R0–R2**: [`docs/physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md`](../docs/physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md) · [`docs/physiology_semantic_tokenizer/analysis/20260728_R_SERIES_EXPERIMENT_REPORT.md`](../docs/physiology_semantic_tokenizer/analysis/20260728_R_SERIES_EXPERIMENT_REPORT.md).
- **2026-08 SSM/LC-SPVQ QC & Token Atlas**: [`docs/archive/analysis/SSM_OBSERVATION_AND_COUPLING_QC_RESULTS_20260821.md`](../docs/archive/analysis/SSM_OBSERVATION_AND_COUPLING_QC_RESULTS_20260821.md) · [`docs/archive/analysis/TOKEN_PHYSIOLOGY_ATLAS.md`](../docs/archive/analysis/TOKEN_PHYSIOLOGY_ATLAS.md).
- **Full Step5 / optical-audit / pre-cleanup archive**: [`docs/archive/20261203_legacy/RESULTS_INDEX.md`](../docs/archive/20261203_legacy/RESULTS_INDEX.md) and local archive bundle `experiments/archive/worktree_consolidation_20261203/`.

<details>
<summary>早期试跑、资源诊断与失败记录的原路径</summary>

这些记录按生成时的用途归档。引用正式结论时，按对应合同核对完成记录、评分范围与分母。

| 研究环节 | 保留入口 |
| --- | --- |
| Step5 候选与故障 | [范围清单](runs/physiology_semantic_tokenizer/step5/20260907_a1_candidate_scope_review_v1/manifest.json) · [执行故障](runs/physiology_semantic_tokenizer/step5/20260907_a1_teacher_v1/execution_diagnostic.json) · [派生任务与零假设诊断](runs/physiology_semantic_tokenizer/step5/20260907_a1_teacher_spawn_v1/G04_null_failure_diagnostic.json) |
| 双色校准与驱动归因 | [校准试跑](runs/physiology_semantic_tokenizer/data_quality_audit/20260924_hbo_hbr_calibration_pilot_v2/summary.json) · [驱动归因](runs/physiology_semantic_tokenizer/shared_driver_attribution/20261002_pilot_v1/pilot_manifest.json) |
| 空间与传感器准备 | [空间资源试跑](runs/physiology_semantic_tokenizer/shared_driver_spatial/20261020_measured_v1/resource_benchmark.json) · [传感器核查](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v1/verification.json) |
| 可观测性与信息诊断 | [源可观测性](runs/physiology_semantic_tokenizer/source_observability/20261021_pilot_v1/summary.json) · [空间信息](runs/physiology_semantic_tokenizer/spatial_information/20261021_pilot_v1/summary.json) · [跨模态信息](runs/physiology_semantic_tokenizer/crossmodal_information/20261021_pilot_v1/summary.json) |
| 机制归因 | [首轮启动记录](runs/physiology_semantic_tokenizer/mechanism_attribution/20261021_pilot_v1/launch.json) · [第二轮试跑](runs/physiology_semantic_tokenizer/mechanism_attribution/20261021_pilot_v2/summary.json) |
| 早期功能编码 | [关系](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_relation_pilot_v1/summary.json) · [形状](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_shape_pilot_v1/summary.json) · [形状与关系](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_shape_relations_pilot_v1/summary.json) |
| Tak 迁移 | [软件核验](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_baseline_checks_v1/software_checks.json) · [预检失败](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1/preflight_failure.json) · [后续运行](#tak-hemodynamic-migration--2026-10-27) |

</details>
