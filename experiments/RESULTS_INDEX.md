# Retained result index

_Milestone-level map of retained scientific evidence. Execution and verdict
state live in [`docs/PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md). The full
pre-cleanup file-by-file ledger (2,555 lines covering every May–Nov 2026 run)
is preserved in
[`docs/archive/20261203_legacy/RESULTS_INDEX.md`](../docs/archive/20261203_legacy/RESULTS_INDEX.md)._

## Recent milestones (Oct–Dec 2026)

| Milestone | Date | Primary evidence |
| --- | --- | --- |
| **Four-stream dynamics & $\theta$ assignment (v5)** | 2026-12-03 | [Scientific report](runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/REPORT.md) · [36-cell dev confirmation](runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/theta_shared_teacher/deployment/confirmation/review_20261203.json) · [Cell contrasts CSV](runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/theta_shared_teacher/deployment/confirmation/cell_contrasts_20261203.csv) |
| **Four-stream iterations v1–v4** | 2026-12-01/02 | [v1](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v1/summary.json) · [v2](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v2/summary.json) · [v3](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v3/summary.json) · [v4 report](runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v4/REPORT.md) |
| **48-view frozen physiology & sequence atlas** | 2026-11-30 | [Atlas PDF](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/REPORT.pdf) · [View index](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/views.csv) |
| **Frozen science screen, two-seed ablations & EEG architecture diagnostics** | 2026-11-26/27 | [Frozen screen summary](runs/physiology_semantic_tokenizer/frozen_science_screen/20261126_v1/summary.json) · [Four-stream evidence v3 report](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/analysis_v1/REPORT.pdf) · [Three-task pattern report](runs/physiology_semantic_tokenizer/task_pattern_expansion/20261127_v1/report_v1/REPORT.pdf) |
| **Native voltage dual-vocab & Hb continuity** | 2026-10-29 | [v2 voltage summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/voltage_summary.json) · [Boundary audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/boundary_neighborhood_audit_v1.json) |

## EEG spatial/temporal voltage separation — 2026-11-05

Contract: [`dual_component_voltage_separation_v1.yaml`](configs/physiology_semantic_tokenizer/dual_component_voltage_separation_v1.yaml).
Retained numerical summaries:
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

## Earlier historical generations (May–Sep 2026)

- **E0–E2 & R0–R2**: [`docs/physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md`](../docs/physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md) · [`docs/physiology_semantic_tokenizer/analysis/20260728_R_SERIES_EXPERIMENT_REPORT.md`](../docs/physiology_semantic_tokenizer/analysis/20260728_R_SERIES_EXPERIMENT_REPORT.md).
- **2026-08 SSM/LC-SPVQ QC & Token Atlas**: [`docs/archive/analysis/SSM_OBSERVATION_AND_COUPLING_QC_RESULTS_20260821.md`](../docs/archive/analysis/SSM_OBSERVATION_AND_COUPLING_QC_RESULTS_20260821.md) · [`docs/archive/analysis/TOKEN_PHYSIOLOGY_ATLAS.md`](../docs/archive/analysis/TOKEN_PHYSIOLOGY_ATLAS.md).
- **Full Step5 / optical-audit / pre-cleanup archive**: [`docs/archive/20261203_legacy/RESULTS_INDEX.md`](../docs/archive/20261203_legacy/RESULTS_INDEX.md) and local archive bundle `experiments/archive/worktree_consolidation_20261203/`.
