# Paper evidence index

_Reader-facing route from the repository to manuscript-ready Methods, Results,
and Discussion sources. Use [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for current
lifecycle state; cite the dated reports and contracts below directly._

## Methods

- **Research question & claim boundaries**: [`METHOD_RATIONALE.md`](METHOD_RATIONALE.md)
- **Tak hemodynamic baseline (equations & settings)**: [`ARCHITECTURE.md#tak-hemodynamic-baseline`](ARCHITECTURE.md#tak-hemodynamic-baseline) · [`shared_driver_tak_10hz_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml)
- **Data contract & native dataset specs**: [`DATA_CONTRACT.md`](DATA_CONTRACT.md) · [`DATASETS_DESCRIPTION.md`](DATASETS_DESCRIPTION.md)
- **Comparison protocol & metric acceptance**: [`comparisons/PROTOCOL.md`](comparisons/PROTOCOL.md) · [`comparisons/METRIC_ACCEPTANCE.md`](comparisons/METRIC_ACCEPTANCE.md) · [`../comparative_methods/ASSET_STATUS.md`](../comparative_methods/ASSET_STATUS.md)
- **Historical E2 / R-series runtime & abandoned v2 note** (replay/background only): [`physiology_semantic_tokenizer/README.md`](physiology_semantic_tokenizer/README.md) · [`physiology_semantic_tokenizer/architecture/physiology_semantic_architecture.json`](physiology_semantic_tokenizer/architecture/physiology_semantic_architecture.json)

## Results

### Recent core findings (Oct–Dec 2026)

- **Four-stream short-term dynamics & EEG $\theta$ assignment (v1–v5, Dec 2026)**:
  [`20261202_v5/REPORT.md`](../experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/REPORT.md) ·
  [36-cell dev confirmation](../experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/theta_shared_teacher/deployment/confirmation/review_20261203.json) ·
  [`20261202_v4/REPORT.md`](../experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v4/REPORT.md)
- **48-view frozen physiology & sequence atlas (Nov 2026)**:
  [Atlas PDF](../experiments/runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/REPORT.pdf) ·
  [View index](../experiments/runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/views.csv)
- **Frozen science screens, two-seed ablations & EEG architecture diagnostics (Nov 2026)**:
  [Results index summary](../experiments/RESULTS_INDEX.md#recent-milestones-octdec-2026)
- **Tak hemodynamic migration & Hb-prioritized voltage separation (Oct–Nov 2026)**:
  [`experiments/RESULTS_INDEX.md#tak-hemodynamic-migration--2026-10-27`](../experiments/RESULTS_INDEX.md#tak-hemodynamic-migration--2026-10-27) ·
  [`experiments/RESULTS_INDEX.md#eeg-spatialtemporal-voltage-separation--2026-11-05`](../experiments/RESULTS_INDEX.md#eeg-spatialtemporal-voltage-separation--2026-11-05)

### Retained historical & comparison results (Jul–Sep 2026)

- **E0–E2 & R0–R2 decision log and full R-series report**:
  [`physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md`](physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md) ·
  [`physiology_semantic_tokenizer/analysis/20260728_R_SERIES_EXPERIMENT_REPORT.md`](physiology_semantic_tokenizer/analysis/20260728_R_SERIES_EXPERIMENT_REPORT.md)
- **2026-08-21 SSM observation & LC-SPVQ QC**:
  [`archive/analysis/SSM_OBSERVATION_AND_COUPLING_QC_RESULTS_20260821.md`](archive/analysis/SSM_OBSERVATION_AND_COUPLING_QC_RESULTS_20260821.md)
- **Retained development-only Token Physiology Atlas**:
  [`archive/analysis/TOKEN_PHYSIOLOGY_ATLAS.md`](archive/analysis/TOKEN_PHYSIOLOGY_ATLAS.md)
- **Protected downstream comparison campaign (2026-08-14) & degradation P0**:
  [`comparisons/PROTECTED_CAMPAIGN_RESULTS_20260814.md`](comparisons/PROTECTED_CAMPAIGN_RESULTS_20260814.md) ·
  [`comparisons/PERFORMANCE_DEGRADATION_P0_RESULTS_20260816.md`](comparisons/PERFORMANCE_DEGRADATION_P0_RESULTS_20260816.md)
- **Complete pre-cleanup evidence ledger**:
  [`archive/20261203_legacy/RESULTS_INDEX.md`](archive/20261203_legacy/RESULTS_INDEX.md)

## Discussion & figures

- Build limitations directly from [`METHOD_RATIONALE.md`](METHOD_RATIONALE.md),
  the v5 training-vs-dev gap and pairing nulls, the R-series failure boundary,
  and [`comparisons/METRIC_ACCEPTANCE.md`](comparisons/METRIC_ACCEPTANCE.md).
- Keep engineering completion, descriptive findings, and failed/mixed
  scientific gates explicitly separated in manuscript prose.
- Historical E2 runtime figure (replay-only):
  [`physiology_semantic_runtime_overview.svg`](physiology_semantic_tokenizer/figures/physiology_semantic_runtime_overview.svg).
  Active presentation/report decks are stored locally (untracked) in `docs/reports/`.
