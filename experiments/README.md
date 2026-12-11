# Experiment workspace

_Concise operational index for runnable commands, configuration contracts, and
retained results. Execution and scientific verdicts live in
[`docs/PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md). The full pre-cleanup
historical catalog (1,970 lines covering all May–Nov 2026 diagnostic scripts)
is preserved in
[`docs/archive/20261203_legacy/EXPERIMENTS_README.md`](../docs/archive/20261203_legacy/EXPERIMENTS_README.md)._

## Directory roles

| Path | Role |
| --- | --- |
| `scripts/` | All new executable launch, evaluation, reporting, and utility entrypoints |
| Root `*.py` | Retained legacy diagnostic/cache commands at their recorded paths |
| `configs/physiology_semantic_tokenizer/` | Reviewed versioned YAML/JSON experiment contracts |
| [`runs/`](runs/README.md) | Retained generated evidence (Git-ignored except explicitly retained reading files) |
| `archive/` | Local Git-ignored superseded runs & bundles (never default-discovered) |
| [`RESULTS_INDEX.md`](RESULTS_INDEX.md) | Milestone-level retained result map |

Comparison methods own their code/runs below `comparative_methods/`; Croce
validation owns `croce_validation/`. Shared library computations belong in
`src/`, with data and replay roots passed explicitly at read boundaries.

## Launch discipline

- Run from the repository root with `PYTHONPATH=.` using `.venv/bin/python`.
- Follow the evidence ladder before any measured run: unit tests → synthetic /
  contract checks → dry run → smoke run → formal public run.
- Launch substantial training, cache builds, or multi-cell sweeps under
  `systemd --user` (never bare foreground/shell-background sessions) and bound
  numerical threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`) per worker.

## Entrypoint, config and test map

### 1. Core utilities & data/cache preparation

| Purpose | Entrypoint | Contract / Tests |
| --- | --- | --- |
| Validate & render project state | `scripts/project_state.py validate \| render` | [`research_state/registry.json`](../research_state/registry.json) · [`test_project_state.py`](../tests/test_project_state.py) |
| Build measurement `v6` / downstream `v2` cache | `build_clean_eeg_fnirs_cache.py --downstream-config <yaml> --downstream-stage <plan\|pilot\|build\|verify>` | [`downstream_input_v2.yaml`](configs/physiology_semantic_tokenizer/downstream_input_v2.yaml) · [`test_unified_physiology.py`](../tests/test_unified_physiology.py) |
| Extract REFED planar layout | `scripts/extract_refed_paper_layout.py` | [`src/data/assets/refed_paper_layout_v1.json`](../src/data/assets/refed_paper_layout_v1.json) · [`test_channel_geometry.py`](../tests/test_channel_geometry.py) |

### 2. Cached Hb input migration

New hemodynamic and shared-driver entries read verified `v5/none` bandpass Hb
caches via `src.data.unified_physiology.load_cached_fnirs_record` and default
to the four-initial-state Tak 10 Hz baseline
([`shared_driver_tak_10hz_v2.yaml`](configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml)).
See [`docs/DATA_CONTRACT.md#新-hb-建模输入统一使用带通缓存--2026-10-27`](../docs/DATA_CONTRACT.md#新-hb-建模输入统一使用带通缓存--2026-10-27)
and the archived catalog for per-diagnostic historical replay flags.

### 3. Recent four-stream & representation entrypoints (Nov–Dec 2026)

| Workflow | Entrypoint(s) | Contract / Tests |
| --- | --- | --- |
| Four-stream dynamics & $\theta$ assignment (v5) | `scripts/train_four_stream_dynamics.py`, `scripts/score_four_stream_dynamics.py`, `scripts/score_four_stream_theta_deployment.py` | [`four_stream_dynamics_v1.yaml`](configs/physiology_semantic_tokenizer/four_stream_dynamics_v1.yaml) · [`test_four_stream_dynamics_architecture.py`](../tests/test_four_stream_dynamics_architecture.py) · [`test_four_stream_theta_deployment.py`](../tests/test_four_stream_theta_deployment.py) |
| Four-stream sensor atlas & relation probes | `scripts/build_four_stream_atlas.py`, `scripts/run_four_stream_evidence.py` | [`four_stream_atlas_v1.yaml`](configs/physiology_semantic_tokenizer/four_stream_atlas_v1.yaml) · [`four_stream_evidence_v3.yaml`](configs/physiology_semantic_tokenizer/four_stream_evidence_v3.yaml) |
| Two-seed science ablations & frozen screens | `scripts/run_frozen_science_screen.py`, `scripts/run_science_ablations.py`, `scripts/run_science_hb_replication.py` | [`frozen_science_screen_v1.yaml`](configs/physiology_semantic_tokenizer/frozen_science_screen_v1.yaml) · [`science_ablations_v1.yaml`](configs/physiology_semantic_tokenizer/science_ablations_v1.yaml) |
| EEG frozen-decoder & encoder diagnostics | `scripts/run_eeg_frozen_decoder.py`, `scripts/run_eeg_encoder_diagnostics.py` | [`eeg_frozen_decoder_v1.yaml`](configs/physiology_semantic_tokenizer/eeg_frozen_decoder_v1.yaml) · [`eeg_encoder_diagnostics_v1.yaml`](configs/physiology_semantic_tokenizer/eeg_encoder_diagnostics_v1.yaml) |
| Shared-driver parameter explorer & animation export | `scripts/render_shared_driver_reconstruction.py --parameter-explorer` | [`shared_driver_conditional_optical_gain_v1.yaml`](configs/physiology_semantic_tokenizer/shared_driver_conditional_optical_gain_v1.yaml) |
| Report & presentation renderers | `scripts/render_downstream_comparison_report.py`, `scripts/render_interpretability_presentation.py` | Read-only export from retained evidence to fresh `--output` |

For earlier Step5, T3, R-series, observation-factorization, and masked-search
entry commands, consult
[`docs/archive/20261203_legacy/EXPERIMENTS_README.md`](../docs/archive/20261203_legacy/EXPERIMENTS_README.md).
