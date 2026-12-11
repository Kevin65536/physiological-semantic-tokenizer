# Experiment plan (active frontier)

_Active experimental scope and open design threads. This document does **not**
commit to a single next research route yet—technical direction is pending
review. All pre-2026-12-03 detailed historical plans (6,992 lines covering
E0–E2, R0–R2, Step5, SSM diagnostics, and earlier tokenizer iterations) are
preserved in [`archive/20261203_legacy/EXPERIMENT_PLAN.md`](archive/20261203_legacy/EXPERIMENT_PLAN.md)._

## Current planning status (2026-12-11)

- **No active training queue.** Bulk training and four-stream iterative sweeps
  are paused after the 2026-12-03 public-development adjudication of
  `four_stream_dynamics_v5`.
- **Next route is open.** Before launching any new experiment generation, we
  will review the accumulated evidence across physical modeling, tokenization,
  and cross-modal readouts to choose the next primary scientific question and
  falsifiable contract.

## Shared working baselines already established

Any future experiment starts from these verified engineering/modeling baselines
unless a versioned contract explicitly overrides them:

1. **Data & QC baseline**: measurement cache `v6` and downstream input `v2`
   (Visual device-excluded Hb channels physically removed; 31-channel Visual EEG
   including FCz restored; 10 Hz EEG power proxy; `v5/none` 0.01–0.2 Hz cached
   Hb; V3 50 Hz EEG & near-flat/missing Hb QC exclusions). See
   [`DATA_CONTRACT.md`](DATA_CONTRACT.md).
2. **Hemodynamic baseline**: four-initial-state Tak et al. (2015) / SPM
   hemodynamic core ($p \equiv v$) on the 10 Hz grid
   ([`shared_driver_tak_10hz_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml)),
   plus the 2026-11-06 Hb-prioritized joint-fitting working setting
   (EEG/HbO/HbR weights `0.1/10/10`) for voltage S/O target exploration. See
   [`ARCHITECTURE.md#tak-hemodynamic-baseline`](ARCHITECTURE.md#tak-hemodynamic-baseline)
   and [`METHOD_RATIONALE.md`](METHOD_RATIONALE.md).
3. **Claim boundary**: engineering completion, reconstruction error, codebook
   occupancy, and exploratory development scores do not establish physiological
   identifiability, teacher ground truth, or cross-modal coupling without
   preregistered controls and held-out replication.

## Recent frontier summary & open technical questions

The latest experimental cycle (`2026-11-26` to `2026-12-03`) focused on frozen
four-stream (`EEG-S`, `EEG-O`, `Hb-S`, `Hb-O`) representations, physiological
readouts, and short-term dynamics
([v5 report](../experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/REPORT.md),
[48-view atlas](../experiments/runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/REPORT.pdf)).
Key empirical facts and open tensions to address during route redesign:

1. **Training-fold vs. public-dev generalization gap (four-stream v5)**:
   - On 3-fold training-subject OOF splits, two matched-bitrate EEG $\theta$
     (4–8 Hz) assignment candidates improved WG balanced accuracy
     (`+2.54 / +1.75 pp` primary; `+3.69 / +2.16 pp` secondary) and dropped
     markedly when $\theta$ slot order was shuffled (`−5.93 / −5.05 pp`).
   - On the 5 reused public-development WG subjects, those WG gains did **not**
     replicate (`−0.73 / −1.29 pp` primary; `−0.23 / −1.08 pp` secondary),
     whereas MA showed positive shifts under the independent parent tokenizer
     (`+2.97 / +3.54 pp`).
   - *Open question*: whether the bottleneck is small dev-set variance, subject
     shift, discrete code capacity, or the frozen S/O decomposition itself.
2. **Encoding vs. hard-decoding fidelity gap**:
   - Hard-decoded EEG voltage still loses most injected 10 Hz / $\theta$
     waveform perturbations even when code vectors themselves retain readable
     $\theta$ dynamics (`NMSE 2.213` from decoded voltage vs. `0.532` from code
     vectors).
   - *Open question*: whether future representation work should stay discrete
     (codebook/decoder redesign), hybrid (continuous + discrete), or shift
     focus to a cleaner continuous/dynamical formulation.
3. **Cross-modal EEG–Hb pairing value**:
   - Across both masked pretraining screens and v4–v5 paired-donor interventions,
     correct EEG–Hb trial pairing has not yet demonstrated a stable additional
     classification or future-Hb incremental gain over strong single-modality
     history/donor controls.
   - *Open question*: where (task, latency, spatial scale, or physiological
     estimand) reproducible cross-modal incremental signal is actually
     detectable beyond shared task phase and Hb autocorrelation.
4. **Hb dual-color operational split**:
   - Controlled dual-color perturbations and unperturbed natural trajectories
     show a reproducible operational split between `Hb-S` (preferring opposite
     HbO/HbR trajectories) and `Hb-O` (preferring common-mode trajectories),
     while direct algebraic projection of the summed decoded Hb waveform
     remains more accurate.

## Admission checklist for any future experiment

No design section here authorizes a measured run. Once a new direction is
selected, its executable entry requires:

1. A versioned YAML contract under `experiments/configs/physiology_semantic_tokenizer/`
   declaring exact `experiment_id`, data/split/protected boundaries, arms,
   baselines/nulls, primary/secondary endpoints, decision rules, and compute
   budget.
2. Passing unit + synthetic/contract tests, dry run, and smoke run before any
   measured run.
3. Durable supervision (`systemd --user`) for substantial jobs and full-denominator
   reporting (planned, completed, failed, excluded).
4. Updating [`../research_state/registry.json`](../research_state/registry.json)
   in place and re-rendering [`PROJECT_STATUS.md`](PROJECT_STATUS.md).
