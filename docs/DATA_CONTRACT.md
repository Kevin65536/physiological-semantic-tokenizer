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
| `refed` | continuous valence/arousal video response | released 64-ch EEG | released HbO/HbR (51 ch; relative unit) | native 1 Hz continuous `[2,30]` targets, not video classes (see frozen binary arousal view below) |
| `visual_cognitive_motivation` | RR/RF/FF/FR | 31 scalp channels (incl. A64/FCz) | released HbO/HbR (relative unit; `Exception Ch=0` selected) | reject `unknown`; `S06 Part1` remains excluded |
| `simultaneous_eeg_nirs` | n-back; word generation; DSR | 28 scalp channels (HEOG/VEOG auxiliary only) | released HbO/HbR (µM after cache conversion) | DSR is EEG-native Go/No-go; fNIRS is synchronized context |

- `croce_local_cache` is derived teacher evidence, not a fifth measured dataset.
- **REFED frozen binary arousal view** (`src/data/downstream_benchmark.py:refed_arousal_binary_targets`): derives low (`<=128`) vs. high (`>128`) arousal from each 30 s window's valid arousal mean, preserving partial-tail masks without replacing native continuous targets.
- Every analysis must preserve the canonical join identity tuple:
  `(dataset_id, subject_id, record_id/session_id, task_id, condition/event_id, window_start/window_end, modality_branch)`. Joins by array order alone are invalid.

## 2. Active default cache baseline (measurement v6 / downstream v2)

Generic readers default to:
- **Measurement root**: `data/cache/physiology_semantic_clean_v6/` (measurement coordinates, schema `clean_eeg_fnirs_cache_v2`, processing `physiology_measurement_alignment_v5` / `none`).
- **Downstream input root**: `data/cache/physiology_downstream_v2/` (contract [`downstream_input_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/downstream_input_v2.yaml), producer `build_clean_eeg_fnirs_cache.py`).
- **Tak reconstruction cache default**: `v4` contract; **long-window S/O reader default**: verified `v3`.
- Legacy `clean_eeg_fnirs_cache_v1` is deprecated and rejected by current readers.

Key verified properties of `v6 / v2`:
- **Visual EEG repair**: native `Raw_EEG_channel_reference.xls` owns amplifier `A*` → electrode mapping (all 31 channels including `A64/FCz`); `Location.ced` joins by electrode name only. Old Visual v5 caches without `visual_raw_channel_identity_v2` are rejected by general EEG readers.
- **Visual Hb repair**: Hitachi `Exception Ch=1` marks device-excluded channels. Measurement `v6` physically retains only paired Oxy/Deoxy `Exception Ch=0` channels with valid support (channel counts vary across records; align by channel identity, never column index). Downstream `v2` applies one subject-level positive `subject_normalized_Hb` factor (target SD `0.025`, recorded in `normalization/<subject>.json`), and measurement Hb readers reject already-normalized downstream records.
- **REFED Hb**: retains all 51 channels (matching the published author pipeline; `fNIRS_reservations.csv` bit polarity is unresolved and not used for deletion). Keep Visual/REFED relative concentration-length units explicit; do not relabel them as µM or re-run MBLL.
- **Downstream windowing**: EEG is decoded from native voltage and bandpass-filtered 1–45 Hz at 200 Hz (`raw_with_ocular_artifact`, no EOG regression or window centering); Hb reuses byte-identical float64 `v5/none` 10 Hz (0.01–0.2 Hz). MI/MA/WG/n-back/Visual use `[-5, +25) s`; DSR uses `[0, 2) s`; REFED uses consecutive 30 s video windows with partial-tail masks. Report DSR and REFED metrics separately due to task/duration differences.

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

New Hb modeling, supervision, evaluation, and plotting read verified `v5/none`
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

**Active V3 operational QC exclusions**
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
