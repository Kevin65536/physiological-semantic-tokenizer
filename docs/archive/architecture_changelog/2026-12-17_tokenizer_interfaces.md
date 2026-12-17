# 历史架构摘录 · 观测编码、E2 与早期候选

**Historical / 归档于 2026-12-17。** 以下章节从原架构说明移入，保留当时的接口、候选图与回放约定。
文中的 “current” 和 “future” 沿用原文语境。当前两章的实现边界见[软件架构](../../ARCHITECTURE.md)。

## Optional observation-token interface (TK-OBS-FACTOR-v1)

The [observation codec](../../../src/tokenizers/factorized_observation.py) accepts complete, frozen-training-scale 2 s blocks `[N,1,400]` (EEG) or `[N,2,20]` (HbO followed by HbR). Each location has its own clock and name; equally numbered IDs do not correspond across modalities. In `prototype` mode a consumer receives one K16 ID, not a phase-accurate EEG signal. EEG assignment uses relative, non-DC Fourier band energies; Hb assignment uses two signed levels and two signed slopes. The training dictionary can supply an attribute centroid, while the separate empirical atlas shows within-ID variation. In `full` mode the same ID routes bounded signed-transform residual symbols. The decoder consumes only these integers and the pre-shared frozen model. No test calibration or per-block real-valued side channel is added by the codec. `pack`/`unpack` account for the complete hard payload with only end-of-stream byte padding; existing upstream scales, clocks and channel metadata remain out of band.

The matched [adaptive detail implementation](../../../src/tokenizers/adaptive_observation_detail.py) allocates a fixed budget per item but different widths per transform coefficient. The [gain/shape EEG implementation](../../../src/tokenizers/gain_shape_observation.py) keeps the identical ID on the original input, charges eight bits for the patch mean and six for the AC RMS (never a free per-item floating-point scale), then codes a normalized shape. Its `independent` control transmits the ID but reconstructs shape without routing on it. The [inference interface](../../../src/tokenizers/observation_baseline.py) loads the two selected, trusted frozen models, offers an ID-only packet and a full packet, and has no optimizer or dataset discovery.

A downstream sequence module can take the **ID stream alone**, preserving site, patch time, and masks; the detail stream need only be fetched for reconstruction. Do not concatenate the EEG and Hb clocks or treat the IDs as validated neural/source states. The [versioned screen](../../archive/20261203_legacy/EXPERIMENT_PLAN.md) separates this interface from historical S/O qualification and from the official downstream benchmark.

## Retained tokenizer scope

The E2-compatible `PhysiologySemanticTokenizer` (v1) is a retained runtime.
The separately versioned `functional_tokenizer.py` implements the later
conditional-supervision screen with its recorded pre-Tak teacher; it is not
automatically a Tak-based tokenizer. R0-P, R1-D/R1-P, D1B, and R2-D added
diagnostic and qualification components around it. The v1 implementation,
checkpoints, and negative screen are **stopped historical evidence** and are
replay-only; no new tokenizer runtime generation is active. Their execution outcomes
and scientific interpretation are recorded in the owning reports rather than
inferred from file presence.

The theory and architecture boundary is retained in
[`METHOD_RATIONALE.md`](../../METHOD_RATIONALE.md). It is not runnable code, an
admission result, or permission to access measured/protected data. No concrete
tokenizer implementation is registered in the clean-slate flow. SSM diagnostics
implement bounded precursor questions under `EXPERIMENT_PLAN.md`; a future
tokenizer implementation requires a versioned software contract and synthetic checks, while an
independent evaluation would separately preregister its estimator and
task-specific evidence settings.

Specifically, partial information decomposition (PID) is at most a replaceable
probe during later pretraining development. It is not a core contribution, a runtime
requirement, or an item frozen by this candidate map.

The software consequences of the owning freeze are:

| Design object | Architecture boundary |
| --- | --- |
| Data identity, masks, splits, protected boundary | Hard-frozen through `DATA_CONTRACT.md`; no array-order joins or missing/zero/padding conflation |
| Input ownership | Main coupling paths implement `Z_E=f_E(X_E)` and `Z_F=f_F(X_F)`; neither tokenizer reads the other modality before producing its representation |
| Continuous target order | Preserve timestamps and construct a continuous trajectory before patch/tokenization; rate, coordinates, filters, and dimensions stay open |
| Teacher | Label-blind, fit-fold-only, provenance/support/uncertainty-carrying, and never ground truth; teacher family stays open |
| Codebook | If VQ is used, modality namespaces are independent and equal IDs have no shared semantics; VQ, `K`, and `D` stay open |
| Observation/source | Functional roles and falsification endpoints are fixed; encoder, decoder, loss, latent dimension, and physical module split stay open |
| Lag grammar/evidence | Endpoint-aligned increment, baseline, proper score, and null operators form the method kernel; grammar network stays open before preregistration |
| Fine-to-coarse | Optional capacity/stability/readability mechanism, not a scientific invariant |
| Cross masking | Undefined and unfrozen until a versioned information-intervention contract exists |

The machine-readable retained-runtime authority is
[`physiology_semantic_architecture.json`](../../physiology_semantic_tokenizer/architecture/physiology_semantic_architecture.json).
The review-oriented **quick overview / paper-figure candidate** is
[`physiology_semantic_runtime_overview.svg`](../../physiology_semantic_tokenizer/figures/physiology_semantic_runtime_overview.svg),
with its editable
[`drawio` source](../../physiology_semantic_tokenizer/architecture/physiology_semantic_runtime_overview.drawio).
It is a retained historical presentation projection of the stopped E2 runtime,
not a timestamped registry view, second source of truth, or scientific-admission
figure.
The detailed
[`candidate architecture`](../../physiology_semantic_tokenizer/figures/physiology_semantic_architecture.svg)
and its
[`Draw.io source`](../../physiology_semantic_tokenizer/architecture/physiology_semantic_architecture.drawio)
are exploratory visual projections, not a runtime or frozen target. Draw.io owns
their visual layout; the JSON and registry remain the implementation and state
authorities.

![Quick runtime overview (presentation draft)](../../physiology_semantic_tokenizer/figures/physiology_semantic_runtime_overview.svg)

## Abandoned observation–source candidate snapshot (unimplemented)

The earlier exploration projection is retained separately from the stopped v1
runtime and the method-rationale contract. It is an **abandoned** candidate map,
not a future target:

- [`observation_source_exploration_v2.json`](../../physiology_semantic_tokenizer/architecture/observation_source_exploration_v2.json)
  is the text-diffable pre-freeze candidate note.
- [`observation_source_exploration_v2.drawio`](../../physiology_semantic_tokenizer/architecture/observation_source_exploration_v2.drawio)
  owns the editable visual layout and shared project figure style.
- [`observation_source_exploration_v2.svg`](../../physiology_semantic_tokenizer/figures/plans/observation_source_exploration_v2.svg)
  is the exported framework figure.

The JSON owns only the snapshot content; this Mermaid view is a compact reader
aid. Neither overrides the frozen boundary above or defines an implementation:

```mermaid
flowchart LR
    eeg0["EEG native waveform<br/>200 Hz"] --> eeg1["frequency-aware,<br/>amplitude-preserving envelope"]
    nir0["fNIRS native branch<br/>HbO/HbR provenance"] --> nir1["continuous 10 Hz trajectory"]
    eeg1 --> eeg10["EEG aligned target<br/>10 Hz, e.g. 18 coordinates"]
    eeg10 -. "candidate" .-> es["modality-specific low-rank self teacher<br/>LDS/neural-SSM family; label-blind, fit-fold only"]
    nir1 -. "candidate" .-> fs["modality-specific low-rank self teacher<br/>LDS/neural-SSM family; label-blind, fit-fold only"]
    eeg10 -. "optional" .-> jt["privileged joint Croce candidate<br/>fit-only / ablation"]
    nir1 -. "optional" .-> jt
    es --> eo["EEG teacher output<br/>trajectory + uncertainty + observation residual"]
    fs --> fo["fNIRS teacher output<br/>trajectory + uncertainty + observation residual"]
    jt -. "offline target only;<br/>never inference input" .-> eo
    jt -. "offline target only;<br/>never inference input" .-> fo
    eo --> se["EEG source path S_E"]
    fo --> sf["fNIRS source path S_F"]
    eeg0 --> oe["EEG observation path O_E^res"]
    nir0 --> of["fNIRS observation path O_F^res"]
    eo -. "optional residual target" .-> oe
    fo -. "optional residual target" .-> of
    se --> qe["independent Q_E<br/>fine tokens Z_E^f"] --> ae["A_E<br/>coarse Z_E^c"]
    sf --> qf["independent Q_F<br/>fine tokens Z_F^f"] --> af["A_F<br/>coarse Z_F^c"]
    ae -. "optional" .-> gram["endpoint-aligned grammar<br/>P(Z_F^c(t+tau)|Z_E^c(t), history, condition)"]
    af -. "optional" .-> gram
    oe -.-> probe["optional conditional-contribution probe<br/>development diagnostic only"]
    of -.-> probe
    se -.-> probe
    sf -.-> probe
    gram -.-> probe
    gram --> eval["select estimand + preregister<br/>held-out proper scores + nulls"]
```

The graph records abandoned implementation candidates for historical comparison;
it does not keep a runtime selection available. Teacher family, codebooks,
fine-to-coarse mapping, and exact modules remain replaceable only in a future
versioned contract. Its historical `optional grammar` label is superseded: the
retained method kernel fixes endpoint alignment, the tested increment, baseline,
proper score, and null operators while leaving the grammar network open.

If a grammar is tested, its fit/selection map is a learned artifact. Coupling
evidence is available only after a final estimator and evaluation protocol are
preregistered and applied to fresh held-out rows. A training map,
reconstruction score, occupancy plot, or decomposition label is not evidence.

## Stopped E2/v1 historical dataflow

```mermaid
flowchart LR
    loader["Unified measured local view<br/>20 s · 10 patches"]
    eeg["EEG B×6×4000"] --> ep["patch-local encoder"]
    fnirs["HbO/HbR B×2×200"] --> fp["patch-local encoder"]
    loader --> eeg
    loader --> fnirs
    ep --> es["semantic D64"] --> eq["independent EMA VQ K128"]
    ep --> er["continuous residual D64"]
    fp --> fs["semantic D64"] --> fq["independent EMA VQ K128"]
    fp --> fr["continuous residual D32"]
    eq --> recon["raw reconstruction"]
    er --> recon
    fq --> recon
    fr --> recon
    sidecar["E2 target sidecar<br/>(training only; no semantic row admitted)"] --> routed["training-only objective probes"]
    eq --> routed
    fq --> routed
    eq --> export["IDs, posterior, vectors, residual, masks, provenance"]
    fq --> export
```

- Inputs are measured modality-specific views; subject/task/nuisance/teacher
  metadata are not encoder inputs.
- EEG and fNIRS have independent codebooks. Equal numeric IDs have no shared
  semantics.
- The teacher is privileged training/diagnostic evidence, not inference input
  and not physiological ground truth.
- The full-window teacher and patch-local token have different receptive
  fields; E2's weak routed objectives did not resolve that mismatch.
- Artifact annotations are diagnostics. Real recorded support in `valid_mask`
  remains the current validity authority.

## Retained package ownership

| Package / entrypoint | Retained responsibility |
| --- | --- |
| `src/data/registry.py`, `factory.py`, `unified_physiology.py` | central measured-data registry and loader |
| `src/data/physiology_semantic_*` | E0–E2 local views and targets |
| `src/data/shared_driver_*` | independent raw view/teacher joins for R-series work |
| `src/tokenizers/physiology_semantic_tokenizer.py` | stopped E2 tokenizer; replay-only |
| `src/tokenizers/ema_vector_quantizer.py` | corrected fixed-K128 VQ |
| `src/tokenizers/shared_driver_semantic_vq.py` | R2 diagnostic model component; not promoted runtime |
| `src/inference/adaptive_neurovascular_ssm.py` | Croce/Balloon-inspired adaptive five-state RTS joint candidate; E0 offline development supervision accepted, R1-P population-frozen qualification rejected; not a qualified future teacher |
| `src/teachers/physical_state_teacher.py` | frozen teacher output adapter and consumer boundary |
| `src/analysis/token_*` and `physiological_patch_features.py` | stopped Token Physiology Atlas |

Executable training, qualification, evaluation, and rendering workflows live
under `experiments/`. Comparison methods remain isolated below
`comparative_methods/`.

## Scientific boundary

Code presence is not experiment state and does not imply scientific support.
The v1 runtime and its negative results remain historical facts; the v2 JSON
and SVG are exploratory design artifacts only. Query the unified project status
before using a runnable component. A future method generation requires a
versioned implementation contract; independent evaluation then requires a new
holdout and a preregistered estimator/null/threshold contract. No architecture
edit opens a protected boundary or authorizes a measured campaign.
