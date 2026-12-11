# Method rationale and claim boundary

_Owns active working-baseline rationale, core research questions, and claim
boundaries. Detailed narratives of stopped 2026-07/08 generations remain in
[`physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md`](physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md)
and [`archive/analysis/`](archive/analysis/)._

## Core research question

The project asks whether separately observed EEG and fNIRS can support useful
representations of a shared physiological process without writing one modality
directly into the other. Keep three propositions strictly separate:

1. a coordinate can be constructed from joint EEG–fNIRS data;
2. each modality can independently predict that coordinate;
3. the coordinate is physically adequate and supports a reproducible
   incremental cross-modal claim.

Establishing (1) and (2) never proves (3).

## Active working baselines

### Tak baseline for subsequent research — 2026-10-27

Subsequent hemodynamic modeling adopts the full viscoelastic Tak et al. (2015) /
SPM hemodynamic core with reduced four-state initial coordinates ($p \equiv v$).
Implementation details live in
[`ARCHITECTURE.md#tak-hemodynamic-baseline`](ARCHITECTURE.md#tak-hemodynamic-baseline),
executable settings in
[`shared_driver_tak_10hz_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml),
and comparison evidence in
[`experiments/RESULTS_INDEX.md#tak-hemodynamic-migration--2026-10-27`](../experiments/RESULTS_INDEX.md#tak-hemodynamic-migration--2026-10-27).

- Accurate name: **"EEG–fNIRS conditional model with Tak hemodynamic core"**
  (do not call it a full Tak DCM reproduction or claim the vascular ODEs as
  original).
- Adopting Tak as the research baseline is a modeling/literature choice; it
  does not grant physiological parameter identifiability or teacher
  qualification, nor does it relabel historical inlet-balance / Step5 / R-series
  results.

### Hb-prioritized joint fitting for voltage targets — 2026-11-06

For EEG voltage S/O target exploration, the selected reusable working setting
is [`dual_component_voltage_power_cap_hb_weighted_v4.yaml`](../experiments/configs/physiology_semantic_tokenizer/dual_component_voltage_power_cap_hb_weighted_v4.yaml):
- Standardized SSE multipliers for EEG / HbO / HbR are **`0.1 / 10 / 10`**
  (100:1 Hb-to-EEG weight), with shared driver and four vascular initial states
  re-estimated per window under fixed Tak parameters.
- Always report NRMSE and integration checks in the **original frozen training
  SD**, never in optimizer-weighted SD.
- Evaluate the 10 Hz EEG bandpower PCA proxy and the final overlap-add voltage
  S/O targets (`O = x − S`) separately: local second-moment caps do not
  guarantee post-overlap-add power bounds, and S/O cross-spectral terms must be
  accounted for when reporting power retention.
- This is an operational working setting chosen to reduce ocular bleed-through,
  not ground-truth neural source separation. Evidence:
  [`experiments/RESULTS_INDEX.md#eeg-spatialtemporal-voltage-separation--2026-11-05`](../experiments/RESULTS_INDEX.md#eeg-spatialtemporal-voltage-separation--2026-11-05).

### EEG proxy output convention — 2026-10-27

EEG bandpower proxy, shared driver, and Hb observations share a unified **10 Hz**
output grid ([`DATA_CONTRACT.md#新-eeg-代理目标统一为-10-hz--2026-10-27`](DATA_CONTRACT.md#新-eeg-代理目标统一为-10-hz--2026-10-27)).
100 ms power binning is an engineering estimator setting, not more independent
observations or a physiological sampling claim.

## Frozen theory and architecture principles

These nine principles define scientific boundaries across model generations;
concrete network architectures remain replaceable under versioned contracts:

| Design object | Frozen boundary | Open / replaceable boundary |
| --- | --- | --- |
| Data identity, masks, splits | Canonical join identity; zero/missing/excluded/padded stay distinct; fit on authorized split only | Corrections require a versioned contract |
| Modality input ownership | Any main path making a coupling claim satisfies $Z_E = f_E(X_E)$ and $Z_F = f_F(X_F)$ without reading the other modality pre-representation | Privileged joint teachers are training-only ablations, never inference inputs |
| Continuous target order | Preserve timestamps and build continuous trajectories before patching/tokenization | Rate, coordinates, filters, patch size/stride |
| Teacher epistemic boundary | Label-blind, fit-fold-only, provenance/uncertainty-bearing; never physiological ground truth | Teacher family (Tak, LDS, neural SSM, etc.) |
| Codebook semantics | If VQ is used, EEG and fNIRS codebooks are independent; equal IDs carry no shared semantics | Whether VQ is used, $K$, $D$, quantizer family |
| Observation / source roles | `observation` preserves modality measurements; `source` tracks continuous teacher targets; both are falsifiable against baselines/nulls | Encoder, decoder, loss, latent dimension |
| Evidence kernel | Fix estimand, tested increment, baseline, proper score, and null operators before held-out evaluation | Exact readout/grammar architecture |
| Fine-to-coarse hierarchy | Optional engineering choice; no scientific claim depends on it | Hierarchy depth and aggregation |
| Cross masking & PID | Neither is frozen or a core contribution; any use requires an explicit versioned intervention/estimator contract | May be omitted entirely |

## Interpretation hierarchy

Always use the narrowest evidence-supported level:

1. **Engineering token** — software-healthy discrete interface and occupancy.
2. **Descriptive physiological token** — stable token–measurement phenotype
   under declared development analysis.
3. **Coupling-relevant representation** — improves a preregistered held-out
   cross-modal endpoint beyond marginal, timing, history, and subject-level nulls.
4. **Mechanistic / causal claim** — requires identification or intervention
   evidence not yet established in this project.

## Summary of key historical negative lessons

| Generation | Key empirical finding | Durable method lesson |
| --- | --- | --- |
| Pre-PST / X3 (2026-06) | Hard IDs dropped LOSO CCA (`0.1483 → 0.0584`); pre-VQ exchange leaked EEG into fNIRS; dataset ID BA (`0.6476`) exceeded task BA (`0.2851`) | Keep modality inference isolated; audit rank, task-locality, and dataset confounding |
| E0–E2 & R0–R2 (2026-07/08) | E2 weak objectives failed to beat T0; R0-P raw lag null (`p=0.8224`); R1-P failed cross-subject G2 (`3/5` HbO); R2-D bilateral observability failed | Software-healthy codebooks and decodable coordinates do not establish physical teacher qualification |
| 2026-08 v1 SSM / LC-SPVQ | Interaction logits $\sim 10^{-6}$; SSM-SELF did not beat NATIVE; MI EEG $\Delta R^2 < 0$ | Compare directly against matched raw/history baselines before claiming coupling |
| 2026-09/10 SSM & Optical audits | Current motion correction induced dominant HbO slow drift; low NRMSE coexisted with unphysical near-zero flow or folded parameters | Inspect waveforms and latent state trajectories, not aggregate NRMSE alone |
| 2026-11/12 Four-stream v1–v5 | Hard-decoded EEG lost injected $\theta/\alpha$ energy; training-fold WG $\theta$ BA gains did not replicate on the 5 public-dev WG subjects; trial pairing gave no stable extra classification gain | Separate code-vector readability from decoded fidelity; require held-subject replication and donor-pairing controls |

## Claim discipline (permitted vs. forbidden)

- **Supported**: reproducible software/data contracts, bounded descriptive
  waveforms/phenotypes (e.g., Hb-S opposite-color vs. Hb-O common-color
  operational split), and explicit negative/mixed gate records.
- **Not supported**: calling any shared driver or S/O split physiological ground
  truth; equating reconstruction reduction or codebook health with parameter
  identifiability or coupling discovery; assigning shared semantics to equal
  token IDs; selecting lags/windows post-hoc; opening protected splits to
  rescue a failed public/development gate.
