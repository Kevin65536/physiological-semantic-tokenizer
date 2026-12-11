# Documentation map

_Minimal authority index for the active repository surface. Historical logs,
superseded plans, and the pre-cleanup 2026-12-03 registry snapshot live under
[`archive/`](archive/README.md)._

## Active authority documents

| Question | Authority |
| --- | --- |
| What is the current execution and scientific state? | [`PROJECT_STATUS.md`](PROJECT_STATUS.md) (generated from [`../research_state/registry.json`](../research_state/registry.json)) |
| What is the active experimental scope and open design frontier? | [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) |
| What scientific claim boundaries and working baselines apply? | [`METHOD_RATIONALE.md`](METHOD_RATIONALE.md) |
| What data, cache, mask, geometry, and split contracts are active? | [`DATA_CONTRACT.md`](DATA_CONTRACT.md) |
| What are the native dataset formats, units, and original sources? | [`DATASETS_DESCRIPTION.md`](DATASETS_DESCRIPTION.md) |
| What code, models, and Tak hemodynamic baseline exist today? | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| Which evidence feeds manuscript Methods, Results, and Discussion? | [`PAPER_EVIDENCE_INDEX.md`](PAPER_EVIDENCE_INDEX.md) |
| Where are runnable commands and retained milestone results? | [`../experiments/README.md`](../experiments/README.md) · [`../experiments/RESULTS_INDEX.md`](../experiments/RESULTS_INDEX.md) |

## Frozen historical packages & non-authority directories

- **Historical archive**: [`archive/README.md`](archive/README.md) — full 2026-12-03 pre-cleanup snapshots (`registry.json`, `PROJECT_STATUS.md`, `EXPERIMENT_PLAN.md`, `DATA_CONTRACT.md`, `experiments/README.md`, `experiments/RESULTS_INDEX.md`) plus moved `analysis/`, `architecture_changelog/`, `project_changelog/`, and `notes/`.
- **Sealed E0–E2 / R-series package** (kept at original path for sealed scripts & SVG tests): [`physiology_semantic_tokenizer/README.md`](physiology_semantic_tokenizer/README.md).
- **Frozen comparison package** (kept at original path for `comparative_methods/`): [`comparisons/STATUS.md`](comparisons/STATUS.md) · [`comparisons/PROTOCOL.md`](comparisons/PROTOCOL.md) · [`comparisons/PROTECTED_CAMPAIGN_RESULTS_20260814.md`](comparisons/PROTECTED_CAMPAIGN_RESULTS_20260814.md).
- **Literature & reference collections** (not implementation authority): `paper_pdf/`, `reliable_survey/`, `references/`.
- **Local presentation / report assets** (untracked by Git, for user group-meeting & progress decks): `reports/`.

## Registry update rule

Keep [`../research_state/registry.json`](../research_state/registry.json) compact by updating active entities in place (Git history preserves prior snapshots). After editing the registry, run:

```bash
.venv/bin/python experiments/scripts/project_state.py validate
.venv/bin/python experiments/scripts/project_state.py render
```
