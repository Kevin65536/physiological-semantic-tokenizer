"""Audit exported-file rank on the registered CMx context cohort and matched utility support."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from run_dual_component_tokenizer import owner_lock
from src.data.cmx7_mm_context import (
    MANIFEST, TASKS, _device_headers, _verified_paths, paired_context_chronology,
)
from src.data.registry import get_dataset_registration
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / get_dataset_registration("cmx7_mm").default_root / MANIFEST
SUITE = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v4/cmx_context"
UTILITY = SUITE / "utility_v2_1"
OUT = SUITE / "export_header_rank"
ID = ["split", "subject", "session"]
BLOCK = ID + ["task"]


def export_rank(ma, combined):
    """Within each file series compare matching dates and return ordinal agreement."""
    deltas = []
    for a, b in zip(ma, combined, strict=True):
        if a is None or b is None or a.date() != b.date() or a.tzinfo != b.tzinfo:
            return "noncomparable_within_device_header_date", None
        deltas.append((b - a).total_seconds())
    if np.sign(deltas[0]) != np.sign(deltas[1]) or deltas[0] == 0:
        return "discordant_or_tied_device_ranks", None
    return "agrees_on_export_rank", bool(deltas[0] > 0)


def probe(identity):
    parsers = []
    for task in TASKS:
        path, _ = _verified_paths(ROOT, identity["subject"], identity["session"], task, identity["split"])
        parsers.append(_device_headers(path))
    status, later = export_rank(*parsers)
    strict = paired_context_chronology(*(SimpleNamespace(**identity, task=task, _header_starts=headers)
                                         for task, headers in zip(TASKS, parsers, strict=True)))
    return dict(identity, rank_status=status, combined_exported_later=later, physical_clock_status=strict["status"])


def compare(clocks, active):
    fit = clocks.loc[clocks["split"].eq("train") & clocks.rank_status.eq("agrees_on_export_rank")]
    orientation = fit.assign(later_vote=fit.combined_exported_later.astype(float)).groupby("subject").later_vote.mean().mean()
    if not np.isfinite(orientation) or orientation == .5:
        raise ValueError("training header rank does not determine a unique classification orientation")
    predict_later_is_combined = bool(orientation > .5)
    held = clocks.loc[clocks["split"].eq("validation") & clocks.rank_status.eq("agrees_on_export_rank")]
    expected = held[ID].merge(pd.DataFrame({"task": TASKS}), how="cross")
    if expected.empty or held[ID].duplicated().any():
        raise ValueError("comparison requires unique validation blocks with concordant exported rank")
    blocks = active.merge(expected, on=BLOCK, validate="many_to_one")
    identities = set(expected[BLOCK].itertuples(index=False, name=None))
    if (blocks.empty or blocks.duplicated(BLOCK + ["method", "seed"]).any()
            or any(set(group[BLOCK].itertuples(index=False, name=None)) != identities
                   for _, group in blocks.groupby(["method", "seed"]))):
        raise ValueError("active method comparisons do not have the same supported held blocks")
    labeled_later = expected.merge(held[ID + ["combined_exported_later"]], on=ID, validate="many_to_one")
    bool_label = labeled_later.task.eq(TASKS[1])
    is_later = bool_label.eq(labeled_later.combined_exported_later)
    rank_says_combined = is_later.eq(predict_later_is_combined)
    rank = labeled_later.assign(method="concordant_export_rank", seed=-1, correct=rank_says_combined.eq(bool_label))
    all_blocks = pd.concat([blocks, rank], ignore_index=True)
    task_seed = all_blocks.groupby(["method", "seed", "subject", "task"], as_index=False).correct.mean()
    persons = task_seed.groupby(["method", "subject"], as_index=False).correct.mean().rename(columns={"correct": "balanced_accuracy"})
    return persons, dict(
        fit_people=int(fit.subject.nunique()), fit_visits=len(fit), held_people=int(held.subject.nunique()),
        held_visits=len(held), held_blocks=len(expected), training_person_mean_combined_later=float(orientation),
        fit_later_rank_label=TASKS[1] if predict_later_is_combined else TASKS[0],
    )


def main():
    summary_path = UTILITY / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["status"] != "completed" or summary["identity"]["source_manifest_sha256"] != file_sha256(SOURCE):
        raise ValueError("header-rank comparison needs completed utility predictions on the same public source")
    pred = UTILITY / "block_predictions.csv"
    receipt = json.loads(SOURCE.read_text())
    active = pd.read_csv(pred).query("support == 'active'")
    if set(active["split"]) != {"validation"} or not pd.api.types.is_bool_dtype(active.correct):
        raise ValueError("utility predictions must be held public binary results")
    with owner_lock(OUT):
        if (OUT / "summary.json").exists():
            raise ValueError("use a new export path for a repeated audit")
        with ThreadPoolExecutor(4) as pool:
            clocks = pd.DataFrame(list(pool.map(probe, receipt["records"])))
        persons, result = compare(clocks, active[BLOCK + ["method", "seed", "correct"]])
        clocks.to_csv(OUT / "visits.csv", index=False)
        persons.to_csv(OUT / "paired_people.csv", index=False)
        out = dict(
            status="completed", interpretation="concordant exported file rank only",
            uses="retrospective protocol shortcut control with both task files present",
            physical_elapsed_time=clocks.groupby(["split", "physical_clock_status"]).size().rename("visits").reset_index().to_dict("records"),
            rank_clock_availability=clocks.groupby(["split", "rank_status"]).size().rename("visits").reset_index().to_dict("records"),
            common_support=result,
            balanced_accuracy=persons.groupby("method").balanced_accuracy.mean().to_dict(),
            utility_sha256=file_sha256(summary_path), predictions_sha256=file_sha256(pred), source_manifest_sha256=file_sha256(SOURCE),
            implementation_sha256=file_sha256(__file__),
        )
        temporary = OUT / "summary.pending"
        temporary.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(OUT / "summary.json")
        print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
