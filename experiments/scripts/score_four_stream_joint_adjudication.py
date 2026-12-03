"""Verify source identity and pair already retained public four-stream results."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from experiments.scripts.score_four_stream_downstream import compare_people, event_scores, passing_tasks, validation_support
from src.utils.io import file_sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_iteration"
RUN = SUITE / "20261201_v3"
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer"
TASKS = ("mental_arithmetic", "wg")
ARMS_A = ("pretrained_cross", "pretrained_no_cross", "fresh_cross", "fresh_no_cross")
ARMS_D = ("parent", "waveform", "alpha")
HB = ("Hb-S", "Hb-O")
FIRST = RUN / "joint_adjudication"
FOLLOWUP = RUN / "joint_adjudication_c4_v2"


def read(path):
    return json.loads(path.read_text())


def receipt(paths, key, path):
    paths[key] = dict(path=str(path.relative_to(ROOT)), sha256=file_sha256(path))
    return path


def exact_motif_ids(ids, events, members):
    """Return the token values at the event, Hb branch and slot of each motif member."""
    row_index = pd.Index(events)
    row = row_index.get_indexer(members.id)
    slot = members.slot.to_numpy(dtype=np.int64)
    if (ids.shape != (len(row_index), 4, 4, 15) or row_index.has_duplicates or (row < 0).any()
            or (slot < 0).any() or (slot > 12).any()):
        raise ValueError("Incomplete or invalid fixed motif coordinate support")
    return ids[row[:, None, None], np.array([2, 3])[None, :, None], 0,
               slot[:, None, None] + np.arange(3)[None, None, :]]


def motif_predictions(members, expected, actual, frames, *, route, method, seed, tokenizer, reader):
    scores = frames.loc[frames.task.eq(TASKS[0]) & frames.method.eq(method)].copy()
    if "reader_seed" in scores:
        scores = scores.loc[scores.reader_seed.eq(seed)]
    fields = ["id", "dataset", "subject", "record", "condition"]
    joined = members[fields + ["event_index", "slot", "first_sample"]].merge(
        scores[fields + ["prediction", "score_BL", "score_MA"]], on=fields, how="left", validate="many_to_one")
    if len(joined) != len(members) or joined.prediction.isna().any():
        raise ValueError("Fixed motif member lacks an exact task prediction")
    joined = joined.assign(route=route, method=method, reader_seed=seed, tokenizer_identity=tokenizer, reader_identity=reader,
                           both_branches_exact=(expected == actual).all(axis=(1, 2)))
    for branch, name in enumerate(HB):
        joined[f"{name}_exact"] = (expected[:, branch] == actual[:, branch]).all(axis=1)
        for off in range(3):
            joined[f"{name}_{off}_atlas"] = expected[:, branch, off]
            joined[f"{name}_{off}_task"] = actual[:, branch, off]
    return joined


def cpu_replay_summary(task, scores, authoritative, task_ids):
    """Keep the raw replay agreement distinct from the IDs the reader consumed."""
    count = authoritative.shape[0] * authoritative.shape[2] * authoritative.shape[3]
    if not np.isfinite(scores).all() or count <= 0 or authoritative.shape != task_ids.shape:
        raise ValueError("Missing retained CPU diagnostic")
    cpu_match_count = np.rint(np.asarray(scores)*count).astype(int)
    np.testing.assert_allclose(cpu_match_count / count, scores, rtol=0, atol=1e-12)
    used_mismatch = np.count_nonzero(authoritative != task_ids, axis=(0, 2, 3))
    return [dict(task=task, scope="train+validation", stream=branch, opportunity_ids=count,
                 raw_cpu_mismatched_ids=int(count-cpu_match_count[j]), task_lookup_mismatched_ids=int(used_mismatch[j]))
            for j, branch in enumerate(HB)]


def task_pairs(scope, all_predictions, expected, comparisons, thresholds):
    by_method = {}
    outputs = []
    for candidate, seed, reference, ref_seed in comparisons:
        for key in ((candidate, seed), (reference, ref_seed)):
            if key not in by_method:
                selected = all_predictions.loc[all_predictions.method.eq(key[0]) & all_predictions.reader_seed.eq(key[1])]
                by_method[key] = event_scores(selected, expected, expected.task.iloc[0])
        per_person, stats = compare_people(by_method[(candidate, seed)], by_method[(reference, ref_seed)], thresholds)
        identity = dict(route=scope, task=expected.task.iloc[0], method=candidate, reader_seed=seed,
                        reference=reference, reference_seed=ref_seed)
        outputs.append((per_person.assign(**identity), dict(**identity, status="scored", **stats)))
    return outputs


def run(output):
    started, cpu = time.monotonic(), time.process_time()
    paths = {}
    receipt(paths, "audit_implementation", Path(__file__).resolve())
    protocol = yaml.safe_load(receipt(paths, "protocol", CONFIG / "four_stream_repair_v3.yaml").read_text())
    predecessor = yaml.safe_load(receipt(paths, "predecessor", CONFIG / "four_stream_continuation_v2.yaml").read_text())
    expected_scope = dict(splits=["train", "validation"], test="forbidden", protected="forbidden")
    if predecessor["scope"]["splits"] != expected_scope["splits"] or protocol["scope"]["prohibited"][:2] != ["test", "protected"]:
        raise ValueError("This audit requires the frozen public train and development boundary")
    thresholds = predecessor["downstream"]["engineering_threshold"]
    motif = RUN / "motif_replay/decoded"
    motif_identity = read(receipt(paths, "motif_summary", motif / "summary.json"))
    members = pd.read_csv(receipt(paths, "motif_predictions", motif / "predictions.csv"))
    parent = motif_identity["source_identity"]
    expanded = SUITE.parent / "typed_span_expanded/20261127_v2"
    ledger_path = receipt(paths, "ledger", expanded / "events.csv")
    if parent["parent_seed"] != 17 or paths["ledger"]["sha256"] != parent["ledger_sha256"]:
        raise ValueError("A and the old motif must use the seed-17 checkpoint and ledger")
    ledger = pd.read_csv(ledger_path)
    support = validation_support(ledger)
    member_events = ledger.iloc[members.event_index]
    for field in ("id", "dataset", "task", "split", "subject", "record", "condition"):
        np.testing.assert_array_equal(members[field], member_events[field])
    first_sample = np.rint(10*member_events.hb_start.to_numpy()).astype(np.int64)+20*members.slot
    if (len(members) != motif_identity["support"]["hits"] or not members.split.eq("validation").all()
            or not members.task.eq(TASKS[0]).all() or not first_sample.eq(members.first_sample).all()
            or members.duplicated(["id", "slot"]).any() or motif_identity["site"] != "AF3Fp1"):
        raise ValueError("Six-second motif support changed")
    motif_ids = members[[f"Hb_{branch}_id_{slot}" for branch in "SO" for slot in range(3)]].to_numpy().reshape(-1, 2, 3)
    with np.load(receipt(paths, "A_fixed_ids", SUITE / "20261201_v1/reader/fixed_ids.npz"), allow_pickle=False) as fixed:
        fixed_ids, fixed_events = fixed["ids"], fixed["events"]
        if json.loads(str(fixed["identity"].item())) != parent:
            raise ValueError("Fixed task IDs and motif waveform are from different parents")
    np.testing.assert_array_equal(fixed_events, ledger.id)
    a_ids = exact_motif_ids(fixed_ids, fixed_events, members)
    a_root = RUN / "full_reader"
    a_budget = read(receipt(paths, "A_budget", a_root / "budget.json"))
    a_summary = read(receipt(paths, "A_summary", a_root / "summary.json"))
    if (a_budget["source_identity"] != parent or a_budget["status"] != "frozen_training_only" or a_summary["status"] != "completed"):
        raise ValueError("A lacks the completed fit provenance for this fixed tokenizer")
    a_preds = pd.read_csv(receipt(paths, "A_predictions", a_root / "predictions.csv.gz"))
    a_preds = a_preds.loc[a_preds.scope.eq("people")]
    b_root = RUN / "native_spatial"
    b_identity = read(receipt(paths, "B_identity", b_root / "identity.json"))
    b_summary = read(receipt(paths, "B_summary", b_root / "summary.json"))
    if (b_summary["status"] != "completed" or b_identity["parent"]["tokenizer_checkpoint"] != parent["checkpoint_sha256"]
            or b_identity["parent"]["ledger"] != parent["ledger_sha256"]):
        raise ValueError("B lacks the fixed tokenizer provenance")
    b_readers = {}
    for name in ("hard_near", "hard_cross", "hard_distant"):
        key = f"B_{name}_checkpoint"
        receipt(paths, key, b_root / f"refit_{name}.pt")
        b_readers[name] = paths[key]["sha256"]
    b_preds = pd.read_csv(receipt(paths, "B_predictions", b_root / "task_predictions.csv")).assign(reader_seed=0)
    receipt(paths, "B_attributes", b_root / "attribute_paired_people.csv")
    d1_root = RUN / "joint_alpha"
    d1_config = yaml.safe_load(receipt(paths, "D1_config", CONFIG / "four_stream_joint_alpha_v1.yaml").read_text())
    if d1_config["scope"] != expected_scope or d1_config["parent_seed"] != 17:
        raise ValueError("D1 does not declare the fixed public scope and parent")
    for arm in ("waveform", "alpha"):
        done = read(receipt(paths, f"D1_{arm}_done", d1_root / arm / "done.json"))
        key = f"D1_{arm}_weights"
        receipt(paths, key, d1_root / arm / "weights.pt")
        if done["status"] != "completed" or done["weights_sha256"] != paths[key]["sha256"]:
            raise ValueError("D1 weight file disagrees with its completion receipt")
    join, replay_diagnostic, paired, d_identity, d_guards = [], [], [], {}, {}
    seeds = tuple(predecessor["downstream"]["reader_seeds"])
    for task in TASKS:
        expected = support.loc[support.task.eq(task)]
        common = ("raw_ordered", "raw__weighted", "id__full", "id__selected")
        a_compare = []
        for seed in seeds:
            for arm in ARMS_A:
                label = f"A_{task}_{arm}_{seed}"
                folder = a_root / task / arm / f"seed_{seed}/all_training"
                a_done = read(receipt(paths, label+"_done", folder / "done.json"))
                a_digest = file_sha256(folder / "checkpoint.pt")
                if (a_done["status"] != "completed" or a_done["identity"]["panel"] != parent
                        or a_done["identity"]["seed"] != seed or a_done["identity"]["arm"] != arm
                        or a_done["epoch"] != a_budget["tasks"][task]["selected_epoch"]):
                    raise ValueError("A task checkpoint and frozen budget disagree")
                paths[label+"_checkpoint"] = dict(path=str((folder/"checkpoint.pt").relative_to(ROOT)), sha256=a_digest)
                if task == TASKS[0] and arm == "pretrained_cross":
                    join.append(motif_predictions(members, motif_ids, a_ids, a_preds, route="A", method=arm, seed=seed,
                                                  tokenizer=parent["checkpoint_sha256"], reader=a_digest))
                a_compare.extend((arm, seed, ref, 0) for ref in common)
            a_compare.append(("pretrained_cross", seed, "pretrained_no_cross", seed))
        paired.extend(task_pairs("A", a_preds.loc[a_preds.task.eq(task)], expected, a_compare, thresholds))

        d_root = d1_root / "evaluation" / task
        d_summary = read(receipt(paths, f"D1_{task}_summary", d_root / "summary.json"))
        d_paths = {name: receipt(paths, f"D1_{task}_{name}", d_root / filename) for name, filename in {
            "task_predictions": "task_predictions.csv.gz", "reader_search": "task_folds.csv", "ids": "predictions.npz",
            "attributes": "attribute_pairs.csv", "waveforms": "waveform_people.csv", "vocabulary": "vocabulary.csv",
        }.items()}
        if (d_summary["status"] != "completed" or d_summary["identity"]["parent"] != parent
                or not d_summary["hb_color_pairs_preserved"]):
            raise ValueError("Unsupported D1 tokenizer lineage or branch surface")
        d_guards[task] = {arm: d_summary["waveform_and_code_guards"][arm]["passed"] for arm in ("waveform", "alpha")}
        d_identity[task] = {arm: d_summary["identity"]["fits"][arm]["weights_sha256"] for arm in ("waveform", "alpha")}
        if any(digest != paths[f"D1_{arm}_weights"]["sha256"] for arm, digest in d_identity[task].items()):
            raise ValueError("D1 scoring summary refers to different weights")
        d_preds = pd.read_csv(d_paths["task_predictions"]).assign(reader_seed=0)
        d_candidates = [("alpha_fusion__full", 0, ref, 0) for ref in (
            "raw_fusion__full", "retained_id__selected", "parent_fusion__full", "waveform_fusion__full",
            "alpha_eeg__full", "alpha_hb__full", "alpha_late")]
        paired.extend(task_pairs("D1", d_preds, expected, d_candidates, thresholds))
        task_rows = ledger.loc[ledger.task.eq(task)]
        with np.load(d_paths["ids"], allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["all_events"], task_rows.id)
            np.testing.assert_array_equal(saved["evaluated_events"], task_rows.loc[task_rows.split.eq("validation"), "id"])
            expected_hb, lookup_hb = fixed_ids[task_rows.index, 2:], saved["parent_ids"][:, 2:]
            replay_diagnostic.extend(cpu_replay_summary(task, d_summary["parent_id_replay_hb"], expected_hb, lookup_hb))
            for arm in ARMS_D:
                np.testing.assert_array_equal(saved[f"{arm}_ids"][:, 2:], lookup_hb)
                if task == TASKS[0]:
                    actual = exact_motif_ids(saved[f"{arm}_ids"], saved["all_events"], members)
                    digest = d_identity[task].get(arm, parent["checkpoint_sha256"])
                    join.append(motif_predictions(members, motif_ids, actual, d_preds, route="D1", method=f"{arm}_fusion__full", seed=0,
                                                  tokenizer=digest, reader=paths[f"D1_{task}_reader_search"]["sha256"]))
    if d_identity[TASKS[0]] != d_identity[TASKS[1]]:
        raise ValueError("D1 must use the same tokenizer weights across task scopes")
    paired.extend(task_pairs("B", b_preds.loc[b_preds.scope.eq("development")], support.loc[support.task.eq(TASKS[0])],
                             [(arm, 0, ref, 0) for arm in ("hard_near", "hard_cross") for ref in ("raw_near", "hard_distant")], thresholds))
    people, effects = pd.concat([p for p, _ in paired], ignore_index=True), pd.DataFrame([s for _, s in paired])
    necessary = effects.loc[effects.reference.isin(["raw_ordered", "raw_fusion__full", "raw_near"])]
    passes = {route: {method: passing_tasks(block, TASKS) for method, block in group.groupby("method")}
              for route, group in necessary.groupby("route")}
    joined = pd.concat(join, ignore_index=True)
    independent_people_repeats = 0
    joint_pass = (any(tasks for methods in passes.values() for tasks in methods.values()) and independent_people_repeats > 0)
    c = read(receipt(paths, "C_shared", RUN / "shared_hb/summary.json"))
    person_c = read(receipt(paths, "C_person", RUN / "person_hb_repeat/summary.json"))
    historical_decision = read(receipt(paths, "predecessor_result", ROOT / protocol["predecessor"]))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a fresh adjudication directory")
    output.mkdir(parents=True, exist_ok=True)
    people.to_csv(output / "task_paired_people.csv", index=False)
    effects.to_csv(output / "task_contrasts.csv", index=False)
    joined.to_csv(output / "motif_task_join.csv", index=False)
    pd.DataFrame(replay_diagnostic).to_csv(output / "d1_cpu_hb_replay.csv", index=False)
    write_json(output / "summary.json", dict(
        status="completed", joint_endpoint_satisfied=joint_pass, audit_scope="Completed A, B and D1 and retained C development evidence only",
        historical_v2_joint_endpoint_satisfied=historical_decision["joint_endpoint_satisfied"],
        independent_people_repeats=independent_people_repeats,
        parent=parent, d1_fit_identities=d_identity[TASKS[0]], d1_representation_guards=d_guards,
        b_reader_checkpoints=b_readers, b_spatial_margin=b_summary["spatial_margin_met"],
        c_shared_decisions=c["decisions"], c_person_decisions=person_c["decisions"],
        motif_exact=joined.groupby(["route", "method", "reader_seed"]).both_branches_exact.agg(["sum", "size"]).reset_index().to_dict("records"),
        cpu_replay_coordinate_status="The old evaluator kept aggregate CPU agreement, then used the authoritative fixed Hb IDs for every task lookup. Raw CPU mismatch coordinates and the individual CPU motif replay were not retained by that evaluator.",
        engineering_threshold=thresholds, primary_under_necessary_raw_comparison=passes,
        population_note="The 47 anchors belong to MA's existing four development people. WG adds its five existing people. A reader seeds do not add people. B fits independent reader heads on the same tokenizer parent and does not supply A or D task claims.",
        limits="The two D1 weight files are EEG updates with a shared fixed Hb tokenizer. The score-fold receipt identifies each arm's independently refitted regularized readout recipe. The physical Hb member result joins exactly on its tested local support only. D2 and an expanded independent parent require separate versioned adjudication; numerical Hb IDs and old family names do not identify a new parent's motifs.",
        sources=paths, elapsed_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
        tables=["task_paired_people.csv", "task_contrasts.csv", "motif_task_join.csv", "d1_cpu_hb_replay.csv"],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--followup", action="store_true", help="Audit the completed C4, A2 and D2 evidence.")
    args = parser.parse_args()
    if args.followup:
        from experiments.scripts.score_four_stream_joint_followup import run_followup

        run_followup(args.output or FOLLOWUP)
    else:
        run(args.output or FIRST)
