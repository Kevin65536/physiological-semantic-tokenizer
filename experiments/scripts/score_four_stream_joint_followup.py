"""Connect C4's recorded source and follow-up task results in a new snapshot."""

from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.scripts.score_four_stream_joint_adjudication import (
    FIRST, HB, ROOT, RUN, TASKS, passing_tasks, read, receipt, task_pairs, validation_support,
)
from src.utils.io import file_sha256, write_json

A2 = ("hard_ce", "hard_ce_teacher")
D2 = "code_alpha"
SOURCE_SITE = "AF3Fp1"
TARGET_SITE = "FpzAFz"
SEEDS = (1201, 1217)


def source_ids(bundle, ids):
    events, values = bundle
    index = pd.Index(events)
    rows = index.get_indexer(ids)
    if values.shape != (len(events), 4, 4, 15) or index.has_duplicates or (rows < 0).any():
        raise ValueError("Incomplete four-stream surface for C4 coordinates")
    return values[rows, 2:, 0]


def c4_person_scores(record, source, anchors):
    methods = record["methods"].tolist()
    nmse = np.square((record["predictions"] - record["target"][:, None]) / record["fit_sd"][:, None]).mean(2)
    sampled = anchors[["subject", "record"]].reset_index(drop=True).join(pd.DataFrame(nmse, columns=methods))
    result = sampled.groupby(["subject", "record"])[methods].mean().groupby("subject").mean().reindex(sorted(source.subject.unique()))
    result["scored_anchors"] = sampled.groupby("subject").size().reindex(result.index, fill_value=0)
    return result


def slot_coordinates(archive, source, native_scale, cpu_decode_gap, recorded_raw_gap):
    slots = np.tile(np.arange(15), len(source))
    rows = source.loc[source.index.repeat(15), ["id", "subject", "record", "split", "hb_start"]].reset_index(drop=True)
    rows["slot"] = slots
    rows["first_hb_sample"] = np.rint(10*rows.hb_start).astype(int) + 20*slots
    rows["source_site"], rows["target_site"] = SOURCE_SITE, TARGET_SITE
    rows["decoder_to_relative_hb_factor"] = np.repeat(native_scale, 15)
    for branch, stream in enumerate(HB):
        rows[stream+"_id"] = archive["hard_ids"][:, branch].ravel()
        for color, color_index in (("HbO", 0), ("HbR", 1)):
            rows[f"CPU_minus_atlas_relative_{stream}_{color}"] = cpu_decode_gap[:, branch, :, color_index].ravel()
    rows["measured_centered_HbO_gap"] = recorded_raw_gap[..., 0].ravel()
    rows["measured_centered_HbR_gap"] = recorded_raw_gap[..., 1].ravel()
    return rows


def c4_sources(path, ledger, authority, surfaces, prior, sources):
    panel_dir = ROOT / prior["sources"]["A_fixed_ids"]["path"]
    atlas = ROOT / prior["sources"]["motif_summary"]["path"]
    pins = read(atlas)["paths"]
    panel = read(receipt(sources, "fixed_panel_receipt", panel_dir.with_name("panel.json")))
    if panel["identity"] != prior["parent"]:
        raise ValueError("C4 coordinate panel is not the fixed seed-17 surface")
    selector_fit = receipt(sources, "C4_train_fit", path / "train/frozen_fit.json")
    c3 = read(receipt(sources, "C3", RUN / "neighbor_motif/summary.json"))
    optodes = c3["lineage"]["topology"]["optodes"]
    if set(optodes[SOURCE_SITE]) & set(optodes[TARGET_SITE]):
        raise ValueError("The C4 outcome shares optical hardware with the source")
    for key in ("raw", "S", "O", "scale"):
        f = receipt(sources, "atlas_"+key, ROOT / pins[key]["path"])
        if sources["atlas_"+key]["sha256"] != pins[key]["sha256"]:
            raise ValueError(f"Old seed-17 atlas source {f.name} changed")
    slots, scored, people, verdicts = [], [], [], {}
    for split in ("train", "validation"):
        panel_data = panel_dir.with_name(split+".npz")
        with np.load(panel_data, allow_pickle=False) as part:
            scale_events, input_scale = part["events"], part["scale"][:, 1, 0].copy()
        np.testing.assert_array_equal(scale_events, ledger.loc[ledger.split.eq(split), "id"])
        sources["C4_"+split+"_source_scale"] = dict(path=str(panel_data.relative_to(ROOT)),
            inspected_array="scale[:,1,0]", array_sha256=sha256(input_scale.tobytes()).hexdigest())
        summary = read(receipt(sources, "C4_"+split, path / split / "summary.json"))
        if (summary["status"] != "completed" or summary["scored_split"] != split
                or summary["scope"] != dict(fit="train", score=["train", "validation"], test="forbidden", protected="forbidden")
                or summary["frozen_fit_sha256"] != file_sha256(selector_fit)
                or summary["c3_summary_sha256"] != sources["C3"]["sha256"]):
            raise ValueError("C4 scores lack the frozen public training identity")
        a_support = pd.read_csv(receipt(sources, "C4_"+split+"_anchor_support", path / split / "anchor_support.csv"))
        owner_people = pd.read_csv(receipt(sources, "C4_"+split+"_people", path / split / "people.csv"))
        verdicts[split] = {}
        for seed in (17, 43):
            file = receipt(sources, f"C4_{split}_positions_{seed}", path / split / f"predictions_{seed}.npz")
            with np.load(file, allow_pickle=False) as z:
                record = {k: z[k] for k in z.files}
            source = ledger.set_index("id", drop=False).loc[record["ids"]].reset_index(drop=True)
            if not (source.split.eq(split).all() and source.task.eq(TASKS[0]).all()
                    and source.dataset.eq("eeg_fnirs_single_trial").all() and not source.id.duplicated().any()):
                raise ValueError("C4 rows leave their registered public split or coordinate")
            anchors = source.iloc[record["event_row"]].reset_index(drop=True).assign(anchor=record["anchor"])
            approved = a_support.loc[a_support.scored & a_support.seed.eq(seed)]
            np.testing.assert_array_equal(anchors[["id", "subject", "record", "anchor"]], approved[["id", "subject", "record", "anchor"]])
            c4_people = c4_person_scores(record, source, anchors)
            registered = owner_people[owner_people.seed.eq(seed)].set_index("subject").loc[c4_people.index, c4_people.columns]
            np.testing.assert_allclose(c4_people, registered, rtol=1e-12, atol=1e-13, equal_nan=True)
            people.append(c4_people.reset_index().assign(split=split, seed=seed))
            verdict = next(a for a in summary["seeds"] if a["seed"] == seed)
            verdicts[split][str(seed)] = {k: v for k, v in verdict.items() if k != "nmse"}
            if seed != 17:
                continue
            leaf_ids = record["hard_ids"]
            joins = {name: int(np.count_nonzero(source_ids(bundle, source.id) != leaf_ids)) for name, bundle in surfaces.items()}
            verdicts[split][str(seed)]["task_lookup_id_mismatch"] = joins
            if (any(joins.values()) or summary["lineage"][str(seed)]["weights_sha256"] != prior["parent"]["checkpoint_sha256"]
                    or summary["lineage"][str(seed)]["selected_hard_id_sha256"] != sha256(leaf_ids.tobytes()).hexdigest()):
                raise ValueError("C4 authoritative hard IDs disagree with the scored task inputs")
            physical_scale = input_scale[pd.Index(scale_events).get_indexer(source.id)] / panel["gains"][TASKS[0]]
            if summary["lineage"][str(seed)]["native_scaling_sha256"] != sha256(physical_scale.tobytes()).hexdigest():
                raise ValueError("C4 per-event native output scale changed")
            atlas_rows = pd.Index(authority[0]).get_indexer(source.id)
            atlas_scale = np.load(ROOT / sources["atlas_scale"]["path"], allow_pickle=False, mmap_mode="r")
            np.testing.assert_array_equal(physical_scale, atlas_scale[atlas_rows, 1, 0])
            levels = {}
            for key in ("raw", "S", "O"):
                a = np.load(ROOT / sources["atlas_"+key]["path"], allow_pickle=False, mmap_mode="r")
                native = a[atlas_rows, 0].reshape(-1, 15, 20, 2).astype(np.float64) * physical_scale[:, None, None, None]
                levels[key] = native.mean(2)
            measured_gap = record["native_source_raw_levels"] - levels["raw"]
            measured_gap -= measured_gap[:, :2].mean(1, keepdims=True)
            decode_gap = record["native_source_hard_leaves"] - np.stack([levels[k] for k in "SO"], axis=1)
            verdicts[split][str(seed)].update(source_events=len(source), source_codes=int(leaf_ids.size),
                source_gain=panel["gains"][TASKS[0]], native_scale_range=[float(physical_scale.min()), float(physical_scale.max())],
                max_absolute_centered_measured_difference=float(np.abs(measured_gap).max()),
                max_absolute_cpu_vs_atlas_decode_difference=np.abs(decode_gap).max(axis=(0, 2, 3)).tolist())
            if float(np.abs(measured_gap).max()) > 1e-8:
                raise ValueError("Centered measured Hb is in a different coordinate")
            table = slot_coordinates(record, source, physical_scale, decode_gap, measured_gap)
            slots.append(table)
            donor_rows = [rows[rows >= 0] for rows in record["donor_event_rows"]]
            if any(len(row) != n or (row >= len(source)).any() for row, n in zip(donor_rows, approved.donors, strict=True)):
                raise ValueError("C4 donor support changed")
            anchors = anchors.assign(source_site=SOURCE_SITE, target_site=TARGET_SITE,
                first_hb_sample=np.rint(10*anchors.hb_start).astype(int)+20*anchors.anchor,
                earlier_anchor=anchors.anchor-3, later_anchor=anchors.anchor+3,
                same_condition_donor_ids=[";".join(source.id.iloc[i]) for i in donor_rows])
            columns = ["id", "subject", "record", "split", "condition", "source_site", "target_site", "anchor",
                       "first_hb_sample", "earlier_anchor", "later_anchor", "same_condition_donor_ids"]
            scored.append(anchors[columns])
    return pd.concat(slots), pd.concat(scored), pd.concat(people), verdicts


def run_followup(output):
    started, cpu = time.monotonic(), time.process_time()
    sources = {}
    prior = read(receipt(sources, "first_summary", FIRST / "summary.json"))
    for name in prior["tables"]:
        receipt(sources, "first_"+name, FIRST / name)
    receipt(sources, "followup_implementation", Path(__file__).resolve())
    parent = prior["parent"]
    ledger_path = receipt(sources, "ledger", ROOT / prior["sources"]["ledger"]["path"])
    if sources["ledger"]["sha256"] != parent["ledger_sha256"]:
        raise ValueError("First snapshot ledger changed")
    ledger = pd.read_csv(ledger_path)
    support = validation_support(ledger)
    with np.load(receipt(sources, "A_exact_ids", ROOT / prior["sources"]["A_fixed_ids"]["path"]), allow_pickle=False) as a:
        if json.loads(str(a["identity"].item())) != parent:
            raise ValueError("A fixed parent identity changed")
        authority = a["events"], a["ids"]
    np.testing.assert_array_equal(authority[0], ledger.id)
    replays = {"A1": authority, "A2": authority}
    first_inputs = {}
    for name in ("A_predictions", "D1_mental_arithmetic_task_predictions", "D1_mental_arithmetic_ids"):
        first_inputs[name] = receipt(sources, name, ROOT / prior["sources"][name]["path"])
        if sources[name]["sha256"] != prior["sources"][name]["sha256"]:
            raise ValueError(f"Earlier task source {name} changed")
    pairs, guards = [], {}
    a2 = RUN / "full_reader_teacher"
    a2_summary = read(receipt(sources, "A2_summary", a2 / "summary.json"))
    a2_budget = read(receipt(sources, "A2_budget", a2 / "budget.json"))
    a2_data = pd.read_csv(receipt(sources, "A2_task_predictions", a2 / "predictions.csv.gz")).query("scope == 'people'")
    if a2_summary["status"] != "completed" or a2_budget["identity"] != parent:
        raise ValueError("A2 did not use the same fitted tokenizer")
    selected_predictions = [
        pd.read_csv(first_inputs["A_predictions"]).query("method == 'pretrained_cross'").assign(route="A1"),
        a2_data.loc[a2_data.method.isin(A2)].assign(route="A2"),
        pd.read_csv(first_inputs["D1_mental_arithmetic_task_predictions"])
        .query("method == 'alpha_fusion__full'").assign(route="D1", reader_seed=0),
    ]
    d2_root = RUN / "code_alpha"
    d2 = read(receipt(sources, "D2_summary", d2_root / "summary.json"))
    state_path = receipt(sources, "D2_weights", d2_root / D2 / "weights.pt")
    d2_done = read(receipt(sources, "D2_done", state_path.with_name("done.json")))
    if (d2["status"] != "completed" or d2_done["status"] != "completed"
            or d2_done["weights_sha256"] != sources["D2_weights"]["sha256"] or d2_done["identity"]["parent"] != parent):
        raise ValueError("D2 no longer matches its fixed Hb parent")
    for task in TASKS:
        expected = support.loc[support.task.eq(task)]
        a2_tests = []
        for seed in SEEDS:
            for arm in A2:
                folder = a2 / task / arm / f"seed_{seed}/all_training"
                label = f"A2_{task}_{arm}_{seed}"
                done = read(receipt(sources, label+"_done", folder / "done.json"))
                receipt(sources, label+"_reader", folder / "checkpoint.pt")
                if (done["status"] != "completed" or done["identity"]["panel"] != parent or done["identity"]["seed"] != seed
                        or done["identity"]["intervention"]["method"] != arm or done["epoch"] != a2_budget["tasks"][task]["selected_epoch"]):
                    raise ValueError("A2 resolved reader does not match the scored arm")
                a2_tests.extend((arm, seed, ref, 0) for ref in ("raw_ordered", "id__full", "id__selected", "teacher_alone"))
            a2_tests.append((A2[1], seed, A2[0], seed))
        thresholds = prior["engineering_threshold"]
        pairs.extend(task_pairs("A2", a2_data.loc[a2_data.task.eq(task)], expected, a2_tests, thresholds))
        folder = d2_root / "evaluation" / task
        score = read(receipt(sources, f"D2_{task}_result", folder / "summary.json"))
        if (score["status"] != "completed" or score["identity"]["parent"] != parent
                or score["identity"]["fits"][D2]["weights_sha256"] != d2_done["weights_sha256"]):
            raise ValueError("D2 result is from another checkpoint")
        guards[task] = dict(passed=score["waveform_and_code_guards"][D2]["passed"], hard_alpha_passed=score["alpha_repair_passed"])
        d2_tasks = pd.read_csv(receipt(sources, f"D2_{task}_predictions", folder / "task_predictions.csv.gz")).assign(reader_seed=0)
        d2_refs = ("raw_fusion__full", "parent_fusion__full", "waveform_fusion__full", "alpha_fusion__full",
                   "retained_id__selected", "code_alpha_eeg__full", "code_alpha_hb__full", "code_alpha_late")
        pairs.extend(task_pairs("D2", d2_tasks, expected, [(D2+"_fusion__full", 0, ref, 0) for ref in d2_refs], thresholds))
        with np.load(receipt(sources, f"D2_{task}_ids", folder / "predictions.npz"), allow_pickle=False) as code:
            authorized = ledger.loc[ledger.task.eq(task)]
            np.testing.assert_array_equal(code["all_events"], authorized.id)
            np.testing.assert_array_equal(code[D2+"_ids"][:, 2:], authority[1][authorized.index, 2:])
            if task == TASKS[0]:
                replays["D2"] = code["all_events"], code[D2+"_ids"]
                selected_predictions.append(d2_tasks.query("method == 'code_alpha_fusion__full'").assign(route="D2"))
    with np.load(first_inputs["D1_mental_arithmetic_ids"], allow_pickle=False) as d1:
        replays["D1"] = d1["all_events"], d1["alpha_ids"]
    slots, anchors, c_people, verdicts = c4_sources(RUN / "neighbor_hard_retention", ledger, authority, replays, prior, sources)
    keys = ["id", "subject", "record", "condition"]
    pp = pd.concat(selected_predictions, ignore_index=True).query("task == 'mental_arithmetic'")
    keep = ["route", "method", "reader_seed", "prediction", "score_BL", "score_MA"]
    linked = anchors.query("split == 'validation'").merge(pp[keys + keep], on=keys, how="left", validate="one_to_many")
    if (linked["prediction"].isna().any() or linked.duplicated([*keys, "route", "method", "reader_seed"]).any()
            or linked.groupby(keys).size().nunique() != 1):
        raise ValueError("Some C4 held anchors lack a linked task prediction")
    people, effects = pd.concat([p for p, _ in pairs], ignore_index=True), pd.DataFrame([s for _, s in pairs])
    necessary = effects.loc[effects.reference.isin(["raw_ordered", "raw_fusion__full"])]
    passing = {route: {method: passing_tasks(block, TASKS) for method, block in group.groupby("method")}
               for route, group in necessary.groupby("route")}
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new snapshot directory")
    output.mkdir(parents=True, exist_ok=True)
    tables = {"source_slots.csv.gz": slots, "scored_anchors.csv": anchors, "c4_task_anchor_join.csv": linked,
              "c4_paired_people.csv": c_people,
              "task_paired_people.csv": people, "task_contrasts.csv": effects}
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False, compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None)
    combined = prior["primary_under_necessary_raw_comparison"] | passing
    primary = any(tasks for by_route in combined.values() for tasks in by_route.values())
    write_json(output / "summary.json", dict(
        status="completed", joint_endpoint_satisfied=bool(primary and prior["independent_people_repeats"]), version=2, parent=parent, c4=verdicts,
        task_primary_against_necessary_raw_references=combined,
        D1_representation_guards=prior["d1_representation_guards"], D2_representation_and_attribute_guards=guards,
        D2_weights_sha256=d2_done["weights_sha256"], B_native_reader_checkpoints=prior["b_reader_checkpoints"],
        C4_input_policy="C4 consumed retained GPU Hb IDs and performed CPU decoding only. A1/A2/D1/D2 consumed the same Hb codes on all scored and donor contexts. FpzAFz is a measured scoring site outside the four-site model input. Whole-context S and O leaves use the fixed native scale, then C4 centers source levels by the first two 2 s slots. CPU versus atlas decode discrepancies are retained in source_slots.csv.gz.",
        inference_scope="The 31/30 scored validation anchors arise from three supported MA people among four planned. Seed 43 shares the ancestor and is a separate vocabulary sensitivity. The task comparisons are on existing public people; the B readers and their native support are separate. D3 and the independent parent were not adjudicated here.",
        tables=list(tables), sources=sources, first_implementation_sha256=prior["sources"]["audit_implementation"]["sha256"],
        elapsed_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
    ))
