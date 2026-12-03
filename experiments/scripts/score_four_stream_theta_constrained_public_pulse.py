"""Matched frequency intervention through the actual R12 selector and frozen decision."""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch

import score_four_stream_theta_constrained_assignment as constraint
import score_four_stream_theta_constrained_shared_teacher as held_reader
import score_four_stream_theta_constrained_train as complete
import score_four_stream_theta_public_pulse as primary
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


ROOT, RUN, physical, normal, public = primary.ROOT, primary.RUN, primary.physical, primary.normal, primary.public
assignment, local, replay = primary.assignment, primary.local, primary.replay
BASE_OUT = constraint.OUT / "matched_pulse"
OUT = BASE_OUT / "public"
ARMS = ("theta", "constrained", "rotated_constrained")
SCORES = {
    "fit_constrained": ("constrained", "constrained", "true"),
    "fit_rotated": ("rotated_constrained", "rotated_constrained", "true"),
    "fixed_rotated": ("constrained", "rotated_constrained", "true"),
    "fixed_r10": ("constrained", "theta", "true"),
    "fixed_zero_gamma": ("constrained", "constrained", "zero"),
}
SEEDS = (1201, 1217)
VARIANTS = ["sham", *(f"{freq}Hz_{dose:g}uV" for dose in physical.DOSES for freq in physical.FREQUENCY)]


def binding(name, primary_pulse, cells):
    """Bind exact normal routes before access to any development event."""
    jobs = [job for cell in cells for job in cell]
    if (len(cells) != 2 or any(len(cell) != 3 for cell in cells) or len(set(jobs)) != len(jobs)
            or not all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in [name, primary_pulse, *jobs])):
        raise ValueError("secondary pulse requires exact true/rotated/R10 job names for both seeds")
    primary.protocol()
    return dict(name=name, primary_pulse=primary_pulse, cells=[list(cell) for cell in cells],
                pulse_protocol_sha256=file_sha256(primary.CONFIG), scorer_sha256=file_sha256(__file__),
                primary_scorer_sha256=file_sha256(primary.__file__), normal_scorer_sha256=file_sha256(normal.__file__),
                provider=public.sources(), constrained_sources={
                    key: file_sha256(file) for key, file in {
                        "operator": constraint.select_site_mix.__code__.co_filename,
                        "proposals": constraint.__file__, "full_training": complete.__file__,
                        "evidence_proposal": constraint.r11.__file__,
                    }.items()})


def frozen_job(name):
    plan = local.read(public.FREEZE)
    matches = [row for row in plan.get("theta_constrained_pulse_jobs", ()) if row.get("name") == name]
    if len(matches) != 1:
        raise ValueError("the single final freeze must name the secondary pulse job")
    job, = matches
    if job != binding(name, job["primary_pulse"], job["cells"]):
        raise ValueError("the final freeze does not bind this secondary pulse provider")
    primary_cells, frozen, digest = primary.frozen_pulse(job["primary_pulse"])
    cells = {}
    for seed, signed in zip(SEEDS, job["cells"], strict=True):
        cells[seed] = {}
        for arm, name in zip(("constrained", "rotated_constrained", "theta"), signed, strict=True):
            candidate, checked, sha = normal.frozen_job(name)
            prior = primary_cells[seed]["theta"]
            if (checked != plan or frozen != plan or sha != digest or candidate["grid"] != arm
                    or candidate["family"] != prior["family"] or candidate["mode"] != "learned"
                    or any(candidate[key] != prior[key] for key in ("seed", "parent", "epoch", "input_provider"))
                    or (arm == "theta" and candidate != prior)):
                raise ValueError("secondary pulse routes must use the same frozen cohort and nominal epoch")
            cells[seed][arm] = candidate
    return cells, plan, digest


def emit(encoder, state, template, wave, task, ids, books, device):
    """Recompute the entire native waveform grid and enforce the common trajectory floor."""
    batch = primary.normal_encoder.recipe()["batch"]
    if task == constraint.TASK:
        result, audit = constraint.proposals(encoder, state, template.to(device), wave, ids, books, device, batch)
        for fields in audit.values():
            if (np.any(fields["feasible_masks"] < 1)
                    or np.any(fields["selected_gain"] < (2 / 3) * fields["proposal_r10_gain"] - 1e-10)):
                raise ValueError("selection violates the shared R10 theta gain floor")
        return {key: result[key] for key in ARMS}, audit
    grids, _ = assignment.infer_arms(encoder, state, task, wave, ids)
    ids = grids["theta"].cpu().numpy().astype(np.uint16)
    return {key: ids for key in ARMS}, {}


@torch.inference_mode()
def wave_batch(encoder, state, template, task, wave, native_scale, meta, selected, expected, books, templates, device):
    indices = meta.index.get_indexer(selected.index)
    if (indices < 0).any():
        raise ValueError("pulse events must be inside the frozen normal inference batch")
    at = torch.as_tensor(indices, device=device)
    local_at = torch.arange(len(at), device=device)
    sites = torch.as_tensor(selected.site.to_numpy(), device=device)
    phases = torch.as_tensor(selected.phase.to_numpy(dtype=np.int64), device=device)
    slot = primary.protocol()["selection"]["slot"]
    ids = meta.id.to_numpy(dtype=str)
    clean, sham_audit = emit(encoder, state, template, wave, task, ids, books, device)
    baseline, scale = wave[at], native_scale[at]
    raw_power, raw_band = physical.native_bands(baseline, scale)
    measured, rows = [assignment.centered_theta(baseline)], []
    words, decoded, bands = {}, {}, {}
    for arm in ARMS:
        np.testing.assert_array_equal(clean[arm], expected[arm][:, :2])
        words[arm] = [expected[arm][indices]]
        decoded[arm] = physical.decode(encoder, torch.as_tensor(clean[arm][indices].astype(np.int64), device=device))
        bands[arm] = physical.native_bands(decoded[arm]["sum"], scale)
    for dose in physical.DOSES:
        for j, frequency in enumerate(physical.FREQUENCY):
            changed = wave.clone()
            intended = templates[j, phases] * dose
            changed[at, sites, slot] += intended / scale[local_at, sites, None]
            pulse = (changed[at] - baseline) * scale[..., None, None]
            torch.testing.assert_close(pulse[local_at, sites, slot], intended, rtol=3e-6, atol=5e-5)
            if pulse.count_nonzero() != pulse[local_at, sites, slot].count_nonzero():
                raise ValueError("unexpected addition outside the registered site and slot")
            encoded, audit = emit(encoder, state, template, changed, task, ids, books, device)
            power, db = physical.native_bands(changed[at], scale)
            measured.append(assignment.centered_theta(changed[at]))
            for arm in ARMS:
                grid = encoded[arm][indices]
                words[arm].append(np.concatenate((grid, expected[arm][indices, 2:]), axis=1))
                newer = physical.decode(encoder, torch.as_tensor(grid.astype(np.int64), device=device))
                response = physical.evaluate_response(decoded[arm], newer, pulse, scale, sites, local_at, slot,
                                                      bands[arm], physical.native_bands(newer["sum"], scale))
                fields = {key: val.cpu().numpy() for key, val in response.items()}
                for b, band in enumerate(("theta", "alpha")):
                    fields[f"measured_{band}_delta_dB"] = (db - raw_band)[local_at, sites, slot, b].cpu().numpy()
                    fields[f"measured_{band}_delta_uV2"] = (power - raw_power)[local_at, sites, slot, b].cpu().numpy()
                switch = grid != clean[arm][indices]
                for b, branch in enumerate(("S", "O")):
                    fields[f"{branch}_hard_changes"] = switch[:, b].sum((1, 2))
                for key, value in audit.get(arm, {}).items():
                    fields[key] = value[indices]
                    fields[f"sham_{key}"] = sham_audit[arm][key][indices]
                rows.append(selected.assign(arm=arm, dose_uV=dose, frequency_hz=frequency, **fields))
    return {arm: np.stack(all_words, axis=1) for arm, all_words in words.items()}, torch.stack(measured, dim=1), rows


def cases(words, measured, meta, xy, readouts, teachers, fold, device):
    output = []
    views = SCORES | ({"fit_r10": ("theta", "theta", "true")} if (1201, "theta") in readouts else {})
    task, = meta.task.unique()
    for seed in sorted({key[0] for key in readouts}):
        for name, (route, grid, mode) in views.items():
            model, offsets = readouts[seed, route]
            nominal, actual, hard_q, gain = primary.score_logic(task, words[grid], xy, model, offsets, device, mode)
            q = None
            if hard_q is not None:
                scale, weights = teachers[seed, route]
                coords = normal.fit.r10.centered_coordinates(measured.flatten(0, 1)[..., None], scale)
                q = ((coords @ weights).reshape(hard_q.shape), hard_q)
            output.append(replay.event_rows(meta, VARIANTS, nominal, actual, q, gain, name, seed, fold, True))
    return output


def score_batch(encoder, state, template, task, wave, scale, meta, selected, expected, books, templates, xy,
                readouts, teachers, fold, device):
    backend = torch.backends.mha.get_fastpath_enabled()
    try:
        recipe = primary.normal_encoder.recipe()
        torch.backends.mha.set_fastpath_enabled(recipe["mha_fastpath"]["assignment_eeg"])
        words, measured, waveform = wave_batch(
            encoder, state, template, task, wave, scale, meta, selected, expected, books, templates, device,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(backend)
    return waveform, cases(words, measured, selected, xy, readouts, teachers, fold, device)


def paired(people, index, source, comparisons, physical_values=False):
    fields = [key for key in people.select_dtypes(include="number").columns
              if key not in {"seed", "fold", "frequency_hz", "dose_uV", "phase", "site", "trials"}]
    table = people.groupby([*index, "arm", *source])[fields].mean()
    rows = []
    for dose in physical.DOSES:
        levels = [table.xs((dose, freq), level=source) if physical_values
                  else table.xs(f"{freq}Hz_{dose:g}uV", level=source[0]) for freq in physical.FREQUENCY]
        for target, control in comparisons:
            d = [level.xs(target, level="arm") - level.xs(control, level="arm") for level in levels]
            for label, frame in zip(("6Hz", "10Hz", "6Hz minus 10Hz"), (*d, d[0] - d[1]), strict=True):
                for _, group in frame.groupby(level="task"):
                    rows.append(physical.pulses.participant_intervals(group.dropna(axis="columns")).assign(
                        candidate=target, control=control, dose_uV=dose, contrast=label,
                    ))
    return pd.concat(rows, ignore_index=True)


def write(destination, roster, waveform, scores, identity):
    wave, events = pd.concat(waveform, ignore_index=True), pd.concat(scores, ignore_index=True)
    keys = physical.PERSON
    people = primary.decision_people(events)
    wave_columns = [key for key in wave if key.startswith(("S_", "O_", "sum_", "measured_", "decoded_"))]
    index = [*keys, "arm", "dose_uV", "frequency_hz"]
    wp = wave.groupby([*index, "condition"])[wave_columns].mean().groupby(level=index).mean().reset_index()
    comparisons = [("fit_constrained", name) for name in people.arm.unique() if name != "fit_constrained"]
    tables = {
        "roster.csv": roster, "selected_waveform.csv.gz": wave, "actual_decisions.csv.gz": events,
        "waveform_people.csv": wp, "decision_people.csv": people,
        "waveform_intervals.csv": paired(wp, keys, ["dose_uV", "frequency_hz"],
                                          [("constrained", "rotated_constrained"), ("constrained", "theta")], True),
        "decision_intervals.csv": pd.concat([paired(people, keys, ["variant"], comparisons).assign(seed="within_person_mean"),
             *(paired(part, keys, ["variant"], comparisons).assign(seed=seed) for seed, part in people.groupby("seed"))]),
    }
    expected_scores = len(roster) * events.seed.nunique() * len(VARIANTS) * people.arm.nunique()
    if (events.duplicated(["id", "arm", "seed", "variant"]).any() or len(events) != expected_scores
            or wave.duplicated(["id", "arm", "dose_uV", "frequency_hz"]).any()
            or len(wave) != len(roster) * len(ARMS) * (len(VARIANTS) - 1)):
        raise ValueError("every exact matched route must score the same unique observations")
    for filename, table in tables.items():
        physical.decision.full.csv_atomic(table, destination / filename)
    physical.decision.full.json_atomic(destination / "summary.json", dict(
        status="completed", selected_events=len(roster), people=roster.groupby("task").subject.nunique().to_dict(),
        doses_uV=physical.DOSES, waveform_frequencies_hz=physical.FREQUENCY,
        slot_seconds=[9, 11], waveform_support_seconds=1.6, both_proposal_trajectory_floors=2/3,
        signed_source=file_sha256(__file__), protocol_sha256=file_sha256(primary.CONFIG),
        physical_is_actual_hard_decode=True, labels_are_recorded_natural_conditions=True,
        files={key: file_sha256(destination / key) for key in tables}, **identity,
    ))


def trained_routes(parent, fold, panel, book, folder, device, seeds):
    """Read out the actual fold-held weighted model on its exact frozen input grid."""
    state, _, _, teacher_sha = replay.teacher_release(parent, fold, device)
    paths, readouts, teachers, preds, proofs = {}, {}, {}, [], {}
    lookup = torch.stack(assignment.site_lookup(state["slope"], book, device))
    for arm in ARMS[1:]:
        paths[arm] = constraint.load_constrained_panel(panel, fold, arm, folder, parent=parent)
    for seed in seeds:
        repeated = parent == "independent" and seed == 1217
        cfg, ordinary, tags, nested_root, _, _, config_path = held_reader.contract(parent, repeat=repeated)
        proof_path = ROOT / cfg["output"] / "fit" / f"fold_{fold}"
        receipt = local.read(proof_path / "summary.json")
        predictions_path = proof_path / "predictions.csv.gz"
        if (receipt["status"] != "completed" or receipt["scope"] != cfg["scope"] or receipt["parent"] != parent
                or receipt["config_sha256"] != file_sha256(config_path) or receipt["r10_teacher_sha256"] != teacher_sha
                or receipt["r12_encoder_sha256"] != file_sha256(folder / "encoder.pt")
                or receipt["files"]["predictions.csv.gz"] != file_sha256(predictions_path)):
            raise ValueError("held R12 pulse checkpoint receipt changed")
        preds.append(pd.read_csv(predictions_path, dtype={"id": str}).loc[lambda frame: frame.seed.eq(seed)])
        proofs[seed] = file_sha256(proof_path / "summary.json")
        scores, _, _ = held_reader.r10.nested_reader_source(seed, fold, cfg, panel, nested_root)
        for arm in ARMS[1:]:
            reader_folder = normal.trainer.fit_directory(parent, ordinary["reader_arm"], seed, fold, tag=tags[arm])
            task = constraint.TASK
            _, held = held_reader.rank.each_fold(panel[0], len(cfg["outer_folds"]))[task][fold]
            base, runtime, _ = held_reader.actual_heads(paths[arm], held, reader_folder, scores["outer_readers"][arm], device)
            options = receipt["scores"][str(seed)]["grids"][arm]
            gamma, t = options["gamma"]["true"], options["temperature"]["temperature"]
            packed = dict(scale=state["scale"], lookup=lookup, weights=state["weights"],
                          scoring={seed: {arm: {"gains": {"true": gamma, "time_shuffled": 0.}, "temperature": t}}})
            model = normal.CalibratedThetaDecision(base, runtime.books, normal.fit.build_offset(packed, runtime, seed, arm), t, 1.).to(device).eval()
            readouts[seed, arm] = (model, primary.offsets_for(model, packed, runtime, seed, arm))
            teachers[seed, arm] = (state["scale"], state["weights"]["true"])
    pred = pd.concat(preds, ignore_index=True).set_index(["seed", "method", "task", "id"])
    return paths, readouts, teachers, pred, proofs


def held_check(scored, archive):
    for table in scored:
        route = table.arm.iloc[0]
        if route not in ("fit_constrained", "fit_rotated"):
            continue
        method = dict(fit_constrained="constrained_learned", fit_rotated="rotated_constrained_learned")[route]
        seed = table.seed.iloc[0]
        actual = table.loc[table.variant.eq("sham")]
        task, = actual.task.unique()
        stored = archive.xs((seed, method, task), level=("seed", "method", "task")).loc[actual.id]
        np.testing.assert_allclose(actual[["actual_logit_0", "actual_logit_1"]], stored[["logit_0", "logit_1"]],
                                   rtol=6e-5, atol=1.5e-5)


@torch.inference_mode()
def held_score(parent, device, pilot, pilot_seed):
    began = time.monotonic()
    cfg, _ = constraint.contract(parent)
    root = ROOT / cfg["output"]
    suffix = f"pilot_{pilot_seed}" if pilot_seed is not None else ("pilot" if pilot else "full")
    target = BASE_OUT / "held_train" / parent / suffix
    seeds = (pilot_seed,) if pilot_seed is not None else SEEDS
    with owner_lock(target):
        if (target / "summary.json").exists():
            raise FileExistsError("retained held-training R12 pulse result")
        panel = assignment.training_panel(parent)
        ledger, _, xy, books, _ = panel
        folds = held_reader.rank.each_fold(ledger, len(cfg["folds"]))
        plan = physical.planned_events(ledger, physical.contract(), False)
        (wave, _), scale, native = assignment.measured_training_panel(ledger)
        encoder = local.parent_model(parent, panel).nets[0].to(device).eval()
        templates = physical.matched_templates(physical.contract()).to(device)
        size = primary.normal_encoder.recipe()["batch"]
        rows, waveform, scored, state_proof = [], [], [], {}
        torch.cuda.reset_peak_memory_stats(device)
        for fold in ([0] if pilot else cfg["folds"]):
            folder = root / f"fold_{fold}"
            r10_path = ROOT / assignment.contract(parent)["output"] / f"fold_{fold}"
            state = torch.load(r10_path / "encoder.pt", weights_only=True, map_location="cpu")
            r12 = torch.load(folder / "encoder.pt", weights_only=True, map_location="cpu")
            paths, models, teachers, archive, proof = trained_routes(parent, fold, panel, books[0], folder, device, seeds)
            base = assignment.read_grid(r10_path, panel, fold)[0]["theta"]
            state_proof[fold] = proof
            expected = {"theta": base, **{arm: paths[arm][1] for arm in ARMS[1:]}}
            for task, all_points in ledger.groupby("task", sort=False):
                _, held = folds[task][fold]
                selected = plan.loc[plan.index.intersection(held.index)]
                if pilot:
                    selected = selected.groupby("condition").head(2)
                rows.append(selected.assign(fold=fold))
                for start in range(0, len(all_points), size):
                    chunk = all_points.iloc[start:start + size]
                    picked = selected.loc[selected.index.isin(chunk.index)]
                    if picked.empty:
                        continue
                    ids = chunk.index.to_numpy()
                    values, records = score_batch(
                        encoder, state, r12["template"], task, wave[ids].to(device), scale[ids, 0].to(device), chunk, picked,
                        {arm: grid[ids] for arm, grid in expected.items()}, books[0], templates,
                        xy[picked.index.to_numpy()].to(device), models, teachers, fold, device,
                    )
                    held_check(records, archive)
                    waveform.extend(values)
                    scored.extend(records)
        write(target, pd.concat(rows), waveform, scored, dict(
            parent=parent, split="held_training_person", pilot=pilot, seeds=seeds, state_receipts=state_proof, native_source=native,
            elapsed_s=time.monotonic() - began, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device), invocation=os.environ.get("INVOCATION_ID"),
        ))
    return target


@torch.inference_mode()
def public_score(name, device):
    cells, plan, digest = frozen_job(name)
    candidate = cells[1201]["constrained"]
    parent = candidate["parent"]
    target = OUT / name
    pulse, = [row["primary_pulse"] for row in plan["theta_constrained_pulse_jobs"] if row["name"] == name]
    with owner_lock(target):
        if (target / "summary.json").exists():
            raise FileExistsError("retain the one public R12 controlled score")
        train = assignment.training_panel(parent)
        folder = ROOT / constraint.contract(parent)[0]["output"] / "complete_train"
        receipt = local.read(folder / "summary.json")
        params = folder / "encoder.pt"
        if (receipt["scope"] != constraint.contract(parent)[0]["scope"] or receipt["status"] != "completed"
                or receipt["parent"] != parent or receipt["tokenizer"] != train[-1]
                or receipt["files"]["encoder.pt"] != file_sha256(params)):
            raise ValueError("secondary pulse requires the exact all-train encoder")
        payload = torch.load(params, weights_only=True, map_location="cpu")
        network = local.parent_model(parent, train).to(device).eval()
        models, teachers = {}, {}
        for arm in ARMS:
            panel = (primary.full.load_full_assignment_panel(train, parent, arm) if arm == "theta"
                     else complete.load_full_constrained_panel(train, parent, arm))
            for seed in SEEDS:
                model, runtime, packed = normal.open_model(cells[seed][arm], panel, device)
                teachers[seed, arm] = packed["scale"], packed["weights"]["true"]
                models[seed, arm] = model, primary.offsets_for(model, packed, runtime, seed, arm)
        if not (public.OUT / parent / "summary.json").is_file():
            raise ValueError("score the exact normal public cohort before the secondary pulse")
        prior = primary.OUT / pulse
        recorded = local.read(prior / "summary.json")
        if (recorded["status"] != "completed" or recorded["final_freeze_sha256"] != digest
                or recorded["parent"] != parent or recorded["files"]["roster.csv"] != file_sha256(prior / "roster.csv")):
            raise ValueError("secondary pulse requires the exact primary public roster from the same freeze")
        historical, panel, proof, _ = public.load_validation_panel(candidate, plan, digest, device)
        ledger, _, xy, books, _ = panel
        positions, (wave, _), scale, source = public.load_frozen_measurements(candidate, plan, digest, ledger)
        if source != proof["measurements"]:
            raise ValueError("secondary pulse and normal routes use differing measurements")
        cohort = ledger.iloc[positions].reset_index(drop=True)
        selected, eligible = primary.event_plan(cohort, primary.protocol())
        roster = pd.read_csv(prior / "roster.csv", dtype={"id": str})
        pd.testing.assert_frame_equal(selected[["id", "site", "phase"]].reset_index(drop=True),
                                      roster[["id", "site", "phase"]], check_dtype=False)
        normal_grids, _ = public.retained_arrays(
            public.OUT / parent, proof["bound"], cohort, historical[1][positions],
            [grid for grid in proof["bound"]["grids"] if grid != "historical"],
        )
        templates = physical.matched_templates(physical.contract()).to(device)
        size = primary.normal_encoder.recipe()["batch"]
        values, records = [], []
        for task, points in cohort.groupby("task", sort=False):
            for start in range(0, len(points), size):
                chunk = points.iloc[start:start + size]
                ids = chunk.index.to_numpy()
                picked = selected.loc[selected.index.isin(ids)]
                if picked.empty:
                    continue
                result, decisions = score_batch(
                    network.nets[0], payload["native_state"], payload["template"], task,
                    wave[ids].to(device), scale[ids, 0].to(device), chunk, picked,
                    {arm: normal_grids[arm][ids] for arm in ARMS}, books[0], templates,
                    xy[positions[picked.index]].to(device), models, teachers, -1, device,
                )
                values.extend(result)
                records.extend(decisions)
        physical.decision.full.csv_atomic(eligible, target / "eligible.csv")
        write(target, selected, values, records, dict(
            parent=parent, split="validation", seeds=SEEDS, eligible_events=len(cohort), final_freeze_sha256=digest, job=name,
            state_receipts={seed: {arm: route["name"] for arm, route in cell.items()} for seed, cell in cells.items()},
            native_source=source, eligible_sha256=file_sha256(target / "eligible.csv"),
            exact_primary_pulse_receipt=file_sha256(prior / "summary.json"),
            exact_normal_grid_receipt=file_sha256(public.OUT / parent / "summary.json"),
        ))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "held", "score", "binding"))
    parser.add_argument("--parent", choices=local.PARENTS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-seed", type=int, choices=SEEDS)
    parser.add_argument("--job")
    parser.add_argument("--primary-pulse")
    parser.add_argument("--cell", action="append", default=[], metavar="TRUE,ROTATED,R10")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "synthetic":
        primary.protocol()
        physical.synthetic(physical.contract())
    elif args.stage == "held":
        if not args.parent or (args.pilot_seed is not None and not args.pilot):
            parser.error("provide the exact held-training parent and use one seed only for a pilot")
        print(held_score(args.parent, torch.device(args.device), args.pilot, args.pilot_seed), flush=True)
    elif args.stage == "binding":
        if not args.job or not args.primary_pulse:
            parser.error("provide secondary and primary pulse job names plus both exact model cells")
        print(json.dumps(binding(args.job, args.primary_pulse, [row.split(",") for row in args.cell]), indent=2))
    else:
        if not args.job:
            parser.error("provide the exact job from the sole final freeze")
        print(public_score(args.job, torch.device(args.device)), flush=True)


if __name__ == "__main__":
    main()
