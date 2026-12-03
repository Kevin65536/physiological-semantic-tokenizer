"""Single-freeze paired theta/alpha input replay on the complete confirmed public panel."""

import argparse
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd
import torch
import yaml

import four_stream_theta_normal as normal_encoder
import score_four_stream_shared_theta_deployment as normal
import score_four_stream_theta_assignment_full as full
import score_four_stream_theta_assignment_public as public
import score_four_stream_theta_perturbation as physical
import score_four_stream_theta_perturbation_tasks as prior_task
import score_four_stream_theta_shared_teacher_perturbation as replay
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_eeg_offset import EEGMarginOffset
from src.utils.io import file_sha256


ROOT, RUN, assignment, local = physical.ROOT, physical.RUN, physical.assignment, physical.local
CONFIG = physical.CONFIG.with_name("four_stream_theta_public_pulse_v1.yaml")
OUT = physical.OUT / "public"
FIXED = {
    "fixed_theta": ("theta", "true"),
    "fixed_nearest": ("nearest", "true"),
    "fixed_matched": ("matched", "true"),
    "fixed_time_words": ("shuffled", "true"),
    "fixed_time_teacher": ("theta", "time_shuffled"),
    "fixed_zero_gamma": ("theta", "zero"),
    "fixed_restore_s": ("restore_s", "true"),
    "fixed_restore_o": ("restore_o", "true"),
}
GRIDS = ("theta", "nearest", "matched", "shuffled")


def protocol():
    spec = yaml.safe_load(CONFIG.read_text())
    recipe, trained = physical.contract(), normal.fit.contract()[0]
    if (spec["schema"] != "four_stream_theta_public_pulse_v1" or ROOT / spec["output"] != OUT
            or spec["scope"] != trained["scope"] or ROOT / spec["basis"] != physical.CONFIG
            or ROOT / spec["deployment"] != normal.fit.CONFIG or spec["selection"] != recipe["selection"]
            or spec["expected_people"] != {"mental_arithmetic": 4, "wg": 5}
            or spec["fixed_cases"] != list(FIXED)):
        raise ValueError("public pulses must repeat the fixed building blocks and support")
    return spec


def binding(name, cells):
    """Prepare the immutable pulse-job stanza without opening any public array."""
    jobs = [job for cell in cells for job in cell]
    if (len(cells) != 2 or any(len(cell) != len(GRIDS) for cell in cells)
            or not all(re.fullmatch(r"[A-Za-z0-9_-]+", entry) for entry in [name, *jobs])
            or len(set(jobs)) != len(jobs)):
        raise ValueError("pulse job needs unique final-frozen normal and control job names")
    protocol()
    return dict(
        name=name, cells=[list(cell) for cell in cells], pulse_protocol_sha256=file_sha256(CONFIG),
        matched_input_config_sha256=file_sha256(physical.CONFIG),
        scorer_sha256=file_sha256(__file__), physical_measurement_sha256=file_sha256(physical.__file__),
        trained_pulse_replay_sha256=file_sha256(replay.__file__), input_provider=public.sources(),
        normal_scorer_sha256=file_sha256(normal.__file__), normal_recipe=normal_encoder.recipe_identity(),
    )


def frozen_pulse(name):
    freeze = public.FREEZE
    plan = local.read(freeze)
    rows = [job for job in plan.get("theta_pulse_jobs", ()) if job.get("name") == name]
    if len(rows) != 1:
        raise ValueError("the single final freeze must name the exact pulse confirmation job")
    row = rows[0]
    if row != binding(name, row["cells"]):
        raise ValueError("final freeze does not bind the exact pulse provider, protocol and scorer")
    digest = file_sha256(freeze)
    cells = {}
    for seed, jobs in zip((1201, 1217), row["cells"], strict=True):
        cell = {}
        for arm, job in zip(GRIDS, jobs, strict=True):
            receipt, recorded, sha = normal.frozen_job(job)
            if (recorded != plan or sha != digest or receipt["grid"] != arm or receipt["seed"] != seed
                    or receipt["family"] != "shared_theta" or receipt["mode"] != "learned"
                    or receipt["input_provider"] != row["input_provider"]):
                raise ValueError("pulse route is outside the learned shared-theta job and controls")
            cell[arm] = receipt
        cells[seed] = cell
    normal_job = cells[1201]["theta"]
    if any(receipt[field] != normal_job[field] for cell in cells.values() for receipt in cell.values()
           for field in ("parent", "epoch", "provider_fit_sha256")):
        raise ValueError("all pulse routes must share the same grid emitter, roster and fit epoch")
    return cells, plan, digest


def event_plan(meta, spec):
    if (not meta.id.is_unique or not meta.split.eq("validation").all()
            or meta.groupby("task").subject.nunique().to_dict() != spec["expected_people"]):
        raise ValueError("required exact fixed public development population")
    chosen, all_counts = [], []
    requested = spec["selection"]["trials_per_person_class"]
    salt = spec["selection"]["salt"]
    for key, rows in meta.groupby([*physical.PERSON, "condition"], sort=True):
        ordered = sorted(rows.index, key=lambda i: sha256(f"{salt}:{rows.id.at[i]}".encode()).digest())
        if len(ordered) < requested:
            raise ValueError("registered public person/class cannot support balanced quadrature")
        take = rows.loc[ordered[:requested]].copy()
        phase = sorted(take.index, key=lambda i: sha256(f"phase/{take.id.at[i]}".encode()).digest())
        shift = int.from_bytes(sha256(f"{salt}:{key[1:3]}".encode()).digest()[:2], "little")
        take["site"] = (np.arange(len(take)) + shift) % 4
        take["phase"] = pd.Series(np.arange(4, dtype=np.int64), index=phase)
        chosen.append(take)
        all_counts.append(dict(zip([*physical.PERSON, "condition"], key, strict=True),
                               available=len(rows), selected=len(take)))
    result = pd.concat(chosen).sort_index()
    expected = normal.trainer.ordered.TASKS
    group = result.groupby(physical.PERSON).condition.agg(set)
    if (any(conditions != set(expected[key[0]]) for key, conditions in group.items())
            or len(group) != sum(spec["expected_people"].values())):
        raise ValueError("both recorded classes are required in every public participant")
    return result, pd.DataFrame(all_counts)


def warm_models(cells, device):
    """Restore every all-train state before any call to the authorized public split."""
    candidate = cells[1201]["theta"]
    parent = candidate["parent"]
    train = assignment.training_panel(parent)
    folder, _, source = full.fit_source(train, parent)
    if file_sha256(folder / "release.json") != candidate["provider_fit_sha256"]:
        raise ValueError("full-train provider changed since the final freeze")
    routes, teachers = {}, {}
    for name in GRIDS:
        panel = full.load_full_assignment_panel(train, parent, name, folder)
        for seed, cell in cells.items():
            model, runtime, packed = normal.open_model(cell[name], panel, device)
            routes[seed, name] = (model, offsets_for(model, packed, runtime, seed, name))
            current = (packed["scale"], packed["weights"]["true"])
            if name == "theta":
                teachers[seed] = current
            else:
                for expected, actual in zip(teachers[seed], current, strict=True):
                    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    state = torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True)
    if (source["encoder_sha256"] != file_sha256(folder / "encoder.pt") or state["fold"] != "all_train"):
        raise ValueError("pulse encoding requires the same full-training native θ assignment map")
    network = local.parent_model(parent, train).to(device).eval()
    return network.nets[0], state, routes, teachers


def score_logic(task, words, xy, model, offsets, device, kind):
    tensor = torch.as_tensor(words.reshape(-1, 4, 4, 15).astype(np.int64), device=device)
    geometry = xy.repeat_interleave(words.shape[1], dim=0)
    ordinary, _ = model.nominal(task, tensor, geometry)
    if task != normal.TASK:
        calibrated = model(task, tensor, geometry)
        torch.testing.assert_close(calibrated, ordinary / model.ma_temperature.to(ordinary), rtol=0, atol=0)
        torch.testing.assert_close(calibrated.argmax(-1), ordinary.argmax(-1), rtol=0, atol=0)
        return (ordinary.mean(1).reshape(*words.shape[:2], 2),
                calibrated.mean(1).reshape(*words.shape[:2], 2), None, 0.)
    temperature = model.temperature.to(ordinary)
    calibrated = ordinary / temperature
    active, unit, gain = offsets[kind]
    q = unit.margin(tensor).reshape(words.shape[:2])
    if kind == "true":
        adjusted = model(task, tensor, geometry)
        torch.testing.assert_close(
            adjusted, EEGMarginOffset.offset_heads(calibrated, active.margin(tensor)), rtol=0, atol=0,
        )
    else:
        adjusted = EEGMarginOffset.offset_heads(calibrated, active.margin(tensor))
    torch.testing.assert_close(adjusted[:, 1], calibrated[:, 1], rtol=0, atol=0)
    return (calibrated.mean(1).reshape(*words.shape[:2], 2),
            adjusted.mean(1).reshape(*words.shape[:2], 2), q, gain)


def offsets_for(model, packed, runtime, seed, grid):
    fit = normal.fit
    unit = fit.build_offset(packed, runtime, seed, grid, "true", gain=1.)
    time = fit.build_offset(packed, runtime, seed, grid, "time_shuffled")
    return {
        "true": (model.offset, unit, float(model.offset.gain)),
        "time_shuffled": (time, fit.build_offset(packed, runtime, seed, grid, "time_shuffled", gain=1.), float(time.gain)),
        "zero": (fit.build_offset(packed, runtime, seed, grid, "true", gain=0.), unit, 0.),
    }


@torch.inference_mode()
def replay_batch(encoder, state, task, eeg, scale, meta, selected, expected_words, templates, device, slot):
    # Keep the same complete native batch size as the signed normal forward.
    in_scope = meta.index.get_indexer(selected.index)
    if (in_scope < 0).any():
        raise ValueError("pulse selection departed from the exact normal batch")
    at = torch.as_tensor(in_scope, device=device)
    local_at = torch.arange(len(selected), device=device)
    sites = torch.as_tensor(selected.site.to_numpy(), device=device)
    phases = torch.as_tensor(selected.phase.to_numpy().astype(np.int64), device=device)
    events = meta.id.to_numpy(dtype=str)
    restored_hb = expected_words["theta"][in_scope, 2:]

    def join_hb(eeg_ids):
        raw = eeg_ids[at].cpu().numpy().astype(np.uint16)
        return np.concatenate((raw, restored_hb), axis=1)

    old, diag = physical.checked_clean(encoder, state, task, eeg, events)
    support = physical.budget_support(old, diag)
    for name, ids in old.items():
        np.testing.assert_array_equal(join_hb(ids), expected_words[name][in_scope])
    before = {name: physical.decode(encoder, words[at]) for name, words in old.items()}
    base_band = {name: physical.native_bands(sig["sum"], scale[at]) for name, sig in before.items()}
    baseline = eeg[at]
    raw_power, raw_band = physical.native_bands(baseline, scale[at])
    encodings = {name: [join_hb(words)] for name, words in old.items()}
    measured = [assignment.centered_theta(baseline)]
    variance = state["maps"][task]["variance"].to(device)[None, :, None]
    lookup = assignment.site_lookup(state["maps"][task]["slope"],
                                    [encoder.branches[key]["quantizer"].codebook for key in ("S", "O")], device)
    normal_rows = []
    for name, decoded in before.items():
        hard_theta = physical.theta_estimate(old[name][at], lookup)
        native_error = (decoded["sum"] - baseline) * scale[at, :, None, None]
        normal_rows.append(selected.assign(
            arm=name, voltage_mse_uV2=native_error.square().mean((1, 2, 3)).cpu().numpy(),
            familiar_theta_nmse=((hard_theta - measured[0]).square() / variance).mean((1, 2)).cpu().numpy(),
            sham_agreement=1., **{key: value[at].cpu().numpy() for key, value in support.items()},
        ))
    rows = []
    for dose in physical.DOSES:
        for fi, frequency in enumerate(physical.FREQUENCY):
            changed = eeg.clone()
            expected = templates[fi, phases] * dose
            changed[at, sites, slot] += expected / scale[at, sites, None]
            pulse = (changed[at] - baseline) * scale[at, :, None, None]
            torch.testing.assert_close(pulse[local_at, sites, slot], expected, rtol=3e-6, atol=5e-5)
            if pulse.count_nonzero() != pulse[local_at, sites, slot].count_nonzero():
                raise ValueError("native voltage was changed outside the registered pulse coordinate")
            choices, support = assignment.infer_arms(encoder, state, task, changed, events)
            detail = physical.budget_support(choices, support)
            p, dB = physical.native_bands(changed[at], scale[at])
            measured.append(assignment.centered_theta(changed[at]))
            for name, ids in choices.items():
                encodings[name].append(join_hb(ids))
                decoded = physical.decode(encoder, ids[at])
                wave = physical.evaluate_response(
                    before[name], decoded, pulse, scale[at], sites, local_at, slot,
                    base_band[name], physical.native_bands(decoded["sum"], scale[at]),
                )
                for j, band in enumerate(("theta", "alpha")):
                    wave[f"measured_{band}_delta_dB"] = (dB - raw_band)[local_at, sites, slot, j]
                    wave[f"measured_{band}_delta_uV2"] = (p - raw_power)[local_at, sites, slot, j]
                change = ids[at].ne(old[name][at])
                for j, branch in enumerate(("S", "O")):
                    wave[f"{branch}_target_word_changed"] = change[local_at, j, sites, slot]
                    wave[f"{branch}_word_changes"] = change[:, j].sum((1, 2))
                wave.update({key: value[at] for key, value in detail.items()})
                rows.append(selected.assign(arm=name, frequency_hz=frequency, dose_uV=dose,
                                            **{key: values.cpu().numpy() for key, values in wave.items()}))
    return {name: np.stack(ids, axis=1) for name, ids in encodings.items()}, torch.stack(measured, dim=1), rows, normal_rows


def paired_tables(people):
    sample = people.groupby([*physical.PERSON, "arm", "variant"]).mean(numeric_only=True)
    metrics = ["absolute_nominal_delta", "nominal_switched", "absolute_calibrated_delta", "calibrated_switched",
               "gamma", "q_error_sq", "q_sign_match", "natural_ba_change_from_sham", "natural_nll_change_from_sham",
               "calibrated_ba_change_from_sham", "calibrated_nll_change_from_sham"]
    output = []
    pairs = [("fixed_theta", name) for name in FIXED if name != "fixed_theta"]
    pairs.extend(("fit_theta", name) for name in sample.index.get_level_values("arm").unique()
                 if name.startswith("fit_") and name != "fit_theta")
    for dose in physical.DOSES:
        for name, other in pairs:
            responses = {}
            for freq in physical.FREQUENCY:
                phase = sample.xs(f"{freq}Hz_{dose:g}uV", level="variant")
                responses[f"{freq}Hz"] = phase.xs(name, level="arm")[metrics] - phase.xs(other, level="arm")[metrics]
            responses["6Hz minus 10Hz"] = responses["6Hz"] - responses["10Hz"]
            for tag, table in responses.items():
                for _, values in table.groupby(level="task"):
                    active = values.dropna(axis="columns")
                    if len(active.columns):
                        output.append(physical.pulses.participant_intervals(active).assign(
                            comparison=f"{name} minus {other}", dose_uV=dose, contrast=tag,
                        ))
    return pd.concat(output, ignore_index=True)


def decision_people(events):
    """Preserve the actual separately calibrated MA score in the reused paired summary."""
    people = prior_task.summarize(events)
    keys = [*physical.PERSON, "arm", "seed", "variant"]
    ma = events.loc[events.task.eq(normal.ma_calibration.TASK)]
    additional = []
    metrics = ("calibrated_ba", "calibrated_nll", "calibrated_macro_f1", "calibrated_switched",
               "calibrated_delta", "absolute_calibrated_delta")
    for identity, part in ma.groupby(keys):
        ordered = part.sort_values("id").reset_index(drop=True)
        logits = torch.as_tensor(ordered[["actual_logit_0", "actual_logit_1"]].to_numpy())
        values, = normal.trainer.full.curve_person_rows(logits, ordered, normal.trainer.ordered.TASKS[identity[0]])
        means = ordered.assign(absolute_calibrated_delta=ordered.calibrated_delta.abs()).groupby("condition")[list(metrics[3:])].mean().mean()
        additional.append(dict(zip(keys, identity, strict=True), calibrated_ba=values["ba"], calibrated_nll=values["nll"],
                               calibrated_macro_f1=values["macro_f1"], **means.to_dict()))
    ma_update = pd.DataFrame(additional).set_index(keys)
    complete = people.set_index(keys)
    complete.loc[ma_update.index, list(metrics)] = ma_update
    return replay.gamma_summary(events, complete.reset_index())


@torch.inference_mode()
def score(name, device):
    cells, plan, digest = frozen_pulse(name)
    encoder, state, routes, teachers = warm_models(cells, device)
    candidate = cells[1201]["theta"]
    parent = candidate["parent"]
    destination = OUT / name
    with owner_lock(destination):
        if (destination / "summary.json").exists():
            raise FileExistsError("the single frozen public score is retained")
        if not (public.OUT / parent / "summary.json").is_file():
            raise ValueError("the exact normal grid must be retained first for same-model sham verification")
        historical, board, proof, fresh = public.load_validation_panel(candidate, plan, digest, device)
        ledger, normal_words, geometry, _, _ = board
        rows, (eeg, _), scale, source = public.load_frozen_measurements(candidate, plan, digest, ledger)
        if source != proof["measurements"]:
            raise ValueError("controlled pulse and normal public data have different source receipts")
        cohort = ledger.iloc[rows].reset_index(drop=True)
        normal_grids, _ = public.retained_arrays(
            public.OUT / parent, proof["bound"], cohort, historical[1][rows],
            [grid for grid in proof["bound"]["grids"] if grid != "historical"],
        )
        np.testing.assert_array_equal(normal_grids["theta"], normal_words[rows])
        np.testing.assert_array_equal(normal_grids["fresh__theta"], fresh[rows])
        spec = protocol()
        selected, support = event_plan(cohort, spec)
        templates = physical.matched_templates(physical.contract()).to(device)
        variants = ["sham", *(f"{f}Hz_{d:g}uV" for d in physical.DOSES for f in physical.FREQUENCY)]
        all_wave, all_normal, downstream = [], [], []
        before = torch.backends.mha.get_fastpath_enabled()
        recipe = normal_encoder.recipe()
        batch = recipe["batch"]
        for task, part in cohort.groupby("task", sort=False):
            groups = part.index.to_numpy()
            for at in range(0, len(groups), batch):
                chunk = groups[at:at + batch]
                target = selected.loc[selected.index.isin(chunk)]
                if target.empty:
                    continue
                try:
                    torch.backends.mha.set_fastpath_enabled(recipe["mha_fastpath"]["assignment_eeg"])
                    words, measured, waveform, clean = replay_batch(
                        encoder, state, task, eeg[chunk].to(device), scale[chunk, 0].to(device), cohort.iloc[chunk],
                        target, {grid: normal_grids[grid][chunk] for grid in GRIDS},
                        templates, device, spec["selection"]["slot"],
                    )
                finally:
                    torch.backends.mha.set_fastpath_enabled(before)
                all_wave.extend(waveform)
                all_normal.extend(clean)
                words.update(replay.branch_controls(words))
                words["theta_fresh_hb"] = words["theta"].copy()
                words["theta_fresh_hb"][:, :, 2:] = fresh[rows[target.index], None, 2:]
                np.testing.assert_array_equal(words["theta_fresh_hb"][:, 0], fresh[rows[target.index]])
                xy = geometry[rows[target.index.to_numpy()]].to(device)
                cases = {f"fit_{key}": (key, key, "true") for key in GRIDS}
                cases |= {key: ("theta", *value) for key, value in FIXED.items()}
                cases["fit_theta_fresh_hb"] = ("theta", "theta_fresh_hb", "true")
                for seed in cells:
                    measured_q = None
                    if task == normal.TASK:
                        scale_q, weights = teachers[seed]
                        coordinates = normal.fit.r10.centered_coordinates(measured.flatten(0, 1)[..., None], scale_q)
                        measured_q = (coordinates @ weights).reshape(measured.shape[:2])
                    for case, (model_name, word_name, teacher) in cases.items():
                        model, offsets = routes[seed, model_name]
                        nominal, actual, hard_q, gain = score_logic(
                            task, words[word_name], xy, model, offsets, device, teacher,
                        )
                        q = None if hard_q is None else (measured_q, hard_q)
                        downstream.append(replay.event_rows(target, variants, nominal, actual, q, gain,
                                                            case, seed, -1, True))
        wave = pd.concat(all_wave, ignore_index=True)
        clean = pd.concat(all_normal, ignore_index=True)
        events = pd.concat(downstream, ignore_index=True)
        if (wave.duplicated(["id", "arm", "dose_uV", "frequency_hz"]).any()
                or len(wave) != len(selected) * len(GRIDS) * (len(variants) - 1)
                or events.duplicated(["id", "arm", "seed", "variant"]).any()
                or len(events) != len(selected) * len(cases) * len(cells) * len(variants)):
            raise ValueError("public pulse arms must all have the same complete, paired event support")
        truths = decision_people(events)
        contrasts = pd.concat([paired_tables(truths).assign(seed="averaged_within_person"),
                               *(paired_tables(part).assign(seed=seed) for seed, part in truths.groupby("seed"))], ignore_index=True)
        physical_people, normal_people, physical_intervals = physical.people_tables(wave, clean)
        tables = {"eligible.csv": support, "roster.csv": selected, "physical_events.csv.gz": wave,
                  "physical_people.csv": physical_people, "physical_intervals.csv": physical_intervals,
                  "normal_physical_people.csv": normal_people, "events.csv.gz": events, "people.csv": truths,
                  "paired_intervals.csv": contrasts}
        for path, output in tables.items():
            physical.decision.full.csv_atomic(output, destination / path)
        physical.decision.full.json_atomic(destination / "summary.json", dict(
            status="completed", scope=spec["scope"], final_freeze_sha256=digest,
            job=name, parent=parent, seeds=list(cells), selected_events=len(selected),
            eligible_events=len(cohort), people=cohort.groupby("task").subject.nunique().to_dict(),
            waveform_units="µV", slot_seconds_from_marker=[9, 11], duration_seconds=1.6,
            phase_count=4, frequencies_hz=physical.FREQUENCY, slot_rms_uV=physical.DOSES,
            gamma={seed: routes[seed, "theta"][1]["true"][2] for seed in cells}, exact_sham_matches_normal_ids=True,
            normalized_Hb_replay="canonical candidate archived Hb and separate fresh-raw-Hb candidate",
            signed_normal_jobs={seed: {arm: job["name"] for arm, job in cell.items()} for seed, cell in cells.items()},
            measurement_source=source, native_id_receipt=file_sha256(public.OUT / parent / "summary.json"),
            trained={seed: cells[seed]["theta"]["full_theta_fit_sha256"] for seed in cells},
            scope_of_labels="original recorded condition", files={key: file_sha256(destination / key) for key in tables},
        ))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "binding", "score"))
    parser.add_argument("--job")
    parser.add_argument("--cell", action="append", default=[], metavar="THETA,NEAREST,MATCHED,SHUFFLED")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "synthetic":
        protocol()
        physical.synthetic(physical.contract())
    elif args.stage == "binding":
        if not args.job:
            parser.error("binding requires the pulse job and two cells in seed order 1201, 1217")
        print(json.dumps(binding(args.job, [item.split(",") for item in args.cell]), indent=2))
    else:
        if not args.job:
            parser.error("provide the exact pulse job from the existing final freeze")
        print(score(args.job, torch.device(args.device)), flush=True)


if __name__ == "__main__":
    main()
