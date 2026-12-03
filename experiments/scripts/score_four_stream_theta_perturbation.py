"""Replay matched native theta and alpha additions through exact R10 EEG hard assignments."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_observation_perturbation as pulses
import score_four_stream_theta_assignment as assignment
from run_dual_component_tokenizer import owner_lock
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.utils.io import file_sha256, save_npz_atomic


ROOT, RUN, local, decision = assignment.ROOT, assignment.RUN, assignment.local, assignment.decision
CONFIG = assignment.CONFIG.with_name("four_stream_theta_perturbation_v1.yaml")
OUT = RUN / "theta_perturbation"
PARENTS = ("original", "independent")
PERSON = ["task", *decision.full.PERSON]
FREQUENCY = (6, 10)
DOSES = (4., 8.)
ARMS = assignment.ARMS
COMPONENTS = assignment.PHYSICAL


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    if (spec["schema"] != "four_stream_theta_perturbation_v1" or ROOT / spec["output"] != OUT
            or spec["scope"] != assignment.contract()["scope"] or tuple(spec["parents"]) != PARENTS
            or tuple(spec["tasks"]) != assignment.TASKS or spec["folds"] != [0, 1, 2]
            or tuple(spec["arms"]) != ARMS or spec["selection"]["trials_per_person_class"] != 4
            or spec["selection"]["slot"] != 7 or spec["waveforms"] != {
                "frequency_hz": list(FREQUENCY), "slot_rms_uV": list(DOSES),
                "half_support_seconds": .8, "phase_count": 4,
            }):
        raise ValueError("unregistered train-only matched theta intervention protocol")
    return spec


def planned_events(ledger, spec, pilot):
    plan = pulses.roster(ledger, spec["selection"], pilot=False)
    phase = np.full(len(plan), -1, dtype=np.int64)
    for indices in plan.groupby([*PERSON, "condition"], sort=True).indices.values():
        if len(indices) != 4:
            raise ValueError("requires four fixed phases per person and condition")
        ordered = sorted(indices, key=lambda i: sha256(f"phase/{plan.id.iloc[i]}".encode()).digest())
        phase[ordered] = np.arange(4)
    if (phase < 0).any():
        raise ValueError("unassigned phase")
    plan = plan.assign(phase=phase)
    if pilot:
        plan = plan.groupby(["task", "condition"], sort=True).head(1).copy()
    return plan


def matched_templates(spec):
    """Return unit-full-slot-RMS voltages [frequency, quadrature phase, sample]."""
    t = (torch.arange(400, dtype=torch.float64) + .5) / 200 - 1
    half = spec["waveforms"]["half_support_seconds"]
    hann = (.5 + .5 * torch.cos(torch.pi * t / half)).where(t.abs() < half, 0.)
    phase = (torch.pi / 2) * torch.arange(4, dtype=t.dtype)
    freq = torch.tensor(FREQUENCY, dtype=t.dtype)
    value = hann * torch.cos(2 * torch.pi * freq[:, None, None] * t + phase[None, :, None])
    value = value / value.square().mean(-1, keepdim=True).sqrt()
    return value.float()


def native_bands(wave, scale):
    power = eeg_residual_band_energy(wave.double(), [(4, 8), (8, 13)])
    power = power * scale.double()[..., None, None].square()
    centered = assignment.center_slots(10 * power.clamp_min(1e-20).log10())
    return power, centered


def decode(encoder, ids):
    decoded = encoder.decode_ids({branch: ids[:, i].flatten(0, 1) for i, branch in enumerate(("S", "O"))})
    torch.testing.assert_close(decoded["sum"], decoded["S"] + decoded["O"], atol=0, rtol=0)
    return {key: decoded[key].reshape(-1, 4, 15, 400) for key in COMPONENTS}


def theta_estimate(ids, lookup):
    sites = torch.arange(4, device=ids.device)[None, :, None]
    return assignment.center_slots(lookup[0][sites, ids[:, 0]] + lookup[1][sites, ids[:, 1]])


def checked_clean(encoder, state, task, eeg, events):
    ids, support = assignment.infer_arms(encoder, state, task, eeg, events)
    second, _ = assignment.infer_arms(encoder, state, task, eeg.clone(), events)
    directed = assignment.infer_directed(encoder, state, task, eeg)
    if any(not torch.equal(second[key], ids[key]) for key in ARMS) or not torch.equal(ids["theta"], directed):
        raise ValueError("sham changed codes or event keys entered directed encoding")
    return ids, support


def collect_words(result, name, index, arm_ids, hb):
    eeg = torch.stack([arm_ids[arm] for arm in ARMS], dim=1).cpu().numpy().astype(np.uint16)
    result[name][index, :, :2] = eeg
    result[name][index, :, 2:] = hb[:, None]


def budget_support(ids, diag):
    near = ids["nearest"]
    theta_mask = ids["theta"].ne(near)
    matched_mask = ids["matched"].ne(near)
    if (not torch.equal(theta_mask, matched_mask)
            or (theta_mask.any(1).sum(-1) > 3).any()
            or (ids["shuffled"].ne(near).any(1).sum(-1) > 3).any()):
        raise ValueError("matched branch locations or fixed edit budget violated")
    return {
        "directed_slots": diag["directed_slots"].sum((1, 2)),
        "matched_distinct_slots": diag["matched_distinct"].sum((1, 2)),
    }


def evaluate_response(before, after, raw_change, scale, sites, at, slot, before_features, after_features):
    native = raw_change[at, sites, slot]
    delta = {branch: (after[branch] - before[branch]) * scale[..., None, None] for branch in COMPONENTS}
    torch.testing.assert_close(delta["sum"], delta["S"] + delta["O"], atol=7e-5, rtol=1e-5)
    report = {f"{branch}_{name}": val for branch, wave in delta.items()
              for name, val in pulses.components_response(wave, native, sites, slot).items()}
    p0, z0 = before_features
    p1, z1 = after_features
    for index, letter in enumerate(("theta", "alpha")):
        report[f"decoded_{letter}_delta_dB"] = (z1 - z0)[at, sites, slot, index]
        report[f"decoded_{letter}_delta_uV2"] = (p1 - p0)[at, sites, slot, index]
    return report


@torch.inference_mode()
def replay_fold(panel, plan, raw, scale, target, spec, parent, fold, device, batch, words, measurements):
    lod = assignment.OUT if parent == "original" else assignment.INDEPENDENT_OUT
    folder = lod / f"fold_{fold}"
    archives, positions, proof = assignment.read_grid(folder, panel, fold)
    ledger = panel[0]
    if not np.array_equal(positions, ledger.index):
        raise ValueError("R10 expected a strict training-only event ledger")
    state = torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True)
    encoder = local.parent_model(parent, panel).nets[0].to(device)
    waves = matched_templates(spec).to(device)
    slot = spec["selection"]["slot"]
    events = []
    baseline_rows = []
    for task in assignment.TASKS:
        cohort = ledger.loc[ledger.task.eq(task)]
        fit, held = decision.full.person_folds(cohort, 3)[fold]
        state_map = state["maps"][task]
        if (state_map["fit_subjects"] != sorted(fit.subject.unique().tolist())
                or state_map["held_subjects"] != sorted(held.subject.unique().tolist())):
            raise ValueError("the current fold changed relative to the R10 reserved map")
        cases = plan[(plan.fold.eq(fold)) & (plan.task.eq(task))]
        if not set(cases.index).issubset(held.index):
            raise ValueError("attached events were not held from the assignment")
        if cases.empty:
            continue
        subset = fit.index.to_numpy()
        rule = assignment.fit_centered(
            archives["nearest"][subset, :2], panel[3][0], np.arange(len(subset)),
            target[subset].to(device), torch.as_tensor(assignment.slots.weights(fit), device=device), device,
        )
        verifier = assignment.site_lookup(rule, panel[3][0], device)
        emitter = assignment.site_lookup(state_map["slope"], panel[3][0], device)
        for start in range(0, len(cases), batch):
            trial = cases.iloc[start:start + batch]
            row = trial.index.to_numpy()
            idx = np.searchsorted(plan.index.to_numpy(), row)
            eeg, factors = raw[row].to(device), scale[row].to(device)
            hb = panel[1][row, 2:]
            at = torch.arange(len(trial), device=device)
            site = torch.tensor(trial.site.to_numpy(copy=True), device=device)
            phase = torch.tensor(trial.phase.to_numpy(copy=True), device=device)
            prior, support = checked_clean(encoder, state, task, eeg, trial.id.to_numpy(dtype=str))
            prior_world = budget_support(prior, support)
            baseline_measured = native_bands(eeg, factors)
            baseline_hard = {arm: decode(encoder, prior[arm]) for arm in ARMS}
            baseline_features = {arm: native_bands(value["sum"], factors) for arm, value in baseline_hard.items()}
            baseline_probe = {arm: theta_estimate(prior[arm], verifier) for arm in ARMS}
            baseline_emitter = {arm: theta_estimate(prior[arm], emitter) for arm in ARMS}
            collect_words(words, "sham", idx, prior, hb)
            measurements["sham"][idx] = assignment.centered_theta(eeg).cpu().numpy()
            for arm in ARMS:
                hard = baseline_hard[arm]["sum"]
                difference = ((hard - eeg) * factors[..., None, None]).square().mean((1, 2, 3))
                expected = torch.as_tensor(archives[arm][row, :2].astype(np.int64), device=device)
                agreement = prior[arm].eq(expected).float().mean(dim=(1, 2, 3))
                error = (baseline_probe[arm] - torch.as_tensor(measurements["sham"][idx], device=device)).square()
                normalized = (error / state_map["variance"].to(device)[None, :, None]).mean(dim=(1, 2))
                baseline_rows.append(trial.assign(
                    arm=arm, voltage_mse_uV2=difference.cpu().numpy(), sham_agreement=agreement.cpu().numpy(),
                    familiar_theta_nmse=normalized.cpu().numpy(),
                    **{key: val.cpu().numpy() for key, val in prior_world.items()},
                ))
            for dose in DOSES:
                for i, frequency in enumerate(FREQUENCY):
                    name = f"{frequency}Hz_{dose:g}uV"
                    transformed = eeg.clone()
                    intended = waves[i, phase] * dose
                    transformed[at, site, slot] += intended / factors[at, site, None]
                    observed = (transformed - eeg) * factors[..., None, None]
                    torch.testing.assert_close(observed[at, site, slot], intended, rtol=3e-6, atol=5e-5)
                    if observed.count_nonzero() != observed[at, site, slot].count_nonzero():
                        raise ValueError("input changed away from the single declared target site/slot")
                    fresh, diagnostics = assignment.infer_arms(encoder, state, task, transformed, trial.id.to_numpy(dtype=str))
                    support = budget_support(fresh, diagnostics)
                    collect_words(words, name, idx, fresh, hb)
                    measurements[name][idx] = assignment.centered_theta(transformed).cpu().numpy()
                    raw_power, raw_bands = native_bands(transformed, factors)
                    measured_change = raw_bands - baseline_measured[1]
                    for arm in ARMS:
                        hard = decode(encoder, fresh[arm])
                        vals = evaluate_response(
                            baseline_hard[arm], hard, observed, factors, site, at, slot,
                            baseline_features[arm], native_bands(hard["sum"], factors),
                        )
                        estimate = theta_estimate(fresh[arm], verifier) - baseline_probe[arm]
                        chosen = theta_estimate(fresh[arm], emitter) - baseline_emitter[arm]
                        flips = fresh[arm].ne(prior[arm])
                        normalizer = state_map["variance"].to(device)[None, :, None]
                        vals.update(
                            hard_vector_theta_delta_dB=estimate[at, site, slot],
                            actual_emitter_theta_delta_dB=chosen[at, site, slot],
                            theta_delta_mse_normalized=((estimate - measured_change[..., 0]).square() / normalizer).mean((1, 2)),
                            measured_theta_delta_dB=measured_change[at, site, slot, 0],
                            measured_alpha_delta_dB=measured_change[at, site, slot, 1],
                            measured_theta_delta_uV2=(raw_power - baseline_measured[0])[at, site, slot, 0],
                            measured_alpha_delta_uV2=(raw_power - baseline_measured[0])[at, site, slot, 1],
                            EEG_S_flips=flips[:, 0].sum((1, 2)), EEG_O_flips=flips[:, 1].sum((1, 2)),
                            **support,
                        )
                        if not all(torch.isfinite(value).all() for value in vals.values()):
                            raise ValueError("nonfinite controlled EEG response")
                        events.append(trial.assign(
                            arm=arm, dose_uV=dose, frequency_hz=frequency,
                            **{key: val.cpu().numpy() for key, val in vals.items()},
                        ))
    return events, baseline_rows, dict(
        fold=fold, assignment_receipt_sha256=file_sha256(folder / "summary.json"),
        state_sha256=proof["files"]["encoder.pt"], original_grids=proof["hard_id_sha256"],
    )


def people_tables(events, normal):
    intervention = [*PERSON, "arm", "dose_uV", "frequency_hz"]
    columns = [key for key in events if key.startswith(("sum_", "S_", "O_", "EEG_", "hard_", "actual_", "theta_",
        "measured_", "decoded_", "directed_", "matched_"))]
    people = events.groupby([*intervention, "condition"])[columns].mean().groupby(level=intervention).mean()
    if people.index.has_duplicates:
        raise ValueError("duplicate participant condition")
    ordinary = normal.groupby([*PERSON, "arm", "condition"])[
        ["voltage_mse_uV2", "sham_agreement", "familiar_theta_nmse", "directed_slots", "matched_distinct_slots"]
    ].mean().groupby(level=[*PERSON, "arm"]).mean().reset_index()
    contrasts = []
    shape, other = FREQUENCY
    for dose in DOSES:
        fixed = people.xs(dose, level="dose_uV")
        by_shape = {i: fixed.xs(i, level="frequency_hz") for i in FREQUENCY}
        for reference in (arm for arm in ARMS if arm != "theta"):
            support = {}
            for level in FREQUENCY:
                case = by_shape[level]
                support[level] = case.xs("theta", level="arm") - case.xs(reference, level="arm")
                contrasts.append(pulses.participant_intervals(support[level]).assign(
                    reference=reference, contrast=f"{level}Hz response", dose_uV=dose,
                ))
            contrasts.append(pulses.participant_intervals(support[shape] - support[other]).assign(
                reference=reference, contrast=f"{shape}Hz minus {other}Hz response", dose_uV=dose,
            ))
    return people.reset_index(), ordinary, pd.concat(contrasts, ignore_index=True)


def run(parent, device, batch, pilot):
    spec = contract()
    started = time.monotonic()
    panel = assignment.training_panel(parent)
    ledger, _, _, _, origin = panel
    if not ledger.split.eq("train").all():
        raise ValueError("only strict training panel arrays are allowed")
    plan = planned_events(ledger, spec, pilot)
    if not plan.index.is_monotonic_increasing:
        raise ValueError("static evidence rows must preserve ledger order")
    observed, factors, proof = assignment.measured_training_panel(ledger)
    wave, scale = observed[0], factors[:, 0]
    target = assignment.centered_theta(wave)
    variant_names = ["sham", *(f"{f}Hz_{d:g}uV" for d in DOSES for f in FREQUENCY)]
    words = {name: np.empty((len(plan), len(ARMS), 4, 4, 15), dtype=np.uint16) for name in variant_names}
    measured = {name: np.empty((len(plan), 4, 15), dtype=np.float64) for name in variant_names}
    rows, controls, sources = [], [], []
    out = OUT / (f"{parent}_pilot" if pilot else parent)
    with owner_lock(out):
        if (out / "summary.json").is_file():
            raise FileExistsError("completed R10 perturbation evidence is retained")
        for fold in sorted(plan.fold.unique().tolist()):
            f_rows, f_normal, f_proof = replay_fold(
                panel, plan, wave, scale, target, spec, parent, fold, device, batch, words, measured,
            )
            rows.extend(f_rows)
            controls.extend(f_normal)
            sources.append(f_proof)
        events, normal = pd.concat(rows, ignore_index=True), pd.concat(controls, ignore_index=True)
        if len(events) != len(plan) * len(ARMS) * len(DOSES) * len(FREQUENCY) or len(normal) != len(plan) * len(ARMS):
            raise ValueError("perturbation roster incomplete")
        if any(not np.array_equal(ids[:, :, 2:], words["sham"][:, :, 2:]) for ids in words.values()):
            raise ValueError("one of the four-stream perturbation inputs modified the Hb words")
        if normal.loc[normal.arm.eq("nearest")].sham_agreement.mean() < .99:
            raise ValueError("nearby words disagree with the retained corrected nearest control")
        paths = ["events.csv.gz", "sham.csv", "paired_inputs.npz"]
        decision.full.csv_atomic(events, out / paths[0])
        decision.full.csv_atomic(normal, out / paths[1])
        widths = np.stack([words[name] for name in variant_names], axis=1)
        descriptors = np.stack([measured[name] for name in variant_names], axis=1)
        save_npz_atomic(out / paths[2], ids=widths, measured_theta=descriptors, variants=np.array(variant_names),
                        events=plan.id.to_numpy(dtype=str), arms=np.array(ARMS))
        if not pilot:
            people, fixed, pair = people_tables(events, normal)
            table = {"people.csv": people, "sham_people.csv": fixed, "paired_intervals.csv": pair}
            for name, value in table.items():
                decision.full.csv_atomic(value, out / name)
            paths.extend(table)
        decision.full.json_atomic(out / "summary.json", dict(
            status="completed", parent=parent, scope=spec["scope"], pilot=pilot, panel=origin, folds=sources,
            input=proof, protocol_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(Path(__file__)),
            events_by_task=plan.task.value_counts().to_dict(), exact_duplicate_sham=True, independent_directed_replay=True,
            frequency_hz=FREQUENCY, full_slot_rms_uV=DOSES, slot_seconds_from_marker=[9, 11],
            balanced_quadrature=not pilot, unchanged_hb_words=True, wall_seconds=time.monotonic()-started,
            unit=os.environ.get("INVOCATION_ID"), peak_gpu_allocated=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" else None, files={name: file_sha256(out / name) for name in paths},
        ))
    print(f"{parent}: {len(plan)} paired train events, {time.monotonic()-started:.2f}s", flush=True)


def synthetic(spec):
    wave = matched_templates(spec)
    torch.testing.assert_close(wave.square().mean(-1), torch.ones(2, 4))
    torch.testing.assert_close(wave[:, :2], -wave[:, 2:], rtol=0, atol=2e-7)
    assert torch.equal(wave[0, 0].eq(0), wave[1, 0].eq(0))
    x = torch.zeros(2, 4, 15, 400)
    x[:, 0, 7] = wave[:, 0] * 8
    p, _ = native_bands(x, torch.ones(2, 4))
    assert p[0, 0, 7, 0] > p[0, 0, 7, 1] * 100
    assert p[1, 0, 7, 1] > p[1, 0, 7, 0] * 100
    print("Synthetic paired phase, support, amplitude and band checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "pilot", "score"))
    parser.add_argument("--parent", choices=PARENTS, default="original")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("positive batch size required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    if args.stage == "synthetic":
        synthetic(contract())
    else:
        run(args.parent, torch.device(args.device), args.batch, args.stage == "pilot")


if __name__ == "__main__":
    main()
