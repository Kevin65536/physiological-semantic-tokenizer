"""Fit the frozen v9 optical FIR from the already retained native files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fetch_open_cmx import atomic_json
from src.data import visuomotor_evoked as native
from src.foundation import visuomotor_optical_fir as fir
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_visuomotor_optical_fir_v1.yaml"
CONFIG_SHA = "293b7a6497bc663139af3e3b05b0da2762851421533936471789c4041e5e187e"
ERP_PORTS = ("posterior", "frontal", "central")
ARMS = ("unsigned", "signed", "signed_action", *ERP_PORTS, "posterior_donor")
PERMUTATIONS = 39


@dataclass
class OpticalBlock:
    identity: dict
    time: np.ndarray
    point_valid: np.ndarray
    views: fir.OpticalViews
    stable: np.ndarray
    signed: np.ndarray
    action: np.ndarray
    erp: dict
    erp_active: np.ndarray
    permuted: np.ndarray

    def common(self, wave):
        return np.column_stack((self.stable, self.views.posterior_common[:, wave], self.views.anterior_common[:, wave]))

    def design(self, wave, arm):
        base = self.common(wave)
        if arm == "unsigned":
            return base
        if isinstance(arm, int):
            return np.column_stack((base, self.permuted[:, arm*8:(arm+1)*8]))
        signed = np.column_stack((base, self.signed))
        if arm == "signed":
            return signed
        return np.column_stack((signed, self.action if arm == "signed_action" else self.erp[arm]))

    def mask(self, wave, *, paired_support=False, separate_pair=None):
        mask = self.point_valid & np.isfinite(self.views.difference[:, wave])
        mask &= np.isfinite(self.views.posterior_common[:, wave]) & np.isfinite(self.views.anterior_common[:, wave])
        if paired_support:
            mask &= self.erp_active
        if separate_pair is not None:
            mask &= np.isfinite(self.views.pair_difference[:, separate_pair, wave])
        return mask


def source_panel():
    if file_sha256(CONFIG) != CONFIG_SHA:
        raise ValueError("frozen optical FIR contract changed")
    cfg = yaml.safe_load(CONFIG.read_text())
    evoked = CONFIG.parent / cfg["events"]
    if file_sha256(evoked) != cfg["events_sha256"]:
        raise ValueError("the inherited display/EEG contract changed")
    registered = yaml.safe_load(evoked.read_text())
    past = registered["predecessors"]
    folder = ROOT / registered["output"]
    receipt_path = folder / "prepared_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if (receipt["status"] != "completed" or receipt["config_sha256"] != cfg["events_sha256"]
            or receipt["inherited_prepared_sha256"] != past["preparation_sha256"]
            or receipt["inherited_display_audit_sha256"] != past["stimulus_timing_summary_sha256"]):
        raise ValueError("the shared ERP source was not prepared on the frozen panel")
    for name in ("events_local.csv", "labels_local.csv", "erp_features_local.npz"):
        if file_sha256(folder / name) != receipt["files"][name]:
            raise ValueError(f"changed v9 delivered coordinate: {name}")
    panel = native.open_retained_panel(ROOT, prepared_sha=past["preparation_sha256"],
                                       audit_sha=past["stimulus_timing_summary_sha256"])
    events = pd.read_csv(folder / "events_local.csv")
    labels = pd.read_csv(folder / "labels_local.csv")
    keys = ["trial_row", "subject", "split", "block", "trial"]
    if (len(events) != 5676 or not events[keys].equals(labels[keys]) or events.trial_row.duplicated().any()
            or not events.trial.between(44, 172).all()):
        raise ValueError("hard-trial source ledger differs from the frozen event index")
    events[["target_tag", "mirror_height"]] = labels[["target_tag", "mirror_height"]]
    events["side"] = np.where(labels.left.eq(True), -1., 1.)
    expected_side = np.where(events.target_tag.ge(4), -1., 1.)
    if not np.array_equal(events.side, expected_side):
        raise ValueError("target direction disagrees with the original mirror geometry")
    with np.load(folder / "erp_features_local.npz", allow_pickle=False) as data:
        if not np.array_equal(data["trial_row"], events.trial_row):
            raise ValueError("early EEG windows cannot be joined to this event ledger")
        for port in ERP_PORTS:
            if data[port].shape != (len(events), 9):
                raise ValueError(f"unexpected 80–170 ms coordinates for {port}")
            if not np.array_equal(data[f"{port}_available"], np.isfinite(data[port]).all(axis=1)):
                raise ValueError(f"inconsistent shared ERP availability for {port}")
            events[f"{port}_amplitude_uv"] = events.side.to_numpy() * data[port].mean(axis=1)
    return cfg, panel, events, file_sha256(receipt_path)


def freeze_event_amplitudes(events, out):
    tag = events.target_tag.to_numpy(dtype=float)
    phase = events.phase.to_numpy(dtype=float)
    soa = events.soa_s.to_numpy(dtype=float)
    design = np.column_stack((tag[:, None] == np.arange(1, 7), phase-.5, soa-3.5, events.block.eq(5)))
    valid_condition = np.isfinite(phase) & np.isfinite(soa) & np.isfinite(tag)
    prior = {}
    for port in ERP_PORTS:
        response = events[f"{port}_amplitude_uv"].to_numpy(dtype=float)
        learn = valid_condition & np.isfinite(response) & events.split.eq("train").to_numpy()
        size = events.loc[learn].groupby(["subject", "block"]).trial.transform("size").to_numpy()
        block_n = events.loc[learn].groupby("subject").block.transform("nunique").to_numpy()
        weight = 1. / (size * block_n)
        scale = np.sqrt(weight / weight.sum())
        x = design[learn] * scale[:, None]
        coefs = np.linalg.solve(x.T @ x + .001 * np.eye(x.shape[1]), x.T @ (response[learn] * scale))
        result = response - design @ coefs
        events[f"{port}_residual_uv"] = np.where(valid_condition, result, np.nan)
        prior[port] = dict(coefficients=coefs.tolist(), events=int(learn.sum()),
                           people=int(events.loc[learn].subject.nunique()))
    donor_rows = []
    for _, frame in events.groupby(["subject", "block"], sort=False):
        times = frame.display_eeg_s.to_numpy(dtype=float)
        valid = np.isfinite(frame[[f"{port}_residual_uv" for port in ERP_PORTS]]).all(axis=1)
        donor = fir.same_target_donor(times, frame.target_tag, frame.phase, frame.soa_s, valid)
        match = donor >= 0
        events.loc[frame.index, "donor_index"] = np.where(match, frame.index[np.maximum(donor, 0)], -1)
        donor_rows.extend(zip(frame.trial_row[match].astype(int), frame.trial_row.iloc[donor[match]].astype(int)))
    events["donor_index"] = events.donor_index.astype(int)
    ledger = out / "erp_donor_plan_local.json"
    atomic_json(ledger, dict(status="frozen_before_optical_observations", source_erp_condition_fits=prior,
                             recipient_and_donor_trial_rows=donor_rows))
    return file_sha256(ledger)


def prepare_block(frame, native_time, light, wavelength, all_events):
    sub, split, block = frame.iloc[0][["subject", "split", "block"]]
    ids = dict(subject=sub, split=split, block=int(block), planned_hard_trials=len(frame))
    times = frame.display_eeg_s.to_numpy(dtype=float)
    slope, offset, end = frame.iloc[0][["optical_clock_slope", "optical_clock_offset_s", "block_end_eeg_s"]]
    qualified = np.isfinite(times)
    if not (np.isfinite([slope, offset, end]).all() and slope > 0
            and frame.optical_clock_status.eq("ok").all() and qualified[0] and qualified[-1]):
        return None, dict(ids, status="unavailable_clock_or_hard_edge", paired_display_events=int(qualified.sum()))
    onset = times[0]
    a, b = onset + np.asarray(fir.BASELINE_S)
    start, stop = np.searchsorted(native_time, np.asarray([a, end]) * slope + offset)
    eeg_time = (native_time[start:stop] - offset) / slope
    if not len(eeg_time) or eeg_time[-1] < end - .101 / slope:
        return None, dict(ids, status="native_segment_ends_before_original_block_boundary")
    baseline = (eeg_time >= a) & (eeg_time < b)
    if np.count_nonzero(baseline) < 60:
        return None, dict(ids, status="missing_pre_hard_baseline")
    positive = light[start:stop]
    optics = fir.optical_density_views(positive, baseline)
    point = eeg_time >= onset + fir.FIR_EDGES_S[-1]
    # A missed display is bounded by the preceding and current position markers.
    position = frame.position_sample.to_numpy(dtype=float) / 500.
    holes = 0
    previous = np.r_[onset, position[:-1]]
    for low, high in zip(previous[~qualified], position[~qualified], strict=True):
        if not np.isfinite([low, high]).all() or not low < high:
            return None, dict(ids, status="unbounded_ambiguous_display_event")
        removed = (eeg_time >= low) & (eeg_time < high + fir.FIR_EDGES_S[-1])
        holes += int(np.count_nonzero(point & removed))
        point &= ~removed
    travel = frame.joystick_start_nominal_eeg_s.to_numpy(dtype=float)
    press = frame.button_eeg_s.to_numpy(dtype=float)
    side, phase, soa, height = (frame[col].to_numpy(dtype=float) for col in ("side", "phase", "soa_s", "mirror_height"))
    if not np.isfinite(np.column_stack((side, phase, soa, height))[qualified]).all():
        return None, dict(ids, status="missing_design_context_for_paired_display")
    context = np.nan_to_num(np.column_stack((np.ones(len(times)), height == 2, height == 3, phase-.5, soa-3.5)))
    elapsed = (eeg_time - onset) / (end - onset)
    drift = np.column_stack((elapsed-.5, (elapsed-.5)**2, np.full(len(eeg_time), block == 5)))
    stable = np.column_stack((drift, fir.event_fir(eeg_time, times, context),
                              fir.event_fir(eeg_time, travel, context[:, :1]),
                              fir.event_fir(eeg_time, press, context[:, :1]))).astype(np.float32)
    signed = fir.event_fir(eeg_time, times, side[:, None]).astype(np.float32)
    action = np.column_stack((fir.event_fir(eeg_time, travel, side[:, None]),
                              fir.event_fir(eeg_time, press, side[:, None]))).astype(np.float32)
    donor = frame.donor_index.to_numpy(dtype=int)
    match = donor >= 0
    erp = {}
    for port in ERP_PORTS:
        weight = frame[f"{port}_residual_uv"].to_numpy(dtype=float)
        erp[port] = fir.event_fir(eeg_time, times, np.where(match, side * weight, 0.)[:, None]).astype(np.float32)
    swapped = all_events.loc[np.maximum(donor, 0), "posterior_residual_uv"].to_numpy(dtype=float)
    erp["posterior_donor"] = fir.event_fir(eeg_time, times, np.where(match, side * swapped, 0.)[:, None]).astype(np.float32)
    active = fir.event_fir(eeg_time, times, match[:, None]).sum(axis=1) > 0
    rng = np.random.default_rng(fir.SEED + 10 * int(sub.removeprefix("sub")) + int(block))
    shuffle = np.repeat(side[:, None], PERMUTATIONS, axis=1)
    for position_height in (1, 2, 3):
        rows = qualified & (height == position_height)
        for trial in range(PERMUTATIONS):
            shuffle[rows, trial] = rng.permutation(side[rows])
    permuted = fir.event_fir(eeg_time, times, shuffle).astype(np.float32)
    ident = dict(ids, status="qualified", paired_display_events=int(qualified.sum()), donor_events=int(match.sum()),
                 button_events=int(np.isfinite(press).sum()), nominal_joystick_onsets=int(np.isfinite(travel).sum()),
                 baseline_native_samples=int(np.count_nonzero(baseline)), removed_ambiguous_native_samples=holes,
                 trimmed_warmup_native_samples=int(np.count_nonzero((eeg_time >= onset) & (eeg_time < onset+16.))),
                 wavelength_ranges_nm=np.stack((wavelength.min(axis=0), wavelength.max(axis=0)), axis=1).tolist(),
                 posterior_pair_wavelength_ranges_nm=np.stack((wavelength[np.asarray(fir.MIRRORED_PATHS)-1].min(axis=(0,1)),
                                                            wavelength[np.asarray(fir.MIRRORED_PATHS)-1].max(axis=(0,1))),
                                                           axis=1).tolist(),
                 baseline_qualified_path_counts=optics.baseline_admitted.sum(axis=0).tolist(),
                 by_wave_pair_time_counts=(np.isfinite(optics.pair_difference) & point[:, None, None]).sum(axis=0).tolist())
    result = OpticalBlock(ident, eeg_time, point, optics, stable, signed, action, erp, active, permuted)
    ident["score_samples_by_wave"] = [int(result.mask(w).sum()) for w in range(2)]
    ident["score_samples_with_donor_by_wave"] = [int(result.mask(w, paired_support=True).sum()) for w in range(2)]
    if not any(ident["score_samples_by_wave"]):
        return None, dict(ident, status="unavailable_posterior_pair_or_common_support")
    return result, ident


def prepare_split(panel, events, split, workers):
    available = events[events.split.eq(split)]

    def one(task):
        person, frame = task
        record = panel.records_by_subject[person]
        eligible = frame.optical_clock_status.eq("ok").any()
        observed = native.load_native_optical(panel, record) if eligible else None
        batches = []
        for block, segment in frame.groupby("block", sort=True):
            if observed is None:
                batches.append((None, dict(subject=person, split=split, block=int(block),
                                           planned_hard_trials=len(segment), status="no_qualified_optical_file_or_clock")))
                continue
            batches.append(prepare_block(segment, *observed, events))
        return batches

    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(one, available.groupby("subject", sort=False)))
    result = [section for batch in batches for section in batch]
    return [section for section, _ in result if section is not None], [row for _, row in result]


def waveform(block, wave, pair):
    return (block.views.difference[:, wave] if pair is None
            else block.views.pair_difference[:, pair, wave])


def train_model(sections, wave, arm, *, paired=False, pair=None):
    fields, response, people, blocks = [], [], [], []
    for section in sections:
        mask = section.mask(wave, paired_support=paired, separate_pair=pair)
        if not mask.any():
            continue
        fields.append(section.design(wave, arm)[mask])
        response.append(waveform(section, wave, pair)[mask])
        n = int(mask.sum())
        people.extend([section.identity["subject"]] * n)
        blocks.extend([section.identity["block"]] * n)
    if len(set(people)) < 3:
        return None
    return fir.fit_optical_ridge(np.concatenate(fields), np.concatenate(response), people, blocks)


def store_model(model):
    if model is None:
        return None
    return dict(coefficients=model.coefficients.tolist(), intercept=model.intercept,
                source_od_sd=model.source_od_sd, ridge=model.ridge, source_cv_mae_od=model.cv_mae_od)


def train_wave(sections, wave):
    fit = {arm: train_model(sections, wave, arm, paired=arm not in ("unsigned", "signed", "signed_action"))
           for arm in ARMS}
    fit["paired_signed"] = train_model(sections, wave, "signed", paired=True)
    individual = [{arm: train_model(sections, wave, arm, pair=i) for arm in ("unsigned", "signed")}
                  for i in range(len(fir.MIRRORED_PATHS))]
    return fit, individual


def report_fit(name, fit):
    if fit is None:
        return None
    item = store_model(fit)
    if name in ("signed", "paired_signed", "signed_action"):
        offset = -24 if name == "signed_action" else -8
        signed = fit.coefficients[offset:][:8]
        item.update(signed_display_fir_od=signed.tolist(), signed_display_4_to_8_s_mean_od=float(signed[2:4].mean()))
        if name == "signed_action":
            item["signed_nominal_movement_fir_od"] = fit.coefficients[-16:-8].tolist()
            item["signed_button_fir_od"] = fit.coefficients[-8:].tolist()
    if name in (*ERP_PORTS, "posterior_donor"):
        item["erp_modulation_fir_od_per_uv"] = fit.coefficients[-8:].tolist()
    return item


def conditional_rank(sections, wave):
    valid = [(section, section.mask(wave)) for section in sections]
    valid = [(section, mask) for section, mask in valid if mask.any()]
    if not valid:
        return None
    nuisance = np.concatenate([section.common(wave)[mask] for section, mask in valid])
    signed = np.concatenate([np.column_stack((section.signed, section.action))[mask] for section, mask in valid])
    return fir.residualized_rank(nuisance, signed)


def score_fit(sections, wave, fit, arms, baseline, *, paired=False, pair=None):
    model_scale = fit[baseline].source_od_sd if fit[baseline] else None
    if model_scale is None or any(fit[arm] is None for arm in arms):
        return []
    result = []
    for section in sections:
        mask = section.mask(wave, paired_support=paired, separate_pair=pair)
        if not mask.any():
            continue
        y = waveform(section, wave, pair)[mask]
        row = {"subject": section.identity["subject"], "block": section.identity["block"],
               "wave": wave, "samples": len(y), "source_od_sd": model_scale}
        for arm in arms:
            design_arm = "signed" if arm == "paired_signed" else arm
            estimate = fit[arm].predict(section.design(wave, design_arm)[mask])
            row[arm] = float(np.mean(np.abs(estimate - y)))
        if paired and "posterior" in arms:
            swapped = section.design(wave, "posterior_donor")[mask]
            row["posterior_frozen_swap"] = float(np.mean(np.abs(fit["posterior"].predict(swapped) - y)))
        result.append(row)
    return result


def statistics(rows, compare):
    if not rows:
        return dict(people=0, blocks=0, samples=0, metrics={})
    data = pd.DataFrame(rows)
    if isinstance(compare[0], tuple):
        metrics = {requested: (data[left] - data[right]) for requested, left, right in compare}
    else:
        metrics = {arm: data[arm] for arm in compare}
    people = int(data.subject.nunique())
    rng = np.random.default_rng(fir.SEED)
    indices = rng.integers(people, size=(4000, people))
    quantities = {}
    for name, value in metrics.items():
        physical = data.assign(score=value).groupby(["subject", "block"]).score.mean().groupby("subject").mean().to_numpy()
        normalized = data.assign(score=value / data.source_od_sd).groupby(["subject", "block"]).score.mean().groupby("subject").mean().to_numpy()
        quantities[name] = dict(mean_od=float(physical.mean()), ci95_od=np.quantile(physical[indices].mean(axis=1), [.025, .975]).tolist(),
                                mean_source_sd=float(normalized.mean()),
                                ci95_source_sd=np.quantile(normalized[indices].mean(axis=1), [.025, .975]).tolist())
    return dict(people=people, blocks=len(data[["subject", "block"]].drop_duplicates()),
                samples=int(data.samples.sum()), metrics=quantities)


def optical_calibration(sections, wave, base_model, signed_model):
    """Measure held directional gain along the frozen source FIR in physical OD."""
    points = []
    for section in sections:
        mask = section.mask(wave)
        y = waveform(section, wave, None)[mask]
        if len(y) == 0:
            continue
        a = section.signed[mask] @ signed_model.coefficients[-8:]
        r = y - base_model.predict(section.common(wave)[mask])
        power = np.sum(a ** 2)
        if power > 1e-12:
            points.append(dict(subject=section.identity["subject"], block=section.identity["block"],
                               scale=float(a @ r / power)))
    person = pd.DataFrame(points).groupby("subject").scale.mean().to_numpy() if points else np.empty(0)
    if not len(person):
        return None
    indices = np.random.default_rng(fir.SEED).integers(len(person), size=(4000, len(person)))
    level = float(signed_model.coefficients[-6:-4].mean())
    physical = level * person
    return dict(people=len(person), mean_projection_scale=float(person.mean()),
                held_projected_4_to_8_s_mean_od=float(physical.mean()),
                held_projected_ci95_od=np.quantile(physical[indices].mean(axis=1), [.025, .975]).tolist())


def render_summary(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.35), layout="constrained")
    colors = ("#007B73", "#8C512C")
    for wave, name in enumerate(("low", "high")):
        view = summary["wavelengths"][name]
        values = view["source_fit"]["signed"]["signed_display_fir_od"]
        axes[0].stairs(values, fir.FIR_EDGES_S, label=f"{name} wavelength", color=colors[wave], linewidth=2)
        for j, (panel, metric) in enumerate((("primary_gain", "side_vs_unsigned"),
                                              ("erp_gain", "posterior_vs_signed"),
                                              ("erp_gain", "posterior_vs_frozen_swap"))):
            m = view[panel]["metrics"].get(metric)
            if m:
                center = m["mean_source_sd"]
                lo, hi = m["ci95_source_sd"]
                axes[1].errorbar(center, j - .10 + .2*wave, xerr=[[center-lo], [hi-center]], color=colors[wave],
                                 fmt="o" if wave == 0 else "s", capsize=3)
    axes[0].axvspan(4, 8, color="#EEF3F3", zorder=-1)
    axes[0].axhline(0, color="0.45", linewidth=.7)
    axes[0].set(xlabel="Seconds after display", ylabel="Signed left − right relative optical density")
    axes[0].legend(loc="best", frameon=False)
    axes[1].axvline(0, color="0.45", linewidth=.7)
    axes[1].set_yticks(range(3), ("Known side vs unsigned", "Posterior EEG vs known side", "Correct vs wrong-trial EEG"))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Held MAE improvement (source optical SD)")
    fig.savefig(out / "optical_fir_aggregate_public.png", dpi=240)
    plt.close(fig)


def save_segments(out, sections, fit):
    # Representative 40-second local segments from the frozen holdout predictions.
    candidates = []
    for section in sections:
        mask = section.mask(0) & section.mask(1)
        for left in np.arange(0, len(mask) - 399, 400):
            group = slice(left, left+400)
            if mask[group].all():
                models = [fit[0][arm].predict(section.design(0, arm)[group]) for arm in ("unsigned", "signed")]
                error = float(np.mean(np.abs(models[1] - section.views.difference[group, 0])))
                candidates.append((section, group, error))
    if not candidates:
        return dict(candidates=0, examples=[])
    generator = np.random.default_rng(fir.SEED)
    indices = (0, int(generator.integers(len(candidates))), int(np.argmax([row[2] for row in candidates])))
    audit, windows = [], {}
    for name, index in zip(("fixed", "random", "hard"), indices, strict=True):
        section, group, error = candidates[index]
        audit.append(dict(example=name, subject=section.identity["subject"], block=section.identity["block"],
                          first_sample=int(group.start), left_minus_right_mae_low_od=error))
        windows[f"{name}_time_from_start_s"] = section.time[group] - section.time[group][0]
        windows[f"{name}_measured_od"] = section.views.difference[group]
        for arm in ("unsigned", "signed", "posterior", "posterior_donor"):
            if all(fit[wave][arm] is not None for wave in range(2)):
                windows[f"{name}_{arm}_od"] = np.column_stack([
                    fit[wave][arm].predict(section.design(wave, arm)[group]) for wave in range(2)])
    np.savez_compressed(out / "continuous_segments_local.npz", **windows)
    return dict(candidates=len(candidates), examples=audit)


def fit_once(out, cfg, panel, events, parent_receipt, workers):
    donor_sha = freeze_event_amplitudes(events, out)
    source, source_ledger = prepare_split(panel, events, "train", workers)
    print(f"Qualified optical source blocks {len(source)}/{len(source_ledger)}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        trained = list(pool.map(lambda wave: train_wave(source, wave), (0, 1)))
    primary_fits = [fit for fit, _ in trained]
    if any(primary_fits[wave][arm] is None for wave in range(2) for arm in ("unsigned", "signed")):
        raise ValueError("no shared source support for the primary two-wavelength comparisons")
    print("Primary source models fitted. Training matched target-side permutations.", flush=True)
    jobs = [(wave, arm) for wave in range(2) for arm in range(PERMUTATIONS)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        null = list(pool.map(lambda pair: train_model(source, pair[0], pair[1]), jobs))
    null = dict(zip(jobs, null, strict=True))
    checkpoint = dict(status="source_models_frozen_before_assessment_optical_read", contract_sha256=CONFIG_SHA,
                      inherited_erp_receipt_sha256=parent_receipt, blind_donor_plan_sha256=donor_sha,
                      implementation_sha256={"runner": file_sha256(__file__), "foundation": file_sha256(fir.__file__)},
                      fitted={str(wave): {key: report_fit(key, value) for key, value in primary_fits[wave].items()}
                              for wave in range(2)},
                      path_pair_fits={str(wave): [{key: report_fit(key, model) for key, model in group.items()}
                                                 for group in trained[wave][1]] for wave in range(2)},
                      null_fits={f"{wave}_{arm}": store_model(model) for (wave, arm), model in null.items()})
    atomic_json(out / "source_optical_checkpoint_local.json", checkpoint)
    print("Wrote source checkpoint before reading assessment optical.", flush=True)
    assess, held_ledger = prepare_split(panel, events, "assessment", workers)
    all_local = []
    results = {}
    both_main, both_erp = [], []
    for wave, wave_key in enumerate(("low", "high")):
        fit, pairs = trained[wave]
        physical = score_fit(assess, wave, fit, ("unsigned", "signed", "signed_action"), "unsigned")
        erp_arms = ("paired_signed", *ERP_PORTS, "posterior_donor", "posterior_frozen_swap")
        erp = score_fit(assess, wave, fit, erp_arms[:-1], "paired_signed", paired=True)
        if physical:
            all_local.append(pd.DataFrame(physical).assign(comparison="side"))
        if erp:
            all_local.append(pd.DataFrame(erp).assign(comparison="erp"))
        side_gain = (("side_vs_unsigned", "unsigned", "signed"), ("signed_action_vs_side", "signed", "signed_action"))
        erp_gain = (("posterior_vs_signed", "paired_signed", "posterior"),
                    ("posterior_vs_donor_refit", "posterior_donor", "posterior"),
                    ("posterior_vs_frozen_swap", "posterior_frozen_swap", "posterior"),
                    ("posterior_vs_frontal", "frontal", "posterior"), ("posterior_vs_central", "central", "posterior"))
        physical_gain = statistics(physical, side_gain)
        erp_stat = statistics(erp, erp_gain)
        both_main.extend(physical)
        both_erp.extend(erp)
        pair_rows = []
        for i, pair in enumerate(fir.MIRRORED_PATHS):
            support = score_fit(assess, wave, pairs[i], ("unsigned", "signed"), "unsigned", pair=i)
            pair_rows.append(dict(paths=list(pair), source_signed_fit=report_fit("signed", pairs[i]["signed"]),
                                  error_gain=statistics(support, side_gain[:1])))
        permuted = []
        for i in range(PERMUTATIONS):
            control = {"unsigned": fit["unsigned"], i: null[wave, i]}
            scores = score_fit(assess, wave, control, ("unsigned", i), "unsigned")
            permuted.append(statistics(scores, (("gain", "unsigned", i),))["metrics"]["gain"]["mean_source_sd"])
        truth = physical_gain["metrics"]["side_vs_unsigned"]["mean_source_sd"]
        results[wave_key] = dict(source_fit={name: report_fit(name, model) for name, model in fit.items()},
                                 primary_mae=statistics(physical, ("unsigned", "signed", "signed_action")),
                                 primary_gain=physical_gain, erp_mae=statistics(erp, erp_arms), erp_gain=erp_stat,
                                 pair_specific=pair_rows, rank_source=conditional_rank(source, wave),
                                 rank_assessment=conditional_rank(assess, wave),
                                 held_signed_fir_projection=optical_calibration(assess, wave, fit["unsigned"], fit["signed"]),
                                 within_person_block_height_permutations=dict(
                                     count=PERMUTATIONS, gains_source_sd=permuted,
                                     upper_tail_p=(1+sum(x >= truth for x in permuted))/(1+PERMUTATIONS)))
        print(f"Evaluated {wave_key} wavelength, normalized side improvement {truth:.6f}", flush=True)
    support = [*source_ledger, *held_ledger]
    atomic_json(out / "optical_coverage_local.json", support)
    pd.concat(all_local, ignore_index=True).to_csv(out / "optical_errors_local.csv", index=False)
    examples = save_segments(out, assess, primary_fits)
    atomic_json(out / "continuous_segments_local.json", examples)
    coverage = {}
    for split in ("train", "assessment"):
        panel_rows = [row for row in support if row["split"] == split]
        accepted = [row for row in panel_rows if row["status"] == "qualified"]
        coverage[split] = dict(planned_people=len(set(row["subject"] for row in panel_rows)), planned_blocks=len(panel_rows),
                               planned_hard_trials=sum(row["planned_hard_trials"] for row in panel_rows),
                               qualified_people=len(set(row["subject"] for row in accepted)), qualified_blocks=len(accepted),
                               paired_display_events=sum(row["paired_display_events"] for row in accepted),
                               donor_events=sum(row["donor_events"] for row in accepted),
                               optical_sample_counts=np.sum([row["score_samples_by_wave"] for row in accepted], axis=0).tolist(),
                               same_event_donor_time_counts=np.sum([row["score_samples_with_donor_by_wave"] for row in accepted], axis=0).tolist(),
                               qualification_status=pd.Series([row["status"] for row in panel_rows]).value_counts().to_dict())
    ranges = np.asarray([row["posterior_pair_wavelength_ranges_nm"] for row in support if row["status"] == "qualified"])
    summary = dict(status="completed", experiment_id=cfg["experiment_id"], contract_sha256=CONFIG_SHA,
                   inherited_erp_receipt_sha256=parent_receipt, donor_sha256=donor_sha,
                   checkpoint_sha256=file_sha256(out / "source_optical_checkpoint_local.json"),
                   mirrored_paths=[list(pair) for pair in fir.MIRRORED_PATHS],
                   posterior_native_wavelength_ranges_nm=list(zip(ranges[:, :, 0].min(axis=0), ranges[:, :, 1].max(axis=0))),
                   baseline_s=list(fir.BASELINE_S), native_optical_hz=10., warmup_s=16., coverage=coverage,
                   fir_edges_s=fir.FIR_EDGES_S.tolist(), wavelengths=results,
                   combined_wavelength_standardized_primary=statistics(both_main, side_gain),
                   combined_wavelength_standardized_erp=statistics(both_erp, erp_gain),
                   examples_local_sha256=file_sha256(out / "continuous_segments_local.json"))
    render_summary(out, summary)
    atomic_json(out / "summary_public.json", summary)
    print(f"Wrote terminal optical FIR summary {file_sha256(out / 'summary_public.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("Use one to eight concurrent I/O or independent numerical tasks")
    cfg, panel, events, parent_receipt = source_panel()
    out = args.output or ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "summary_public.json").exists():
            raise FileExistsError("Retain completed optical FIR evidence and use a fresh versioned destination")
        fit_once(out, cfg, panel, events, parent_receipt, args.workers)


if __name__ == "__main__":
    main()
