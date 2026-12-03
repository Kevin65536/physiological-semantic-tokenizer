"""Test whether fixed EEG hard words retain signed theta beyond their hard decoder."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_strong_oof as strong
from run_dual_component_tokenizer import owner_lock
from score_four_stream_decision import save_csv, save_json
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy, paired_subject_bootstrap
from src.foundation.four_stream_physical_readout import fit_site_affine
from src.utils.io import file_sha256


TARGETS, DECISION = strong.targets, strong.decision
CONFIG = TARGETS.CONFIG.with_name("four_stream_theta_carrier_v1.yaml")
OUT = TARGETS.RUN / "theta_carrier"
PERSON = DECISION.full.PERSON
TASKS = TARGETS.TASKS
BINS = slice(8, 16)
SAMPLES = 400
BATCH = 32
METRICS = ("theta_nmse", "theta_signed_corr", "total_rmse_uV", "boundary_rmse_uV", "hann_centered_nmse")


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    allowed = dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
    if (cfg["scope"] != allowed or cfg["parent"] != "original" or DECISION.ROOT / cfg["output"] != OUT
            or tuple(cfg["tasks"]) != TASKS or cfg["folds"] != [0, 1, 2]
            or cfg["support"] != dict(sites=4, slots=15, samples_per_slot=SAMPLES, rate_hz=200, event_start_s=-5)
            or cfg["frequency_interval_hz"] != [4, 8] or cfg["ridge_penalty"] != TARGETS.PENALTY
            or cfg["sham_seed"] != 61202):
        raise ValueError("theta carrier audit requires the registered train-only scope")
    return cfg


def band_project(wave):
    centered = wave - wave.mean(dim=-1, keepdim=True)
    return torch.fft.rfft(centered, norm="ortho")[..., BINS]


def synthesize(coefficients):
    if coefficients.shape[-1] != BINS.stop - BINS.start or not coefficients.is_complex():
        raise ValueError("expected the complex non-DC [4,8) coefficients")
    spectrum = coefficients.new_zeros((*coefficients.shape[:-1], 1 + SAMPLES // 2))
    spectrum[..., BINS] = coefficients
    band = torch.fft.irfft(spectrum, n=SAMPLES, norm="ortho")
    return band - band.mean(dim=-1, keepdim=True)


def shifted_phase(coefficients, ids, seed):
    """Create a matched circular time-offset target, independent per event/site/slot."""
    offsets = np.stack([
        np.random.default_rng(int.from_bytes(sha256(f"{seed}/{event}".encode()).digest()[:8], "little"))
        .integers(1, SAMPLES, size=coefficients.shape[1:-1])
        for event in ids
    ])
    steps = torch.as_tensor(offsets, device=coefficients.device, dtype=coefficients.real.dtype)[..., None]
    bins = torch.arange(BINS.start, BINS.stop, device=coefficients.device, dtype=steps.dtype)
    phase = torch.polar(torch.ones_like(steps * bins), -2 * torch.pi * steps * bins / SAMPLES)
    shifted = coefficients * phase
    torch.testing.assert_close(shifted.abs(), coefficients.abs())
    return shifted


def hann_db(wave):
    return 10 * eeg_residual_band_energy(wave, [(4, 8)]).squeeze(-1).clamp_min(1e-20).log10()


def measured_panel(ledger, tokenizer):
    source = TARGETS.FIXED.PANEL_DIR / "train.npz"
    owner = source.with_name("panel.json")
    panel = DECISION.a5.read(owner)
    train = ledger.loc[ledger.split.eq("train")]
    target_receipt_path = TARGETS.TARGETS / "original/train/summary.json"
    identity = DECISION.a5.read(target_receipt_path)["identity"]
    if (panel["status"] != "completed" or panel["identity"] != tokenizer["reader_initialization_panel"]
            or identity["source_sha256"] != file_sha256(source)
            or identity["source_receipt_sha256"] != file_sha256(owner)):
        raise ValueError("raw voltage source does not match the original v5 train-only target pack")
    with np.load(source, allow_pickle=False) as values:
        np.testing.assert_array_equal(values["events"], train.id.to_numpy())
        eeg, scale = values["eeg"], values["scale"][:, 0]
    if (eeg.shape != (len(train), 4, 15, SAMPLES) or scale.shape != (len(train), 4)
            or not np.isfinite(eeg).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("invalid EEG waveform or scoring scale in the fixed train panel")
    tasks = {}
    for task in TASKS:
        selected = train.task.eq(task).to_numpy()
        one_scale = scale[selected][0]
        np.testing.assert_array_equal(scale[selected], np.broadcast_to(one_scale, scale[selected].shape))
        tasks[task] = (train.loc[selected].reset_index(drop=True), eeg[selected], one_scale)
    return tasks, {"panel_sha256": file_sha256(owner), "measurement_sha256": identity["source_sha256"],
                   "target_receipt_sha256": file_sha256(target_receipt_path)}


@torch.inference_mode()
def hard_decode(decoder, words, device):
    result = []
    for block in words.split(BATCH):
        output = decoder.decode_ids({branch: block[:, index].flatten(0, 1)
                                     for index, branch in enumerate(TARGETS.JOINT.BRANCHES)})
        torch.testing.assert_close(output["S"] + output["O"], output["sum"], atol=0, rtol=0)
        result.append(output["sum"].reshape(len(block), 4, 15, SAMPLES).to(device=device, dtype=torch.float64))
    return torch.cat(result)


def person_weights(fit, device):
    frequencies = fit.groupby(PERSON).id.transform("size").to_numpy(dtype=float)
    weights = torch.as_tensor(1 / frequencies, device=device, dtype=torch.float64)
    return weights / weights.sum()


def weighted_site_mean(values, weights):
    return torch.einsum("n,ns...->s...", weights, values.mean(dim=2))


def wiener_gate(hard, measured, weights):
    dot = weighted_site_mean((hard.conj() * measured).real, weights).sum(-1)
    energy = weighted_site_mean(hard.abs().square(), weights).sum(-1)
    if (energy <= 1e-12).any():
        raise ValueError("hard decoder is degenerate at a fit site")
    return (dot / energy).clamp_min(0)


def as_real(target):
    return torch.view_as_real(target).flatten(-2)


def as_complex(values):
    return torch.view_as_complex(values.reshape(*values.shape[:-1], -1, 2).contiguous())


def fit_band_maps(vectors, actual, hard, log_power, meta, fit, held, cfg):
    fit_index, held_index = fit.index.to_numpy(), held.index.to_numpy()
    weights = person_weights(fit, vectors.device)
    measured_fit, hard_fit = actual[fit_index], hard[fit_index]
    residual = measured_fit - hard_fit
    sham = shifted_phase(residual, meta.id.iloc[fit_index], cfg["sham_seed"])
    fit_targets = torch.cat([*(as_real(value) for value in (measured_fit, residual, sham)),
                             log_power[fit_index, ..., None]], dim=-1)
    coefficient, intercept = fit_site_affine(vectors[fit_index], fit_targets, weights, cfg["ridge_penalty"])
    query = torch.einsum("nstd,sdf->nstf", vectors[held_index], coefficient) + intercept[:, None]
    estimate, correction, sham_correction = [as_complex(values) for values in query[..., :-1].chunk(3, dim=-1)]
    gains = wiener_gate(hard_fit, measured_fit, weights)
    original = hard[held_index]
    return dict(
        hard=original, zero_theta=torch.zeros_like(original), wiener=gains[None, :, None, None] * original,
        ridge_replace=estimate, ridge_residual=original + correction, sham_residual=original + sham_correction,
    ), query[..., -1], gains, {
        "weights_sha256": DECISION.a5.digest(coefficient.cpu().numpy()),
        "intercepts_sha256": DECISION.a5.digest(intercept.cpu().numpy()),
    }


def centered_slots(values):
    return values - values.mean(dim=2, keepdim=True)


def squared_error(values, reference):
    return (values - reference).square().mean(dim=(-1, -2))


def boundary_jump(wave):
    return wave[..., 1:, 0] - wave[..., :-1, -1]


def power_rms(reference, fit, weights):
    held_fit = reference[fit.index.to_numpy()]
    event_centered = centered_slots(held_fit[..., None])
    values = weighted_site_mean(event_centered.square(), weights).squeeze(-1)
    if (values <= 1e-12).any():
        raise ValueError("fit-scope centered log energy has no variation")
    return values


def score_fold(meta, fit, held, actual_voltage, hard_voltage, actual, hard, log_power, vectors, scale, cfg):
    fit_index, held_index = fit.index.to_numpy(), held.index.to_numpy()
    weights = person_weights(fit, vectors.device)
    theta_fit_energy = (2 / SAMPLES) * weighted_site_mean(actual[fit_index].abs().square(), weights).sum(-1)
    total_fit_energy = weighted_site_mean(actual_voltage[fit_index].square(), weights).mean(-1)
    fit_power_var = power_rms(log_power, fit, weights)
    candidates, direct_power, gains, coef_digest = fit_band_maps(vectors, actual, hard, log_power, meta, fit, held, cfg)
    measured, baseline = actual_voltage[held_index], hard_voltage[held_index]
    actual_hat, base_hat = actual[held_index], hard[held_index]
    actual_log_power = centered_slots(log_power[held_index, ..., None]).squeeze(-1)
    powers = {"power_only_ridge": direct_power, "power_only_flat": torch.zeros_like(direct_power)}
    metrics, diagnostics = [], []
    native = scale[None, :, None, None]
    native_square = scale.square()[None]
    for method, predicted_band in candidates.items():
        # DC of each patch is retained, independent of the narrow-band reconstruction.
        change = synthesize(predicted_band - base_hat)
        prediction = baseline + change
        powers[method] = hann_db(prediction)
        theta_error = (2 / SAMPLES) * (predicted_band - actual_hat).abs().square().sum(-1).mean(-1)
        broadband_error = squared_error(prediction, measured)
        boundary_error = (boundary_jump(prediction) - boundary_jump(measured)).square().mean(-1)
        out_of_band = torch.fft.rfft(change, norm="ortho")
        out_of_band[..., BINS] = 0
        outside = torch.fft.irfft(out_of_band, n=SAMPLES, norm="ortho") * native
        diagnostics.append(dict(method=method, max_outside_band_uV=float(outside.abs().max()),
                                max_patch_mean_change_uV=float((change * native).mean(-1).abs().max())))
        for found, rows in held.groupby(PERSON, sort=True).indices.items():
            a, p = actual_hat[rows] * native, predicted_band[rows] * native
            phase_weights = a.abs().square()
            phase_weights = torch.where(p.abs() > 0, phase_weights, 0)
            mass = phase_weights.sum()
            usable = bool(mass > 0)
            denominator = (a.abs().square().sum() * p.abs().square().sum()).sqrt()
            phase = (a * p.conj()).angle().abs()
            weighted_phase = float((phase * phase_weights).sum() / mass) if usable else np.nan
            metrics.append(dict(zip(PERSON, found, strict=True), method=method, events=len(rows),
                                theta_nmse=float((theta_error[rows] / theta_fit_energy).mean()),
                                theta_rmse_uV=float((theta_error[rows] * native_square).mean().sqrt()),
                                theta_signed_corr=float((a * p.conj()).real.sum() / denominator) if usable else np.nan,
                                theta_phase_abs_error_rad=weighted_phase,
                                theta_power_phase_support=float(mass / a.abs().square().sum()),
                                total_nmse=float((broadband_error[rows] / total_fit_energy).mean()),
                                total_rmse_uV=float((broadband_error[rows] * native_square).mean().sqrt()),
                                boundary_rmse_uV=float((boundary_error[rows] * native_square).mean().sqrt())))
    power_rows = []
    for method, source in powers.items():
        error = centered_slots(source[..., None]).squeeze(-1) - actual_log_power
        for found, rows in held.groupby(PERSON, sort=True).indices.items():
            power_rows.append(dict(zip(PERSON, found, strict=True), events=len(rows), method=method,
                                   hann_centered_nmse=float((error[rows].square() / fit_power_var[None, :, None]).mean()),
                                   hann_centered_rmse_dB=float(error[rows].square().mean().sqrt())))
    return pd.DataFrame(metrics), pd.DataFrame(power_rows), diagnostics, dict(
        wiener_gain=gains.tolist(), ridge=coef_digest, fit_events_sha256=DECISION.a5.digest(fit.id.to_numpy(dtype=str)),
        held_events_sha256=DECISION.a5.digest(held.id.to_numpy(dtype=str)),
    )


def comparisons(waveform, power, seed):
    result = []
    for task in TASKS:
        for metric in METRICS:
            table = power if metric == "hann_centered_nmse" else waveform
            task_data = table.loc[table.task.eq(task)]
            pairs = [("ridge_residual", reference) for reference in ("hard", "wiener", "sham_residual")]
            if metric == "hann_centered_nmse":
                pairs.extend(("power_only_ridge", reference) for reference in ("hard", "power_only_flat"))
            for candidate, reference in pairs:
                a, b = [task_data.loc[task_data.method.eq(name)] for name in (candidate, reference)]
                effect = paired_subject_bootstrap(a.to_dict("records"), b.to_dict("records"), value=metric, seed=seed)
                higher = metric == "theta_signed_corr"
                signs = a.set_index(PERSON)[metric] - b.set_index(PERSON)[metric]
                lo, hi = effect["CI95"] or [None, None]
                result.append(dict(task=task, metric=metric, candidate=candidate, reference=reference,
                                   people=effect["subjects"], delta=effect["mean_difference"],
                                   ci95_low=lo, ci95_high=hi,
                                   favorable_people=int((signs.gt(0) if higher else signs.lt(0)).sum())))
    return pd.DataFrame(result)


@torch.inference_mode()
def run(device):
    start = time.monotonic()
    cfg = contract()
    with owner_lock(OUT):
        receipt = OUT / "summary.json"
        if receipt.exists():
            raise FileExistsError("retain the registered theta carrier evidence")
        ledger = TARGETS.FIXED.ledger()
        tokenizer, books, words, lineage, target_hash = strong.d1_assets(ledger)
        observed, source = measured_panel(ledger, tokenizer)
        decoder = TARGETS._decoder(cfg["parent"], (tokenizer,), device)[0]
        waveform, power, guards, folds, site_scales = [], [], [], [], {}
        for task, (meta, native_source, scales) in observed.items():
            actual_voltage = torch.as_tensor(native_source, dtype=torch.float64, device=device)
            ids = torch.as_tensor(words[task][:, :2].astype(np.int64), device=device)
            hard_voltage = hard_decode(decoder, ids, device)
            vectors = torch.cat([book.to(device)[ids[:, i]] for i, book in enumerate(books[:2])],
                                dim=-1).double()
            actual, hard = band_project(actual_voltage), band_project(hard_voltage)
            log_power = hann_db(actual_voltage)
            scale = torch.as_tensor(scales, device=device, dtype=torch.float64)
            site_scales[task] = scale.tolist()
            for fold, (fit, held) in enumerate(DECISION.full.person_folds(meta, 3)):
                wave, logs, safety, provenance = score_fold(
                    meta, fit, held, actual_voltage, hard_voltage, actual, hard, log_power, vectors, scale, cfg
                )
                waveform.append(wave.assign(task=task, fold=fold))
                power.append(logs.assign(task=task, fold=fold))
                guards.extend(dict(task=task, fold=fold, **row) for row in safety)
                folds.append(dict(task=task, fold=fold, **provenance))
                print(f"{task}/fold_{fold} events={len(held)} sec={time.monotonic() - start:.1f}", flush=True)
        waveform, power = [pd.concat(table, ignore_index=True) for table in (waveform, power)]
        guard_table = pd.DataFrame(guards)
        if guard_table.max_outside_band_uV.max() > 1e-9 or guard_table.max_patch_mean_change_uV.max() > 1e-9:
            raise ValueError("theta correction spills outside the registered voltage subspace")
        for table in (waveform, power):
            if table.duplicated([*PERSON, "task", "method"]).any():
                raise ValueError("held participants can occur in only one fold per task and method")
        tables = {
            "waveform_people.csv": waveform, "power_people.csv": power, "guards.csv": guard_table,
            "waveform_means.csv": waveform.groupby(["task", "method"], as_index=False).mean(numeric_only=True)
            .drop(columns=["fold", "events"]),
            "power_means.csv": power.groupby(["task", "method"], as_index=False).mean(numeric_only=True)
            .drop(columns=["fold", "events"]),
            "contrasts.csv": comparisons(waveform, power, cfg["sham_seed"]),
        }
        for name, table in tables.items():
            save_csv(OUT / name, table)
        save_json(receipt, dict(status="completed", experiment_id=cfg["experiment_id"], scope=cfg["scope"],
                                config_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(Path(__file__)),
                                tokenizer=tokenizer, train_ID_identity=lineage, measurement=source,
                                measured_target_receipt_sha256=target_hash, physical_scoring_site_scales_uV=site_scales,
                                folds=folds, signed_frequencies_hz=[index / 2 for index in range(BINS.start, BINS.stop)],
                                invocation_id=os.environ.get("INVOCATION_ID"), elapsed_s=time.monotonic() - start,
                                files={name: file_sha256(OUT / name) for name in tables}))
    print(tables["waveform_means.csv"].to_string(index=False), flush=True)
    print(tables["power_means.csv"].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(torch.device(args.device))
