"""Replay a training-qualified visible EEG-S shortlist on the fixed public panel."""

import argparse
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate_four_stream_eeg_s_shortlist import (
    CALIBRATION_SEEDS, CONFIG, TASKS, anchors, code_rows, decoded_metrics, encodings,
    fit_head, fixed, guard, load_config, source_identity, supported_ids,
)
from evaluate_four_stream_tasks import CFG as READOUT_CFG
from run_dual_component_tokenizer import owner_lock
from src.foundation.eeg_s_shortlist import BandCalibration, apply_shortlist
from src.foundation.typed_span import observed_view, view_codes
from src.utils.io import file_sha256, save_npz_atomic, write_json


def trained_contract(out, path, require_gate):
    file = out / "training/summary.json"
    result = json.loads(file.read_text())
    if result["status"] != "completed" or result["identity"] != source_identity(path):
        raise ValueError("completed training identity needed")
    if require_gate and (result.get("gate_pass") is not True or result.get("selected_weight") is None):
        raise ValueError("train-only attribute and C criteria failed; development replay prohibited by experiment")
    return result, file_sha256(file)


def calibrations(out, task, choice):
    with np.load(out / "training" / task / "calibration.npz", allow_pickle=False) as src:
        return {seed: [
            BandCalibration(*(torch.from_numpy(src[f"{seed}_{j}_{field}"]) for field in BandCalibration._fields))
            for j in range(choice["folds"])
        ] for seed in CALIBRATION_SEEDS}


@torch.inference_mode()
def score_wave(task, cfg, net, book, calibrations, weight):
    panels = {split: anchors(dict(cfg, tasks=[task]), split)[0][task] for split in ("train", "validation")}
    by_split = {}
    for role, part in panels.items():
        by_split[role] = encodings(net, part["wave"]["x"], part["scale"],
                                   cfg["selection"], cfg["resources"]["site_batch"])
    a, b = (by_split[k] for k in ("train", "validation"))
    measured = {}
    coverage_group = np.repeat(pd.factorize(panels["train"]["events"].subject)[0], 4*15)
    fit = np.arange(len(a.nearest))
    check = np.arange(len(b.nearest))
    branch_site = np.tile(fixed.expanded.CFG["sites"][task][0], len(check)//4)
    subject = np.repeat(panels["validation"]["events"].subject.to_numpy(), 4)
    frame = []
    for name, cal in [("zero", []), *((f"shortlist_seed_{seed}", rows) for seed, rows in calibrations.items())]:
        w = weight if cal else 0.
        train_ids, eval_ids = [apply_shortlist(book, data, cal, w) for data in (a, b)]
        regression = fit_head(book, train_ids, a.waveform_bands, fit, cfg["selection"]["ridge"], 1.)
        prediction = (code_rows(book, eval_ids) @ regression.weights + regression.bias)*regression.sd + regression.mean
        error = prediction - b.waveform_bands
        nmse = (error / regression.sd).square().mean(1).numpy()
        row = decoded_metrics(net, panels["validation"], eval_ids, check, cfg["resources"]["site_batch"])
        for j, band in enumerate(("delta", "theta", "alpha", "beta", "gamma")):
            row[f"{band}_nmse"] = nmse[:, j]
            row[f"{band}_bias_db"] = error[..., j].mean(1).numpy()
        for j, q in enumerate(book):
            support = supported_ids(train_ids[:, j].ravel().numpy(), coverage_group, len(q),
                                    cfg["guardrails"]["support"])
            row[f"coverage_{'SO'[j]}"] = support[eval_ids[:, j].numpy()].mean(-1)
        row["changed_s_fraction"] = (eval_ids[:, 0] != b.nearest[:, 0]).float().mean(-1).numpy()
        row["subject"], row["site"], row["method"] = subject, branch_site, name
        frame.append(row)
    table = pd.concat(frame, ignore_index=True)
    people = table.groupby(["method", "subject"]).mean(numeric_only=True)
    baseline = people.loc["zero"]
    for seed in CALIBRATION_SEEDS:
        method = f"shortlist_seed_{seed}"
        candidate = people.loc[method]
        gain = baseline.alpha_nmse - candidate.alpha_nmse
        measured[method] = dict(alpha_gain=float(gain.mean()), positive_people=int(gain.gt(0).sum()),
                                people=len(gain), guardrails=guard(candidate, baseline, cfg["guardrails"]))
    return table, measured


@torch.inference_mode()
def task_assignments(model, panel, idx, exact, cal, weight, cfg):
    space = panel["raw"][0][idx]
    batch = cfg["resources"]["site_batch"]
    n = len(space)
    spectrum = encodings(model.nets[0], space.flatten(0, 1), panel["scale"][idx, 0].flatten(),
                         cfg["selection"], batch)
    def eeg_grid(tensor):
        return tensor.reshape(n, 4, 2, 15).permute(0, 2, 1, 3).numpy()
    cpu_eeg = eeg_grid(spectrum.nearest)
    hb = []
    for lo in range(0, len(idx), batch // 4):
        raw = panel["raw"][1][idx[lo:lo+batch//4]]
        hidden = torch.zeros(raw.shape[:-1], dtype=torch.bool)
        _, codes = view_codes(model.nets[1], observed_view(raw, hidden, 1, panel["gain"]))
        hb.append(torch.stack(codes, dim=1).numpy())
    cpu_original = np.concatenate([cpu_eeg, np.concatenate(hb)], axis=1)
    agreement = (cpu_original == exact).mean(axis=(0, 2, 3))
    if agreement.min() < READOUT_CFG["id_replay_min_agreement"]:
        raise ValueError("full panel CPU vs retained exact replay fails tolerance")
    books = [model.nets[0].branches[b]["quantizer"].codebook for b in "SO"]
    tokens = {"zero": exact}
    report = {}
    trace = {}
    for seed, folds in cal.items():
        label = f"shortlist_seed_{seed}"
        chosen = eeg_grid(apply_shortlist(books, spectrum, folds, weight))
        shifted = spectrum._replace(waveform_bands=torch.roll(spectrum.waveform_bands, shifts=3, dims=1))
        altered = eeg_grid(apply_shortlist(books, shifted, folds, weight))
        strict = cpu_eeg[:, 0] == exact[:, 0]
        changed = strict & (chosen[:, 0] != cpu_eeg[:, 0])
        emitted = exact.copy()
        emitted[:, 0] = np.where(strict, chosen[:, 0], exact[:, 0])
        if not np.array_equal(emitted[:, 1:], exact[:, 1:]):
            raise ValueError("non-S IDs must carry through the frozen full panel")
        tokens[label] = emitted
        trace[f"{label}_changed"] = changed
        trace[f"{label}_shifted_differs"] = strict & (chosen[:, 0] != altered[:, 0])
        report[label] = dict(s_changed=int(changed.sum()), s_eligible=int(strict.sum()),
                             s_slots=int(strict.size), shifted_input_delta=int(trace[f"{label}_shifted_differs"].sum()))
    return tokens, report, cpu_original, trace, agreement, spectrum.waveform_bands


@torch.inference_mode()
def task_measurement(books, meta, tokens, observed_bands, cfg):
    spec = cfg["selection"]
    n = len(meta)
    train = np.flatnonzero(np.repeat(meta.split.eq("train").to_numpy(), 4))
    dev = np.flatnonzero(np.repeat(meta.split.eq("validation").to_numpy(), 4))
    rows = []
    for label, arr in tokens.items():
        ids = torch.from_numpy(arr[:, :2].transpose(0, 2, 1, 3).reshape(-1, 2, 15).astype(np.int64))
        cal = fit_head(books, ids, observed_bands, train, spec["ridge"], 1.)
        estimate = (code_rows(books, ids[dev]) @ cal.weights + cal.bias) * cal.sd + cal.mean
        error = estimate - observed_bands[dev]
        sample = meta.iloc[np.repeat(np.arange(n), 4)[dev]][["id", "split", "subject", "record"]].copy()
        sample["method"] = label
        sample["site"] = np.tile(fixed.expanded.CFG["sites"][meta.task.iloc[0]][0], len(dev)//4)
        for j, band in enumerate(("delta", "theta", "alpha", "beta", "gamma")):
            sample[f"{band}_nmse"] = (error/cal.sd).square().mean(1)[:, j].numpy()
            sample[f"{band}_bias_db"] = error.mean(1)[:, j].numpy()
        rows.append(sample)
    return pd.concat(rows, ignore_index=True)


def replay(cfg, path, out, task):
    train, gate_sha = trained_contract(out, path, True)
    weight = train["selected_weight"]
    target = out / "inference" / task
    with owner_lock(target):
        t0 = time.monotonic()
        source = source_identity(path)
        signature = dict(panel=source["panel"], source=source, task=task, selected_weight=weight,
                         training_gate_sha256=gate_sha, replay_sha256=file_sha256(Path(__file__)),
                         calibration_sha256=file_sha256(out / "training" / task / "calibration.npz"))
        if (target / "done.json").is_file():
            existing = json.loads((target / "done.json").read_text())
            if any(existing[key] != value for key, value in signature.items()):
                raise ValueError("completed replay uses different data, config or source")
            return
        cal = calibrations(out, task, cfg["selection"])
        model = fixed.load_parent(cfg["parent_seed"])
        panel = fixed.load_panel()
        meta = panel["m"]
        idx = np.flatnonzero(meta.task.eq(task))
        selected = meta.iloc[idx].reset_index(drop=True)
        ids = fixed.reference_ids(json.dumps(fixed.panel_identity(), sort_keys=True), panel)[idx]
        tokens, changes, cpu_replay, trace, agreement, observed_bands = task_assignments(
            model, panel, idx, ids, cal, weight, cfg,
        )
        books = [model.nets[0].branches[b]["quantizer"].codebook for b in "SO"]
        wave, metrics = score_wave(task, cfg, model.nets[0], books, cal, weight)
        measurement = task_measurement(books, selected, tokens, observed_bands, cfg)
        measurement.to_csv(target / "attribute_task_events.csv.gz", index=False)
        wave.to_csv(target / "waveform_anchors.csv.gz", index=False)
        save_npz_atomic(target / "tokens.npz", events=selected.id.to_numpy(dtype=str),
                        **{key: arr.astype(np.uint16) for key, arr in tokens.items()})
        save_npz_atomic(target / "assignment_trace.npz", cpu_zero=cpu_replay.astype(np.uint16), **trace)
        write_json(target / "done.json", dict(status="completed", events=len(selected), scope=cfg["scope"],
            tokens_sha256=file_sha256(target / "tokens.npz"), identity_changes=changes,
            cpu_id_agreement=agreement.tolist(), wave_and_attribute_g0=metrics,
            seconds=time.monotonic()-t0, **signature))


def training_figure(cfg, path, out):
    score, _ = trained_contract(out, path, False)
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    for axes, task in zip(axs, TASKS, strict=True):
        rows = pd.read_csv(out / "training" / task / "people.csv")
        stats = score["tasks"][task]["contrasts"]
        for seed, pigment in zip(CALIBRATION_SEEDS, ("#165f63", "#b77432"), strict=True):
            weight = [r["weight"] for r in stats if r["seed"] == seed]
            share = [r["changed_s_fraction"] for r in stats if r["seed"] == seed]
            gain = [r["alpha_gain"] for r in stats if r["seed"] == seed]
            x = [r["wave_and_health"]["macro_nmse_relative_change"]*100 for r in stats if r["seed"] == seed]
            axes[0].plot(weight, gain, "o-", color=pigment, label=str(seed))
            axes[1].plot(weight, x, "o-", color=pigment, label=str(seed))
            axes[2].plot(weight, np.array(share)*100, "o-", color=pigment, label=str(seed))
            pivot = rows.loc[rows.seed.eq(seed)].pivot(index="subject", columns="weight", values="alpha_nmse")
            axes[0].plot(weight, (pivot[0].to_numpy()[:, None]-pivot[weight].to_numpy()).T,
                         color=pigment, alpha=.14, lw=.6)
        axes[0].axhline(.02 if task == "mental_arithmetic" else -.01, ls="--", color="#222222", lw=.9)
        axes[1].axhline(2, ls="--", color="#222222", lw=.9)
        names = ("Alpha error reduction vs zero", "EEG X/S/O waveform NMSE change", "EEG-S slots assigned a different ID")
        labels = ("Reduction in train-variance units", "Relative change (%)", "Changed slots (%)")
        for ax, title, ylabel in zip(axes, names, labels, strict=True):
            ax.set(title=title, ylabel=ylabel, xlabel="Frequency-distance weight")
            ax.legend(title="Fold seed")
            ax.grid(alpha=.2)
        axes[2].text(.97, .05, task.replace("_", " ").title(), transform=axes[2].transAxes,
                     ha="right", va="bottom", weight="bold")
    fig.suptitle("EEG-S shortlist on held training people · three grouped folds per seed")
    fig.savefig(out / "training" / "train_screen.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.add_subparsers(dest="command", required=True)
    args.add_parser("train-figure")
    emit = args.add_parser("emit")
    emit.add_argument("--task", choices=TASKS, required=True)
    opts = p.parse_args()
    cfg, out = load_config(opts.config)
    torch.set_num_threads(cfg["resources"]["threads"])
    if opts.command == "emit":
        replay(cfg, opts.config, out, opts.task)
    else:
        training_figure(cfg, opts.config, out)


if __name__ == "__main__":
    main()
