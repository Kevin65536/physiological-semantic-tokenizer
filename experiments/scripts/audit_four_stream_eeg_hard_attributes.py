"""Open fixed, seeded-random and difficult held events after EEG tail adaptation."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import train_fixed_span_reader as fixed
from train_four_stream_eeg_hard_attributes import CONFIG, TASKS, config, x_spectrum
from src.foundation.typed_span import observed_view
from src.utils.io import write_json
from run_dual_component_tokenizer import owner_lock


@torch.inference_mode()
def emission(model, mod, wave, ids):
    net = model.nets[mod]
    vectors = net.encode_continuous(wave)
    decoded = net.decode_ids({b: torch.from_numpy(v.astype(np.int64))[None] for b, v in zip("SO", ids)})
    return {b: v.squeeze(0).numpy() for b, v in decoded.items() if b in ("sum", "S", "O")}, vectors


def render(folder, case, row, candidates, panel, panel_ix, event_ix, replay, dev_ix, predictions, bands):
    eeg_site, hb_site = (v[0] for v in fixed.expanded.CFG["sites"][row.task])
    sample_time = np.arange(6000) / 200 - 5
    hb_time = np.arange(300) / 10 - 5
    slot_time = np.arange(15)*2-4
    labels = ("parent", "hard_attributes")
    legends = ("Parent", "+ measured bands")
    colors = ("#878478", "#0a7476")
    scale = panel["scale"][panel_ix, :, 0].numpy().copy()
    scale[1] /= panel["gains"][row.task]
    eeg = panel["raw"][0][panel_ix, :1]
    hb = panel["raw"][1][panel_ix, :1]
    shown = observed_view(hb[:, None], torch.zeros((1, 1, 15), dtype=torch.bool), 1, hb.new_ones(1))[0]
    figure, axs = plt.subplots(3, 2, figsize=(13, 9), layout="constrained")
    axs[0, 0].plot(sample_time, (eeg[0] * scale[0]).flatten(), color="#222222", lw=.65, label="Measured X")
    measured = replay["measured"][dev_ix, 0, :, 2]
    axs[0, 1].plot(slot_time, measured, "o-", color="#222222", label="Measured X")
    decoded, latent = {}, {}
    for models, tag, label, color in zip(candidates, labels, legends, colors, strict=True):
        words = replay[f"{tag}_ids"][event_ix, :2, 0]
        voltage, latent[tag] = emission(models, 0, eeg, words)
        decoded[tag] = voltage
        axs[0, 0].plot(sample_time, voltage["sum"].flatten() * scale[0], color=color, alpha=.8, lw=.7,
                       label=label + " decoded S+O")
        alpha = x_spectrum(torch.from_numpy(voltage["sum"])[None], torch.tensor([scale[0]]), bands)[0, :, 2]
        axs[0, 1].plot(slot_time, alpha, ":", color=color, lw=1.4, label=label + " decoded S+O")
        attr = replay[f"{tag}_id_measured_predictions"][dev_ix, 0, :, 2]
        axs[0, 1].plot(slot_time, attr, "o-", color=color, ms=3, label=label + " ID readout")
    for index, branch in enumerate("SO"):
        for tag, label, color in zip(labels, legends, colors, strict=True):
            axs[1, 0].plot(sample_time, decoded[tag][branch].flatten() * scale[0], color=color,
                           ls="-" if branch == "S" else "--", lw=.8, label=f"{label} {branch}")
        delta = ((latent["hard_attributes"][branch] - latent["parent"][branch])**2).mean(-1).sqrt()[0]
        id_moved = replay["parent_ids"][event_ix, index, 0] != replay["hard_attributes_ids"][event_ix, index, 0]
        axs[1, 1].plot(slot_time, delta, "o-", label=f"EEG-{branch} latent RMS")
        axs[1, 1].plot(slot_time[id_moved], delta[id_moved], "x", color="#222222",
                       label=f"EEG-{branch} integer changed")
    h, _ = emission(candidates[0], 1, shown, replay["parent_ids"][event_ix, 2:, 0])
    for j, col in enumerate(("#b85037", "#226494")):
        name = ("HbO", "HbR")[j]
        axs[2, 0].plot(hb_time, shown.reshape(300, 2)[:, j] * scale[1], color=col, label=f"{name} measured")
        axs[2, 0].plot(hb_time, h["sum"].reshape(300, 2)[:, j] * scale[1], color=col, ls="--",
                       label=f"{name} decoded S+O")
    class_order = ("BL", "MA" if row.task == "mental_arithmetic" else "WG")
    false_label = next(v for v in class_order if v != row.condition)
    rows = predictions.loc[predictions.id.eq(row.id) & (
        (predictions.method.eq("id__selected") & predictions.arm.isin(("parent", "waveform", "hard_attributes")))
        | predictions.method.eq("raw_ordered")
    )].set_index("arm")
    methods = ["raw", "parent", "waveform", "hard_attributes"]
    contrast = rows["score_" + row.condition] - rows["score_" + false_label]
    axs[2, 1].barh(methods, contrast.reindex(methods), color=["#161616", *colors[:1], "#4a74a0", colors[1]])
    axs[2, 1].axvline(0, color="#222222", lw=.8)
    settings = (
        ("Measured and integer-decoded EEG", "Voltage (µV)"),
        ("Measured, decoded and ID-readout alpha", "8–13 Hz energy (dB re 1 µV²)"),
        ("Integer-decoded EEG-S and EEG-O", "Voltage (µV)"),
        ("Continuous changes and hard assignments", "RMS difference in latent coordinates"),
        ("Fixed Hb output in both models", "Relative Hb" if row.task == "mental_arithmetic" else "Hb (µM)"),
    )
    for ax, (title, ylabel) in zip(axs.ravel()[:5], settings, strict=True):
        ax.set(title=title, xlabel="Time relative to event marker (s)", ylabel=ylabel, xlim=(-5, 25))
        ax.legend(loc="upper right", fontsize=7.8)
        ax.grid(alpha=.17)
    axs[2, 1].set(title="Held-event ordered task scores", xlabel="Score of observed class minus other class")
    figure.suptitle(f"{row.task.replace('_',' ')} · {case} · {row.subject}/{row.record}/event {row.event}"
                    f" · EEG {eeg_site}, Hb {hb_site}", fontsize=14)
    figure.savefig(folder / f"{case}.png", dpi=180)
    plt.close(figure)
    return dict(case=case, id=row.id, subject=row.subject, record=row.record, event=int(row.event),
                label=row.condition, eeg_site=eeg_site, hb_site=hb_site,
                current_task_margin=float(contrast.loc["hard_attributes"]))


def audit(cfg, out, task):
    folder = out / "evaluation" / task
    with owner_lock(folder / "cases"):
        status = json.loads((folder / "summary.json").read_text())
        if status["status"] != "completed":
            raise ValueError("completed measured score required")
        candidates = [fixed.load_parent(cfg["parent_seed"]), fixed.load_parent(cfg["parent_seed"])]
        candidates[1].load_state_dict(torch.load(out / "hard_attributes/weights.pt", weights_only=True,
                                                 map_location="cpu"))
        predictions = pd.read_csv(folder / "task_predictions.csv.gz")
        panel = fixed.load_panel()
        m = panel["m"]
        ordered = m.loc[m.task.eq(task)]
        held = ordered.loc[ordered.split.eq("validation")]
        with np.load(folder / "replay.npz", allow_pickle=False) as r:
            replay = {k: r[k] for k in r.files}
        np.testing.assert_array_equal(ordered.id, replay["events"])
        np.testing.assert_array_equal(held.id, replay["development_events"])
        select = predictions.query("arm == 'hard_attributes' and method == 'id__selected'").set_index("id").loc[held.id]
        active = (select["score_MA"] if task == "mental_arithmetic" else select["score_WG"]) - select.score_BL
        truth = select.condition != "BL"
        margins = active.where(truth, -active).to_numpy()
        indices = [0, int(np.random.default_rng(cfg["training"]["seed"]).integers(len(held))), int(margins.argmin())]
        ordered_lookup = {key: i for i, key in enumerate(ordered.id)}
        cases = []
        for case, j in zip(("fixed", "seeded_random", "lowest_margin"), indices, strict=True):
            row = held.iloc[j]
            cases.append(render(folder / "cases", case, row, candidates, panel, row.name, ordered_lookup[row.id],
                                replay, j, predictions, cfg["attributes"]["bands_hz"]))
        write_json(folder / "cases" / "summary.json", dict(status="completed", cases=cases,
                   score="ID selected train-only regularization; margin is uncalibrated ridge score difference"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--task", required=True, choices=TASKS)
    args = p.parse_args()
    torch.set_num_threads(3)
    cfg, out = config(args.config)
    audit(cfg, out, args.task)


if __name__ == "__main__":
    main()
