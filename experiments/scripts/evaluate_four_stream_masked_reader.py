"""Replay the ordered task-trained readers on the preregistered measured Hb target."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from evaluate_four_stream_paths import capture, encode_source, probability, reconstruct, samples_in_units
from run_dual_component_tokenizer import owner_lock
from score_four_stream_masked_physiology import (
    CFG, COLORS, HIDDEN, OUT, PAIR_WITNESSES, PREDICTORS, ROOT, SHIFTS, SWAP, TARGET_SLOTS,
    config_record, contrasts, evaluate_errors, load_panel, mask_hb, panel_for_task, result_gate,
    signed_errors_in_units, slope, validate,
)
import train_fixed_span_reader as fixed
from train_four_stream_ordered_tasks import DEFAULT_CONFIG, artifact, load_task_checkpoint, read_config
from src.foundation.typed_span import observed_view, view_codes
from src.utils.io import file_sha256, save_npz_atomic, write_json


FORECAST = ("paired", "same_budget_no_cross", *PAIR_WITNESSES)
EMPIRICAL = ("linear_visible_hb", "hb_only", "equal_width_hb", "donor_fit_and_input")
METHODS = (*FORECAST, *EMPIRICAL)


def read_probe(task, pairs):
    folder = OUT / "probe" / task
    if not (folder / "done.json").is_file():
        raise ValueError(f"completed physical reference needed for {task}")
    resolved = fixed.base.read(folder.parent / "resolved.json")
    current = config_record()
    if any(resolved[key] != current[key] for key in ("config", "config_sha256", "panel")):
        raise ValueError(f"physical reference for {task} has another contract or panel")
    with np.load(folder / "predictions.npz", allow_pickle=False) as values:
        np.testing.assert_array_equal(values["events"], pairs.id)
        np.testing.assert_array_equal(values["predictors"], PREDICTORS)
        arrays = {key: values[key] for key in ("measured", "raw", "raw_scale")}
    dev = pairs.split.eq("validation").to_numpy()
    baselines = arrays["raw"][dev][:, [PREDICTORS.index(method) for method in EMPIRICAL]]
    return baselines, arrays["measured"][dev], arrays["raw_scale"][dev], dict(
        resolved=resolved, predictions_sha256=file_sha256(folder / "predictions.npz"),
    )


def source_for(method, paired, donor):
    if method == "donor_input":
        return donor
    if method in SHIFTS:
        return [value.roll(SHIFTS[method], dims=2) for value in paired]
    if method == "spatial_swap":
        return [value[:, SWAP] for value in paired]
    return paired


def reader_forecast(reader, source, target, xy, hidden, corrupt_ids, labels, net, *, cross, trace):
    if trace and cross:
        encoded, _, messages, weights = capture(reader, source, target, xy, hidden, 1, cross)
    else:
        encoded = reader.encode_target(source, target, xy, hidden, 1, (0, 1) if cross else (), "joint")
    logits = {b: reader.output[2 + b](encoded[b][hidden]) for b in range(2)}
    stats = [probability(logits[b], labels[b]) for b in range(2)]
    decoded = reconstruct(net, corrupt_ids, logits, hidden)
    shape = (*hidden.shape[:2], len(TARGET_SLOTS), 2)
    nll = torch.stack([item[1] for item in stats], dim=-1).reshape(shape)
    artifact = {}
    if trace:
        for i, name in ((1, "truth_surprisal_bits"), (2, "top_probability"), (5, "top_id")):
            artifact[name] = torch.stack([item[i] for item in stats], -1).reshape(shape).numpy()
        if cross:
            artifact.update({f"path_{key}_message": value.numpy() for key, value in messages.items()})
            artifact.update({f"path_{key}_weight": value.numpy() for key, value in weights.items()})
    return decoded, nll.numpy(), artifact


@torch.inference_mode()
def forecast_batch(models, data, nets, books, ids, pairs, *, trace=False):
    pair_indices = pairs.event_index.to_numpy()
    donor_indices = pairs.donor.to_numpy()
    paired_source = fixed.code_vectors(books[0], ids[pair_indices, :2])
    donor_source = fixed.code_vectors(books[0], ids[donor_indices, :2])
    hidden_view, hide = mask_hb(data["raw"][1][pair_indices])
    target, corrupt_ids = view_codes(nets[1], hidden_view)
    xy = data["xy"][pair_indices]
    truth = torch.as_tensor(ids[pair_indices, 2:].astype(np.int64))
    labels = [truth[:, b][hide] for b in range(2)]
    native_scale = data["scale"][pair_indices, 1]
    outputs, nll, payload = [], [], {}
    if trace:
        no_hide = torch.zeros_like(hide)
        hb = observed_view(data["raw"][1][pair_indices], no_hide, 1, data["gain"])
        source_raw = data["raw"][0][pair_indices]
        donor_raw = data["raw"][0][donor_indices]
        paired_latent = encode_source(nets[0], source_raw)[2]
        donor_latent = encode_source(nets[0], donor_raw)[2]
        payload.update(hb_raw=samples_in_units(hb, native_scale, pairs, 1, data).numpy(),
                       eeg_raw=samples_in_units(source_raw, data["scale"][pair_indices, 0], pairs, 0, data).numpy(),
                       eeg_donor=samples_in_units(donor_raw, data["scale"][donor_indices, 0], pairs, 0, data).numpy(),
                       eeg_true_ids=ids[pair_indices, :2], eeg_donor_ids=ids[donor_indices, :2],
                       hb_true_ids=ids[pair_indices, 2:], eeg_latent=paired_latent.numpy(),
                       eeg_donor_latent=donor_latent.numpy(), xy=xy.numpy())
        hb_truth = nets[1].decode_ids({b: truth[:, j].flatten(0, 1) for j, b in enumerate("SO")})
        eeg_truth = nets[0].decode_ids({b: torch.as_tensor(ids[pair_indices, j].astype(np.int64)).flatten(0, 1)
                                      for j, b in enumerate("SO")})
        for name, truth_parts, raw, modality in (("hb", hb_truth, hb, 1), ("eeg", eeg_truth, source_raw, 0)):
            for key in ("S", "O", "sum"):
                waves = truth_parts[key].reshape_as(raw)
                payload[f"{name}_decoded_{key}"] = samples_in_units(
                    waves, data["scale"][pair_indices, modality], pairs, modality, data).numpy()
        full_codes = [paired_source, fixed.code_vectors(books[1], ids[pair_indices, 2:])]
    for method in FORECAST:
        cross = method != "same_budget_no_cross"
        model = models[0 if cross else 1]
        source = source_for(method, paired_source, donor_source)
        decoded, error, details = reader_forecast(model.reader, source, target, xy, hide, corrupt_ids, labels,
                                                  nets[1], cross=cross, trace=trace)
        wave = samples_in_units(decoded["sum"].reshape_as(hidden_view), native_scale, pairs, 1, data)
        colors = wave.reshape(*wave.shape[:3], 20, 2)
        outputs.append(slope(colors[:, :, HIDDEN], 10).numpy())
        nll.append(error)
        if trace:
            payload[f"{method}__wave"] = wave.numpy()
            payload[f"{method}__task_probability"] = model(full_codes, xy, source_codes=[source, full_codes[1]]
                                                            ).mean(1).softmax(-1).numpy()
            payload.update({f"{method}__{key}": value for key, value in details.items()})
    return np.stack(outputs, axis=1), np.stack(nll, axis=1), payload


def bits_table(nll, meta, task, seed):
    rows = []
    names = ("Hb-S", "Hb-O", "both")
    for subject, group in meta.groupby("subject"):
        average = nll[group.index].mean(axis=(0, 2, 3))
        average = np.column_stack((average, average.mean(1)))
        for method, values in zip(FORECAST, average, strict=True):
            for name, bits, paired in zip(names, values, average[0], strict=True):
                rows.append(dict(task=task, seed=seed, subject=subject, events=len(group),
                                 method=method, branch=name, nll_bits_per_id=float(bits),
                                 delta_bits_per_id=float(bits - paired)))
    people = pd.DataFrame(rows)
    summary = people.groupby(["task", "seed", "method", "branch"], sort=False).agg(
        people=("subject", "size"), events=("events", "sum"), mean_nll_bits_per_id=("nll_bits_per_id", "mean"),
        mean_delta_bits_per_id=("delta_bits_per_id", "mean"),
        positive_people=("delta_bits_per_id", lambda x: int((x > 0).sum())),
    ).reset_index()
    gate = CFG["thresholds"]
    summary["passes_engineering_threshold"] = (
        summary.mean_delta_bits_per_id.ge(np.where(summary.method.eq("same_budget_no_cross"),
                                                 gate["mask_bits_per_id_reduction"],
                                                 gate["intervention_bits_per_id_reduction"]))
        & (summary.positive_people / summary.people).ge(gate["positive_people_fraction"])
    )
    return people, summary


def case_indices(people, predictions, measured, scale):
    error = ((predictions[:, 1] - measured) / scale[:, :, None]) ** 2
    ix = np.arange(len(people))
    random = np.random.default_rng(61201).choice(ix[1:])
    difficult = next(i for i in np.argsort(-error.mean((1, 2, 3)), kind="stable") if i not in (0, random))
    return dict(fixed=0, random=int(random), difficult=int(difficult))


def draw_cases(folder, task, seed, cases, traces):
    import matplotlib.pyplot as plt

    palette = {"paired": "#0072b2", "same_budget_no_cross": "#e69f00", "donor_input": "#009e73"}
    labels = {"paired": "Paired", "same_budget_no_cross": "No cross", "donor_input": "Donor EEG"}
    eeg_time = -5 + np.arange(6000) / 200
    hb_time = -5 + np.arange(300) / 10
    slot = -5 + 2 * np.arange(15) + 1
    lo, hi = -5 + 2 * HIDDEN.start, -5 + 2 * HIDDEN.stop
    for i, case in enumerate(cases.itertuples(index=False)):
        fig, ax = plt.subplots(4, 2, figsize=(12, 11), layout="constrained")
        eeg_name, hb_name = [x[0] for x in fixed.expanded.CFG["sites"][task]]
        fig.suptitle(f"{task} · {case.category} · {case.subject}/{case.record}/event {case.event} · seed {seed}\n"
                     "EEG source intervention and offline held-Hb completion", fontsize=13)
        ax[0, 0].plot(eeg_time, traces["eeg_raw"][i, 0].ravel(), color="#222222", lw=.6, label="Measured EEG")
        ax[0, 0].plot(eeg_time, traces["eeg_donor"][i, 0].ravel(), color=palette["donor_input"], lw=.5,
                      alpha=.7, label="Disjoint EEG donor")
        ax[0, 0].set(title=eeg_name, ylabel="EEG (µV)")
        ax[0, 0].legend(fontsize=8)
        for color, pane in enumerate(ax[1]):
            pane.plot(hb_time, traces["hb_raw"][i, 0].reshape(300, 2)[:, color], "-k", lw=1.1, label="Measured")
            pane.plot(hb_time, traces["hb_decoded_sum"][i, 0].reshape(300, 2)[:, color], "--", c="#555555",
                      lw=1, label="Complete-ID decode")
            for method, style in zip(labels, ("-", "--", ":"), strict=True):
                pane.plot(hb_time, traces[f"{method}__wave"][i, 0].reshape(300, 2)[:, color],
                          ls=style, lw=1.2, c=palette[method], label=labels[method])
            pane.set(title=f"{hb_name} · {COLORS[color]}", ylabel="µM" if task == "wg" else "relative Hb")
        ax[1, 0].legend(ncol=2, fontsize=7)
        for b, shape in enumerate(("o-", "s--")):
            correct = traces["eeg_true_ids"][i, b, 0] == traces["eeg_donor_ids"][i, b, 0]
            ax[0, 1].plot(slot, correct + 1.15 * b, shape, label=f"EEG-{'SO'[b]} unchanged ID")
            ax[2, 1].plot(slot, np.linalg.norm(traces["eeg_latent"][i, 0, :, b] -
                                                   traces["eeg_donor_latent"][i, 0, :, b], axis=-1),
                          shape, label=f"EEG-{'SO'[b]} latent distance")
            for method in ("paired", "donor_input"):
                ax[3, 0].plot(slot[TARGET_SLOTS], traces[f"{method}__top_probability"][i, 0, :, b], shape,
                              color=palette[method], label=f"{labels[method]} Hb-{'SO'[b]}")
        ax[0, 1].set(yticks=[0, 1, 1.15, 2.15], yticklabels=["S changed", "S same", "O changed", "O same"],
                     title="EEG donor changes exact source IDs")
        ax[2, 1].legend(fontsize=8)
        ax[2, 1].set(ylabel="Latent Euclidean distance", title="EEG source latent change")
        for path in range(4):
            p = traces[f"paired__path_{path}_message"][i, 0]
            q = traces[f"donor_input__path_{path}_message"][i, 0]
            ax[2, 0].plot(slot, np.linalg.norm(p - q, axis=-1), marker=".",
                          label=f"EEG-{'SO'[path // 2]} → Hb-{'SO'[path % 2]}")
        ax[2, 0].legend(ncol=2, fontsize=8)
        ax[2, 0].set(title="Change in realized reader messages", ylabel="Message Euclidean distance")
        ax[3, 0].legend(ncol=2, fontsize=8)
        ax[3, 0].set(title="Probability of each predicted Hb ID", ylabel="Top-ID probability")
        outputs = [traces[f"{method}__task_probability"][i, 1] for method in ("paired", "donor_input", *SHIFTS,
                                                                              "spatial_swap")]
        ax[3, 1].barh(np.arange(len(outputs)), outputs, color="#0072b2")
        ax[3, 1].set(yticks=np.arange(len(outputs)), yticklabels=["Paired", "Donor", "−6 s", "+6 s", "Left/right"],
                     xlim=[0, 1], xlabel=f"Full-window probability of {'MA' if task == 'mental_arithmetic' else 'WG'}",
                     title="Task score at the same source substitutions")
        for pane in list(ax[:3].ravel()) + [ax[3, 0]]:
            pane.axvspan(lo, hi, color="#9da9ad", alpha=.18)
            pane.set_xlabel("Event-relative time (s)")
        fig.savefig(folder / f"{case.category}_chain.png", dpi=180)
        plt.close(fig)


def run_case(task, seed, training_cfg, data, nets, ids, books, output):
    pairs, _ = panel_for_task(data["m"], {}, task)
    empirical, measured, scale, probe_identity = read_probe(task, pairs)
    pairs = pairs.loc[pairs.split.eq("validation")].reset_index(drop=True)
    cfg = read_config(training_cfg)
    paths = [artifact(ROOT / cfg["output"], task, arm, seed) / "checkpoint.pt"
             for arm in ("pretrained_cross", "pretrained_no_cross")]
    models = [load_task_checkpoint(path, training_cfg) for path in paths]
    if not models[0].cross or models[1].cross:
        raise ValueError("expected paired ordered cross/no-cross arms")
    identity = dict(task=task, seed=seed, source_contract=config_record(), empirical_reference=probe_identity,
                    training_contract_sha256=file_sha256(training_cfg), assessment_sha256=file_sha256(Path(__file__)),
                    checkpoints=[dict(path=str(path.relative_to(ROOT)), sha256=file_sha256(path)) for path in paths])
    start = time.monotonic()
    archive = output / "predictions.npz"
    marker = output / "scored.json"
    if marker.is_file():
        state = fixed.base.read(marker)
        if state["identity"] != identity or state["predictions_sha256"] != file_sha256(archive):
            raise ValueError("existing reader prediction has another source or contract identity")
        with np.load(archive, allow_pickle=False) as saved:
            predictions, nll = saved["slope"], saved["nll_bits"]
    else:
        batch = CFG["resources"]["batch"]
        pieces = [forecast_batch(models, data, nets, books, ids, pairs.iloc[lo:lo + batch])
                  for lo in range(0, len(pairs), batch)]
        predictions = np.column_stack((np.concatenate([x[0] for x in pieces]), empirical))
        nll = np.concatenate([x[1] for x in pieces])
        save_npz_atomic(archive, measured=measured, slope=predictions, sd=scale, nll_bits=nll,
                        methods=np.asarray(METHODS), id_methods=np.asarray(FORECAST), events=pairs.id.to_numpy(dtype=str))
        write_json(marker, dict(identity=identity, predictions_sha256=file_sha256(archive)))
    people = evaluate_errors(pairs, predictions, measured, scale, task, f"ordered_{seed}", names=METHODS[1:])
    comparisons = contrasts(people)
    bits, bit_comparisons = bits_table(nll, pairs, task, seed)
    people.to_csv(output / "physical_people.csv", index=False)
    signed_errors_in_units(pairs, predictions, measured, task, f"ordered_{seed}", names=METHODS[1:]).to_csv(
        output / "physical_unit_errors.csv", index=False,
    )
    comparisons.to_csv(output / "physical_contrasts.csv", index=False)
    bits.to_csv(output / "id_people.csv", index=False)
    bit_comparisons.to_csv(output / "id_contrasts.csv", index=False)
    pairs.to_csv(output / "events.csv", index=False)
    rules = case_indices(pairs, predictions, measured, scale)
    chosen = pairs.iloc[list(rules.values())].copy()
    chosen["category"] = list(rules)
    chosen.to_csv(output / "visual_cases.csv", index=False)
    _, _, trace = forecast_batch(models, data, nets, books, ids, chosen, trace=True)
    save_npz_atomic(output / "chains.npz", events=chosen.id.to_numpy(dtype=str), **trace)
    draw_cases(output, task, seed, chosen, trace)
    required = bit_comparisons.query("branch == 'both' and method != 'paired'")
    result = dict(status="completed", **identity, events=len(pairs), people=pairs.subject.nunique(),
                  measured_endpoints=result_gate(comparisons, METHODS[1:]),
                  id_endpoints_pass=bool(len(required) == len(FORECAST) - 1 and required.passes_engineering_threshold.all()),
                  wall_seconds=time.monotonic() - start)
    write_json(output / "summary.json", result)
    print(f"{task} reader seed={seed} {result['measured_endpoints']} ID pass={result['id_endpoints_pass']} "
          f"{result['wall_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--task", choices=[CFG["tasks"][key] for key in ("primary", "transfer")])
    parser.add_argument("--seed", type=int, choices=(1201, 1217))
    args = parser.parse_args()
    validate()
    torch.set_num_threads(CFG["resources"]["torch_threads"])
    data, nets, ids = load_panel()
    books = fixed.load_books(nets)
    tasks = (args.task,) if args.task else (CFG["tasks"]["primary"], CFG["tasks"]["transfer"])
    seeds = (args.seed,) if args.seed is not None else (1201, 1217)
    for task in tasks:
        for seed in seeds:
            folder = OUT / "ordered_reader" / task / f"seed_{seed}"
            with owner_lock(folder):
                if not (folder / "summary.json").is_file():
                    run_case(task, seed, args.training_config, data, nets, ids, books, folder)


if __name__ == "__main__":
    main()
