"""Measure adaptive instrument-by-time allocation with decoder-only packet replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import yaml

import score_open_codec_utility as utility
from run_dual_component_tokenizer import owner_lock
from src.foundation import bimodal_rate_packet as packet
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = utility.CONFIG.with_name("open_rate_allocation_v1.yaml")
OUTPUT = utility.OUTPUT.with_name("rate_allocation")
shape, task = utility.shape, utility.task
POLICY = (*packet.MODES, "base_only")
STATIC = ("static_precise", "static_padded", "shared_precise")
PROFILE = {"mental_arithmetic": 0, "wg": 1}
SEEDS = (1301, 1327)


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    bits = cfg["packet"]
    if (cfg["experiment_id"] != "TK-OPEN-RATE-ALLOCATION-v1"
            or CONFIG.with_name(cfg["source"]) != utility.CONFIG
            or (shape.fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["scope"] != utility.config()["scope"]
            or tuple(cfg["seeds"]) != SEEDS or cfg["training"]["labels_in_sender"]
            or cfg["training"]["folds"] != 3 or cfg["training"]["iterations"] != 48
            or bits["bytes"] != packet.PACKET_BYTES or bits["event_seconds"] != 30
            or bits["eeg_base_bits"] != sum(packet.EEG_FIELDS)
            or bits["hb_base_bits"] != sum(packet.HB_FIELDS)):
        raise ValueError("expected measured public rate-allocation contract")
    for mode in packet.MODES:
        if sum(packet.layout(mode)) != bits["bytes"] * 8:
            raise ValueError("packet budget does not match the protocol")
    return cfg


def clip_rows(events):
    return (20 * events[:, None] + np.arange(20)).reshape(-1)


def person_means(values, subjects):
    return np.stack([values[subjects == p].mean(0) for p in np.unique(subjects)])


def receiver_designs(eeg, hb, gain):
    features = utility.waveform_descriptors(hb, gain)
    return {"full": np.column_stack((eeg.reshape(len(eeg), -1), features.reshape(len(eeg), -1))),
            "eeg": eeg.reshape(len(eeg), -1), "hb": features.reshape(len(eeg), -1)}


def raw_designs(raw, hb):
    eeg = raw[:, 0].reshape(len(raw), -1)
    h = raw[:, 1].reshape(len(raw), -1)
    return {"full": np.column_stack((eeg, h)), "eeg": eeg, "hb": h,
            "full_wave": np.column_stack((eeg, hb.reshape(len(raw), -1)))}


def all_gains(books, eeg, hb, people):
    residual = books.base(eeg, hb)[-1]
    return {mode: person_means(books.choices(residual, mode)[-1], people) for mode in STATIC}


def allocation(gains):
    return {mode: packet.select_top(values.mean(0), 4) for mode, values in gains.items()}


def fit_fold(e, h, weights, fit, hb_init, seed, opts):
    clips = clip_rows(fit)
    if hb_init is None:
        keep = shape.config()["training"]
        hb_init, _ = shape.codec.HBCodec.fit(h[clips], weights[clips], "whole_residual",
                                           seed, keep["max_iterations_per_book"], keep["extra_coarse_centered_loss_weight"])
    return packet.fit_rate_books(e[fit], h[clips], hb_init, weights[clips][::20], seed, opts["iterations"])


def exact_packet(books, mode, profile, e, h, positions):
    if mode == "base_only":
        n = len(e)
        ei, hi, _, _ = books.base(e, h)
        return packet.encode_packet("static_padded", profile, ei, hi,
                                    np.broadcast_to(positions["static_padded"], (n, 4)), np.zeros((n, 4), np.uint8))
    return books.packet(mode, profile, e, h, positions.get(mode))


def save_bytes(path, array):
    saved = path.with_suffix(".partial")
    saved.write_bytes(array.tobytes())
    saved.replace(path)
    if path.stat().st_size != len(array) * packet.PACKET_BYTES:
        raise ValueError("payload file is not exactly 64 bytes per admitted event")
    replay = np.fromfile(path, dtype=np.uint8).reshape(-1, packet.PACKET_BYTES)
    np.testing.assert_array_equal(replay, array)
    return replay


def score_distortion(eeg, hb, measured_eeg, measured_hb, books, meta, mode, seed, loc):
    e_site = np.square((eeg - measured_eeg) / books.eeg_scale).mean((2, 3))
    e = e_site.mean(1)
    m = shape.score_shapes(measured_hb, hb, books.hb.scale)
    fields = {}
    for metric in ["wave_nmse", "centered_nmse", "native_mse"]:
        v = m[metric].reshape(len(meta), 20, 2).mean(1)
        if metric == "native_mse":
            v = np.sqrt(v)
            metric = "native_rmse"
        for i, color in enumerate(shape.COLORS):
            fields[f"hb_{metric}_{color}"] = v[:, i]
    h_site = m["wave_nmse"].reshape(len(meta), 4, 5, 2).mean(2)
    for j in range(4):
        fields[f"eeg_site{j}_nmse"] = e_site[:, j]
        for i, color in enumerate(shape.COLORS):
            fields[f"hb_site{j}_nmse_{color}"] = h_site[:, j, i]
    eeg_fields = (loc < 5).sum(1)
    hb_fields = 4 - eeg_fields
    if mode in ("base_only", "shared_precise"):
        hb_fields = eeg_fields = 0 if mode == "base_only" else 4
    return meta[task.EVENT_COLUMNS].assign(
        mode=mode, seed=seed, eeg_attribute_nmse=e,
        eeg_spectral_rmse_db=np.sqrt(np.square(eeg[..., :5] - measured_eeg[..., :5]).mean((1, 2, 3))),
        total_distortion=(e + fields["hb_wave_nmse_HbO"] / 2 + fields["hb_wave_nmse_HbR"] / 2) / 2,
        refined_eeg_fields=eeg_fields, refined_hb_fields=hb_fields,
        **fields,
    )


def flatten_state(books, static):
    arrays = dict(eeg_center=books.eeg_center, eeg_scale=books.eeg_scale, eeg_base=books.eeg,
                  shared=books.shared_detail, hb_location=books.hb.location, hb_scale=books.hb.scale,
                  hb_coarse=books.hb.coarse, hb_local=books.hb.local)
    for i in (5, 7):
        arrays[f"eeg_detail_{i}"] = books.eeg_detail[i]
        arrays[f"hb_detail_{i}"] = books.hb_detail[i]
    arrays.update({f"positions_{k}": v for k, v in static.items()})
    return arrays


def restore_state(arrays):
    HbCodec = shape.codec.HBCodec
    hb = HbCodec("whole_residual", *[arrays[f"hb_{key}"] for key in ("location", "scale", "coarse", "local")])
    books = packet.RateBooks(hb, arrays["eeg_center"], arrays["eeg_scale"], arrays["eeg_base"],
                             {i: arrays[f"eeg_detail_{i}"] for i in (5, 7)},
                             {i: arrays[f"hb_detail_{i}"] for i in (5, 7)}, arrays["shared"])
    static = {k: arrays[f"positions_{k}"] for k in STATIC}
    return books, static


def fit_one(name, seed, training, development, raw, gain, existing, cfg, lineage):
    start = time.monotonic()
    path = OUTPUT / name / str(seed)
    with owner_lock(path):
        done = path / "done.json"
        if done.exists():
            old = json.loads(done.read_text())
            if (old["lineage"] != lineage or any(file_sha256(path / k) != v for k, v in old["files"].items())):
                raise ValueError("wrong resumed rate-allocation evidence")
            return path
        tmeta, train_hb, weights, _ = training
        dmeta, dev_hb, _, _ = development
        meta = pd.concat((tmeta, dmeta), ignore_index=True)
        h = np.concatenate((train_hb, dev_hb))
        e = np.ascontiguousarray(raw[:, 0])
        n = len(tmeta)
        profile = PROFILE[name]
        tr, te = np.arange(n), np.arange(n, len(meta))
        people = meta.subject.to_numpy()
        alphas = cfg["training"]["ridge"]
        fits, held_gains, identities = {mode: [] for mode in POLICY}, {mode: [] for mode in STATIC}, []
        for fit, held in task.ridge.folds_for(meta, cfg["training"]["folds"]):
            book = fit_fold(e, train_hb, weights, fit, None, seed, cfg["training"])
            fit_gains = all_gains(book, e[fit], train_hb[clip_rows(fit)], people[fit])
            static = allocation(fit_gains)
            outer_gains = all_gains(book, e[held], train_hb[clip_rows(held)], people[held])
            for mode, values in outer_gains.items():
                held_gains[mode].append(values)
            identities.append(dict(fit=sorted(set(people[fit])), held=sorted(set(people[held])),
                                   static={k: v.tolist() for k, v in static.items()}))
            for mode in POLICY:
                bits = exact_packet(book, mode, profile, e[:n], train_hb, static)
                decoded, _ = book.restore(bits, profile, static)
                fits[mode].append((fit, held, receiver_designs(*decoded, gain)))
        positions = allocation({mode: np.concatenate(values) for mode, values in held_gains.items()})
        book = fit_fold(e, train_hb, weights, tr, existing, seed, cfg["training"])
        save_npz_atomic(path / "receiver.npz", **flatten_state(book, positions))
        with np.load(path / "receiver.npz", allow_pickle=False) as arrays:
            rec, placements = restore_state(arrays)
        estimate, search, ridge_state, errors, allocation_table = [], [], {}, [], []
        for mode in POLICY:
            stream = exact_packet(book, mode, profile, e, h, positions)
            restored_eval = save_bytes(path / f"{mode}.bin", stream[te])
            replay = np.vstack((stream[tr], restored_eval))
            decoded, loc = rec.restore(replay, profile, placements)
            if mode == "base_only":
                _, ei, hi, _, fields = packet.inspect_packet(replay, profile)
                if np.any(fields):
                    raise ValueError("the no-refinement control sent a nonzero detail word")
                np.testing.assert_array_equal(decoded[0], rec.physical(*rec.decode_base(ei, hi))[0])
            view = receiver_designs(*decoded, gain)
            utility.readout_family(meta, mode, seed, view, fits[mode], cfg, estimate, search, ridge_state)
            evaluate_rows = clip_rows(te)
            errors.append(score_distortion(decoded[0][te], decoded[1][evaluate_rows], e[te], h[evaluate_rows],
                                           book, dmeta, mode, seed, loc[te]))
            if mode == "adaptive":
                allocation_table.append(dmeta[task.EVENT_COLUMNS].assign(
                    seed=seed, **{f"refinement_{j}": loc[te, j] for j in range(4)},
                ))
        source = raw_designs(raw, h)
        utility.readout_family(meta, "raw", seed, source, [(a, b, source) for a, b in task.ridge.folds_for(
            meta, cfg["training"]["folds"])], cfg, estimate, search, ridge_state)
        pd.concat(estimate, ignore_index=True).to_csv(path / "predictions.csv.gz", index=False)
        pd.DataFrame(search).to_csv(path / "selection.csv", index=False)
        pd.concat(errors).to_csv(path / "distortion.csv", index=False)
        pd.concat(allocation_table).to_csv(path / "allocation.csv", index=False)
        save_npz_atomic(path / "readouts.npz", **ridge_state)
        files = [f"{m}.bin" for m in POLICY] + [
            "receiver.npz", "readouts.npz", "distortion.csv", "allocation.csv", "predictions.csv.gz", "selection.csv"
        ]
        write_json(done, dict(
            lineage=lineage, task=name, seed=seed, profiles=profile, people=dmeta.subject.nunique(), packets=len(dmeta),
            bytes_per_packet=packet.PACKET_BYTES, row_id_order=dmeta.id.tolist(), elapsed_s=time.monotonic() - start,
            fixed_placements={k: v.tolist() for k, v in positions.items()}, train_folds=identities,
            zero_word=0, files={k: file_sha256(path / k) for k in files},
        ))
        print(f"{name}/{seed} serialized {len(dmeta)} development events × {len(POLICY)} arms in "
              f"{time.monotonic()-start:.1f}s", flush=True)
        return path


def evaluate_tables(distortion, predictions, allocation_rows, cfg):
    physical = [k for k in distortion if k.endswith(("_nmse", "_db", "HbO", "HbR", "_fields"))]
    dist = distortion.groupby(["task", "dataset", "subject", "mode", "seed"], as_index=False)[
        ["total_distortion", *physical]
    ].mean()
    people = task.people_scores(predictions).drop(columns=["nll"])
    flat = people.loc[people.view.eq("full"), ["task", "dataset", "subject", "arm", "seed", "ba", "f1"]]
    flat = flat.rename(columns={"arm": "mode"})
    paired = dist.merge(flat, on=["task", "dataset", "subject", "mode", "seed"], validate="one_to_one")
    compare = []
    generator = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
    for name, frame in paired.groupby("task"):
        data = frame.groupby(["subject", "mode"])[
            ["ba", "f1", "total_distortion", "eeg_attribute_nmse", "hb_wave_nmse_HbO", "hb_wave_nmse_HbR"]
        ].mean()
        trial = data.xs("adaptive", level="mode")
        for mode in (*STATIC, "base_only"):
            ref = data.xs(mode, level="mode")
            if not trial.index.equals(ref.index):
                raise ValueError("unpaired development support in rate allocation")
            draw = generator.integers(len(trial), size=(cfg["evaluation"]["bootstrap_draws"], len(trial)))
            for metric in trial.columns:
                diff = (trial[metric] - ref[metric]).to_numpy()
                low, high = np.quantile(diff[draw].mean(1), [.025, .975])
                compare.append(dict(task=name, candidate="adaptive", reference=mode, metric=metric,
                                    delta=diff.mean(), low=low, high=high, people=len(ref),
                                    better=int((diff > 0).sum() if metric in ("ba", "f1") else (diff < 0).sum())))
    frequencies = []
    chosen = [f"refinement_{i}" for i in range(4)]
    for (name, person, seed), g in allocation_rows.groupby(["task", "subject", "seed"]):
        count = np.bincount(g[chosen].to_numpy().reshape(-1), minlength=10)
        for j, amount in enumerate(count):
            frequencies.append(dict(task=name, subject=person, seed=seed, modality="EEG" if j < 5 else "Hb",
                                    phase=j % 5, fields=int(amount), selected_fraction=amount / len(g)))
    return paired, people, pd.DataFrame(compare), pd.DataFrame(frequencies)


def render(subject):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.7), layout="constrained")
    symbols = dict(adaptive="o", static_precise="^", static_padded="s", shared_precise="D", base_only="x")
    cols = ["eeg_attribute_nmse", "hb_wave_nmse_HbO", "hb_wave_nmse_HbR", "total_distortion", "ba"]
    for i, (name, group) in enumerate(subject.groupby("task")):
        data = group.groupby(["subject", "mode"])[cols].mean().groupby("mode").mean()
        display = "Mental arithmetic" if name == "mental_arithmetic" else "Word generation"
        for mode, row in data.iterrows():
            axes[i, 0].scatter(row.eeg_attribute_nmse, (row.hb_wave_nmse_HbO + row.hb_wave_nmse_HbR) / 2,
                               label=mode.replace("_", " "), marker=symbols[mode], s=55)
            axes[i, 1].scatter(row.total_distortion, row.ba * 100, marker=symbols[mode], s=55)
        axes[i, 0].set_title(f"{display} · signal retention")
        axes[i, 1].set_title(f"{display} · task utility")
        axes[i, 0].set_xlabel("EEG attribute NMSE")
        axes[i, 0].set_ylabel("Hb waveform NMSE (color mean)")
        axes[i, 1].set_xlabel("Mean of both instrument NMSEs")
        axes[i, 1].set_ylabel("Balanced accuracy (%)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Offline reconstruction from verified 64-byte packets")
    fig.savefig(OUTPUT / "rate_allocation_tradeoff.png", dpi=220)
    plt.close(fig)


def run(workers):
    cfg = config()
    with owner_lock(OUTPUT), threadpool_limits(limits=1):
        torch.set_num_threads(1)
        stamp, tr, ev, descriptors, gain, anchor, _ = utility.load_sources()
        lineage = dict(panel=stamp, config=file_sha256(CONFIG), packet=file_sha256(packet.__file__),
                       source=file_sha256(Path(__file__)))
        write_json(OUTPUT / "resolved.json", dict(config=cfg, lineage=lineage))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(fit_one, name, seed, tr[name], ev[name], descriptors[name], gain[name],
                                anchor[name, seed]["whole_residual"], cfg, lineage)
                    for name, seed in product(shape.DATASETS, SEEDS)]
            paths = [x.result() for x in jobs]
        def collect(name):
            return pd.concat([pd.read_csv(p / name, dtype={"subject": str}) for p in paths])
        paired, people, comparisons, allocations = evaluate_tables(
            collect("distortion.csv"), collect("predictions.csv.gz"), collect("allocation.csv"), cfg,
        )
        paired.to_csv(OUTPUT / "people.csv", index=False)
        people.to_csv(OUTPUT / "people_task.csv", index=False)
        comparisons.to_csv(OUTPUT / "contrasts.csv", index=False)
        allocations.to_csv(OUTPUT / "allocation.csv", index=False)
        render(paired)
        task_mean = people.groupby(["task", "arm", "view", "subject"])[["ba", "f1"]].mean().groupby(
            ["task", "arm", "view"]).mean().reset_index()
        fields = ["total_distortion", "eeg_attribute_nmse", "eeg_spectral_rmse_db",
                  "hb_wave_nmse_HbO", "hb_wave_nmse_HbR", "hb_native_rmse_HbO", "hb_native_rmse_HbR"]
        signal_mean = paired.groupby(["task", "mode", "subject"])[fields].mean().groupby(
            ["task", "mode"]).mean().reset_index()
        task_mean.to_csv(OUTPUT / "mean_task.csv", index=False)
        signal_mean.to_csv(OUTPUT / "mean_distortion.csv", index=False)
        receipts = [json.loads((p / "done.json").read_text()) for p in paths]
        write_json(OUTPUT / "summary.json", dict(
            status="completed", experiment=cfg["experiment_id"], lineage=lineage, scope=cfg["scope"],
            packet=cfg["packet"], payload_bps=512 / 30,
            units=shape.UNITS, task=task_mean.to_dict("records"), signal=signal_mean.to_dict("records"),
            contrasts=comparisons.to_dict("records"),
            completion=[{k: r[k] for k in ["task", "seed", "packets", "people", "elapsed_s", "fixed_placements"]}
                        for r in receipts],
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.command == "check":
        config()
        print("validated offline public 64-byte allocation")
    elif not 1 <= args.workers <= 3:
        parser.error("expected one to three independent CPU jobs")
    else:
        run(args.workers)


if __name__ == "__main__":
    main()
