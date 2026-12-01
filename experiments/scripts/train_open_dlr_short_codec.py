"""Fit and replay fixed-width short-reference and independent optical codecs."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import yaml

from run_dual_component_tokenizer import owner_lock
from src.data import load_dlr_record
from src.data.dlr_native import OUTPUT as SOURCE_OUTPUT, contract as source_contract
from src.data.homer2_preprocessing import modified_beer_lambert
from src.foundation import hb_short_codec as codec
from src.foundation.hb_budget_codec import BudgetHBCodec, temporal_basis
from src.foundation.hb_trajectory_codec import COLORS, LOCAL_SAMPLES, SAMPLES
from src.utils.io import file_sha256, save_npz_atomic


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_dlr_short_codec_v1.yaml"
OUTPUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/dlr_short_codec"
SOURCE = SOURCE_OUTPUT / "source_manifest.json"
COHORT = ("01", "04", "06", "08", "11", "14", "16", "17", "18")
COLORS_NAMES = ("HbO", "HbR")


def configuration(path):
    cfg = yaml.safe_load(path.read_text())
    study = cfg["scope"]
    if (cfg["experiment_id"] != "TK-OPEN-DLR-SHORT-CODEC-v1" or (ROOT / cfg["output"]) != OUTPUT
            or cfg["source_contract"] != "open_dlr_source_v5.yaml"
            or study["split"] != "train" or tuple(study["expected_records"]) != COHORT
            or study["planned_code2_events"] != 791 or study["dimensions"] != {
                "short_paths": codec.SHORT_PATHS, "long_paths": codec.LONG_PATHS, "colors": list(COLORS_NAMES),
            } or cfg["measurement"]["reference_seconds"] != [-6, 0]
            or cfg["measurement"]["target_seconds"] != [0, 6]
            or cfg["measurement"]["grid_hz"] != 10 or cfg["measurement"]["samples"] != SAMPLES
            or cfg["model"]["packet_bytes"] != codec.PACKET_BYTES or cfg["model"]["mode_bits"] != 4
            or cfg["model"]["path_bits"] != codec.FIELD_WIDTHS.tolist()
            or tuple(cfg["model"]["modes"]) != codec.MODES or cfg["training"]["folds"] != 3
            or len(set(cfg["training"]["paired_seeds"])) != 2
            or cfg["model"]["decoder_parameters_per_book"] != 640):
        raise ValueError("fixed source, support and codec study contract changed")
    return cfg


def save_json(path, payload):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def geometry(record):
    table = {(pair["source"], pair["detector"]): pair for pair in record.pairs}
    short = sorted(key for key, pair in table.items() if 5 <= pair["distance_mm"] <= 15)
    long = sorted(key for key, pair in table.items() if 20 <= pair["distance_mm"] <= 45)
    if len(short) != codec.SHORT_PATHS or len(long) != codec.LONG_PATHS or len(table) != len(record.pairs):
        raise ValueError("source geometry does not match the 25-path packet")
    sources = [key[0] for key in short]
    if len(set(sources)) != codec.SHORT_PATHS or not set(k[0] for k in long) <= set(sources):
        raise ValueError("expected one measured short path per source")
    order = short + long
    native = list(table)
    transforms = []
    for key in order:
        _, calibration = modified_beer_lambert(np.zeros((4, 1, COLORS)), wavelengths_nm=record.wavelengths_nm,
                                               source_detector_distance_cm=table[key]["distance_mm"] / 10,
                                               partial_pathlength_factor=6)
        transforms.append(calibration["transform"])
    return (np.array([native.index(k) for k in order]), np.asarray([sources.index(k[0]) for k in long]),
            np.asarray(transforms), order, [table[k]["distance_mm"] for k in order])


def make_clip(time, values, good, anchor, block, transforms, max_od):
    """Build one relative-Hb target with no samples outside its own intervals."""
    sample_count = values.shape[1]
    if not block[0] <= anchor - 6 or not anchor + 6 <= block[1]:
        return None, "outside_native_block", 0
    left, start, stop = np.searchsorted(time, anchor + np.array([-6, 0, 6]))
    if (start - left < 58 or stop - start < 58 or time[0] > anchor - 6
            or time[-1] < anchor + 6 or start >= len(time)
            or np.max(np.diff(time[left:stop])) > .15):
        return None, "incomplete_native_optical_grid", 0
    pre, active = values[left:start], values[start:stop]
    pre_good, active_good = good[left:start], good[start:stop]
    paths = pre_good.all((0, 2)) & active_good.all((0, 2))
    safe_pre, safe_active = np.where(pre_good, pre, 1), np.where(active_good, active, 1)
    density = np.log(np.median(safe_pre, axis=0)) - np.log(safe_active)
    paths &= (np.abs(density) <= max_od).all((0, 2))
    if not paths.all():
        return None, "common_optical_quality", int(paths.sum())
    target = (np.linspace(0, 6, SAMPLES, endpoint=False) + .05) + anchor
    interpolated = np.stack([np.interp(target, time[start:stop], field) for field in density.reshape(len(density), -1).T],
                            axis=1).reshape(SAMPLES, sample_count, COLORS)
    relative_hb = np.einsum("spw,pcw->psc", interpolated, transforms).astype(np.float32)
    return relative_hb, "complete", int(paths.sum())


def prepare(identity, settings, manifest):
    found = [key for key, row in manifest["records"].items() if row["status"] == "completed"]
    if sorted(found) != list(COHORT) or manifest["status"] != "completed":
        raise ValueError("terminal guarded DLR cohort changed")
    trajectories, support = [], []
    panel = None
    for subject in COHORT:
        record = load_dlr_record(ROOT, subject, split="train")
        order, short_map, transforms, names, distances = geometry(record)
        template = (short_map.tolist(), names, distances)
        if panel and panel != template:
            raise ValueError("geometry identity changes across public participants")
        panel = template
        block_index = {row["block"]: (row["optical_start_s"], row["optical_end_s"]) for row in record.blocks}
        optical, good = record.optical_intensity[:, order], record.optical_valid[:, order]
        for event in record.events:
            clip, status, paths = make_clip(record.optical_time_s, optical, good, event["optical_onset_s"],
                                            block_index[event["block"]], transforms, settings["maximum_abs_od"])
            support.append(dict(subject=subject, block=event["block"], event=event["event"],
                                status=status, valid_paths=paths, packet_row=len(trajectories) if clip is not None else -1))
            if clip is not None:
                trajectories.append(clip)
        print(f"Prepared public optical measurement {subject}", flush=True)
    support = pd.DataFrame(support)
    if len(support) != 791 or len(set(support.loc[support.status.eq("complete"), "subject"])) != len(COHORT):
        raise ValueError("source code-2 census or complete cohort changed")
    support.to_csv(OUTPUT / "support.csv", index=False)
    save_npz_atomic(OUTPUT / "prepared.npz", waves=np.stack(trajectories),
                    source=np.asarray(identity["manifest"]), short_map=np.asarray(panel[0]),
                    names=np.asarray(panel[1]), distance_mm=np.asarray(panel[2]))


def receiver(mode, short, saved, location, scale, short_map, coefficients):
    zero, unit = np.zeros(COLORS, dtype=np.float32), np.ones(COLORS, dtype=np.float32)
    residual = BudgetHBCodec(zero, unit, short.coarse_basis, short.fine_basis, saved[0], saved[1])
    return codec.ShortCodec(mode, short, residual, location, scale, short_map, coefficients)


def fit_fold(args):
    fold, seed, fit, held, waves, subjects, short_map, cfg = args
    partial = OUTPUT / f"fold_{fold}_{seed}.npz"
    if partial.exists():
        with np.load(partial, allow_pickle=False) as old:
            if not np.array_equal(old["fit"], fit) or not np.array_equal(old["held"], held):
                raise ValueError("resumed fitting people differ from the existing artifact")
        return partial
    short, long = waves[:, :codec.SHORT_PATHS], waves[:, codec.SHORT_PATHS:]
    _, indices, count = np.unique(subjects[fit], return_inverse=True, return_counts=True)
    weights = 1 / count[indices]
    short_loc, short_scale = codec.moments(short[fit], weights)
    long_loc, long_scale = codec.moments(long[fit], weights)
    iterations = cfg["training"]["max_iterations"]
    short_book, short_log = codec.fit_trajectory(short[fit], weights, short_loc, short_scale, seed, iterations)
    decoded_short = codec.decode_trajectory(codec.encode_trajectory(short[fit], short_book), short_book)
    decoded_short_z = (decoded_short - short_loc) / short_scale
    train_long_z = (long[fit] - long_loc) / long_scale
    payload = dict(fit=fit, held=held, short_location=short_loc, short_scale=short_scale,
                   long_location=long_loc, long_scale=long_scale, short_coarse=short_book.coarse,
                   short_fine=short_book.fine)
    audits = {"short_book": short_log}
    for mode in codec.MODES:
        coefficients = codec.fit_map(decoded_short_z, train_long_z, weights, short_map, mode, cfg["training"]["ridge"])
        expected = codec.short_prediction(decoded_short_z, coefficients, short_map, mode, None)
        residual_book, log = codec.fit_trajectory(train_long_z - expected, weights, np.zeros(COLORS, np.float32),
                                                   np.ones(COLORS, np.float32), seed + 7, iterations)
        model = codec.ShortCodec(mode, short_book, residual_book, long_loc, long_scale, short_map, coefficients)
        packets = model.encode(short[held], long[held])
        payload.update({f"{mode}_coarse": residual_book.coarse, f"{mode}_fine": residual_book.fine,
                        f"{mode}_coefficients": coefficients, f"{mode}_packets": packets})
        audits[mode] = log
    save_npz_atomic(partial, **payload, audit=np.asarray(json.dumps(audits)))
    print(f"Fit fold {fold} seed {seed}: {len(fit)} clips, {len(held)} held clips", flush=True)
    return partial


def serialize_packets(paths):
    """Write actual fixed-size packet bytes with a local offset ledger."""
    output = OUTPUT / "packets.bin"
    pending = output.with_suffix(".partial")
    ledger = {}
    with pending.open("wb") as stream:
        for path in paths:
            with np.load(path, allow_pickle=False) as fit:
                for mode in codec.MODES:
                    packet = fit[f"{mode}_packets"]
                    codec.unpack(packet)
                    offset = stream.tell()
                    count = stream.write(packet.tobytes())
                    if count != len(packet) * codec.PACKET_BYTES:
                        raise ValueError("fixed-size packet write failed")
                    ledger[path.stem + "_" + mode] = (offset, count)
    pending.replace(output)
    return output, ledger


def score(waves, features, support, paths, cfg):
    methods = (*codec.MODES, "same_source_no_term", "same_source_wrong_term")
    measured = waves[:, codec.SHORT_PATHS:]
    results = []
    penalties = np.full(len(waves), np.nan)
    predictions = {mode: np.empty_like(measured) for mode in ("independent", "same_source")}
    terms = np.empty_like(measured)
    subjects = support.subject.to_numpy()
    short_map = features["short_map"]
    bitstream, packets = serialize_packets(paths)
    for path in paths:
        with np.load(path, allow_pickle=False) as fit:
            fold, seed = map(int, path.stem.split("_")[1:])
            held = fit["held"]
            source = BudgetHBCodec(fit["short_location"], fit["short_scale"], temporal_basis(SAMPLES, 4),
                                   temporal_basis(LOCAL_SAMPLES, 16), fit["short_coarse"], fit["short_fine"])
            scale, location = fit["long_scale"], fit["long_location"]
            native_short = waves[held, :codec.SHORT_PATHS][:, short_map]
            y = measured[held]
            fitted = {}
            short_replay = None
            for mode in codec.MODES:
                model = receiver(mode, source, (fit[f"{mode}_coarse"], fit[f"{mode}_fine"]),
                                 location, scale, short_map, fit[f"{mode}_coefficients"])
                offset, count = packets[path.stem + "_" + mode]
                with bitstream.open("rb") as stream:
                    stream.seek(offset)
                    packet = np.frombuffer(stream.read(count), dtype=np.uint8).reshape(-1, codec.PACKET_BYTES)
                if not np.array_equal(model.encode(waves[held, :codec.SHORT_PATHS], y), packet):
                    raise ValueError("stored packet does not match the independent bitstream replay")
                full, rebuilt_short, expected, reconstructed_error = model.decode(packet)
                expected_short = codec.decode_trajectory(codec.encode_trajectory(waves[held, :codec.SHORT_PATHS], source), source)
                if not np.array_equal(expected_short, rebuilt_short):
                    raise ValueError("short measurement packets do not replay identically")
                if short_replay is not None and not np.array_equal(rebuilt_short, short_replay):
                    raise ValueError("different short measurements across arms")
                short_replay = rebuilt_short
                fitted[mode] = (full, expected, reconstructed_error)
                if mode == "same_source":
                    for label, intervention in (("same_source_no_term", "zero"), ("same_source_wrong_term", "wrong")):
                        out, _, expected, residual = model.decode(packet, intervention=intervention)
                        fitted[label] = out, expected, residual
            y_centered = y - y.mean(2, keepdims=True)
            short_centered = native_short - native_short.mean(2, keepdims=True)
            for mode in methods:
                reconstructed, term, residual = fitted[mode]
                if seed == cfg["training"]["paired_seeds"][0]:
                    if mode in predictions:
                        predictions[mode][held] = reconstructed
                    if mode == "same_source":
                        terms[held] = term
                error = (y - reconstructed) / scale
                centered_error = error - error.mean(2, keepdims=True)
                step = np.mean(error[:, :, -10:], axis=2) - np.mean(error[:, :, :10], axis=2)
                if mode == "independent" and seed == cfg["training"]["paired_seeds"][0]:
                    penalties[held] = np.square(error).mean((1, 2, 3))
                remaining = y_centered - term + term.mean(2, keepdims=True)
                for subject in np.unique(subjects[held]):
                    pos = subjects[held] == subject
                    true_n, shot = y_centered[pos], short_centered[pos]
                    left, right = np.square(true_n).sum((0, 2)), np.square(shot).sum((0, 2))
                    rest = np.square(remaining[pos]).sum((0, 2))
                    raw_corr = (true_n * shot).sum((0, 2)) / np.sqrt(np.maximum(left * right, 1e-30))
                    rest_corr = (remaining[pos] * shot).sum((0, 2)) / np.sqrt(np.maximum(rest * right, 1e-30))
                    values = (np.square(error[pos]).mean((0, 2)), np.square(centered_error[pos]).mean((0, 2)),
                              np.square(step[pos]).mean(0), np.square((y - reconstructed)[pos]).mean((0, 2)),
                              1 - rest / np.maximum(left, 1e-30), raw_corr, rest_corr,
                              np.sqrt(np.square(term[pos] / scale).mean((0, 2))),
                              np.sqrt(np.square(residual[pos] / scale).mean((0, 2))))
                    for j, (src, det) in enumerate(features["names"][codec.SHORT_PATHS:]):
                        for k, color in enumerate(COLORS_NAMES):
                            results.append(dict(subject=subject, mode=mode, fold=fold, seed=seed, color=color,
                                                pair=f"S{src}-D{det}", events=int(pos.sum()),
                                                **dict(zip(("nmse","centered_nmse","end_minus_start_nmse",
                                                            "relative_mse","relative_centered_variation_explained",
                                                            "raw_short_r","residual_short_r",
                                                            "normalized_short_term_rms","normalized_residual_rms"),
                                                           (float(x[j, k]) for x in values), strict=True))))
    if not np.isfinite(penalties).all():
        raise ValueError("held analysis did not cover all eligible packet rows")
    return pd.DataFrame(results), predictions, terms, penalties, packets


def summarize(frame, settings):
    public = ["nmse", "centered_nmse", "end_minus_start_nmse", "relative_mse",
              "relative_centered_variation_explained", "raw_short_r", "residual_short_r",
              "normalized_short_term_rms", "normalized_residual_rms"]
    person = frame.groupby(["subject", "mode"], as_index=False)[public].mean()
    contrasts = []
    rng = np.random.default_rng(settings["bootstrap_seed"])
    views = [("two_color", person)] + [
        (color, frame.loc[frame.color.eq(color)].groupby(["subject", "mode"], as_index=False)[public].mean())
        for color in COLORS_NAMES
    ]
    formulations = [(mode, "same_source") for mode in codec.MODES if mode != "same_source"] + [
        ("same_source_no_term", "same_source"), ("same_source_wrong_term", "same_source") ]
    for color, sub in views:
        for metric in public[:3]:
            wide = sub.pivot(index="subject", columns="mode", values=metric)
            for reference, candidate in formulations:
                effect = wide[reference] - wide[candidate]
                random = rng.integers(0, len(effect), size=(settings["bootstrap_draws"], len(effect)))
                lo, hi = np.percentile(np.asarray(effect)[random].mean(1), [2.5, 97.5])
                contrasts.append(dict(color=color, metric=metric, reference=reference, candidate=candidate,
                                      mean_gain=float(effect.mean()), low=float(lo), high=float(hi),
                                      people=int(len(effect)), people_improved=int((effect > 0).sum()),
                                      supports_positive=bool(lo > 0 and effect.mean() >= settings["minimum_mean_nmse_gain"]
                                                             and (effect > 0).mean() >= settings["positive_min_fraction"])))
    return person, pd.DataFrame(contrasts)


def plot(waves, features, support, person, predicted, terms, penalties):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    modes = {"independent": "Independent", "temporal_template": "Temporal template",
             "same_source": "Same-source", "wrong_source": "Wrong source", "global_short": "Global short"}
    for metric, ax in zip(("nmse", "centered_nmse"), axes, strict=True):
        pivot = person.pivot(index="subject", columns="mode", values=metric)
        for index, mode in enumerate(modes):
            ax.scatter([index]*len(pivot), pivot.independent - pivot[mode], s=20)
        ax.axhline(0, linewidth=1, color="0.3")
        ax.set_xticks(range(len(modes)), list(modes.values()), rotation=23, ha="right")
        ax.set_ylabel("Independent minus candidate NMSE")
        ax.set_title("Full referenced trajectory" if metric == "nmse" else "Within-clip centered trajectory")
    figure.savefig(OUTPUT / "people.png", dpi=240)
    plt.close(figure)
    rng = np.random.default_rng(1201)
    hardest = int(np.argmax(penalties))
    random = int(rng.choice(np.setdiff1d(np.arange(len(waves)), [0, hardest])))
    cases = pd.DataFrame([dict(selection=kind, row=i, **support.iloc[i][["subject", "block", "event"]].to_dict())
                          for kind, i in zip(("first", "random", "largest independent error"), (0, random, hardest), strict=True)])
    cases.to_csv(OUTPUT / "cases.csv", index=False)
    figure, axes = plt.subplots(2, 3, figsize=(11, 5.5), constrained_layout=True, sharey="row")
    key = tuple(features["names"][codec.SHORT_PATHS])
    x = np.arange(SAMPLES) / 10 + .05
    for col, case in cases.iterrows():
        i = int(case.row)
        for k, color in enumerate(COLORS_NAMES):
            ax = axes[k, col]
            ax.plot(x, waves[i, codec.SHORT_PATHS, :, k], color="black", lw=1, label="Measured long")
            ax.plot(x, predicted["independent"][i, 0, :, k], color="#4269a3", label="Independent")
            ax.plot(x, predicted["same_source"][i, 0, :, k], color="#a04025", label="Same-source")
            ax.plot(x, terms[i, 0, :, k], color="#287267", ls="--", label="Short-predicted term")
            ax.set_ylabel(f"{color}, relative units")
            ax.set_xlabel("Seconds from native code-2 pulse")
            if k == 0:
                ax.set_title(case.selection)
    axes[0, 0].legend(fontsize=7)
    figure.suptitle(f"Fixed hardware path S{key[0]}–D{key[1]} · held-person packets")
    figure.savefig(OUTPUT / "waveform_cases.png", dpi=240)
    plt.close(figure)


def run(path):
    cfg = configuration(path)
    source_contract()
    manifest = json.loads(SOURCE.read_text())
    identity = dict(manifest=file_sha256(SOURCE), declared_contract=file_sha256(path),
                    runner=file_sha256(__file__), codec=file_sha256(codec.__file__))
    started = time.monotonic()
    with owner_lock(OUTPUT):
        receipt = OUTPUT / "resolved.json"
        if receipt.exists() and json.loads(receipt.read_text())["identity"] != identity:
            raise ValueError("fit identity changed; retain prior artifacts and start a new version")
        save_json(receipt, dict(identity=identity, contract=cfg))
        if (OUTPUT / "summary.json").exists():
            return
        if not (OUTPUT / "prepared.npz").exists():
            prepare(identity, cfg["measurement"], manifest)
        with np.load(OUTPUT / "prepared.npz", allow_pickle=False) as loaded:
            features = dict(loaded)
        if features["source"].item() != identity["manifest"]:
            raise ValueError("prepared data does not match the source receipt")
        support = pd.read_csv(OUTPUT / "support.csv", dtype={"subject": str})
        scored = support.loc[support.packet_row.ge(0)].reset_index(drop=True)
        waves = features["waves"]
        if not np.array_equal(scored.packet_row, np.arange(len(waves))):
            raise ValueError("waveform support table does not match packet rows")
        people = scored.subject.to_numpy()
        folded = list(GroupKFold(n_splits=cfg["training"]["folds"]).split(waves, groups=people))
        for fit, held in folded:
            if set(people[fit]) & set(people[held]):
                raise ValueError("held participants overlap training")
        jobs = [(i, seed, fit, held, waves, people, features["short_map"], cfg)
                for (i, (fit, held)), seed in product(enumerate(folded), cfg["training"]["paired_seeds"])]
        with threadpool_limits(1), ThreadPoolExecutor(max_workers=cfg["training"]["workers"]) as worker:
            paths = list(worker.map(fit_fold, jobs))
        scores, predictions, terms, penalties, packets = score(waves, features, scored, paths, cfg)
        save_json(OUTPUT / "packet_offsets.json", packets)
        person, contrast = summarize(scores, cfg["evaluation"])
        scores.to_csv(OUTPUT / "person_path_scores.csv", index=False)
        person.to_csv(OUTPUT / "people.csv", index=False)
        contrast.to_csv(OUTPUT / "contrasts.csv", index=False)
        plot(waves, features, scored, person, predictions, terms, penalties)
        primary = contrast.query("color == 'two_color' and metric == 'nmse'")
        stronger = (person.loc[~person["mode"].str.startswith("same_source")].groupby("mode").nmse.mean().idxmin())
        main_cmp = primary.loc[primary.reference == stronger].iloc[0]
        save_json(OUTPUT / "summary.json", dict(
            status="completed", identity=identity, planned_events=len(support), common_events=len(scored),
            excluded_by_reason=support.loc[support.packet_row.lt(0), "status"].value_counts().to_dict(),
            subjects=len(COHORT), packet_bytes=codec.PACKET_BYTES, packet_bound_bits_per_second=8*codec.PACKET_BYTES/6,
            paths=dict(long=[list(map(int, v)) for v in features["names"][codec.SHORT_PATHS:]],
                       short=[list(map(int, v)) for v in features["names"][:codec.SHORT_PATHS]],
                       native_distance_mm=features["distance_mm"].tolist()),
            trained_coefficients=dict(short_book=640, all_long_books_in_one_model=640,
                                      per_path_predictor=6, per_path_independent_zero=0),
            primary=primary.to_dict("records"), strongest_nonlocal=main_cmp.to_dict(),
            averages=person.groupby("mode").mean(numeric_only=True).to_dict("index"),
            paths_encoded_per_packet=25,
            tested_packets=sum(count // codec.PACKET_BYTES for _, count in packets.values()),
            a_coded_stream_sha256=file_sha256(OUTPUT / "packets.bin"),
            encoded_throughput_excludes="preinstalled codebooks and scales, transport framing and native acquisition",
            earned_local_claim=bool(primary.loc[primary.reference.isin(["independent", "temporal_template",
                                                                         "wrong_source", "global_short"]),
                                                  "supports_positive"].all()),
            elapsed_s=time.monotonic()-started, affinity=sorted(os.sched_getaffinity(0))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    run(parser.parse_args().config)
