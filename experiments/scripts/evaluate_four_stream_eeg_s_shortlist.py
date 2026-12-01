"""Freeze and screen a visible-EEG nearest-neighbor reassignment under public group folds."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
import yaml

from run_dual_component_tokenizer import owner_lock
from score_single_vq_spectral_location import supported_ids
from train_four_stream_eeg_hard_attributes import ROOT, TASKS, anchors, batches, fixed
from src.analysis.dual_component_tokenizer import base_training_metrics
from src.foundation.eeg_s_shortlist import BandCalibration, Shortlist, apply_shortlist, eeg_shortlist
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_eeg_s_shortlist_v4.yaml"
CALIBRATION_SEEDS = (1201, 1217)
COMPONENTS = "XSO"


def load_config(path):
    cfg = yaml.safe_load(path.read_text())
    choice = cfg["selection"]
    out = (ROOT / cfg["output"]).resolve()
    new = ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v2"
    if (cfg["scope"] != fixed.CFG["scope"] or tuple(cfg["tasks"]) != TASKS or cfg["parent_seed"] != 17
            or cfg["interface"] != dict(sites=4, slots=15, seconds_per_slot=2, eeg_samples=400, hb_samples=40)
            or not out.is_relative_to(new) or len(out.relative_to(new).parts) != 1
            or choice["shortlist"] != 8 or choice["weights"] != [0., .15, .4, .8]
            or tuple(choice["fold_seeds"]) != CALIBRATION_SEEDS or choice["folds"] != 3
            or choice["bands_hz"] != [[1, 4], [4, 8], [8, 13], [13, 30], [30, 45]]
            or choice["ridge"] <= 0 or not 0 < choice["positive_people_fraction"] <= 1):
        raise ValueError("declared public four-stream shortlist contract changed")
    return cfg, out


def source_identity(path):
    return dict(panel=fixed.panel_identity(), config=file_sha256(path), source={
        Path(__file__).name: file_sha256(Path(__file__)),
        "eeg_s_shortlist.py": file_sha256(ROOT / "src/foundation/eeg_s_shortlist.py"),
    })


def encodings(net, wave, scale, selection, batch):
    collected = []
    for lo in range(0, len(wave), batch):
        x = wave[lo:lo+batch]
        hide = torch.zeros(x.shape[:-1], dtype=torch.bool)
        collected.append(eeg_shortlist(net, x, hide, scale[lo:lo+batch], selection["bands_hz"],
                                        selection["shortlist"]))
    return Shortlist(*(torch.cat(values) for values in zip(*collected, strict=True)))


def local_view(x, keep):
    return Shortlist(*(v[keep] for v in x))


def code_rows(books, ids):
    return torch.cat([book[ids[:, i]] for i, book in enumerate(books)], dim=-1)


def fit_head(books, ids, spectrums, fit, ridge, distance):
    y = spectrums[fit].flatten(0, 1).double()
    z = code_rows(books, ids[fit]).flatten(0, 1).double()
    mean, sd = y.mean(0), y.std(0, correction=0).clamp_min(1e-6)
    z_mean = z.mean(0)
    z -= z_mean
    y = (y - mean) / sd
    cross = z.T @ z / len(z)
    scale = cross.diag().mean().clamp_min(1e-12)
    cross.diagonal().add_(ridge * scale)
    weights = torch.linalg.solve(cross, z.T @ y / len(z))
    return BandCalibration(weights.float(), (-z_mean @ weights).float(), mean.float(),
                           sd.float(), torch.as_tensor(distance).float())


def decoded_metrics(net, part, ids, test, batch):
    attributes = []
    for lo in range(0, len(test), batch):
        ix = test[lo:lo+batch]
        wave = {k: v[ix].numpy() for k, v in part["wave"].items()}
        wave.update(o=wave["x"]-wave["s"], mask=np.ones_like(wave["x"], dtype=bool))
        reconstruct = net.decode_ids({"S": ids[ix, 0], "O": ids[ix, 1]})
        parts = {k: reconstruct[k].numpy() for k in ("sum", "S", "O")}
        out = base_training_metrics(parts, wave, 1)
        s, o = [part["wave"]["s"][ix].numpy(), wave["o"]]
        sd, od = parts["S"], parts["O"]
        scale = part["scale"][ix].numpy()
        values = dict(
            **{f"{key}_{branch}": out[key][:, i, 0] for i, branch in enumerate(COMPONENTS)
               for key in ("correlation", "nmse")},
            teacher_cross=(2*s*o).mean((1,2))*scale**2, decoded_cross=(2*sd*od).mean((1,2))*scale**2,
        )
        attributes.append(pd.DataFrame(values))
    return pd.concat(attributes, ignore_index=True)


def evaluate_fold(net, books, part, shortlist, fit, held, scales, choice, cfg, sizes):
    distance = shortlist.excess[fit].amax(-1).median().clamp_min(1e-5)
    cal = fit_head(books, shortlist.nearest, shortlist.waveform_bands, fit, choice["ridge"], distance)
    baseline = shortlist.nearest
    rows = []
    subject = np.repeat(part["events"].subject.to_numpy(), 4)
    row_index = np.repeat(part["events"].index.to_numpy(), 4)
    sites = np.tile(fixed.expanded.CFG["sites"][part["events"].task.iloc[0]][0].copy(), len(row_index)//4)
    group = pd.factorize(subject, sort=True)[0]
    for weight in choice["weights"]:
        ids = apply_shortlist(books, shortlist, [cal], weight)
        if not torch.equal(ids[:, 1], baseline[:, 1]):
            raise ValueError("O assignment changed")
        fitted = fit_head(books, ids, shortlist.waveform_bands, fit, choice["ridge"], distance)
        y = shortlist.waveform_bands[held]
        prediction = (code_rows(books, ids[held]) @ fitted.weights + fitted.bias)*fitted.sd + fitted.mean
        error = prediction - y
        normalized = (error/fitted.sd).square().mean(dim=1).numpy()
        physical = decoded_metrics(net, part, ids, held, cfg["resources"]["site_batch"])
        physical["row"] = row_index[held]
        physical["subject"] = subject[held]
        physical["site"] = sites[held]
        for j, band in enumerate(("delta", "theta", "alpha", "beta", "gamma")):
            physical[f"{band}_nmse"] = normalized[:, j]
            physical[f"{band}_bias_db"] = error[..., j].mean(dim=1).numpy()
        physical["alpha_rms_db"] = error[..., 2].square().mean(dim=1).sqrt().numpy()
        physical["weight"] = weight
        physical["changed_s_fraction"] = (ids[held, 0] != baseline[held, 0]).float().mean(1).numpy()
        for b, size in enumerate(sizes):
            supported = supported_ids(ids[fit, b].ravel().numpy(), np.repeat(group[fit], 15), size,
                                      cfg["guardrails"]["support"])
            physical[f"coverage_{'SO'[b]}"] = supported[ids[held, b].numpy()].mean(axis=-1)
        rows.append(physical)
    return cal, pd.concat(rows, ignore_index=True)


def guard(candidate, reference, limits):
    components = [f"nmse_{k}" for k in COMPONENTS]
    correlations = [f"correlation_{k}" for k in COMPONENTS]
    base, new = reference[components].mean().to_numpy(), candidate[components].mean().to_numpy()
    increase = new / base - 1
    macro = new.mean() / base.mean() - 1
    corr = (candidate[correlations].mean() - reference[correlations].mean()).to_numpy()
    old = reference[["coverage_S", "coverage_O"]].mean().to_numpy()
    coverage = candidate[["coverage_S", "coverage_O"]].mean().to_numpy() / old
    all_finite = np.isfinite([macro, *increase, *corr, *coverage]).all()
    passed = all_finite and (
        macro <= limits["macro_nmse_relative_increase_max"]
        and max(increase) <= limits["component_nmse_relative_increase_max"]
        and min(corr) >= -limits["component_correlation_drop_max"]
        and min(coverage) >= limits["minimum_train_supported_development_coverage_ratio"]
    )
    return dict(passed=bool(passed), macro_nmse_relative_change=float(macro),
                component_nmse_relative_change=increase.tolist(),
                component_correlation_change=corr.tolist(), coverage_ratio=coverage.tolist())


@torch.inference_mode()
def screen(cfg, path, out, task):
    target = out / "training" / task
    with owner_lock(target):
        timed = time.monotonic()
        if (target / "done.json").is_file():
            saved = json.loads((target / "done.json").read_text())
            if saved["identity"] != source_identity(path):
                raise ValueError("completed shortlist calibration source changed")
            return
        spec = cfg["selection"]
        panel, g0 = anchors(dict(cfg, tasks=[task]), "train")
        part = panel[task]
        net = fixed.load_parent(cfg["parent_seed"]).nets[0]
        books = [net.branches[b]["quantizer"].codebook for b in "SO"]
        size = [len(b) for b in books]
        values = encodings(net, part["wave"]["x"], part["scale"], spec, cfg["resources"]["site_batch"])
        people = np.repeat(part["events"].subject.to_numpy(), 4)
        if not part["events"].split.eq("train").all():
            raise ValueError("OOF shortlist screen requires training anchors only")
        all_results, calibrations, folds = [], {}, []
        for seed in spec["fold_seeds"]:
            group = GroupKFold(spec["folds"], shuffle=True, random_state=seed)
            for i, (fit, held) in enumerate(group.split(people, groups=people)):
                if set(people[fit]) & set(people[held]):
                    raise ValueError("shortlist train vs held subject overlap")
                cal, results = evaluate_fold(net, books, part, values, fit, held, None, spec, cfg, size)
                for field, value in cal._asdict().items():
                    calibrations[f"{seed}_{i}_{field}"] = value.numpy()
                all_results.append(results.assign(seed=seed, fold=i))
                folds.append(dict(seed=seed, fold=i, fit_persons=sorted(set(people[fit])),
                                  held_persons=sorted(set(people[held]))))
                print(f"{task} seed={seed} fold={i} elapsed={time.monotonic()-timed:.1f}s", flush=True)
        rows = pd.concat(all_results, ignore_index=True)
        if not np.isfinite(rows.select_dtypes("number").to_numpy()).all():
            raise ValueError("nonfinite complete shortlist output")
        by_person = rows.drop(columns=["row", "site", "fold"]).groupby(["seed", "weight", "subject"],
                                                                     as_index=False).mean(numeric_only=True)
        contrasts = []
        for seed in spec["fold_seeds"]:
            p = by_person.loc[by_person.seed.eq(seed)].set_index("subject")
            a = p.loc[p.weight.eq(0)]
            for weight in spec["weights"][1:]:
                b = p.loc[p.weight.eq(weight)]
                if not a.index.equals(b.index):
                    raise ValueError("shortlist score denominator drift")
                gain = a.alpha_nmse - b.alpha_nmse
                card = guard(b, a, cfg["guardrails"])
                contrasts.append(dict(seed=seed, weight=weight, people=len(gain), alpha_zero=float(a.alpha_nmse.mean()),
                    alpha_candidate=float(b.alpha_nmse.mean()), alpha_gain=float(gain.mean()),
                    positive_people=int((gain > 0).sum()), positive_fraction=float((gain > 0).mean()),
                    changed_s_fraction=float(b.changed_s_fraction.mean()), wave_and_health=card))
        save_npz_atomic(target / "calibration.npz", **calibrations)
        rows.to_csv(target / "anchor_sites.csv.gz", index=False)
        by_person.to_csv(target / "people.csv", index=False)
        part["events"].to_csv(target / "anchors.csv", index=False)
        write_json(target / "done.json", dict(status="completed", role="train", task=task, g0_plan=g0,
            anchors=len(part["events"]), seconds=time.monotonic()-timed, contrasts=contrasts, folds=folds,
            exclusions=part["excluded"], identity=source_identity(path)))


def summarize(cfg, path, out):
    target = out / "training"
    with owner_lock(target):
        records = {task: json.loads((target / task / "done.json").read_text()) for task in TASKS}
        expected = source_identity(path)
        if any(v["identity"] != expected or v["status"] != "completed" or v["role"] != "train"
               for v in records.values()):
            raise ValueError("training source identity or stage conflict")
        settings = cfg["selection"]
        weights = []
        for weight in settings["weights"][1:]:
            ma, wg = [list(filter(lambda c: c["weight"] == weight, records[task]["contrasts"])) for task in TASKS]
            if any([k["seed"] for k in v] != list(CALIBRATION_SEEDS) for v in (ma, wg)):
                raise ValueError("shortlist calibration repetition missing")
            passes = all(v["wave_and_health"]["passed"] for v in ma + wg) and all(
                v["alpha_gain"] >= settings["alpha_nmse_gain"]
                and v["positive_fraction"] >= settings["positive_people_fraction"] for v in ma
            ) and all(v["alpha_gain"] >= -settings["wg_nmse_tolerance"] for v in wg)
            weights.append(dict(weight=weight, passed=passes, worst_seed_ma_gain=min(v["alpha_gain"] for v in ma)))
        eligible = [v for v in weights if v["passed"]]
        selected = max(eligible, key=lambda v: (v["worst_seed_ma_gain"], -v["weight"]))["weight"] if eligible else None
        record = dict(status="completed", gate_pass=bool(eligible), selected_weight=selected, candidates=weights,
                      tasks=records, identity=expected)
        write_json(target / "summary.json", record)
        print(json.dumps({k: record[k] for k in ("status", "gate_pass", "selected_weight", "candidates")}), flush=True)


def stage_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    cli = parser.add_subparsers(dest="command", required=True)
    cli.add_parser("check")
    cli.add_parser("summarize")
    train = cli.add_parser("screen")
    train.add_argument("--task", choices=TASKS, required=True)
    args = parser.parse_args()
    cfg, out = load_config(args.config)
    torch.set_num_threads(cfg["resources"]["threads"])
    if args.command == "check":
        print(cfg["experiment_id"])
    elif args.command == "screen":
        screen(cfg, args.config, out, args.task)
    else:
        summarize(cfg, args.config, out)


if __name__ == "__main__":
    stage_main()
