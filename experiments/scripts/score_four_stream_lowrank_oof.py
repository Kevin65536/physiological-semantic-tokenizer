"""Factor an exact train-person hard-ID ridge into four low-rank ordered branches."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
import torch
import yaml

import score_four_stream_strong_oof as strong
from score_four_stream_conditional_dynamics import read_descriptors
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic


decision, targets, FIXED = strong.decision, strong.targets, strong.FIXED
ROOT = strong.ROOT
CONFIG = strong.CONFIG.with_name("four_stream_lowrank_oof_v1.yaml")
OUT = targets.RUN / "lowrank_hard_oof"
EVENT = strong.EVENT
PAIRS = (
    ("rank2", "full"), ("rank4", "full"), ("rank2", "rank2_shuffle"),
    ("full", "full_shuffle"), ("rank4", "rank4_shuffle"), ("rank2", "hard_shuffled"),
)


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    upstream, _, _ = strong.contract()
    if (ROOT / spec["output"] != OUT or spec["tasks"] != upstream["tasks"]
            or spec["scope"] != upstream["scope"] or spec["outer_folds"] != upstream["outer_folds"]
            or spec["strong_experiment"] != upstream["experiment_id"]
            or spec["rank"] != 2 or spec["scale_diagnostic_rank"] != 4
            or spec["intervention_seed"] != upstream["shuffle_seed"]):
        raise ValueError("ordered rank experiment requires the fixed train-person incremental contract")
    return spec


def ridge_primal(train, signed_target, penalty):
    """Convert the historical standardized dual ridge into raw codeword units."""
    if train.ndim != 5 or train.shape[1:4] != (4, 4, 15) or signed_target.shape != (len(train),):
        raise ValueError("expected four hard streams and one scalar signed target per event")
    flat = train.reshape(len(train), -1).astype(np.float64, copy=True)
    mean = flat.mean(axis=0)
    flat -= mean
    sd = flat.std(axis=0)
    scale = np.where(sd > 0., sd, 1.)
    flat /= scale
    kernel = flat @ flat.T
    den = max(np.diag(kernel).mean(), 1e-12)
    target_mean = signed_target.mean()
    alpha = solve(kernel / den + penalty * np.eye(len(flat)), signed_target - target_mean, assume_a="pos")
    standardized_coefficients = (flat.T @ alpha) / den
    coefficients = standardized_coefficients / scale
    intercept = target_mean - mean @ coefficients
    training_margin = kernel @ alpha / den + target_mean
    np.testing.assert_allclose(flat @ standardized_coefficients + target_mean, training_margin,
                               atol=2e-11, rtol=2e-11)
    shape = (4, 60, train.shape[-1])
    return coefficients.reshape(shape), intercept, mean.reshape(shape), sd.reshape(shape)


def factor_branches(coefficients, mean, sd, intercept, ranks):
    """Keep one fit variance scale per code dimension inside a branch, across all sites and slots."""
    scale = np.square(sd).mean(1)**0.5
    floor = 1e-8 * scale.max(axis=1, keepdims=True)
    inactive = scale <= floor
    scale = np.where(inactive, 1., scale)
    active_weight = np.where(inactive[:, None], 0., coefficients * scale[:, None])
    u, singular, vh = np.linalg.svd(active_weight, full_matrices=False)
    margin_mean = np.sum(mean * coefficients) + intercept
    factors = {}
    for rank in ranks:
        half = singular[:, :rank]**0.5
        left = u[:, :, :rank] * half[:, None, :]
        right = (half[:, :, None] * vh[:, :rank, :]) / scale[:, None]
        right = np.where(inactive[:, None], 0., right)
        estimated = left @ right
        retained = np.sum(singular[:, :rank]**2, axis=1) / np.maximum(np.sum(singular**2, axis=1), 1e-30)
        offset = margin_mean - np.sum(mean * estimated)
        factors[rank] = (left, right, offset, retained)
    return factors, scale, inactive


def infer_ids(ids, books, left, right, offset):
    """Apply the factorized readout via branch-local codebook projections and integer lookups."""
    if ids.ndim != 4 or ids.shape[1:] != (4, 4, 15) or ids.dtype.kind not in "ui":
        raise ValueError("rank inference requires the original four integer streams")
    margin = np.full(len(ids), offset, dtype=np.float64)
    for branch, (book, temporal, embedding) in enumerate(zip(books, left, right, strict=True)):
        projected_book = book @ embedding.T
        gathered = projected_book[ids[:, branch].reshape(len(ids), 60)]
        margin += np.einsum("ntr,tr->n", gathered, temporal)
    return margin


def replay_margin(x, coefficients, intercept):
    shaped = x.reshape(len(x), *coefficients.shape)
    return np.einsum("nbtf,btf->n", shaped, coefficients) + intercept


def table(meta, task, fold, margin, method):
    labels = strong.capacity.previous.TASKS[task]
    return meta[EVENT].assign(task=task, outer_fold=fold, scope="held_training_person", method=method,
                              margin=margin, prediction=np.where(margin > 0., labels[1], labels[0]))


def summary_metrics(frame, margin, fold):
    epsilon = np.finfo(np.float64).eps
    truth = margin["full"]
    rows = []
    for name, value in margin.items():
        std, full_std = value.std(), truth.std()
        corr = float(np.corrcoef(value, truth)[0, 1]) if min(std, full_std) > epsilon else None
        rows.append(dict(outer_fold=fold, method=name, events=len(frame), mean=value.mean(), std=std,
                         reference_full_std=full_std, sd_ratio=float(std / max(epsilon, full_std)),
                         corr_with_full=corr, rmse_from_full=np.mean((value - truth)**2)**0.5,
                         agree_full=np.mean((value > 0.) == (truth > 0.))))
    return rows


def physical_projection(fit, held, y_fit, y_held, weights, seed):
    """Compare centered physical and orthogonal subspaces fitted exclusively on train people."""
    x, query = (value - value.mean(2, keepdims=True) for value in (fit, held))
    y = y_fit - y_fit.mean(2, keepdims=True)
    mass = weights / fit.shape[2]
    sigma = np.einsum("n,nstc->sc", mass, y**2).clip(min=1e-18)**0.5
    y = y / sigma[None, :, None]
    target = (y_held - y_held.mean(2, keepdims=True)) / sigma[None, :, None]
    covariance = np.einsum("n,nstf,nstg->sfg", mass, x, x, optimize=True)
    cross = np.einsum("n,nstf,nstc->sfc", mass, x, y, optimize=True)
    coefficient = np.linalg.solve(covariance + .01 * np.eye(x.shape[-1]), cross)
    if np.any(np.linalg.matrix_rank(coefficient) != y.shape[-1]):
        raise ValueError("physical coordinate fit does not support its predefined rank")
    axes = np.linalg.qr(coefficient).Q
    noise = np.random.default_rng(seed).normal(size=axes.shape)
    orthogonal = np.linalg.qr(noise - axes @ (axes.swapaxes(-1, -2) @ noise)).Q
    np.testing.assert_allclose(axes.swapaxes(-1, -2) @ orthogonal, 0., atol=1e-12)
    perturbations, losses = [], []
    for direction in (axes, orthogonal):
        u, v = (a @ direction[None, :, :, :] for a in (x, query))
        basis_gram = np.einsum("n,nstf,nstg->sfg", mass, u, u)
        target_gram = np.einsum("n,nstf,nstc->sfc", mass, u, y)
        m = np.linalg.solve(basis_gram + .01 * np.eye(u.shape[-1]), target_gram)
        losses.append(np.mean((v @ m[None] - target)**2, axis=(1, 2)))
        perturbations.append(v @ direction.swapaxes(-1, -2)[None])
    return perturbations, losses


def physical_replay(hard, measured, scale, train, held, fit, weights, fold, seed):
    events = held[EVENT].reset_index(drop=True)
    fit_weights = decision.ordered.event_probabilities(fit)
    eval_rows = held.index.to_numpy()
    deltas, norm, probe_rows = {}, {}, []
    for modality, name in enumerate(("EEG", "Hb")):
        branches = range(2 * modality, 2 * modality + 2)
        features = slice(0, 1) if modality == 0 else slice(1, 3)
        scales = scale[list(branches), None, None]
        x = (hard[:, list(branches)] / scales).transpose(0, 2, 3, 1, 4).reshape(
            len(hard), 4, 15, -1,
        )
        (physical, orthogonal), losses = physical_projection(
            x[train], x[eval_rows], measured[train, :, :, features], measured[eval_rows, :, :, features],
            fit_weights, seed + modality,
        )
        pnorm = np.linalg.norm(physical.reshape(len(held), -1), axis=1)
        cnorm = np.linalg.norm(orthogonal.reshape(len(held), -1), axis=1)
        if np.any((pnorm > 1e-12) & (cnorm <= 1e-12)):
            raise ValueError("matched orthogonal intervention lost nonzero support")
        ratio = pnorm / cnorm.clip(min=1e-12)
        orthogonal *= ratio[:, None, None, None]
        np.testing.assert_allclose(np.linalg.norm(orthogonal.reshape(len(held), -1), axis=1),
                                   pnorm, atol=1e-12, rtol=1e-12)
        norm[name] = pnorm / np.sqrt(np.prod(x.shape[1:]))
        for label, delta in (("physical", physical), ("orthogonal", orthogonal)):
            held_delta = delta.reshape(len(held), 4, 15, 2, -1).transpose(0, 3, 1, 2, 4)
            for model, raw in weights.items():
                selected = raw[list(branches)].reshape(2, 4, 15, -1)
                key = (model, name, label)
                deltas[key] = -np.einsum("nbstf,bstf->n", held_delta, selected * scales)
        for idx, target in enumerate(("eeg_alpha",) if modality == 0 else ("hbo_slope", "hbr_slope")):
            panel = events.assign(physical_nmse=losses[0][:, idx], orthogonal_nmse=losses[1][:, idx])
            means = panel.groupby("subject")[["physical_nmse", "orthogonal_nmse"]].mean().reset_index()
            probe_rows.append(means.assign(descriptor=target, outer_fold=fold))
    return deltas, norm, probe_rows


def load_strong(task):
    folder = strong.OUT / task
    path = folder / "summary.json"
    receipt = decision.a5.read(path)
    required = ("tuning.csv", "predictions.csv.gz")
    if (receipt["status"] != "completed" or receipt["experiment_id"] != strong.contract()[0]["experiment_id"]
            or receipt["task"] != task or any(file_sha256(folder / n) != receipt["outputs"][n] for n in required)):
        raise ValueError("strong hard fit or hyperparameter selection changed")
    scores = pd.read_csv(folder / "predictions.csv.gz")
    tuning = pd.read_csv(folder / "tuning.csv")
    return receipt, scores, tuning, file_sha256(path)


def run(task):
    started = time.monotonic()
    spec = contract()
    dest = OUT / task
    with owner_lock(dest):
        if (dest / "summary.json").exists():
            raise FileExistsError("completed rank diagnostic is retained")
        ledger = FIXED.ledger()
        tokenizer, books, words, source, target_sha = strong.d1_assets(ledger)
        prior, strong_scores, tuning, reference_sha = load_strong(task)
        if (prior["tokenizer"] != tokenizer or prior["hard"] != source[task]
                or prior["target_receipt_sha256"] != target_sha):
            raise ValueError("the exact strong D1 identities changed")
        meta = ledger.loc[ledger.task.eq(task) & ledger.split.eq("train")].reset_index(drop=True)
        pooled = ledger.loc[ledger.task.isin(targets.TASKS) & ledger.split.eq("train")]
        receipt_folder = targets.TARGETS / "original/train"
        measured, _ = read_descriptors(receipt_folder, pooled.id.to_numpy(dtype=str), tokenizer)
        measured = measured[pooled.task.eq(task)]
        ids = words[task]
        books = [book.numpy().astype(np.float64) for book in books]
        hard = np.stack([book[ids[:, j]] for j, book in enumerate(books)], axis=1)
        shuffled = strong.shuffled(ids[..., None], meta.id, spec["intervention_seed"])[..., 0]
        labels = strong.capacity.previous.TASKS[task]
        ranks = (spec["rank"], spec["scale_diagnostic_rank"])
        predictions, margin_diagnostics, fit_receipts, physical, probes = [], [], [], [], []
        for fold, (fit, held) in zip(spec["outer_folds"], decision.full.person_folds(meta, 3), strict=True):
            tuning_row = tuning.loc[tuning.outer_fold.eq(fold) & tuning.method.eq("hard_ordered") & tuning.selected_setting]
            if len(tuning_row) != 1:
                raise ValueError("strong reference has no unique selected outer-fold regularizer")
            selected = float(tuning_row.ridge.iloc[0])
            full = strong_scores.loc[strong_scores.outer_fold.eq(fold) & strong_scores.method.eq("hard_ordered")].copy()
            full = full.set_index("id").loc[held.id].reset_index()[strong_scores.columns]
            pd.testing.assert_frame_equal(full[EVENT], held[EVENT].reset_index(drop=True))
            if not full.ridge.eq(selected).all():
                raise ValueError("the strong margin does not use the recorded fit-person ridge")
            train, query = fit.index.to_numpy(), held.index.to_numpy()
            y = np.where(fit.condition.eq(labels[1]), 1., -1.)
            coefficients, intercept, mean, sd = ridge_primal(hard[train], y, selected)
            known = full[f"score_{labels[1]}"].to_numpy() - full[f"score_{labels[0]}"].to_numpy()
            replay = replay_margin(hard[query], coefficients, intercept)
            np.testing.assert_allclose(replay, known, atol=3e-11, rtol=3e-11)
            # Margin ties follow the original score-table argmax tie order.
            np.testing.assert_array_equal(np.where(replay > 0., labels[1], labels[0]), full.prediction)
            switched = np.stack([book[shuffled[query, j]] for j, book in enumerate(books)], axis=1)
            margins = {"full": replay, "full_shuffle": replay_margin(switched, coefficients, intercept)}
            factors, factor_scale, inactive = factor_branches(coefficients, mean, sd, intercept, ranks)
            weights = {"full": coefficients}
            payload = dict(full_intercept=np.array(intercept), dimension_fit_scale=factor_scale, inactive=inactive)
            for rank, (left, right, offset, share) in factors.items():
                payload.update({f"rank{rank}_left": left, f"rank{rank}_right": right,
                                f"rank{rank}_intercept": np.array(offset), f"rank{rank}_weighted_energy": share})
                raw_coef = left @ right
                weights[f"rank{rank}"] = raw_coef
                compact = infer_ids(ids[query], books, left, right, offset)
                np.testing.assert_allclose(compact, replay_margin(hard[query], raw_coef, offset),
                                           atol=2e-11, rtol=2e-11)
                margins[f"rank{rank}"] = compact
                margins[f"rank{rank}_shuffle"] = infer_ids(shuffled[query], books, left, right, offset)
                np.testing.assert_allclose(margins[f"rank{rank}_shuffle"], replay_margin(switched, raw_coef, offset),
                                           atol=2e-11, rtol=2e-11)
            factors_path = dest / f"fold_{fold}_factors.npz"
            save_npz_atomic(factors_path, **payload)
            with np.load(factors_path, allow_pickle=False) as saved:
                for rank in ranks:
                    restored = infer_ids(ids[query], books, saved[f"rank{rank}_left"], saved[f"rank{rank}_right"],
                                         float(saved[f"rank{rank}_intercept"]))
                    np.testing.assert_array_equal(restored, margins[f"rank{rank}"])
            wrong = strong_scores.loc[strong_scores.outer_fold.eq(fold) & strong_scores.method.eq("hard_shuffled")]
            wrong = wrong.set_index("id").loc[held.id]
            margins["hard_shuffled"] = wrong[f"score_{labels[1]}"].to_numpy() - wrong[f"score_{labels[0]}"].to_numpy()
            predictions.extend(table(held, task, fold, value, method) for method, value in margins.items())
            margin_diagnostics.extend(summary_metrics(held, margins, fold))
            effects, amplitudes, physical_targets = physical_replay(hard, measured, factor_scale, train, held,
                                                                     fit, weights, fold, spec["intervention_seed"])
            for (model, modality, intervention), delta in effects.items():
                frame = table(held, task, fold, margins[model] + delta, model)
                # The measured feature axis changes true task margins in controlled replay.
                physical.append(frame.assign(modality=modality, intervention=intervention,
                                             delta_margin=delta, perturbation_rms=amplitudes[modality]))
            probes.extend(physical_targets)
            fit_receipts.append(dict(
                fold=fold, ridge=selected, events=len(held), max_exact_margin_error=float(np.max(np.abs(replay-known))),
                inactive_dimensions=inactive.sum(axis=1).tolist(), factors_sha256=file_sha256(factors_path),
                rank_weighted_energy={f"rank{rank}": factors[rank][3].tolist() for rank in ranks},
            ))
            print(f"{task} fold={fold}, rank energy {fit_receipts[-1]['rank_weighted_energy']}", flush=True)
        predictions = pd.concat(predictions, ignore_index=True)
        metrics = [strong.capacity.previous.metrics(part).assign(outer_fold=int(fold))
                   for fold, part in predictions.groupby("outer_fold", sort=True)]
        people = pd.concat(metrics, ignore_index=True).merge(
            meta[["dataset", "subject"]].drop_duplicates(), on="subject", validate="m:1",
        )
        paired, differences = strong.contrasts(people, spec["bootstrap"]["replicates"],
                                              spec["bootstrap"]["seed"], PAIRS)
        scores = people.groupby("method")[["ba", "macro_f1"]].mean().reset_index()
        margin_people = []
        for (fold, subject), frame in predictions.groupby(["outer_fold", "subject"]):
            actual = frame.pivot(index="id", columns="method", values="margin")
            rows = pd.DataFrame(summary_metrics(actual, {name: actual[name].to_numpy() for name in actual}, fold))
            margin_people.append(rows.assign(subject=subject))
        physical_rows = pd.concat(physical, ignore_index=True)
        physical_rows["flip"] = physical_rows.prediction.ne(np.where(
            physical_rows.margin - physical_rows.delta_margin > 0., labels[1], labels[0],
        ))
        physical_rows["delta_margin_sq"] = physical_rows.delta_margin**2
        keys = ["outer_fold", "subject", "method", "modality", "intervention"]
        physical_people = physical_rows.groupby(keys, as_index=False).agg(
            events=("id", "size"), perturbation_rms=("perturbation_rms", "mean"),
            flip_fraction=("flip", "mean"), margin_mse=("delta_margin_sq", "mean"),
        )
        metrics = pd.concat([
            strong.capacity.previous.metrics(part).assign(outer_fold=fold, modality=mod, intervention=kind)
            for (fold, mod, kind), part in physical_rows.groupby(["outer_fold", "modality", "intervention"])
        ], ignore_index=True)
        physical_people = physical_people.merge(metrics[keys + ["ba", "macro_f1"]], on=keys, validate="1:1")
        tables = {"people.csv": people, "scores.csv": scores, "paired_people.csv": paired,
                  "contrasts.csv": differences, "margins.csv": pd.DataFrame(margin_diagnostics),
                  "margin_people.csv": pd.concat(margin_people, ignore_index=True),
                  "predictions.csv.gz": predictions, "physical_people.csv": physical_people,
                  "physical_probe_people.csv": pd.concat(probes, ignore_index=True)}
        for name, frame in tables.items():
            decision.full.csv_atomic(frame, dest / name)
        decision.full.json_atomic(dest / "summary.json", dict(
            status="completed", task=task, experiment_id=spec["experiment_id"], scope=spec["scope"],
            config_sha256=file_sha256(CONFIG), script_sha256=file_sha256(__file__),
            strong_reference_sha256=reference_sha, target_receipt_sha256=target_sha, tokenizer=tokenizer,
            train_ids_sha256=source[task]["train_ids_sha256"], fits=fit_receipts, events=len(meta),
            coefficients={f"rank{r}": int(4*r*(60+hard.shape[-1])+1) for r in ranks},
            complete_rank_labels="Nonnested low-rank factorization of fitted full OOF linear margins.",
            elapsed_seconds=time.monotonic() - started, invocation=os.environ.get("INVOCATION_ID"),
            outputs={name: file_sha256(dest / name) for name in tables},
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=targets.TASKS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.task)
