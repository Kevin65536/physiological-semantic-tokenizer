"""Cross the existing R9 WG theta templates and feature sources on their exact holdouts."""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from run_dual_component_tokenizer import owner_lock
import score_four_stream_centered_eeg_offset as r9
import score_four_stream_eeg_offset as r8
import score_four_stream_eeg_slots as slots
import score_four_stream_rank_skip as rank
import train_four_stream_dynamics as trainer
from src.foundation.four_stream_centered_eeg_offset import centered_coordinates, centered_scale
from src.foundation.four_stream_eeg_offset import EEGMarginOffset, balanced_offset_fit
from src.utils.io import file_sha256


OUT = r9.OUT / "orientation_bridge"
TASK, EPOCH = "wg", 8
METHODS = ("hard_hard", "measured_hard", "hard_measured", "measured_measured")
ORIGINAL = {"nominal8": "baseline8", "hard_hard": "theta_centered", "measured_measured": "measured_theta_oracle"}
COMPARISONS = tuple((method, "nominal8") for method in METHODS) + (
    ("measured_hard", "hard_hard"),
    ("hard_measured", "hard_hard"),
    ("measured_measured", "hard_measured"),
    ("measured_measured", "measured_hard"),
)
PERSON = trainer.full.PERSON


def recover_measured_template(bands, inner, fit, offsets, temperature, diagnostics, c, device):
    def theta(points):
        return torch.as_tensor(bands[points.index, ..., :1], device=device)

    def scale(points):
        return centered_scale(theta(points), torch.as_tensor(slots.weights(points), device=device))

    features = pd.concat([
        pd.DataFrame(centered_coordinates(theta(check), scale(train)).cpu().numpy(), index=check.id)
        for train, check in inner
    ], verify_integrity=True).loc[fit.id].to_numpy()
    base = offsets.loc[fit.id].to_numpy() / temperature
    if (r8.DIGEST(features) != diagnostics["feature_sha256"]
            or r8.DIGEST(base) != diagnostics["offset_sha256"]):
        raise ValueError("the reproduced measured template fit inputs do not match R9 exactly")
    labels = fit.condition.eq(trainer.ordered.TASKS[TASK][1]).astype(int).to_numpy()
    beta, audit = balanced_offset_fit(features, base, labels, slots.weights(fit, class_balanced=True), c)
    tolerance = 2e-10
    for field in ("penalized_fit_loss", "fit_zero_nll", "fit_full_nll", "l2_weight"):
        if not np.isclose(audit[field], diagnostics[field], rtol=0, atol=tolerance):
            raise ValueError("the recovered measured head objective differs from the signed R9 fit")
    if not np.isclose(np.linalg.norm(beta), diagnostics["coefficient_l2"], rtol=0, atol=tolerance):
        raise ValueError("the recovered measured template differs from R9")
    return torch.as_tensor(beta, device=device), scale(fit), audit


def cross_contributions(values, scales, weights):
    """Apply each head's own fit-side RMS to both native dB feature sources."""
    margins = {}
    for template in ("hard", "measured"):
        for source in ("hard", "measured"):
            feature = centered_coordinates(values[source], scales[template])
            margins[f"{template}_{source}"] = feature @ weights[template]
    return margins


def verify_canonical(predictions, recorded):
    rows = recorded.loc[recorded.task.eq(TASK)]
    for name, upstream in ORIGINAL.items():
        current = predictions.loc[predictions.method.eq(name)].set_index("id").sort_index()
        known = rows.loc[rows.method.eq(upstream)].set_index("id").sort_index()
        identity = [field for field in rank.EVENT if field != "id"] + ["prediction"]
        pd.testing.assert_frame_equal(current[identity], known[identity])
        fields = ["logit_0", "logit_1", "prob_active", "eeg_timing_margin"]
        known = known.assign(eeg_timing_margin=known.residual_margin)
        np.testing.assert_allclose(current[fields], known[fields], rtol=2e-5, atol=3e-7)


def agreement(a, b):
    delta = a - b
    def rms(value):
        return np.mean(np.square(value)) ** .5

    norm = rms(a - a.mean()) * rms(b - b.mean())
    correlation = np.mean((a - a.mean()) * (b - b.mean())) / norm if norm > 1e-16 else np.nan
    return dict(pearson=correlation, rms=rms(a), reference_rms=rms(b), rms_error=rms(delta),
                centered_rms_error=rms(delta - delta.mean()), bias=delta.mean())


def contribution_agreement(pooled):
    records = []
    for (seed, mode, *identity), events in pooled.groupby(["seed", "mode", *PERSON], sort=True):
        values = events.pivot(index="id", columns="method", values="eeg_timing_margin")
        if set(values) != set(METHODS) | {"nominal8"} or values.isna().any().any():
            raise ValueError("margin agreement requires exact participant event pairs")
        for cell in METHODS:
            within_template = f"{cell.split('_')[0]}_measured"
            for label, reference in (("measured_measured", "measured_measured"), ("same_template_measured", within_template)):
                statistics = agreement(values[cell].to_numpy(), values[reference].to_numpy())
                records.append(dict(zip(PERSON, identity, strict=True), seed=seed, mode=mode, method=cell,
                                    reference=label, events=len(values), **statistics))
    return pd.DataFrame(records)


@torch.inference_mode()
def score(device):
    started = time.monotonic()
    spec, older = r9.contract()
    with owner_lock(OUT):
        if (OUT / "summary.json").exists():
            raise FileExistsError("the completed R9 bridge is retained")
        panel, panel_proof = rank.load_training_panel()
        runtime = trainer.DevicePanel(panel, device)
        bands, measured_sha = slots.load_training_bands(panel[0])
        groups = rank.each_fold(panel[0], len(spec["outer_folds"]))
        predictions, receipts = [], {}
        for seed in spec["reader_seeds"]:
            for fold in spec["outer_folds"]:
                folder = r9.OUT / "e8" / f"seed_{seed}" / f"fold_{fold}"
                summary = folder / "summary.json"
                prior = trainer.decision.a5.read(summary)
                if (prior["status"] != "completed" or prior["epoch"] != EPOCH or prior["seed"] != seed
                        or prior["fold"] != fold or prior["scope"] != spec["scope"] or prior["pilot"]
                        or prior["bands_sha256"] != measured_sha or prior["panel"] != panel_proof
                        or any(file_sha256(folder / name) != prior["files"][name]
                               for name in ("centered_eeg_offset.pt", "predictions.csv.gz"))):
                    raise ValueError("sealed R9 theta parents or held outputs do not match")
                outer = {task: choices[fold] for task, choices in groups.items()}
                fit, held = outer[TASK]
                nested = trainer.full.person_folds(fit, spec["inner_folds"])
                fit_parts, held_parts = map(list, zip(*nested, strict=True))
                rank_proof, raw, signature = r9.oof_sources(spec, seed, fold, panel, EPOCH)
                margins, _ = r8.exact_oof(rank_proof, raw, fit_parts, held_parts, TASK, 8)
                nominal, baseline_proofs = r9.outer_readers(runtime, panel, outer, rank_proof, spec, older, seed, fold, EPOCH)
                packed = torch.load(folder / "centered_eeg_offset.pt", weights_only=True, map_location=device)
                if (packed["nominal8_sha256"] != baseline_proofs["baseline8"]["checkpoint_sha256"]
                        or packed["tempering"]["baseline8"] != prior["temperatures"]["baseline8"]["temperature"]
                        or signature["oof_sha256"] != prior["oof"]["oof_sha256"]):
                    raise ValueError("the crossed readout is bound to another base fit")
                original = pd.read_csv(folder / "predictions.csv.gz")
                ids = runtime.ids[held.index.to_numpy()]
                codes = trainer.ordered.vectors(runtime.books, ids)
                for mode in r9.MODES:
                    temperature = packed["tempering"]["baseline8"] if mode == "calibrated" else 1.
                    hard = r9.restore_only(runtime, packed["route"][mode], TASK)["theta_centered"]
                    learned, measured_scale, audit = recover_measured_template(
                        bands, nested, fit, margins, temperature, prior["objectives"][mode]["measured_theta_oracle"],
                        spec["logistic_c"], device,
                    )
                    values = dict(hard=hard.band.describe(TASK, codes),
                                  measured=torch.as_tensor(bands[held.index, ..., :1], device=device))
                    scales = dict(hard=hard.centered_rms[hard.task_positions[TASK]], measured=measured_scale)
                    weights = dict(hard=hard.coefficients[hard.task_positions[TASK]], measured=learned)
                    crossed = cross_contributions(values, scales, weights)
                    base = nominal["baseline8"][TASK].to(device) / temperature
                    crossed["nominal8"] = torch.zeros_like(crossed["hard_hard"])
                    arms = []
                    for name, contribution in crossed.items():
                        heads = EEGMarginOffset.offset_heads(base, contribution)
                        torch.testing.assert_close(heads[:, 1], base[:, 1], rtol=0, atol=0)
                        fused = heads.mean(1).cpu()
                        actual = rank.event_scores(held, TASK, name, fused)
                        arms.append(actual.assign(eeg_timing_margin=contribution.cpu().numpy()))
                    result = pd.concat(arms, ignore_index=True)
                    verify_canonical(result, original.loc[original["mode"].eq(mode)])
                    predictions.append(result.assign(seed=seed, mode=mode, fold=fold))
                    receipts[f"{seed}/{fold}/{mode}"] = dict(
                        r9_receipt_sha256=file_sha256(summary), oracle_weight_sha256=r8.DIGEST(learned.cpu().numpy()),
                        nominal_sha256=packed["nominal8_sha256"], nominal_temperature=temperature,
                        recorded_hard_rms=scales["hard"].flatten().tolist(), fit_measured_rms=measured_scale.flatten().tolist(),
                        verified_objective=audit, held_events=len(held),
                    )
        stacked = pd.concat(predictions, ignore_index=True)
        per_agreement = contribution_agreement(stacked)
        all_scores = {}
        for mode, subset in stacked.groupby("mode"):
            per_person = pd.concat([rank.metrics(arm).assign(seed=seed) for seed, arm in subset.groupby("seed")],
                                   ignore_index=True)
            for name, data in rank.compare_summaries(per_person, COMPARISONS).items():
                all_scores.setdefault(name, []).append(data.assign(mode=mode))
        files = {name: pd.concat(parts, ignore_index=True) for name, parts in all_scores.items()}
        stats = [key for key in agreement(np.array([0., 1.]), np.array([0., 1.]))]
        files |= {"contribution_people.csv": per_agreement, "predictions.csv.gz": stacked,
                  "contribution_summary.csv": per_agreement.groupby(["mode", "seed", "method", "reference"], as_index=False)[stats].mean()}
        for name, data in files.items():
            trainer.full.csv_atomic(data, OUT / name)
        trainer.full.json_atomic(OUT / "summary.json", dict(
            status="completed", scope=spec["scope"], epoch=EPOCH, task=TASK, receipts=receipts,
            panel=panel_proof, implementation_sha256=file_sha256(__file__), band_receipt_sha256=measured_sha,
            definition="Crossed terms retain each existing head's fit-side physical RMS and the same frozen ordinary task logits.",
            deployment="Only measured_hard and hard_hard require hard IDs alone.",
            elapsed_seconds=time.monotonic() - started, invocation=os.environ.get("INVOCATION_ID"),
            files={name: file_sha256(OUT / name) for name in files},
        ))
    return OUT


def synthetic():
    guide = torch.Generator().manual_seed(613)
    theta = torch.randn(9, 4, 15, 1, generator=guide, dtype=torch.float64)
    raw = theta + 8
    weights = torch.rand(60, generator=guide, dtype=torch.float64)
    split = cross_contributions(
        {"hard": theta, "measured": raw}, {"hard": torch.ones(4, 1), "measured": torch.full((4, 1), 2.)},
        {"hard": weights, "measured": weights},
    )
    torch.testing.assert_close(split["measured_hard"] * 2, split["hard_hard"])
    torch.testing.assert_close(split["hard_measured"], split["hard_hard"])
    checks = agreement(split["hard_hard"].numpy(), split["measured_measured"].numpy())
    assert np.isclose(checks["pearson"], 1.) and np.isclose(checks["rms"], 2 * checks["reference_rms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.synthetic:
        synthetic()
        print("Crossed fit normalization and contribution agreement passed.")
    else:
        print(score(args.device), flush=True)
