"""Replay the prespecified budget-matched Hb contrast on the shared CMx input."""

import argparse
from dataclasses import fields
from datetime import datetime
from itertools import product
import json
from shutil import copyfile
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import open_codec_budget_v1 as source_budget
import score_open_cmx_codec as primary
from run_dual_component_tokenizer import owner_lock
from src.foundation import hb_budget_codec as budget
from src.utils.io import file_sha256, save_npz_atomic


CONFIG = primary.CONFIG.with_name("open_cmx_budget_v1.yaml")
OUTPUT = primary.OUTPUT.with_name("budget")
FREEZE = OUTPUT / "design_freeze.json"
ARMS = ("ordered_budget", "permuted_budget", "local")
SOURCE = "mental_arithmetic"
METRICS = primary.METRICS
FIRST_SCORES = ("people.csv", "contrasts.csv", "clip_metrics.csv.gz", "summary.json")


def validate(cfg):
    if (cfg["experiment_id"] != "TK-OPEN-CMX-BUDGET-v1"
            or cfg["design_status"] != "prespecified_secondary_external_comparison"
            or CONFIG.with_name(cfg["primary_experiment"]) != primary.CONFIG
            or CONFIG.with_name(cfg["source_budget"]) != source_budget.CONFIG
            or primary.source.ROOT / cfg["output"] != OUTPUT
            or cfg["scope"] != dict(cmx_input="exact_primary_extraction_calibration_support_order_and_failure_reasons",
                                   source_task=SOURCE, seeds=list(primary.upstream.SEEDS), test="forbidden",
                                   protected="forbidden", train_parameters_on_cmx="zero")
            or cfg["arms"] != {arm: dict(dictionary_coefficients=640, shared_source_color_statistics=4,
                                         bits_per_6s=12) for arm in ARMS}):
        raise ValueError("unexpected CMx secondary scope or budgets")
    endpoints = cfg["evaluation"]
    if (endpoints["branch_primary"] != dict(metric="two_color_centered_nmse", reference="permuted_budget",
                                             candidate="ordered_budget")
            or endpoints["branch_secondary"] != dict(metric="two_color_centered_nmse", reference="local",
                                                       candidate="ordered_budget")
            or (endpoints["bootstrap_draws"], endpoints["bootstrap_seed"]) != (4000, 773)
            or endpoints["waveform_cases"] != ["earliest_admitted_clip", "seed_673_uniform_clip",
                                               "maximum_seed_mean_local_wave_nmse_clip"]):
        raise ValueError("CMx secondary endpoints changed")


def freeze_receipt(cfg):
    receipt = json.loads(FREEZE.read_text())
    if (receipt["schema"] != "cmx_secondary_before_scoring_v1" or receipt["experiment"] != cfg["experiment_id"]
            or receipt["config_sha256"] != file_sha256(CONFIG)
            or receipt["primary_config_sha256"] != file_sha256(primary.CONFIG)
            or receipt["source_budget_summary_sha256"] != file_sha256(source_budget.OUT / "summary.json")
            or receipt["primary_score_contents_seen"] is not False
            or any(receipt["primary_artifact_metadata_at_freeze"][name]["exists"] for name in FIRST_SCORES)):
        raise ValueError("CMx secondary design freeze does not match inputs or preceded scoring status")
    return receipt


def frozen_models(receipt):
    old = json.loads((primary.upstream.OUTPUT / "summary.json").read_text())
    prior_budget = json.loads((source_budget.OUT / "summary.json").read_text())
    if (old["status"] != "completed" or old["experiment"] != "TK-OPEN-HB-SHAPE-v2"
            or old["canonical_units"][SOURCE] != primary.UNIT
            or prior_budget["status"] != "completed" or prior_budget["fits"] != 12
            or prior_budget["identity"]["library"] != file_sha256(budget.__file__)
            or prior_budget["identity"]["contract"] != file_sha256(source_budget.CONFIG)):
        raise ValueError("CMx secondary requires terminal matched MA source codebooks")
    all_models = {}
    for seed, arm in product(primary.upstream.SEEDS, ARMS):
        if arm == "local":
            folder = primary.upstream.checkpoint_path(SOURCE, seed)
            checkpoint = folder / "models.npz"
        else:
            folder = source_budget.OUT / "fits" / SOURCE / str(seed) / arm
            checkpoint = folder / "model.npz"
        manifest = {"model_sha256": file_sha256(checkpoint), "receipt_sha256": file_sha256(folder / "done.json")}
        if manifest != receipt["frozen_source"][f"{seed}/{arm}"]:
            raise ValueError("a model changed after secondary endpoint freeze")
        if arm == "local":
            if old["training_receipts"][f"{SOURCE}/{seed}"] != manifest["receipt_sha256"]:
                raise ValueError("local parent receipt changed")
            provenance = old["coverage"][SOURCE]["training_provenance"]
            model = primary.upstream.get_fits(folder, provenance)[arm]
            if model.local.shape != (16, 40) or model.coarse.size:
                raise ValueError("expected 640 local dictionary coefficients")
        else:
            relative = str(folder.relative_to(source_budget.OUT))
            if (prior_budget["files"][relative + "/model.npz"] != manifest["model_sha256"]
                    or prior_budget["files"][relative + "/done.json"] != manifest["receipt_sha256"]):
                raise ValueError("budget source parent receipt changed")
            done = json.loads((folder / "done.json").read_text())
            if done["setup"]["task"] != SOURCE or done["setup"]["arm"] != arm or done["setup"]["seed"] != seed:
                raise ValueError("source fit identity changed")
            with np.load(checkpoint, allow_pickle=False) as arrays:
                model = budget.BudgetHBCodec(**{field.name: arrays[field.name] for field in fields(budget.BudgetHBCodec)})
            if (model.coarse.shape != (64, 8) or model.fine.shape != (4, 32)
                    or model.coarse_basis.shape != (60, 4) or model.fine_basis.shape != (20, 16)):
                raise ValueError("wrong exact rank or fitted dimension for budget codec")
        all_models[seed, arm] = model
    source_ref = all_models[primary.upstream.SEEDS[0], "local"]
    for model in all_models.values():
        np.testing.assert_array_equal(model.location, source_ref.location)
        np.testing.assert_array_equal(model.scale, source_ref.scale)
    return all_models, source_ref.location, source_ref.scale


def checked_support(ledger):
    expected = pd.MultiIndex.from_product([primary.ASSESSMENT, range(primary.N_CLIPS), primary.SITES])
    observed = pd.MultiIndex.from_frame(ledger[["subject", "clip", "site"]])
    if (not observed.equals(expected) or set(ledger.session) != {primary.SESSION}
            or not ledger.status.isin(("scored", "missing_times_or_native_gap", "invalid_paired_optical_support",
                                       "record_unavailable")).all()):
        raise ValueError("CMx support differs from ordered primary participant/site/clip ledger")
    return ledger.loc[ledger.status.eq("scored")].reset_index(drop=True)


def verified_primary(receipt):
    path = primary.OUTPUT / "summary.json"
    done = json.loads(path.read_text())
    if (done["status"] not in ("completed", "completed_no_scored_support")
            or done["experiment"] != "TK-OPEN-CMX-CODEC-v1"
            or done["identity"]["protocol_sha256"] != receipt["primary_config_sha256"]
            or done["identity"]["coordinate_clarification_sha256"] != file_sha256(primary.COORDINATE)):
        raise ValueError("the exact primary CMx experiment must supply the common assessment")
    check_files = ["assessment_support.csv", "assessment_records.json", "calibration.json"]
    if done["status"] == "completed":
        check_files.extend(("assessment_clips.npz", "replay.npz"))
    for name in check_files:
        if file_sha256(primary.OUTPUT / name) != done["files"][name]:
            raise ValueError("provided CMx assessment payload does not match the completed primary")
    if done["calibration_sha256"] != done["files"]["calibration.json"]:
        raise ValueError("shared affine calibration changed during the primary assessment")

    observed_scores = {name: (primary.OUTPUT / name).stat().st_mtime_ns
                       for name in FIRST_SCORES if (primary.OUTPUT / name).exists()}
    stamp = datetime.fromisoformat(receipt["frozen_at"])
    epoch = int(stamp.timestamp()) * 10 ** 9 + stamp.microsecond * 1000
    if min(observed_scores.values()) <= epoch:
        raise ValueError("the freeze did not precede first primary scoring")
    metadata = dict(primary_summary_sha256=file_sha256(path), source=done["identity"],
                    calibration_sha256=done["calibration_sha256"], first_primary_score_ns=min(observed_scores.values()),
                    primary_files={name: done["files"][name] for name in check_files})
    calibration = json.loads((primary.OUTPUT / "calibration.json").read_text())
    if calibration["identity"] != done["identity"]:
        raise ValueError("CMx calibration lineage differs from the assessment")
    ledger = pd.read_csv(primary.OUTPUT / "assessment_support.csv")
    admitted = checked_support(ledger)
    if primary.support_summary(ledger) != done["assessed"]:
        raise ValueError("CMx assessment counts or failures differ from the primary")
    return ledger, admitted, calibration["transform"], metadata


def calibrated_wave(values, transform, source_location, source_scale):
    np.testing.assert_array_equal(np.asarray(transform["source_mean"], dtype=np.float32), source_location)
    np.testing.assert_array_equal(np.asarray(transform["source_train_sd"], dtype=np.float32), source_scale)
    multiplier, offset = (np.asarray(transform[key], dtype=np.float32) for key in ("multiplier", "offset"))
    if (multiplier.shape != (2,) or offset.shape != (2,) or not (np.isfinite(multiplier) & (multiplier > 0)).all()
            or not np.isfinite(offset).all() or values.dtype != np.float32 or not np.isfinite(values).all()):
        raise ValueError("shared calibrated clips need the primary finite float32 transform")
    return values * multiplier + offset, multiplier, offset


def assess_scores(admitted, archive, primary_replay, models, transform, source_location, source_scale):
    np.testing.assert_array_equal(admitted[["subject", "site", "clip"]].to_numpy(dtype=str), archive["key"])
    np.testing.assert_array_equal(archive["key"], primary_replay["key"])
    raw = archive["measured"]
    if raw.shape != (len(admitted), primary.N_SAMPLES, 2):
        raise ValueError("CMx clip payload differs from the paired scoring ledger")
    calibrated, multiplier, offset = calibrated_wave(raw, transform, source_location, source_scale)
    keys = admitted[["subject", "session", "site", "clip"]]
    rows, replay, estimates, difficulties = [], {}, {}, []
    for (seed, arm), model in models.items():
        ids = model.encode(calibrated)
        if arm == "local":
            # This reproduces the primary arm's bitstream on exactly the common, frozen coordinate.
            np.testing.assert_array_equal(ids, primary_replay[f"calibrated_local_{seed}"])
        predicted = model.decode(ids)["full"]
        metrics = primary.metrics(calibrated, predicted, source_scale, multiplier)
        if not all(np.isfinite(value).all() for value in metrics.values()):
            raise ValueError("a secondary codec produced an invalid main-support score")
        rows.extend(keys.assign(mapping="calibrated", mode=arm, seed=seed, color=color,
                                **{name: value[:, j] for name, value in metrics.items()})
                    for j, color in enumerate(primary.upstream.COLORS))
        replay[f"{arm}_{seed}"] = ids
        if seed == primary.upstream.SEEDS[0]:
            estimates[arm] = (predicted - offset) / multiplier
        if arm == "local":
            difficulties.append(metrics["wave_nmse"].mean(1))
    return pd.concat(rows, ignore_index=True), replay, (raw, estimates, np.mean(difficulties, axis=0))


def paired(people, cfg):
    design = cfg["evaluation"]
    reported = primary.PERSON_METRICS
    independent = people.groupby(["subject", "mode", "color"], as_index=False)[list(reported)].mean()
    two_color = independent.groupby(["subject", "mode"], as_index=False)[list(reported)].mean()
    scored = pd.concat([independent, two_color.assign(color="mean_HbO_HbR")])
    rows, pairs = [], []
    for color, panel in scored.groupby("color"):
        table = panel.pivot(index="subject", columns="mode", values=list(reported))
        if table.isna().any().any():
            raise ValueError("CMx secondary arms must use exact participant pairs")
        rng = np.random.default_rng(design["bootstrap_seed"])
        indices = rng.integers(len(table), size=(design["bootstrap_draws"], len(table)))
        for name, reference, metric in ((name, ref, key) for (name, ref), key in product(
                (("branch_primary", "permuted_budget"), ("branch_secondary", "local")), reported)):
            ref, ordered = table[metric, reference], table[metric, "ordered_budget"]
            delta = ref - ordered
            draws = delta.to_numpy()[indices].mean(1)
            low, high = np.quantile(draws, (0.025, 0.975))
            label = name if color == "mean_HbO_HbR" and metric == "centered_nmse" else "diagnostic"
            identity = dict(comparison=label, color=color, metric=metric, reference=reference,
                            candidate="ordered_budget")
            pairs.append(pd.DataFrame(dict(subject=table.index, reference_score=ref.to_numpy(),
                                           candidate_score=ordered.to_numpy(), paired_delta=delta.to_numpy())).assign(**identity))
            rows.append(dict(**identity, participants=len(ref), people_improved=int((delta > 0).sum()),
                             reference_mean=ref.mean(), candidate_mean=ordered.mean(), mean_delta=delta.mean(),
                             low=low, high=high))
    return pd.DataFrame(rows), pd.concat(pairs, ignore_index=True)


def render(admitted, raw, estimates, difficulty, pairs):
    import matplotlib.pyplot as plt

    selected = (0, int(np.random.default_rng(673).integers(len(raw))), int(difficulty.argmax()))
    cases = admitted.iloc[list(selected)].assign(
        case=["First admitted", "Seeded sample", "Largest local error"], local_wave_nmse=difficulty[list(selected)])
    fig, axes = plt.subplots(3, 2, figsize=(11.3, 8), layout="constrained")
    t = np.arange(primary.N_SAMPLES) / primary.RATE
    for meta, row, ix in zip(cases.itertuples(), axes, selected, strict=True):
        for j, ax in enumerate(row):
            ax.plot(t, raw[ix, :, j], color=".1", label="Measured", linewidth=2)
            for arm, name, ink, style in (
                ("ordered_budget", "Ordered six-second", "#176D61", "-"),
                ("permuted_budget", "Permuted coarse basis", "#733882", ":"),
                ("local", "Local two-second", "#C95B32", "--"),
            ):
                ax.plot(t, estimates[arm][ix, :, j], linestyle=style, color=ink, label=name)
            for boundary in (2, 4):
                ax.axvline(boundary, color=".84", linewidth=.8)
            ax.set(title=f"{meta.case} · {meta.subject} · {meta.site} · {primary.upstream.COLORS[j]}",
                   xlabel="Seconds in clip", ylabel="CMx relative Hb")
            ax.grid(alpha=.16)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle(f"CMx independent acquisition · MA codecs · seed {primary.upstream.SEEDS[0]}\n"
                 "Matched 640 coefficients and 12 bits · inverse-calibrated values · panel-specific scales")
    fig.savefig(OUTPUT / "waveforms.png", dpi=220)
    plt.close(fig)
    cases.to_csv(OUTPUT / "cases.csv", index=False)
    save_npz_atomic(OUTPUT / "case_arrays.npz", measured=raw[list(selected)], score_example=np.asarray(selected),
                    **{arm: value[list(selected)] for arm, value in estimates.items()})

    fig, axes = plt.subplots(2, 1, figsize=(10.2, 6.5), layout="constrained", sharex=True)
    order = list(primary.ASSESSMENT)
    for label, name, ax in zip(
        ("branch_primary", "branch_secondary"), ("Permuted basis minus ordered", "Local minus ordered"), axes,
        strict=True,
    ):
        effect = pairs.loc[pairs.comparison.eq(label)].set_index("subject").paired_delta.reindex(order)
        valid = effect.notna()
        x = np.arange(len(order))
        ax.bar(x[valid], effect[valid], color=np.where(effect[valid] > 0, "#20756A", "#B05338"))
        ax.scatter(x[~valid], np.zeros((~valid).sum()), marker="x", color=".35", label="No paired support")
        if not valid.all():
            ax.legend(frameon=False)
        ax.axhline(0, color=".25", linewidth=.9)
        ax.set(title=name, ylabel="Centered NMSE difference")
    axes[-1].set_xticks(np.arange(len(order)), order, rotation=45, ha="right")
    fig.suptitle("CMx participant-paired effects · mean of HbO and HbR\nPositive values favor ordered six-second coding")
    fig.savefig(OUTPUT / "people_effects.png", dpi=220)
    plt.close(fig)
    return ["waveforms.png", "cases.csv", "case_arrays.npz", "people_effects.png"]


def assess(cfg):
    with owner_lock(OUTPUT, "assessment"), threadpool_limits(limits=1):
        start = time.monotonic()
        receipt = freeze_receipt(cfg)
        identity = dict(config_sha256=file_sha256(CONFIG), freeze_receipt_sha256=file_sha256(FREEZE),
                        runner_sha256=file_sha256(__file__), budget_library_sha256=file_sha256(budget.__file__))
        summary = OUTPUT / "summary.json"
        if summary.exists():
            result = json.loads(summary.read_text())
            if (result["identity"] != identity
                    or any(file_sha256(OUTPUT / name) != digest for name, digest in result["files"].items())):
                raise ValueError("existing CMx secondary score belongs to another evidence identity")
            return
        models, location, scale = frozen_models(receipt)
        ledger, admitted, transform, shared = verified_primary(receipt)
        for name in ("assessment_support.csv", "assessment_records.json"):
            copyfile(primary.OUTPUT / name, OUTPUT / name)
        files = ["assessment_support.csv", "assessment_records.json", "design_freeze.json"]
        outcome = dict(experiment=cfg["experiment_id"], design_status=cfg["design_status"], identity=identity,
                       support=primary.support_summary(ledger), frozen_at=receipt["frozen_at"], shared=shared,
                       trainable_coefficients_on_cmx=0, bits_per_clip=12, dictionary_parameters_per_arm=640,
                       common_frozen_source_normalization_parameters=4)
        if len(admitted):
            with (np.load(primary.OUTPUT / "assessment_clips.npz", allow_pickle=False) as shared_input,
                  np.load(primary.OUTPUT / "replay.npz", allow_pickle=False) as primary_replay):
                if shared_input["calibration_sha256"].item() != shared["calibration_sha256"]:
                    raise ValueError("shared CMx observations are bound to another calibration")
                scores, replay, rendering = assess_scores(admitted, shared_input, primary_replay, models,
                                                          transform, location, scale)
            people = primary.person_means(scores)
            effects, differences = paired(people, cfg)
            comparison = effects.loc[effects.comparison.isin(("branch_primary", "branch_secondary"))]
            if len(comparison) != 2:
                raise ValueError("registered CMx contrasts are ambiguous")
            tables = {"clip_metrics.csv.gz": scores, "people.csv": people, "contrasts.csv": effects,
                      "participant_pairs.csv": differences}
            for name, values in tables.items():
                values.to_csv(OUTPUT / name, index=False)
            save_npz_atomic(OUTPUT / "replay.npz", key=admitted[["subject", "site", "clip"]].to_numpy(dtype=str),
                            **replay)
            files.extend([*tables, "replay.npz", *render(admitted, *rendering, differences)])
            outcome.update(status="completed", endpoints=comparison.to_dict("records"))
        else:
            outcome.update(status="completed_no_scored_support", endpoints=[])
        outcome.update(files={name: file_sha256(OUTPUT / name) for name in files}, elapsed_s=time.monotonic() - start)
        primary.source.atomic_json(summary, outcome)
        print(json.dumps({key: outcome[key] for key in ("status", "endpoints", "elapsed_s")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "assess"))
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    validate(cfg)
    if args.stage == "check":
        receipt = freeze_receipt(cfg)
        frozen_models(receipt)
        print(json.dumps(dict(status="passed", frozen_at=receipt["frozen_at"], config=receipt["config_sha256"])))
    else:
        assess(cfg)


if __name__ == "__main__":
    main()
