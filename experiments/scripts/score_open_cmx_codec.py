"""One fixed outside-acquisition Hb codec assessment on CMx7-MM."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import fetch_open_cmx as source
import train_open_hb_factorized as factorized
import train_open_hb_shape as upstream
from run_dual_component_tokenizer import owner_lock
from src.data.homer2_preprocessing import bandpass_fnirs
from src.utils.io import file_sha256, save_npz_atomic


CONFIG = source.CONFIG.with_name("open_cmx_codec_v1.yaml")
COORDINATE = CONFIG.with_name("open_cmx_codec_coordinate_v1.yaml")
OUTPUT = source.OUT.parent / "codec"
CALIBRATION = tuple(f"sub-{i:03d}" for i in range(1, 7))
ASSESSMENT = tuple(f"sub-{i:03d}" for i in (7, 9, 10, 11, *range(15, 31)))
SITES = tuple(f"S{i}_D{1 + (i - 1) // 4}" for i in range(1, 9))
SESSION = "ses-01"
TASK = "mentalarithmetic"
UNIT = "relative_Hb_repo_approximation"
RELEASE_SHA = "be27a5628aec12d5a1eead8e4fd3f3d0dca5f4ec3b70d72261047a6ce6b4d707"
N_CLIPS = 29
N_SAMPLES = 60
RATE = 10
FROZEN = ("local", "whole_residual", "shape_residual", "factorized_fit_grid")
METRICS = ("centered_nmse", "wave_nmse", "level_nmse", "slope_mse", "native_centered_mse")
PERSON_METRICS = (*METRICS[:-1], "native_centered_rmse")
FILTER = dict(low_hz=0.01, high_hz=0.20, order=3)


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-CMX-CODEC-v1"
            or CONFIG.with_name(cfg["source_contract"]) != source.CONFIG
            or source.ROOT / cfg["output"] != OUTPUT
            or source.ROOT / cfg["parent_codec"] != upstream.OUTPUT / "summary.json"
            or source.ROOT / cfg["parent_factorized"] != factorized.OUTPUT / "summary.json"
            or cfg["release"] != "OpenNeuro ds007554 v1.0.0 / NEMAR on007554 v1.0.0"
            or cfg["scope"] != dict(modality="nirs", session=SESSION, task=TASK,
                                    public_calibration=list(CALIBRATION), outside_acquisition_assessment=list(ASSESSMENT),
                                    provider_exclusions="same_as_pinned_optical_asset_manifest",
                                    eeg="forbidden_for_this_experiment", protected="forbidden")
            or tuple(cfg["geometry"]["source_detector_pairs"]) != SITES
            or cfg["geometry"]["separation_mm"] != 35
            or cfg["time_support"] != dict(anchor="first_BIDS_target_onset", active_end="last_BIDS_target_end_exclusive",
                                           expected_prompt_count=72, expected_prompt_duration_s=1.5,
                                           expected_prompt_spacing_s=2.5, clip_duration_s=N_SAMPLES // RATE,
                                           clip_count_per_site=N_CLIPS, rate_hz=RATE,
                                           invalid="retain_planned_position_without_filling_or_reindexing")
            or cfg["codec"] != dict(source_task="mental_arithmetic", seeds=list(upstream.SEEDS), candidates=list(FROZEN),
                                     bits_per_6s=12, observed_input="full_within_clip_matched_HbO_HbR",
                                     fit_parameters_on_external_cohort="affine_only")
            or cfg["evaluation"]["primary"] != "whole_residual_against_local_two_color_centered_nmse"
            or cfg["evaluation"]["bootstrap_draws"] != 4000
            or cfg["evaluation"]["bootstrap_seed"] != 773):
        raise ValueError("fixed public outside-acquisition CMx codec protocol changed")
    return cfg


def coordinate():
    cfg = yaml.safe_load(COORDINATE.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-CMX-CODEC-v1" or cfg["parent_protocol_sha256"] != file_sha256(CONFIG)
            or cfg["publisher_pfc_separation_mm"] != 35
            or cfg["publisher_pfc_separation_use"] != "device_template_geometry_only"
            or cfg["relative_conversion"]["shared_assumed_distance_cm"] != 3.0
            or cfg["relative_conversion"]["shared_partial_pathlength_factor"] != 6.0
            or cfg["relative_conversion"]["reference_s"] != [-5, 0]
            or cfg["relative_conversion"]["output_unit"] != UNIT
            or {key: cfg["filter"][key] for key in FILTER} != FILTER
            or cfg["grid"]["rate_hz"] != RATE or cfg["grid"]["max_gap_native_steps"] != 1.5):
        raise ValueError("unexpected prescore CMx optical coordinate clarification")
    return cfg


def normalize_sites(times, values, mask, sites, unit):
    times, values, mask = np.asarray(times), np.asarray(values), np.asarray(mask)
    if (unit != UNIT or len(set(sites)) != len(sites) or not set(SITES).issubset(sites)
            or times.ndim != 1 or len(times) < N_SAMPLES or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or values.shape != (len(times), len(sites), 2) or values.shape != mask.shape or mask.dtype.kind != "b"):
        raise ValueError("invalid time support, HbO/HbR coordinates, PFC site identities or masks")
    order = [sites.index(name) for name in SITES]
    return times, values[:, order], mask[:, order]


def matched_grid(times, values, mask):
    """Filter complete native supports before interpolating onto the common 10 Hz time grid."""
    median_step = float(np.median(np.diff(times)))
    rate = 1 / median_step
    if min(abs(rate - candidate) / candidate for candidate in (10, 50)) > 0.01:
        raise ValueError("no verified CMx native sample rate near 10 or 50 Hz")
    grid = np.arange(np.ceil(times[0] * RATE - 1e-8), np.floor(times[-1] * RATE + 1e-8) + 1) / RATE
    supported = np.zeros((len(grid), values.shape[1], 2), bool)
    output = np.full(supported.shape, np.nan)
    time_breaks = np.diff(times) > 1.5 * median_step
    for site in range(values.shape[1]):
        complete = mask[:, site].all(-1) & np.isfinite(values[:, site]).all(-1)
        connected = complete[:-1] & complete[1:] & ~time_breaks
        starts = np.flatnonzero(complete & ~np.r_[False, connected])
        ends = np.flatnonzero(complete & ~np.r_[connected, False])
        for start, end in zip(starts, ends, strict=True):
            native = slice(start, end + 1)
            filtered, state = bandpass_fnirs(values[native, site], sample_rate_hz=rate, **FILTER)
            if state["status"] != "applied":
                continue
            use = (grid >= times[start]) & (grid <= times[end])
            for color in range(2):
                output[use, site, color] = np.interp(grid[use], times[native], filtered[:, color])
            supported[use, site] = True
    return grid, output, supported


def active_starts(events):
    if not {"onset", "duration", "trial_type"}.issubset(events):
        raise ValueError("required BIDS optical events are absent")
    targets = events[events.trial_type.eq("target")]
    starts = events[events.trial_type.eq("start")]
    if len(events) != 73 or len(targets) != 72 or len(starts) != 1:
        raise ValueError("expected one task start plus 72 ordered prompts")
    times = targets.onset.to_numpy(dtype=float)
    duration = targets.duration.to_numpy(dtype=float)
    start = float(starts.onset.iloc[0])
    if (not np.isfinite(start) or start >= times[0] or not np.isfinite(times).all()
            or not np.allclose(np.diff(times), 2.5, rtol=0, atol=1e-5)
            or not np.allclose(duration, 1.5, rtol=0, atol=1e-5)):
        raise ValueError("published optical clock or prompt timing changed")
    end = times[-1] + duration[-1]
    out = times[0] + np.arange(N_CLIPS) * (N_SAMPLES / RATE)
    if out[-1] + N_SAMPLES / RATE > end + 1e-8 or out[-1] + 2 * N_SAMPLES / RATE <= end + 1e-8:
        raise ValueError("unexpected number of complete active-state clips")
    return out


def windows(subject, times, values, mask, starts):
    rows, valid_clips = [], []
    for i, start in enumerate(starts):
        stop = start + N_SAMPLES / RATE
        begin = np.searchsorted(times, start - 1e-8)
        ix = slice(begin, begin + N_SAMPLES)
        clip_times = times[ix]
        good_time = (len(clip_times) == N_SAMPLES and clip_times[0] >= start - 1e-8
                     and clip_times[-1] < stop - 1e-8
                     and np.allclose(clip_times, clip_times[0] + np.arange(N_SAMPLES) / RATE, rtol=0, atol=1e-5))
        for k, site in enumerate(SITES):
            status = "missing_times_or_native_gap"
            if good_time:
                wave, valid = values[ix, k], mask[ix, k]
                if valid.all() and np.isfinite(wave).all():
                    status = "scored"
                    valid_clips.append(wave)
                else:
                    status = "invalid_paired_optical_support"
            rows.append(dict(subject=subject, session=SESSION, site=site, clip=i, start_s=start, stop_s=stop,
                             first_sample_s=clip_times[0] if good_time else np.nan, status=status))
    clips = np.asarray(valid_clips, dtype=np.float32).reshape(-1, N_SAMPLES, 2)
    return pd.DataFrame(rows), clips


def unavailable(subject, reason):
    rows = [dict(subject=subject, session=SESSION, site=site, clip=i, start_s=np.nan, stop_s=np.nan,
                 first_sample_s=np.nan, status="record_unavailable") for i, site in product(range(N_CLIPS), SITES)]
    return pd.DataFrame(rows), np.empty((0, N_SAMPLES, 2), np.float32), dict(failure=reason)


def fit_affine(meta, clips, source_location, source_scale):
    if (len(meta) != len(clips) or set(meta.subject) - set(CALIBRATION) or len(meta) == 0
            or not np.isfinite(clips).all() or np.any(source_scale <= 0)):
        raise ValueError("affine must be fit using only admitted independent CMx calibration people")
    counts = meta.groupby(["subject", "session", "site"])["clip"].transform("size").to_numpy()
    site_counts = meta.groupby(["subject", "session"]).site.transform("nunique").to_numpy()
    sessions = meta.groupby("subject").session.transform("nunique").to_numpy()
    weights = 1 / (counts * site_counts * sessions)
    mean = np.average(clips.mean(1, dtype=np.float64), axis=0, weights=weights)
    variance = np.average(np.square(clips - mean).mean(1), axis=0, weights=weights)
    sd = np.sqrt(variance)
    if not np.isfinite(sd).all() or not (sd > 0).all():
        raise ValueError("positive external fit variation is required for two-color calibration")
    multiplier = source_scale / sd
    return dict(external_mean=mean.tolist(), external_sd=sd.tolist(), source_mean=source_location.tolist(),
                source_train_sd=source_scale.tolist(), multiplier=multiplier.tolist(),
                offset=(source_location - multiplier * mean).tolist())


def metrics(values, estimate, source_scale, multiplier):
    scores = upstream.score_shapes(values, estimate, source_scale)
    errors = (estimate - values) / multiplier
    native = np.square(errors - errors.mean(axis=1, keepdims=True)).mean(1)
    return {key: scores[key] for key in METRICS[:-1]} | {"native_centered_mse": native}


def person_means(frame):
    keys = ["mapping", "mode", "seed", "subject", "color"]
    by_site = frame.groupby([*keys, "session", "site"], as_index=False)[list(METRICS)].mean()
    by_session = by_site.groupby([*keys, "session"], as_index=False)[list(METRICS)].mean()
    by_person = by_session.groupby(keys, as_index=False)[list(METRICS)].mean()
    return by_person.assign(native_centered_rmse=np.sqrt(by_person.pop("native_centered_mse")))


def contrasts(people, design):
    independent = people.groupby(["mapping", "subject", "mode", "color"], as_index=False)[list(PERSON_METRICS)].mean()
    combined = independent.groupby(["mapping", "subject", "mode"], as_index=False)[list(PERSON_METRICS)].mean().assign(color="mean_HbO_HbR")
    rows = []
    for (mapping, color), group in pd.concat([independent, combined]).groupby(["mapping", "color"]):
        table = group.pivot(index="subject", columns="mode", values=list(PERSON_METRICS))
        if table.isna().any().any():
            raise ValueError("unpaired participant support in codec contrast")
        rng = np.random.default_rng(design["bootstrap_seed"])
        picks = rng.integers(len(table), size=(design["bootstrap_draws"], len(table)))
        for mode, metric in product(FROZEN[1:], PERSON_METRICS):
            ref, pulse = table[metric, "local"].to_numpy(), table[metric, mode].to_numpy()
            difference = ref - pulse
            low, high = np.quantile(difference[picks].mean(1), (0.025, 0.975))
            rows.append(dict(mapping=mapping, color=color, comparator="local", candidate=mode, metric=metric,
                             people=len(table), people_improved=int((difference > 0).sum()), local_mean=ref.mean(),
                             candidate_mean=pulse.mean(), mean_improvement=difference.mean(), low=low, high=high))
    return pd.DataFrame(rows)


def frozen_models(cfg):
    shape_path = source.ROOT / cfg["parent_codec"]
    factor_path = source.ROOT / cfg["parent_factorized"]
    shape_summary = json.loads(shape_path.read_text())
    factor_summary = json.loads(factor_path.read_text())
    shape_identity = [file_sha256(path) for path in (upstream.CONFIG, upstream.codec.__file__, upstream.__file__)]
    factor_identity = dict(config_sha256=file_sha256(factorized.CONFIG), runner_sha256=file_sha256(factorized.__file__),
                           model_source_sha256=file_sha256(factorized.model.__file__), predecessor_sha256=file_sha256(shape_path))
    task = cfg["codec"]["source_task"]
    if (shape_summary["status"] != "completed" or shape_summary["experiment"] != "TK-OPEN-HB-SHAPE-v2"
            or shape_summary["identities"] != shape_identity or shape_summary["canonical_units"][task] != UNIT
            or factor_summary["status"] != "completed" or factor_summary["experiment"] != "TK-OPEN-HB-FACTORIZED-v1"
            or factor_summary["identity"] != factor_identity):
        raise ValueError("frozen MA model summaries differ from the invoked implementation and data coordinate")
    provenance = shape_summary["coverage"][task]["training_provenance"]
    books, digests = {}, {}
    for seed in upstream.SEEDS:
        shape_fit = upstream.checkpoint_path(task, seed)
        factor_fit = factorized.fit_path(task, seed)
        if (file_sha256(shape_fit / "done.json") != shape_summary["training_receipts"][f"{task}/{seed}"]
                or file_sha256(factor_fit / "done.json") != factor_summary["files"][f"fits/{task}/{seed}/done.json"]):
            raise ValueError("frozen checkpoint fit receipt changed")
        fitted = upstream.get_fits(shape_fit, provenance)
        digest = file_sha256(shape_fit / "models.npz")
        expected = factorized.task_identity(factor_identity, digest, provenance["wave_sha256"], task, seed)
        split = factorized.read_fit(factor_fit, expected)
        if (fitted["local"].local.shape != (16, 40) or fitted["local"].coarse.shape != (0, 0)
                or any(fitted[name].coarse.shape != (64, 120) or fitted[name].local.shape != (4, 40) for name in FROZEN[1:3])
                or split.levels.shape != (16, 2) or split.amplitudes.shape != (4, 2) or split.shapes.shape != (16, 60, 2)):
            raise ValueError("frozen MA books differ from prespecified hard-code capacities")
        digests[str(seed)] = dict(multiscale_checkpoint=digest, factorized_checkpoint=file_sha256(factor_fit / "arrays.npz"))
        books[seed] = {arm: fitted[arm] for arm in FROZEN[:-1]} | {FROZEN[-1]: split}
    first = books[upstream.SEEDS[0]]["local"]
    for model in books.values():
        for name, state in model.items():
            if not np.array_equal(state.scale, first.scale) or (name != FROZEN[-1] and not np.array_equal(state.location, first.location)):
                raise ValueError("the frozen MA parents disagree on the train-only score coordinates")
    return books, first.location, first.scale, digests


def load_group(reader, subjects, workers):
    def one(subject):
        try:
            times, values, validity, sites, unit, events, record = reader(subject)
            if record["subject"] != subject or record["session"] != SESSION or record["task"] != TASK:
                raise ValueError("external record identity mismatch")
            times, values, validity = normalize_sites(times, values, validity, tuple(sites), unit)
            rows, clips = windows(subject, times, values, validity, active_starts(events))
            return rows, clips, record
        except (OSError, ValueError) as error:
            return unavailable(subject, f"{type(error).__name__}: {error}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(one, subjects))
    rows, arrays, records = zip(*result, strict=True)
    ledger = pd.concat(rows, ignore_index=True)
    clips = np.concatenate(arrays)
    if (len(ledger) != len(subjects) * len(SITES) * N_CLIPS or ledger.duplicated(["subject", "site", "clip"]).any()
            or len(clips) != ledger.status.eq("scored").sum()):
        raise ValueError("native source failed the fixed planned denominator and event/site pairing")
    return ledger, clips, dict(zip(subjects, records, strict=True))


def make_reader(adapter):
    def reader(subject):
        split = "calibration" if subject in CALIBRATION else "development"
        if subject not in (*CALIBRATION, *ASSESSMENT):
            raise ValueError("subject outside fixed public split")
        external = adapter.load_cmx_record(source.ROOT, subject, split=split, include_eeg=False)
        hb = external.fnirs
        measurement = hb.measurement
        pairs = tuple(hb.pair_names)
        if set(site for site, region in zip(pairs, hb.regions, strict=True) if region == "PFC") != set(SITES):
            raise ValueError("PFC device-template pair membership differs from the fixed geometry plan")
        start = float(external.events.loc[external.events.trial_type.eq("start"), "onset"].item())
        relative_recipe = (measurement["wavelengths_nm"] == [760, 850]
                           and measurement["source_detector_distance_cm"] == 3.0
                           and measurement["partial_pathlength_factor"] == 6.0
                           and measurement["output_unit"] == UNIT)
        if (not relative_recipe or measurement["producer_distance_mm"]["PFC"] != 35
                or measurement["baseline"]["kind"] != "per_record_optical_median"
                or measurement["baseline"]["seconds"] != [start - 5, start]):
            raise ValueError("released optical coordinates differ from the prescore clarification")
        native = normalize_sites(hb.timestamps_s, hb.values, hb.valid_mask, pairs, hb.unit)
        times, values, mask = matched_grid(*native)
        receipt = dict(subject=external.subject, session=SESSION, task=TASK, optical_unit=hb.unit,
                       relative_recipe_identity=relative_recipe, measurement=measurement, provenance=external.provenance)
        return times, values, mask, SITES, hb.unit, external.events, receipt

    return reader


def evaluation_frames(ledger, clips, books, mapping, source_scale, identity_recipe):
    fit_multipliers = np.asarray(mapping["multiplier"], np.float32)
    fit_offsets = np.asarray(mapping["offset"], np.float32)
    keys = ledger.loc[ledger.status.eq("scored"), ["subject", "session", "site", "clip"]].reset_index(drop=True)
    all_scores, arrays, displayed = [], {}, {}
    transforms = [("calibrated", fit_multipliers, fit_offsets)]
    if identity_recipe:
        transforms.append(("relative_recipe_identity", np.ones(2, np.float32), np.zeros(2, np.float32)))
    for coordinate, mul, offset in transforms:
        values = clips * mul + offset
        for (seed, models), mode in product(books.items(), FROZEN):
            model = models[mode]
            if mode == FROZEN[-1]:
                ids = model.encode(values, False)
                estimate = model.decode(ids, False)
            else:
                ids = model.encode(values)
                estimate = model.decode(ids)["full"]
            scored = metrics(values, estimate, source_scale, mul)
            if any(v.shape != (len(values), 2) or not np.isfinite(v).all() for v in scored.values()):
                raise ValueError(f"invalid matched-support {coordinate} / {mode} / {seed} predictions")
            all_scores.extend(keys.assign(mapping=coordinate, mode=mode, seed=seed, color=color,
                                          **{metric: data[:, j] for metric, data in scored.items()})
                              for j, color in enumerate(upstream.COLORS))
            arrays[f"{coordinate}_{mode}_{seed}"] = ids
            if coordinate == "calibrated" and seed == upstream.SEEDS[0]:
                displayed[mode] = (estimate - offset) / mul
    return pd.concat(all_scores, ignore_index=True), arrays, displayed


def render(ledger, clips, displayed, people):
    import matplotlib.pyplot as plt

    scores = np.square(displayed["local"] - clips).mean((1, 2))
    selected = (0, int(np.random.default_rng(637).integers(len(clips))), int(scores.argmax()))
    observed = ledger[ledger.status.eq("scored")].reset_index(drop=True)
    cases = observed.iloc[list(selected)].assign(case=["first", "seeded sample", "largest local error"])
    times = np.arange(N_SAMPLES) / RATE
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 8), layout="constrained")
    for (name, ix), row in zip(zip(cases.case, selected, strict=True), axes, strict=True):
        meta = observed.iloc[ix]
        for column, (color, ax) in enumerate(zip(upstream.COLORS, row, strict=True)):
            ax.plot(times, clips[ix, :, column], color="k", label="Measured")
            for method, label, style in (("local", "Local 2 s", "C1--"), ("whole_residual", "Whole 6 s + residual", "C0-"),
                                         ("shape_residual", "Shape-weighted 6 s + residual", "C2-."),
                                         ("factorized_fit_grid", "Level, amplitude and shape codes", "C4:")):
                ax.plot(times, displayed[method][ix, :, column], style, label=label)
            ax.set(title=f"{name} · {meta.subject} · {meta.site} · {color}", xlabel="Seconds in 6 s clip", ylabel="CMx relative Hb")
            ax.grid(alpha=0.17)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="outside lower center", frameon=False)
    fig.suptitle("CMx mental arithmetic · frozen MA codec replay\nCalibrated and inverted to CMx units · panel-specific scales")
    fig.savefig(OUTPUT / "waveforms.png", dpi=220)
    plt.close(fig)
    cases.to_csv(OUTPUT / "cases.csv", index=False)

    main = people[people.mapping.eq("calibrated")].groupby(["subject", "mode"], as_index=False).centered_nmse.mean()
    main = main.pivot(index="subject", columns="mode", values="centered_nmse")
    effects = main["local"] - main["whole_residual"]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.bar(effects.index, effects, color=np.where(effects > 0, "#316B65", "#B05B40"))
    ax.axhline(0, color=".3", linewidth=0.8)
    ax.tick_params(axis="x", labelrotation=45)
    ax.set(ylabel="Local minus whole-clip centered MSE / source train variance",
           title="CMx transfer · paired two-color difference · positive favors whole-clip coding")
    fig.savefig(OUTPUT / "people_effects.png", dpi=220)
    plt.close(fig)


def prepare():
    cfg = config()
    manifest = source.DATA / "source_manifest.json"
    checksum = file_sha256(manifest)
    raw = json.loads(manifest.read_text())
    receipt = json.loads((source.OUT / "summary.json").read_text())
    if (checksum != RELEASE_SHA or receipt["source_manifest_sha256"] != checksum or raw["status"] != "completed"
            or raw["source_contract_sha256"] != file_sha256(source.CONFIG)
            or raw["session"] != SESSION or raw["task"] != TASK
            or tuple(raw["optical_people"]) != (*CALIBRATION, *ASSESSMENT)):
        raise ValueError("the acquired public optical cohort does not match the preregistered manifest")
    lineage = dict(protocol_sha256=file_sha256(CONFIG), release_manifest_sha256=checksum,
                   codec_summary_sha256=file_sha256(source.ROOT / cfg["parent_codec"]),
                   factorized_summary_sha256=file_sha256(source.ROOT / cfg["parent_factorized"]))
    target = OUTPUT / "plan.json"
    plan = dict(status="planned", identity=lineage, expected_calibration_people=list(CALIBRATION),
                expected_assessment_people=list(ASSESSMENT), sites=list(SITES), slots=N_CLIPS,
                expected_calibration_clips=len(CALIBRATION) * len(SITES) * N_CLIPS,
                expected_assessment_clips=len(ASSESSMENT) * len(SITES) * N_CLIPS)
    if target.exists():
        if json.loads(target.read_text()) != plan:
            raise ValueError("the pre-waveform CMx codec plan changed")
    else:
        source.atomic_json(target, plan)
    return cfg, plan


def support_summary(ledger):
    good = ledger[ledger.status.eq("scored")]
    return dict(planned_people=ledger.subject.nunique(), scored_people=good.subject.nunique(),
                planned_clips=len(ledger), scored_clips=len(good), terminal_reasons=ledger.status.value_counts().to_dict(),
                per_person=ledger.groupby(["subject", "status"]).size().unstack(fill_value=0).to_dict("index"))


def assess(workers):
    os.environ.setdefault("MPLBACKEND", "Agg")
    with owner_lock(OUTPUT), threadpool_limits(limits=1):
        start = time.monotonic()
        cfg, plan = prepare()
        optical = coordinate()
        from src.data import unified_physiology as adapter
        from src.data import cmx7_mm as native_adapter

        identity = dict(plan["identity"], runner_sha256=file_sha256(__file__), adapter_sha256=file_sha256(adapter.__file__),
                        native_adapter_sha256=file_sha256(native_adapter.__file__), coordinate_clarification_sha256=file_sha256(COORDINATE))
        summary_path = OUTPUT / "summary.json"
        if summary_path.exists():
            done = json.loads(summary_path.read_text())
            if done["identity"] != identity or any(file_sha256(OUTPUT / fn) != dig for fn, dig in done["files"].items()):
                raise ValueError("completed CMx codec evidence differs from its saved identity")
            return
        books, location, scale, lineages = frozen_models(cfg)
        preprocessing = OUTPUT / "preprocessing.json"
        method = dict(optical, leakage_scope="offline recording, no future or causal prediction claim")
        if preprocessing.exists() and json.loads(preprocessing.read_text()) != method:
            raise ValueError("fixed input filtering and resampling specification changed")
        if not preprocessing.exists():
            source.atomic_json(preprocessing, method)
        reader = make_reader(adapter)
        fit, fit_clips, calibration_records = load_group(reader, CALIBRATION, workers)
        fit.to_csv(OUTPUT / "calibration_support.csv", index=False)
        source.atomic_json(OUTPUT / "calibration_records.json", calibration_records)
        support = fit[fit.status.eq("scored")]
        transform = fit_affine(support, fit_clips, location, scale)
        calibration = dict(identity=identity, transform=transform, support=support_summary(fit))
        saved = OUTPUT / "calibration.json"
        if saved.exists() and json.loads(saved.read_text()) != calibration:
            raise ValueError("calibration changed after it was frozen")
        if not saved.exists():
            source.atomic_json(saved, calibration)
        calibration_checksum = file_sha256(saved)
        print(f"calibration frozen with {len(fit_clips)}/{len(fit)} clips, {support.subject.nunique()} people; {time.monotonic() - start:.2f}s", flush=True)
        held, held_clips, held_records = load_group(reader, ASSESSMENT, workers)
        held.to_csv(OUTPUT / "assessment_support.csv", index=False)
        source.atomic_json(OUTPUT / "assessment_records.json", held_records)
        if file_sha256(saved) != calibration_checksum:
            raise ValueError("affine calibration changed during held development")
        valid_subjects = held.loc[held.status.eq("scored"), "subject"].unique()
        print(f"held paired support {len(held_clips)}/{len(held)} clips, {len(valid_subjects)} people; {time.monotonic() - start:.2f}s", flush=True)
        identity_recipe = bool(len(valid_subjects) and all(held_records[sub].get("relative_recipe_identity", False)
                                                            for sub in valid_subjects))
        files = ["plan.json", "preprocessing.json", "calibration_support.csv", "calibration_records.json", "calibration.json",
                 "assessment_support.csv", "assessment_records.json"]
        result = dict(experiment=cfg["experiment_id"], identity=identity, source_models=lineages,
                      calibration_sha256=calibration_checksum, assessed=support_summary(held),
                      source_train_sd=scale.tolist(), relative_recipe_identity_sensitivity=identity_recipe,
                      elapsed_s=time.monotonic() - start)
        if len(held_clips):
            available = held[held.status.eq("scored")]
            keys = available[["subject", "site", "clip"]].to_numpy(dtype=str)
            save_npz_atomic(OUTPUT / "assessment_clips.npz", key=keys, measured=held_clips,
                            calibration_sha256=np.asarray(calibration_checksum))
            scores, replay, displayed = evaluation_frames(held, held_clips, books, transform, scale, identity_recipe)
            people = person_means(scores)
            effects = contrasts(people, cfg["evaluation"])
            primary = effects.query("mapping == 'calibrated' & candidate == 'whole_residual' & color == 'mean_HbO_HbR' & metric == 'centered_nmse'")
            if len(primary) != 1:
                raise ValueError("registered CMx codec primary is ambiguous")
            people.to_csv(OUTPUT / "people.csv", index=False)
            effects.to_csv(OUTPUT / "contrasts.csv", index=False)
            scores.to_csv(OUTPUT / "clip_metrics.csv.gz", index=False)
            save_npz_atomic(OUTPUT / "replay.npz", key=keys, **replay)
            render(held, held_clips, displayed, people)
            files.extend(("people.csv", "contrasts.csv", "clip_metrics.csv.gz", "cases.csv", "replay.npz", "assessment_clips.npz",
                          "waveforms.png", "people_effects.png"))
            result.update(primary=primary.iloc[0].to_dict(), supports_replication_direction=bool(primary.low.iloc[0] > 0),
                          status="completed")
        else:
            result.update(status="completed_no_scored_support", primary=None, supports_replication_direction=False)
        result.update(files={fn: file_sha256(OUTPUT / fn) for fn in files}, elapsed_s=time.monotonic() - start)
        source.atomic_json(summary_path, result)
        print(json.dumps({k: result[k] for k in ("status", "elapsed_s", "primary")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "assess"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.stage == "plan":
        with owner_lock(OUTPUT):
            _, planned = prepare()
        print(json.dumps(planned, indent=2))
    else:
        assess(args.workers)
