"""REFED train-only cross-person, cross-film screen on the retained fixed four sites."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import yaml

from run_dual_component_tokenizer import owner_lock
from src.data.dual_component_tokenizer import base_tokenizer_training_data, masked_observation_features
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_refed_stimulus_v2.yaml"
ENDPOINTS = ("complement", "stimulus_timing")
ARMS = ("aligned", "template", "shifted_minus6", "shifted_plus6", "wrong_site", "wrong_film")
COLORS = ("HbO", "HbR")


def read_config(path):
    cfg = yaml.safe_load(path.read_text())
    inputs = cfg["inputs"]
    if (cfg["scope"] != dict(datasets=["refed"], splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
            or (len(inputs["people"]), inputs["films"], inputs["seconds"], inputs["slot_seconds"], inputs["start"]) != (19, 15, 30, 2, 0)
            or inputs["eeg"] != ["F5", "F6", "PO5", "PO6"] or inputs["hb"] != ["CH44", "CH42", "CH18", "CH2"]
            or cfg["fit"]["wrong_site"] != [1, 0, 3, 2] or cfg["fit"]["reference_arms"] != list(ARMS[1:])
            or (cfg["fit"]["people_folds"], cfg["fit"]["film_folds"]) != (3, 3)
            or cfg["target"]["hidden_slots"] != list(range(3, 12))
            or cfg["gate"] != dict(minimum_nmse_reduction_each=.02, minimum_positive_people_fraction_each=.75, require_positive_each_film_fold=True)):
        raise ValueError("REFED first-window identity, split, support or gate changed")
    return cfg


def plan(cfg):
    spec = cfg["inputs"]
    for key in ("panel", "film_metadata", "flags"):
        if file_sha256(ROOT / spec[key]) != spec[key + "_sha256"]:
            raise ValueError(f"registered {key} changed")
    panel = pd.read_csv(ROOT / spec["panel"], dtype={"subject": str})
    if not panel.split.eq("train").all():
        raise ValueError("the retained panel must be train only")
    panel = panel[panel.dataset.eq("refed") & panel.start.eq(0) & panel.eeg_start.eq(0) & panel.hb_start.eq(0)].copy()
    film = pd.read_csv(ROOT / spec["film_metadata"], skipinitialspace=True).sort_values("video_id")
    film["record"] = "video_" + film.video_id.astype(str)
    emotion, names = pd.factorize(film.TargetedEmotion, sort=True)
    film["category"] = emotion
    if (len(film) != 15 or not film.record.is_unique or sorted(np.bincount(emotion)) != [3] * 5
            or not panel.status.eq("complete").all() or panel.duplicated(["subject", "record"]).any()
            or set(zip(panel.subject, panel.record)) != {(p, f) for p in spec["people"] for f in film.record}
            or not panel.eeg_sites.eq("|".join(spec["eeg"])).all() or not panel.hb_sites.eq("|".join(spec["hb"])).all()):
        raise ValueError("complete frozen train people × video and four positions are required before arrays")
    people = spec["people"]
    panel = panel.set_index(["subject", "record"]).loc[pd.MultiIndex.from_product([people, film.record])].reset_index()
    flags = pd.read_csv(ROOT / spec["flags"], dtype={"sub_id": str}).set_index("sub_id")
    flags = flags.loc[people, ["ch-" + name[2:] for name in spec["hb"]]]
    flag1 = flags.eq(1).all(axis=1).to_numpy()
    if len(flags) != len(people) or flag1.sum() != 16 or not flags.isin([0, 1]).all().all():
        raise ValueError("REFED flag metadata changed")
    person_fold = np.empty(len(people), int)
    person_fold[np.random.default_rng(cfg["fit"]["person_seed"]).permutation(len(people))] = np.arange(len(people)) % 3
    film_fold = np.empty(len(film), int)
    rng = np.random.default_rng(cfg["fit"]["film_seed"])
    for category in np.unique(emotion):
        film_fold[rng.permutation(np.flatnonzero(emotion == category))] = np.arange(3)
    if min(np.bincount(person_fold[flag1])) < 3:
        raise ValueError("too few flag1 observations in a frozen cohort")
    panel["person_fold"] = np.repeat(person_fold, len(film))
    panel["film_fold"] = np.tile(film_fold, len(people))
    panel["flag1_all_sites"] = np.repeat(flag1, len(film))
    return panel, film, dict(people=people, films=film.record.tolist(), emotion=emotion, emotion_names=names.tolist(),
                             person_fold=person_fold, film_fold=film_fold, flag1=flag1)


def measurement(cfg, panel):
    """Mmap only selected X and observation validity in the sealed train manifest."""
    source = yaml.safe_load((ROOT / cfg["inputs"]["g0"]).read_text())
    manifest, *_ = base_tokenizer_training_data(source, ROOT, recorded_root=ROOT)
    source_contract = yaml.safe_load((ROOT / source["data"]["contract"]).read_text())
    coordinate_path = ROOT / source_contract["data"]["source_ssm"] / "coordinates.json"
    coordinate = json.loads(coordinate_path.read_text())["individual"]
    people = cfg["inputs"]["people"]
    factors = {p: float(coordinate[f"refed__{p}"]["hb_factor"]) for p in people}
    if not all(np.isfinite(v) and v > 0 for v in factors.values()):
        raise ValueError("positive inverse Hb factors required")
    eligible = [r for r in manifest["rows"] if r["dataset"] == "refed" and r["split"] == "train"
                and r["subject"] in people and r["native_start_sample"] == 0]
    rows = {(r["parent"], r["modality"]): r for r in eligible}
    jobs = []
    for window in panel.itertuples():
        for mod, rate, colors, unit in (("eeg", 200, 1, "unknown_REFED_EEG_export"),
                                        ("hb", 10, 2, "subject_normalized_Hb")):
            row = rows[(window.parent, mod)]
            names = cfg["inputs"][mod]
            columns = [row["positions"].index(name) for name in names]
            support = {v["start_s"]: set(v["positions"]) for v in row["inputs"]["score"]}
            folder = Path(row["folder"])
            paths = tuple(folder / f"{name}.npy" for name in ("x", "observation_valid"))
            if ((row["subject"], row["record"], row["rate"], row["source_unit"]) != (window.subject, window.record, rate, unit)
                    or not set(columns).issubset(support[0]) or not all(p.resolve().parent == folder.resolve() for p in paths)):
                raise ValueError("time, raw coordinate or approved positions changed before reading")
            jobs.append((mod, rate, colors, columns, paths, factors[window.subject] if mod == "hb" else 1.))
    out = {"eeg": [], "hb": []}
    for mod, rate, colors, columns, paths, factor in jobs:
        signal, valid = (np.load(p, mmap_mode="r", allow_pickle=False)[:30 * rate, columns, :] for p in paths)
        if signal.shape != (30 * rate, 4, colors) or valid.dtype != bool or not valid.all() or not np.isfinite(signal).all():
            raise ValueError("complete measured values withdrawn from a frozen first window")
        out[mod].append(signal.astype(np.float64).transpose(1, 0, 2).reshape(4, 15, 2 * rate, colors) / factor)
    sizes = len(people), cfg["inputs"]["films"]
    eeg, hb = (np.stack(out[m]) for m in ("eeg", "hb"))
    eeg_features = masked_observation_features(eeg, "eeg", 200).reshape(*sizes, 4, 15, 8)
    hb_wave = hb.reshape(*sizes, 4, 15, 20, 2)
    identity = dict(panel_sha256=cfg["inputs"]["panel_sha256"], g0_data_run=source["data"]["run"],
                    g0_manifest_sha256=file_sha256(ROOT / source["data"]["run"] / "cache/manifest.json"),
                    source_hb_coordinates_sha256=file_sha256(coordinate_path), pairs=len(panel),
                    fit_or_teacher_arrays_opened=0, dataset="refed", split="train")
    return eeg_features, hb_wave, identity


def slope(wave, hz):
    t = (np.arange(wave.shape[-2]) - (wave.shape[-2] - 1) / 2) / hz
    return np.einsum("...tc,t->...c", wave, t) / (t @ t)


def hb_attributes(hb, center):
    first = hb[..., :3, :, :].reshape(*hb.shape[:3], 60, 2)
    last = hb[..., 12:, :, :].reshape(*hb.shape[:3], 60, 2)
    first_level, last_level = first.mean(-2), last.mean(-2)
    edges = np.concatenate((first_level, last_level, slope(first, 10), slope(last, 10), (last_level - first_level) / 24), -1)
    edges = np.repeat(edges[..., None, :], len(center), axis=-2)
    slopes = slope(hb, 10)
    donors = np.concatenate((hb.mean(-2), slopes), axis=-1)
    return slopes[..., center, :], donors, edges


def alternative_films(emotion, available, query):
    alternatives = []
    for film in query:
        same = available[(emotion[available] == emotion[film]) & (available != film)]
        after = same[same > film]
        alternatives.append(after[0] if len(after) else same[0])
    return np.array(alternatives)


def source_variants(source, film_ids, eligible_wrong, emotion, center, mirror):
    return dict(aligned=source[:, film_ids][..., center, :],
                shifted_minus6=source[:, film_ids][..., center - 3, :],
                shifted_plus6=source[:, film_ids][..., center + 3, :],
                wrong_site=source[:, film_ids][:, :, mirror][:, :, :, center],
                wrong_film=source[:, alternative_films(emotion, eligible_wrong, film_ids)][..., center, :])


def average_cohort(values, fit, donor, target):
    measured_fit = values[fit]
    fit_peers = (measured_fit.sum(0) - measured_fit) / (len(fit) - 1)
    target_peers = np.repeat(values[donor].mean(0, keepdims=True), len(target), axis=0)
    return fit_peers, target_peers


def phase_residuals(fitted, query, fit_category, query_category):
    # Arrays are [person, film, site, slot, feature]; time and location remain indexed.
    phase = np.stack([fitted[:, fit_category == k].mean((0, 1)) for k in range(5)])
    return fitted - phase[fit_category], query - phase[query_category], phase[query_category]


def fit_scored(features, outcome, queries, alpha):
    """Fixed ridge at one sensor. Fit all scaling inside the current training block."""
    x = features.reshape(-1, features.shape[-1])
    y = outcome.reshape(-1, 2)
    center, spread = x.mean(0), x.std(0)
    spread[spread <= 1e-12] = 1
    model = Ridge(alpha=len(x) * alpha).fit((x - center) / spread, y)
    preds = []
    for a in queries:
        p = model.predict((a.reshape(-1, x.shape[1]) - center) / spread)
        preds.append(p.reshape(*a.shape[:-1], 2))
    return preds


def run_screen(eeg, hb, meta, cfg, restrict_flag=False):
    fit_spec = cfg["fit"]
    center = np.array(cfg["target"]["hidden_slots"])
    outcome, donor_hb, edges = hb_attributes(hb, center)
    emotion, subject_fold, film_fold, flag1 = (meta[k] for k in ("emotion", "person_fold", "film_fold", "flag1"))
    good = flag1 if restrict_flag else np.ones(len(subject_fold), bool)
    entire = np.arange(len(emotion))
    store = {k: np.full((*outcome.shape, len(ARMS)), np.nan) for k in ENDPOINTS}
    replay = {k: np.full((*outcome.shape, len(ARMS) - 2), np.nan) for k in ENDPOINTS}
    variance = np.full_like(outcome, np.nan)
    peer_eeg = np.full((*outcome.shape[:-1], eeg.shape[-1]), np.nan)
    for held in range(3):
        target, donor, fit = (np.flatnonzero((subject_fold == ((held + shift) % 3)) & good) for shift in range(3))
        if len(set(fit) | set(donor) | set(target)) != good.sum() or min(len(fit), len(donor), len(target)) < 3:
            raise ValueError("disjoint fit, donor and target cohorts required")
        fit_eeg, query_eeg = average_cohort(eeg, fit, donor, target)
        fit_hb, query_hb = average_cohort(donor_hb, fit, donor, target)
        for held_film in range(3):
            use, hold = entire[film_fold != held_film], entire[film_fold == held_film]
            fit_category, query_category = emotion[use], emotion[hold]
            yfit = outcome[np.ix_(fit, use)]
            yr, _, baseline = phase_residuals(yfit, outcome[np.ix_(target, hold)], fit_category, query_category)
            variance[np.ix_(target, hold)] = yfit.var(axis=(0, 1, 3), keepdims=True)
            hbfit = np.concatenate((fit_hb[:, use][..., center, :], edges[np.ix_(fit, use)]), -1)
            hbquery = np.concatenate((query_hb[:, hold][..., center, :], edges[np.ix_(target, hold)]), -1)
            fit_src = source_variants(fit_eeg, use, use, emotion, center, fit_spec["wrong_site"])
            query_src = source_variants(query_eeg, hold, entire, emotion, center, fit_spec["wrong_site"])
            peer_eeg[np.ix_(target, hold)] = query_src["aligned"]
            true_phase = phase_residuals(fit_src["aligned"], query_src["aligned"], fit_category, query_category)[2]
            replay_src = {arm: query_src[arm] - true_phase for arm in ARMS[2:]}
            for arm in fit_src:
                fit_src[arm], query_src[arm], _ = phase_residuals(fit_src[arm], query_src[arm], fit_category, query_category)
            for endpoint in ENDPOINTS:
                cfit, cquery = (hbfit, hbquery) if endpoint == "complement" else (hbfit[..., :0], hbquery[..., :0])
                for site in range(4):
                    for arm_index, arm in enumerate(ARMS):
                        if arm == "template" and endpoint == "stimulus_timing":
                            prediction = np.broadcast_to(baseline[:, site], (len(target), len(hold), len(center), 2))
                        else:
                            x = cfit if arm == "template" else np.concatenate((cfit, fit_src[arm]), -1)
                            query = cquery if arm == "template" else np.concatenate((cquery, query_src[arm]), -1)
                            counterfactuals = [np.concatenate((cquery, replay_src[a]), -1)[:, :, site] for a in ARMS[2:]] if arm == "aligned" else []
                            prediction, *replays = fit_scored(x[:, :, site], yr[:, :, site], [query[:, :, site], *counterfactuals],
                                                               fit_spec["ridge_alpha_per_training_cell"])
                            prediction += baseline[:, site]
                            for i, alternate in enumerate(replays):
                                replay[endpoint][target[:, None], hold, site, :, :, i] = alternate + baseline[:, site]
                        store[endpoint][target[:, None], hold, site, :, :, arm_index] = prediction
    if not np.all(variance[good] > 0) or not all(np.isfinite(v[good]).all() for v in [peer_eeg, *store.values(), *replay.values()]):
        raise ValueError("all authorized person-film folds need finite positive score support")
    return outcome, store, replay, variance, good, peer_eeg


def evidence(results, meta, cfg):
    y, predictions, replay, variance, good, _ = results
    rng = np.random.default_rng(cfg["fit"]["bootstrap_seed"])
    draws = cfg["fit"]["bootstrap_draws"]
    people, films = good.sum(), y.shape[1]
    i = rng.integers(people, size=(draws, people, 1))
    j = rng.integers(films, size=(draws, 1, films))
    metrics, person_table, film_table = {}, [], []
    for endpoint, p in predictions.items():
        errors = np.square(p[good] - y[good, ..., None])
        squared = errors / variance[good, ..., None]
        nmse = squared.mean(axis=(2, 3, 4))
        deltas = nmse[..., 1:] - nmse[..., :1]
        replay_loss = (np.square(replay[endpoint][good] - y[good, ..., None]) / variance[good, ..., None]).mean((2, 3, 4))
        rmse = np.sqrt(errors.mean((0, 1, 2, 3)))
        details = []
        for k, arm in enumerate(ARMS[1:]):
            val = deltas[..., k]
            person, film = val.mean(1), val.mean(0)
            per_film_fold = [float(film[meta["film_fold"] == f].mean()) for f in range(3)]
            per_person_fold = [float(person[meta["person_fold"][good] == f].mean()) for f in range(3)]
            fraction = float(np.mean(person > 0))
            gap = float(val.mean())
            interval = np.quantile(val[i, j].mean((1, 2)), [.025, .975]).tolist()
            passed = (gap >= cfg["gate"]["minimum_nmse_reduction_each"]
                      and fraction >= cfg["gate"]["minimum_positive_people_fraction_each"]
                      and min(per_film_fold) > 0)
            details.append(dict(reference=arm, delta_nmse=gap, positive_people=int((person > 0).sum()),
                                positive_people_fraction=fraction, positive_films=int((film > 0).sum()),
                                by_person_fold=per_person_fold, by_film_fold=per_film_fold, crossed_bootstrap_95=interval,
                                passed=passed, same_fit_replay_delta=float((replay_loss[..., k - 1] - nmse[..., 0]).mean()) if k else None))
            person_table += [dict(endpoint=endpoint, reference=arm, subject=s, delta_nmse=d)
                             for s, d in zip(np.array(meta["people"])[good], person, strict=True)]
            film_table += [dict(endpoint=endpoint, reference=arm, film=f, delta_nmse=d)
                           for f, d in zip(meta["films"], film, strict=True)]
        metrics[endpoint] = dict(passed=all(r["passed"] for r in details), references=details,
                                 arm_nmse=dict(zip(ARMS, nmse.mean((0, 1)).tolist(), strict=True)),
                                 arm_original_rmse={arm: dict(zip(COLORS, rmse[:, a].tolist(), strict=True)) for a, arm in enumerate(ARMS)},
                                 people=int(people), films=films, person_film_pairs=int(people * films))
    return metrics, person_table, film_table


def synthetic(cfg, meta):
    rng = np.random.default_rng(4142)
    count = len(meta["people"]), len(meta["films"]), 4, 15
    feature = rng.normal(size=(*count[1:], 8))
    eeg = feature[None] + .05 * rng.normal(size=(*count, 8))
    shared = feature[..., 2] + .3 * feature[..., 5]
    noise = .6 * rng.normal(size=(*count, 2))
    phase = .3 * np.sin(np.arange(15) / 2)[:, None] * (1 + meta["emotion"][:, None, None, None] / 4)
    t = (np.arange(20) - 9.5) / 10
    reports = {}
    for label, dose in [("positive", 1.), ("zero", 0.)]:
        slopes = dose * np.stack((shared, -.8 * shared), -1)[None] + noise + phase
        hb = slopes[..., None, :] * t[:, None]
        results = run_screen(eeg, hb, meta, cfg)
        reports[label], *_ = evidence(results, meta, cfg)
    passed = all(reports["positive"][e]["passed"] and not reports["zero"][e]["passed"] for e in ENDPOINTS)
    return dict(status="passed" if passed else "failed", controls=reports,
                measured_arrays_opened=0, panel_layout=[*count, 20, 2])


def write_predictions(path, meta, cfg, results):
    y, p, replay, variance, good, _ = results
    axes = [np.array(meta["people"])[good], meta["films"], cfg["inputs"]["hb"], cfg["target"]["hidden_slots"], COLORS]
    base = pd.MultiIndex.from_product(axes, names=["subject", "film", "hb_site", "slot", "color"]).to_frame(index=False)
    base["measured_slope"] = y[good].ravel()
    base["fit_variance"] = variance[good].ravel()
    for endpoint in ENDPOINTS:
        for a, arm in enumerate(ARMS):
            base[f"{endpoint}_{arm}"] = p[endpoint][good, ..., a].ravel()
        for a, arm in enumerate(ARMS[2:]):
            base[f"{endpoint}_replay_{arm}"] = replay[endpoint][good, ..., a].ravel()
    base.to_csv(path, index=False, compression="gzip")


def draw_cases(out, results, hb, meta, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y, p, replays, variance, _, peer_eeg = results
    se = np.square(p["complement"] - y[..., None]) / variance[..., None]
    gap = (se[..., 1] - se[..., 0]).mean((2, 3, 4))
    worst = np.unravel_index(np.argmin(gap), gap.shape)
    rng = np.random.default_rng(cfg["fit"]["cases_seed"])
    random = next(ix for i in rng.permutation(gap.size) if (ix := np.unravel_index(i, gap.shape)) not in ((0, 0), worst))
    choices = [("Fixed", (0, 0)), ("Random", random), ("Worst template contrast", worst)]
    time_s = np.arange(300) / 10
    slot = np.array(cfg["target"]["hidden_slots"]) * 2 + 1
    fig, axes = plt.subplots(3, 4, figsize=(17, 9), layout="constrained")
    saved = []
    for ax, (kind, (pr, vi)) in zip(axes, choices, strict=True):
        source = peer_eeg[pr, vi, 0]
        donor = meta["person_fold"] == ((meta["person_fold"][pr] + 1) % 3)
        caption = f"{kind} | person {meta['people'][pr]} | {meta['films'][vi]}"
        ax[0].plot(slot, source[:, 2], marker=".", color="#693b84")
        ax[0].set(title=caption, ylabel="Donor F5 log₁₀ alpha power", xlabel="Video time (s)")
        for color, plot in enumerate(ax[1:3]):
            plot.axvspan(6, 24, alpha=.11, color="#e9a229", label="Hidden in target")
            plot.plot(time_s, hb[pr, vi, 0, ..., color].ravel(), color="#333333", label="Measured target X")
            plot.set(xlabel="Video time (s)", ylabel="Released relative unit", title=f"CH44 {COLORS[color]}")
        ax[1].legend(loc="best", fontsize=8)
        color = 0
        ax[3].plot(slot, y[pr, vi, 0, :, color], color="#333333", label="Measured")
        ax[3].plot(slot, p["complement"][pr, vi, 0, :, color, 1], color="#1f77b4", label="Hb template + edges")
        ax[3].plot(slot, p["complement"][pr, vi, 0, :, color, 0], color="#d14d35", label="+ aligned EEG")
        ax[3].plot(slot, replays["complement"][pr, vi, 0, :, color, 0], color="#548a4e", ls="--", label="Same model, EEG −6 s")
        ax[3].set(xlabel="Video time (s)", ylabel="Released relative unit/s", title=f"CH44 HbO held slope | ΔNMSE {gap[pr, vi]:+.3f}")
        ax[3].legend(loc="best", fontsize=8)
        saved.append(dict(case=kind, subject=meta["people"][pr], film=meta["films"][vi],
                          donors=np.array(meta["people"])[donor].tolist(), delta_nmse=float(gap[pr, vi])))
    fig.savefig(out / "cases.png", dpi=140)
    plt.close(fig)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["plan", "synthetic", "measured"])
    args = parser.parse_args()
    began = time.monotonic()
    cfg = read_config(CONFIG)
    out = ROOT / cfg["output"]
    panel, _, meta = plan(cfg)
    identity = {"config_sha256": file_sha256(CONFIG), "implementation_sha256": file_sha256(__file__)}
    with owner_lock(out, args.phase), threadpool_limits(limits=1):
        if args.phase == "plan":
            write_json(out / "resolved_config.json", cfg)
            panel.to_csv(out / "panel.csv", index=False)
            write_json(out / "plan.json", dict(**identity, **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in meta.items()},
                                               arrays_opened=0, selected_first_windows=len(panel)))
            return
        frozen = json.loads((out / "plan.json").read_text())
        if any(frozen[k] != v for k, v in identity.items()):
            raise ValueError("resolve the new version before any synthetic or measured run")
        if args.phase == "synthetic":
            result = synthetic(cfg, meta)
            write_json(out / "synthetic.json", dict(**identity, **result))
            if result["status"] != "passed":
                raise ValueError("synthetic controls have not passed")
            return
        raw = json.loads((out / "synthetic.json").read_text())
        if raw["status"] != "passed" or any(raw[k] != v for k, v in identity.items()) or (out / "summary.json").exists():
            raise ValueError("frozen synthetic validation and fresh output required")
        try:
            eeg, hb, source = measurement(cfg, panel)
            columns = ["endpoint", "reference", "subject", "delta_nmse"]
            matched, cases = {}, []
            for label, flag_only in [("all", False), ("flag1", True)]:
                results = run_screen(eeg, hb, meta, cfg, restrict_flag=flag_only)
                matched[label], people, films = evidence(results, meta, cfg)
                pd.DataFrame.from_records(people, columns=columns).to_csv(out / f"people_{label}.csv", index=False)
                pd.DataFrame(films).to_csv(out / f"films_{label}.csv", index=False)
                write_predictions(out / f"predictions_{label}.csv.gz", meta, cfg, results)
                if not flag_only:
                    cases = draw_cases(out, results, hb, meta, cfg)
                    save_npz_atomic(out / "case_evidence.npz", held_donor_eeg=results[-1])
            promoted = [k for k, v in matched["all"].items() if v["passed"]]
            write_json(out / "summary.json", dict(status="completed", **identity, source=source, matched=matched,
                                                  cases=cases, promoted=promoted, independently_trained_parents=0,
                                                  test_or_validation_opened=False, seconds=time.monotonic() - began,
                                                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
            print(f"REFED completed, promoted endpoints: {promoted}")
        except Exception as failure:
            write_json(out / "failure.json", dict(status="failed", **identity, error=repr(failure), seconds=time.monotonic() - began))
            raise


if __name__ == "__main__":
    main()
