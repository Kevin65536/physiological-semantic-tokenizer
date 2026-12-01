"""Train all-native geometry and substitution controls for a local Hb measurement contrast."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import GroupKFold
import yaml

import run_all_channel_span as native
import score_four_stream_session_response as response
import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


DEFAULT = fixed.CONFIG.with_name("open_native_coupling_v1.yaml")
SUITE = fixed.ROOT / "experiments/runs/physiology_semantic_tokenizer"
SOURCE = SUITE / "four_stream_iteration/20261201_v3/native_spatial"
OUTPUT = SUITE / "open_research/20261201_v4/native_coupling"
TASK = "mental_arithmetic"
MODELS = ("hb", "near", "distant", "invariant", "native_ordered", "near_donor", "ordered_donor")


def configuration(path):
    cfg = yaml.safe_load(path.read_text())
    t = cfg["target"]
    features = cfg["source_features"]
    s = cfg["selection"]
    if (cfg["experiment_id"] != "TK-OPEN-NATIVE-COUPLING-v1" or cfg["task"] != TASK
            or (fixed.ROOT / cfg["source"]).resolve() != SOURCE or (fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
            or t != dict(local="FpzAFz", posterior=["OzPOz", "OzO1", "OzO2"], colors=["HbO", "HbR"],
                         baseline_slots=[0, 2], outcome_slots=[6, 10], unit="relative_Hb_repo_approximation",
                         no_shared_optodes=True)
            or features != dict(eeg_slots=[2, 6], hb_slots=[0, 6], degree=4, view="template normalized unit chord")
            or s["person_folds"] != 3 or s["inner_folds"] != 2 or s["source_weight"][0] != 0
            or min(s["alpha"]) <= 0 or s["bootstrap_draws"] < 1000
            or s["min_nmse_reduction"] <= 0 or not .5 < s["positive_people_fraction"] <= 1):
        raise ValueError("new study requires the exact admitted native training-only contract")
    fixed.validate()
    native.check()
    return cfg


def source_data(cfg):
    quote = json.loads((SOURCE / "summary.json").read_text())
    checked = json.loads((SOURCE / "verification.json").read_text())
    provenance = json.loads((SOURCE / "identity.json").read_text())
    parents = provenance["parent"]
    if (quote["status"] != "completed" or checked["status"] != "passed"
            or checked["geometry"]["train"]["sensors_per_modality"] != [30, 36]
            or parents["ledger"] != file_sha256(native.PARENT / "events.csv")
            or parents["cache_verification"] != file_sha256(native.CACHE / "verification.json")):
        raise ValueError("verified all-native feature receipt")
    panel = native.Panel("train", fixed.base.read(fixed.PANEL_DIR / "panel.json")["gains"], task=TASK)
    ledger = fixed.ledger()
    rows = ledger.loc[ledger.split.eq("train") & ledger.task.eq(TASK)]
    if len(rows) != quote["train_events"] or not np.array_equal(rows.id, panel.meta.id):
        raise ValueError("unexpected training panel support")
    locations = pd.Series(np.arange(len(rows)), index=rows.index)
    rows = rows.assign(donor_index=rows.donor.map(locations).fillna(-1).astype(int)).reset_index(drop=True)
    if set(rows.split) != {"train"} or set(rows.dataset) != {"eeg_fnirs_single_trial"}:
        raise ValueError("invalid native cohort or protected boundary")
    archive = SOURCE / "train_native.npz"
    with np.load(archive, allow_pickle=False) as saved:
        if (json.loads(saved["identity"].item()) != provenance or not np.array_equal(saved["ids"], rows.id)):
            raise ValueError("prepared native measurement lineage")
        voltage, hb = saved["raw0"], saved["raw1"]
        valid_eeg, valid_hb = saved["valid0"], saved["valid1"]
        eeg_xyz, hb_xyz = saved["xyz0"], saved["xyz1"]
    geometries = {}
    for row in panel.meta.drop_duplicates(["dataset", "subject", "record"]).itertuples():
        join = "|".join((row.dataset, row.subject, row.record))
        layout = panel.layouts[join]
        rec = panel.reader.records[join]
        names = [name + "_HbO" for name in layout["names"][1]]
        geometry = panel.reader.geometry.for_channels(record=rec, modality="fnirs", channel_names=names)
        geometries[join] = dict(eeg=layout["names"][0], hb=layout["names"][1],
                                pairs=[(x["source_index"], x["detector_index"]) for x in geometry])
    g = next(iter(geometries.values()))
    if (any(x != g for x in geometries.values()) or len(g["eeg"]) != 30 or len(g["hb"]) != 36
            or any(s is None or d is None for s, d in g["pairs"])):
        raise ValueError("native mapping, named positions or optode identity changed")
    expected = ((len(rows), 30, 15, 8), (len(rows), 36, 15, 8))
    if (voltage.shape, hb.shape) != expected or not all(np.isfinite(array).all() for array in [voltage, hb, eeg_xyz, hb_xyz]):
        raise ValueError("invalid measured features or template coordinates")
    np.testing.assert_allclose(eeg_xyz, np.broadcast_to(eeg_xyz[0], eeg_xyz.shape), rtol=0, atol=1e-6)
    np.testing.assert_allclose(hb_xyz, np.broadcast_to(hb_xyz[0], hb_xyz.shape), rtol=0, atol=1e-6)
    identity = dict(archive=file_sha256(archive), train_ledger=parents["ledger"], cache=parents["cache_verification"],
                    source_summary=file_sha256(SOURCE / "summary.json"), verification=file_sha256(SOURCE / "verification.json"))
    return rows, voltage, hb, valid_eeg, valid_hb, eeg_xyz[0], hb_xyz[0], g, identity


def geometry(eeg_xyz, hb_xyz, names, cfg):
    target = cfg["target"]
    center = names["hb"].index(target["local"])
    remote = [names["hb"].index(site) for site in target["posterior"]]
    source, detector = names["pairs"][center]
    allowed = [j for j, (s, d) in enumerate(names["pairs"]) if s != source and d != detector]
    if center in allowed or set(remote) - set(allowed):
        raise ValueError("remote reference overlaps withheld optical hardware")
    distance = np.linalg.norm(eeg_xyz - hb_xyz[center], axis=1)
    order = np.argsort(distance, kind="stable")
    degree = cfg["source_features"]["degree"]
    near, far = order[:degree].tolist(), order[-degree:].tolist()
    if set(near) & set(far) or distance[near].max() >= distance[far].min():
        raise ValueError("true and wrong geometry have no separated common degree")
    return center, remote, allowed, near, far, distance


def mean_and_sd(array):
    return np.concatenate((array.mean(1), array.std(1)), axis=-1).reshape(len(array), -1)


def designs(cfg, bundle):
    meta, eeg, hb, valid_eeg, valid_hb, eeg_xyz, hb_xyz, names, _ = bundle
    center, remote, allowed, near, far, distance = geometry(eeg_xyz, hb_xyz, names, cfg)
    to = slice(*cfg["target"]["outcome_slots"])
    baseline = slice(*cfg["target"]["baseline_slots"])
    es = slice(*cfg["source_features"]["eeg_slots"])
    hs = slice(*cfg["source_features"]["hb_slots"])
    math = meta.condition.eq("MA").to_numpy(dtype=float)
    shift = eeg[:, :, :2].mean(2, keepdims=True)
    eeg_values = eeg[:, :, es] - shift
    labels = hb[:, [center, *remote], :, :2]
    localized = labels[:, 0] - labels[:, 1:].mean(axis=1)
    outcome = localized[:, to] - localized[:, baseline].mean(axis=1, keepdims=True)
    prior = np.column_stack((hb[:, allowed, hs].reshape(len(hb), -1), math))
    support = (valid_eeg[:, :, :es.stop].all((1, 2)) & valid_hb[:, allowed, hs].all((1, 2))
               & valid_hb[:, [center, *remote], :to.stop].all((1, 2)))
    candidate = meta.donor_index.to_numpy()
    match = support & (candidate >= 0) & support[candidate.clip(0)]
    genuine = {"near": mean_and_sd(eeg_values[:, near]), "distant": mean_and_sd(eeg_values[:, far]),
               "invariant": mean_and_sd(eeg_values), "native_ordered": eeg_values.reshape(len(eeg), -1)}
    donors = {"near_donor": genuine["near"][candidate.clip(0)], "ordered_donor": genuine["native_ordered"][candidate.clip(0)]}
    maps = dict(target=names["hb"][center], posterior=[names["hb"][j] for j in remote],
                hidden_optodes=names["pairs"][center], allowed_hb=[names["hb"][j] for j in allowed],
                excluded_hb=[name for j, name in enumerate(names["hb"]) if j not in allowed])
    maps.update(near={names["eeg"][j]: float(distance[j]) for j in near},
                distant={names["eeg"][j]: float(distance[j]) for j in far})
    return outcome, prior, genuine | donors, support, match, maps


def kernel(values, train, test):
    x = values[train].astype(np.float64, copy=True)
    y = values[test].astype(np.float64, copy=True)
    mean = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-10] = 1
    x = (x - mean) / sd
    y = (y - mean) / sd
    v = (x * x).sum() / len(x)
    if not np.isfinite(v) or v <= 0:
        raise ValueError("flat or nonfinite sensor design")
    return x @ x.T / v, y @ x.T / v


def fitting(outcome, hb, source, train, held, params):
    local_fit, local_held = kernel(hb, train, held)
    zfit, zheld = (0, 0) if source is None or all(weight == 0 for _, weight in params) else kernel(source, train, held)
    fit = outcome[train].reshape(len(train), -1).astype(np.float64)
    center = fit.mean(0)
    scale = fit.std(0)
    if (scale <= 0).any():
        raise ValueError("flat fitted measurement target")
    result = []
    for alpha, weight in params:
        scores = ((local_held + weight * zheld)
                  @ solve(local_fit + weight * zfit + alpha * np.eye(len(train)), fit - center,
                          assume_a="pos") + center)
        result.append(scores.reshape(len(held), *outcome.shape[1:]))
    return np.stack(result), scale.reshape(outcome.shape[1:])


def person_errors(meta, withheld, y, prediction, scale):
    loss = np.square((prediction - y[withheld]) / scale).mean(axis=(2, 3))
    trajectory = pd.DataFrame(loss.T).groupby(meta.subject.iloc[withheld].to_numpy()).mean()
    return trajectory


def group_folds(meta, indices, count):
    people = meta.subject.iloc[indices]
    for x, y in GroupKFold(count).split(indices, groups=people):
        train, held = indices[x], indices[y]
        if set(meta.subject.iloc[train]) & set(meta.subject.iloc[held]):
            raise ValueError("held participant leaked")
        yield train, held


def train_model(model, meta, y, hist, sources, fit, held, settings):
    weights = [0] if model == "hb" else settings["source_weight"]
    search = [(alpha, weight) for weight in weights for alpha in settings["alpha"]]
    cv = np.zeros(len(search))
    source = sources.get(model)
    for subtrain, select in group_folds(meta, fit, settings["inner_folds"]):
        estimates, scale = fitting(y, hist, source, subtrain, select, search)
        cv += person_errors(meta, select, y, estimates, scale).sum().to_numpy()
    selected = int(cv.argmin())
    chosen = search[selected]
    estimates, scale = fitting(y, hist, source, fit, held, [chosen])
    rows = person_errors(meta, held, y, estimates, scale).iloc[:, 0]
    return estimates[0], scale, rows, chosen, cv / meta.subject.iloc[fit].nunique()


def reliability(meta, targets, support):
    records, coverage = response.pair_records(meta.loc[support])
    positions = pd.Series(np.arange(len(meta)), index=meta.id)
    traces = {}
    for key, halves in records.items():
        values = []
        for blocks in halves:
            indices = np.array([positions.loc[block.loc[["MA", "BL"], "id"]].to_numpy() for block in blocks])
            values.append((targets[indices[:, 0]] - targets[indices[:, 1]]).mean(0))
        traces[key] = np.stack(values)
    rows = []
    for (person, recording), waves in traces.items():
        same_people = [h for (p, r), h in traces.items() if p != person]
        wrong_records = [h for (p, r), h in traces.items() if p == person and r != recording]
        den = np.stack(same_people).reshape(-1, *waves.shape[1:]).std(0)
        if not (np.isfinite(den) & (den > 0)).all() or not wrong_records:
            raise ValueError("invalid reliability comparison")
        same = np.square((waves - waves[::-1]) / den).mean()
        wrong = np.mean([np.square((waves - other[::-1]) / den).mean() for other in wrong_records])
        zero = np.square(waves / den).mean()
        rows.append(dict(person=person, record=recording, same_record=same, wrong_record=wrong, zero=zero))
    return pd.DataFrame(rows), coverage


def summarize(people, comparisons, settings):
    rng = np.random.default_rng(settings["seed"])
    grouped = people.groupby(["person", "method"]).nmse.mean().unstack()
    effects = []
    for method, reference in comparisons:
        vector = (grouped[reference] - grouped[method]).to_numpy()
        lower, upper = np.quantile(vector[rng.integers(len(vector), size=(settings["bootstrap_draws"], len(vector)))]
                                   .mean(1), [.025, .975])
        fraction = (vector > 0).mean()
        effects.append(dict(method=method, reference=reference, people=len(vector), mean_reduction=vector.mean(),
                            lower=lower, upper=upper, positive_people=int((vector > 0).sum()),
                            passes=bool(vector.mean() >= settings["min_nmse_reduction"]
                                        and fraction >= settings["positive_people_fraction"])))
    return effects


def figures(meta, target, retained, fitting_people, reliability_people):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    rel = reliability_people.groupby("person")[["same_record", "wrong_record", "zero"]].mean()
    for row in rel.itertuples(index=False):
        axes[0].plot(range(3), row, marker="o", alpha=.45)
    axes[0].set(xticks=list(range(3)), xticklabels=["same record", "other record", "zero"],
                ylabel="Normalized MSE", title="MA minus baseline in opposite halves")
    pred = fitting_people.pivot(index="person", columns="method", values="nmse").reindex(columns=MODELS)
    for row in pred.itertuples(index=False):
        axes[1].plot(range(len(MODELS)), row, marker=".", alpha=.5)
    axes[1].set(xticks=list(range(len(MODELS))), xticklabels=MODELS,
                ylabel="Normalized MSE", title="Single withheld trials, grouped training people")
    axes[1].tick_params(axis="x", rotation=25)
    fig.savefig(OUTPUT / "repeats_and_trial_predictions.png", dpi=220)
    plt.close(fig)

    ordering = retained["rows"]
    squared = np.square((retained["near"] - target[ordering]) / retained["scale"]).mean((1, 2))
    fixed, random, hard = 0, int(np.random.default_rng(92107).integers(len(ordering))), int(squared.argmax())
    picks = meta.iloc[ordering[[fixed, random, hard]]][["id", "subject", "record", "event", "condition"]].copy()
    picks["rule"] = ["first", "seeded", "largest near-model NMSE"]
    picks.to_csv(OUTPUT / "cases.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.3), sharex=True, layout="constrained")
    fig.suptitle("Regional contrast during the withheld window · vertical scales vary")
    time_seconds = np.arange(8, 16, 2)
    for j, position in enumerate((fixed, random, hard)):
        for color, name in enumerate(("HbO", "HbR")):
            ax = axes[color, j]
            ax.plot(time_seconds, target[ordering[position], :, color], "ko-", label="measured")
            for method in ("hb", "near", "distant", "native_ordered"):
                ax.plot(time_seconds, retained[method][position, :, color], marker=".", label=method)
            if color == 0:
                ax.set_title(f"{picks.iloc[j].rule}\n{picks.iloc[j].subject} / trial {picks.iloc[j].event}")
            if j == 0:
                ax.set_ylabel(name + " relative Hb contrast")
            if color == 1:
                ax.set_xlabel("Slot center after cue (s)")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(OUTPUT / "two_color_fixed_random_hard.png", dpi=220)
    plt.close(fig)


def run(path):
    start = time.monotonic()
    cfg = configuration(path)
    knobs = cfg["selection"]
    with owner_lock(OUTPUT):
        bundle = source_data(cfg)
        meta = bundle[0]
        y, hist, src, support, match, geography = designs(cfg, bundle)
        rel, census = reliability(meta, y, support)
        rel.to_csv(OUTPUT / "half_repeatability.csv", index=False)
        census.to_csv(OUTPUT / "half_support.csv", index=False)
        at = np.flatnonzero(match)
        if meta.subject.iloc[at].nunique() != meta.subject.nunique():
            raise ValueError("no common source/target support for a planned participant")
        choices, evidence, all_outputs = [], [], dict(rows=at,
                 scale=np.empty((len(at), *y.shape[1:]), dtype=np.float64),
                 **{m: np.empty((len(at), *y.shape[1:]), dtype=np.float64) for m in MODELS})
        for fold, (fit, held) in enumerate(group_folds(meta, at, knobs["person_folds"])):
            indexes = np.searchsorted(at, held)
            for name in MODELS:
                forecast, scale, rows, opt, cv = train_model(name, meta, y, hist, src, fit, held, knobs)
                all_outputs[name][indexes] = forecast
                all_outputs["scale"][indexes] = scale
                choices.append(dict(fold=fold, method=name, alpha=opt[0], eeg_weight=opt[1], train_cv_person_nmse=cv.tolist(),
                                    fit_people=sorted(meta.subject.iloc[fit].unique().tolist()),
                                    held_people=sorted(meta.subject.iloc[held].unique().tolist())))
                evidence.extend(rows.rename("nmse").rename_axis("person").reset_index()
                                .assign(method=name, fold=fold).to_dict("records"))
            print(f"training-person outer fold {fold + 1}/{knobs['person_folds']} complete", flush=True)
        df = pd.DataFrame(evidence)
        comparisons = [("near", arm) for arm in ("hb", "distant", "invariant", "near_donor", "native_ordered")]
        comparisons += [("native_ordered", "hb"), ("native_ordered", "ordered_donor")]
        contrasts = summarize(df, comparisons, knobs)
        repeat = rel.assign(gain=rel.wrong_record - rel.same_record).groupby("person").gain.mean()
        random = np.random.default_rng(knobs["seed"])
        interval = np.quantile(repeat.to_numpy()[random.integers(len(repeat),
                               size=(knobs["bootstrap_draws"], len(repeat)))].mean(1), [.025, .975])
        identity = dict(config=file_sha256(path), code=file_sha256(__file__), **bundle[-1])
        summary = dict(experiment_id=cfg["experiment_id"], status="completed", identity=identity,
                       plan_events=len(meta), support_events=int(support.sum()), matched_events=int(match.sum()),
                       trial_people=meta.subject.iloc[at].nunique(), half_people=len(repeat), half_records=len(rel),
                       half_repeatability=dict(mean_nmse_reduction=float(repeat.mean()),
                                               lower=float(interval[0]), upper=float(interval[1]),
                                               positive_people=int((repeat > 0).sum()),
                                               passes=bool(repeat.mean() >= knobs["min_nmse_reduction"]
                                                           and (repeat > 0).mean() >= knobs["positive_people_fraction"])),
                       models=df.groupby("method").nmse.mean().to_dict(), geometry=geography, contrasts=contrasts,
                       seconds=time.monotonic() - start)
        df.to_csv(OUTPUT / "training_people.csv", index=False)
        meta[["id", "subject", "record", "event", "condition"]].assign(target_available=support, paired=match).to_csv(
            OUTPUT / "support.csv", index=False)
        write_json(OUTPUT / "choices.json", choices)
        save_npz_atomic(OUTPUT / "matched_predictions.npz", truth=y[at], **all_outputs)
        figures(meta, y, all_outputs, df, rel)
        write_json(OUTPUT / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT, type=Path)
    options = parser.parse_args()
    result = run(options.config)
    print(json.dumps(dict(status=result["status"], seconds=result["seconds"])))
