"""Audit rank and interval calibration with a frozen common Student-t df."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import stdtrit
from scipy.stats import spearmanr
import yaml

import fit_open_dispersion_tail as tail
import train_open_dispersion as mean
from open_strict_panel import load_strict_panel
from run_dual_component_tokenizer import owner_lock
from src.inference.hb_forecast_dispersion import ForecastDispersion
from src.utils.io import file_sha256, save_npz_atomic


CONFIG = tail.CONFIG.with_name("open_dispersion_calibration_v3.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = tail.OUT.with_name("dispersion_calibration")
PAIRS = (
    ("constant_aligned", "hb_aligned"),
    ("hb_aligned", "paired_aligned"),
    ("donor_donor", "paired_aligned"),
    ("paired_donor", "paired_aligned"),
    ("donor_donor", "donor_aligned"),
)


def quantile_bins(training_multiplier, train_people, held_multiplier, quantiles):
    """Inverse empirical CDF assigning equal total training weight to each person."""
    order = np.argsort(training_multiplier)
    _, person, count = np.unique(train_people, return_counts=True, return_inverse=True)
    mass = 1.0 / (len(count) * count[person[order]])
    cdf = np.cumsum(mass)
    edges = training_multiplier[order[np.searchsorted(cdf, quantiles)]]
    if not np.all(np.diff(edges) > 0):
        raise ValueError("optical multiplier quartiles do not define distinct intervals")
    return edges, np.searchsorted(edges, held_multiplier, side="right") + 1


def ranks(events):
    rows = []
    for who, data in events.groupby("subject"):
        rho = None
        if data.event_multiplier.nunique() > 1 and data.standardized_abs_error.nunique() > 1:
            rho = float(spearmanr(data.event_multiplier, data.standardized_abs_error).statistic)
        rows.append(dict(subject=who, events=len(data), spearman=rho))
    return rows


def multiplier(scales, cell_scale2):
    """Return the event multiplier on t scale, checked against all prediction cells."""
    ratios = np.sqrt(scales / cell_scale2).reshape(len(scales), -1)
    event_scale = ratios[:, 0]
    np.testing.assert_allclose(ratios, np.broadcast_to(event_scale[:, None], ratios.shape), rtol=1e-12)
    return event_scale


def paired_effects(people):
    results = {}
    for endpoint in ("nll", "wis"):
        values = people.pivot(index="subject", columns="arm", values=endpoint)
        for reference, arm in PAIRS:
            effect = values[reference] - values[arm]
            results[f"{endpoint}_{reference}_minus_{arm}"] = dict(
                mean=float(effect.mean()), positive=int((effect > 0).sum()), people=effect.to_dict(),
                leave_one_out={p: float(effect.drop(p).mean()) for p in effect.index},
            )
    return results


def validate_sources():
    if (mean.ROOT / CFG["output"] != OUT or CFG["parent"] != tail.CONFIG.name
            or CFG["scope"] != tail.CFG["scope"] or CFG["intervals"] != mean.D["intervals"]):
        raise ValueError("calibration audit scope changed")
    source = json.loads((mean.OUT / "summary.json").read_text())
    result = json.loads((tail.OUT / "summary.json").read_text())
    expected = dict(config=file_sha256(tail.CONFIG), runner=file_sha256(Path(tail.__file__)),
                    parent=file_sha256(mean.OUT / "summary.json"))
    if (source["status"] != "completed" or result["status"] != "completed"
            or result["experiment_id"] != tail.CFG["experiment_id"] or result["identity"] != expected
            or result["source_mean"] != source["mean_ridge"]
            or any(file_sha256(mean.ROOT / k) != v for k, v in source["source"].items())):
        raise ValueError("calibration audit requires verified frozen mean and t parent fits")
    names = [mean.OUT / "mean_3.npz", mean.OUT / "predictions.npz", tail.OUT / "summary.json",
             tail.OUT / "student_scale_squared.npz", Path(__file__), CONFIG]
    names += [tail.OUT / f"scale_{name}.npz" for name in ("hb", "paired", "donor")]
    identity = {str(path.relative_to(mean.ROOT)): file_sha256(path) for path in names}
    return identity, {entry["arm"]: entry for entry in result["selection"]}


def replay_optical_and_eeg(fields, held, ids, selections):
    df = selections["hb"]["df"]
    output = {}
    with np.load(tail.OUT / "student_scale_squared.npz", allow_pickle=False) as scores:
        np.testing.assert_array_equal(scores["ids"], ids)
        for arm in ("hb", "paired", "donor"):
            with np.load(tail.OUT / f"scale_{arm}.npz", allow_pickle=False) as data:
                if data["degrees_of_freedom"].item() != df or selections[arm]["df"] != df:
                    raise ValueError("optical and EEG calibration contrasts need the same tail shape")
                model = ForecastDispersion(**{name: data[name] for name in ForecastDispersion.__dataclass_fields__})
            if arm == "hb":
                optical_model = model
                field = fields[arm]
                output["hb_aligned"] = model.predict(field[held])
            else:
                for replay, design in (("aligned", "paired"), ("donor", "donor")):
                    output[f"{arm}_{replay}"] = model.predict(fields[design][held])
        for name, prediction in output.items():
            np.testing.assert_allclose(prediction, scores[name], rtol=1e-9)
    return df, optical_model, output


def render(bins, people, rank, destination):
    optical = people.loc[people.arm.eq("hb_aligned")].set_index("subject")
    constant = people.loc[people.arm.eq("constant_aligned")].set_index("subject")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    b = bins.groupby("scale_bin").mean(numeric_only=True)
    axes[0].plot(b.index, b.standardized_abs_error, "o-", color="darkslateblue")
    axes[0].set(ylabel="Absolute residual / fixed cell scale", xlabel="Frozen optical scale quartile",
                xticks=b.index)
    for variable, color, name in (("below90", "#b05b12", "Below optical"), ("above90", "#245578", "Above optical"),
                                  ("constant_below90", "#b05b12", "Below constant"), ("constant_above90", "#245578", "Above constant")):
        axes[1].plot(b.index, b[variable], "o-" if name.endswith("optical") else "o:",
                     label=name, color=color)
    axes[1].axhline(.05, color="black", lw=.8)
    axes[1].set(ylabel="Fraction outside 90% interval", xlabel="Frozen optical scale quartile", xticks=b.index)
    axes[1].legend(fontsize=8)
    delta = constant.nll - optical.nll
    rho = pd.DataFrame(rank).set_index("subject").spearman.reindex(delta.index)
    axes[2].scatter(rho, delta, color="darkslateblue")
    for who, value in delta.items():
        if pd.notna(rho[who]):
            axes[2].annotate(who, (rho[who], value), xytext=(4, 3), textcoords="offset points", fontsize=8)
    axes[2].axhline(0, color="black", lw=.8)
    axes[2].axvline(0, color="black", lw=.8)
    axes[2].set(xlabel="Within-person rank correlation", ylabel="NLL gain over constant t (nats)")
    fig.tight_layout()
    fig.savefig(destination, dpi=210)
    plt.close(fig)


def run():
    start = time.monotonic()
    identity, selections = validate_sources()
    with owner_lock(OUT):
        resolved = OUT / "resolved.json"
        expected = dict(identity=identity, config=CFG)
        if resolved.exists() and json.loads(resolved.read_text()) != expected:
            raise ValueError("refuse to mix different audit fingerprints")
        if (OUT / "summary.json").exists():
            return
        mean.write(resolved, expected)
        print("Verified previous mean and t model identities. Replaying the public strict panel.", flush=True)
        meta, hb, _, cond, eeg, target, lineage = load_strict_panel()
        training = np.flatnonzero(meta.split.eq("train"))
        held = np.flatnonzero(meta.split.eq("validation"))
        ids = meta.id.iloc[held].to_numpy()
        people = meta.subject.to_numpy()
        with np.load(mean.OUT / "mean_3.npz", allow_pickle=False) as old:
            np.testing.assert_array_equal(old["fit"], training)
            np.testing.assert_array_equal(old["held"], held)
            fit_error = target[training] - old["oof"]
            error = target[held] - old["predicted"]
        with np.load(mean.OUT / "predictions.npz", allow_pickle=False) as old:
            np.testing.assert_array_equal(old["ids"], ids)
            np.testing.assert_allclose(old["target"] - old["common_mean"], error)
        fields = mean.features(hb, eeg, cond, meta.donor.to_numpy())
        df, optical_model, scores = replay_optical_and_eeg(fields, held, ids, selections)
        constant, iterations = tail.fit_t(fields["constant"][training], fit_error, people[training], 0., df)
        save_npz_atomic(OUT / "constant_matched_df.npz", **asdict(constant), degrees_of_freedom=df)
        scores["constant_aligned"] = constant.predict(fields["constant"][held])
        train_multiplier = multiplier(optical_model.predict(fields["hb"][training]), optical_model.cell_variance)
        held_multiplier = multiplier(scores["hb_aligned"], optical_model.cell_variance)
        thresholds, bin_ids = quantile_bins(train_multiplier, people[training], held_multiplier, CFG["quantiles"])
        z = (np.abs(error) / np.sqrt(constant.cell_variance)).reshape(len(held), -1).mean(1)
        event = pd.DataFrame(dict(subject=people[held], event=ids, scale_bin=bin_ids,
                                  event_multiplier=held_multiplier, standardized_abs_error=z))
        rank = ranks(event)
        frames = []
        for arm, scale2 in scores.items():
            half = {p: np.sqrt(scale2) * stdtrit(df, (1 + p) / 2) for p in CFG["intervals"]}
            density = tail.student_nll(error, scale2, df).reshape(len(held), -1).mean(1)
            frames.append(event.assign(arm=arm, nll=density, **tail.interval_metrics(error, half)))
        rows = pd.concat(frames, ignore_index=True)
        rows.to_csv(OUT / "events.csv.gz", index=False)
        columns = list(frames[0].columns[5:])
        per_person = rows.groupby(["subject", "arm"], as_index=False)[columns[1:]].mean()
        per_person.to_csv(OUT / "people.csv", index=False)
        detailed = rows.loc[rows.arm.isin(["constant_aligned", "hb_aligned"])]
        grouped = detailed.groupby(["subject", "scale_bin", "arm"])
        bin_table = grouped[["event_multiplier", "standardized_abs_error", *columns[1:]]].mean()
        bin_table["events"] = grouped.size()
        bin_table.to_csv(OUT / "calibration_bins.csv")
        basic = bin_table.xs("hb_aligned", level="arm")
        fixed = bin_table.xs("constant_aligned", level="arm")
        for key in ("below90", "above90", "width90", "coverage90"):
            basic = basic.assign(**{f"constant_{key}": fixed[key]})
        render(basic, per_person, rank, OUT / "calibration.png")
        effects = paired_effects(per_person)
        cohort = per_person.groupby("arm").mean(numeric_only=True)
        bin_means = basic.drop(columns="events").groupby("scale_bin").mean()
        bin_means["people"] = basic.groupby("scale_bin").size()
        bin_means["events"] = basic.groupby("scale_bin").events.sum()
        mean.write(OUT / "summary.json", dict(status="completed", experiment_id=CFG["experiment_id"], df=df,
                   constant_iterations=iterations, ranks=rank, scores=cohort.to_dict("index"), effects=effects,
                   training_events=len(training), held_events=len(held), train_quartile_edges=thresholds.tolist(),
                   bins={str(k): v for k, v in bin_means.to_dict("index").items()},
                   source=identity, lineage=lineage, affinity=sorted(os.sched_getaffinity(0)),
                   elapsed_s=time.monotonic() - start))
        print(json.dumps({k: {"mean": v["mean"], "positive": v["positive"]} for k, v in effects.items()}, indent=2))


if __name__ == "__main__":
    run()
