"""Train and evaluate strict-window forecast uncertainty on the registered public n-back panel."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtri
import yaml

from run_dual_component_tokenizer import owner_lock
from src.analysis.four_stream_bridge import grouped_folds
from src.inference.hb_forecast_dispersion import fit_scale, gaussian_crps, gaussian_nll
from src.inference.hb_forecast_mean import mean_predictions
from src.utils.io import file_sha256, save_npz_atomic

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_dispersion_v1.yaml"
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v4/dispersion"
CFG = yaml.safe_load(CONFIG.read_text())
D = CFG["dispersion"]


def write(path, data):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def features(hb, eeg, condition, donor):
    if hb.shape[1:] != (4, 300, 2) or eeg.shape[1:] != (4, 15, 5) or len(hb) != len(eeg):
        raise ValueError("expected four native Hb and EEG sites on the registered strict time grids")
    donor = np.asarray(donor)
    if (not np.isfinite(hb).all() or not np.isfinite(eeg).all()
            or condition.shape != (len(hb), 3) or sorted(donor) != list(range(len(hb)))):
        raise ValueError("invalid n-back measurement, donor or condition support")
    spread = hb.std(2)
    rough = np.sqrt(np.mean(np.diff(hb, axis=2) ** 2, axis=2))
    change = np.abs(hb[:, :, -20:].mean(2) - hb[:, :, :20].mean(2))
    optical = np.concatenate([condition] + [np.log(x.reshape(len(hb), -1) + 1e-8)
                                             for x in (spread, rough, change)], axis=1)
    eeg_site_mean = eeg.mean(1)
    power = np.concatenate([eeg_site_mean.mean(1), eeg_site_mean.std(1)], axis=1)
    return dict(constant=np.empty((len(hb), 0)), condition=condition, hb=optical,
                paired=np.column_stack((optical, power)), donor=np.column_stack((optical, power[donor])))


def event_metrics(errors, variance):
    def flatmean(values):
        return values.reshape(len(errors), -1).mean(1)
    out = dict(nll=flatmean(gaussian_nll(errors, variance)), crps=flatmean(gaussian_crps(errors, variance)),
               signed_error=flatmean(errors), standardized_bias=flatmean(errors / np.sqrt(variance)))
    for level in D["intervals"]:
        half = ndtri((1 + level) / 2) * np.sqrt(variance)
        tag = int(round(100 * level))
        out[f"coverage{tag}"] = flatmean(np.abs(errors) <= half)
        out[f"width{tag}"] = flatmean(2 * half)
    return out


def cv_scale(outer, target, x, people):
    trials = []
    for fold, (fit, held, fit_mean, held_mean) in enumerate(outer):
        for arm, field in x.items():
            for penalty in D["penalties"] if field.shape[1] else [0.0]:
                model = fit_scale(field[fit], target[fit] - fit_mean, people[fit], penalty)
                loss = gaussian_nll(target[held] - held_mean, model.predict(field[held])).reshape(len(held), -1).mean(1)
                for person in np.unique(people[held]):
                    trials.append(dict(fold=fold, arm=arm, penalty=penalty, subject=str(person),
                                       nll=float(loss[people[held] == person].mean())))
    scores = pd.DataFrame(trials)
    summary = scores.groupby(["arm", "penalty"]).nll.mean().reset_index()
    # Break ties in favor of the smaller parameter norm.
    best = summary.sort_values(["nll", "penalty"], ascending=[True, False]).drop_duplicates("arm")
    return scores, dict(zip(best.arm, best.penalty, strict=True))


def figures(meta, observations, means, variances, scores, fit_var):
    names = meta.id.to_numpy()
    ordered = np.argsort(names)
    fixed = ordered[0]
    random = np.random.default_rng(D["case_seed"]).choice(ordered[1:])
    remaining = np.setdiff1d(ordered, [fixed, random])
    event_error = (np.square(observations - means) / fit_var).reshape(len(meta), -1).mean(1)
    hard = remaining[np.argmax(event_error[remaining])]
    examples = [dict(selection=label, event=str(names[idx]), row=int(idx))
                for label, idx in zip(("first", "random_remaining", "largest_remaining_error"),
                                      (fixed, random, hard), strict=True)]
    z = ndtri(.95)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    horizons = np.array([2, 4, 6])
    for j, ex in enumerate(examples):
        idx = ex["row"]
        for c, color in enumerate(("HbO", "HbR")):
            ax = axes[c, j]
            mu = means[idx, 0, :, c]
            half = np.sqrt(variances["paired_aligned"][idx, 0, :, c]) * z
            ax.fill_between(horizons, mu-half, mu+half, alpha=.25, color="steelblue", label="90% marginal interval")
            ax.plot(horizons, mu, "s--", color="steelblue", label="Hb + condition mean")
            ax.plot(horizons, observations[idx, 0, :, c], "o-", color="black", label="Measured change")
            ax.axhline(0, color=".7", lw=.6)
            if c == 0:
                ax.set_title(ex["selection"].replace("_", " ") + "\n" + str(meta.subject.iloc[idx]))
            ax.set_xticks(horizons)
            ax.set_ylabel(f"AFF3h {color} change (µM)")
            if c == 1:
                ax.set_xlabel("Start after cutoff (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(OUT / "examples.png", dpi=210)
    plt.close(fig)
    pivot = scores.pivot(index="subject", columns="arm", values="nll")
    fig, ax = plt.subplots(figsize=(7.1, 3.7))
    for name, mark in (("constant_aligned", "o"), ("donor_donor", "s"), ("paired_aligned", "^")):
        ax.plot(pivot.index, pivot.hb_aligned - pivot[name], marker=mark, label=name.replace("_", " "))
    ax.axhline(0, color="black", lw=.7)
    ax.set(xlabel="Reused development participant", ylabel="Hb-only NLL minus arm NLL (nats)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "people.png", dpi=210)
    plt.close(fig)
    return examples


def run():
    from open_strict_panel import load_strict_panel
    if (ROOT / CFG["output"] != OUT or CFG["scope"] != dict(dataset="simultaneous_eeg_nirs", record="cnt_nback",
            coordinate="strict_common", splits=["train", "validation"], test="forbidden", protected="forbidden")):
        raise ValueError("unregistered data or output")
    began = time.monotonic()
    with owner_lock(OUT):
        sources = [Path(__file__), Path(__file__).with_name("open_strict_panel.py"), CONFIG,
                   ROOT / "src/inference/hb_forecast_mean.py", ROOT / "src/inference/hb_forecast_dispersion.py"]
        identity = {str(f.relative_to(ROOT)): file_sha256(f) for f in sources}
        lock = OUT / "resolved.json"
        if lock.exists() and json.loads(lock.read_text())["source"] != identity:
            raise ValueError("retained source changed; use a new version")
        write(lock, dict(source=identity, config=CFG))
        if (OUT / "summary.json").exists():
            return
        meta, hb, wave, cond, eeg, target, parent = load_strict_panel()
        people = meta.subject.to_numpy()
        train = np.flatnonzero(meta.split.eq("train"))
        dev = np.flatnonzero(meta.split.eq("validation"))
        x = features(hb, eeg, cond, meta.donor.to_numpy())
        if list(x) != D["arms"]:
            raise ValueError("scale arms changed")
        outer = []
        final_audit = {}
        for i, (fit, held) in enumerate([*grouped_folds(people, train), (train, dev)]):
            cache = OUT / f"mean_{i}.npz"
            audit_path = OUT / f"mean_{i}.json"
            if cache.exists() and audit_path.exists():
                with np.load(cache, allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["fit"], fit)
                    np.testing.assert_array_equal(data["held"], held)
                    oof, predicted = data["oof"], data["predicted"]
                audit = json.loads(audit_path.read_text())
            else:
                oof, predicted, audit = mean_predictions(wave, cond, target, people, fit, held,
                                                        CFG["mean"]["ridge"], CFG["mean"]["folds"])
                save_npz_atomic(cache, fit=fit, held=held, oof=oof, predicted=predicted)
                write(audit_path, audit)
            print(f"Mean fit {i+1}/4, training-person chosen ridge {audit['final']['ridge']}", flush=True)
            if i < 3:
                outer.append((fit, held, oof, predicted))
            else:
                final_audit = audit
        mean_oof, mean_dev = oof, predicted
        sd = target[train].astype(float).std(0)
        ref = pd.read_csv(ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/a/people.csv")
        ref = ref.query("representation == 'continuous' and arm == 'H' and input == 'aligned'").set_index("subject").nmse
        replay = pd.Series((((mean_dev - target[dev]) / sd) ** 2).reshape(len(dev), -1).mean(1)).groupby(people[dev]).mean()
        np.testing.assert_allclose(replay.sort_index(), ref.loc[replay.sort_index().index], rtol=1e-5, atol=2e-6)
        cv, best = cv_scale(outer, target, x, people)
        cv.to_csv(OUT / "scale_cv.csv", index=False)
        variances, counts, records = {}, {}, []
        fit_errors = target[train] - mean_oof
        errors = target[dev] - mean_dev
        for arm, design in x.items():
            model = fit_scale(design[train], fit_errors, people[train], best[arm])
            save_npz_atomic(OUT / f"scale_{arm}.npz", **asdict(model))
            counts[arm] = int(model.cell_variance.size + model.coefficients.size)
            for variant in (["aligned", "donor"] if arm in ("paired", "donor") else ["aligned"]):
                feat = x["paired" if variant == "aligned" else "donor"] if arm in ("paired", "donor") else design
                name = arm + "_" + variant
                variance = model.predict(feat[dev])
                variances[name] = variance
                frame = meta.iloc[dev][["id", "subject", "condition"]].reset_index(drop=True).assign(arm=name)
                records.append(frame.assign(**event_metrics(errors, variance)))
        events = pd.concat(records, ignore_index=True)
        events.to_csv(OUT / "event_scores.csv.gz", index=False)
        scores = events.groupby(["subject", "arm"], as_index=False).mean(numeric_only=True)
        scores.to_csv(OUT / "people.csv", index=False)
        save_npz_atomic(OUT / "predictions.npz", ids=np.asarray(meta.id.iloc[dev], dtype=str),
                        common_mean=mean_dev, target=target[dev], **variances)
        pivot = scores.pivot(index="subject", columns="arm", values="nll")
        gains = {}
        for base, candidate in [("constant_aligned", "hb_aligned"), ("condition_aligned", "hb_aligned"),
                                ("hb_aligned", "paired_aligned"), ("donor_donor", "paired_aligned"),
                                ("paired_donor", "paired_aligned")]:
            delta = pivot[base] - pivot[candidate]
            gains[base + "_minus_" + candidate] = dict(mean=float(delta.mean()), people=delta.to_dict(),
                positive=int((delta > 0).sum()), leave_one_person_out=[float(delta.drop(k).mean()) for k in delta.index])
        examples = figures(meta.iloc[dev], target[dev], mean_dev, variances, scores, sd**2)
        write(OUT / "summary.json", dict(status="completed", experiment_id=CFG["experiment_id"], parent=parent,
              events={"train": len(train), "development": len(dev)}, people={"train": len(set(people[train])), "development": len(set(people[dev]))},
              mean_ridge=final_audit["final"]["ridge"], baseline_replay_max_abs=float((replay - ref).abs().max()),
              source=identity, best=best, scale_parameters=counts, summary=scores.groupby("arm").mean(numeric_only=True).to_dict("index"),
              gains_nll=gains, cases=examples, elapsed_s=time.monotonic()-began, affinity=sorted(os.sched_getaffinity(0)),
              head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()))
        print(json.dumps(gains, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run"])
    parser.parse_args()
    run()
