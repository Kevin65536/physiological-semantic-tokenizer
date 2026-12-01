"""Compare heavy-tailed and Gaussian forecast uncertainty while fixing the mean."""
import json
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, stdtrit
import yaml

import train_open_dispersion as parent
from open_strict_panel import load_strict_panel
from run_dual_component_tokenizer import owner_lock
from src.inference.hb_forecast_dispersion import ForecastDispersion
from src.utils.io import file_sha256, save_npz_atomic

CONFIG = parent.CONFIG.with_name("open_dispersion_tail_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = parent.OUT.with_name("dispersion_tail")


def student_nll(errors, scale2, df):
    if df <= 2 or np.any(scale2 <= 0) or np.shape(errors) != np.shape(scale2):
        raise ValueError("positive scales and a finite-variance t distribution are required")
    constant = gammaln(df / 2) - gammaln((df + 1) / 2) + 0.5 * np.log(df * np.pi)
    return constant + 0.5 * (np.log(scale2) + (df + 1) * np.log1p((errors / np.sqrt(scale2))**2 / df))


def fit_t(x, errors, people, penalty, df):
    x = np.asarray(x, dtype=float)
    e = errors.reshape(len(x), -1)
    if (len(x) != len(people) or not np.isfinite(x).all() or not np.isfinite(e).all()
            or penalty < 0 or df <= 2):
        raise ValueError("invalid t scale fitting inputs")
    groups, ix, counts = np.unique(people, return_inverse=True, return_counts=True)
    w = 1 / (len(groups) * counts[ix])
    center = w @ x
    sd = np.sqrt(w @ (x - center)**2)
    sd[sd < 1e-12] = 1.
    z = (x - center) / sd
    with np.errstate(divide="ignore"):
        log_ratio = 2 * np.log(np.abs(e)) - np.log(df)
    d = e.shape[1]
    start = np.log(np.maximum(1e-20, w @ e**2))
    def objective(params):
        a, b = params[:d], params[d:]
        log_scale2 = a + (z @ b)[:, None]
        diff = log_ratio - log_scale2
        loss = .5 * (w @ (log_scale2 + (df + 1) * np.logaddexp(0., diff)).mean(1) + penalty * (b @ b))
        der = .5 * (1 - (df + 1) * expit(diff))
        grad = np.concatenate([w @ der / d, z.T @ (w * der.mean(1)) + penalty * b])
        return loss, grad
    fit = minimize(objective, np.r_[start, np.zeros(x.shape[1])], jac=True, method="L-BFGS-B",
                   bounds=[(-55., 55.)] * d + [(None, None)] * x.shape[1],
                   options={"ftol": 1e-11, "maxiter": 600})
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError(f"t scale optimization failed: {fit.message}")
    model = ForecastDispersion(center, sd, fit.x[d:], np.exp(fit.x[:d]).reshape(errors.shape[1:]))
    return model, fit.nit


def interval_metrics(errors, halfwidths):
    reduce = lambda x: x.reshape(len(x), -1).mean(1)
    scores = {}
    wis = .5 * np.abs(errors)
    for level, half in halfwidths.items():
        alpha = 1 - level
        score = 2 * half + 2 / alpha * np.maximum(np.abs(errors) - half, 0)
        k = str(round(100 * level))
        scores["below" + k] = reduce(errors < -half)
        scores["above" + k] = reduce(errors > half)
        scores["coverage" + k] = reduce(np.abs(errors) <= half)
        scores["width" + k] = reduce(2 * half)
        wis = wis + (.5 * alpha) * score
    scores["wis"] = reduce(wis / (len(halfwidths) + .5))
    return scores


def run():
    if parent.CFG["scope"] != CFG["scope"] or parent.ROOT / CFG["output"] != OUT:
        raise ValueError("scope or output identity changed")
    source = json.loads((parent.OUT / "summary.json").read_text())
    if source["status"] != "completed" or any(file_sha256(parent.ROOT / k) != sha for k, sha in source["source"].items()):
        raise ValueError("strict dispersion parent source changed")
    started = time.monotonic()
    with owner_lock(OUT):
        identity = dict(config=file_sha256(CONFIG), runner=file_sha256(Path(__file__)),
                        parent=file_sha256(parent.OUT / "summary.json"))
        if (OUT / "resolved.json").exists() and json.loads((OUT / "resolved.json").read_text())["id"] != identity:
            raise ValueError("versioned fit identity mismatch")
        parent.write(OUT / "resolved.json", dict(id=identity, design=CFG))
        if (OUT / "summary.json").is_file():
            return
        meta, hb, _, cond, eeg, y, lineage = load_strict_panel()
        x = parent.features(hb, eeg, cond, meta.donor.to_numpy())
        people = meta.subject.to_numpy()
        cv = []
        for i in range(4):
            with np.load(parent.OUT / f"mean_{i}.npz", allow_pickle=False) as z:
                fit, held = z["fit"], z["held"]
                e_fit, e_held = y[fit] - z["oof"], y[held] - z["predicted"]
            if not meta.split.iloc[fit].eq("train").all() or set(people[fit]) & set(people[held]):
                raise ValueError("mean fold scope changed")
            if i == 3:
                np.testing.assert_array_equal(held, np.flatnonzero(meta.split.eq("validation")))
                break
            if not meta.split.iloc[held].eq("train").all():
                raise ValueError("evaluation data cannot select degrees of freedom or scale")
            for arm in CFG["arms"]:
                for df in CFG["degrees_of_freedom"]:
                    for penalty in CFG["penalties"] if arm != "constant" else [0.]:
                        mod, niter = fit_t(x[arm][fit], e_fit, people[fit], penalty, df)
                        loss = student_nll(e_held, mod.predict(x[arm][held]), df).reshape(len(held), -1).mean(1)
                        for who in np.unique(people[held]):
                            cv.append(dict(subject=who, fold=i, arm=arm, df=df, penalty=penalty, iterations=niter,
                                           nll=float(loss[people[held] == who].mean())))
            print(f"t tuning fold {i+1}/3 completed", flush=True)
        cv = pd.DataFrame(cv)
        cv.to_csv(OUT / "cv.csv", index=False)
        choices = (cv.groupby(["arm", "df", "penalty"], as_index=False).nll.mean()
                   .sort_values(["nll", "penalty"], ascending=[True, False]).drop_duplicates("arm"))
        records = []
        level = parent.D["intervals"]
        predictions = {}
        with np.load(parent.OUT / "predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], meta.id.iloc[held].to_numpy())
            np.testing.assert_allclose(z["target"]-z["common_mean"], e_held)
            for arm in CFG["arms"]:
                c = choices[choices.arm.eq(arm)].iloc[0]
                model, _ = fit_t(x[arm][fit], e_fit, people[fit], c.penalty, c.df)
                save_npz_atomic(OUT / ("scale_" + arm + ".npz"), **asdict(model), degrees_of_freedom=c.df)
                for run in ["aligned","donor"] if arm in ("paired","donor") else ["aligned"]:
                    name = arm + "_" + run
                    f = x["paired" if run == "aligned" else "donor"] if arm in ("paired","donor") else x[arm]
                    scale_t, var_g = model.predict(f[held]), z[name]
                    predictions[name] = scale_t
                    for dist in ("student", "gauss"):
                        if dist == "student":
                            score = student_nll(e_held, scale_t, c.df)
                            half = {p: np.sqrt(scale_t) * stdtrit(c.df,(1+p)/2) for p in level}
                        else:
                            score = parent.gaussian_nll(e_held, var_g)
                            half = {p: np.sqrt(var_g) * parent.ndtri((1+p)/2) for p in level}
                        frame = pd.DataFrame(dict(subject=people[held], event=meta.id.iloc[held].to_numpy(),
                                                  model=dist+"_"+name, nll=score.reshape(len(held), -1).mean(1)))
                        records.append(frame.assign(**interval_metrics(e_held, half)))
        save_npz_atomic(OUT / "student_scale_squared.npz", ids=np.array(meta.id.iloc[held], dtype=str), **predictions)
        events = pd.concat(records, ignore_index=True)
        events.to_csv(OUT / "events.csv.gz", index=False)
        persons = events.groupby(["subject","model"], as_index=False).mean(numeric_only=True)
        persons.to_csv(OUT / "people.csv", index=False)
        means = persons.groupby("model").mean(numeric_only=True)
        paired = persons.pivot(index="subject",columns="model",values="nll")
        pairs = [("gauss_constant_aligned","student_constant_aligned"),("student_constant_aligned","student_hb_aligned"),
                 ("gauss_hb_aligned","student_hb_aligned"),("student_hb_aligned","student_paired_aligned"),
                 ("student_donor_donor","student_paired_aligned"),("student_paired_donor","student_paired_aligned")]
        gains = {}
        for base, candidate in pairs:
            diff = paired[base] - paired[candidate]
            gains[base + "_minus_" + candidate] = {"mean":diff.mean(),"people":diff.to_dict(),"positive":int((diff>0).sum())}
        fig, axes = plt.subplots(1, 2, figsize=(10,4))
        for name, marker in (("gauss_constant_aligned","o"),("student_constant_aligned","s"),("student_hb_aligned","^"),
                             ("student_paired_aligned","D")):
            row=means.loc[name]
            axes[0].plot(level,[row["coverage"+str(round(p*100))] for p in level], marker=marker, label=name.replace("_aligned",""))
            axes[1].plot(paired.index,paired.gauss_constant_aligned-paired[name], marker=marker)
        axes[0].plot(level,level,"k--",lw=1)
        axes[0].set(xlabel="Nominal marginal coverage",ylabel="Observed coverage (person average)")
        axes[1].axhline(0,color="black",lw=.7)
        axes[1].set(xlabel="Development participant",ylabel="NLL reduction vs constant Gaussian")
        handles, labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=4,loc="lower center",fontsize=8)
        fig.tight_layout(rect=(0,.07,1,1))
        fig.savefig(OUT / "calibration.png",dpi=210)
        plt.close(fig)
        parent.write(OUT / "summary.json", dict(status="completed", experiment_id=CFG["experiment_id"], lineage=lineage,
                     identity=identity, selection=choices.to_dict("records"), scores=means.to_dict("index"),
                     gains=gains, elapsed_s=time.monotonic()-started, source_mean=source["mean_ridge"]))
        print(choices.to_string(index=False), flush=True)

if __name__ == "__main__":
    run()
