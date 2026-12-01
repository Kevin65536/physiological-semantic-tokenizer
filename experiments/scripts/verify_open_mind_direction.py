"""Recompute MIND held-person scores and export only aggregate results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import file_sha256

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind/direction_vendor_v5_1"
STRATA = ["subject", "run", "session", "value"]


def person_average(rows, measures):
    per_class = rows.groupby(STRATA)[measures].mean()
    per_half = per_class.groupby(level=["subject", "run", "session"]).mean()
    return per_half.groupby(level=["subject", "run"]).mean().groupby(level="subject").mean()


def check_utility(path):
    local = pd.read_csv(path / "utility_predictions_local.csv", float_precision="round_trip")
    reported = pd.read_csv(path / "utility_people.csv", dtype={"pair": str})
    estimates = []
    for (task, method, seed), frame in local.groupby(["task", "method", "seed"]):
        frame = frame.copy()
        four = task == "four_way"
        prob = frame[[f"p_{i}" for i in range(4 if four else 2)]].to_numpy()
        if not np.isfinite(prob).all() or np.any(prob <= 0):
            raise ValueError("invalid published class probabilities in the local ledger")
        # Each probability is rounded in the parent logit's dtype before CSV serialization.
        eps = np.finfo(np.float32 if seed >= 0 else np.float64).eps
        np.testing.assert_allclose(prob.sum(1), 1, rtol=0, atol=prob.shape[1]*eps)
        labels = frame.value.to_numpy() - 4
        if not four:
            labels %= 2
        frame["ba"] = (prob.argmax(1) == labels).astype(float)
        np.testing.assert_array_equal(frame["correct"], frame["ba"])
        nll = -np.log(prob[np.arange(len(frame)), labels])
        # Neural logits and their logged probabilities were computed in float32.
        np.testing.assert_allclose(frame["nll"], nll, rtol=5*eps, atol=5*eps)
        frame["nll"] = nll
        for pair, included in (("all", frame), ("1", frame[frame.session.eq(1)]), ("2", frame[frame.session.eq(2)])):
            scores = person_average(included, ["ba", "nll"]).assign(task=task, method=method, seed=seed, pair=pair)
            estimates.append(scores.reset_index())
    keys = ["subject", "task", "method", "seed", "pair"]
    expected = reported.set_index(keys).sort_index()
    actual = pd.concat(estimates).set_index(keys).sort_index()
    pd.testing.assert_index_equal(expected.index, actual.index)
    np.testing.assert_allclose(expected["ba"], actual["ba"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(expected["nll"], actual["nll"], rtol=5e-7, atol=1e-7)
    return reported, len(local)


def check_mechanism(path):
    events = pd.read_csv(path / "mechanism_events_local.csv")
    h = events.loc[events.split.eq("validation")].reset_index(drop=True)
    reported = pd.read_csv(path / "mechanism_people.csv")
    fits = json.loads((path / "fits.json").read_text())["final"]
    estimates = []
    with np.load(path / "mechanism_predictions_local.npz", allow_pickle=False) as outputs:
        for side in ("C3", "C4"):
            target = outputs[f"{side}__truth__-1"]
            fitting_scales = []
            for fit in fits:
                if fit["family"] == "mechanism" and fit["side"] == side:
                    with np.load((ROOT / fit["path"]).with_suffix(".npz"), allow_pickle=False) as artifact:
                        np.testing.assert_array_equal(artifact["truth"], target)
                        np.testing.assert_array_equal(artifact["held"], np.flatnonzero(events.split.eq("validation")))
                        fitting_scales.append(artifact["fitting_sd"])
            scale = fitting_scales[0]
            for other in fitting_scales[1:]:
                np.testing.assert_array_equal(other, scale)
            for key in outputs.files:
                region, model, seed = key.split("__")
                if region != side or model in ("lag_weights", "truth"):
                    continue
                sq = ((outputs[key] - target) / scale)**2
                for name, cell in (("both", slice(None)), ("HbO", slice(0, None, 2)), ("HbR", slice(1, None, 2))):
                    scores = sq[..., cell].reshape(len(h), -1).mean(1)
                    avg = person_average(h.assign(nmse=scores), ["nmse"])
                    estimates.append(avg.reset_index().assign(color=name, method=model, seed=int(seed), side=side))
    keys = ["subject", "side", "color", "method", "seed"]
    expected, actual = (frame.set_index(keys).sort_index() for frame in (reported, pd.concat(estimates)))
    pd.testing.assert_index_equal(expected.index, actual.index)
    np.testing.assert_allclose(expected.nmse, actual.nmse, rtol=1e-9, atol=1e-10)
    return reported


def check_optimization(path):
    inner = json.loads((path / "fit_selection.json").read_text())
    final = json.loads((path / "fits.json").read_text())
    if inner["selection"] != final["selected"]:
        raise ValueError("inner selection and final training budgets differ")
    output = {}
    for family, score in (("mechanism", "held_nmse"), ("utility", "held_nll")):
        fits = [fit for fit in inner["fits"] if fit["family"] == family]
        external = [fit for fit in final["final"] if fit["family"] == family]
        curves = pd.DataFrame([dict(arm=f["arm"], side=f["side"], seed=f["seed"],
                                    fold=f["fold"], **row) for f in fits for row in f["curves"]])
        if curves.duplicated(["arm", "side", "seed", "fold", "epoch"]).any():
            raise ValueError("duplicate internal training curve entry")
        budgets = curves.groupby("epoch")[score].mean().sort_index()
        saved = final["selected"][family]
        for epoch, risk in budgets.items():
            np.testing.assert_allclose(risk, saved["held_training_person"][str(epoch)], rtol=1e-12)
        selected = int(budgets[budgets <= budgets.min() + .005].index.min())
        if selected != saved["epochs"] or any(f["landmarks"] != [selected] for f in external):
            raise ValueError("external training used a different budget from grouped selection")
        units = ["arm", "side", "seed"]
        expected = curves[units].drop_duplicates().sort_values(units).reset_index(drop=True)
        observed = pd.DataFrame(external)[units].sort_values(units).reset_index(drop=True)
        pd.testing.assert_frame_equal(observed, expected)
        output[family] = dict(selected_epochs=selected, cap_censored=saved["cap_censored"],
                              inner_fits=len(fits), final_fits=len(external),
                              parameter_counts={f["arm"]: f["parameters"] for f in external},
                              mean_inner_risk={str(k): float(v) for k, v in budgets.items()})
    return output


def run(path=RUN):
    s = json.loads((path / "summary.json").read_text())
    if s["status"] != "completed":
        raise ValueError("only a terminal measured analysis can be reported")
    utility, trials = check_utility(path)
    mechanism = check_mechanism(path)
    utility_avg = (utility.query("pair=='all'").groupby(["task", "subject", "method"])[["ba","nll"]]
                   .mean().groupby(["task","method"]).mean())
    mech_avg = (mechanism.groupby(["side","color","subject","method"]).nmse.mean()
                .groupby(["side","color","method"]).mean())
    export = dict(status="completed", canonical_summary_sha256=file_sha256(path / "summary.json"),
                  experiment=s["identity"]["experiment"], utility_predictions_replayed=trials,
                  optimization=check_optimization(path),
                  utility_person_scores_checked=len(utility), mechanism_person_scores_checked=len(mechanism),
                  qualification={split: {k: row[k] for k in
                    ("planned", "strict_support", "mechanism_scored", "utility_scored", "people")}
                    for split,row in s["denominators"].items()},
                  utility=utility_avg.reset_index().to_dict("records"),
                  mechanism=mech_avg.reset_index().to_dict("records"),
                  utility_contrasts=s["utility"], mechanism_contrasts=s["mechanism"],
                  coordinate="Native vendor absorbance, samplewise relative Hb indices and original Curry device markers.",
                  license="Academic, noncommercial use; MIND v4, CC BY-NC 4.0, doi:10.57760/sciencedb.34326.")
    aux = s["auxiliary_sensitivity"]
    if aux:
        export["auxiliary"] = {k:aux[k] for k in ("status","people","trials","fit_trials","held_trials",
                           "mechanism_nmse","mechanism_person_paired_gains","utility","utility_person_paired_gains") if k in aux}
    dest = path / "verified_public_summary.json"
    if dest.exists() and json.loads(dest.read_text()) != export:
        raise ValueError("aggregate export no longer matches the stored predictions")
    if not dest.exists():
        temp = dest.with_suffix(".pending")
        temp.write_text(json.dumps(export, indent=2, allow_nan=False) + "\n")
        temp.replace(dest)
    return export


if __name__ == "__main__":
    run()
