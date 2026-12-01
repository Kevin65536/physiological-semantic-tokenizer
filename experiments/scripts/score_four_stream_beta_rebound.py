"""Training-only measured bilateral beta retention and task substitution screen."""

import argparse
import itertools
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.metrics import roc_auc_score
import yaml

import evaluate_four_stream_interaction as source
import score_four_stream_downstream as judge
from run_dual_component_tokenizer import owner_lock
from src.analysis.four_stream_block_ridge import kernel_block
from src.utils.io import file_sha256, write_json


ROOT = source.ROOT
CONFIG = source.CONFIG.with_name("four_stream_beta_rebound_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = ROOT / CFG["output"]
TASKS = tuple(judge.TASK_LABELS)
FIT = CFG["fit"]
THRESHOLD = CFG["engineering_threshold"]
ACTIVE = slice(*CFG["target"]["active_slots"])
TAIL = slice(*CFG["target"]["tail_slots"])


def validate():
    older = yaml.safe_load(source.CONFIG.read_text())
    if (CFG["scope"] != older["scope"] or THRESHOLD != older["engineering_threshold"]
            or CFG["representations"] != older["representations"]
            or set(CFG["sites"]) != set(TASKS) or FIT["ridge"] != older["readout"]["ridge"]
            or ACTIVE != slice(3, 7) or TAIL != slice(11, 15)
            or CFG["target"]["band_hz"] != [13, 30] or CFG["target"]["direction"] != "positive_for_task"):
        raise ValueError("unexpected beta screen support or sign")
    panel = source.capacity.training.expanded.CFG["sites"]
    if any(CFG["sites"][task] != panel[task][0][2:] for task in TASKS):
        raise ValueError("original motor sensor order changed")
    prior = pd.read_csv(ROOT / CFG["prior"])
    matched = prior[(prior.name == "motor_beta_rebound_lr") & prior.passes_both]
    if len(matched) != 1 or matched.iloc[0].sign != 1 or matched.iloc[0].source != "wg":
        raise ValueError("frozen beta transfer rationale changed")
    return older


def contrast(raw):
    beta = raw[:, 0, 2:4, :, 3].astype(float)
    difference = beta[:, 0] - beta[:, 1]
    return difference[:, TAIL].mean(1) - difference[:, ACTIVE].mean(1), difference[:, 1] - difference[:, 0]


def attribute_block(values):
    slots = np.r_[np.arange(3, 7), np.arange(11, 15)]
    return values[:, :2, 2:4][:, :, :, slots].reshape(len(values), -1)


def person_association(meta, positive, beta, pre):
    def group_auc(frame, columns):
        rows = []
        for _, group in frame.groupby(columns, sort=True):
            if group.label.nunique() == 2:
                rows.append(dict(subject=group.subject.iat[0], record=group.record.iat[0],
                                 beta=roc_auc_score(group.label, group.beta),
                                 precue=roc_auc_score(group.label, group.precue)))
        if not rows:
            raise ValueError("no comparable ordinal or record pairs")
        records = pd.DataFrame(rows).groupby(["subject", "record"])[["beta", "precue"]].mean()
        return records.groupby("subject").mean()

    frame = meta.assign(label=positive, beta=beta, precue=pre,
                        ordinal_group=meta.event // CFG["target"]["adjacent_ordinals"])
    complete = group_auc(frame, ["subject", "record"])
    adjacent = group_auc(frame, ["subject", "record", "ordinal_group"])
    if len(complete) != meta.subject.nunique() or not complete.index.equals(adjacent.index):
        raise ValueError("association person denominator changed")
    rows = complete.join(adjacent, rsuffix="_adjacent")
    g = CFG["association"]
    passed = bool(rows.beta.mean() >= g["auc"] and rows.beta_adjacent.mean() >= g["adjacent_ordinal_auc"]
                  and rows.beta.mean() > rows.precue.mean()
                  and (rows.beta > 0.5).mean() >= g["positive_people_fraction"])
    return rows.reset_index(), dict(passed=passed, **rows.mean().to_dict(),
                                     positive_people=int(rows.beta.gt(0.5).sum()), people=len(rows))


def grid_predict(parts, y, fit, held, combinations):
    kernels = [kernel_block(block, fit, held) for block in parts]
    mu = y[fit].mean(0)
    scores = []
    for weights in combinations:
        k = sum(w * a for w, (a, _) in zip(weights, kernels, strict=True)) / sum(weights)
        q = sum(w * b for w, (_, b) in zip(weights, kernels, strict=True)) / sum(weights)
        values, vectors = eigh(k, check_finite=False)
        rhs = vectors.T @ (y[fit] - mu)
        cross = q @ vectors
        for penalty in FIT["ridge"]:
            scores.append(mu + cross @ (rhs / (values.clip(0)[:, None] + penalty)))
    return np.stack(scores)


def nested(meta, y, parts, weights, *, task_labels):
    people = meta.subject.to_numpy()
    rows = np.arange(len(meta))
    scores = np.full_like(y, np.nan, dtype=float)
    sd = np.full_like(y, np.nan, dtype=float)
    settings = []
    for outer, (train, held) in enumerate(source.capacity.folds_for(meta, FIT["outer_folds"], rows)):
        if "outer_fold" in meta and not meta.outer_fold.iloc[held].eq(outer).all():
            raise ValueError("retained previous OOF person assignment changed")
        fits = []
        for a, b in source.capacity.folds_for(meta, FIT["inner_folds"], train):
            forecast = grid_predict(parts, y, a, b, weights)
            if task_labels:
                fits.append(source.capacity.person_errors(forecast, y[b], people[b]))
            else:
                if np.any(y[a].std(0) <= 1e-10):
                    raise ValueError("no fitting-person beta variation")
                loss = np.square((forecast - y[b]) / y[a].std(0)).mean(2)
                fits.append(sum(loss[:, people[b] == p].mean(1) for p in np.unique(people[b])))
        choice = int(np.argmin(np.sum(fits, axis=0)))
        setting, ridge = divmod(choice, len(FIT["ridge"]))
        scores[held] = grid_predict(parts, y, train, held, [weights[setting]])[ridge]
        sd[held] = y[train].std(0)
        settings.append(dict(outer_fold=outer, weights=list(weights[setting]), ridge=FIT["ridge"][ridge]))
    if not np.isfinite(scores).all() or not np.isfinite(sd).all():
        raise ValueError("incomplete nested held-person scores")
    return scores, sd, settings


def fidelity(meta, measured, latent, hard):
    frame = meta[judge.EVENT_COLUMNS].assign(measured_beta_db=measured)
    choices = []
    for stage, values in (("latent", latent), ("id", hard)):
        prediction, sd, selected = nested(meta, measured[:, None], [attribute_block(values)], [(1,)], task_labels=False)
        frame[stage + "_beta_db"] = prediction[:, 0]
        frame[stage + "_nmse"] = np.square((prediction[:, 0] - measured) / sd[:, 0])
        choices.extend(dict(s, method=stage) for s in selected)
    people = frame.groupby("subject")[["latent_nmse", "id_nmse"]].mean()
    d = people.id_nmse - people.latent_nmse
    gate = CFG["fidelity"]
    passed = bool(d.mean() >= gate["minimum_hard_minus_latent_nmse"] and d.gt(0).mean() >= gate["positive_people_fraction"])
    return frame, dict(passed=passed, **people.mean().to_dict(), hard_minus_latent=float(d.mean()),
                       positive_people=int(d.gt(0).sum()), people=len(d)), choices


def outcomes(meta, raw, hard, true_beta, pre, prior):
    label = judge.TASK_LABELS[meta.task.iat[0]]
    y = np.eye(2)[meta.condition.map(label.index)]
    ratios = FIT["hb_eeg_ratio"]
    base_weights = [(1, r) for r in ratios]
    extra_weights = [(1, r, b) for r, b in itertools.product(ratios, FIT["beta_block_weight"])]
    ordinal = pd.get_dummies(meta.record + ":" + meta.event.astype(str), dtype=float).to_numpy()
    blocks = {"raw": [raw[:, :1],raw[:, 1:]], "id": [hard[:, :2],hard[:, 2:]]}
    designs = {"raw_matched": (blocks["raw"],base_weights), "id_matched": (blocks["id"],base_weights),
               "raw_true_beta": ([*blocks["raw"],true_beta[:, None]],extra_weights),
               "id_true_beta_diagnostic": ([*blocks["id"],true_beta[:, None]],extra_weights),
               "ordinal": ([ordinal],[(1,)]), "precue": ([pre[:, None]],[(1,)]),
               "ordinal_true_beta": ([ordinal,true_beta[:, None]],[(1,b) for b in FIT["beta_block_weight"]])}
    output, choices = {}, []
    persons = {}
    for name, (inputs, weights) in designs.items():
        estimate, _, selected = nested(meta, y, inputs, weights, task_labels=True)
        output[name] = meta[judge.EVENT_COLUMNS].assign(prediction=np.asarray(label)[estimate.argmax(1)],
                                                        task_margin=estimate[:, 1] - estimate[:, 0], method=name)
        persons[name, 0] = judge.event_scores(output[name], meta, meta.task.iat[0])
        choices.extend(dict(s, method=name) for s in selected)
    for (method,seed), frame in prior.groupby(["method","reader_seed"]):
        persons[method,int(seed)] = judge.event_scores(frame, meta, meta.task.iat[0])
    candidate = persons.pop(("id_true_beta_diagnostic",0))
    controls = ("ordinal", "precue", "ordinal_true_beta")
    scores, comparisons = [], []
    for (name,seed), ref in persons.items():
        people, stats = judge.compare_people(candidate, ref, THRESHOLD)
        primary = name not in controls
        scores.append(dict(task=meta.task.iat[0], status="scored", reference=name, seed=seed, fair=primary, **stats))
        comparisons.append(people.assign(reference=name, task=meta.task.iat[0], seed=seed, fair=primary))
    _, ordinal_gain = judge.compare_people(persons["ordinal_true_beta",0], persons["ordinal",0], THRESHOLD)
    return pd.concat(output.values()), scores, pd.concat(comparisons), choices, ordinal_gain


def synthetic():
    rng = np.random.default_rng(1301)
    n = 72
    subject = np.repeat(np.arange(12), 6)
    label = np.tile([0, 1], n // 2)
    meta = pd.DataFrame(dict(subject=subject, record="a", event=np.tile(np.arange(6), 12), task="wg"))
    planted = label * 4 + rng.normal(size=n)
    base = rng.normal(size=(n,2,4,15,8))
    base[:,0,2,TAIL,3] += planted[:, None]
    beta, pre = contrast(base)
    reversed_montage = base.copy()
    reversed_montage[:,:,2:4] = reversed_montage[:,:,[3,2]]
    np.testing.assert_allclose(contrast(reversed_montage)[0], -beta)
    positive = person_association(meta,label,beta,pre)[1]
    negative = person_association(meta,label,-beta,pre)[1]
    fit, _, _ = nested(meta, np.eye(2)[label], [planted[:,None]], [(1,)], task_labels=True)
    if not positive["passed"] or negative["passed"] or (fit.argmax(1)==label).mean() < 0.9:
        raise ValueError("synthetic endpoint orientation or held-person prediction failed")
    return {"planted": positive, "sign_reversed": negative}


def plot_readouts(tasks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(tasks), 2, figsize=(11, 6.4), layout="constrained")
    for row, task in enumerate(tasks):
        attr = pd.read_csv(path/task/"fidelity_predictions.csv").groupby("subject")[["latent_nmse", "id_nmse"]].mean()
        axes[row, 0].scatter(attr.latent_nmse, attr.id_nmse, label="One point per person")
        lo, hi = attr.min().min(), attr.max().max()
        axes[row, 0].plot([lo, hi], [lo, hi], "--", color=".5")
        axes[row, 0].set(xlabel="Continuous beta NMSE", ylabel="Hard-ID beta NMSE", title=task.replace("_", " "))
        local = pd.read_csv(path/task/"paired_people.csv")
        for offset, (ref,label) in enumerate((("id_matched","Unchanged ID"),("raw_true_beta","Raw + explicit beta"))):
            values = local[local.reference.eq(ref)].delta_ba
            axes[row, 1].scatter(values, offset + np.linspace(-.1,.1,len(values)), label=label)
        axes[row, 1].axvline(0,color=".5",lw=1)
        axes[row, 1].axvline(THRESHOLD["paired_mean_ba_increase"],color=".5",lw=1,ls="--")
        axes[row, 1].set(xlabel="True-beta substitution minus reference BA", yticks=[0,1],
                         yticklabels=["Unchanged ID","Raw + explicit beta"])
    fig.savefig(path/"beta_rebound.png",dpi=200)
    plt.close(fig)


def screen(config):
    with owner_lock(OUT, "controller"):
        if (OUT/"summary.json").exists():
            return
        start = time.monotonic()
        write_json(OUT/"synthetic.json", synthetic())
        reference = pd.read_csv(ROOT/CFG["retained_references"], usecols=[*judge.PREDICTION_COLUMNS,"reader_seed","outer_fold"])
        if set(reference.scope) != {"training_outer_oof"} or set(reference.task) != set(TASKS):
            raise ValueError("expected only the retained training OOF comparators")
        results, comparisons = {}, []
        for task in TASKS:
            meta, index, paths, lineage, layout = source.task_input(config,task)
            prior = reference[reference.task.eq(task)]
            roster = prior[["id","outer_fold"]].drop_duplicates().set_index("id", verify_integrity=True)
            meta["outer_fold"] = roster.outer_fold.reindex(meta.id).to_numpy()
            if not np.isfinite(meta.outer_fold).all():
                raise ValueError("previous held training folds are incomplete")
            arrays = {}
            for name in ("raw","latent","id"):
                arrays[name], lineage[name] = source.load_train_rows(paths[name],index,layout)
            measured, pre = contrast(arrays["raw"])
            label = meta.condition.eq(judge.TASK_LABELS[task][1])
            people, association = person_association(meta,label,measured,pre)
            retained, gap, fit_choices = fidelity(meta,measured,arrays["latent"],arrays["id"])
            predictions, scores, paired_people, task_choices, ordinal = outcomes(meta,arrays["raw"],arrays["id"],measured,pre,prior)
            directory = OUT/task
            directory.mkdir(exist_ok=True)
            people.to_csv(directory/"association_people.csv",index=False)
            retained.to_csv(directory/"fidelity_predictions.csv",index=False)
            predictions.to_csv(directory/"task_predictions.csv.gz",index=False)
            paired_people.to_csv(directory/"paired_people.csv",index=False)
            pd.concat([pd.DataFrame(fit_choices).assign(endpoint="fidelity"),
                       pd.DataFrame(task_choices).assign(endpoint="task")]).to_csv(directory/"selection.csv", index=False)
            comparisons.extend(scores)
            results[task] = dict(association=association, fidelity=gap, ordinal_plus_beta=ordinal,
                                 events=len(meta),lineage=lineage)
            print(task,association,gap,flush=True)
        table = pd.DataFrame(comparisons)
        table.to_csv(OUT/"paired_scores.csv",index=False)
        local = table[table.reference.eq("id_matched")]
        fair = table[table.fair]
        raw_pass = all(r["association"]["passed"] for r in results.values())
        gap_pass = all(r["fidelity"]["passed"] for r in results.values())
        local_tasks = judge.passing_tasks(local,TASKS)
        full_tasks = judge.passing_tasks(fair,TASKS)
        plot_readouts(TASKS, OUT)
        write_json(OUT/"summary.json",dict(status="completed",train_only=True, results=results,
                   local_tasks=local_tasks, potential_full_tasks=full_tasks,
                   local_training_supported=bool(raw_pass and local_tasks and (gap_pass or local.primary_pass.all())),
                   full_training_hypothesis=bool(raw_pass and gap_pass and full_tasks),
                   config_sha256=file_sha256(CONFIG), code_sha256=file_sha256(Path(__file__)),
                   retained_references_sha256=file_sha256(ROOT/CFG["retained_references"]),
                   wall_seconds=time.monotonic()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic","screen"))
    stage = parser.parse_args().stage
    config = validate()
    if stage == "synthetic":
        print(synthetic())
    else:
        screen(config)


if __name__ == "__main__":
    main()
