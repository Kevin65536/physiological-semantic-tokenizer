"""Fit lagged shape-word models and verify exact held-event sequence controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits
import yaml

import train_open_hb_factorized as parent
from run_dual_component_tokenizer import owner_lock
from src.analysis import hb_shape_sequence as sequence
from src.analysis.four_stream_bridge import grouped_folds
from src.utils.io import file_sha256, save_npz_atomic, write_json


SOURCE = parent.upstream
CONFIG = SOURCE.CONFIG.with_name("open_shape_sequence_v1.yaml")
OUT = parent.OUTPUT.with_name("shape_sequence")
ANA = ("analog", "analog_two", "analog_older_word", "analog_dwell", "analog_dwell_older_word")
V = sequence.K
P = 4 * len(sequence.TARGETS)


def load_contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-SHAPE-SEQUENCE-v1"
            or cfg["parent"] != parent.CONFIG.name or SOURCE.fixed.ROOT / cfg["output"] != OUT
            or cfg["scope"] != dict(datasets=list(SOURCE.DATASETS.values()), tasks=list(SOURCE.DATASETS),
                                    splits=list(SOURCE.SPLITS), test="forbidden", protected="forbidden",
                                    intent="previously_used_public_development")
            or cfg["shape"] != dict(sites=4, clips_per_event=5, seconds_per_clip=6, words=16, target_clip_indices=[2, 3, 4])
            or cfg["seeds"] != list(SOURCE.SEEDS) or cfg["training"]["folds"] != 3
            or cfg["evaluation"]["possible_arms"] != [*sequence.ARMS, *ANA]
            or cfg["exact_null"]["minimum_event_start_spacing_s"] != 30 or cfg["exact_null"]["randomized_replays"] != 127):
        raise ValueError("unregistered Hb shape sequence protocol")
    _, lineage = parent.contract()
    path = parent.OUTPUT / "summary.json"
    summary = json.loads(path.read_text())
    if (summary["status"] != "completed" or summary["identity"] != lineage
            or any(file_sha256(parent.OUTPUT / name) != sha for name, sha in summary["files"].items()
                   if name.endswith(("_ids.npz", "/done.json")))):
        raise ValueError("parent factorized hard-code evidence changed")
    return cfg, summary, dict(src={str(Path(f).resolve().relative_to(SOURCE.fixed.ROOT)): file_sha256(f)
                                   for f in (__file__, sequence.__file__, CONFIG)},
                              parent_summary_sha256=file_sha256(path))


def fit_options(keys, people, folds, candidates):
    chosen = {}
    scores = []
    for name in sequence.ARMS[1:]:
        losses = {}
        for candidate in candidates:
            choice = dict.fromkeys(sequence.ARMS[1:], candidate)
            choice.update(chosen)
            risk = []
            for fit, held, table in folds:
                held_keys = tuple(key[held] for key in keys)
                nll = bits(table.predict(held_keys, choice)[name], keys[-1][held])
                risk.extend(person_values(people[held], nll))
            losses[candidate] = np.mean(risk)
            scores.append(dict(arm=name, tuning=candidate, held_person_bits=losses[candidate]))
        chosen[name] = float(min(losses, key=losses.get))
    return chosen, scores


def person_values(people, losses):
    return [losses[people == p].mean() for p in np.unique(people)]


def bits(probs, target):
    likelihood = probs[np.arange(len(probs)), target]
    return -np.log2(np.maximum(likelihood, 1e-12))


def weights(people):
    _, inv, counts = np.unique(people, return_inverse=True, return_counts=True)
    return len(people) / (len(counts) * counts[inv])


def analog_features(descriptors, keys):
    ctx, current, dwell, older, _ = keys
    last = descriptors[..., sequence.TARGETS - 1, :].reshape(len(ctx), -1)
    previous = descriptors[..., sequence.TARGETS - 2, :].reshape(len(ctx), -1)
    baseline = np.column_stack([np.eye(24)[ctx], last])
    dwell_now = np.column_stack([np.eye(V)[current], np.eye(4)[dwell]])
    earlier = np.eye(V)[older]
    return {
        "analog": baseline,
        "analog_two": np.column_stack([baseline, previous]),
        "analog_older_word": np.column_stack([baseline, earlier]),
        "analog_dwell": np.column_stack([baseline, dwell_now]),
        "analog_dwell_older_word": np.column_stack([baseline, dwell_now, earlier]),
    }


def analog_scale(features, idx, weight):
    center = np.average(features[idx], axis=0, weights=weight)
    sd = np.sqrt(np.average(np.square(features[idx] - center), axis=0, weights=weight))
    # Stable scale for rare contextual indicators.
    return center, np.maximum(sd, .15)


def classifier(features, fit, held, y, people, c):
    w = weights(people[fit])
    center, scale = analog_scale(features, fit, w)
    model = LogisticRegression(C=c, max_iter=600)
    model.fit((features[fit] - center) / scale, y[fit], sample_weight=w)
    if model.n_iter_.max() >= model.max_iter:
        raise ValueError("analog control did not converge")
    probability = np.zeros((len(held), V))
    probability[:, model.classes_] = model.predict_proba((features[held] - center) / scale)
    return probability * (1 - 1e-8) + (1e-8 / V), dict(
        coefficients=model.coef_, intercept=model.intercept_, center=center, scale=scale, classes=model.classes_)


def ridge_wave(features, target, fit, held, people, c):
    w = weights(people[fit])
    center, scale = analog_scale(features, fit, w)
    model = Ridge(alpha=1/c)
    model.fit((features[fit] - center) / scale, target[fit], sample_weight=w)
    return model.predict((features[held] - center) / scale), dict(
        coefficients=model.coef_, intercept=model.intercept_, center=center, scale=scale)


def make_features(raw, codec, ids, condition, mapping):
    qty = len(condition)
    raw = raw.reshape(qty, 4, 5, 60, 2)
    _, _, normalized = parent.model.factors(raw.reshape(-1, 60, 2) / codec.scale, codec.floor)
    normalized = normalized.reshape(raw.shape)
    keys = sequence.design(mapping[ids], condition)
    descriptors = sequence.analog_descriptors(raw, normalized, codec.scale)
    # Shape at t−1 and actual hidden target shape share the trained codec coordinate.
    shape = normalized[..., sequence.TARGETS, :, :].reshape(-1, 120)
    previous = normalized[..., sequence.TARGETS - 1, :, :].reshape(-1, 120)
    return keys, analog_features(descriptors, keys), shape, previous


def exact_audit(cfg, words, meta, condition, table, choice):
    rng = np.random.default_rng(cfg["exact_null"]["seed"])
    rows = []
    replays = cfg["exact_null"]["randomized_replays"]
    n_evt = len(meta)
    ctx, now, dwell, old, target = sequence.design(words, condition)
    original = table.predict((ctx, now, dwell, old, target), choice)
    for phase, cut in enumerate(sequence.TARGETS - 1):
        pairs = sequence.exact_pairs(words, meta, cut, cfg["exact_null"]["minimum_event_start_spacing_s"])
        for a, b, site in pairs:
            local = words[[a, b], site].copy()
            swapped = local.copy()
            swapped[:, cut + 1:] = local[::-1, cut + 1:]
            for expected, observed in zip(sequence.count_invariants(local), sequence.count_invariants(swapped), strict=True):
                np.testing.assert_array_equal(expected, observed)
        a, b, s = pairs.T
        i = (a * 4 + s) * 3 + phase
        j = (b * 4 + s) * 3 + phase
        natural = bits(original["dwell"], target) - bits(original["second"], target)
        target_i, target_j = target[i], target[j]
        def swapped_for(arm, ii, jj):
            return -np.log2(original[arm][ii, jj])
        swapped_i = swapped_for("dwell", i, target_j) - swapped_for("second", i, target_j)
        swapped_j = swapped_for("dwell", j, target_i) - swapped_for("second", j, target_i)
        flip = rng.random((replays, len(i))) < .5
        subject = meta.subject.to_numpy()
        for who in np.unique(subject):
            group = subject[a] == who
            original_gain = .5 * (natural[i[group]] + natural[j[group]])
            swapped_gain = .5 * (swapped_i[group] + swapped_j[group])
            distribution = np.where(flip[:, group], swapped_gain[None], original_gain[None])
            n_pairs = int(group.sum())
            null = distribution.mean(axis=1) if n_pairs else np.full(replays, np.nan)
            rows.append(dict(subject=who, phase=int(cut + 1), offered=int((subject == who).sum())*4,
                             matched_pairs=n_pairs, matched_transitions=2*n_pairs,
                             natural_bits=float(original_gain.mean()) if n_pairs else np.nan,
                             null_mean=float(null.mean()) if n_pairs else np.nan,
                             null_p05=float(np.percentile(null, 5)) if n_pairs else np.nan,
                             null_p95=float(np.percentile(null, 95)) if n_pairs else np.nan,
                             mean_swapped_transitions=float(2 * flip[:, group].sum(1).mean())))
        np.testing.assert_array_less(len(i) + len(j) - 1, n_evt * 4)
    return pd.DataFrame(rows)


def family_spread(shape, target, prototypes, meta):
    people = np.repeat(meta.subject.to_numpy(), P)
    rows = []
    slope_time = (np.arange(60) - 29.5) / 10
    slopes = np.einsum("ntc,t->nc", shape.reshape(-1,60,2), slope_time) / (slope_time @ slope_time)
    for who, code in product(np.unique(people), range(V)):
        idx = (people == who) & (target == code)
        if idx.any():
            difference = shape[idx] - prototypes[code]
            rows.append(dict(subject=who, word=code, clips=int(idx.sum()), normalized_shape_mse=float(np.mean(difference**2)),
                             mean_HbO_slope=float(slopes[idx, 0].mean()), sd_HbO_slope=float(slopes[idx, 0].std()),
                             mean_HbR_slope=float(slopes[idx, 1].mean()), sd_HbR_slope=float(slopes[idx, 1].std())))
    return pd.DataFrame(rows)


def one_seed(cfg, task, seed, fit, held, fitted, anchor):
    started = time.monotonic()
    m, raw, _, _ = fit
    h, observed, _, _ = held
    mapping = sequence.align_words(fitted.shapes, anchor)
    prototypes = fitted.shapes[np.argsort(mapping)].reshape(V, -1)
    labels = m.condition.unique()
    if len(labels) != 2 or set(h.condition) != set(labels):
        raise ValueError("expected two known conditions in both task partitions")
    classes = sorted(labels)
    tr_c = pd.Categorical(m.condition, categories=classes).codes
    dev_c = pd.Categorical(h.condition, categories=classes).codes
    train_ids = fitted.encode(raw, False)[:, 3].reshape(-1, 4, 5)
    all_dev = fitted.encode(observed, False).reshape(-1, 4, 5, 4)
    with np.load(parent.OUTPUT / f"{task}_ids.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["events"], h.id.to_numpy())
        np.testing.assert_array_equal(all_dev.reshape(-1, 4), archive[f"codes_fit_{seed}"])
    dev_ids = all_dev[..., 3]
    tr_keys, train_analog, y_wave, _ = make_features(raw, fitted, train_ids, tr_c, mapping)
    held_keys, dev_analog, observed_wave, previous_wave = make_features(observed, fitted, dev_ids, dev_c, mapping)
    tr_y, dev_y = tr_keys[-1], held_keys[-1]
    train_people = np.repeat(m.subject.to_numpy(), P)
    dev_people = np.repeat(h.subject.to_numpy(), P)
    full_fit = np.arange(len(train_people))
    full_held = len(train_people) + np.arange(len(dev_people))
    if set(train_people) & set(dev_people):
        raise ValueError("training participant entered the held scoring partition")
    folds = grouped_folds(train_people, full_fit, cfg["training"]["folds"])
    fold_tables = [(a, b, sequence.fit_tables(tuple(key[a] for key in tr_keys), train_people[a])) for a,b in folds]
    table = sequence.fit_tables(tr_keys, train_people)
    choice, training_scores = fit_options(tr_keys, train_people, fold_tables, cfg["training"]["pseudocounts"])
    prediction = table.predict(held_keys, choice)
    all_y = np.r_[tr_y, dev_y]
    all_wave = np.r_[y_wave, observed_wave]
    all_people = np.r_[train_people, dev_people]
    states = {"table_"+name: field for name, field in vars(table).items()}
    best = {}
    wave_p = {"persistence": previous_wave}
    for arm in (*ANA, "analog_wave_ridge"):
        fields = "analog_two" if arm == "analog_wave_ridge" else arm
        x = np.r_[train_analog[fields], dev_analog[fields]]
        risks = []
        for candidate in cfg["training"]["analog_c"]:
            risk = []
            for a, b in folds:
                if arm == "analog_wave_ridge":
                    p, _ = ridge_wave(x, all_wave, a, b, all_people, candidate)
                    loss = np.square(p - all_wave[b]).mean(1)
                else:
                    p, _ = classifier(x, a, b, all_y, all_people, candidate)
                    loss = bits(p, all_y[b])
                risk.extend(person_values(all_people[b], loss))
            risks.append(float(np.mean(risk)))
            training_scores.append(dict(arm=arm, tuning=candidate, held_person_bits=np.mean(risk)
                                        if arm != "analog_wave_ridge" else None,
                                        held_person_normalized_wave_mse=np.mean(risk) if arm == "analog_wave_ridge" else None))
        best[arm] = cfg["training"]["analog_c"][np.argmin(risks)]
        if arm == "analog_wave_ridge":
            wave_p[arm], coef = ridge_wave(x, all_wave, full_fit, full_held, all_people, best[arm])
        else:
            prediction[arm], coef = classifier(x, full_fit, full_held, all_y, all_people, best[arm])
        states.update({f"{arm}_{field}": value for field,value in coef.items()})
    save_npz_atomic(OUT / f"{task}_{seed}_models.npz", **states, alignment=mapping)
    states = {}
    rows = []
    wave_p.update({name: pred @ prototypes for name, pred in prediction.items()})
    for name, reconstructed in wave_p.items():
        err = np.square(reconstructed - observed_wave).mean(1)
        categorical = bits(prediction[name], dev_y) if name in prediction else np.full(len(dev_y), np.nan)
        event_ids = np.repeat(h.id.to_numpy(), P)
        rows.append(pd.DataFrame(dict(subject=dev_people, event=event_ids, site_index=np.tile(np.repeat(np.arange(4),3),len(h)),
                                      target_clip=np.tile(sequence.TARGETS,4*len(h)), arm=name, log2_loss=categorical,
                                      future_normalized_wave_mse=err)))
        states[name + "_wave"] = reconstructed.reshape(len(h),4,3,60,2)
    audit = exact_audit(cfg, mapping[dev_ids], h, dev_c, table, choice)
    variance = family_spread(observed_wave, dev_y, prototypes, h)
    save_npz_atomic(OUT / f"{task}_{seed}_validation.npz", event_id=h.id.to_numpy(dtype=str), words=mapping[dev_ids],
                    target_shape=observed_wave.reshape(len(h),4,3,60,2),
                    **{f"p_{name}": pred.reshape(len(h),4,3,V) for name, pred in prediction.items()}, **states)
    print(f"{task}/{seed}: fitted in {time.monotonic() - started:.1f} seconds", flush=True)
    return pd.concat(rows).assign(task=task, seed=seed), audit.assign(task=task, seed=seed), variance.assign(
        task=task, seed=seed), pd.DataFrame(training_scores).assign(task=task, seed=seed), dict(
        table=choice, analog=best, people=len(set(dev_people)), held_events=len(h), training_events=len(m),
        folds=[dict(fit=sorted(set(train_people[a])), held=sorted(set(train_people[b]))) for a,b in folds])


def seed_matches(task, held):
    codes = {}
    for seed in SOURCE.SEEDS:
        with np.load(OUT / f"{task}_{seed}_validation.npz", allow_pickle=False) as archive:
            codes[seed] = archive["words"].copy()
    m, _, _, _ = held
    events = np.arange(len(m))
    rows = []
    for subject, block in m.groupby("subject", sort=True):
        idx = events[block.index]
        for a, b in product(SOURCE.SEEDS, repeat=2):
            if a >= b:
                continue
            agree = (codes[a][idx] == codes[b][idx]).mean()
            random = []
            for condition in block.condition.unique():
                same = idx[m.condition.iloc[idx].eq(condition).to_numpy()]
                x = np.eye(V)[codes[a][same]].mean(0)
                y = np.eye(V)[codes[b][same]].mean(0)
                random.extend([(x*y).sum(-1).mean()]*len(same))
            rows.append(dict(task=task, subject=subject, events=len(idx), seed_a=a,seed_b=b,
                             agreement=agree,chance=np.mean(random)))
    return pd.DataFrame(rows)


def paired_summary(cfg, person):
    comparisons = [
        ("phase", "first"), ("first", "dwell"), ("dwell", "second"),
        ("analog", "analog_two"), ("analog", "analog_older_word"),
        ("analog_dwell", "analog_dwell_older_word"), ("second", "analog_two"),
        ("persistence", "analog_wave_ridge"), ("analog_wave_ridge", "second"),
    ]
    rng = np.random.default_rng(cfg["evaluation"]["case_seed"])
    records = []
    for task, block in person.groupby("task"):
        for metric in ("log2_loss", "future_normalized_wave_mse"):
            pivot = block.pivot(index="subject", columns="arm", values=metric)
            for baseline, intervention in comparisons:
                diffs = (pivot[baseline] - pivot[intervention]).dropna()
                if not len(diffs):
                    continue
                draw = rng.integers(len(diffs), size=(cfg["evaluation"]["bootstrap_draws"], len(diffs)))
                low, high = np.quantile(np.asarray(diffs)[draw].mean(1),[.025,.975])
                records.append(dict(task=task,metric=metric,baseline=baseline,intervention=intervention,
                                    people=len(diffs),positive_people=int((diffs>0).sum()),mean=float(diffs.mean()),
                                    low=float(low),high=float(high),person_differences=diffs.to_dict()))
    return records


def render(cfg, task, held, person):
    import matplotlib.pyplot as plt

    m = held[0]
    panels = ["phase","first","dwell","second","analog","analog_two","analog_dwell_older_word"]
    fig, axes = plt.subplots(1,2,figsize=(12.4,4.3),layout="constrained")
    log = person.loc[person.task.eq(task)].pivot(index="subject",columns="arm",values="log2_loss")
    wave = person.loc[person.task.eq(task)].pivot(index="subject",columns="arm",values="future_normalized_wave_mse")
    for value, ax, arms, control, label in [
        (log, axes[0], panels, "dwell", "Dwell control minus model (bits/transition)"),
        (wave, axes[1], ["persistence", "dwell", "second", "analog_two", "analog_wave_ridge"],
         "analog_wave_ridge", "Analog ridge minus model (normalized Hb shape MSE)")
    ]:
        for arm in arms:
            ax.plot(value.index, value[control]-value[arm], marker="o", label=arm.replace("_"," "))
        ax.axhline(0,color=".55",lw=1)
        ax.set(xlabel="Reused development participant",ylabel=label)
        ax.legend(fontsize=8)
    fig.suptitle(f"{task.replace('_',' ').title()} · three six-second target clips at each of four native sites")
    fig.savefig(OUT / f"{task}_people.png",dpi=200)
    plt.close(fig)
    with np.load(OUT / f"{task}_{SOURCE.SEEDS[0]}_validation.npz", allow_pickle=False) as archive:
        true_shape = archive["target_shape"]
        estimates = {name: archive[f"{name}_wave"] for name in ("dwell","second","analog_wave_ridge")}
        words = archive["words"]
    risk = np.mean(np.square(estimates["second"] - true_shape),axis=(3,4))
    flat_hard = int(np.argmax(risk))
    hard = np.unravel_index(flat_hard,risk.shape)
    rng = np.random.default_rng(cfg["evaluation"]["case_seed"])
    fixed_case = (int(np.argsort(m.id.to_numpy(dtype=str))[0]),0,0)
    candidates = np.setdiff1d(np.arange(risk.size),[flat_hard,np.ravel_multi_index(fixed_case,risk.shape)])
    random = np.unravel_index(rng.choice(candidates),risk.shape)
    cases = []
    fig, axes = plt.subplots(2,3,figsize=(12.4,5.4),layout="constrained")
    for j,(name,(event,site,phase)) in enumerate(zip(("Fixed","Random","Most difficult"),(fixed_case,random,hard),strict=True)):
        tag = SOURCE.fixed.expanded.CFG["sites"][task][1][site]
        onset = -5 + 6 * sequence.TARGETS[phase]
        item = dict(case=name,event=m.id.iloc[event],subject=m.subject.iloc[event],record=m.record.iloc[event],site=tag,
                    clip_start_s=int(onset), words=words[event,site].tolist(), shape_mse=float(risk[event,site,phase]))
        for c,color in enumerate(SOURCE.COLORS):
            ax=axes[c,j]
            ax.plot(onset+np.arange(60)/10,true_shape[event,site,phase,:,c],color="black",label="Measured")
            for k,(arm,pred) in enumerate(estimates.items()):
                ax.plot(onset+np.arange(60)/10,pred[event,site,phase,:,c],label=arm.replace("_"," "),linestyle=("--","-.",":")[k])
            ax.set(xlabel="Seconds from event onset",ylabel=f"{color} normalized shape")
            if c==0:
                ax.set_title(f"{name} · {item['subject']} · {tag}")
        cases.append(item)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=4)
    fig.savefig(OUT / f"{task}_cases.png",dpi=200)
    plt.close(fig)
    return cases


def run(workers):
    os.environ.setdefault("MPLBACKEND","Agg")
    with owner_lock(OUT), threadpool_limits(limits=1):
        started = time.monotonic()
        cfg, retained, identity = load_contract()
        summary_path = OUT / "summary.json"
        if summary_path.exists():
            if json.loads(summary_path.read_text())["identity"] != identity:
                raise ValueError("retained sequence training source identity changed")
            return
        parent_cfg, source_id, train = SOURCE.read_panel("train")
        _, dev_id, held = SOURCE.read_panel("validation")
        if source_id != dev_id or any(held[task][-1] != retained["development_support"][task]["wave_sha256"] for task in held):
            raise ValueError("factorized shape source waveform identities changed")
        books = {}
        for task, seed in product(SOURCE.DATASETS,SOURCE.SEEDS):
            _, sha = parent.predecessor_fits(parent_cfg,source_id,task,train[task],seed)
            fit_identity = parent.task_identity(retained["identity"],sha,train[task][-1],task,seed)
            books[task,seed] = parent.read_fit(parent.fit_path(task,seed), fit_identity)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {(task,seed): pool.submit(one_seed,cfg,task,seed,train[task],held[task],
                                               books[task,seed],books[task,SOURCE.SEEDS[0]].shapes)
                       for task,seed in books}
            results = {key: pending[key].result() for key in pending}
        scores, null, family, fit_cv, selected = zip(*results.values(),strict=True)
        scores, null, family, fit_cv = [pd.concat(t,ignore_index=True) for t in (scores,null,family,fit_cv)]
        scores.to_csv(OUT / "events.csv.gz",index=False)
        null.to_csv(OUT / "exact_null.csv",index=False)
        family.to_csv(OUT / "families.csv",index=False)
        fit_cv.to_csv(OUT / "selection.csv",index=False)
        seed_agreement = pd.concat([seed_matches(task,held[task]) for task in held])
        seed_agreement.to_csv(OUT / "family_repeats.csv",index=False)
        metrics = ["log2_loss","future_normalized_wave_mse"]
        person = scores.groupby(["task","subject","seed","arm"],as_index=False)[metrics].mean()
        person.to_csv(OUT / "people_seeds.csv",index=False)
        person = person.groupby(["task","subject","arm"],as_index=False)[metrics].mean()
        person.to_csv(OUT / "people.csv",index=False)
        support = []
        for task, df in null.groupby("task"):
            movable = df.loc[df.matched_transitions.gt(0)].copy()
            weights = movable.matched_transitions.to_numpy()
            n_person = movable.assign(weighted_gain=(movable.natural_bits-movable.null_mean)*weights).groupby(
                ["subject","seed"],as_index=False)[["weighted_gain","matched_transitions"]].sum()
            n_person["effect"] = n_person.weighted_gain / n_person.matched_transitions
            natural_null = n_person.groupby("subject").effect.mean()
            support.append(dict(task=task,offered_seed_transitions=int(df.offered.sum()),
                                movable_seed_transitions=int(weights.sum()),
                                people_with_mobility=int(movable.subject.nunique()),
                                descriptive_real_minus_null_bits=float(natural_null.mean()) if len(natural_null) else None,
                                person_differences=natural_null.to_dict()))
        contrast = paired_summary(cfg,person)
        cases = {task: render(cfg, task, held[task], person) for task in held}
        files = {f.name: file_sha256(f) for f in sorted(OUT.iterdir())
                 if f.is_file() and f.suffix in (".png",".npz",".gz",".csv")}
        temp = summary_path.with_suffix(".pending")
        means = person.groupby(["task","arm"])[metrics].mean().reset_index()
        means = means.astype(object).where(means.notna(), None)
        write_json(temp,dict(status="completed",experiment_id=cfg["experiment_id"], identity=identity,
                             fixed_support="three targets per four sites per exact event",
                             contrast=contrast,exact_null=support,cases=cases,files=files,
                             fitted={f"{task}/{seed}": v for (task,seed),v in zip(results,selected,strict=True)},
                             means=means.to_dict("records"),
                             family_seed=seed_agreement.groupby("task")[["agreement","chance"]].mean().reset_index().to_dict("records"),
                             elapsed_s=time.monotonic()-started,workers=workers,
                             independent= "Participants; frozen books are shared across inner folds, development people were excluded from codebook fitting."))
        temp.replace(summary_path)
        print(f"completed in {time.monotonic()-started:.2f} s",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=3)
    run(parser.parse_args().workers)
