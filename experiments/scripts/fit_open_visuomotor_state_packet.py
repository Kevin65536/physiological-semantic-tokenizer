"""Fit, transmit and score fast and slow prestimulus states at one byte per trial."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import fit_open_visuomotor_latency as parent
from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.foundation import visuomotor_latency as latency
from src.foundation import visuomotor_state_packet as codec
from src.utils.io import file_sha256, save_npz_atomic

CONFIG = parent.CONTRACT.with_name("open_visuomotor_state_packet_v1.yaml")
CONTRACT_SHA = "1a842858421d9af2e8e8303dcf827b4916e0fbeb618e37b8641320e24bc7d267"
SEEDS = (2401, 2411, 2423)
SCALP = ("left_motor_minus_right_alpha_mu",)
OPTICAL = tuple(
    f"{area}_{band}_wavelength_slope_per_s" for area in ("anterior", "posterior") for band in ("low", "high")
)


def participants(ledger, values):
    data = ledger[["subject", "block"]].reset_index(drop=True).assign(value=np.asarray(values))
    return data.groupby(["subject", "block"]).value.mean().groupby(level="subject").mean()


def fit_pair(e, o, meta, keep, seed, mode):
    w = codec.grouped_weights(meta.subject[keep], meta.block[keep])
    return tuple(codec.fit_sensor(m[keep], w, seed, mode) for m in (e, o))


def from_byte(payload, books):
    a, b = codec.unpack_states(payload)
    return books[0].decode(a), books[1].decode(b)


def receiver(meta, values, target, use, arm, penalty):
    x, e, o = values
    w = codec.grouped_weights(meta.subject[use], meta.block[use])
    use_eeg, use_optical = latency._requires(arm)
    return latency._fit_readout(
        x[use],
        e[use] if use_eeg else None,
        o[use] if use_optical else None,
        np.log(target[use]),
        w,
        arm,
        penalty,
    )


def train_receivers(meta, x, e, o, target, fitrows, vector, within, seed):
    """Refit unsupervised codebooks and supervised receiver on each source fitting fold."""
    source = meta.split.eq("train").to_numpy()
    people = np.sort(meta.loc[fitrows, "subject"].unique())
    folds = np.array_split(np.random.default_rng(2602).permutation(people), 3)
    specs = {
        "byte_additive": "additive",
        "byte_eeg": "eeg",
        "byte_optical": "optical",
        "byte_mispaired": "additive",
        "continuous_additive": "additive",
        "task_history": "task_history",
    }
    w = codec.grouped_weights(meta.loc[fitrows, "subject"], meta.loc[fitrows, "block"])
    oof = {k: np.full((len(meta), len(latency.RIDGES)), np.nan) for k in specs}

    def features(k, books, training, displaced):
        if k in ("continuous_additive", "task_history"):
            return x, e, o
        se, so = (b.decode(b.encode(v)) for b, v in zip(books, (e, o)))
        if k == "byte_mispaired" and displaced:
            so = so.copy()
            so[training] = so[within[training]]
        return x, se, so

    # The same trial support underlies all reader arms, including the training-pair control.
    for group in folds:
        hold = meta.subject.isin(group).to_numpy()
        train = fitrows & ~hold
        test = fitrows & hold
        pair = fit_pair(e, o, meta, source & ~hold, seed, "vector")
        for name, arm in specs.items():
            inputs = features(name, pair, train, True)
            clean = features(name, pair, train, False) if name == "byte_mispaired" else inputs
            for j, ridge in enumerate(latency.RIDGES):
                fitted = receiver(meta, inputs, target, train, arm, ridge)
                pred = fitted.predict(*(v[test] for v in clean))
                oof[name][test, j] = np.abs(pred - target[test])
    fitted, info = {}, {}
    for name, arm in specs.items():
        scores = np.average(oof[name][fitrows], axis=0, weights=w)
        if not np.isfinite(scores).all():
            raise ValueError("trial-state receiver lacks complete source-person validation")
        index = min(range(len(scores)), key=lambda i: (scores[i], -latency.RIDGES[i]))
        ridge = latency.RIDGES[index]
        fitted[name] = receiver(meta, features(name, vector, fitrows, True), target, fitrows, arm, ridge)
        info[name] = dict(
            ridge=float(ridge),
            source_cv_mae_ms=(1000 * scores).tolist(),
            readout=parent.serial(asdict(fitted[name])),
        )
    return fitted, info


def state_transitions(meta, words):
    prior, far = codec.disjoint_histories(meta)
    source = meta.split.eq("train").to_numpy()
    train = np.flatnonzero(source & (prior >= 0))
    held = np.flatnonzero(~source & (prior >= 0) & (far >= 0))
    if not len(train) or not len(held):
        return [], {"source_transitions": len(train), "common_external_transitions": len(held)}
    cell = (meta.difficulty.eq("hard").to_numpy(int) * 6 + meta.target_tag.to_numpy(int) - 1) * 3 + np.minimum(
        (3 * meta.phase.to_numpy(float)).astype(int), 2
    )
    weight = codec.grouped_weights(meta.subject.iloc[train], meta.block.iloc[train])
    rows = []
    for i, name in enumerate(("eeg", "optical")):
        for j, relation in enumerate(("own", "other")):
            a = words[i if j == 0 else 1 - i]
            previous = a[np.maximum(prior, 0)]
            marginal, table = codec.transition_probabilities(cell, words[i], previous, train, weight)
            probs = {
                relation: table[cell[held], a[prior[held]]],
                relation + "_wrong": table[cell[held], a[far[held]]],
            }
            if j == 0:
                probs["task_marginal"] = marginal[cell[held]]
            for kind, q in probs.items():
                means = participants(meta.iloc[held], codec.brier(q, words[i][held]))
                rows.extend(
                    dict(subject=k, endpoint=name + "_state_brier", arm=kind, value=float(v))
                    for k, v in means.items()
                )
    stats = dict(
        source_transitions=len(train),
        common_external_transitions=len(held),
        external_people=meta.subject.iloc[held].nunique(),
        median_eeg_start_gap_s=float(
            np.median(meta.eeg_start_s.to_numpy()[held] - meta.eeg_start_s.to_numpy()[prior[held]])
        ),
    )
    return rows, stats


def fit_seed(seed, data, out):
    meta, x, e, o, training_target, training_rows, within, other, indexes = data
    source = meta.split.eq("train").to_numpy()
    assessment = ~source
    rows = []
    learned = {}
    packets = {}
    decodes = {}
    saved = {}
    weights = codec.grouped_weights(meta.subject[source], meta.block[source])
    for mode in ("vector", "product", "full_byte"):
        pair = fit_pair(e, o, meta, source, seed, mode)
        learned[mode] = pair
        for b, p in zip(pair, ("eeg", "optical")):
            saved.update(b.arrays(mode + "_" + p))
        a, b = (book.encode(v) for v, book in zip((e, o), pair))
        if mode == "full_byte":
            for nm, ids, hidden in (("all_eeg", a, o), ("all_optical", b, e)):
                packets[nm] = ids
                table = codec.conditional_decoder(ids[source], hidden[source], weights)
                saved[nm + "_conditional_decoder"] = table
        else:
            packets[mode] = codec.pack_states(a, b)
    save_npz_atomic(out / f"books_{seed}_local.npz", **saved)
    save_npz_atomic(out / f"packets_{seed}_local.npz", **packets)
    with np.load(out / f"packets_{seed}_local.npz", allow_pickle=False) as payload:
        for name in payload.files:
            raw = payload[name]
            if raw.dtype != np.uint8 or raw.shape != (len(meta),):
                raise ValueError("packet is not exactly one byte per complete sensor pair")
            if name in ("vector", "product"):
                decodes[name] = from_byte(raw, learned[name])
            elif name == "all_eeg":
                decodes[name] = (learned["full_byte"][0].decode(raw), saved["all_eeg_conditional_decoder"][raw])
            else:
                decodes[name] = (
                    saved["all_optical_conditional_decoder"][raw],
                    learned["full_byte"][1].decode(raw),
                )
    ecols, ocols = indexes
    for name, (re, ro) in decodes.items():
        errs = [
            np.square((v[assessment][:, idx] - prediction[assessment][:, idx]) / book.scale[idx]).mean(1)
            for v, prediction, book, idx in zip((e, o), (re, ro), learned["vector"], (ecols, ocols))
        ]
        for key, err in zip(
            ("mu_asymmetry_nmse", "optical_slopes_nmse", "physical_nmse"), (*errs, (errs[0] + errs[1]) / 2)
        ):
            means = participants(meta[assessment], err)
            rows.extend(dict(subject=k, endpoint=key, arm=name, value=float(v)) for k, v in means.items())
    fitrows = training_rows & (within >= 0)
    fitted, info = train_receivers(meta, x, e, o, training_target, fitrows, learned["vector"], within, seed)
    atomic_json(out / f"receivers_{seed}_local.json", dict(source_trials=int(fitrows.sum()), models=info))
    decoded_e, decoded_o = decodes["vector"]
    predictions = {}
    for name, model in fitted.items():
        inputs = (e, o) if name in ("task_history", "continuous_additive") else (decoded_e, decoded_o)
        predictions[name] = model.predict(x[assessment], *(f[assessment] for f in inputs))
    for match, donors in [("within", within), ("outside", other)]:
        eligible = assessment & (donors >= 0)
        for port in ("eeg", "optical", "both"):
            view = [
                d[donors[eligible]] if port in (k, "both") else d[eligible]
                for k, d in zip(("eeg", "optical"), (decoded_e, decoded_o))
            ]
            z = np.full(len(meta), np.nan)
            z[eligible] = fitted["byte_additive"].predict(x[eligible], *view)
            predictions[match + "_" + port] = z[assessment]
    save_npz_atomic(out / f"latencies_before_assessment_labels_{seed}_local.npz", **predictions)
    actual = codec.unpack_states(packets["vector"])
    seq, info = state_transitions(meta, actual)
    rows.extend(seq)
    return pd.DataFrame(rows).assign(seed=seed), info


def contrasts(people):
    result = []
    for endpoint, target in [
        ("physical_nmse", "vector"),
        ("mu_asymmetry_nmse", "vector"),
        ("optical_slopes_nmse", "vector"),
        ("eeg_state_brier", "own"),
        ("optical_state_brier", "own"),
        ("latency_mae_ms", "byte_additive"),
    ]:
        group = people.loc[people.endpoint.eq(endpoint)]
        if group.empty:
            continue
        wide = group.pivot(index="subject", columns="arm", values="value")
        for ref in wide.columns.difference([target]):
            if endpoint == "latency_mae_ms" and ref.startswith(("within_", "outside_")):
                continue
            delta = (wide[ref] - wide[target]).dropna().to_numpy()
            rng = np.random.default_rng(2602)
            ci = np.quantile(delta[rng.integers(len(delta), size=(4000, len(delta)))].mean(1), [0.025, 0.975])
            result.append(
                dict(
                    endpoint=endpoint,
                    candidate=target,
                    reference=ref,
                    people=len(delta),
                    gain=float(delta.mean()),
                    favorable=int((delta > 0).sum()),
                    ci95=ci.tolist(),
                )
            )
    return result


def run(layout_version="1.1"):
    if file_sha256(CONFIG) != CONTRACT_SHA:
        raise ValueError("state packet protocol changed")
    config_path = (
        CONFIG if layout_version == "1" else CONFIG.with_name("open_visuomotor_state_packet_v1_2.yaml")
    )
    config = yaml.safe_load(config_path.read_text())
    actual_sha = file_sha256(config_path)
    if layout_version == "1.1" and (
        actual_sha != "9adce475f78c4775f6e02eb58ec82e670630015f45137fdcecf987fa5d5c0956"
        or config["inherits_sha256"] != CONTRACT_SHA
    ):
        raise ValueError("the registered layout migration cannot change the state study")
    source_contract = parent.CONTRACT if layout_version == "1" else CONFIG.with_name(config["parent"])
    source = parent.ROOT / yaml.safe_load(source_contract.read_text())["output"]
    out = parent.ROOT / config["output"]
    with owner_lock(out), threadpool_limits(1):
        summary = out / "summary_public.json"
        if summary.exists():
            raise FileExistsError("the dated sensor-state experiment has already terminated")
        # Share the existing trial ledger contract and scoring definition with the continuous reader.
        fullmeta, fields, availability, names, receipt = parent.read_prepared(
            source, contract_sha=file_sha256(source_contract)
        )
        if not (source / "summary_public.json").is_file():
            raise ValueError("the parent continuous evaluation must have a completed record")
        combined = availability[0] & availability[1]
        meta = fullmeta[combined].reset_index(drop=True)
        x, e, o = (np.asarray(v[combined]) for v in fields)
        donors = parent.calculate_donors(meta, np.ones(len(meta), bool))
        source_y, source_valid, _ = parent.read_targets(source / "targets_local.csv", fullmeta, "train")
        train = meta.split.eq("train").to_numpy()
        held = ~train
        fitrows = train & source_valid[combined]
        if (
            meta.subject[fitrows & (donors["within_person"] >= 0)].nunique() < 3
            or train.sum() < 256
            or not held.any()
        ):
            atomic_json(
                summary,
                dict(
                    status="insufficient_common_support",
                    contract_sha256=actual_sha,
                    parent_receipt_sha256=receipt,
                    planned=len(fullmeta),
                    usable_common=len(meta),
                    source_trials=int(train.sum()),
                    assessment_trials=int(held.sum()),
                    source_people=meta.subject[train].nunique(),
                    assessment_people=meta.subject[held].nunique(),
                ),
            )
            return
        idx = ([names["eeg_names"].index(k) for k in SCALP], [names["optical_names"].index(k) for k in OPTICAL])
        data = (
            meta,
            x,
            e,
            o,
            source_y[combined],
            fitrows,
            donors["within_person"],
            donors["other_person"],
            idx,
        )
        with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
            results = list(pool.map(lambda seed: fit_seed(seed, data, out), SEEDS))
        rows = [r for r, _ in results]
        assessment_meta = meta[held].reset_index(drop=True)
        windows = fullmeta.loc[combined, ["trial_row", "split"]].reset_index(drop=True)
        windows.to_csv(out / "packet_slot_indices_local.csv", index=False)
        # Physical descriptor loss and transition counts require no assessment behavior.
        # Freeze all state-based behavioral estimates before reading the held reference values.
        predictions = {
            str(s): file_sha256(out / f"latencies_before_assessment_labels_{s}_local.npz") for s in SEEDS
        }
        atomic_json(
            out / "frozen_predictions_local.json",
            dict(contract_sha256=actual_sha, source_preparation=receipt, predictions=predictions),
        )
        external_y, valid, _ = parent.read_targets(source / "targets_local.csv", fullmeta, "assessment")
        target = external_y[combined][held]
        valid = valid[combined][held]
        behavior = []
        for seed in SEEDS:
            with np.load(
                out / f"latencies_before_assessment_labels_{seed}_local.npz", allow_pickle=False
            ) as estimates:
                for name in estimates.files:
                    usable = valid & np.isfinite(estimates[name])
                    if not usable.any():
                        continue
                    y = np.abs(target[usable] - estimates[name][usable]) * 1000
                    means = participants(assessment_meta[usable], y)
                    behavior.extend(
                        dict(subject=k, endpoint="latency_mae_ms", arm=name, seed=seed, value=float(v))
                        for k, v in means.items()
                    )
                    if name.startswith(("within_", "outside_")):
                        paired = np.abs(target[usable] - estimates["byte_additive"][usable]) * 1000
                        effect = participants(assessment_meta[usable], y - paired)
                        behavior.extend(
                            dict(subject=k, endpoint="donor_minus_true_ms", arm=name, seed=seed, value=float(v))
                            for k, v in effect.items()
                        )
        if behavior:
            rows.append(pd.DataFrame(behavior))
        means = pd.concat(rows, ignore_index=True)
        means.to_csv(out / "seed_people_local.csv", index=False)
        people = means.groupby(["subject", "endpoint", "arm"], as_index=False).value.mean()
        people.to_csv(out / "people_local.csv", index=False)
        stability = []
        occupancy = []
        for index, port in enumerate(("eeg", "optical")):
            with np.load(out / f"books_{SEEDS[0]}_local.npz", allow_pickle=False) as arrays:
                base = codec.StateBook.restore(arrays, "vector_" + port)
            with np.load(out / f"packets_{SEEDS[0]}_local.npz", allow_pickle=False) as p:
                base_ids = codec.unpack_states(p["vector"])[index]
            for word in range(16):
                src = train & (base_ids == word)
                ext = held & (base_ids == word)
                occupancy.append(
                    dict(
                        port=port,
                        word=word,
                        source_trials=int(src.sum()),
                        source_people=meta.subject[src].nunique(),
                        assessment_trials=int(ext.sum()),
                        assessment_people=meta.subject[ext].nunique(),
                        standardized_source_centroid=base.centers[word].tolist(),
                        measured_assessment_mean=(
                            np.average(
                                base.standard((e, o)[index][ext]),
                                axis=0,
                                weights=codec.grouped_weights(meta.subject[ext], meta.block[ext]),
                            ).tolist()
                            if ext.any()
                            else None
                        ),
                    )
                )
            for seed in SEEDS[1:]:
                with np.load(out / f"books_{seed}_local.npz", allow_pickle=False) as arrays:
                    mapping = codec.align_centers(base, codec.StateBook.restore(arrays, "vector_" + port))
                with np.load(out / f"packets_{seed}_local.npz", allow_pickle=False) as p:
                    actual = mapping[codec.unpack_states(p["vector"])[index]]
                match = participants(assessment_meta, (actual[held] == base_ids[held]).astype(float))
                stability.append(
                    dict(
                        port=port,
                        reference_seed=SEEDS[0],
                        seed=seed,
                        agreement=float(match.mean()),
                        mapping=mapping.tolist(),
                    )
                )
        # Preserve paired donor denominators and participant-level uncertainty.
        donor_intervals = []
        for arm, g in people[people.endpoint.eq("donor_minus_true_ms")].groupby("arm"):
            a = g.value.to_numpy()
            draws = np.random.default_rng(2602).integers(len(a), size=(4000, len(a)))
            donor_intervals.append(
                dict(
                    arm=arm,
                    people=len(a),
                    mean_ms=float(a.mean()),
                    ci95=np.quantile(a[draws].mean(1), [0.025, 0.975]).tolist(),
                )
            )
        with np.load(out / f"books_{SEEDS[0]}_local.npz", allow_pickle=False) as arrays:
            # The public installed book has pooled centroids and training coordinates, without trial-level inputs.
            public_book = {key: arrays[key] for key in arrays.files if key.startswith("vector_")}
        save_npz_atomic(out / "reference_book_public.npz", **public_book)
        fit_receipt = json.loads((out / f"receivers_{SEEDS[0]}_local.json").read_text())
        atomic_json(
            out / "reference_receiver_public.json",
            dict(
                seed=SEEDS[0],
                contract_sha256=actual_sha,
                columns=names,
                book_sha256=file_sha256(out / "reference_book_public.npz"),
                model=fit_receipt["models"]["byte_additive"],
            ),
        )
        report = dict(
            status="completed",
            contract_sha256=actual_sha,
            parent_receipt_sha256=receipt,
            source_code_sha256=file_sha256(codec.__file__),
            runner_sha256=file_sha256(__file__),
            source_trials=int(train.sum()),
            assessment_trials=int(held.sum()),
            assessment_labels=int(valid.sum()),
            source_people=meta.subject[train].nunique(),
            assessment_people=meta.subject[held].nunique(),
            planned=len(fullmeta),
            wire_bytes_per_arm_and_seed=len(meta),
            seeds=list(SEEDS),
            columns=names,
            physical_fields=[*SCALP, *OPTICAL],
            sequence_support=results[0][1],
            stability=stability,
            occupancy=occupancy,
            donor_intervals=donor_intervals,
            paired=contrasts(people),
            endpoints=people.groupby(["endpoint", "arm"], as_index=False).value.mean().to_dict("records"),
            evidence={
                path.name: file_sha256(path)
                for path in out.iterdir()
                if path.suffix in (".csv", ".npz", ".json") and path.name != "summary_public.json"
            },
        )
        atomic_json(summary, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-version", choices=("1", "1.1"), default="1.1")
    run(parser.parse_args().layout_version)
