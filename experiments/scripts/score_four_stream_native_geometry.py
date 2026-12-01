"""Train-person admission screen for geometry on the existing four-position MA panel."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import owner_lock
from score_four_stream_masked_physiology import folds
from score_four_stream_reverse_physiology import linear_kernel, predict_kernel, standardized
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = fixed.BASE_CONFIG.with_name("four_stream_native_geometry_v2.yaml")
ARMS = ("near_eeg", "visible_eeg", "visible_eeg_capacity", "wrong_eeg_neighbor", "aligned_hb", "mirrored_hb", "donor_hb")
SELECT = ARMS[:-2]


def read_config(path):
    cfg = yaml.safe_load(path.read_text())
    s = cfg["support"]
    if (cfg["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
            or cfg["task"] != "mental_arithmetic" or [s["eeg"], s["hb"]] != fixed.expanded.CFG["sites"][cfg["task"]]
            or [s["start_s"], s["slot_seconds"], s["slots"], s["native_unit_chord"]] != [-5, 2, 15, .75]
            or [s["true_neighbor"], s["wrong_neighbor"], s["hb_mirror"]] != [[2, 3, 0, 1], [3, 2, 1, 0], [1, 0, 3, 2]]
            or cfg["comparisons"]["primary_references"] != list(ARMS[1:4])
            or cfg["gate"] != dict(minimum_nmse_reduction=.02, positive_people_fraction=.75)):
        raise ValueError("native geometry support or admission threshold changed")
    return cfg


def training_inputs(cfg):
    fixed.validate()
    m = fixed.ledger()
    train = m[m.split.eq("train")]
    selected = train[train.task.eq(cfg["task"]) & train.donor.ge(0)].copy()
    skipped = train[train.task.eq(cfg["task"]) & train.donor.lt(0)]
    target_rows = selected.index.to_numpy()
    donor = pd.Index(target_rows).get_indexer(selected.donor)
    s = cfg["support"]
    if ((donor < 0).any() or not np.array_equal(np.sort(donor), np.arange(len(donor)))
            or len(selected) != s["events_with_retained_donor"] or selected.subject.nunique() != s["people"]):
        raise ValueError("eligible train donors or person support changed")
    with np.load(fixed.PANEL_DIR / "train.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["events"], train.id)
        xyz = data["xyz"][train.index.get_indexer(target_rows), 0]
    distance = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=-1)
    actual = (distance <= s["native_unit_chord"]) & ~np.eye(4, dtype=bool)[None]
    expected = np.eye(4, dtype=bool)[s["true_neighbor"]]
    if not np.isfinite(xyz).all() or not np.all(actual == expected[None]):
        raise ValueError("the exact four native positions do not carry the declared nearest-neighbor graph")

    run = fixed.ROOT / cfg["readout"]
    parent = fixed.panel_identity()
    identity = fixed.base.read(run / "identity.json")
    check = fixed.base.read(run / "representations/done.json")
    if (identity["task"] != cfg["task"] or identity["data"] != parent or check["status"] != "completed"
            or check["stream_axis"] != ["eeg_s", "eeg_o", "hb_s", "hb_o"]):
        raise ValueError("retained exact-code readout identity changed")
    retained = pd.read_csv(run / "events.csv", usecols=["id", "split"])
    rows = pd.Index(retained.id).get_indexer(selected.id)
    if (rows < 0).any() or not retained.id.is_unique or not retained.split.iloc[rows].eq("train").all():
        raise ValueError("only the declared training rows may be materialized")
    arrays, hashes = {}, {}
    for name in ("full__raw", "full__id"):
        stored = np.load(run / f"representations/{name}.npy", mmap_mode="r", allow_pickle=False)
        if list(stored.shape) != check["arrays"][name] or stored.dtype != np.float32:
            raise ValueError("readout array shape or dtype changed")
        arrays[name] = stored[rows]
        hashes[name] = sha256(arrays[name].tobytes()).hexdigest()
    n = len(selected)
    raw = arrays["full__raw"]
    hard = arrays["full__id"].reshape(n, 2, 2, 4, 15, 128).transpose(0, 1, 3, 4, 2, 5).reshape(n, 2, 4, 15, 256)
    if not np.isfinite(raw).all() or not np.isfinite(hard).all():
        raise ValueError("nonfinite measured features or exact integer lookups")
    selected["donor_id"] = selected.id.iloc[donor].to_numpy()
    provenance = dict(panel=parent, readout_identity_sha256=file_sha256(run / "identity.json"), training_features_sha256=hashes)
    return selected.reset_index(drop=True), donor, raw, hard, provenance, skipped


def kernel_parts(x, fit, held, *extra):
    a, *q = standardized(x[fit], x[held], *extra)
    gram, query = linear_kernel(a, *q)
    trace = max(float(np.square(a).sum() / len(a)), 1e-12)
    return gram, query, np.square(q[0]).sum(1) / trace


def gaussian_from_linear(gram, cross, self_norm):
    fit_norm = gram.diagonal()
    dist = np.maximum(fit_norm[:, None] + fit_norm - 2 * gram, 0)
    query_dist = np.maximum(self_norm[:, None] + fit_norm - 2 * cross, 0)
    positive = dist > 1e-12
    width = np.median(dist[positive]) if positive.any() else 1.
    return np.exp(-dist / width), np.exp(-query_dist / width)


def estimates(features, target, donor, cfg, fit, held, ridge):
    # Both EEG branches at a source are one input block. Other sites' encoders see no hidden site's samples.
    x = features.astype(float).reshape(len(target), 2, 4, -1)
    eeg = [kernel_parts(x[:, 0, site], fit, held) for site in range(4)]
    results = np.empty((len(ARMS), len(ridge), len(held), 4, 15))
    s = cfg["support"]
    for site in range(4):
        visible = [eeg[i] for i in range(4) if i != site]
        gram = sum(k for k, _, _ in visible) / len(visible)
        query = sum(q[0] for _, q, _ in visible) / len(visible)
        norm = sum(d for _, _, d in visible) / len(visible)
        expansion, qx = gaussian_from_linear(gram, query, norm)
        true_site, wrong_site = s["true_neighbor"][site], s["wrong_neighbor"][site]
        hn = x[:, 1, site]
        hb, (qa, qm, qd), _ = kernel_parts(hn, fit, held, x[held, 1, s["hb_mirror"][site]], hn[donor[held]])
        kernels = [(gram + eeg[true_site][0], query + eeg[true_site][1][0]), (gram, query),
                   (gram + expansion, query + qx), (gram + eeg[wrong_site][0], query + eeg[wrong_site][1][0])]
        for j, (g, q) in enumerate(kernels):
            results[j, :, :, site] = predict_kernel(g, q, target[fit, site], ridge)
        values = predict_kernel(gram + hb, np.concatenate([query + q for q in (qa, qm, qd)]), target[fit, site], ridge)
        results[4:, :, :, site] = values.reshape(len(ridge), 3, len(held), 15).transpose(1, 0, 2, 3)
    return results


def nested_oof(features, target, people, donor, cfg):
    fit_cfg = cfg["fit"]
    ridge = fit_cfg["ridge"]
    rows = np.arange(len(target))
    predictions = np.full((len(ARMS), *target.shape), np.nan)
    variance = np.full_like(target, np.nan)
    tuning = []
    for fit, held in folds(rows, people, fit_cfg["outer_person_folds"]):
        scores = []
        for a, b in folds(fit, people, fit_cfg["inner_person_folds"]):
            scale = target[a].var(0)
            if not (scale > 1e-10).all():
                raise ValueError("zero fitting variance on an alpha scoring coordinate")
            loss = (np.square(estimates(features, target, donor, cfg, a, b, ridge)[:len(SELECT)] - target[b]) / scale).mean((-1, -2))
            scores.extend(loss[:, :, people[b] == p].mean(-1) for p in np.unique(people[b]))
        costs = np.mean(scores, axis=0)
        chosen = costs.argmin(1)
        all_pred = estimates(features, target, donor, cfg, fit, held, ridge)
        for j, choice in enumerate([*chosen, chosen[-1], chosen[-1]]):
            predictions[j, held] = all_pred[j, choice]
        variance[held] = target[fit].var(0)
        tuning.append(dict(held_people=sorted(set(people[held])), selected=dict(zip(SELECT, [ridge[j] for j in chosen])),
                           inner_nmse=dict(zip(SELECT, costs.tolist()))))
    if not np.isfinite(predictions).all() or not np.all(variance > 1e-10):
        raise ValueError("incomplete training-person OOF inference")
    return predictions, variance, tuning


def score(predict, target, variance, people, cfg):
    error = np.square(predict - target[None])
    loss = error / variance[None]
    rows = []
    for p in np.unique(people):
        ix = people == p
        nmse = loss[:, ix].mean((1, 2, 3))
        for j, name in enumerate(ARMS):
            rows.append(dict(person=p, arm=name, events=int(ix.sum()), nmse=nmse[j],
                             rmse_db=np.sqrt(error[j, ix].mean()), delta_nmse=nmse[j] - nmse[0]))
    rows = pd.DataFrame(rows)
    contrasts = rows.groupby("arm", as_index=False).agg(people=("person", "size"), events=("events", "sum"),
        mean_nmse=("nmse", "mean"), mean_delta_nmse=("delta_nmse", "mean"), positive_people=("delta_nmse", lambda x: (x > 0).sum()))
    gate = cfg["gate"]
    contrasts["passes"] = contrasts.mean_delta_nmse.ge(gate["minimum_nmse_reduction"]) & (
        (contrasts.positive_people / contrasts.people).ge(gate["positive_people_fraction"]))
    admit = bool(contrasts[contrasts.arm.isin(ARMS[1:4])].passes.all())
    return rows, contrasts, admit


def synthetic(cfg):
    rng = np.random.default_rng(1701)
    n = 96
    people = np.repeat(np.arange(12), n // 12)
    donor = np.roll(np.arange(n).reshape(12, -1), 1, axis=1).flatten()
    f = rng.normal(size=(n, 2, 4, 15, 24))
    near = cfg["support"]["true_neighbor"]
    y = (f[:, 0, near, :, :8].sum(-1) + rng.normal(0, .01, (n, 4, 15)))
    null = rng.normal(size=y.shape)
    summary = {}
    for name, t in (("planted_neighbor", y), ("exchangeable_null", null)):
        p, variance, _ = nested_oof(f, t, people, donor, cfg)
        _, contrasts, admit = score(p, t, variance, people, cfg)
        if admit != (name == "planted_neighbor"):
            raise AssertionError((name, contrasts.to_dict("records")))
        summary[name] = contrasts.to_dict("records")
    return dict(status="passed", **summary)


def render(folder, reference, prediction, target, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex="col", layout="constrained")
    random = np.random.default_rng(1701).integers(1, len(target))
    error = np.square(prediction[0, 0] - target).mean((1, 2))
    difficult = next(i for i in np.argsort(-error) if i not in (0, random))
    t = -4 + 2 * np.arange(15)
    examples = {}
    for label, ix, pair in zip(("Fixed", "Random", "Difficult"), (0, random, difficult), axes, strict=True):
        for v, (kind, ax) in enumerate(zip(("Raw", "Hard IDs"), pair, strict=True)):
            ax.plot(t, target[ix, 0], "k.-", label="Measured hidden F3")
            for arm, tag in (("near_eeg", "Nearest EEG"), ("visible_eeg_capacity", "Matched EEG capacity"),
                             ("wrong_eeg_neighbor", "Diagonal EEG"), ("aligned_hb", "Paired Hb")):
                ax.plot(t, prediction[v, ARMS.index(arm), ix, 0], "--", label=tag)
            ax.set(title=f"{label} · {kind} · {reference.subject.iloc[ix]}/event {reference.event.iloc[ix]}",
                   ylabel="EEG α power (dB)", xlabel="Event-relative time (s)")
        examples[label] = reference.id.iloc[ix]
    axes[0, 1].legend(ncols=2, fontsize=7)
    fig.suptitle("Mental arithmetic · all 30 s of target F3 hidden · held training people")
    fig.savefig(folder / "cases.png", dpi=180)
    plt.close(fig)
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "screen"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    cfg = read_config(args.config)
    folder = fixed.ROOT / cfg["output"]
    with owner_lock(folder), threadpool_limits(limits=args.threads):
        identity = dict(contract=file_sha256(args.config), source=file_sha256(__file__))
        if args.stage == "synthetic":
            tested = synthetic(cfg)
            write_json(folder / "synthetic.json", dict(identity=identity, **tested))
            return
        if fixed.base.read(folder / "synthetic.json")["identity"] != identity:
            raise ValueError("rerun current synthetic controls before train-only screening")
        if (folder / "summary.json").is_file():
            raise ValueError("the one-pass train-only screen has already finished")
        begin = time.monotonic()
        meta, donor, raw, hard, provenance, skipped = training_inputs(cfg)
        predictions, var, cases = [], [], []
        target = raw[:, 0, :, :, 2].astype(float)
        people = meta.subject.to_numpy()
        meta.to_csv(folder / "events.csv", index=False)
        skipped.to_csv(folder / "exclusions.csv", index=False)
        for name, representation in (("raw", raw), ("hard", hard)):
            p, v, tuning = nested_oof(representation, target, people, donor, cfg)
            rows, contrast, passed = score(p, target, v, people, cfg)
            rows.to_csv(folder / f"{name}_people.csv", index=False)
            contrast.to_csv(folder / f"{name}_contrasts.csv", index=False)
            write_json(folder / f"{name}_tuning.json", tuning)
            predictions.append(p)
            var.append(v)
            cases.append(passed)
            print(f"{name} training-person admission = {passed}", flush=True)
        save_npz_atomic(folder / "predictions.npz", id=meta.id.to_numpy(dtype=str), target=target,
                        estimate=np.stack(predictions), variance=np.stack(var), arms=np.asarray(ARMS))
        examples = render(folder, meta, np.stack(predictions), target, cfg)
        write_json(folder / "summary.json", dict(status="completed", identity=identity, **provenance,
            training_events=len(meta), training_people=meta.subject.nunique(), exclusions=len(skipped), examples=examples,
            raw_admitted=cases[0], hard_admitted=cases[1], promoted=all(cases), seconds=time.monotonic() - begin))


if __name__ == "__main__":
    main()
