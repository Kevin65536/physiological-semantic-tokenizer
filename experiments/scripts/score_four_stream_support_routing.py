"""Screen a deterministic token-support router on retained training-person predictions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
import yaml

import evaluate_four_stream_interaction as previous
import score_four_stream_downstream as judge
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, write_json


ROOT = previous.ROOT
CONFIG = previous.CONFIG.with_name("four_stream_support_routing_v2.yaml")


def check(config):
    inherited = yaml.safe_load(previous.CONFIG.read_text())
    if (config["scope"] != inherited["scope"] or config["primary_task"] != inherited["primary_task"]
            or config["engineering_threshold"] != inherited["engineering_threshold"]
            or config["source"] != inherited["output"] or config["tasks"] != inherited["tasks"]
            or config["support"] != dict(vocab_sizes=[8192, 8192, 1024, 1024], min_slots=10, min_people=3)
            or config["parent_seed"] != 17):
        raise ValueError("the training-only reliability screen must preserve the frozen lineage and gate")
    source, out, panel, ids = [(ROOT / config[key]).resolve() for key in ("source", "output", "ledger", "tokens")]
    if (out.parent != source.parent or out.name != "support_routing_train_only"
            or panel != previous.capacity.previous.PARENT / "events.csv"
            or ids != previous.capacity.training.PANEL_DIR / "fixed_ids.npz"):
        raise ValueError("use the pinned public integer export and disjoint output")


def prefix(archive, member, train_count, suffix):
    """Return precisely the checked public training rows from a stored NPY member."""
    info = archive.getinfo(member)
    with archive.open(info) as stream:
        if info.compress_type != ZIP_STORED or np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("expected a stored v1 NPY member")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if (fortran or len(shape) == 0 or shape[1:] != suffix or shape[0] < train_count
                or dtype.hasobject or (member == "ids.npy" and dtype != np.dtype("uint16"))
                or (member == "events.npy" and dtype.kind != "U")):
            raise ValueError("unexpected paired integer member schema")
        bytes_wanted = train_count * int(np.prod(suffix)) * dtype.itemsize
        payload = stream.read(bytes_wanted)
    if len(payload) != bytes_wanted:
        raise ValueError("incomplete training prefix")
    return np.frombuffer(payload, dtype=dtype).reshape(train_count, *suffix)


def token_roster(config, source):
    train, indices = previous.training_roster(ROOT / config["ledger"])
    if not np.array_equal(indices, np.arange(len(train))):
        raise ValueError("preserve the original retained train prefix")
    file = ROOT / config["tokens"]
    with ZipFile(file) as archive:
        events = prefix(archive, "events.npy", len(train), ())
        ids = prefix(archive, "ids.npy", len(train), (4, 4, 15))
    np.testing.assert_array_equal(events, train.id.to_numpy())
    with np.load(file, allow_pickle=False) as metadata:
        identity = json.loads(str(metadata["identity"].item()))
    reference = previous.block.read_json(ROOT / yaml.safe_load(previous.CONFIG.read_text())["representations"] /
                                         "wg" / "identity.json")["data"]
    if identity != reference or identity["parent_seed"] != config["parent_seed"]:
        raise ValueError("fixed ID archive and R9 embeddings use different parents")
    digest = {"integer_train_sha256": sha256(ids.tobytes()).hexdigest(),
              "training_events_sha256": sha256(events.tobytes()).hexdigest(), "parent": identity,
              "prior_train_summary_sha256": file_sha256(source / "summary.json")}
    return train, ids, digest


def event_coverage(ids, support):
    return np.column_stack([mask[ids[:, i]].sum(axis=(1, 2)) for i, mask in enumerate(support)])


def mid_ecdf(reference, measure):
    ordered = np.sort(reference)
    return (np.searchsorted(ordered, measure, side="left") + np.searchsorted(ordered, measure, side="right")) / (2 * len(ordered))


def reliability(ids, subjects, held_fold, params):
    """Count supported cells at exact support, then compare modality scores to train-only midranks."""
    people, person_row = np.unique(subjects, return_inverse=True)
    counts = []
    for b, k in enumerate(params["vocab_sizes"]):
        if ids[:, b].max() >= k:
            raise ValueError("an integer exceeded the fixed branch vocabulary")
        counts.append(np.stack([np.bincount(ids[person_row == p, b].reshape(-1), minlength=k)
                                for p in range(len(people))]))
    subdivisions = [np.unique(held_fold[person_row == p]) for p in range(len(people))]
    if any(len(values) != 1 for values in subdivisions):
        raise ValueError("a person appears in more than one held fold")
    person_folds = np.array([part.item() for part in subdivisions])
    held_support = np.empty((len(subjects), 4), dtype=int)
    percentiles = np.empty((len(subjects), 2), dtype=float)
    calibration = []
    for outer in np.unique(held_fold):
        fit = person_folds != outer
        fit_rows = held_fold != outer
        eval_ = ~fit_rows
        slot_count = [x[fit].sum(0) for x in counts]
        person_count = [(x[fit] > 0).sum(0) for x in counts]

        def flags(exclude=None):
            slots = slot_count if exclude is None else [base - x[exclude] for base, x in zip(slot_count, counts, strict=True)]
            person = person_count if exclude is None else [base - (x[exclude] > 0) for base, x in zip(person_count, counts, strict=True)]
            return [(s >= params["min_slots"]) & (p >= params["min_people"]) for s, p in zip(slots, person, strict=True)]

        ref = []
        for k in np.flatnonzero(fit):
            rows = person_row == k
            board = event_coverage(ids[rows], flags(k))
            ref.append(board)
        ref = np.concatenate(ref)
        support = flags()
        board = event_coverage(ids[eval_], support)
        held_support[eval_] = board
        for mode in range(2):
            sl = slice(mode * 2, mode * 2 + 2)
            fit_total, seen = ref[:, sl].sum(1), board[:, sl].sum(1)
            percentiles[eval_, mode] = mid_ecdf(fit_total, seen)
            calibration.extend(dict(outer_fold=int(outer), modality=("eeg", "hb")[mode], fitted_people=int(fit.sum()),
                                    held_people=int((~fit).sum()), reference_events=len(ref),
                                    supported_cells=int(cells), events=int(count),
                                    supported_s_codes=int(support[sl.start].sum()), supported_o_codes=int(support[sl.start + 1].sum()))
                               for cells, count in pd.Series(fit_total).value_counts().sort_index().items())
    return held_support, percentiles, calibration


def fixed_exchange(meta):
    order = np.empty(len(meta), dtype=int)
    sort = ["record", "eeg_start", "event", "id"]
    for _, local in meta.sort_values(sort).groupby("subject", sort=False):
        rows = local.index.to_numpy()
        if len(rows) < 2:
            raise ValueError("the within-person control needs two distinct events")
        order[rows] = np.roll(rows, len(rows) // 2)
    return order


def route(eeg, hb, weights, additive):
    labels = np.column_stack((eeg, hb))
    disagreement = labels[:, 0] != labels[:, 1]
    more = np.diff(weights, axis=1)[:, 0]
    method = np.where(more < 0, "eeg", np.where(more > 0, "hb", "additive"))
    method = np.where(disagreement, method, "agree")
    predictions = np.where(method == "hb", hb, np.where(method == "additive", additive, eeg))
    return predictions, method


def save_frame(meta, values, method, seed):
    return meta[judge.EVENT_COLUMNS].assign(prediction=values, method=method, reader_seed=seed,
                                           scope="training_outer_oof")


def frozen_scores(predictions, inputs, method):
    if predictions.reader_seed.isna().any():
        raise ValueError("invalid retained seed")
    names = ["eeg", "hb", "stack_additive"]
    retained = []
    for name in names:
        rows = predictions[predictions.method.eq(f"{method}__{name}") & predictions.reader_seed.eq(0)]
        for field in ("id", "outer_fold"):
            if rows[field].isna().any():
                raise ValueError("missing retained OOF score provenance")
        if len(rows) != len(inputs) or set(rows.id) != set(inputs.id):
            raise ValueError("retained OOF margin event set changed")
        rows = rows.set_index("id", verify_integrity=True).loc[inputs.id]
        if (not np.array_equal(rows.outer_fold.to_numpy(), inputs.outer_fold.to_numpy())
                or not np.isfinite(rows.signed_margin.to_numpy()).all()):
            raise ValueError("retained margins belong to different training folds")
        retained.append((rows.prediction.to_numpy(), rows.signed_margin.to_numpy()))
    return retained


def study_task(config, source, task, train, ids):
    folder = source / task
    record = previous.block.read_json(folder / "summary.json")
    if record["status"] != "completed" or record["only_split"] != "train":
        raise ValueError("the archived classifier margins must be training-only")
    task_inputs = pd.read_csv(folder / "training_events.csv")
    rows = pd.Index(train.id).get_indexer(task_inputs.id)
    if np.any(rows < 0) or set(task_inputs.split) != {"train"} or len(task_inputs) != record["train_events"]:
        raise ValueError("the archived classifier inputs have changed")
    pd.testing.assert_frame_equal(task_inputs[judge.EVENT_COLUMNS], train.iloc[rows][judge.EVENT_COLUMNS].reset_index(drop=True))
    folds = pd.read_csv(folder / "held_people_folds.csv").query("held_stage == 'outer'")
    people = folds.set_index("subject", verify_integrity=True).outer_fold
    if set(people.index) != set(task_inputs.subject) or set(people) != {0, 1, 2}:
        raise ValueError("different held-person outer roster")
    task_inputs["outer_fold"] = task_inputs.subject.map(people)
    file = folder / "person_outer_predictions.csv.gz"
    archived = pd.read_csv(file)
    if set(archived.scope) != {"training_outer_oof"}:
        raise ValueError("only retained train OOF predictions are allowed")
    board, percentile, calibration = reliability(ids[rows], task_inputs.subject.to_numpy(),
                                                 task_inputs.outer_fold.to_numpy(), config["support"])
    exchange = fixed_exchange(task_inputs)
    swapped = percentile[exchange]
    raw = frozen_scores(archived, task_inputs, "raw")
    raw_routed, _ = route(raw[0][0], raw[1][0], percentile, raw[2][0])
    trace = []
    forecasts = []
    gate = []
    for seed, models in config["tasks"][task]["seeds"].items():
        pure = models["no_cross"]
        scored = frozen_scores(archived, task_inputs, pure)
        (eeg, eeg_margin), (hb, hb_margin), (additive, _) = scored
        selected, routed_by = route(eeg, hb, percentile, additive)
        mismatch, mismatch_route = route(eeg, hb, swapped, additive)
        confident, margin_route = route(eeg, hb, np.abs(np.column_stack((eeg_margin, hb_margin))), additive)
        for name, values in (("fit_support", selected), ("swapped_support", mismatch),
                             ("max_margin", confident), ("raw_with_support", raw_routed)):
            forecasts.append(save_frame(task_inputs, values, name, seed))
        incumbent = [f"{pure}__{arm}" for arm in ("stack_additive", "ordered_joint", "late", "eeg", "hb")]
        incumbent += [f"raw__{arm}" for arm in ("stack_additive", "ordered_joint", "late", "eeg", "hb")]
        incumbent.extend([models["candidate"] + "__ordered_joint", "latent__ordered_joint", "id__ordered_joint",
                          "historical_reader__ordered_joint", models["random"] + "__ordered_joint"])
        refs = [("retained", method, 0) for method in incumbent]
        refs.extend(("routing", name, seed) for name in ("swapped_support", "max_margin", "raw_with_support"))
        gate.append((task, ("routing", "fit_support", seed), refs))
        trace.append(task_inputs[judge.EVENT_COLUMNS + ["outer_fold"]].assign(
            reader_seed=seed, eeg_s_supported_cells=board[:, 0], eeg_o_supported_cells=board[:, 1],
            hb_s_supported_cells=board[:, 2], hb_o_supported_cells=board[:, 3],
            eeg_support_percentile=percentile[:, 0], hb_support_percentile=percentile[:, 1],
            swapped_support_event=task_inputs.id.to_numpy()[exchange], eeg_prediction=eeg, hb_prediction=hb,
            additive_prediction=additive, eeg_margin=eeg_margin, hb_margin=hb_margin, prediction=selected,
            route=routed_by, swapped_route=mismatch_route, swapped_prediction=mismatch,
            margin_route=margin_route, margin_prediction=confident,
        ))
    metadata = {p.name: file_sha256(p) for p in (file, folder / "training_events.csv", folder / "held_people_folds.csv")}
    return task_inputs, archived, pd.concat(forecasts), gate, pd.concat(trace), pd.DataFrame(calibration).assign(task=task), metadata


def signal_by_person(trace):
    rows = []
    for (task, seed, person), table in trace.groupby(["task", "reader_seed", "subject"]):
        different = table.eeg_prediction.ne(table.hb_prediction)
        win_eeg = table.eeg_prediction.eq(table.condition)
        win_hb = table.hb_prediction.eq(table.condition)
        routed = table.prediction.eq(table.condition)
        scores = [x.groupby(table.condition).mean().mean()
                  for x in (win_eeg, win_hb, win_eeg | win_hb, routed)]
        alternate = table.swapped_prediction.eq(table.condition)
        max_margin = table.margin_prediction.eq(table.condition)
        rows.append(dict(task=task, reader_seed=int(seed), subject=person, events=len(table), disagreement=int(different.sum()),
                         true_support_correct_on_disagreement=int((routed & different).sum()),
                         swapped_support_correct_on_disagreement=int((alternate & different).sum()),
                         max_margin_correct_on_disagreement=int((max_margin & different).sum()),
                         eeg_routes=int(table.route.eq("eeg").sum()), hb_routes=int(table.route.eq("hb").sum()),
                         additive_ties=int(table.route.eq("additive").sum()), eeg_ba=scores[0], hb_ba=scores[1],
                         oracle_ba=scores[2], routed_ba=scores[3]))
    return pd.DataFrame(rows)


def plot(pairs, people, threshold, file):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(11, 5.7), layout="constrained")
    for level, (task, title) in enumerate((("wg", "Word generation"), ("mental_arithmetic", "Mental arithmetic"))):
        left, right = axes[level]
        for k, (seed, rows) in enumerate(pairs[pairs.task.eq(task)].groupby("reader_seed", sort=True)):
            mismatch = rows[rows.reference.eq("swapped_support")].iloc[0]
            strongest = rows.loc[rows.ba_reference.idxmax()]
            for panel, ref in ((left, mismatch), (right, strongest)):
                local = people[people.task.eq(task) & people.reader_seed.eq(seed) & people.reference.eq(ref.reference)]
                panel.scatter(local.delta_ba, k + np.linspace(-0.17, 0.17, len(local)), s=24, color="#2c6a85", alpha=.75)
                panel.scatter(ref.delta_ba, k, color="#202020", s=125, marker="|")
        for panel in (left, right):
            panel.axvline(0, color="#555555", linestyle=":")
            panel.axvline(threshold, color="#467358", linestyle="--")
            panel.set_yticks([0, 1], list(map(str, previous.block.SEEDS)))
            panel.set_ylim(-0.4, 1.4)
        left.set_ylabel(title + "\nReader seed")
    axes[0, 0].set_title("Versus support from another event of the same person")
    axes[0, 1].set_title("Versus the highest-BA fair reference")
    fig.supxlabel("Support router minus reference balanced accuracy. Points show outer-held training people. Bars show means.\n"
                  f"Dotted line is zero difference. Dashed line is the +{100 * threshold:g}-point WG target.")
    fig.savefig(file, dpi=210)
    plt.close(fig)


def run(path, config):
    start = time.monotonic()
    source, out = [ROOT / config[key] for key in ("source", "output")]
    with owner_lock(out):
        done = out / "summary.json"
        if done.is_file():
            raise FileExistsError("retain the completed screen as frozen evidence")
        earlier = previous.block.read_json(source / "summary.json")
        if earlier["status"] != "completed" or earlier["split"] != "train" or earlier["development_scores_opened"]:
            raise ValueError("a train-only completed R9 is required")
        train, ids, provenance = token_roster(config, source)
        ledgers, old, new, traces, calibration = [], [], [], [], []
        plan, input_ids = [], {}
        for task in config["tasks"]:
            meta, retained, fitted, gate, log, cdf, metadata = study_task(config, source, task, train, ids)
            ledgers.append(meta)
            old.append(retained)
            new.append(fitted)
            traces.append(log)
            calibration.append(cdf)
            plan.extend(gate)
            input_ids[task] = metadata
        roster = pd.concat(ledgers, ignore_index=True)
        predictions = {"retained": pd.concat(old, ignore_index=True), "routing": pd.concat(new, ignore_index=True)}
        paired, people = judge.evaluate(roster, predictions, plan, config["engineering_threshold"])
        failed = paired[paired.status.ne("scored")]
        passing = judge.passing_tasks(paired, [config["primary_task"]])
        trace = pd.concat(traces, ignore_index=True)
        person_signals = signal_by_person(trace)
        paired.to_csv(out / "paired_scores.csv", index=False)
        people.to_csv(out / "paired_people.csv", index=False)
        failed.to_csv(out / "failures.csv", index=False)
        trace.to_csv(out / "routing_events.csv.gz", index=False)
        person_signals.to_csv(out / "routing_people.csv", index=False)
        pd.concat(calibration).to_csv(out / "training_calibration.csv", index=False)
        (out / "resolved.yaml").write_text(path.read_text())
        if failed.empty:
            plot(paired, people, config["engineering_threshold"]["paired_mean_ba_increase"], out / "paired_accuracy.png")
        summary = dict(status="completed" if failed.empty else "incomplete", experiment_id=config["experiment_id"],
                       split="train", development_rows_opened=False, promotion_eligible=bool(passing),
                       qualifying_tasks=passing, planned_comparisons=len(paired), scored_comparisons=len(paired) - len(failed),
                       elapsed_s=time.monotonic() - start, strongest_observed=judge.strongest_observed(paired).to_dict("records"),
                       source={**provenance, "tasks": input_ids, "config_sha256": file_sha256(path),
                               "source_sha256": file_sha256(Path(__file__))})
        write_json(done, summary)
    return 0 if failed.empty else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    check(cfg)
    if not args.check:
        raise SystemExit(run(args.config, cfg))
