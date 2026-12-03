"""Screen the ordered readout bottleneck without updating the four-stream parent."""

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from sklearn.model_selection import GroupKFold
import torch
from threadpoolctl import threadpool_limits
import yaml

import evaluate_four_stream_tasks as previous
import train_fixed_span_reader as training
from run_dual_component_tokenizer import owner_lock
from src.analysis.nback_function_screen import phase
from src.foundation.fixed_span_reader import four_stream_hidden
from src.foundation.typed_span import observed_view
from src.utils.io import file_sha256, write_json


ROOT = previous.ROOT
STREAMS = ("eeg_s", "eeg_o", "hb_s", "hb_o")
PRIMARY_TASKS = ("mental_arithmetic", "wg")
READER_STAGES = ("long", "repeat")


def check(contract):
    previous.check()
    if (contract["scope"] != previous.CFG["scope"] or contract["tensor"] != previous.CFG["tensor"]
            or contract["parent_seed"] != previous.CFG["parent_seed"]):
        raise ValueError("capacity evaluation requires the same public panel and parent")
    if not (ROOT / contract["output"]).resolve().is_relative_to((ROOT / previous.OUT).resolve().parents[1]):
        raise ValueError("capacity evaluation needs an output in the owning versioned suite")
    old_run = previous.OUT.parent.resolve()
    output = (ROOT / contract["output"]).resolve()
    if output == old_run or output.is_relative_to(old_run):
        raise ValueError("capacity evaluation needs a new versioned output")
    readout = contract["readout"]
    if (readout["ridge"] != previous.READOUT["ridge"]
            or readout["person_folds"] != previous.READOUT["person_folds"]
            or readout["projection_seed"] != previous.CFG["projection_seed"]
            or 4 not in readout["random_dimensions"]
            or set(contract["tasks"]) != set(previous.TASKS)
            or len(set(contract["tasks"])) != len(previous.TASKS)
            or contract["engineering_threshold"] != previous.CFG["engineering_threshold"]):
        raise ValueError("capacity comparison changed the matching historical readout")
    for key in ("random_dimensions", "pca_dimensions"):
        widths = readout[key]
        if not widths or widths != sorted(set(widths)) or min(widths) < 1 or max(widths) > 96:
            raise ValueError("invalid branch dimensions for " + key)


def random_basis(width, dimensions, seed):
    """Extend the exact historical four draws with new orthogonal coordinates."""
    generator = np.random.default_rng(seed)
    columns = generator.standard_normal((width, 4))
    if dimensions > 4:
        columns = np.column_stack((columns, generator.standard_normal((width, dimensions - 4))))
    basis, _ = np.linalg.qr(columns)
    return basis[:, :dimensions].astype(np.float32)


def pca_basis(x, a, dimensions):
    """Fit one branch basis across the time and site coordinates of fitting people."""
    z = x[a].reshape(-1, x.shape[-1]).astype(np.float64)
    z -= z.mean(0)
    _, vectors = eigh(z.T @ z, subset_by_index=(z.shape[1] - dimensions, z.shape[1] - 1))
    return vectors[:, ::-1].astype(np.float32)


def ridge_predictions(train_x, eval_x, target, ridge):
    """Ordered feature standardization and trace-scaled ridge, as in the v1 probe."""
    z = train_x.reshape(len(train_x), -1).astype(np.float64, copy=True)
    q = eval_x.reshape(len(eval_x), -1).astype(np.float64, copy=True)
    mean = z.mean(0)
    z -= mean
    q -= mean
    scale = z.std(0)
    scale[scale == 0] = 1
    z /= scale
    q /= scale
    kernel = z @ z.T
    den = max(np.diag(kernel).mean(), 1e-12)
    kernel /= den
    cross = q @ z.T / den
    target_mean = target.mean(0)
    return np.stack([cross @ solve(kernel + alpha * np.eye(len(z)), target - target_mean,
                                  assume_a="pos") + target_mean for alpha in ridge])


def person_errors(estimations, truth, people):
    choices = estimations.argmax(-1)
    labels = truth.argmax(-1)
    errors = np.zeros(len(estimations))
    for person in np.unique(people):
        subset = people == person
        errors += 1 - np.mean([(choices[:, subset & (labels == c)] == c).mean(axis=1)
                               for c in np.unique(labels[subset])], axis=0)
    return errors


def folds_for(meta, folds, tr=None):
    if tr is None:
        tr = np.flatnonzero(meta.split.eq("train"))
    people = meta.subject.to_numpy()
    for x, y in GroupKFold(folds).split(tr, groups=people[tr]):
        a, b = tr[x], tr[y]
        if set(people[a]) & set(people[b]):
            raise ValueError("readout people overlap within a fold")
        yield a, b


def emit_rows(meta, indices, estimations, labels, method, scope, alpha):
    frame = meta.iloc[indices][["task", "dataset", "subject", "record", "event", "id", "condition"]].copy()
    frame["scope"] = scope
    frame["method"] = method
    frame["prediction"] = np.asarray(labels)[estimations.argmax(1)]
    frame["ridge"] = alpha
    for j, label in enumerate(labels):
        frame["score_" + label] = estimations[:, j]
    return frame


def settings(config, curve):
    if not curve:
        return [("full", None)]
    return [(kind, width) for kind, choices in (("random", config["random_dimensions"]),
                                                ("pca", config["pca_dimensions"]))
            for width in choices] + [("full", None)]


def fit_family(meta, values, method, config, *, curve=False, scope="people", train=None, eval_=None):
    """Tune ridge and select a representation on inner folds, then score fixed held people."""
    task = meta.task.iloc[0]
    names = previous.TASKS[task]
    target = np.eye(len(names))[meta.condition.map(names.index).to_numpy()]
    people = meta.subject.to_numpy()
    train = np.flatnonzero(meta.split.eq("train")) if train is None else train
    eval_ = np.flatnonzero(meta.split.eq("validation")) if eval_ is None else eval_
    if len(train) == 0 or len(eval_) == 0 or set(people[train]) & set(people[eval_]):
        raise ValueError("fixed development comparison requires disjoint complete people")
    if scope == "phase":
        values = np.stack([phase(x) for x in values.swapaxes(0, 1)], axis=1)
    axes = settings(config, curve)
    ridge = config["ridge"]
    cv = np.zeros((len(axes), len(ridge)))
    random = None
    if curve:
        basis = np.stack([random_basis(values.shape[-1], max(config["random_dimensions"]),
                                       config["projection_seed"] + s) for s in range(values.shape[1])])
        random = (values.swapaxes(0, 1) @ basis[:, None, None]).swapaxes(0, 1)

    def prepare(a, b):
        training_set, checking_set = values[a], values[b]
        if curve:
            components = np.stack([pca_basis(values[:, s], a, max(config["pca_dimensions"]))
                                   for s in range(values.shape[1])])
            training_pc = (training_set.swapaxes(0, 1) @ components[:, None, None]).swapaxes(0, 1)
            checking_pc = (checking_set.swapaxes(0, 1) @ components[:, None, None]).swapaxes(0, 1)
        for design, width in axes:
            if design == "random":
                yield random[a, ..., :width], random[b, ..., :width]
            elif design == "pca":
                yield training_pc[..., :width], checking_pc[..., :width]
            else:
                yield training_set, checking_set

    for a, b in folds_for(meta, config["person_folds"], train):
        for j, (fit_x, eval_x) in enumerate(prepare(a, b)):
            predictions = ridge_predictions(fit_x, eval_x, target[a], ridge)
            cv[j] += person_errors(predictions, target[b], people[b])
    # All method choices use the same people and ridge grid. An exact tie follows the listed order.
    regs = np.argmin(cv, axis=1)
    selected = int(np.argmin(cv.min(axis=1)))
    cv_accuracies = 1 - cv / len(set(people[train]))
    trials, predictions = [], []
    for j, (fit_x, eval_x) in enumerate(prepare(train, eval_)):
        design, width = axes[j]
        tag = method + "__" + (design if width is None else f"{design}_{width}")
        alpha = ridge[regs[j]]
        fit = ridge_predictions(fit_x, eval_x, target[train], [alpha])[0]
        for i, coefficient in enumerate(ridge):
            trials.append(dict(task=task, scope=scope, method=method, design=design,
                               dimensions=values.shape[-1] if width is None else width,
                               ridge=coefficient, held_training_person_ba=cv_accuracies[j, i],
                               active_ridge=i == regs[j], selected_setting=j == selected and i == regs[j]))
        predictions.append(emit_rows(meta, eval_, fit, names, tag, scope, alpha))
        if curve and j == selected:
            predictions.append(emit_rows(meta, eval_, fit, names, method + "__selected", scope, alpha))
    return predictions, trials


def load_readers(model, requested):
    readers = previous.make_historical_readers(model)
    identities = {}
    for stage in (*READER_STAGES, "candidate"):
        loaded, provenance = previous.candidate_readers(model.reader, stage)
        readers.update({name: value for name, value in loaded.items() if name in requested})
        identities.update({name: value for name, value in provenance.items() if name in requested})
    path = training.parent_dir(previous.CFG["parent_seed"]) / "weights.pt"
    if "historical_reader" in requested:
        identities["historical_reader"] = dict(path=str(path.relative_to(ROOT)), sha256=file_sha256(path))
    for name in requested:
        if "_random" in name:
            identities[name] = dict(initialization=int(name.split("_seed_")[1].split("_")[0]), trained=False)
    return {name: readers[name] for name in requested}, identities


def stage_for(method):
    if method in {"raw", "latent", "id", "historical_reader"}:
        return "historical"
    if method.endswith("_long_reader"):
        return "long"
    if method.endswith("_repeat_reader") or method == "no_cross_repeat_short_reader" or "_random" in method:
        return "repeat"
    return "candidate"


def retained_arrays(source_paths, methods, meta):
    arrays = {}
    for stage, path in source_paths.items():
        with np.load(path, allow_pickle=False) as retained:
            np.testing.assert_array_equal(retained["id"], meta.id.to_numpy())
            for method in methods:
                if stage_for(method) == stage:
                    arrays[method] = retained["full__" + method]
    return arrays


def collect(panel, nets, readers, indices, exact_ids, scales, pre, batch):
    """Per branch, keep the full continuous, lookup and reader vectors on named sites and slots."""
    blocks = {}
    replay_ids = []
    raw_attributes = []
    books = [net.branches[b]["quantizer"].codebook for net in nets for b in "SO"]
    with torch.inference_mode():
        for start in range(0, len(indices), batch):
            ix = indices[start:start + batch]
            raw = [x[ix] for x in panel["raw"]]
            for view, tags in [("full", list(readers)), ("pre", pre)]:
                if view == "pre" and not tags:
                    continue
                hidden = torch.zeros(raw[0].shape[:3], dtype=torch.bool)
                hidden[..., previous.MASKS[view]] = True
                waves = [observed_view(x, hidden, mod, panel["gain"]) for mod, x in enumerate(raw)]
                latent, codes, replay = previous.code_streams(nets, waves)
                support = slice(None) if view == "full" else slice(0, 2)
                if view == "full":
                    replay_ids.append(replay.numpy().astype(np.uint16))
                    codes = [book[torch.as_tensor(exact_ids[ix, j].astype(np.int64))]
                             for j, book in enumerate(books)]
                vectors = dict(latent=torch.stack(latent, 1), id=torch.stack(codes, 1))
                for tag in tags:
                    if tag not in vectors:
                        reader, cross = readers[tag]
                        vectors[tag] = four_stream_hidden(reader, [codes[:2], codes[2:]], panel["xy"][ix],
                                                          [hidden, hidden], cross=cross)
                for tag, vector in vectors.items():
                    if view == "full" or tag in tags:
                        blocks.setdefault(view + "__" + tag, []).append(vector[:, :, :, support].numpy().copy())
                if view == "full":
                    native = [value * scale[None, :, None, None] for value, scale in zip(waves, scales, strict=True)]
                    raw_attributes.append(torch.stack(previous.raw_features(*native), 1).numpy())
    return ({name: np.concatenate(values) for name, values in blocks.items()},
            np.concatenate(replay_ids), np.concatenate(raw_attributes))


def save_array(path, value):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    temporary.replace(path)


def validate_four_coordinates(blocks, retained, replay, exact, raw, config):
    mismatched = replay != exact
    detail = dict(exact_id_cell_fraction=(1 - mismatched.mean(axis=(0, 2, 3))).tolist())
    if min(detail["exact_id_cell_fraction"]) < previous.CFG["id_replay_min_agreement"]:
        raise ValueError("replayed IDs disagree with the historical panel")
    np.testing.assert_allclose(raw, retained["raw"], **config["raw_tolerance"])
    coordinates = {"raw": float(np.abs(raw - retained["raw"]).max())}
    for method in set(retained) - {"raw"}:
        values = torch.from_numpy(blocks["full__" + method])
        old_four = torch.stack(previous.compact(values.unbind(1)), dim=1).numpy()
        np.testing.assert_allclose(old_four, retained[method], **config["replay_tolerance"], err_msg=method)
        coordinates[method] = float(np.abs(old_four - retained[method]).max())
    detail["retained_projection_max_abs_difference"] = coordinates
    return detail


def raw_reference_trials(meta, raw, config):
    raw_predictions, raw_trials = fit_family(meta, raw, "raw_ordered", config)
    raw_trials = [dict(row, design="ordered_raw") for row in raw_trials]
    return raw_predictions[0], raw_trials


def prior_name(method):
    return {"latent": "latent_ordered", "id": "id_ordered"}.get(method, method)


def check_predictions(new, old, config, method):
    current = new.assign(method=method)
    before = old[(old.scope == "people") & (old.method == method)]
    current = current.set_index("id").sort_index()
    before = before.set_index("id").sort_index()
    np.testing.assert_array_equal(current.index.to_numpy(), before.index.to_numpy())
    np.testing.assert_array_equal(current.prediction.to_numpy(), before.prediction.to_numpy())
    labels = previous.TASKS[current.task.iloc[0]]
    columns = ["score_" + label for label in labels]
    diff = (current[columns] - before[columns]).abs().to_numpy().max()
    if diff > config["score_atol"]:
        raise ValueError(f"{method}: four-coordinate score replay difference {diff}")
    return float(diff)


def choose_reference(contract, task, all_predictions, trials):
    rows, records = [], []
    for seed, candidates in contract.get("fair_references", {}).get(task, {}).items():
        ranked = []
        for name in candidates:
            if name == "raw_ordered":
                trial = trials[trials.method.eq(name) & trials.selected_setting]
            else:
                method, design = name.split("__")
                trial = trials[trials.method.eq(method)]
                trial = (trial[trial.selected_setting] if design == "selected"
                         else trial[trial.design.eq(design) & trial.active_ridge])
            if len(trial) != 1:
                raise ValueError(f"{name} needs exactly one training comparison score per reference")
            ranked.append(dict(task=task, reader_seed=int(seed), method=name,
                               training_cv_ba=float(trial.held_training_person_ba.iloc[0])))
        best = max(ranked, key=lambda x: x["training_cv_ba"])["method"]
        records.extend(dict(row, selected=row["method"] == best) for row in ranked)
        chosen = all_predictions[(all_predictions.scope == "people") & (all_predictions.method == best)]
        if chosen.empty:
            raise ValueError(f"no held-person predictions for selected training reference {best}")
        rows.append(chosen.assign(method=f"capacity_reference_seed_{seed}"))
    return rows, records


def plot_scores(task, people, trials, folder, key):
    import matplotlib.pyplot as plt

    layers = trials[(trials.scope == "people") & trials.active_ridge].groupby("method", sort=False)
    show = [(method, layer) for method, layer in layers if method in key["curves"]]
    show = show or [(method, layer) for method, layer in layers if method in key["full"]]
    fig, axes = plt.subplots((len(show) + 1) // 2, 2, figsize=(12, 2.8 * ((len(show) + 1) // 2)),
                             squeeze=False, sharey=True, layout="constrained")
    full = people[people.scope.eq("people")]
    raw = full.loc[full.method.eq("raw_ordered"), "ba"].mean()
    for (method, layer), ax in zip(show, axes.flat):
        ax.axhline(raw, color="#494949", lw=1.3, linestyle="--", label="Raw ordered mean")
        for kind, color, marker in [("random", "#356c92", "o"), ("pca", "#9f482b", "s"),
                                     ("full", "#277557", "D")]:
            widths, means = [], []
            for row in layer[layer.design.eq(kind)].itertuples():
                tag = f"{method}__{kind}" + ("" if kind == "full" else f"_{row.dimensions}")
                values = full.loc[full.method.eq(tag), "ba"].to_numpy()
                if len(values):
                    widths.append(row.dimensions)
                    means.append(values.mean())
                    ax.scatter([row.dimensions] * len(values), values, marker=marker, facecolor="none",
                               edgecolor=color, alpha=0.65, s=16)
            if widths:
                ax.plot(widths, means, color=color, marker=marker, linewidth=1.2,
                        label=kind.upper() if kind == "pca" else kind.title())
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(set(layer.dimensions)), sorted(set(layer.dimensions)))
        ax.set_ylim(0, 1.015)
        names = {"latent": "Continuous latent", "id": "Codebook ID embeddings"}
        ax.set_title(names.get(method, method.replace("_", " ").title()))
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("Coordinates per branch")
        ax.set_ylabel("Balanced accuracy")
    for ax in list(axes.flat)[len(show):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
    task_names = {"mental_arithmetic": "Mental arithmetic", "wg": "Word generation",
                  "motor_imagery": "Motor imagery", "nback": "N-back"}
    fig.suptitle(task_names[task] + "\nHollow marks show held participants. Filled marks show their mean.",
                 fontsize=13)
    fig.savefig(folder / "capacity_v2.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def representation_identity(contract_path, task, metadata, readers, retained):
    return dict(task=task, data=metadata, readers=readers,
                config_sha256=file_sha256(contract_path),
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                sources={str(path.relative_to(ROOT)): file_sha256(path) for path in (
                    Path(__file__).resolve(), Path(previous.__file__).resolve(), Path(training.__file__).resolve(),
                    ROOT / "src/foundation/typed_span.py", ROOT / "src/foundation/fixed_span_reader.py")},
                retained_sources={str(path.relative_to(ROOT)): file_sha256(path) for path in retained})


def run_task(contract_path, contract, task, pilot):
    output = ROOT / contract["output"]
    folder = output / "pilot" / task if pilot else output / task
    key = contract["tasks"][task]
    config = contract["readout"]
    methods = [*key["curves"], *key["full"]]
    reader_names = [method for method in methods if method not in {"latent", "id"}]
    start = time.monotonic()
    with owner_lock(folder):
        meta_full = training.ledger()
        previous.check_ledger(meta_full)
        indices = np.flatnonzero(meta_full.task.eq(task))
        meta = meta_full.iloc[indices].reset_index(drop=True)
        data_identity = training.panel_identity()
        references = {stage: previous.OUT / stage / (task + "_features.npz")
                      for stage in {stage_for(method) for method in ["raw", *methods]}}
        for stage in {*references, "repeat"}:
            record = json.loads((previous.OUT / stage / "summary.json").read_text())
            if record["status"] != "completed" or record["identity"]["data"] != data_identity:
                raise ValueError(f"retained {stage} has a different event or parent identity")
        retained_predictions_path = previous.OUT / "repeat" / "predictions.csv.gz"
        model = training.load_parent(contract["parent_seed"])
        readers, reader_ids = load_readers(model, reader_names)
        identity = representation_identity(contract_path, task, data_identity, reader_ids,
                                           [*references.values(), retained_predictions_path])
        launch = folder / "identity.json"
        summary = folder / "summary.json"
        if launch.is_file() and json.loads(launch.read_text()) != identity:
            raise ValueError("resumed evaluation would mix different panel or extraction identities")
        if summary.is_file() and json.loads(summary.read_text())["status"] == "completed":
            return
        write_json(launch, identity)
        (folder / "resolved.yaml").write_text(contract_path.read_text())
        print(f"{task}: parent and retained panel verified", flush=True)
        representations = folder / "representations"
        representations.mkdir(exist_ok=True)
        marker = representations / "done.json"
        if not marker.is_file():
            panel = training.load_panel()
            scale = panel["scale"][indices].clone()
            scale[:, 1] /= panel["gains"][task]
            if not torch.equal(scale, scale[0:1].expand_as(scale)):
                raise ValueError("inconsistent native units/scales")
            with np.load(training.parent_dir(contract["parent_seed"]) / "tokens.npz", allow_pickle=False) as tokens:
                np.testing.assert_array_equal(tokens["events"], meta_full.id.to_numpy())
                exact = tokens["ids"]
            retained = retained_arrays(references, ["raw", *methods], meta)
            if pilot:
                train = np.flatnonzero(meta.split.eq("train"))[:contract["resources"]["pilot_events"]]
                indices = indices[train]
                meta = meta.iloc[train]
                retained = {method: x[train] for method, x in retained.items()}
            begin = time.monotonic()
            blocks, replay, raw = collect(panel, model.nets, readers, indices, exact, scale[0],
                                          key.get("sequence_controls", []), contract["resources"]["event_batch"])
            seconds = time.monotonic() - begin
            regression = validate_four_coordinates(blocks, retained, replay, exact[indices], raw, config)
            blocks["full__raw"] = retained["raw"]
            for name, vector in blocks.items():
                if not np.isfinite(vector).all():
                    raise ValueError("nonfinite representation " + name)
                save_array(representations / (name + ".npy"), vector)
            save_array(representations / "native_scale.npy", scale[0].numpy())
            meta.to_csv(folder / "events.csv", index=False)
            marker_payload = dict(status="completed", rows=len(indices), seconds=seconds,
                                  events_per_second=len(indices) / seconds, regression=regression,
                                  stream_axis=list(STREAMS), arrays={name: list(x.shape) for name, x in blocks.items()})
            pending = marker.with_suffix(".partial")
            write_json(pending, marker_payload)
            pending.replace(marker)
            del blocks, panel, retained
            print(f"{task}: extracted and checked {len(indices)} events at {len(indices) / seconds:.2f} events/s", flush=True)
        if pilot:
            write_json(summary, dict(status="completed", experiment_id=contract["experiment_id"],
                                     scope="training-only extraction pilot", elapsed_s=time.monotonic() - start))
            return
        retained_predictions = pd.read_csv(retained_predictions_path)
        retained_predictions = retained_predictions[retained_predictions.task.eq(task)].copy()
        expected = set(meta.loc[meta.split.eq("validation"), "id"])
        if set(retained_predictions.id) != expected:
            raise ValueError("historical prediction roster is different")

        def read(name):
            return np.load(representations / (name + ".npy"), mmap_mode="r", allow_pickle=False)

        raw = read("full__raw")
        raw_preds, raw_trials = raw_reference_trials(meta, raw, config)
        trials = list(raw_trials)
        replay_scores = {"raw_ordered": check_predictions(raw_preds, retained_predictions, config, "raw_ordered")}
        predictions = [retained_predictions]
        for method in methods:
            values = read("full__" + method)
            method_predictions, method_trials = fit_family(meta, values, method, config, curve=method in key["curves"])
            if method in key["curves"]:
                four = next(frame for frame in method_predictions if frame.method.iloc[0] == method + "__random_4")
                replay_scores[method] = check_predictions(four, retained_predictions, config, prior_name(method))
            predictions.extend(method_predictions)
            trials.extend(method_trials)
            print(f"{task}: {method} fitted, elapsed {time.monotonic() - start:.1f} s", flush=True)
        if key.get("sequence_controls"):
            n = meta.event.to_numpy()
            ranges = [(n >= lo) & (n <= hi) for lo, hi in previous.READOUT["nback_held_ordinal_ranges"]]
            if not np.all(sum(ranges) == 1):
                raise ValueError("n-back ordinal coverage")
            for method in ["raw_ordered", *key["sequence_controls"]]:
                source = "raw" if method == "raw_ordered" else method
                values = read("full__" + source)
                for scope in ("phase", "precue"):
                    if scope == "precue" and source == "raw":
                        continue  # The exact retained raw pre-cue control is copied above.
                    if scope == "precue":
                        values = read("pre__" + source)
                    seq_predictions, seq_trials = fit_family(meta, values, method, config, scope=scope)
                    predictions.extend(seq_predictions)
                    trials.extend(seq_trials)
                for held in ranges:
                    a = np.flatnonzero(meta.split.eq("train").to_numpy() & ~held)
                    b = np.flatnonzero(meta.split.eq("validation").to_numpy() & held)
                    seq_predictions, _ = fit_family(meta, read("full__" + source), method, config,
                                                      scope="people_and_ordinal_range", train=a, eval_=b)
                    predictions.extend(seq_predictions)
        all_predictions = pd.concat(predictions, ignore_index=True)
        all_trials = pd.DataFrame(trials)
        reference_predictions, selection = choose_reference(contract, task, all_predictions, all_trials)
        all_predictions = pd.concat([all_predictions, *reference_predictions], ignore_index=True)
        if all_predictions.duplicated(["id", "scope", "method"]).any():
            raise ValueError("duplicate held-person predictions")
        if (all_predictions.groupby(["scope", "method"]).size() != len(expected)).any():
            raise ValueError("incomplete held-person predictions")
        people = previous.metrics(all_predictions)
        all_predictions.to_csv(folder / "predictions.csv.gz", index=False)
        all_trials.to_csv(folder / "readout_trials.csv", index=False)
        if selection:
            pd.DataFrame(selection).to_csv(folder / "reference_selection.csv", index=False)
        people.to_csv(folder / "people.csv", index=False)
        plot_scores(task, people, all_trials, folder, key)
        scores = people.groupby(["task", "scope", "method"], as_index=False).agg(
            ba=("ba", "mean"), macro_f1=("macro_f1", "mean"), people=("subject", "nunique"), events=("events", "sum"))
        scores.to_csv(folder / "scores.csv", index=False)
        write_json(summary, dict(status="completed", experiment_id=contract["experiment_id"], identity=identity,
                                 elapsed_s=time.monotonic() - start, held_events=len(expected),
                                 held_people=meta.loc[meta.split.eq("validation"), "subject"].nunique(),
                                 replay_scores_max_abs_diff=replay_scores,
                                 scope="reused public development, exploratory"))


def summarize(contract):
    out = ROOT / contract["output"]
    with owner_lock(out):
        task_results = {task: json.loads((out / task / "summary.json").read_text()) for task in contract["tasks"]}
        if any(item["status"] != "completed" for item in task_results.values()):
            raise ValueError("all public task evaluations must complete before summarization")
        for file in ("predictions.csv.gz", "readout_trials.csv", "people.csv", "scores.csv", "reference_selection.csv"):
            sources = [out / task / file for task in task_results]
            if file == "reference_selection.csv":
                sources = [out / task / file for task in PRIMARY_TASKS]
            combined = pd.concat([pd.read_csv(path, low_memory=False) for path in sources], ignore_index=True)
            combined.to_csv(out / file, index=False)
        people = pd.read_csv(out / "people.csv")
        indices = ["task", "scope", "subject"]
        raw = people[(people.scope == "people") & (people.method == "raw_ordered")]
        compared = people[(people.scope == "people") & people.method.str.contains("__")]
        paired = compared.merge(raw, on=indices, suffixes=("_candidate", "_reference"), validate="many_to_one")
        paired["delta_ba"] = paired.ba_candidate - paired.ba_reference
        paired["delta_macro_f1"] = paired.macro_f1_candidate - paired.macro_f1_reference
        paired.to_csv(out / "paired_people.csv", index=False)
        write_json(out / "summary.json", dict(status="completed", experiment_id=contract["experiment_id"],
                                              scope="reused public development, exploratory", tasks=task_results))


def render(contract):
    out = ROOT / contract["output"]
    with owner_lock(out, "render"):
        for task, key in contract["tasks"].items():
            folder = out / task
            result = json.loads((folder / "summary.json").read_text())
            if result["status"] != "completed":
                raise ValueError(f"render requires completed frozen predictions for {task}")
            plot_scores(task, pd.read_csv(folder / "people.csv"), pd.read_csv(folder / "readout_trials.csv"), folder, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("stage", choices=("pilot", "task", "summarize", "render"))
    parser.add_argument("--task", choices=tuple(previous.TASKS))
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    contract = yaml.safe_load(args.config.read_text())
    check(contract)
    if args.stage == "summarize":
        summarize(contract)
    elif args.stage == "render":
        render(contract)
    elif args.task is None:
        parser.error("pilot and task require --task")
    else:
        threads = args.threads or contract["resources"]["threads_per_task"]
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        with threadpool_limits(limits=threads):
            run_task(args.config, contract, args.task, args.stage == "pilot")
