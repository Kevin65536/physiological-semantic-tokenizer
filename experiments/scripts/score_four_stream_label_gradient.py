"""Validate terminal label-gradient arms on the matched public task and voltage support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
import torch

import train_four_stream_label_gradient as experiment
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_label_adaptation import OrderedCodeTaskHead, exact_eeg_codes
from src.utils.io import file_sha256, save_npz_atomic, write_json


fixed = experiment.fixed
physical = experiment.physical
validity = experiment.validity
downstream = experiment.downstream
ARMS = experiment.ARMS
EVENT_COLUMNS = experiment.EVENT_COLUMNS
PARENT = "parent"


def terminal_cell(folder, cfg, config, model, panel, arm, seed):
    path = folder / "checkpoint.pt"
    receipt = fixed.base.read(folder / "done.json")
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["identity"]
    if (receipt["status"] != "completed" or receipt["identity"] != identity
            or path.is_file() is False or receipt["checkpoint_sha256"] != file_sha256(path)
            or identity["config"] != file_sha256(config) or identity["parent"] != panel
            or (identity["arm"], identity["seed"]) != (arm, seed)
            or state["step"] != cfg["training"]["steps"]):
        raise ValueError(f"terminal identity differs for {arm}/{seed}")
    parent = model.nets[0]
    tunable = {key for key, parameter in parent.named_parameters() if parameter.requires_grad}
    stored = state["eeg"]
    old = parent.state_dict()
    if stored.keys() != old.keys() or any(not torch.equal(stored[k], old[k]) for k in old.keys() - tunable):
        raise ValueError("a frozen encoder prefix, voltage decoder or dictionary changed")
    if not any(not torch.equal(stored[k], old[k]) for k in tunable):
        raise ValueError("terminal encoder copied the parent instead of training")
    return state


def encode_split(model, part, batch, *, parent=False):
    ids, codes, decoded_alpha, replay_chunks = [], [], [], []
    net = model.nets[0]
    books = fixed.load_books(model.nets)
    bands = [[8, 13]]
    with torch.inference_mode():
        for start in range(0, len(part["meta"]), batch):
            sl = slice(start, start + batch)
            wave, scale = part["eeg"][sl], part["scale"][sl]
            hard_ids, eeg = exact_eeg_codes(net, wave)
            if parent:
                retained = part["ids"][sl, :2]
                replay_chunks.append(hard_ids.numpy() == retained)
                hard_ids = torch.as_tensor(retained.astype(np.int64))
                eeg = experiment.exact_book_vectors(books, part["ids"][sl], 0)
            eeg_ids = {b: hard_ids[:, j].flatten(0, 1) for j, b in enumerate("SO")}
            decoded = net.decode_ids(eeg_ids)
            alpha = physical.x_spectrum(decoded["sum"], scale.flatten(), bands).reshape(-1, 4, 15)
            ids.append(hard_ids.numpy().astype(np.uint16))
            codes.append(eeg)
            decoded_alpha.append(alpha.numpy())
    replacements = np.concatenate(ids)
    all_ids = np.concatenate([replacements, part["ids"][:, 2:]], axis=1)
    replay = np.concatenate(replay_chunks).mean(axis=(0, 2, 3)) if replay_chunks else None
    return all_ids, torch.cat(codes), np.concatenate(decoded_alpha), replay


def measured_alpha(part):
    wave = part["eeg"]
    return physical.x_spectrum(wave.flatten(0, 1), part["scale"].flatten(), [[8, 13]]).reshape(-1, 4, 15).numpy()


def alpha_readout(fit, dev, y, alpha):
    """One train-calibrated two-branch mapping, with a site-specific target scale."""
    train_codes = fit.movedim(1, 3).reshape(-1, fit.shape[1] * fit.shape[-1]).numpy().astype(np.float64)
    dev_codes = dev.movedim(1, 3).reshape(-1, dev.shape[1] * dev.shape[-1]).numpy().astype(np.float64)
    mean = y.mean(axis=(0, 2))[None, :, None]
    sd = y.std(axis=(0, 2))[None, :, None]
    if (sd <= 1e-6).any():
        raise ValueError("degenerate training alpha scale")
    target = ((y - mean) / sd).ravel().astype(np.float64)
    avg, avg_y = train_codes.mean(axis=0), target.mean()
    train_codes -= avg
    target -= avg_y
    gram = train_codes.T @ train_codes / len(target)
    penalty = alpha * max(gram.diagonal().mean(), 1e-12) * np.eye(len(gram))
    weight = solve(gram + penalty, train_codes.T @ target / len(target), assume_a="pos")
    output = ((dev_codes - avg) @ weight + avg_y).reshape(-1, 4, 15) * sd + mean
    return output, sd


def alpha_people(ids, people, truth, predicted, decoded, sd, arm, seed):
    rows = []
    for label, estimate in (("hard_vector_readout", predicted), ("decoded_X", decoded)):
        error = estimate - truth
        by_event = pd.DataFrame(dict(id=ids, subject=people, nmse=((error/sd)**2).mean(axis=(1, 2)),
                                     rmse_db=np.sqrt((error**2).mean(axis=(1, 2)))))
        rows.append(by_event.assign(arm=arm, reader_seed=seed, quantity=label))
    return pd.concat(rows, ignore_index=True)


@torch.inference_mode()
def task_prediction(cfg, task, model, part, codes, head, reader, arm, seed):
    batch = cfg["training"]["score_batch"]
    labels = np.asarray(cfg["tasks"][task]["labels"])
    design = cfg["arms"][arm]
    books = fixed.load_books(model.nets)
    values = []
    for start in range(0, len(codes), batch):
        sl = slice(start, start + batch)
        x = head(codes[sl], experiment.exact_book_vectors(books, part["ids"][sl], 1), part["xy"][sl], reader, **design)
        values.append(x.numpy())
    values = np.concatenate(values)
    frame = part["meta"][EVENT_COLUMNS].copy()
    frame["scope"], frame["method"], frame["reader_seed"] = "people", arm, seed
    frame["prediction"] = labels[values.argmax(axis=1)]
    for label, value in zip(labels, values.T, strict=True):
        frame["score_" + label] = value
    return frame


def c_comparison(voltage, alpha, health, limits, tolerance, arm, seed):
    working = (voltage.groupby(["arm", "reader_seed", "subject", "component"])[["nmse", "correlation"]]
               .mean().groupby(["arm", "reader_seed", "component"]).mean())
    p, c = working.loc[(PARENT, 0)], working.loc[(arm, seed)]
    component_change = c.nmse / p.nmse - 1
    corr = c.correlation - p.correlation
    macro = c.nmse.mean() / p.nmse.mean() - 1
    dev = health[health.split.eq("validation")].set_index(["arm", "reader_seed", "stream"])
    base_support = dev.loc[(PARENT, 0)]
    here = dev.loc[(arm, seed)]
    coverage = here.supported_coverage / base_support.supported_coverage
    alpha_person = alpha.groupby(["arm", "reader_seed", "quantity", "subject"]).nmse.mean()
    pairs = alpha_person.loc[(arm, seed)] - alpha_person.loc[(PARENT, 0)]
    alpha_delta = pairs.groupby("quantity").mean()
    passed = (
        np.isfinite(coverage.to_numpy()).all() and np.isfinite(alpha_delta.to_numpy()).all()
        and macro <= limits["macro_nmse_relative_increase_max"]
        and component_change.max() <= limits["component_nmse_relative_increase_max"]
        and corr.min() >= -limits["component_correlation_drop_max"]
        and coverage.min() >= limits["minimum_train_supported_development_coverage_ratio"]
        and here.normalized_perplexity.min() > 0 and here.emission_fraction.min() > 0
        and alpha_delta["hard_vector_readout"] <= tolerance
    )
    return dict(arm=arm, reader_seed=seed, passed=bool(passed), macro_nmse_relative_change=float(macro),
                component_nmse_relative_change=component_change.to_dict(), correlations_change=corr.to_dict(),
                coverage_ratio=coverage.to_dict(), alpha_delta_nmse=alpha_delta.to_dict())


def report_task(config_path, task, threads):
    experiment.worker_threads(threads)
    cfg, out, anchor, ordered_cfg, _ = experiment.load_config(config_path)
    start = time.monotonic()
    folder = out / "evaluation" / task
    with owner_lock(folder):
        model = fixed.load_parent(cfg["parent_seed"])
        train, parent_id = experiment.panels(cfg, "train")
        dev, _ = experiment.panels(cfg, "validation")
        train, dev = train[task], dev[task]
        a_cfg = anchor[0]
        a_panel, _ = physical.anchors(dict(a_cfg, tasks=[task]), "validation")
        physical.tune_encoder(model.nets[0])
        cohort = pd.concat((train["meta"], dev["meta"]), ignore_index=True)
        y, y_dev = measured_alpha(train), measured_alpha(dev)
        limits = a_cfg["guardrails"]
        tr = cfg["training"]
        readers = {seed: experiment.ordered.init_reader(ordered_cfg, "pretrained_cross", seed, parent_id)[0]
                   .eval().requires_grad_(False) for seed in cfg["seeds"]}
        predictions, voltage, alpha, health = [], [], [], []
        identities = {}
        vocab = fixed.base.SIZES
        for name, seed in [(PARENT, 0), *((a, s) for a in ARMS for s in cfg["seeds"])]:
            evaluated = model if name == PARENT else copy.deepcopy(model)
            if name != PARENT:
                cell = out / name / f"seed_{seed}"
                state = terminal_cell(cell, cfg, config_path, model, parent_id, name, seed)
                evaluated.nets[0].load_state_dict(state["eeg"])
                identities[f"{name}/seed_{seed}"] = file_sha256(cell / "checkpoint.pt")
            train_ids, train_codes, _, replay_train = encode_split(evaluated, train, tr["score_batch"], parent=name == PARENT)
            dev_ids, dev_codes, direct, replay_dev = encode_split(evaluated, dev, tr["score_batch"], parent=name == PARENT)
            if name == PARENT and (min(replay_train) < .995 or min(replay_dev) < .995):
                raise ValueError("parent CPU IDs no longer agree with the retained full panel")
            pred_alpha, sd = alpha_readout(train_codes, dev_codes, y, tr["alpha_ridge"])
            alpha.append(alpha_people(dev["meta"].id, dev["meta"].subject, y_dev, pred_alpha, direct, sd, name, seed))
            voltage.append(validity.score_anchors(name, evaluated, a_panel[task], a_cfg).assign(reader_seed=seed))
            health.append(validity.health(np.concatenate((train_ids, dev_ids)), cohort, vocab, limits["support"])
                          .assign(arm=name, reader_seed=seed))
            save_npz_atomic(folder / f"{name}_seed_{seed}_ids.npz", train_ids=train_ids, dev_ids=dev_ids,
                            train_events=train["meta"].id.to_numpy(dtype=str), dev_events=dev["meta"].id.to_numpy(dtype=str))
            if name != PARENT:
                prefix = task + "."
                params = {key[len(prefix):]: v for key, v in state["heads"].items() if key.startswith(prefix)}
                head = OrderedCodeTaskHead(96, params["weight"], params["bias"], tr["head_rank"]).eval()
                head.load_state_dict(params)
                predictions.append(task_prediction(cfg, task, evaluated, dev, dev_codes, head, readers[seed], name, seed))
            print(f"{task}: {name}/seed_{seed} scored, elapsed_s={time.monotonic()-start:.1f}", flush=True)
        voltage = pd.concat(voltage, ignore_index=True)
        alpha = pd.concat(alpha, ignore_index=True)
        health = pd.concat(health, ignore_index=True)
        pairs = [c_comparison(voltage, alpha, health, limits, tr["alpha_nmse_max_increase"], arm, seed)
                 for arm in ARMS for seed in cfg["seeds"]]
        pd.concat(predictions, ignore_index=True).to_csv(folder / "predictions.csv.gz", index=False)
        voltage.to_csv(folder / "voltage.csv.gz", index=False)
        alpha.to_csv(folder / "alpha.csv.gz", index=False)
        health.to_csv(folder / "code_usage.csv", index=False)
        write_json(folder / "summary.json", dict(status="completed", task=task, waveform_vocab_alpha=pairs,
                    checks=dict(anchors=int(len(a_panel[task]["events"])), support_passed=True),
                    checkpoints=identities, seconds=time.monotonic()-start))
    return folder


def references(cfg, out, task):
    for source, methods in cfg["references"].items():
        old = pd.read_csv(out.parent / source / "predictions.csv.gz")
        old = old[old.task.eq(task) & old.scope.eq("people") & old.method.isin(methods)].copy()
        if set(old.method) != set(methods):
            raise ValueError(f"missing prespecified {source} reference for {task}")
        if "reader_seed" not in old:
            old["reader_seed"] = 0
        else:
            old["reader_seed"] = old.reader_seed.fillna(0).astype(int)
        yield source, old


def summary(config_path, config, out, collected, threshold):
    matrix, people = [], []
    support = downstream.validation_support(fixed.ledger())
    status = {f.name: fixed.base.read(f / "summary.json") for f in collected}
    for folder in collected:
        task = folder.name
        expected = support[support.task.eq(task)]
        prediction = pd.read_csv(folder / "predictions.csv.gz")
        assert set(prediction.method) == set(ARMS) and set(prediction.reader_seed) == set(config["seeds"])
        matched_sets = list(references(config, out, task))
        for seed in config["seeds"]:
            primary = prediction[(prediction.reader_seed == seed) & prediction.method.eq("flow_cross")]
            candidate = downstream.event_scores(primary, expected, task)
            local = prediction[(prediction.reader_seed == seed) & ~prediction.method.eq("flow_cross")]
            for source, reference in [("label_gradient", local), *matched_sets]:
                for (name, ref_seed), rows in reference.groupby(["method", "reader_seed"]):
                    if ref_seed not in (0, seed) or (name.startswith("capacity_reference_seed_")
                                                     and not name.endswith(f"_{seed}")):
                        continue
                    reference_person = downstream.event_scores(rows, expected, task)
                    paired, effects = downstream.compare_people(candidate, reference_person, threshold)
                    identity = dict(task=task, reader_seed=seed, reference=name, source=source, reference_seed=ref_seed)
                    people.append(paired.assign(**identity))
                    matrix.append(dict(status="scored", **identity, **effects))
    contrasts = pd.DataFrame(matrix)
    contrasts.to_csv(out / "paired_scores.csv", index=False)
    pd.concat(people, ignore_index=True).to_csv(out / "paired_people.csv", index=False)
    qualifies = downstream.passing_tasks(contrasts, list(config["tasks"]))
    c = all(next(row["passed"] for row in status[task]["waveform_vocab_alpha"]
                 if row["arm"] == "flow_cross" and row["reader_seed"] == seed)
            for task in config["tasks"] for seed in config["seeds"])
    if len(qualifies) and c:
        decision = "exploratory task and representation screen passes. Independent-parent and measured physiology remain open."
    else:
        decision = "the registered task and representation screen does not jointly pass."
    write_json(out / "summary.json", dict(status="completed", experiment_id=config["experiment_id"],
                qualifying_task=qualifies, representation_gate_passed=c, decision=decision,
                independent_parents=0, comparison_count=len(contrasts), config_sha256=file_sha256(config_path),
                code_sha256=file_sha256(Path(__file__)), task_evidence={task: f"evaluation/{task}/summary.json" for task in status}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=experiment.CONFIG)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cfg, out, _, _, threshold = experiment.load_config(args.config)
    with owner_lock(out, "evaluation"):
        receipt = fixed.base.read(out / "training_status.json")
        if receipt["status"] != "completed" or len(receipt["cells"]) != len(ARMS) * len(cfg["seeds"]):
            raise ValueError("general scoring requires all matched training cells")
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(report_task, args.config, task, args.threads) for task in cfg["tasks"]]
            collected = [future.result() for future in jobs]
        summary(args.config, cfg, out, collected, threshold)


if __name__ == "__main__":
    main()
