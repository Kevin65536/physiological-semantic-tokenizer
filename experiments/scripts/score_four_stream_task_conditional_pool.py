"""Replay the frozen MA nominal route and independent WG rank-four probability pool."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_rank_skip as mix
from four_stream_shared_independent_panel import hb_state_hash
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_rank_skip import OrderedRankFourSkip
from src.utils.io import file_sha256


decision, trainer, strong, rank, targets = mix.decision, mix.trainer, mix.strong, mix.rank, mix.targets
ROOT, FIXED, TASKS, EVENT = mix.ROOT, mix.FIXED, mix.TASKS, mix.EVENT
CONFIG = mix.CONFIG.with_name("four_stream_dynamics_task_conditional_pool_v1.yaml")
OUT = mix.OUT / "task_conditional"
ARMS = ("baseline8_raw", "baseline32_raw", "baseline8_calibrated", "baseline32_calibrated",
        "rank4_calibrated", "full_hard", "ordinary_scrambled")
CALIBRATED_READERS = {"baseline8": 8, "baseline32": 32}


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    r6 = mix.contract()
    pool = mix.probability_contract(r6)
    if (ROOT / spec["output"] != OUT or tuple(spec["tasks"]) != TASKS
            or spec["parent_experiment"] != pool["experiment_id"] or spec["parents"] != ["original", "independent"]
            or any(spec[key] != r6[key] for key in ("scope", "reader_seeds", "outer_folds"))
            or spec["nominee"] != dict(mental_arithmetic="nominal_shared_baseline8",
                                       wg="nominal_shared_baseline8_plus_ordered_rank4_probability_pool")):
        raise ValueError("invalid fixed task-conditional probability routing")
    return spec, r6


def independent_assets(ledger):
    joint = decision.a5.joint
    cfg, owner = joint.contract(joint.INDEPENDENT_CONFIG)
    checkpoint_config = ROOT / cfg["replication_parent"]["config"]
    base, fit, base_dir, replay_meta = FIXED.expanded.replication_fit(
        FIXED.expanded.replication_contract(checkpoint_config), "cpu",
    )
    identity_fields = ["id", "dataset", "subject", "split", "task", "record", "event", "eeg_start", "hb_start"]
    pd.testing.assert_frame_equal(replay_meta[identity_fields].reset_index(drop=True),
                                  ledger[identity_fields].reset_index(drop=True))
    archives = decision.shared.OUT / "independent/tokenizer_inputs.json"
    legacy = decision.a5.read(archives)["candidate"]
    correction_path = decision.RUN / "waveforms/independent/historical_lookup_audit.json"
    corrected = decision.a5.read(correction_path)
    representation = decision.a5.read(base_dir / "representation.json")
    state_path = owner / "alpha/weights.pt"
    proof = decision.a5.read(state_path.with_name("done.json"))
    verification = decision.a5.read(owner / "verification.json")
    if (representation != legacy["parent"] or fit["weights_sha256"] != representation["checkpoint_sha256"]
            or representation["scores_sha256"] != file_sha256(base_dir / "tokens.npz")
            or corrected["historical_independent_a6_input_sha256"] != file_sha256(archives)
            or legacy["intervention"] != "alpha" or legacy["tokenizer_sha256"] != file_sha256(state_path)
            or proof["status"] != "completed" or proof["weights_sha256"] != legacy["tokenizer_sha256"]
            or verification["status"] != "passed"):
        raise ValueError("independent role-specific lineage or correction changed")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    hb = FIXED.load_books(base.nets)[1]
    books = decision.eeg_books(state) + [book.clone() for book in hb]
    dictionaries = {name: decision.a5.digest(book.numpy())
                    for name, book in zip(decision.a5.STREAMS, books, strict=True)}
    if dictionaries != corrected["corrected_dictionary_sha256"]["candidate"] or hb_state_hash(base) != legacy["Hb_model_state_sha256"]:
        raise ValueError("independent α dictionary aliases or optical identities changed")
    tokenizer = dict(legacy, dictionaries=dictionaries, legacy_dictionary_receipt={
        "sha256": file_sha256(archives), "dictionaries": legacy["dictionaries"],
    })
    target = targets.TARGETS / "independent/train/summary.json"
    target_receipt = decision.a5.read(target)
    fixed = target_receipt["identity"]
    train = ledger.loc[ledger.split.eq("train") & ledger.task.isin(TASKS)]
    if (target_receipt["status"] != "completed" or not target_receipt["complete_support"]
            or fixed["tokenizer"] != tokenizer or fixed["split"] != "train" or fixed["pilot"]
            or fixed["tasks"] != list(TASKS) or fixed["events_sha256"] != decision.a5.digest(train.id.to_numpy(dtype=str))):
        raise ValueError("expected the exact corrected v5 independent training artifact")
    ids, rosters, archive_proofs = {}, [], {}
    for task in TASKS:
        events = ledger.loc[ledger.task.eq(task)]
        n = strong.train_prefix(events)
        directory = owner / "evaluation" / task
        archive, score = directory / "predictions.npz", directory / "summary.json"
        expected = legacy["task_hard_ids"][task]
        identity = decision.a5.read(score)
        if (file_sha256(archive) != expected["scoring_archive_sha256"]
                or file_sha256(score) != expected["score_summary_sha256"] or identity["status"] != "completed"
                or identity["identity"]["parent"] != representation
                or identity["identity"]["fits"]["alpha"]["weights_sha256"] != legacy["tokenizer_sha256"]
                or not verification["checks"][task]["paired_hb_ids_equal"]):
            raise ValueError("archived independent α scores have different model provenance")
        shape = (len(events), 4, 4, 15)
        event_prefix = strong.npz_prefix(archive, "all_events", (len(events),), None, n)
        np.testing.assert_array_equal(event_prefix, events.id.iloc[:n])
        words = strong.npz_prefix(archive, "alpha_ids", shape, np.uint16, n)
        parent_words = strong.npz_prefix(archive, "parent_ids", shape, np.uint16, n)
        np.testing.assert_array_equal(words[:, 2:], parent_words[:, 2:])
        if any(int(words[:, j].max()) >= len(book) for j, book in enumerate(books)):
            raise ValueError("the independent hard-ID prefix exceeds its role-specific dictionaries")
        ids[task] = words
        rosters.append(events.iloc[:n])
        archive_proofs[task] = dict(archive_sha256=expected["scoring_archive_sha256"],
                                    train_ids_sha256=decision.a5.digest(words))
    positions = pd.concat(rosters).index.to_numpy()
    sorted_rows = np.argsort(positions)
    np.testing.assert_array_equal(positions[sorted_rows], train.index)
    if decision.a5.digest(np.concatenate([ids[task] for task in TASKS])[sorted_rows]) != fixed["hard_ids_sha256"]:
        raise ValueError("independent train rows do not reproduce v5 hard-ID identity")
    return tokenizer, books, ids, archive_proofs, file_sha256(target)


def margin(heads):
    return heads.mean(1).diff(dim=-1).flatten().numpy().astype(np.float64)


def independent_reader(panel, device_panel, outer, fold, spec, config, width, seed):
    if seed == spec["reader_seeds"][0]:
        predicted, _, note = mix.outer_reader(panel, device_panel, outer, fold, config, "baseline", width, seed)
        return predicted, note, None
    arm, design, old, training = mix.branch_design(config, width, "baseline")
    fit = {task: rows[0] for task, rows in outer.items()}
    model, draws, _ = mix.fit_reader(panel, device_panel, config, design, old, training, fit, seed)
    results = {
        task: decision.predict(model, device_panel, task, held.index.to_numpy(), training["batch"])
        for task, (_, held) in outer.items()
    }
    proof = dict(arm=arm, fold=fold, draws=[entry for batch in draws for entry in batch],
                 fit_event_sha256={task: decision.a5.digest(events.id.to_numpy(dtype=str))
                                   for task, events in fit.items()})
    weights = {k: v.detach().cpu() for k, v in decision.full.trainable_state(model).items()}
    return results, proof, weights


def score_independent(panel, outer, saved, oof=None):
    result, weights = [], []
    held = outer["mental_arithmetic"][1]
    for key in CALIBRATED_READERS:
        raw = margin(saved["heads"][key]["mental_arithmetic"])
        for mode, scale in (("raw", 1.), ("calibrated", saved["temperature"][key]["mental_arithmetic"])):
            result.append(mix.margin_replay(held, "mental_arithmetic", f"{key}_{mode}", raw / scale))
            if key == "baseline8" and mode == "raw":
                nominee = result[-1].assign(method="task_conditional")
                np.testing.assert_array_equal(nominee.logit_1, raw)
                np.testing.assert_array_equal(nominee[["prob_0", "prob_1"]], result[-1][["prob_0", "prob_1"]])
                result.append(nominee)

    fit, held = outer["wg"]
    frozen = saved.get("pool_weights")
    if frozen is None:
        inner_rows = [part.assign(calibration_fold=k) for k, (_, part) in enumerate(decision.full.person_folds(fit, 3))]
        nested = pd.concat(inner_rows).set_index("id", drop=False).loc[fit.id].reset_index(drop=True)
        oof = oof.loc[oof.task.eq("wg")]
        fit_reader = mix.matching_scores(oof, "baseline8", "component", nested, nested=True).logit_1.to_numpy()
    native_ids = panel[1][held.index]
    books = tuple(panel[3][0] + panel[3][1])
    for key in CALIBRATED_READERS:
        r = margin(saved["heads"][key]["wg"])
        for name, t in (("raw", 1.), ("calibrated", saved["temperature"][key]["wg"])):
            result.append(mix.margin_replay(held, "wg", f"{key}_{name}", r/t))
    for order, method in (("ordered", "task_conditional"), ("scrambled", "ordinary_scrambled")):
        side = saved["factors"][order]
        t = float(side["temperature"])
        if frozen is None:
            fit_skip = mix.matching_scores(oof, f"skip_{order}", "component", nested, nested=True).logit_1.to_numpy()
            fitted = mix.linear_pool_weight(nested, fit_reader, fit_skip/t, "wg")
            chosen = dict(task="wg", method=method, **fitted, skip_temperature=t)
        else:
            chosen = frozen[method]
        weights.append(chosen)
        r = saved["heads"]["baseline8"]["wg"]
        native = torch.as_tensor(native_ids, dtype=torch.int64)
        words = native if order == "ordered" else torch.as_tensor(
            strong.shuffled(native_ids[..., None], held.id, strong.contract()[0]["shuffle_seed"])[..., 0],
            dtype=torch.int64,
        )
        model = OrderedRankFourSkip(side["left"], side["right"], side["intercept"],
                                    saved["temperature"]["baseline8"]["wg"], t)
        s = model.skip_margin(words, books)
        exact = model.forward_probabilities(r, words, books, skip_weight=chosen["skip_weight"]).numpy()
        compare = mix.probability_replay(held, "wg", method, margin(r), s.numpy()/t, chosen["skip_weight"])
        np.testing.assert_allclose(exact, compare[["prob_0", "prob_1"]], rtol=2e-13, atol=2e-14)
        result.append(compare)
        if order == "ordered":
            result.append(mix.margin_replay(held, "wg", "rank4_calibrated", s.numpy()/t))
    result.append(mix.margin_replay(held, "wg", "full_hard", saved["full_margin"].numpy() / saved["full_temperature"]))
    return pd.concat(result, ignore_index=True), pd.DataFrame(weights)


def independent_fit(spec, r6, seed, fold, device):
    started = time.monotonic()
    if seed not in spec["reader_seeds"] or fold not in spec["outer_folds"]:
        raise ValueError("invalid independent replication cell")
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("independent nested readers use the established CUDA training path")
    config = dict(r6, parent="independent")
    dest = OUT / "independent" / f"seed_{seed}" / f"fold_{fold}"
    with owner_lock(dest):
        if (dest / "summary.json").exists():
            raise FileExistsError("completed independent replication cell is retained")
        panel, panel_proof = mix.load_training_panel(independent_assets)
        data = trainer.DevicePanel(panel, device)
        groups = mix.each_fold(panel[0], len(spec["outer_folds"]))
        outer = {task: sections[fold] for task, sections in groups.items()}
        factors, rank_oof, rank_proof = mix.skip_fit(panel, {"wg": outer["wg"]}, fold, config, retained=False)
        proofs, heads, temperatures, nested, inner_proof, reader_weights = {}, {}, {}, [rank_oof], {}, {}
        for key, width in CALIBRATED_READERS.items():
            replay, proof, state = independent_reader(panel, data, outer, fold, spec, config, width, seed)
            fitted, oof, inner = mix.nested_reader_temperature(panel, data, outer, config, "baseline", width, seed)
            nested.append(oof)
            proofs[key], heads[key], temperatures[key], inner_proof[key] = proof, replay, fitted, inner
            if state is not None:
                reader_weights[key] = state
            print(f"independent seed {seed} fold {fold} {key} complete", flush=True)
        if (proofs["baseline8"]["draws"] != proofs["baseline32"]["draws"]
                or [x["draws"] for x in inner_proof["baseline8"]] != [x["draws"] for x in inner_proof["baseline32"]]):
            raise ValueError("independent reader exposures differ")
        calibration_oof = pd.concat(nested, ignore_index=True)
        payload = dict(
            heads=heads, factors={key: {name: torch.as_tensor(value, dtype=torch.float64)
                                        for name, value in factors[("wg", key)].items() if name != "weighted_energy"}
                                  for key in ("ordered", "scrambled")},
            temperature={key: {task: receipt["temperature"] for task, receipt in items.items()}
                         for key, items in temperatures.items()},
            full_margin=torch.from_numpy(factors[("wg", "full")]["held_margin"]),
            full_temperature=float(factors[("wg", "full")]["temperature"]),
            outer_reader_weights=reader_weights,
        )
        state_path = dest / "state.pt"
        predictions, weights = score_independent(panel, outer, payload, calibration_oof)
        # Recording learned weights with the inference state requires no recomputation at use time.
        payload["pool_weights"] = {record["method"]: record for record in weights.to_dict("records")}
        trainer.ordered.fixed.checkpoint(state_path, payload)
        payload_reload = torch.load(state_path, map_location="cpu", weights_only=True)
        predictions2, weights2 = score_independent(panel, outer, payload_reload)
        pd.testing.assert_frame_equal(predictions, predictions2, check_exact=True)
        pd.testing.assert_frame_equal(weights, weights2, check_exact=True)
        files = {"predictions.csv.gz": predictions, "people.csv": mix.metrics(predictions), "weights.csv": weights,
                 "nested_oof.csv.gz": calibration_oof}
        for name, frame in files.items():
            decision.full.csv_atomic(frame, dest / name)
        decision.full.json_atomic(dest / "summary.json", dict(
            status="completed", parent="independent", seed=seed, fold=fold, scope=spec["scope"],
            experiment_id=spec["experiment_id"], protocol_sha256=file_sha256(CONFIG), source_sha256=file_sha256(__file__),
            tokenizer=panel[-1], panel=panel_proof, outer_reader=proofs, calibration_reader=inner_proof,
            rank=rank_proof, reader_temperature=temperatures, exact_ma_nominal_route=True,
            exact_integer_input_restoration=True, elapsed_seconds=time.monotonic() - started,
            invocation=os.environ.get("INVOCATION_ID"), gpu=torch.cuda.get_device_name(device),
            max_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
            files={name: file_sha256(dest / name) for name in (*files, state_path.name)},
        ))


def summaries(metrics):
    collected = {}
    for task, rows in metrics.groupby("task"):
        expected = ARMS if task == "wg" else ARMS[:4]
        tables = mix.compare_summaries(rows, [("task_conditional", label) for label in expected])
        for name, part in tables.items():
            collected.setdefault(name, []).append(part)
    return {name: pd.concat(parts, ignore_index=True) for name, parts in collected.items()}


def original_score(spec):
    root = mix.OUT / "evidence/probability_pool"
    archive, summary = root / "predictions.csv.gz", root / "summary.json"
    proof = decision.a5.read(summary)
    if proof["status"] != "completed" or file_sha256(archive) != proof["files"][archive.name]:
        raise ValueError("expected completed frozen probability replay")
    dest = OUT / "original"
    with owner_lock(dest):
        if (dest / "summary.json").exists():
            raise FileExistsError("original task route score already retained")
        numeric = pd.read_csv(archive)
        meta = FIXED.ledger()
        by_task = mix.each_fold(meta.loc[meta.split.eq("train") & meta.task.isin(TASKS)], 3)
        all_rows, weights = [], []
        for (seed, fold, task), group in numeric.groupby(["seed", "fold", "task"]):
            expected = ARMS[:-1] if task == "wg" else ARMS[:4]
            route = "ordinary_pool" if task == "wg" else "baseline8_raw"
            chosen = group.loc[group.method.eq(route)].copy()
            methods = group.loc[group.method.isin(expected)].copy()
            parts = [methods, chosen.assign(method="task_conditional")]
            if task == "wg":
                source = mix.OUT / f"seed_{seed}" / f"fold_{fold}"
                completed = decision.a5.read(source / "summary.json")
                names = ("calibration_oof.csv.gz", "predictions.csv.gz")
                if any(file_sha256(source / name) != completed["files"][name] for name in names):
                    raise ValueError("matched shuffled skip proof changed")
                calibration, base_out = (pd.read_csv(source/name).query("task=='wg'") for name in names)
                fit, held = by_task[task][fold]
                nested = pd.concat([chk.assign(calibration_fold=i)
                                    for i, (_, chk) in enumerate(decision.full.person_folds(fit, 3))])
                rs = mix.matching_scores(calibration, "baseline8", "component", nested, nested=True).logit_1.to_numpy()
                ss = mix.matching_scores(calibration, "skip_scrambled", "component", nested, nested=True).logit_1.to_numpy()
                t = completed["rank"]["wg/scrambled"]["temperature"]["temperature"]
                fit_w = mix.linear_pool_weight(nested, rs, ss/t, task)
                r = mix.matching_scores(base_out, "baseline_ordered", "method", held).reader_margin.to_numpy()
                s = mix.matching_scores(base_out, "physical_scrambled", "method", held).rank_skip_margin.to_numpy()/t
                parts.append(mix.probability_replay(held, task, "ordinary_scrambled", r, s, fit_w["skip_weight"])
                             .assign(seed=seed, fold=fold))
                weights.append(dict(task=task, seed=seed, fold=fold, method="ordinary_scrambled", **fit_w))
            all_rows.extend(parts)
        predictions = pd.concat(all_rows, ignore_index=True)
        if predictions.duplicated(["method", "id", "seed", "fold"]).any():
            raise ValueError("duplicate original task row")
        people = pd.concat([mix.metrics(part).assign(seed=seed, fold=fold)
                            for (seed, fold), part in predictions.groupby(["seed", "fold"])], ignore_index=True)
        tables = summaries(people) | {"predictions.csv.gz": predictions, "scrambled_weights.csv": pd.DataFrame(weights)}
        for name, values in tables.items():
            decision.full.csv_atomic(values, dest / name)
        decision.full.json_atomic(dest / "summary.json", dict(
            status="completed", parent="original", protocol_sha256=file_sha256(CONFIG), scope=spec["scope"],
            source_sha256=file_sha256(summary), exact_ma_nominal_route=True,
            files={name: file_sha256(dest / name) for name in tables},
        ))


def summarize_independent(spec):
    dest = OUT / "independent" / "evidence"
    with owner_lock(dest):
        if (dest / "summary.json").exists():
            raise FileExistsError("independent replication summary retained")
        people, receipts = [], {}
        for seed in spec["reader_seeds"]:
            for fold in spec["outer_folds"]:
                root = dest.parent / f"seed_{seed}" / f"fold_{fold}"
                path = root / "summary.json"
                record = decision.a5.read(path)
                if (record["status"] != "completed" or record["parent"] != "independent"
                        or record["seed"] != seed or record["fold"] != fold
                        or record["files"]["people.csv"] != file_sha256(root / "people.csv")):
                    raise ValueError("independent score receipt changed")
                receipts[str(path.relative_to(ROOT))] = file_sha256(path)
                people.append(pd.read_csv(root / "people.csv").assign(seed=seed, fold=fold))
        tables = summaries(pd.concat(people, ignore_index=True))
        for name, metrics in tables.items():
            decision.full.csv_atomic(metrics, dest / name)
        decision.full.json_atomic(dest / "summary.json", dict(
            status="completed", parent="independent", scope=spec["scope"], protocol_sha256=file_sha256(CONFIG),
            receipts=receipts, same_people_as_original=True,
            files={name: file_sha256(dest / name) for name in tables},
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("original", "independent", "independent-summary"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec, r6 = contract()
    if args.stage == "original":
        return original_score(spec)
    if args.stage == "independent-summary":
        return summarize_independent(spec)
    if args.seed is None or args.fold is None:
        parser.error("independent fits require a seed and an explicit outer fold")
    return independent_fit(spec, r6, args.seed, args.fold, args.device)


if __name__ == "__main__":
    main()
