"""Train matched source controls and replay the signed R11 theta decision."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_theta_assignment as assignment
import score_four_stream_theta_assignment_e8_replay as replay
import score_four_stream_theta_shared_teacher as teacher
from experiments.scripts import score_four_stream_dynamics_mechanisms as effects
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_decision import donor_indices
from src.foundation.four_stream_eeg_offset import EEGMarginOffset
from src.utils.io import file_sha256


ROOT, RUN, rank, trainer = teacher.ROOT, teacher.RUN, teacher.rank, teacher.trainer
CONFIG = teacher.CONFIG.with_name("four_stream_theta_shared_teacher_pairing_v1.yaml")
OUT = teacher.OUT / "original" / "pairing"
DIGEST = trainer.decision.a5.digest
ROLES = ("paired_only", "mismatched")


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    prior = teacher.contract()
    phase = assignment.CONFIG.with_name(spec["source_reader"])
    reader, optimizer, old = trainer.contract(phase)
    arm = spec["reader_arm"]
    if (ROOT / spec["output"] != OUT or spec["scope"] != prior["scope"] or spec["parent"] != "original"
            or spec["assignment"] != "theta" or spec["folds"] != prior["outer_folds"]
            or spec["source_teacher"] != teacher.CONFIG.name or spec["reader_seeds"] != prior["parents"]["original"]
            or spec["reader_epochs"] != prior["reader_epoch"]
            or trainer.resolve_design(reader["arms"][arm]) != trainer.resolve_design(dict(width=8))
            or reader["phase_training"]["assignment_tags"]["theta"] != "r10-theta"):
        raise ValueError("pairing controls must retain the nominated R10/R11 scope, body and exposure")
    return spec, phase, optimizer, old


def exact_donors(ledger, full_metadata, points):
    if not points.split.eq("train").all():
        raise ValueError("pairing is restricted to signed train-only arrays")
    original = pd.Index(full_metadata.id).get_indexer(points.id)
    if (original < 0).any():
        raise ValueError("target events lost their native donor coordinates")
    donors, available = donor_indices(full_metadata, original)
    present = available.astype(bool)
    values = pd.Index(ledger.id).get_indexer(full_metadata.id.iloc[donors[present]])
    if (values < 0).any() or not np.isin(values, points.index).all():
        raise ValueError("source donor left its grouped cohort")
    return present, values


def paired_support(ledger, full_metadata, outer):
    pairs = np.full(len(ledger), -1, dtype=np.int64)
    support = {}
    for task, (fit, _) in outer.items():
        available, sources = exact_donors(ledger, full_metadata, fit)
        found = fit.iloc[available]
        if (set(found.subject) != set(fit.subject)
                or (found.groupby(trainer.full.PERSON).condition.nunique() != 2).any()):
            raise ValueError("matched sources leave a planned fitting person or class without support")
        pairs[found.index] = sources
        support[task] = found
    return support, pairs


def adjusted_heads(heads, task, q, temperature, gamma):
    if task != teacher.TASK:
        return heads
    nominal = heads / temperature
    corrected = EEGMarginOffset.offset_heads(nominal, gamma * q)
    torch.testing.assert_close(corrected[:, 1], nominal[:, 1], rtol=0, atol=0)
    return corrected


def verify_teacher(runtime, panel, outer, phase, spec, weights, seed, fold):
    folder = teacher.OUT / "original" / "fit" / f"fold_{fold}"
    metadata = folder / "summary.json"
    receipt = trainer.decision.a5.read(metadata)
    state, result = folder / "shared_teacher.pt", folder / "predictions.csv.gz"
    if (receipt["status"] != "completed" or receipt["pilot"] or not receipt["restore_verified"]
            or receipt["scope"] != spec["scope"] or receipt["parent"] != "original" or receipt["fold"] != fold
            or seed not in receipt["seeds"] or receipt["codes"] != weights
            or receipt["config_sha256"] != file_sha256(teacher.CONFIG)
            or any(receipt["files"][path.name] != file_sha256(path) for path in (state, result))):
        raise ValueError("R11 teacher calibration identity does not match the nominee")
    portable = torch.load(state, map_location=runtime.device, weights_only=True)
    route = portable["grids"][seed]["theta"]
    gamma, temperature = float(route["scalar"]["true"]), float(route["temperature"])
    if (not np.isfinite([temperature, gamma]).all() or temperature <= 0 or gamma < 0
            or portable["encoder_sha256"] != panel[-1]["exact_assignment_grid"]["physical_encoder"]):
        raise ValueError("teacher map, scalar or temperature differs from the physical assignment")
    archived, _, signed = replay.archived(
        spec["reader_arm"], seed, fold, "r10-theta", spec["reader_epochs"], phase, panel[-1], "theta",
    )
    if (route["base"]["fit_receipt_sha256"] != signed["receipt_sha256"]
            or route["base"]["checkpoint_sha256"] != signed["checkpoint_sha256"]
            or route["base"]["emitted"] != panel[-1]["exact_assignment_grid"]):
        raise ValueError("teacher was not frozen on the same original e8 grid and checkpoint")
    _, held = outer[teacher.TASK]
    offsets = teacher.hard_q(runtime, held, portable["slope"], portable)["true"].cpu()
    heads = replay.archive_heads(archived, held, teacher.TASK)
    fused = adjusted_heads(heads, teacher.TASK, offsets, temperature, gamma).mean(1)
    saved = pd.read_csv(result, dtype={"id": str})
    reference = saved.loc[saved.method.eq("theta_learned") & saved.task.eq(teacher.TASK) & saved.seed.eq(seed)]
    np.testing.assert_array_equal(reference.id, held.id)
    np.testing.assert_allclose(fused.numpy(), reference[["logit_0", "logit_1"]].to_numpy(), atol=2e-6, rtol=2e-5)
    np.testing.assert_array_equal(reference.prediction, np.asarray(trainer.ordered.TASKS[teacher.TASK])[
        fused.argmax(1).numpy()
    ])
    return offsets, temperature, gamma, dict(
        teacher_receipt_sha256=file_sha256(metadata), teacher_sha256=receipt["files"][state.name],
        comparison_sha256=receipt["files"][result.name], theta_grid=panel[-1]["exact_assignment_grid"],
        originally_nominated_e8=signed, temperature=temperature, gamma=gamma,
        verified_existing_nominee=True, same_recipient_q_sha256=DIGEST(offsets.numpy()),
    )


def training_targets(runtime, support):
    labels = {}
    for task, points in support.items():
        y = pd.Categorical(points.condition, categories=trainer.ordered.TASKS[task]).codes
        labels[task] = torch.full((len(runtime.ids),), -1, dtype=torch.int64, device=runtime.device)
        labels[task][points.index.to_numpy()] = torch.as_tensor(y.astype(np.int64), device=runtime.device)
    return labels


def fit_body(runtime, old, training, ledger, support, donors, seed, epochs, role):
    design = trainer.resolve_design(dict(width=8, pairing=role))
    model = trainer.make_model(old, design, seed).to(runtime.device)
    optimizer, parameters = trainer.optimizer_for(model, training)
    initial = DIGEST(torch.cat([value.detach().reshape(-1) for value in parameters]).cpu().numpy())
    labels = training_targets(runtime, support)
    curves, draws = [], []
    source = donors if role == "mismatched" else None
    for epoch in range(1, epochs + 1):
        sampled = trainer.shared.draw_counts(support, seed, epoch)
        if source is not None and any((source[rows] < 0).any() for rows in sampled.values()):
            raise ValueError("wrong-pair training selected a recipient without an eligible source")
        torch.manual_seed(seed + epoch)
        losses, _ = trainer.train_epoch(model, runtime, optimizer, parameters, labels, sampled, source, None, design, training)
        for task, rows in sampled.items():
            curves.append(dict(task=task, epoch=epoch, split_loss=losses[task]["task"]))
            draws.append(dict(task=task, epoch=epoch, draws=len(rows),
                              exact_draw_ids_sha256=DIGEST(ledger.id.iloc[rows].to_numpy(dtype=str)),
                              donor_draw_ids_sha256=None if source is None else
                              DIGEST(ledger.id.iloc[source[rows]].to_numpy(dtype=str))))
    return model.eval(), pd.DataFrame(curves), pd.DataFrame(draws), initial, design


def output_records(runtime, model, ledger, full_metadata, task, held, temperature, gamma, q, batch):
    rows = held.index.to_numpy()
    available, local_donors = exact_donors(ledger, full_metadata, held)
    prospective = np.full(len(held), "", dtype=object)
    prospective[available] = ledger.id.iloc[local_donors].to_numpy()
    info = held[effects.METADATA].assign(donor_id=prospective, donor_supported=available)
    labels = trainer.ordered.TASKS[task]
    y = torch.as_tensor(pd.Categorical(held.condition, categories=labels).codes.astype(np.int64))
    intact = trainer.decision.predict(model, runtime, task, rows, batch)
    result = effects.event_records(info, labels, "intact", "both", adjusted_heads(intact, task, q, temperature, gamma), y)
    if not torch.isfinite(intact).all():
        raise ValueError("nonfinite intact branch scores")
    donor_scope, altered = replay.replay_donors(runtime, model, ledger, full_metadata, task, rows, batch)
    np.testing.assert_array_equal(available, donor_scope)
    torch.testing.assert_close(altered["theta"], intact[available], atol=2e-6, rtol=2e-5)
    for direction, target in zip(replay.DONORS, (*effects.MODALITIES, "both"), strict=True):
        heads = adjusted_heads(altered[direction], task, q[available], temperature, gamma)
        result = pd.concat([result, effects.event_records(info.iloc[available], labels, "donor_source_path",
                                                          target, heads, y[available])], ignore_index=True)
    return result


def file_inputs(spec, panel, nominee, fold, seed, epochs):
    sources = (CONFIG, trainer.__file__, trainer.decision.__file__, rank.__file__, teacher.__file__,
               assignment.__file__, replay.__file__, effects.__file__, __file__)
    return dict(experiment_id=spec["experiment_id"], scope=spec["scope"], fold=fold, seed=seed,
                epochs=epochs, grid=panel[-1], nominee=nominee,
                sources={str(Path(path).relative_to(ROOT)): file_sha256(path) for path in sources})


def role_fit(path, runtime, old, training, metadata, support, source, seed, epochs, role, context):
    if (path / "fit.json").exists():
        signed = trainer.get_receipt(path)
        if any(signed["identity"][key] != val for key, val in context.items()) or signed["identity"]["arm"] != role:
            raise ValueError("the resumed source-control fit no longer has the signed context")
        state = trainer.full.load_local_fit(path / f"model_epoch_{epochs}.pt")
        model = trainer.make_model(old, signed["identity"]["design"], seed).to(runtime.device).eval()
        if state["identity"] != signed["identity"]:
            raise ValueError("resumed source-control checkpoint identity differs")
        trainer.restore_weights(model, state)
        return model, signed, pd.read_csv(path / "draws.csv", dtype=str)
    model, learning, draws, initial, design = fit_body(
        runtime, old, training, metadata, support, source, seed, epochs, role,
    )
    identity = dict(context, design=design, arm=role, initialization_sha256=initial)
    state = trainer.checkpoint_weights(model, identity, epochs)
    checkpoint = path / f"model_epoch_{epochs}.pt"
    path.mkdir(parents=True, exist_ok=True)
    trainer.ordered.fixed.checkpoint(checkpoint, state)
    trainer.full.csv_atomic(learning, path / "learning.csv")
    trainer.full.csv_atomic(draws, path / "draws.csv")
    signed = dict(status="completed", identity=identity, epochs=epochs, checkpoint_epochs=[epochs], fit_scales=None,
                  active_parameters=sum(value.numel() for value in model.parameters() if value.requires_grad),
                  support={task: dict(events=len(points), people=points.subject.nunique(),
                                      exact_events_sha256=DIGEST(points.id.to_numpy(dtype=str)))
                           for task, points in support.items()},
                  files={name: file_sha256(path / name) for name in (checkpoint.name, "learning.csv", "draws.csv")})
    trainer.full.json_atomic(path / "fit.json", signed)
    return model, signed, pd.read_csv(path / "draws.csv", dtype=str)


def scope_folder(seed, fold, pilot):
    root = OUT / "pilot" if pilot else OUT
    return root / f"seed_{seed}" / f"fold_{fold}"


def fit_cell(seed, fold, device, pilot):
    started = time.monotonic()
    spec, phase, training, old = contract()
    if seed not in spec["reader_seeds"] or fold not in spec["folds"] or torch.device(device).type != "cuda":
        raise ValueError("source controls need a registered original-D1 held assignment fit and CUDA")
    path = scope_folder(seed, fold, pilot)
    with owner_lock(path):
        if (path / "summary.json").exists():
            raise FileExistsError("keep the completed paired-training comparison")
        base, provenance = rank.load_training_panel()
        full_metadata = rank.FIXED.ledger()
        release = assignment.OUT / f"fold_{fold}"
        panel = assignment.load_assignment_panel(base, fold, "theta", release)
        replay.validate_dictionaries(panel)
        metadata = panel[0]
        outer = {task: splits[fold] for task, splits in rank.each_fold(metadata, len(spec["folds"])).items()}
        support, source = paired_support(metadata, full_metadata, outer)
        runtime = trainer.DevicePanel(panel, device)
        q, temperature, gamma, nominee = verify_teacher(runtime, panel, outer, phase, spec, provenance, seed, fold)
        epochs = 1 if pilot else spec["reader_epochs"]
        context = file_inputs(spec, panel, nominee, fold, seed, epochs)
        cells, draws, events, signatures = {}, {}, {}, {}
        torch.cuda.reset_peak_memory_stats(device)
        for role in ROLES:
            target = path / role
            model, cells[role], draws[role] = role_fit(target, runtime, old, training, metadata, support, source,
                                                      seed, epochs, role, context)
            signatures[role] = file_sha256(target / "fit.json")
            case = []
            for task, (_, held) in outer.items():
                offset = q if task == teacher.TASK else torch.zeros(len(held))
                case.append(output_records(runtime, model, metadata, full_metadata, task, held,
                                           temperature, gamma, offset, training["batch"]))
            events[role] = pd.concat(case, ignore_index=True)
            trainer.full.csv_atomic(events[role], target / "replay.csv.gz")
            print(f"{role} seed={seed} fold={fold} exposure={epochs} exact matched source audit", flush=True)
        good, bad = ROLES
        effects.verify_paired_exposure(cells[good], cells[bad], draws[good], draws[bad])
        people = effects.compare_pairing_events(events[good], events[bad], trainer.ordered.TASKS).assign(
            seed=seed, fold=fold
        )
        trainer.full.csv_atomic(people, path / "people.csv")
        files = ("people.csv", *(f"{role}/replay.csv.gz" for role in ROLES))
        trainer.full.json_atomic(path / "summary.json", dict(
            status="completed", pilot=pilot, identity=context,
            matched_fit_receipts=signatures, elapsed_seconds=time.monotonic()-started, device=device,
            peak_cuda_mib=torch.cuda.max_memory_reserved(device) / 2**20, invocation=os.environ.get("INVOCATION_ID"),
            files={name: file_sha256(path / name) for name in files},
        ))


def assess():
    spec = contract()[0]
    target = OUT / "evidence"
    with owner_lock(target):
        if (target / "summary.json").exists():
            raise FileExistsError("keep the completed source-control evidence")
        people, receipts = [], {}
        for seed in spec["reader_seeds"]:
            for fold in spec["folds"]:
                file = scope_folder(seed, fold, False) / "summary.json"
                result = trainer.decision.a5.read(file)
                path = file.with_name("people.csv")
                identity = result["identity"]
                if (result["status"] != "completed" or result["pilot"] or identity["seed"] != seed
                        or identity["fold"] != fold or identity["epochs"] != spec["reader_epochs"]
                        or not identity["nominee"]["verified_existing_nominee"]
                        or file_sha256(path) != result["files"][path.name]):
                    raise ValueError("missing exact train-only nominee replay")
                receipts[str(file.relative_to(OUT))] = file_sha256(file)
                people.append(pd.read_csv(path, dtype={"subject": str}))
        by_seed = pd.concat(people, ignore_index=True)
        pooled = effects.pool_pairing_seeds(by_seed, spec["reader_seeds"])
        summary = effects.summarize_pairing(pooled)
        per_seed = pd.concat([effects.summarize_pairing(rows).assign(seed=seed)
                              for seed, rows in by_seed.groupby("seed")], ignore_index=True)
        tables = {"people.csv": pooled, "by_task.csv": summary, "people_by_seed.csv": by_seed, "by_seed.csv": per_seed}
        for name, frame in tables.items():
            trainer.full.csv_atomic(frame, target / name)
        trainer.full.json_atomic(target / "summary.json", dict(
            status="completed", experiment_id=spec["experiment_id"], scope=spec["scope"], fold_receipts=receipts,
            config_sha256=file_sha256(CONFIG), analysis_sha256=file_sha256(__file__),
            files={name: file_sha256(target / name) for name in tables},
            method="Average seeds within held participant. 95% descriptive paired person intervals. Positive intact advantage favors paired-trained.",
            endpoint="Training-by-replay compares the extra donor degradation under paired training to the same loss under mismatch training.",
        ))
    columns = ["task", "target", "people", "events", "intact_advantage_ba_decrease", "intact_advantage_nll_increase",
               "paired_nll_increase", "wrong_nll_increase", "interaction_nll_increase",
               "interaction_nll_increase_low", "interaction_nll_increase_high"]
    print(summary[columns].round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "fit", "assess"))
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), action="append")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "assess":
        assess()
    elif args.fold:
        for fold in args.fold:
            fit_cell(args.seed, fold, args.device, args.stage == "pilot")
    else:
        parser.error("select one or more registered held training folds")
