"""Audit an actual physical phase readout on held people through its fitted task logits."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from run_dual_component_tokenizer import owner_lock
from score_four_stream_dynamics_mechanisms import (
    METADATA,
    MODALITIES,
    assert_other_head_intact,
    event_records,
    summarize_people,
    verify_intact_events,
)
from score_four_stream_dynamics_targets import FEATURES, TARGETS, fit_scale, load_targets
import train_four_stream_dynamics as trainer
from src.data.four_stream_units import hb_native_scale
from src.foundation.four_stream_decision import donor_indices
from src.foundation.four_stream_physical_readout import coarsen_slots, gather_phases
from src.utils.io import file_sha256


RUN = trainer.RUN
OUT = RUN / "physical_readout_replay"
LABELS = trainer.ordered.TASKS
PERSON = trainer.full.PERSON


def native_hb_errors(table):
    """Report measured phase/slot RMSE in native Hb/s, preserving pooled NMSE."""
    gains = trainer.decision.a5.read(trainer.ordered.fixed.PANEL_DIR / "panel.json")["gains"]
    for task in trainer.TASKS:
        selected = table.task.eq(task) & table.descriptor.isin(FEATURES[1:])
        table.loc[selected, "rmse"] = hb_native_scale(table.loc[selected, "rmse"], gains[task])
    return table


def descriptor_scores(fit_values, fit, held_values, held, candidates, phase_order):
    """Score native measured slot and 10-second phase errors with fit-only denominators."""
    fit_values = torch.as_tensor(fit_values).double()
    held_values = torch.as_tensor(held_values).double()
    scale_slot = fit_scale(fit_values, fit)
    group_counts = fit.groupby(PERSON).id.transform("size").to_numpy()
    weights = torch.from_numpy(1. / group_counts)
    fit_phase = coarsen_slots(fit_values)
    scale_phase = torch.einsum("n,nspf->sf", weights / (weights.sum() * 3), fit_phase.square()).sqrt()
    if not torch.isfinite(scale_phase).all() or (scale_phase <= 1e-12).any():
        raise ValueError("nonpositive measured phase error denominator on fit people")
    result = []
    held_phase = coarsen_slots(held_values)
    for name, raw in candidates.items():
        values = torch.as_tensor(raw).double()
        if values.shape != held_values.shape or not torch.isfinite(values).all():
            raise ValueError("descriptor replay differs from held measured support")
        phases = coarsen_slots(values)
        levels = [("slot", values, held_values, scale_slot), ("phase", phases, held_phase, scale_phase)]
        if name == "readout":
            shuffled = gather_phases(phases, phase_order.cpu())
            levels.append(("phase_shuffled", shuffled, held_phase, scale_phase))
        for level, predicted, measured, scale in levels:
            error = predicted - measured
            for person, positions in held.groupby(PERSON, sort=True).indices.items():
                native = error[positions].square().mean(dim=(0, 1, 2)).sqrt()
                normalized = (error[positions] / scale[:, None]).square().mean(dim=(0, 1, 2))
                for j, descriptor in enumerate(FEATURES):
                    result.append(dict(zip(PERSON, person, strict=True), task=held.task.iloc[0],
                                       descriptor=descriptor, method=name, support=level, events=len(positions),
                                       rmse=float(native[j]), nmse=float(normalized[j])))
    return result


def descriptor_replacement(readout, task, codes, original, donor, modality, branches):
    """Change only one modality's added input, leaving the original task context fixed."""
    changed = [donor[modality][branch] if branch in branches else codes[modality][branch] for branch in (0, 1)]
    result = original.clone()
    features = slice(0, 1) if modality == 0 else slice(1, 3)
    result[..., features] = readout.describe_modality(task, changed, modality)
    return result


def phase_balance(metadata, order):
    """Record the full permutation roster separately by task and known condition."""
    order = order.detach().cpu().numpy()
    if order.shape != (len(metadata), 3):
        raise ValueError("phase order balance requires one permutation per event")
    codes = ["".join(str(i) for i in row) for row in order]
    observed = metadata[["task", "condition"]].assign(order=codes)
    counts = observed.groupby(["task", "condition"]).order.value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=["012", "021", "102", "120", "201", "210"], fill_value=0)
    totals = counts.sum(axis=1)
    if not totals.gt(0).all() or int(totals.sum()) != len(order):
        raise ValueError("unrecognized hard-ID phase order")
    return counts.add_prefix("order_").assign(
        events=totals, identity_fraction=counts["012"] / totals,
    ).reset_index()


def slot_ids_by_phase_order(words, order):
    """Replay the same whole-phase permutation before code lookup on all streams/sites."""
    slots = (5 * order[..., None] + torch.arange(5, device=words.device)).flatten(1)
    return torch.take_along_dim(words, slots[:, None, None], dim=-1)


def task_replay(model, panel, ledger, fit, held, train_targets, held_targets, task, batch):
    labels = LABELS[task]
    fit_rows, rows = fit.index.to_numpy(), held.index.to_numpy()
    donors, eligible = donor_indices(ledger, rows)
    eligible = eligible.astype(bool)
    metadata = held[METADATA].assign(donor_supported=eligible)
    support = metadata.groupby([*PERSON, "task"], sort=True).agg(
        planned_events=("id", "size"), donor_events=("donor_supported", "sum"),
    ).reset_index()
    y = torch.as_tensor(pd.Categorical(held.condition, categories=labels).codes.astype(np.int64), device=panel.device)
    if (y < 0).any() or np.intersect1d(fit_rows, rows).size:
        raise ValueError("replay must retain disjoint fit and held support and registered conditions")
    readout = model.physical
    slot_values, phase_orders, events = [], [], []
    for lower in range(0, len(rows), batch):
        selected = slice(lower, lower + batch)
        words = panel.ids[rows[selected]]
        codes = trainer.ordered.vectors(panel.books, words)
        described = readout.describe(task, codes)
        order = readout.phase_order(words)
        active_order = order if readout.architecture == "physical_phase_shuffled" else None
        opposite_order = None if active_order is not None else order
        intact = panel.scores(model, task, rows[selected])
        suppressed = panel.scores(model, task, rows[selected], apply_physical=False)
        rebuilt = suppressed + readout.residual(task, described, active_order)
        torch.testing.assert_close(rebuilt, intact, rtol=0, atol=0)
        replayed = suppressed + readout.residual(task, described, opposite_order)
        altered_words = slot_ids_by_phase_order(words, order)
        altered_codes = trainer.ordered.vectors(panel.books, altered_words)
        altered = readout.describe(task, altered_codes)
        torch.testing.assert_close(coarsen_slots(altered), gather_phases(coarsen_slots(described), order),
                                   rtol=1e-5, atol=2e-5)
        pooled = described.mean(dim=2, keepdim=True)
        reference = torch.cat([modality.phase_center for modality in readout.tasks[task]], dim=-1)
        phase_only = described - pooled + reference[:, None, :]
        pooled_logits = suppressed + readout.residual(task, pooled.expand_as(described))
        phase_only_logits = suppressed + readout.residual(task, phase_only, active_order)
        for name, predictions in (("intact", intact), ("side_readout_removed", suppressed),
                                  ("phase_order_replay", replayed), ("whole_window_mean", pooled_logits),
                                  ("within_event_zero_mean", phase_only_logits)):
            events.append(event_records(metadata.iloc[selected], labels, name, "both", predictions, y[selected]))
        mask = eligible[selected]
        if mask.any():
            donor_pair = trainer.ordered.vectors(panel.books, panel.ids[donors[selected][mask]])
            actual_codes = [[branch[mask] for branch in pair] for pair in codes]
            donor_order = None if active_order is None else active_order[mask]
            for mod, modality in enumerate(MODALITIES):
                for tag, branches in (("S", (0,)), ("O", (1,)), ("SO", (0, 1))):
                    changed = descriptor_replacement(readout, task, actual_codes, described[mask], donor_pair, mod, branches)
                    replay = intact[mask].clone()
                    replay[:, mod] = suppressed[mask, mod] + readout.residual(task, changed, donor_order)[:, mod]
                    assert_other_head_intact(replay, intact[mask], mod)
                    recipient = metadata.iloc[selected].iloc[np.flatnonzero(mask)]
                    events.append(event_records(recipient, labels, f"{tag}_donor", modality, replay, y[selected][mask]))
        slot_values.append(described.cpu())
        phase_orders.append(order.cpu())
    people = descriptor_scores(
        train_targets["measured"], fit, held_targets["measured"], held,
        {"readout": torch.cat(slot_values), "direct_decode_native": held_targets["decoded_native"],
         "flat": np.zeros_like(held_targets["measured"])}, torch.cat(phase_orders),
    )
    return events, people, support, phase_balance(metadata, torch.cat(phase_orders))


def contribution_scores(model, panel, task, points, scope, batch):
    """Summarize physical and ordinary logit margins on each fitting or held participant."""
    rows = points.index.to_numpy()
    plain, full = [], []
    for start in range(0, len(rows), batch):
        selected = rows[start:start + batch]
        plain.append(panel.scores(model, task, selected, apply_physical=False).cpu())
        full.append(panel.scores(model, task, selected).cpu())
    base, intact = torch.cat(plain), torch.cat(full)
    result = []
    labels = LABELS[task]
    for (name, base_output), (_, intact_output) in zip(
        trainer.decision.each_head(base), trainer.decision.each_head(intact), strict=True,
    ):
        base_margin = base_output[:, 1] - base_output[:, 0]
        intact_margin = intact_output[:, 1] - intact_output[:, 0]
        residual = intact_margin - base_margin
        observed = points[[*PERSON, "condition"]].assign(
            absolute_base=base_margin.abs().numpy(),
            absolute_intact=intact_margin.abs().numpy(),
            absolute_physical=residual.abs().numpy(),
            squared_base=base_margin.square().numpy(),
            squared_physical=residual.square().numpy(),
            classification_flip=(base_output.argmax(1) != intact_output.argmax(1)).numpy(),
        )
        raw_scores = trainer.full.curve_person_rows(base_output, points, labels)
        intact_scores = trainer.full.curve_person_rows(intact_output, points, labels)
        for raw, complete in zip(raw_scores, intact_scores, strict=True):
            mask = np.ones(len(points), dtype=bool)
            record = {}
            for field in PERSON:
                record[field] = raw[field]
                if raw[field] != complete[field]:
                    raise ValueError("ordinary and physical logits use different participants")
                mask &= observed[field].eq(raw[field]).to_numpy()
            averages = observed.loc[mask].groupby("condition").mean(numeric_only=True).mean().to_dict()
            result.append(dict(
                **record, task=task, head=name, scope=scope, events=raw["events"],
                absolute_base=averages["absolute_base"], absolute_intact=averages["absolute_intact"],
                absolute_physical=averages["absolute_physical"], rms_base=np.sqrt(averages["squared_base"]),
                rms_physical=np.sqrt(averages["squared_physical"]),
                classification_flip_fraction=averages["classification_flip"],
                ba_gain=complete["ba"] - raw["ba"], nll_gain=raw["nll"] - complete["nll"],
                macro_f1_gain=complete["macro_f1"] - raw["macro_f1"],
            ))
    return result


@torch.inference_mode()
def replay(parent, arm, seed, fold, epoch, device, batch):
    started = time.monotonic()
    model, panel, _, fit_receipt = trainer.load_fit(parent, arm, seed, fold, device=device, epoch=epoch)
    if model.physical is None:
        raise ValueError("replay requires a fitted physical phase arm")
    ledger = panel[0]
    target_folder = TARGETS / parent
    scope = "validation" if fold is None else "train"
    checkpoint = trainer.fit_directory(parent, arm, seed, fold)
    signature = dict(
        fit_receipt_sha256=file_sha256(checkpoint / "fit.json"),
        checkpoint_sha256=fit_receipt["files"][f"model_epoch_{epoch}.pt"],
        targets_fit_sha256=file_sha256(target_folder / "train" / "summary.json"),
        targets_held_sha256=file_sha256(target_folder / scope / "summary.json"),
        implementation_sha256=file_sha256(__file__),
    )
    if fold is None:
        freeze = trainer.decision.a5.read(target_folder / scope / "summary.json")["identity"]["selection_sha256"]
        if freeze != fit_receipt["identity"]["development_plan_sha256"]:
            raise ValueError("development targets and reader must bind the same frozen plan")
    output = OUT / parent / arm / checkpoint.parent.name / checkpoint.name / f"epoch_{epoch}"
    with owner_lock(output):
        receipt = output / "summary.json"
        if receipt.exists():
            saved = trainer.decision.a5.read(receipt)
            expected = dict(signature, implementation_sha256=saved["identity"]["implementation_sha256"])
            if saved["status"] != "completed" or saved["identity"] != expected or any(
                file_sha256(output / name) != digest for name, digest in saved["files"].items()
            ):
                raise ValueError("retained physical readout replay differs from measured or fitted evidence")
            return output
        fit, held = trainer.split(ledger, fold)
        panel_on_device = trainer.DevicePanel(panel, device)
        all_events, people, support, balance, contributions = [], [], [], [], []
        for task in trainer.TASKS:
            training = load_targets(target_folder, panel, fit[task].index.to_numpy())
            scored = load_targets(target_folder, panel, held[task].index.to_numpy())
            recorded = fit_receipt["identity"]["physical_fit"]["tasks"][task]
            if trainer.decision.a5.digest(training["events"]) != recorded["fit_event_sha256"]:
                raise ValueError("physical map and held replay differ in fit participant identity")
            events, rows, counts, orders = task_replay(model, panel_on_device, ledger, fit[task], held[task],
                                             training, scored, task, batch)
            all_events.extend(events)
            people.extend(rows)
            support.append(counts)
            balance.append(orders.assign(fold="complete" if fold is None else fold))
            contributions.extend(contribution_scores(model, panel_on_device, task, fit[task], "fit", batch))
            contributions.extend(contribution_scores(model, panel_on_device, task, held[task], "held", batch))
        events = pd.concat(all_events, ignore_index=True)
        verify_intact_events(events, pd.read_csv(checkpoint / "predictions.csv"), epoch)
        scores = summarize_people(events, LABELS, pd.concat(support, ignore_index=True))
        descriptor_people = native_hb_errors(pd.DataFrame(people))
        files = {"intervention_people.csv": scores, "descriptor_people.csv": descriptor_people,
                 "phase_order_balance.csv": pd.concat(balance, ignore_index=True),
                 "contribution_people.csv": pd.DataFrame(contributions)}
        for name, frame in files.items():
            trainer.full.csv_atomic(frame, output / name)
        trainer.full.json_atomic(receipt, dict(
            status="completed", parent=parent, arm=arm, seed=seed, fold=fold, epoch=epoch, identity=signature,
            scope=scope, elapsed_seconds=time.monotonic() - started, verified_intact_decisions=int(events.control.eq("intact").sum()),
            native_hb_rmse=True,
            files={name: file_sha256(output / name) for name in files},
        ))
    return output


def combine(places, parent, arm, seed, folds, epoch):
    label = "development" if folds == [None] else "training_oof"
    output = OUT / parent / arm / f"seed_{seed}" / label
    with owner_lock(output):
        sources = {}
        for folder in places:
            digest = file_sha256(folder / "summary.json")
            sources[str(folder.relative_to(RUN))] = digest
        receipt = output / "summary.json"
        if receipt.exists():
            prior = trainer.decision.a5.read(receipt)
            if (prior["sources"] != sources or prior["epoch"] != epoch or any(
                file_sha256(output / name) != digest for name, digest in prior["files"].items()
            )):
                raise ValueError("pooled phase evidence changed")
            return output
        descriptors = []
        for place in places:
            frame = pd.read_csv(place / "descriptor_people.csv")
            marker = trainer.decision.a5.read(place / "summary.json").get("native_hb_rmse")
            descriptors.append(frame if marker else native_hb_errors(frame))
        people = pd.concat(descriptors, ignore_index=True)
        decisions = pd.concat([pd.read_csv(place / "intervention_people.csv") for place in places], ignore_index=True)
        descriptor_keys = ["task", "descriptor", "method", "support"]
        decision_keys = ["task", "control", "target", "head"]
        if people.duplicated(descriptor_keys + PERSON).any() or decisions.duplicated(decision_keys + PERSON).any():
            raise ValueError("repeated participant in pooled held physical-readout evidence")
        suitable = decisions.loc[decisions.all_classes]
        descriptor_summary = people.groupby(descriptor_keys, as_index=False).agg(
            people=("nmse", "size"), events=("events", "sum"), nmse=("nmse", "mean"), rmse=("rmse", "mean"),
        )
        decision_summary = suitable.groupby(decision_keys, as_index=False).agg(
            people=("ba_decrease", "size"), events=("paired_events", "sum"),
            ba_decrease=("ba_decrease", "mean"), f1_decrease=("macro_f1_decrease", "mean"),
            nll_increase=("nll_increase", "mean"), nll_increase_people=("nll_increase", lambda values: int((values > 0).sum())),
        )
        phase_counts = pd.concat([pd.read_csv(place / "phase_order_balance.csv") for place in places], ignore_index=True)
        contributions = pd.concat([pd.read_csv(place / "contribution_people.csv").assign(fold=folder)
                                   for place, folder in zip(places, folds, strict=True)], ignore_index=True)
        contribution_keys = ["task", "head", "scope"]
        # Fit populations overlap across folds. First pool each person, then across people.
        grouped_contributions = contributions.drop(columns="fold").groupby(contribution_keys + PERSON)
        contribution_people = grouped_contributions.mean(numeric_only=True).join(
            grouped_contributions.size().rename("fold_repeats"),
        ).reset_index()
        contribution_summary = contribution_people.groupby(contribution_keys, as_index=False).agg(
            people=("absolute_base", "size"),
            absolute_base=("absolute_base", "mean"), absolute_intact=("absolute_intact", "mean"),
            absolute_physical=("absolute_physical", "mean"), rms_base=("rms_base", "mean"),
            rms_physical=("rms_physical", "mean"), ba_gain=("ba_gain", "mean"), nll_gain=("nll_gain", "mean"),
            macro_f1_gain=("macro_f1_gain", "mean"), flips=("classification_flip_fraction", "mean"),
        )
        files = {"intervention_summary.csv": decision_summary, "descriptor_summary.csv": descriptor_summary,
                 "phase_order_balance.csv": phase_counts, "contribution_people.csv": contribution_people,
                 "contribution_summary.csv": contribution_summary}
        for name, frame in files.items():
            trainer.full.csv_atomic(frame, output / name)
        trainer.full.json_atomic(receipt, dict(status="completed", sources=sources, epoch=epoch, native_hb_rmse=True,
                                              files={name: file_sha256(output / name) for name in files}))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="original", choices=("original", "independent"))
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--fold", action="append", choices=("0", "1", "2", "complete"), required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folds = [None if fold == "complete" else int(fold) for fold in args.fold]
    if args.batch < 1 or len(set(folds)) != len(folds) or (None in folds and len(folds) > 1):
        raise ValueError("use positive batches and unique held-training folds or one frozen development fit")
    places = [replay(args.parent, args.arm, args.seed, fold, args.epoch, args.device, args.batch) for fold in folds]
    if folds == [None] or set(folds) == {0, 1, 2}:
        print(combine(places, args.parent, args.arm, args.seed, folds, args.epoch))
    else:
        print("\n".join(map(str, places)))


if __name__ == "__main__":
    main()
