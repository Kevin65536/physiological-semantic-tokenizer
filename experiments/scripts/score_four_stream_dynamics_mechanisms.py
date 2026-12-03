"""Replay task decisions after physical-axis, local S/O, and cross-source interventions."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch

from experiments.scripts.run_dual_component_tokenizer import owner_lock
from experiments.scripts.score_four_stream_decision_paths import METADATA, MODALITIES, score_per_event
from src.foundation.four_stream_decision import donor_indices
from src.utils.io import file_sha256


INTERIOR = slice(3, 12)
BATCH = 32
RIDGE = 0.01
NEIGHBOR_SEED = 61202
NEIGHBOR_CONTROLS = ("swap", "flatten", "random")
FEATURES = ((0,), (1, 2))
LABELS = ("EEG alpha", "HbO slope", "HbR slope")


def person_class_weights(events):
    keys = ["dataset", "subject", "condition"]
    count = events.groupby(keys).id.transform("size").to_numpy()
    classes = events.groupby(keys[:2]).condition.transform("nunique").to_numpy()
    weights = 1 / (count * classes)
    return weights / weights.sum()


def reverse_interior(value):
    result = value.clone()
    result[:, :, INTERIOR] = value[:, :, INTERIOR].flip(2)
    return result


def shifted_companion(value, offset):
    if offset not in (-1, 1):
        raise ValueError("local timing perturbation is one slot in either direction")
    changed = value.clone()
    changed[:, :, INTERIOR] = value[:, :, INTERIOR.start + offset:INTERIOR.stop + offset]
    return changed


def slot_scale(value, weights):
    """RMS over fit events and slots, independently at each site and coordinate."""
    return (torch.einsum("n,nstd->sd", weights, value.square()) / value.shape[2]).clamp_min(1e-12).sqrt()


def physical_directions(projected, measured, weights, seed):
    """Find a site-specific physical subspace of the centered, fit-scaled reader projection."""
    projected = projected.double()
    measured = measured.double()
    weights = torch.as_tensor(weights, device=projected.device, dtype=torch.float64)
    projected = projected - projected.mean(2, keepdim=True)
    measured = measured - measured.mean(2, keepdim=True)
    feature_scale, measured_scale = slot_scale(projected, weights), slot_scale(measured, weights)
    x, y = projected / feature_scale[:, None], measured / measured_scale[:, None]
    mass = weights / projected.shape[2]
    covariance = torch.einsum("n,nstd,nste->sde", mass, x, x)
    association = torch.einsum("n,nstd,nstf->sdf", mass, x, y)
    dimensions, rank = association.shape[-2:]
    if dimensions < 2 * rank:
        raise ValueError("projection needs room for equal-dimensional orthogonal directions")
    diagonal = torch.eye(dimensions, device=x.device, dtype=x.dtype)
    slope = torch.linalg.solve(covariance + RIDGE * diagonal, association)
    if torch.linalg.matrix_rank(slope).min() != rank:
        raise ValueError("fit projection has a deficient physical subspace")
    physical = torch.linalg.qr(slope).Q
    generator = torch.Generator(device=x.device).manual_seed(seed)
    complement = torch.randn(physical.shape, generator=generator, device=x.device, dtype=x.dtype)
    complement -= physical @ (physical.mT @ complement)
    control = torch.linalg.qr(complement).Q
    torch.testing.assert_close(physical.mT @ control, torch.zeros_like(physical.mT @ control))
    return feature_scale, measured_scale, physical, control


def physical_changes(projected, feature_scale, physical, control):
    """Reverse the physical or orthogonal component, preserving content outside the tested subspace."""
    z = projected.double() / feature_scale[:, None]
    delta = reverse_interior(z) - z
    physical_delta = ((delta @ physical) @ physical.mT)
    control_delta = ((delta @ control) @ control.mT)
    dims = (1, 2, 3)
    physical_norm = torch.linalg.vector_norm(physical_delta, dim=dims, keepdim=True)
    control_norm = torch.linalg.vector_norm(control_delta, dim=dims, keepdim=True)
    if ((physical_norm > 1e-12) & (control_norm <= 1e-12)).any():
        raise ValueError("orthogonal reversal cannot match a nonzero perturbation")
    ratio = physical_norm / control_norm.clamp_min(1e-12)
    control_delta *= ratio
    torch.testing.assert_close(physical_norm, torch.linalg.vector_norm(control_delta, dim=dims, keepdim=True))
    fit_units = feature_scale[:, None]
    return (
        (projected + physical_delta * fit_units).to(projected.dtype),
        (projected + control_delta * fit_units).to(projected.dtype),
        (physical_norm.flatten() / np.sqrt(np.prod(z.shape[1:]))),
        ratio.flatten(),
    )


def physical_distance(first, second, scale):
    first = first - first.mean(2, keepdim=True)
    second = second - second.mean(2, keepdim=True)
    difference = (first - second).double() / scale[:, None]
    return difference.square().mean((1, 2, 3)).sqrt()


def capture_projections(task_model, forward):
    """Capture the actual ordered vectors passed to each task head."""
    projected = [None, None]

    def capture(index):
        def hook(_module, args):
            if projected[index] is not None:
                raise ValueError("task head was applied twice")
            projected[index] = args[0].reshape(len(args[0]), 4, 15, -1)
        return hook

    with ExitStack() as hooks:
        for index, head in enumerate(task_model.ordered):
            hooks.callback(head.register_forward_pre_hook(capture(index)).remove)
        logits = forward()
    if any(value is None for value in projected):
        raise ValueError("both actual task heads must execute")
    return logits, projected


def capture_path_messages(task_model, forward):
    captured = {}

    def capture(index):
        def hook(_module, args, output):
            key = int(args[2]), index
            if key in captured:
                raise ValueError("path executed twice")
            captured[key] = output
        return hook

    with ExitStack() as hooks:
        for index, path in enumerate(task_model.reader.paths):
            hooks.callback(path.register_forward_hook(capture(index)).remove)
        forward()
    if set(captured) != {(mod, path) for mod in range(2) for path in range(4)}:
        raise ValueError("path replay requires both directions of the four active paths")
    return captured


def substitute_path_messages(task_model, forward, target, donor_messages):
    """Replace the four realized messages to one modality in the actual forward."""
    def replace(path):
        def hook(_module, args, _output):
            modality = int(args[2])
            if target is None or modality == target:
                return donor_messages[modality, path]
        return hook

    with ExitStack() as hooks:
        for path, module in enumerate(task_model.reader.paths):
            hooks.callback(module.register_forward_hook(replace(path)).remove)
        return forward()


def substitute_companions(coordination, forward, target, *, offset=None, donor_codes=None, branches=(0, 1)):
    """Intervene just on the other stream reaching the selected local S/O residual."""
    if (offset is None) == (donor_codes is None):
        raise ValueError("choose either a timing shift or a donor companion")
    def replace(branch):
        donor_branch = 1 - branch if coordination.architecture == "local_so" else branch

        def hook(_module, args):
            own, companion = args
            replacement = shifted_companion(companion, offset) if donor_codes is None else donor_codes[donor_branch]
            return own, replacement
        return hook

    with ExitStack() as hooks:
        for branch in branches:
            module = coordination.branches[2 * target + branch]
            hooks.callback(module.register_forward_pre_hook(replace(branch)).remove)
        return forward()


def random_order(event_ids, device):
    """Use one fixed order per event, with all original interior joins broken."""
    slots = np.arange(15)
    orders = []
    for event in event_ids:
        digest = sha256(f"{NEIGHBOR_SEED}:{event}".encode()).digest()
        generator = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        order = slots.copy()
        while True:
            order[INTERIOR] = generator.permutation(slots[INTERIOR])
            if np.all(np.abs(np.diff(order[2:13])) != 1):
                break
        orders.append(order)
    return torch.as_tensor(np.stack(orders), device=device)


def neighbor_replacement(center, left, right, control, order):
    """Use the same change for actual reader inputs and physical descriptors."""
    if control == "swap":
        alternate_left, alternate_right = right, left
    elif control == "flatten":
        alternate_left, alternate_right = center, center
    elif control == "random":
        def gather(value, indices):
            return value.gather(2, indices[:, None, :, None].expand_as(value))

        shuffled = gather(center, order)
        inverse = order.argsort(-1)
        alternate_left = gather(torch.cat((shuffled[:, :, :1], shuffled[:, :, :-1]), dim=2), inverse)
        alternate_right = gather(torch.cat((shuffled[:, :, 1:], shuffled[:, :, -1:]), dim=2), inverse)
    else:
        raise ValueError("invalid temporal-neighbor control")
    new_left, new_right = left.clone(), right.clone()
    new_left[:, :, INTERIOR] = alternate_left[:, :, INTERIOR]
    new_right[:, :, INTERIOR] = alternate_right[:, :, INTERIOR]
    return new_left, new_right


def substitute_neighbors(temporal, forward, target, control, order=None):
    """Keep actual center vectors and change only a head's within-modality neighbors."""
    def replace(_module, args):
        center, left, right = args
        return center, *neighbor_replacement(center, left, right, control, order)

    with ExitStack() as hooks:
        for branch in range(2):
            hooks.callback(temporal.branches[2 * target + branch].register_forward_pre_hook(replace).remove)
        return forward()


def event_records(meta, labels, control, target, logits, y, **fields):
    values = score_per_event(logits, y).cpu().numpy()
    records = []
    for head, item in zip((*MODALITIES, "fusion"), values.transpose(1, 0, 2), strict=True):
        logp, confidence, decision, margin = item.T
        records.append(meta.assign(
            control=control, target=target, head=head, nll=-logp,
            prediction=np.asarray(labels)[decision.astype(int)], confidence=confidence, truth_margin=margin, **fields,
        ))
    return pd.concat(records, ignore_index=True)


def summarize_people(events, labels, support):
    effects = pair_with_intact(events)
    keys = ["dataset", "task", "subject", "control", "target", "head"]
    records = []
    for group, rows in effects.groupby(keys, sort=False):
        task = group[1]
        row = dict(zip(keys, group, strict=True), paired_events=len(rows))
        report = summaries(rows, labels[task])
        row.update(all_classes=bool(report), **report)
        records.append(row)
    return pd.DataFrame(records).merge(support, on=keys[:3], validate="many_to_one")


def pair_with_intact(events):
    base = events.loc[events.control.eq("intact"), ["id", "head", "nll", "prediction", "truth_margin"]]
    paired = events.merge(base, on=["id", "head"], suffixes=("", "_intact"), validate="many_to_one")
    paired["correct"] = paired.condition.eq(paired.prediction)
    paired["correct_intact"] = paired.condition.eq(paired.prediction_intact)
    paired["nll_increase"] = paired.nll - paired.nll_intact
    paired["margin_decrease"] = paired.truth_margin_intact - paired.truth_margin
    return paired


def summaries(rows, labels):
    classes = rows.groupby("condition")[["nll_increase", "margin_decrease", "correct", "correct_intact"]].mean()
    if set(classes.index) != set(labels):
        return {}
    means = classes.mean()
    f1 = f1_score(rows.condition, rows.prediction, labels=labels, average="macro", zero_division=0)
    intact = f1_score(rows.condition, rows.prediction_intact, labels=labels, average="macro", zero_division=0)
    return dict(ba_decrease=means.correct_intact - means.correct, macro_f1_decrease=intact - f1,
                nll_increase=means.nll_increase, margin_decrease=means.margin_decrease)


def summarize_measured(events, labels):
    fusion = events.loc[events["head"].eq("fusion")]
    paired = pair_with_intact(fusion)
    keys = ["dataset", "task", "subject", "control", "target"]
    strata = []
    for group, rows in paired.dropna(subset=["measured_fit_median"]).groupby(keys, sort=False):
        high = rows.measured_distance > rows.measured_fit_median
        report = dict(zip(keys, group, strict=True), fit_median=rows.measured_fit_median.iloc[0])
        for flag, name in ((True, "above"), (False, "at_or_below")):
            subset = rows.loc[high.eq(flag)]
            scores = summaries(subset, labels[group[1]])
            report.update({f"{name}_events": len(subset), f"{name}_all_classes": bool(scores)})
            report.update({f"{name}_{metric}": number for metric, number in scores.items()})
        strata.append(report)
    return pd.DataFrame(strata)


def collect_fit_projections(task_model, device_panel, model, task, rows):
    collected = [[], []]
    for start in range(0, len(rows), BATCH):
        indices = rows[start:start + BATCH]
        _, projected = capture_projections(task_model, lambda: device_panel.scores(model, task, indices))
        for parts, values in zip(collected, projected, strict=True):
            parts.append(values.cpu())
    return [torch.cat(parts, dim=0) for parts in collected]


def timing_distances(values, scale):
    earlier, later = (shifted_companion(values, offset) for offset in (-1, 1))
    to_earlier = physical_distance(values, earlier, scale)
    to_later = physical_distance(values, later, scale)
    return {
        "time_reversal": physical_distance(values, reverse_interior(values), scale),
        "earlier": to_earlier,
        "later": to_later,
    }


def neighbor_distances(values, scale, temporal, order):
    left, right = temporal.neighbors(values)
    distances = {}
    for control in NEIGHBOR_CONTROLS:
        new_left, new_right = neighbor_replacement(values, left, right, control, order)
        delta_left = physical_distance(left, new_left, scale)
        delta_right = physical_distance(right, new_right, scale)
        distances[control] = ((delta_left.square() + delta_right.square()) / 2).sqrt()
    return distances


def fit_distance_cutoffs(ledger, positions, values, scale, temporal):
    """Freeze within-task cutoffs from the same fit people used to estimate the axes."""
    distances = timing_distances(values, scale)
    if temporal is not None:
        order = random_order(ledger.id.iloc[positions], temporal.order.device)
        distances.update(neighbor_distances(values.to(order.device), scale.to(order.device), temporal, order))
    cutoffs = {name: float(distance.median()) for name, distance in distances.items()}
    donors, eligible = donor_indices(ledger, positions)
    eligible = eligible.astype(bool)
    if eligible.any():
        donor_positions = pd.Index(positions).get_indexer(donors[eligible])
        distance = physical_distance(values[eligible], values[donor_positions], scale)
        cutoffs["donor"] = float(distance.median())
    return cutoffs


def measured_kwargs(distance, cutoff, **fields):
    return dict(measured_distance=distance.cpu().numpy(), measured_fit_median=cutoff, **fields)


def target_logits(task_model, intact, target, original, changed):
    head = task_model.ordered[target]
    logits = intact.clone()
    # An additive hard-code readout can bypass this ordered projection.
    adjustment = head(changed.flatten(1)) - head(original.flatten(1))
    logits[:, target] += adjustment
    return logits


def assert_other_head_intact(actual, intact, target):
    # The untouched head passes through exactly the same reader and task projection.
    torch.testing.assert_close(actual[:, 1 - target], intact[:, 1 - target], rtol=0, atol=0)


def verify_donor_isolation(ledger, query_rows, selection):
    expected = "validation" if selection is None else "train"
    if not ledger.iloc[query_rows].split.eq(expected).all():
        raise ValueError(f"mechanism evaluation scope requires {expected} rows")
    donors, eligibility = donor_indices(ledger, query_rows)
    return donors, eligibility.astype(bool)


def replay_task(trainer, model, data_panel, task, fit, query, target_folder, fold, device_panel, *, paired_training):
    from experiments.scripts.score_four_stream_dynamics_targets import load_targets

    ledger = data_panel[0]
    task_model = model.tasks[task]
    labels = trainer.full.ordered.TASKS[task]
    fit_rows, query_rows = fit.index.to_numpy(), query.index.to_numpy()
    if (not fit.split.eq("train").all() or not fit.task.eq(task).all() or not query.task.eq(task).all()
            or set(fit[["dataset", "subject"]].itertuples(index=False, name=None))
            & set(query[["dataset", "subject"]].itertuples(index=False, name=None))):
        raise ValueError("fit and replay people must be disjoint within this task")
    donor_rows, eligible = verify_donor_isolation(ledger, query_rows, fold)
    meta = query[METADATA].assign(
        donor_id=[ledger.id.iloc[row] if row >= 0 else "" for row in donor_rows],
        donor_supported=eligible,
    )
    fit_measured = torch.as_tensor(load_targets(target_folder, data_panel, fit_rows)["measured"])
    query_measured = torch.as_tensor(load_targets(target_folder, data_panel, query_rows)["measured"])
    if fit_measured.shape[1:] != (4, 15, 3) or query_measured.shape[1:] != (4, 15, 3):
        raise ValueError("mechanism axes require admitted site, slot, and native descriptor dimensions")
    fit_projections = collect_fit_projections(task_model, device_panel, model, task, fit_rows)
    temporal = getattr(model, "temporal", None)
    weights = person_class_weights(fit)
    fitted_axes, cutoffs = [], []
    for target, features in enumerate(FEATURES):
        fit_values = fit_measured[..., list(features)]
        fit_axis = physical_directions(fit_projections[target], fit_values, weights, seed=590 + target)
        fitted_axes.append(tuple(value.to(device_panel.device) for value in fit_axis))
        cutoffs.append(fit_distance_cutoffs(ledger, fit_rows, fit_values, fit_axis[1], temporal))
    y = torch.tensor(
        pd.Categorical(query.condition, categories=labels).codes.copy(), device=device_panel.device, dtype=torch.long,
    )
    if (y < 0).any():
        raise ValueError("non-native label in mechanism replay")
    coordination = getattr(model, "coordination", None)
    if coordination is None:
        coordination = getattr(task_model, "coordination", None)
    all_events = []
    for begin in range(0, len(query), BATCH):
        batch = slice(begin, begin + BATCH)
        rows, batch_y, metadata = query_rows[batch], y[batch], meta.iloc[batch]
        def forward():
            return device_panel.scores(model, task, rows)
        order = random_order(metadata.id, device_panel.device) if temporal is not None else None
        intact, projected = capture_projections(task_model, forward)
        torch.testing.assert_close(intact, forward(), atol=0, rtol=0)
        all_events.append(event_records(metadata, labels, "intact", "both", intact, batch_y))
        for target, modality in enumerate(MODALITIES):
            feature_scale, measured_scale, physical, orthogonal = fitted_axes[target]
            fact, null, effect_rms, control_factor = physical_changes(
                projected[target], feature_scale, physical, orthogonal,
            )
            values = query_measured[batch][..., list(FEATURES[target])].to(device_panel.device)
            distances = timing_distances(values, measured_scale)
            descriptor = measured_kwargs(
                distances["time_reversal"], cutoffs[target]["time_reversal"], projection_delta_rms=effect_rms.cpu().numpy(),
                orthogonal_reversal_scale=control_factor.cpu().numpy(),
            )
            for control, changed in (("reverse_physical", fact), ("reverse_orthogonal", null)):
                alternate = target_logits(task_model, intact, target, projected[target], changed)
                all_events.append(event_records(metadata, labels, control, modality, alternate, batch_y, **descriptor))
            if coordination is not None:
                for offset, timing in ((-1, "earlier"), (1, "later")):
                    alternate = substitute_companions(coordination, forward, target, offset=offset)
                    assert_other_head_intact(alternate, intact, target)
                    all_events.append(event_records(
                        metadata, labels, f"companion_{timing}", modality, alternate, batch_y,
                        **measured_kwargs(distances[timing], cutoffs[target][timing]),
                    ))
            if temporal is not None:
                neighbor_shift = neighbor_distances(values, measured_scale, temporal, order)
                for control in NEIGHBOR_CONTROLS:
                    alternate = substitute_neighbors(temporal, forward, target, control, order)
                    assert_other_head_intact(alternate, intact, target)
                    if temporal.architecture == "pointwise":
                        torch.testing.assert_close(alternate, intact, atol=0, rtol=0)
                    all_events.append(event_records(
                        metadata, labels, f"neighbors_{control}", modality, alternate, batch_y,
                        **measured_kwargs(neighbor_shift[control], cutoffs[target][control]),
                    ))
        paired = eligible[batch]
        if not paired.any():
            continue
        rows, batch_y, metadata = rows[paired], batch_y[paired], metadata.iloc[paired]
        donor = donor_rows[batch][paired]
        donor_local = pd.Index(query_rows).get_indexer(donor)
        paired_intact = intact[paired]
        paired_base = forward()
        # Trimming a CUDA batch can take a different numerical path. Event decisions must agree.
        torch.testing.assert_close(paired_intact, paired_base)
        if not torch.equal(paired_intact.argmax(-1), paired_base.argmax(-1)):
            raise ValueError("donor-support triage changed an intact classification")
        messages = None
        if task_model.cross:
            messages = capture_path_messages(task_model, lambda: device_panel.scores(model, task, rows, source_rows=donor))
        for target, modality in enumerate(MODALITIES):
            if coordination is not None:
                tokens = [
                    dictionary[device_panel.ids[donor, 2 * target + branch]]
                    for branch, dictionary in enumerate(device_panel.books[target])
                ]
                measured_scale = fitted_axes[target][1]
                values = query_measured[batch][paired][..., list(FEATURES[target])].to(device_panel.device)
                donors = query_measured[donor_local][..., list(FEATURES[target])].to(device_panel.device)
                descriptor = measured_kwargs(physical_distance(values, donors, measured_scale), cutoffs[target]["donor"])
                for branches, name in (((0,), "donor_into_S"), ((1,), "donor_into_O"),
                                       ((0, 1), "donor_into_both")):
                    alternate = substitute_companions(coordination, forward, target, donor_codes=tokens, branches=branches)
                    assert_other_head_intact(alternate, paired_base, target)
                    all_events.append(event_records(metadata, labels, name, modality, alternate, batch_y, **descriptor))
            if messages is not None:
                source = 1 - target
                selection = list(FEATURES[source])
                values = query_measured[batch][paired][..., selection].to(device_panel.device)
                donors = query_measured[donor_local][..., selection].to(device_panel.device)
                distance = physical_distance(values, donors, fitted_axes[source][1])
                descriptor = measured_kwargs(distance, cutoffs[source]["donor"])
                alternate = substitute_path_messages(task_model, forward, target, messages)
                assert_other_head_intact(alternate, paired_base, target)
                all_events.append(event_records(
                    metadata, labels, "donor_source_path", modality, alternate, batch_y, **descriptor,
                ))
        if paired_training:
            if messages is None:
                raise ValueError("pairing comparison requires the active cross-source paths")
            alternate = substitute_path_messages(task_model, forward, None, messages)
            direct = device_panel.scores(model, task, rows, source_rows=donor)
            torch.testing.assert_close(alternate, direct)
            all_events.append(event_records(metadata, labels, "donor_source_path", "both", alternate, batch_y))
    return pd.concat(all_events, ignore_index=True)


def replay_directory(run, parent, arm, seed, fold, epoch, tag=""):
    scope = "development" if fold is None else f"fold_{fold}"
    folder = run / "mechanisms" / "ma_wg" / parent / arm / f"seed_{seed}" / scope / f"epoch_{epoch}"
    return folder / tag if tag else folder


def verify_intact_events(events, predictions, epoch):
    """Check normal forwards against the retained epoch's held-person decisions and probabilities."""
    names = {"eeg": "EEG", "hb": "Hb", "fused": "fusion"}
    expected = predictions.loc[predictions.epoch.eq(epoch)].copy()
    expected["head"] = expected.output.map(names)
    actual = events.loc[events.control.eq("intact")]
    keys = ["id", "head"]
    replay = actual.merge(expected, on=keys, validate="one_to_one", suffixes=("", "_fit"))
    if len(replay) != len(expected) or len(replay) != len(actual):
        raise ValueError("mechanism replay support differs from the retained intact predictions")
    for field in ("condition", "prediction"):
        if not np.array_equal(replay[field], replay[f"{field}_fit"]):
            raise ValueError(f"mechanism replay changed the retained intact {field}")
    # Exported reference head probabilities are uncalibrated, exactly as in the intervention replay.
    probabilities = replay[["prob_0", "prob_1"]].max(axis=1)
    np.testing.assert_allclose(replay.confidence, probabilities, atol=2e-6, rtol=2e-5)


@torch.inference_mode()
def run(parent, arm, seed, fold, epoch, target_folder, device, *, local_tokenizer=None, tag=""):
    import train_four_stream_dynamics as trainer

    started = time.monotonic()
    model, panel, state, receipt = trainer.load_fit(
        parent, arm, seed, fold, device=device, epoch=epoch, local_tokenizer=local_tokenizer, tag=tag,
    )
    model.eval().requires_grad_(False)
    ledger = panel[0]
    data_panel = panel if local_tokenizer is None else trainer.decision.load_panel(parent, "candidate")
    pd.testing.assert_frame_equal(ledger, data_panel[0])
    fit, held = trainer.split(ledger, fold)
    labels = trainer.full.ordered.TASKS
    inputs = trainer.DevicePanel(panel, device)
    checkpoint_epoch = state["epoch"]
    fit_folder = trainer.fit_directory(parent, arm, seed, fold, tag=tag)
    scope = "development" if fold is None else f"fold_{fold}"
    folder = replay_directory(trainer.RUN, parent, arm, seed, fold, checkpoint_epoch, tag)
    source_splits = {split for points in (*fit.values(), *held.values()) for split in points.split.unique()}
    target_hashes = {split: file_sha256(target_folder / split / "summary.json") for split in sorted(source_splits)}
    identity = dict(
        parent=parent, arm=arm, seed=seed, fold=fold, scope=scope, epoch=checkpoint_epoch,
        checkpoint_sha256=receipt["files"][f"model_epoch_{checkpoint_epoch}.pt"], fit_identity=receipt["identity"],
        predictions_sha256=receipt["files"]["predictions.csv"], targets=target_hashes, script_sha256=file_sha256(__file__), ridge_penalty=RIDGE,
        descriptor_order=LABELS, affected_slots=list(range(INTERIOR.start, INTERIOR.stop)),
        slot_seconds=2, companion_offsets_slots=[-1, 1],
        companion_support="each residual reads center and two adjacent slots with edge replication",
        temporal_support="swap, flatten to center or independently shuffled neighbors; preserve every center and edge",
        temporal_shuffle_seed=NEIGHBOR_SEED,
        temporal_shuffle="SHA-256 over seed:event ID, retained nine slots only; break every original interior join",
        axes="site-specific fit-person/class equal and event-centered for EEG and Hb",
        norm_control="equal rank and exactly matched displacement RMS per event in standardized projection",
        donor="same person, task, record and condition; nonoverlap in both clocks",
    )
    with owner_lock(folder):
        summary = folder / "summary.json"
        files = ("events.csv.gz", "people.csv", "measured_people.csv", "support.csv")
        if summary.exists():
            previous = json.loads(summary.read_text())
            expected = json.loads(json.dumps(identity))
            if (previous["identity"] != expected or previous["status"] != "completed"
                    or previous["artifacts"] != {f: file_sha256(folder / f) for f in files}):
                raise ValueError(f"replay artifact identity differs: {folder}")
            return previous
        frames = []
        for task in held:
            frame = replay_task(
                trainer, model, data_panel, task, fit[task], held[task], target_folder, fold, inputs,
                paired_training=receipt["identity"]["design"]["pairing"] in {"paired_only", "mismatched"},
            )
            frames.append(frame)
            print(f"{task}, {scope}, {frame.id.nunique()} events replayed", flush=True)
        events = pd.concat(frames, ignore_index=True)
        verify_intact_events(events, pd.read_csv(fit_folder / "predictions.csv", dtype={"id": str}), checkpoint_epoch)
        baseline = events.loc[events["head"].eq("fusion") & events.control.eq("intact")]
        support = baseline.groupby(["dataset", "task", "subject"], as_index=False).agg(
            planned_events=("id", "nunique"), donor_events=("donor_supported", "sum"))
        people = summarize_people(events, labels, support)
        measured = summarize_measured(events, labels)
        for name, table in zip(files, (events, people, measured, support), strict=True):
            trainer.full.csv_atomic(table, folder / name)
        result = dict(status="completed", identity=identity, people=support.groupby("task").size().to_dict(),
                      events=baseline.groupby("task").id.nunique().to_dict(),
                      donors=baseline.groupby("task").donor_supported.sum().to_dict(),
                      elapsed_seconds=time.monotonic() - started,
                      peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device)
                      if torch.device(device).type == "cuda" else None,
                      artifacts={f: file_sha256(folder / f) for f in files})
        trainer.full.json_atomic(summary, result)
    return result


def verify_paired_exposure(matched, mismatched, matched_draws, mismatched_draws):
    """Audit the pair before interpreting fit and output differences."""
    fields = ("support", "fit_scales", "active_parameters", "epochs", "checkpoint_epochs")
    if any(matched[key] != mismatched[key] for key in fields):
        raise ValueError("pairing controls differ in training support, fit targets or budget")
    ignored = {"arm", "design", "source_head", "dirty_sources"}
    frozen = [{k: v for k, v in receipt["identity"].items() if k not in ignored}
              for receipt in (matched, mismatched)]
    designs = [dict(receipt["identity"]["design"]) for receipt in (matched, mismatched)]
    if (frozen[0] != frozen[1] or [d.pop("pairing") for d in designs] != ["paired_only", "mismatched"]
            or designs[0] != designs[1]):
        raise ValueError("paired-only and mismatched fits must have the same non-pairing identity")
    donor = "donor_draw_ids_sha256"
    pd.testing.assert_frame_equal(matched_draws.drop(columns=donor), mismatched_draws.drop(columns=donor))
    if (matched_draws[donor].notna().any()
            or not mismatched_draws[donor].str.fullmatch(r"[0-9a-f]{64}").fillna(False).all()
            or mismatched_draws[donor].eq(mismatched_draws.exact_draw_ids_sha256).any()):
        raise ValueError("mismatched run must use different matched donor IDs on every recorded draw stream")


def compare_pairing_events(matched_events, mismatched_events, labels):
    """Two training and two replay conditions on each person's same donor-supported events."""
    group = ["dataset", "task", "subject"]
    data, plans = {}, {}
    for name, events in (("paired", matched_events), ("wrong", mismatched_events)):
        plans[name] = (events.loc[events["head"].eq("fusion") & events.control.eq("intact")]
                       .set_index("id")[METADATA[1:] + ["donor_id", "donor_supported"]].sort_index())
        subset = events.loc[
            events["head"].eq("fusion") & events.donor_supported
            & events.control.isin(["intact", "donor_source_path"])
        ]
        data[name] = subset
    if not plans["paired"].equals(plans["wrong"]):
        raise ValueError("pairing interventions differ in held events, conditions or donor identities")
    planned = plans["paired"].groupby(group).size()
    keys = ["id", *METADATA[1:], "donor_id", "control", "target"]
    paired = data["paired"].merge(data["wrong"], on=keys, validate="one_to_one", suffixes=("_paired", "_wrong"))
    if paired.empty or len(paired) != len(data["paired"]) or len(paired) != len(data["wrong"]):
        raise ValueError("pairing interventions differ in held events, conditions or donor identities")
    rows = []
    scores = ["nll", "prediction", "truth_margin"]

    def effect(events, prefix, comparison, other_prefix, task_labels):
        anchor = events[["id", "condition", *[f"{s}_{prefix}" for s in scores]]]
        variant = comparison[["id", "condition", *[f"{s}_{other_prefix}" for s in scores]]]
        anchor = anchor.rename(columns={f"{s}_{prefix}": s for s in scores}).assign(head="fusion", control="intact")
        variant = variant.rename(columns={f"{s}_{other_prefix}": s for s in scores}).assign(head="fusion", control="test")
        result = pair_with_intact(pd.concat([anchor, variant], ignore_index=True))
        return summaries(result.loc[result.control.eq("test")], task_labels)

    for key, person in paired.groupby(group, sort=False):
        task_labels = labels[key[1]]
        base = person.loc[person.control.eq("intact")]
        fit_advantage = effect(base, "paired", base, "wrong", task_labels)
        for target in (*MODALITIES, "both"):
            variant = person.loc[person.control.eq("donor_source_path") & person.target.eq(target)]
            if len(base) != len(variant) or set(base.id) != set(variant.id):
                raise ValueError("every donor-supported event must contribute in all replay directions")
            right = effect(base, "paired", variant, "paired", task_labels)
            wrong = effect(base, "wrong", variant, "wrong", task_labels)
            report = dict(zip(group, key, strict=True), target=target, events=len(base),
                          planned_events=int(planned.loc[key]), all_classes=bool(right))
            if right:
                report.update({f"paired_{m}": v for m, v in right.items()})
                report.update({f"wrong_{m}": v for m, v in wrong.items()})
                report.update({f"interaction_{m}": v - wrong[m] for m, v in right.items()})
                report.update({f"intact_advantage_{m}": v for m, v in fit_advantage.items()})
            rows.append(report)
    included = paired.groupby(group).size().index
    for key, count in planned.loc[~planned.index.isin(included)].items():
        rows.extend(dict(zip(group, key, strict=True), target=target, events=0, planned_events=int(count),
                         all_classes=False) for target in (*MODALITIES, "both"))
    return pd.DataFrame(rows)


def summarize_pairing(people):
    endpoints = ["nll_increase", "ba_decrease", "macro_f1_decrease", "margin_decrease"]
    fields = [f"{arm}_{name}" for arm in ("paired", "wrong", "interaction", "intact_advantage") for name in endpoints]
    reports = []
    for (task, target), group in people.groupby(["task", "target"]):
        valid = group.loc[group.all_classes]
        if valid.empty:
            continue
        rng = np.random.default_rng(61202)
        samples = rng.integers(len(valid), size=(2000, len(valid)))
        report = dict(task=task, target=target, people=len(valid), excluded_people=len(group) - len(valid),
                      events=int(valid.events.sum()), planned_events=int(group.planned_events.sum()))
        for field in fields:
            values = valid[field].to_numpy()
            report[field] = float(values.mean())
            report[f"{field}_positive"] = int((values > 0).sum())
            report[f"{field}_low"], report[f"{field}_high"] = np.quantile(values[samples].mean(1), (0.025, 0.975))
        reports.append(report)
    return pd.DataFrame(reports)


def pool_pairing_seeds(people, seeds):
    """Average trained initializations within each held participant before bootstrapping."""
    keys = ["task", "dataset", "subject", "target", "fold"]
    support = ["events", "planned_events", "all_classes"]
    if people.duplicated([*keys, "seed"]).any():
        raise ValueError("one pairing record per person, direction and reader seed is required")
    indexed = [people.loc[people.seed.eq(seed)].set_index(keys).sort_index() for seed in seeds]
    for current in indexed[1:]:
        pd.testing.assert_frame_equal(indexed[0][support], current[support])
    metrics = [key for key in indexed[0] if key.startswith(("paired_", "wrong_", "interaction_", "intact_advantage_"))]
    averaged = pd.concat([part[metrics] for part in indexed]).groupby(level=keys, dropna=False).mean()
    return indexed[0][support].join(averaged).reset_index()


def compare_pairing(parent, arms, seeds, folds, epoch, tag):
    import train_four_stream_dynamics as trainer

    if not all(arm and arm.replace("_", "").replace("-", "").isalnum() for arm in (*arms, tag or "unmarked")):
        raise ValueError("invalid pairing artifact identifier")
    names = dict(zip(("paired", "wrong"), arms, strict=True))
    people, provenance = [], {}
    for seed in seeds:
        for fold in folds:
            cohorts, receipts, draws = {}, {}, {}
            for label, arm in names.items():
                fit = trainer.fit_directory(parent, arm, seed, fold, tag=tag)
                receipts[label] = trainer.get_receipt(fit)
                draws[label] = pd.read_csv(fit / "draws.csv", dtype=str)
                replay = replay_directory(trainer.RUN, parent, arm, seed, fold, epoch, tag)
                checked = json.loads((replay / "summary.json").read_text())
                source = replay / "events.csv.gz"
                expected = dict(parent=parent, arm=arm, seed=seed, fold=fold, epoch=epoch,
                                checkpoint_sha256=receipts[label]["files"][f"model_epoch_{epoch}.pt"])
                if (checked["status"] != "completed" or checked["artifacts"]["events.csv.gz"] != file_sha256(source)
                        or any(checked["identity"][key] != value for key, value in expected.items())):
                    raise ValueError("pairing replay and fit identity differ")
                cohorts[label] = pd.read_csv(source, dtype={"subject": str, "id": str, "donor_id": str})
                provenance[f"{label}_{seed}_{fold}"] = {
                    str(path.relative_to(trainer.RUN)): file_sha256(path) for path in (fit / "fit.json", replay / "summary.json")
                }
            verify_paired_exposure(receipts["paired"], receipts["wrong"], draws["paired"], draws["wrong"])
            part = compare_pairing_events(cohorts["paired"], cohorts["wrong"], trainer.full.ordered.TASKS)
            people.append(part.assign(fold=fold, seed=seed))
    people_by_seed = pd.concat(people, ignore_index=True)
    if people_by_seed.duplicated(["task", "dataset", "subject", "target", "seed"]).any():
        raise ValueError("pairing people repeat across held folds")
    people = pool_pairing_seeds(people_by_seed, seeds)
    key = "development" if folds == (None,) else "folds_" + "_".join(map(str, folds))
    seed_label = "seed_" if len(seeds) == 1 else "seeds_"
    seed_label += "_".join(map(str, seeds))
    folder = (trainer.RUN / "mechanisms" / "ma_wg" / "pairing" / parent / f"{arms[0]}_vs_{arms[1]}"
              / seed_label / key / f"epoch_{epoch}")
    if tag:
        folder = folder / tag
    with owner_lock(folder):
        summary = folder / "summary.json"
        if summary.exists():
            raise FileExistsError(f"pairing summary already exists: {summary}")
        by_seed = pd.concat([summarize_pairing(group).assign(seed=seed)
                             for seed, group in people_by_seed.groupby("seed")], ignore_index=True)
        outputs = {"people.csv": people, "by_task.csv": summarize_pairing(people),
                   "people_by_seed.csv": people_by_seed, "by_seed.csv": by_seed}
        for name, table in outputs.items():
            trainer.full.csv_atomic(table, folder / name)
        result = dict(status="completed", parent=parent, seeds=seeds, folds=folds, epoch=epoch, arms=names,
                      paired_ci="95% descriptive, 2000 participant draws, seed 61202", inputs=provenance,
                      pooling="average reader seeds within held participant before taking participant means",
                      signs="NLL worsens and BA/F1/margin decrease under donor replay; interaction subtracts wrong-training effect",
                      artifacts={f: file_sha256(folder / f) for f in outputs})
        trainer.full.json_atomic(summary, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="original")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm")
    mode.add_argument("--pairing-arms", nargs=2, metavar=("PAIRED_ONLY", "MISMATCHED"))
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--repeat-seed", action="append", type=int, default=[])
    parser.add_argument("--fold", type=int, choices=(0, 1, 2))
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--target-folder", type=Path)
    parser.add_argument("--development", action="store_true", help="compare frozen development pairing replays")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-tokenizer", type=Path)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.development and args.fold is not None:
        parser.error("choose development or held training")
    if args.pairing_arms:
        if args.epoch is None:
            parser.error("pairing requires an exact epoch")
        folds = (None,) if args.development else (args.fold,) if args.fold is not None else (0, 1, 2)
        seeds = tuple(sorted((args.seed, *args.repeat_seed)))
        if len(seeds) != len(set(seeds)):
            parser.error("pairing reader seeds must be distinct")
        compare_pairing(args.parent, args.pairing_arms, seeds, folds, args.epoch, args.tag)
    else:
        if args.repeat_seed:
            parser.error("--repeat-seed applies to a paired training comparison")
        if args.target_folder is None:
            parser.error("--target-folder is required for a checkpoint replay")
        run(args.parent, args.arm, args.seed, args.fold, args.epoch, args.target_folder, args.device,
            local_tokenizer=args.local_tokenizer, tag=args.tag)
