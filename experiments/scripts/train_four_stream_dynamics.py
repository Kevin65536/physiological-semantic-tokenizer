"""Train the fixed four-stream MA/WG reader with measured dynamic supervision."""

import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import yaml

import train_four_stream_decision as decision
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_decoded_hb import ARCHITECTURES as DECODED_HB_ARCHITECTURES
from src.foundation.four_stream_eeg_slots import ARCHITECTURES as EEG_SLOT_ARCHITECTURES
from src.utils.io import file_sha256


full, shared, ordered = decision.full, decision.shared, decision.ordered
ROOT = decision.ROOT
CONFIG = decision.CONFIG.with_name("four_stream_dynamics_v1.yaml")
RUN = decision.RUN.with_name("20261202_v5")
OUT = RUN / "reader"
TASKS = shared.TASKS
PUBLIC_SCOPE = dict(splits=["train", "validation"], test="forbidden", protected="forbidden")
LOCAL_ARCHITECTURES = ("local_so", "local_independent")
TEMPORAL_ARCHITECTURES = ("temporal", "pointwise", "temporal_shuffled")
PHYSICAL_ARCHITECTURES = ("physical", "physical_target_shuffled", "physical_phase_shuffled")


def resolve_design(raw):
    if set(raw) - {"width", "dynamic_weight", "dynamic_modalities", "architecture", "pairing"}:
        raise ValueError(f"unknown reader arm settings: {raw}")
    design = {"dynamic_weight": 0.0, "architecture": "fixed", "pairing": "matched", **raw}
    weight = design["dynamic_weight"]
    if (
        design["width"] not in (8, 32)
        or design["architecture"] not in ("fixed", *LOCAL_ARCHITECTURES, *TEMPORAL_ARCHITECTURES, *PHYSICAL_ARCHITECTURES,
                                           *DECODED_HB_ARCHITECTURES, *EEG_SLOT_ARCHITECTURES)
        or design.get("dynamic_modalities", "both") not in ("both", "focused", "swapped")
        or ("dynamic_modalities" in design and weight == 0)
        or design["pairing"] not in ("matched", "paired_only", "mismatched")
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight < 0
    ):
        raise ValueError(f"invalid reader arm: {design}")
    return design


def contract(phase_config=None):
    cfg = yaml.safe_load(CONFIG.read_text())
    if phase_config is not None:
        path = (ROOT / phase_config).resolve(strict=True)
        if path.parent != CONFIG.parent:
            raise ValueError("the phase configuration belongs with the four-stream protocols")
        extension = yaml.safe_load(path.read_text())
        expected_base = str(CONFIG.relative_to(ROOT))
        if extension["extends"] != expected_base or not extension["phase"]:
            raise ValueError("the phase config must extend the fixed reader protocol")
        arms = extension.get("arms")
        if "arms_from" in extension:
            arm_owner = (ROOT / extension["arms_from"]).resolve(strict=True)
            if arms is not None or arm_owner.parent != CONFIG.parent or arm_owner == path:
                raise ValueError("a repeat phase needs one separate owner for its arm definitions")
            owner = yaml.safe_load(arm_owner.read_text())
            if owner["extends"] != expected_base:
                raise ValueError("repeat arms must share the fixed reader protocol")
            arms = owner["arms"]
            cfg["phase_arm_owner"] = dict(path=str(arm_owner.relative_to(ROOT)), sha256=file_sha256(arm_owner))
        if not arms or set(arms) & set(cfg["arms"]):
            raise ValueError("the experiment phase needs separately registered arms")
        cfg["arms"].update(arms)
        cfg["phase_arms"] = tuple(arms)
        cfg["phase_training"] = extension.get("training", {})
    base, old = full.read_config(full.DEFAULT)
    training = cfg["training"]
    landmarks = training["landmarks"]
    if (
        ROOT / cfg["output"] != RUN
        or cfg["scope"] != PUBLIC_SCOPE
        or base["scope"] != PUBLIC_SCOPE
        or cfg["tasks"] != list(TASKS)
        or cfg["reader_seeds"] != base["reader_initializations"]
        or training["folds"] != list(range(base["training"]["person_folds"]))
        or len(landmarks) < 2
        or landmarks != sorted(set(landmarks))
        or landmarks[0] < 1
        or landmarks[-1] != training["epochs"]
    ):
        raise ValueError("reader protocol requires the registered public cohort and grouped epoch landmarks")
    for arm in cfg["arms"].values():
        resolve_design(arm)
    for name, width in (("baseline8", 8), ("baseline32", 32)):
        if resolve_design(cfg["arms"][name]) != resolve_design(dict(width=width)):
            raise ValueError(f"{name} changed the frozen-reader baseline contract")
    return cfg, base["training"], old


def arm_landmarks(cfg, arm):
    landmarks = cfg["training"]["landmarks"]
    if arm in cfg.get("phase_arms", ()):
        schedule = cfg["phase_training"]
        landmarks = schedule.get("landmarks", landmarks)
        if (not landmarks or landmarks != sorted(set(landmarks)) or landmarks[0] < 1
                or schedule.get("epochs", landmarks[-1]) not in landmarks):
            raise ValueError("invalid landmark schedule for the registered arm")
    return landmarks


def split(ledger, fold):
    if fold not in (None, 0, 1, 2):
        raise ValueError("fold must be one of 0, 1, 2 or complete")
    fit, held = shared.training_split(ledger, fold is not None, {"training": {"monitor_fold": fold}})
    if fold is None:
        held = {task: ledger.loc[ledger.split.eq("validation") & ledger.task.eq(task)] for task in TASKS}
    for group in (fit, held):
        for task, events in group.items():
            if events.empty or set(events.condition) != set(ordered.TASKS[task]):
                raise ValueError(f"empty or missing-class fold for {task}")
            if (events.groupby(full.PERSON).condition.nunique() != len(ordered.TASKS[task])).any():
                raise ValueError(f"incomplete participant class support for {task}")
    return fit, held


def make_model(old, design, seed):
    model = decision.make_model(old, {**design, "architecture": "fixed"}, seed)
    dim = model.tasks[TASKS[0]].reader.project[0].in_features
    model.coordination = None
    if design["architecture"] in LOCAL_ARCHITECTURES:
        from src.foundation.four_stream_dynamics import LocalSOResidual

        model.coordination = LocalSOResidual(dim, design["architecture"], seed=seed)
    model.temporal = None
    if design["architecture"] in TEMPORAL_ARCHITECTURES:
        from src.foundation.four_stream_temporal import OrderedTemporalResidual

        model.temporal = OrderedTemporalResidual(design["width"], design["architecture"], seed=seed)
    model.physical = model.hb_decoder = None
    if design["architecture"] in DECODED_HB_ARCHITECTURES:
        from src.foundation.four_stream_decoded_hb import DecodedHbPhaseReadout

        model.physical = DecodedHbPhaseReadout(dim, TASKS, design["architecture"])
    if design["architecture"] in PHYSICAL_ARCHITECTURES:
        from src.foundation.four_stream_physical_readout import PhysicalPhaseReadout

        model.physical = PhysicalPhaseReadout(dim, TASKS, design["architecture"])
    if design["architecture"] in EEG_SLOT_ARCHITECTURES:
        from src.foundation.four_stream_eeg_slots import EEGSlotReadout

        model.physical = EEGSlotReadout(dim, TASKS, design["architecture"])
    model.dynamic = None
    if design["dynamic_weight"] > 0:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 2171)
            model.dynamic = nn.ModuleList(nn.Linear(2 * design["width"], n) for n in (1, 2))
    return model


class DevicePanel(decision.DevicePanel):
    def scores(self, model, task, rows, source_rows=None, *, return_projections=False, apply_physical=True):
        use_physical = apply_physical and model.physical is not None
        if not return_projections and model.coordination is None and model.temporal is None and not use_physical:
            return super().scores(model, task, rows, source_rows)
        task_model = model.tasks[task]
        rows = torch.as_tensor(rows, device=self.device, dtype=torch.long)
        words = self.ids[rows]
        codes = ordered.vectors(self.books, words)
        extra = {}
        if source_rows is not None:
            source_rows = torch.as_tensor(source_rows, device=self.device, dtype=torch.long)
            extra.update(source_codes=ordered.vectors(self.books, self.ids[source_rows]),
                         source_xy=self.xy[source_rows])
        projected = []

        def capture(_module, args):
            projected.append(args[0].reshape(len(rows), 4, 15, -1))

        hooks = ([head.register_forward_pre_hook(capture) for head in task_model.ordered]
                 if return_projections else [])
        try:
            context = nullcontext()
            if model.temporal is not None:
                from src.foundation.four_stream_temporal import temporal_head_inputs

                context = temporal_head_inputs(task_model, model.temporal)
            with context:
                if model.coordination is None:
                    scores = task_model(codes, self.xy[rows], **extra)
                else:
                    from src.foundation.four_stream_dynamics import forward_task

                    scores = forward_task(task_model, codes, self.xy[rows], coordination=model.coordination, **extra)
        finally:
            for hook in hooks:
                hook.remove()
        if use_physical:
            decoder = {} if model.hb_decoder is None else {"hb_decoder": model.hb_decoder}
            scores = model.physical(task, codes, scores, words, **decoder)
        if return_projections:
            if len(projected) != 2:
                raise RuntimeError("expected the two actual decision head inputs")
            return scores, tuple(projected)
        return scores


def fit_directory(parent, arm, seed, fold, *, pilot=False, tag=""):
    parts = (parent, arm + (f"-{tag}" if tag else ""), f"seed_{seed}",
             "complete" if fold is None else f"fold_{fold}")
    return (OUT / "pilot" if pilot else OUT).joinpath(*parts)


def phase_bindings(cfg, phase_config):
    if phase_config is None:
        return {}
    path = (ROOT / phase_config).resolve(strict=True)
    proof = dict(phase_config=str(path.relative_to(ROOT)), phase_config_sha256=file_sha256(path))
    if "phase_arm_owner" in cfg:
        proof["phase_arm_owner"] = cfg["phase_arm_owner"]
    return proof


def deployment_proof(arm, parent, phase_config=None, local_tokenizer=None, v4_fit=None, assignment_arm=None):
    """Resolve prospective plan metadata without loading or scoring any panel."""
    cfg, _, _ = contract(phase_config)
    proof = phase_bindings(cfg, phase_config)
    proof["reader_sources"] = sources(resolve_design(cfg["arms"][arm]), parent, local_tokenizer, assignment_arm)
    if assignment_arm is not None:
        proof["assignment_arm"] = assignment_arm
    if v4_fit is not None:
        folder = (ROOT / v4_fit).resolve(strict=True)
        if not folder.is_relative_to(decision.OUT) or folder.name != "complete":
            raise ValueError("only the registered v4 complete fit can provide deployment weights")
        proof.update(v4_fit=str(folder.relative_to(ROOT)), v4_checkpoint_sha256=file_sha256(folder / "model.pt"))
    return proof


def frozen_development(parent, arm, seed, epoch, tag, local_tokenizer, proof):
    path = RUN / "final_freeze.json"
    plan = decision.a5.read(path)
    if (plan.get("base_config_sha256") != file_sha256(CONFIG)
            or plan.get("trainer_sha256") != file_sha256(__file__)):
        raise ValueError("the frozen development plan requires the exact base contract and reader implementation")
    key = dict(parent=parent, arm=arm, seed=seed, epoch=epoch)
    matches = [job for job in plan["jobs"] if all(job[name] == value for name, value in key.items())
               and job.get("tag", "") == tag]
    if len(matches) != 1:
        raise ValueError("development fit requires its exact parent, arm, seed, epoch and tag in the frozen plan")
    job = matches[0]
    if job.get("local_tokenizer") != (None if local_tokenizer is None else str(Path(local_tokenizer))):
        raise ValueError("the frozen development job uses a different tokenizer input")
    for field in ("phase_config", "phase_config_sha256", "phase_arm_owner", "reader_sources",
                  "v4_fit", "v4_checkpoint_sha256", "assignment_arm"):
        if job.get(field) != proof.get(field):
            raise ValueError(f"frozen development source differs for {field}")
    bindings = {}
    if "calibration" in job or "calibration_sha256" in job:
        name = job.get("calibration", "")
        if not isinstance(name, str) or not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError("invalid frozen held-training calibration name")
        calibration_path = RUN / "calibration" / f"{name}.json"
        digest = file_sha256(calibration_path)
        record = decision.a5.read(calibration_path)
        if (digest != job.get("calibration_sha256") or record["status"] != "completed"
                or record["scope"] != "held_training_person" or record.get("tag", "") != tag
                or any(record[field] != value for field, value in key.items())):
            raise ValueError("development calibration differs from its frozen fitting identity")
        bindings["calibration_sha256"] = digest
    if "nested_calibration" in job:
        nested = {}
        for item in job["nested_calibration"]:
            archive = (RUN / item["path"]).resolve(strict=True)
            if not archive.is_relative_to(RUN.resolve()) or file_sha256(archive) != item["sha256"]:
                raise ValueError("nested calibration artifact differs from its frozen receipt")
            nested[item["path"]] = item["sha256"]
        if len(nested) != len(job["nested_calibration"]):
            raise ValueError("a frozen nested calibration artifact is duplicated")
        bindings["nested_calibration"] = nested
    if not job.get("tokenizer_sha256"):
        raise ValueError("development requires the exact frozen tokenizer identity")
    bindings["development_plan_sha256"] = file_sha256(path)
    return job["tokenizer_sha256"], bindings

def setup(parent, arm, seed, fold, *, device, epoch, pilot, local_tokenizer, tag, phase_config=None,
          v4_fit=None, assignment_arm=None):
    cfg, training, old = contract(phase_config)
    if seed not in cfg["reader_seeds"] or fold not in (None, *cfg["training"]["folds"]):
        raise ValueError("seed or fold is outside the registered public design")
    if epoch not in arm_landmarks(cfg, arm) or (pilot and (fold is None or epoch != 1)):
        raise ValueError("invalid registered training landmark")
    if arm in cfg.get("phase_arms", ()):
        schedule = cfg["phase_training"]
        if fold is None:
            schedule = schedule.get("complete", schedule)
        cells = schedule.get("reader_seeds_by_parent")
        parent_seed_matches = (seed in cells.get(parent, ())) if cells is not None else (
            parent == schedule.get("parent", parent) and seed == schedule.get("seed", seed)
        )
        assignment_tags = schedule.get("assignment_tags")
        if (fold is not None and "folds" in schedule and fold not in schedule["folds"]
                or arm not in schedule.get("fit_arms", (arm,)) or tag != schedule.get("tag", tag)
                or (assignment_tags is not None and assignment_tags.get(assignment_arm) != tag)
                or (schedule.get("reuse_required", False) and v4_fit is None)
                or not parent_seed_matches or epoch != (1 if pilot else schedule.get("epochs", epoch))):
            raise ValueError("fit differs from its registered phase exposure")
    if assignment_arm is not None and (local_tokenizer is None or arm not in cfg.get("phase_arms", ())
                                       or "assignment_tags" not in cfg["phase_training"]):
        raise ValueError("an assignment arm requires its scoped phase and token release")
    design = resolve_design(cfg["arms"][arm])
    bindings = phase_bindings(cfg, phase_config)
    expected_tokenizer = None
    if fold is None:
        proof = deployment_proof(arm, parent, phase_config, local_tokenizer, v4_fit, assignment_arm)
        expected_tokenizer, final_binding = frozen_development(
            parent, arm, seed, epoch, tag, local_tokenizer, proof,
        )
        bindings.update(final_binding)
        bindings["sources"] = proof["reader_sources"]
    if parent == "independent":
        from four_stream_dynamics_panel import load_panel

        panel = load_panel(parent)
    else:
        panel = decision.load_panel(parent, "candidate")
    original_panel = panel
    if tag and not tag.replace("-", "").replace("_", "").isalnum():
        raise ValueError("fit tag must be alphanumeric with optional dash or underscore")
    if local_tokenizer is not None:
        if not tag:
            raise ValueError("a local tokenizer fit requires a distinct artifact tag")
        from train_four_stream_local_dynamics import load_local_panel

        panel = load_local_panel(parent, "candidate", panel, local_tokenizer,
                                 expected_fold="all" if fold is None else fold, assignment_arm=assignment_arm)
    if expected_tokenizer is not None and panel[-1]["tokenizer_sha256"] != expected_tokenizer:
        raise ValueError("actual tokenizer differs from the frozen development checkpoint")
    model = make_model(old, design, seed).to(device)
    if design["architecture"] in DECODED_HB_ARCHITECTURES:
        from score_four_stream_dynamics_targets import _decoder

        model.hb_decoder = _decoder(parent, original_panel, device)[1]
    folder = fit_directory(parent, arm, seed, fold, pilot=pilot, tag=tag)
    identity = dict(
        experiment_id=cfg["experiment_id"], panel=panel[-1], arm=arm, design=design,
        parent=parent, seed=seed, fold=fold, terminal_epoch=epoch, config_sha256=file_sha256(CONFIG),
        local_tokenizer=None if local_tokenizer is None else str(Path(local_tokenizer)),
        tag=tag, pilot=pilot, scope="development" if fold is None else "held_training_person",
    )
    identity.update(bindings)
    if assignment_arm is not None:
        identity["assignment_arm"] = assignment_arm
    return model, panel, original_panel, folder, identity, cfg, training


def sources(design, parent="original", local_tokenizer=None, assignment_arm=None):
    roots = [__file__, decision.__file__, shared.__file__, full.__file__, ordered.__file__,
             ROOT / "src/foundation/typed_span.py", ROOT / "src/foundation/ordered_four_stream.py"]
    if design["architecture"] in LOCAL_ARCHITECTURES:
        from src.foundation import four_stream_dynamics

        roots.append(four_stream_dynamics.__file__)
    if design["architecture"] in TEMPORAL_ARCHITECTURES:
        from src.foundation import four_stream_temporal

        roots.append(four_stream_temporal.__file__)
    if design["architecture"] in PHYSICAL_ARCHITECTURES:
        import fit_four_stream_physical_readout
        from src.foundation import four_stream_physical_readout

        roots.extend((fit_four_stream_physical_readout.__file__, four_stream_physical_readout.__file__))
    if design["architecture"] in DECODED_HB_ARCHITECTURES:
        import fit_four_stream_decoded_hb
        from src.foundation import four_stream_decoded_hb, four_stream_physical_readout

        roots.extend((fit_four_stream_decoded_hb.__file__, four_stream_decoded_hb.__file__,
                      four_stream_physical_readout.__file__))
    if design["architecture"] in EEG_SLOT_ARCHITECTURES:
        import score_four_stream_eeg_slots
        from src.foundation import four_stream_eeg_slots, four_stream_physical_readout

        roots.extend((score_four_stream_eeg_slots.__file__, four_stream_eeg_slots.__file__,
                      four_stream_physical_readout.__file__))
    if design["dynamic_weight"] > 0 or design["architecture"] in (*PHYSICAL_ARCHITECTURES, *DECODED_HB_ARCHITECTURES):
        import score_four_stream_dynamics_targets

        roots.append(score_four_stream_dynamics_targets.__file__)
    if local_tokenizer is not None:
        roots.append(ROOT / "experiments/scripts/train_four_stream_local_dynamics.py")
    if parent == "independent":
        roots.append(ROOT / "experiments/scripts/four_stream_dynamics_panel.py")
    if assignment_arm is not None:
        from train_four_stream_local_dynamics import assignment_loader

        load_grid, grid_sources = assignment_loader(parent, local_tokenizer)
        if load_grid is None:
            raise ValueError("assignment source is outside the registered exact grid roots")
        roots.extend(grid_sources)
    return {str(Path(path).relative_to(ROOT)): file_sha256(path) for path in roots}


def dynamic_target_panel(model, parent, original_panel, train, device):
    if model.dynamic is None:
        return None, None, None
    from score_four_stream_dynamics_targets import TARGETS, fit_scale, load_targets

    ledger = original_panel[0]
    fit_rows = np.sort(np.concatenate([events.index.to_numpy() for events in train.values()]))
    folder = TARGETS / parent
    artifact = load_targets(folder, original_panel, fit_rows)
    values = artifact["measured"]
    if values.shape != (len(fit_rows), 4, 15, 3) or not np.isfinite(values).all():
        raise ValueError("expected the three measured per-slot dynamic targets on full support")
    if not np.array_equal(artifact["events"], ledger.id.iloc[fit_rows].to_numpy(dtype=str)):
        raise ValueError("the measured dynamic targets have a different event order")
    # MAD/RMS units and trajectory support differ between the two datasets.
    scores = torch.full((len(ledger), 4, 15, 3), float("nan"), device=device)
    scales = {}
    for task in TASKS:
        events = train[task]
        indices = np.searchsorted(fit_rows, events.index)
        scale = fit_scale(values[indices], events).numpy()
        if scale.shape != (4, 3) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"invalid fit-training RMS for {task}")
        data = values[indices] / scale[None, :, None, :]
        scores[events.index.to_numpy()] = torch.as_tensor(data, device=device, dtype=scores.dtype)
        scales[task] = scale.tolist()
    identity = file_sha256(folder / "train" / "summary.json")
    return scores, scales, identity


def auxiliary_loss(heads, projected, target, task, mode):
    expected = (target[..., :1], target[..., 1:])
    if mode == "both":
        modalities = (0, 1)
    else:
        task_modality = {"mental_arithmetic": 1, "wg": 0}[task]
        modalities = (task_modality if mode == "focused" else 1 - task_modality,)
    return sum(F.mse_loss(heads[i](projected[i]), expected[i]) for i in modalities) / len(modalities)


def gradient_alignment(task_loss, auxiliary, modules):
    def grad_vector(loss, params):
        gradient = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                          for p, g in zip(params, gradient, strict=True)])

    report = {}
    for name, module in modules.items():
        params = list(module.parameters())
        task, aux = (grad_vector(loss, params) for loss in (task_loss, auxiliary))
        report[name] = dict(task_l2=task.norm().item(), auxiliary_l2=aux.norm().item(),
                            cosine=F.cosine_similarity(task, aux, dim=0).item())
    return report


def train_epoch(model, panel, optimizer, parameters, labels, draws, donors, goals, design, training,
                trace=False):
    model.train()
    if model.hb_decoder is not None:
        model.hb_decoder.eval()
    weight = design["dynamic_weight"]
    mode = design.get("dynamic_modalities", "both")
    count = len(next(iter(draws.values())))
    losses = {task: torch.zeros(2, device=panel.device) for task in TASKS}
    gradients = {}
    if any(len(rows) != count for rows in draws.values()):
        raise ValueError("equal supervised exposure per task is required")
    for start in range(0, count, training["batch"]):
        optimizer.zero_grad(set_to_none=True)
        for task, draw in draws.items():
            rows = draw[start:start + training["batch"]]
            values = panel.scores(model, task, rows, None if donors is None else donors[rows],
                                  return_projections=model.dynamic is not None)
            if model.dynamic is None:
                scores, aux = values, losses[task].new_zeros(())
            else:
                scores, projected = values
                aux = auxiliary_loss(model.dynamic, projected, goals[rows], task, mode)
            label_loss = full.task_loss(scores, labels[task][rows])
            if trace and start == 0 and model.dynamic is not None:
                arm = model.tasks[task]
                traced = {"projection": arm.project, "context": arm.reader.context, "paths": arm.reader.paths}
                if model.temporal is not None:
                    traced["temporal"] = model.temporal
                gradients[task] = gradient_alignment(label_loss, aux, traced)
            ((label_loss + weight * aux) / len(draws)).backward()
            losses[task] += torch.stack((label_loss.detach(), aux.detach())) * len(rows)
        torch.nn.utils.clip_grad_norm_(parameters, training["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
    return {task: dict(zip(("task", "dynamic"), (loss / count).tolist(), strict=True))
            for task, loss in losses.items()}, gradients


def optimizer_for(model, training):
    extra = {"coordination": model.coordination, "head.temporal": model.temporal,
             "head.dynamic": model.dynamic, "head.physical": model.physical}
    trainable = [p for p in model.parameters() if p.requires_grad]
    # The inherited owner verifies exact parameter coverage for its own task graph.
    task_module = nn.Module()
    task_module.tasks = model.tasks
    shared_groups, heads = shared.parameter_groups(task_module)
    groups = {**shared_groups, **{f"head.{task}": h for task, h in heads.items()},
              **{name: module for name, module in extra.items() if module is not None}}
    ids = [id(p) for group in groups.values() for p in group.parameters()]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in trainable}:
        raise ValueError("optimizer has to cover each active parameter exactly once")
    return decision.make_optimizer(groups, training), trainable


def collect_scores(model, panel, train, held, training, scope, epoch, donors):
    curves, predictions = [], []
    for task in TASKS:
        for name, points in (("fit_training_person", train[task]), (scope, held[task])):
            scores = decision.predict(model, panel, task, points.index.to_numpy(), training["batch"],
                                      donors if name == "fit_training_person" else None)
            curves.extend(decision.curve_rows(scores, points, task, epoch, name))
            if name == scope:
                predictions.extend(decision.prediction_rows(scores, points, task))
    return curves, pd.concat(predictions, ignore_index=True).assign(epoch=epoch)


def get_receipt(folder):
    receipt = decision.a5.read(folder / "fit.json")
    if receipt["status"] != "completed" or any(
        file_sha256(folder / filename) != digest for filename, digest in receipt["files"].items()
    ):
        raise ValueError(f"incomplete or changed fit evidence: {folder}")
    return receipt


def fit_side_readout(model, device_panel, original_panel, support, parent):
    """Fit the chosen fixed physiological map on the reader's own fitting rows."""
    if model.physical is None:
        return None
    if model.hb_decoder is not None:
        from fit_four_stream_decoded_hb import fit_decoded_hb_readout

        return fit_decoded_hb_readout(model.physical, model.hb_decoder, device_panel, original_panel, support, parent)
    if model.physical.architecture in EEG_SLOT_ARCHITECTURES:
        from score_four_stream_eeg_slots import fit_eeg_slot_readout

        return fit_eeg_slot_readout(model.physical, device_panel, original_panel, support, parent)
    from fit_four_stream_physical_readout import fit_physical_readout

    return fit_physical_readout(model.physical, device_panel, original_panel, support, parent)


def checkpoint_weights(model, identity, epoch):
    weights = dict(identity=identity, epoch=epoch, model=full.trainable_state(model))
    if model.physical is not None:
        weights["physical_buffers"] = dict(model.physical.named_buffers())
    return weights


def restore_weights(model, checkpoint):
    full.restore_trainable(model, checkpoint["model"])
    if model.physical is not None:
        buffers = dict(model.physical.named_buffers())
        saved = checkpoint["physical_buffers"]
        if buffers.keys() != saved.keys():
            raise ValueError("physical readout and checkpoint buffers differ")
        with torch.no_grad():
            for name, buffer in buffers.items():
                buffer.copy_(saved[name])


def retained_v4_fit(path, identity, panel, train, held, epoch, cfg):
    """Reuse the signed v4 model only where hashes, roster and all paired draws agree."""
    rules = cfg.get("phase_training", {}).get("reuse_v4", [])
    rules = [rules] if isinstance(rules, dict) else rules
    if identity["pilot"] or not any(all(identity[k] == v for k, v in rule.items()) for rule in rules):
        raise ValueError("this arm, parent, fold or seed is outside the retained v4 replay cells")
    width = identity["design"]["width"]
    legacy_arm = {8: "baseline", 32: "wide"}[width]
    if identity["design"] != resolve_design({"width": width}):
        raise ValueError("only the unchanged split-loss v4 reader has a reusable terminal fit")
    parent, seed, monitor = identity["parent"], identity["seed"], identity["fold"] is not None
    previous, _, _ = decision.contract()
    registered_folder = decision.fit_directory(parent, "candidate", legacy_arm, seed, monitor)
    if path != registered_folder or epoch != previous["training"]["epochs"]:
        raise ValueError("the supplied artifact is outside the exact v4 terminal fit")
    source_files = [decision.__file__, shared.__file__, full.__file__, ordered.__file__,
                    ROOT / "src/foundation/typed_span.py", ROOT / "src/foundation/ordered_four_stream.py"]
    if parent == "independent":
        source_files.append(ROOT / "experiments/scripts/four_stream_shared_independent_panel.py")
    expected = dict(
        parent=parent, role="candidate", arm=legacy_arm, seed=seed, scope=registered_folder.name,
        design=decision.resolve_arm(previous["arms"], legacy_arm), config_sha256=file_sha256(decision.CONFIG),
        panel=panel[-1], selection_sha256=None, initialization={"kind": "fresh"},
        sources={str(Path(source).relative_to(ROOT)): file_sha256(source) for source in source_files},
    )
    receipt = decision._checked_fit(path, expected, epoch)
    state = full.load_local_fit(path / "model.pt")
    if state["identity"] != expected or state["epoch"] != epoch:
        raise ValueError("legacy checkpoint and terminal receipt disagree")
    ledger = panel[0]
    for task, points in train.items():
        support = receipt["support"][task]
        if (support["fit_event_ids_sha256"] != decision.a5.digest(points.id.to_numpy(dtype=str))
                or support["fit"] != len(points) or support["held"] != (len(held[task]) if monitor else 0)):
            raise ValueError(f"legacy v4 participant roster changed for {task}")
    draws = pd.read_csv(path / "draws.csv")
    expected_draws = [
        dict(task=task, epoch=current, draws=len(rows),
             exact_draw_ids_sha256=decision.a5.digest(ledger.id.iloc[rows].to_numpy(dtype=str)))
        for current in range(1, epoch + 1)
        for task, rows in shared.draw_counts(train, seed, current).items()
    ]
    if draws[list(expected_draws[0])].to_dict("records") != expected_draws:
        raise ValueError("legacy source does not share all eight exact reader exposures")
    provenance = dict(folder=str(path.relative_to(ROOT)), config_sha256=expected["config_sha256"],
                      fit_sha256=file_sha256(path / "fit.json"), checkpoint_sha256=receipt["checkpoint_sha256"],
                      curves_sha256=receipt["curves_sha256"], draws_sha256=receipt["draws_sha256"],
                      fit_elapsed_seconds=receipt["elapsed_seconds"], fit_invocation=receipt["invocation"])
    old_predictions = None
    if not monitor:
        score_path = path / "scores.json"
        score = decision.a5.read(score_path)
        old_predictions = path / "predictions.csv.gz"
        if (score["status"] != "completed" or score["identity"] != expected
                or score["checkpoint_sha256"] != receipt["checkpoint_sha256"]
                or score["predictions_sha256"] != file_sha256(old_predictions)):
            raise ValueError("the historical development score is not bound to its exact reader")
        provenance.update(scores_sha256=file_sha256(score_path), predictions_sha256=score["predictions_sha256"])
    return state["model"], pd.read_csv(path / "curves.csv"), draws, old_predictions, provenance

def same_fit(signed, requested):
    provenance = {"source_head", "dirty_sources"}
    return {key: value for key, value in signed.items() if key not in provenance} == {
        key: value for key, value in requested.items() if key not in provenance
    }


def fit(parent, arm, seed, fold, *, device="cuda", epoch=None, pilot=False, local_tokenizer=None, tag="",
        phase_config=None, v4_fit=None, assignment_arm=None):
    started = time.monotonic()
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("measured reader fits require CUDA")
    if epoch is None:
        cfg = contract(phase_config)[0]
        epoch = cfg["training"]["epochs"]
        if arm in cfg.get("phase_arms", ()):
            epoch = cfg["phase_training"].get("epochs", epoch)
        if pilot:
            epoch = 1
    model, panel, original, folder, identity, cfg, training = setup(
        parent, arm, seed, fold, device=device, epoch=epoch, pilot=pilot, local_tokenizer=local_tokenizer, tag=tag,
        phase_config=phase_config, v4_fit=v4_fit, assignment_arm=assignment_arm,
    )
    design = identity["design"]
    ledger = panel[0]
    train, held = split(ledger, fold)
    support, donors = decision.fit_support(ledger, train, design["pairing"])
    scope = "development" if fold is None else "held_training_person"
    device_panel = DevicePanel(panel, device)
    torch.cuda.reset_peak_memory_stats(device)
    goals, scales, aux_identity = dynamic_target_panel(model, parent, original, support, device)
    source_proofs = sources(design, parent, local_tokenizer, assignment_arm)
    if "sources" in identity and identity["sources"] != source_proofs:
        raise ValueError("development reader source changed after its frozen-input check")
    identity.update(auxiliary_targets_sha256=aux_identity, sources=source_proofs)
    physical = fit_side_readout(model, device_panel, original, support, parent)
    if physical is not None:
        identity["physical_fit"] = physical
    identity["source_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    identity["dirty_sources"] = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *identity["sources"]], cwd=ROOT, text=True).splitlines()

    optimizer, parameters = optimizer_for(model, training)
    labels = {task: torch.as_tensor(pd.Categorical(ledger.condition, categories=ordered.TASKS[task]).codes.astype(np.int64),
                                    dtype=torch.long, device=device) for task in TASKS}
    checkpoints = [epoch] if fold is None else [n for n in arm_landmarks(cfg, arm) if n <= epoch]
    retained = None
    if v4_fit is not None:
        retained = retained_v4_fit(
            ROOT / v4_fit, identity, panel, support, held, epoch, cfg,
        )
        identity["reused_v4"] = retained[-1]
        checkpoints = [epoch]
    resume = folder / "resume.pt"
    digest = decision.a5.digest
    with owner_lock(folder):
        if (folder / "fit.json").exists():
            existing = get_receipt(folder)
            if not same_fit(existing["identity"], identity):
                raise ValueError("the existing fit has a different registered identity")
            return existing
        last, elapsed, curves, exposures, history = 0, 0.0, [], [], []
        if retained is not None:
            parameters_v4, old_curves, old_draws, old_predictions, _ = retained
            full.restore_trainable(model, parameters_v4)
            rows, predictions = collect_scores(model, device_panel, support, held, training, scope, epoch, donors)
            old_final = old_curves.loc[old_curves.epoch.eq(epoch)].reset_index(drop=True)
            current = pd.DataFrame(rows)
            if old_predictions is not None:
                types = {field: str for field in ("subject", "record", "id")}
                archived = pd.read_csv(old_predictions, dtype=types)
                pd.testing.assert_frame_equal(archived, predictions.drop(columns="epoch").astype(types),
                                              check_dtype=False, rtol=2e-5, atol=2e-6)
                extra = current.loc[current.scope.eq("development")]
                old_curves = pd.concat((old_curves, extra), ignore_index=True)
                current = current.loc[~current.scope.eq("development")].reset_index(drop=True)
            pd.testing.assert_frame_equal(old_final, current, rtol=1e-6, atol=3e-6)
            curves, exposures, last = old_curves.to_dict("records"), old_draws.to_dict("records"), epoch
            full.csv_atomic(predictions, folder / f"predictions_epoch_{epoch}.csv")
            ordered.fixed.checkpoint(folder / f"model_epoch_{epoch}.pt", checkpoint_weights(model, identity, epoch))
            print(f"{parent}/{arm}/{seed}/{folder.name} reused v4 epoch={epoch} with exact draw verification", flush=True)
        elif resume.exists():
            previous = full.load_local_fit(resume)
            if not same_fit(previous["identity"], identity) or not 1 <= previous["epoch"] <= epoch:
                raise ValueError("the previous fit cannot be resumed under this protocol")
            identity = previous["identity"]
            restore_weights(model, previous)
            optimizer.load_state_dict(previous["optimizer"])
            last, elapsed, curves, exposures, history = (
                previous[key] for key in ("epoch", "elapsed_seconds", "curves", "exposures", "history"))
        for current in range(last + 1, epoch + 1):
            torch.manual_seed(seed + current)
            draws = shared.draw_counts(support, seed, current)
            for task, rows in draws.items():
                exposures.append(dict(task=task, epoch=current, draws=len(rows),
                                      exact_draw_ids_sha256=digest(ledger.id.iloc[rows].to_numpy(dtype=str)),
                                      donor_draw_ids_sha256=None if donors is None else
                                      digest(ledger.id.iloc[donors[rows]].to_numpy(dtype=str))))
            loss, gradient = train_epoch(model, device_panel, optimizer, parameters, labels, draws, donors,
                                         goals, design, training, trace=current == 1)
            history.append(dict(epoch=current, loss=loss, gradient=gradient))
            weights = checkpoint_weights(model, identity, current)
            if current in checkpoints:
                rows, predictions = collect_scores(model, device_panel, support, held, training, scope,
                                                    current, donors)
                curves.extend(rows)
                full.csv_atomic(predictions, folder / f"predictions_epoch_{current}.csv")
                ordered.fixed.checkpoint(folder / f"model_epoch_{current}.pt", weights)
            ordered.fixed.checkpoint(resume, {
                **weights, "optimizer": optimizer.state_dict(), "curves": curves, "exposures": exposures,
                "history": history, "elapsed_seconds": elapsed + time.monotonic() - started,
            })
            print(f"{parent}/{arm}/{seed}/{folder.name} epoch={current}/{epoch} {loss}", flush=True)
        model.check_sharing()
        evidence = ["curves.csv", "draws.csv", "predictions.csv"]
        full.csv_atomic(pd.DataFrame(curves), folder / "curves.csv")
        full.csv_atomic(pd.DataFrame(exposures), folder / "draws.csv")
        full.csv_atomic(pd.concat([pd.read_csv(folder / f"predictions_epoch_{n}.csv") for n in checkpoints],
                                  ignore_index=True), folder / "predictions.csv")
        evidence += [f"model_epoch_{n}.pt" for n in checkpoints]
        receipt = dict(
            status="completed", identity=identity, epochs=epoch, checkpoint_epochs=checkpoints,
            loss_and_gradient=history, fit_scales=scales, active_parameters=sum(p.numel() for p in parameters),
            files={name: file_sha256(folder / name) for name in evidence},
            support={task: {
                "fit_people": support[task].groupby(full.PERSON).ngroups,
                "scored_people": held[task].groupby(full.PERSON).ngroups,
                "fit_events": len(support[task]), "scored_events": len(held[task]),
                "fit_event_sha256": digest(support[task].id.to_numpy(dtype=str)),
                "scored_event_sha256": digest(held[task].id.to_numpy(dtype=str)),
            } for task in TASKS},
            invocation=os.environ.get("INVOCATION_ID"), torch_version=str(torch.__version__),
            cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
            elapsed_seconds=elapsed + time.monotonic() - started,
        )
        full.json_atomic(folder / "fit.json", receipt)
        return receipt


def load_fit(parent, arm, seed, fold, *, device="cuda", epoch=None, local_tokenizer=None, tag="",
             assignment_arm=None):
    folder = fit_directory(parent, arm, seed, fold, tag=tag)
    receipt = get_receipt(folder)
    if local_tokenizer is None:
        local_tokenizer = receipt["identity"]["local_tokenizer"]
    if assignment_arm is None:
        assignment_arm = receipt["identity"].get("assignment_arm")
    epoch = receipt["epochs"] if epoch is None else epoch
    if epoch not in receipt["checkpoint_epochs"]:
        raise ValueError("requested epoch does not have a retained checkpoint")
    model, panel, _, _, current, _, _ = setup(parent, arm, seed, fold, device=device, epoch=receipt["epochs"],
        pilot=False, local_tokenizer=local_tokenizer, tag=tag, phase_config=receipt["identity"].get("phase_config"),
        v4_fit=receipt["identity"].get("reused_v4", {}).get("folder"), assignment_arm=assignment_arm)
    if any(receipt["identity"][k] != value for k, value in current.items()):
        raise ValueError("the fitted reader no longer matches the current tokenizer or architecture")
    state = full.load_local_fit(folder / f"model_epoch_{epoch}.pt")
    if state["epoch"] != epoch or state["identity"] != receipt["identity"]:
        raise ValueError("checkpoint disagrees with its receipt")
    restore_weights(model, state)
    return model.eval(), panel, state, receipt


def synthetic(phase_config=None):
    cfg, training, old = contract(phase_config)
    device = torch.device("cpu")
    torch.manual_seed(57)
    seed = cfg["reader_seeds"][0]
    rng = np.random.default_rng(57)
    baselines = {width: decision.make_model(old, resolve_design(cfg["arms"][f"baseline{width}"]), seed).eval()
                 for width in (8, 32)}
    entries, dim, events = 16, baselines[8].tasks[TASKS[0]].reader.project[0].in_features, 3
    panel = (None, rng.integers(entries, size=(events, 4, 4, 15), dtype=np.uint16),
             torch.randn(events, 2, 4, 2), [[torch.randn(entries, dim) for _ in range(2)] for _ in range(2)])
    class SyntheticHbDecoder(nn.Module):
        def decode_ids(self, streams):
            level = (streams["S"] - streams["O"]).float().unsqueeze(-1)
            time = torch.arange(20, dtype=level.dtype, device=level.device)
            return {"sum": torch.stack((level + time, -level + time / 2), dim=-1).flatten(-2)}

    data = DevicePanel(panel, device)
    for arm, raw in cfg["arms"].items():
        design = resolve_design(raw)
        model = make_model(old, design, seed).eval()
        if design["architecture"] in DECODED_HB_ARCHITECTURES:
            model.hb_decoder = SyntheticHbDecoder().eval()
        rows = np.arange(events)
        label = {task: torch.tensor([0, 1, 0]) for task in TASKS}
        draws = {task: rows for task in TASKS}
        for task in TASKS:
            logits, projections = data.scores(model, task, rows, return_projections=True)
            if logits.shape != (events, 2, 2) or any(x.shape != (events, 4, 15, 2 * design["width"])
                                                    for x in projections):
                raise ValueError("invalid output or post-projection shape")
            torch.testing.assert_close(data.scores(model, task, rows), logits, rtol=0, atol=0)
            reference = decision.DevicePanel(panel, device).scores(baselines[design["width"]], task, rows)
            torch.testing.assert_close(reference, logits, rtol=0, atol=0)
        optimizer, params = optimizer_for(model, training)
        values = torch.randn(events, 4, 15, 3)
        train_epoch(model, data, optimizer, params, label, draws, None, values, design, training, trace=True)
        print(f"{arm}: passed exact initialization/forward and one optimization step", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "pilot", "fit"))
    parser.add_argument("--parent", choices=("original", "independent"), default="original")
    parser.add_argument("--arm", action="append")
    parser.add_argument("--fold", action="append", choices=("0", "1", "2", "complete"))
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-tokenizer", type=Path)
    parser.add_argument("--assignment-arm", help="exact assignment release arm registered by the selected phase")
    parser.add_argument("--tag", default="")
    parser.add_argument("--phase-config", type=Path)
    parser.add_argument("--v4-fit", type=Path, help="verify and reuse a scoped v4 terminal monitor checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "synthetic":
        return synthetic(args.phase_config)
    if not args.arm or not args.fold:
        parser.error("provide at least one --arm and --fold")
    for fold in args.fold:
        for arm in args.arm:
            fit(args.parent, arm, args.seed, None if fold == "complete" else int(fold),
                device=args.device, epoch=args.epochs, pilot=args.stage == "pilot",
                local_tokenizer=args.local_tokenizer, tag=args.tag, phase_config=args.phase_config,
                v4_fit=args.v4_fit, assignment_arm=args.assignment_arm)


if __name__ == "__main__":
    main()
