"""Train matched hard-code EEG augmentation and transient allocation on fit-person anchors."""

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml

import score_four_stream_observation_perturbation as perturbation
import train_four_stream_local_dynamics as local
from run_dual_component_tokenizer import _state_refinement_loss, owner_lock
from src.data.dual_component_tokenizer import base_tokenizer_batch, base_tokenizer_training_data
from src.utils.io import file_sha256


ROOT, FIXED, joint, decision = local.ROOT, local.FIXED, local.joint, local.decision
CONFIG = local.CONFIG.with_name("four_stream_observation_allocation_v1.yaml")
OUT = perturbation.RUN / "observation_allocation"
SELECTION = OUT / "selection.json"
ORIGINAL_PRODUCER_COMMIT = "41ae8a19b260d0b06080baa01a18eb84b308fefa"
TASKS, SIZES = local.TASKS, local.SIZES
ARMS = ("augmentation", "allocate_o", "augmentation_output", "allocate_o_output")
PAIRS = (ARMS[:2], ARMS[2:])
SHAPES = ("transient", "alpha_like")
SCOPES = ("pre_vq", "pre_vq_terminal_output")
ANCHOR_CONFIG = joint.anchors.CONFIG
SOURCE_FILES = (
    Path(__file__), Path(local.__file__), Path(joint.anchors.__file__), Path(perturbation.__file__),
    *local.SOURCES[3:],
)


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    tr, injections = cfg["training"], cfg["injections"]
    checkpoints = tr["checkpoints"]
    if (cfg["schema"] != "four_stream_observation_allocation_v1" or ROOT / cfg["output"] != OUT
            or ROOT / cfg["basis"] != perturbation.CONFIG
            or cfg["scope"] != dict(splits=["train"], test="forbidden", protected="forbidden")
            or cfg["parent"] != "original" or tuple(cfg["tasks"]) != TASKS or cfg["folds"] != [0, 1, 2]
            or cfg["shape"] != dict(sites=4, slots=15, sample_rate_hz=200, eeg_samples=400, vocabularies=list(SIZES))
            or tuple(cfg["arms"]) != ARMS
            or any(tuple(cfg["arms"][arm]["scope"] for arm in pair) != (scope, scope)
                   or cfg["arms"][pair[0]]["transient_O_weight"] != 0.
                   or cfg["arms"][pair[1]]["transient_O_weight"] != .25
                   for pair, scope in zip(PAIRS, SCOPES, strict=True))
            or checkpoints != sorted(set(checkpoints))
            or not 0 < tr["pilot_steps"] < checkpoints[0] <= checkpoints[-1] == tr["steps"]
            or any(not np.isfinite(tr[key]) or tr[key] <= 0 for key in (
                "learning_rate", "gradient_clip", "drift_weight", "crops_per_task", "validation_crops_per_person"))
            or tr["quantizer_surrogate"]["top_k"] != 8 or tr["quantizer_surrogate"]["temperature"] <= 0
            or not 1 <= injections["slot"] <= 13
            or injections["fit_amplitudes_uV_rms"] != [6., 10.]
            or injections["held_amplitude_uV_rms"] != 8.
            or injections["fit_alpha"]["carrier_hz"] != [9., 11.]
            or not 0 < injections["fit_transient"]["gaussian_sd_s"] < injections["fit_transient"]["half_support_s"] < 1
            or not 0 < injections["fit_alpha"]["half_support_s"] < 1
            or any(cfg["attribute"][key] != perturbation.ALPHA[key]
                   for key in ("band_hz", "absolute_db_floor"))):
        raise ValueError("the registered train-only hard-code allocation contract changed")
    if any(not np.isfinite(value) or value <= 0 for value in (*tr["weights"].values(), *cfg["selection"].values())):
        raise ValueError("objective and selection constants must be finite and positive")
    return cfg


def output_folder(arm, fold, *, pilot=False):
    return OUT / ("pilot" if pilot else "fits") / "original" / f"fold_{fold}" / arm


def fitted_subjects(panel, fold):
    membership = local.split_people(panel[0], str(fold))
    for task, groups in membership.items():
        if not groups["fit"] or not groups["held"] or set(groups["fit"]) & set(groups["held"]):
            raise ValueError(f"fit and held cohorts must be distinct and complete for {task}")
    return membership


def scoped_training_anchors(tasks, subjects):
    """Admit each participant and site from metadata before mapping G0 teacher arrays."""
    if set(subjects) != set(tasks) or any(not subjects[task] for task in tasks):
        raise ValueError("a nonempty training-person roster is required for every requested task")
    settings, _ = joint.anchors.aligned.settings("eeg")
    manifest, scales, _, _ = base_tokenizer_training_data(
        settings, ROOT, recorded_root=joint.anchors.spectrum.PLAN["recorded_root"],
    )
    output = {}
    for task in tasks:
        allowed = set(subjects[task])
        dataset = FIXED.expanded.task_dataset(task)
        sites = FIXED.expanded.CFG["sites"][task][0]
        ledger = pd.read_csv(FIXED.PARENT / f"{task}_anchors.csv")
        ledger = ledger.loc[ledger.split.eq("train")]
        if not allowed.issubset(ledger.subject):
            raise ValueError(f"anchor roster is incomplete in {task}/train")
        rows = [row for row in manifest["rows"] if row["modality"] == "eeg"
                and row["dataset"] == dataset and row["split"] == "train" and row["subject"] in allowed]
        eligible = {(row["parent"], row["subject"]): i for i, row in enumerate(rows)}
        accepted, examples, excluded = [], [], []
        for row in ledger.loc[ledger.subject.isin(allowed)].itertuples():
            i = eligible.get((row.parent, row.subject))
            if i is None:
                raise ValueError("retained training anchor missing from its approved participant rows")
            source = rows[i]
            positions = [source["positions"].index(site) for site in sites]
            if not all(any(item["start_s"] == row.offset and set(positions) <= set(item["positions"])
                           for item in source["inputs"][role]) for role in ("score", "train")):
                excluded.append(dict(parent=row.parent, offset=row.offset, subject=row.subject,
                                     reason="current_g0_window_qc"))
                continue
            accepted.append(dict(dataset=dataset, task=task, split="train", subject=row.subject,
                                 parent=row.parent, offset=row.offset, record=source["record"]))
            examples.extend((i, row.offset, position) for position in positions)
        if not accepted:
            raise ValueError(f"missing qualified training anchors for {task}")
        ref = scales["positions"]["eeg"][dataset]
        scale = torch.tensor([ref[site]["scale"] for site in sites]).repeat(len(accepted))
        cache = OrderedDict()
        fields = {key: [] for key in ("x", "s", "vx", "vs", "vo", "dvx", "dvs", "dvo")}
        for start in range(0, len(examples), 64):
            part = examples[start:start + 64]
            batch = base_tokenizer_batch(rows, part, scales, array_cache=cache)
            if (any(batch[key].shape != (len(part), 15, 400) for key in ("x", "s", "o", "mask"))
                    or not batch["mask"].all() or not np.isfinite(batch["x"]).all()):
                raise ValueError("admitted anchor sample or valid teacher support changed")
            np.testing.assert_allclose(batch["x"] - batch["s"], batch["o"], atol=4e-6, rtol=4e-6)
            for key, chunks in fields.items():
                values = batch[key]
                if key.startswith("dv"):
                    values = values[:, 0, :1]
                elif key.startswith("v"):
                    values = values[:, :1, :1]
                chunks.append(torch.as_tensor(values.astype(np.float32)))
        output[task] = dict(events=pd.DataFrame(accepted), excluded=excluded, scale=scale,
                            wave={key: torch.cat(chunks) for key, chunks in fields.items()})
    return output, manifest["plan_identity"]


def isolated_anchors(membership, role):
    anchor_cfg, _ = joint.anchors.config(ANCHOR_CONFIG)
    subjects = {task: groups[role] for task, groups in membership.items()}
    return scoped_training_anchors(anchor_cfg["tasks"], subjects)


def trainable_parameters(model, scope):
    model.eval().requires_grad_(False)
    keys = list(local.KEYS)
    if scope == "pre_vq_terminal_output":
        for branch in joint.BRANCHES:
            body = model.nets[0].branches[branch]["output"]
            layer = body.synthesis[-1] if hasattr(body, "synthesis") else body
            if type(layer) not in (nn.Linear, nn.Conv1d):
                raise ValueError("expected a single last EEG waveform output map")
            prefix = f"nets.0.branches.{branch}.output"
            if hasattr(body, "synthesis"):
                prefix += f".synthesis.{len(body.synthesis) - 1}"
            keys.extend(f"{prefix}.{field}" for field, _ in layer.named_parameters(recurse=False))
    parameters = {name: param.requires_grad_(True) for name, param in model.named_parameters() if name in keys}
    if set(keys) != set(parameters):
        raise ValueError("the selected update must reach only existing pre-VQ or terminal EEG waveform maps")
    return parameters


def state_hashes(model, trainable):
    return {key: decision.a5.digest(value.detach().cpu().numpy()) for key, value in model.state_dict().items()
            if key not in trainable}


def hard_forward(net, wave, surrogate):
    """Forward exact nearest-code voltage, backward through a fixed top-eight soft embedding."""
    codes, ids, commitment = {}, {}, []
    decoded = {}
    for branch, latent in net.encode_continuous(wave).items():
        book = net.branches[branch]["quantizer"]
        if book.training or not bool(book.initialized) or float(book.quantization_strength) != 1.:
            raise ValueError("exact hard assignments require frozen initialized dictionaries")
        selected = book(latent)
        ids[branch] = selected.hard_ids
        z = book.get_embedding(selected.hard_ids)
        if torch.is_grad_enabled():
            edges, nearest = selected.logits.topk(surrogate["top_k"], dim=-1)
            neighborhood = book.get_embedding(nearest)
            mixed = ((edges / surrogate["temperature"]).softmax(-1).unsqueeze(-1) * neighborhood).sum(-2)
            z = z + (mixed - mixed.detach())
        codes[branch] = z
        decoded[branch] = net._decode_component(branch, z)
        commitment.append(selected.commitment_loss)
    return dict(decoded, sum=decoded["S"] + decoded["O"], ids=ids, codes=codes,
                commitment=torch.stack(commitment).mean())


def fit_templates(cfg):
    spec = cfg["injections"]
    t = (torch.arange(400, dtype=torch.float64) + .5) / 200. - 1.
    polarity = t / spec["fit_transient"]["gaussian_sd_s"]

    def envelope(support):
        return (.5 + .5 * torch.cos(torch.pi * t / support)).where(t.abs() < support, 0.)

    transient = polarity * (-.5 * polarity.square()).exp() * envelope(spec["fit_transient"]["half_support_s"])
    alpha = [torch.sin(2 * torch.pi * f * t) * envelope(spec["fit_alpha"]["half_support_s"])
             for f in spec["fit_alpha"]["carrier_hz"]]
    waves = torch.stack([transient, *alpha])
    return (waves / waves.square().mean(-1, keepdim=True).sqrt()).float()


def augment_settings(cfg, count, task_number, step):
    rng = np.random.default_rng(np.random.SeedSequence([cfg["training"]["seed"], task_number, step, 17]))
    return pd.DataFrame(dict(
        site=rng.integers(0, 4, count), polarity=rng.choice([-1, 1], count),
        amplitude_uV=rng.choice(cfg["injections"]["fit_amplitudes_uV_rms"], count),
        alpha_index=rng.integers(1, 3, count),
    ))


def intervention_waveforms(settings, templates, device):
    scale = torch.tensor(settings.amplitude_uV.to_numpy(), dtype=templates.dtype, device=device)
    sign = torch.tensor(settings.polarity.to_numpy(), dtype=templates.dtype, device=device)
    alpha_index = torch.tensor(settings.alpha_index.to_numpy(), device=device)
    return torch.stack((templates[0].expand(len(settings), -1), templates[alpha_index]), dim=1) * (
        scale * sign
    )[:, None, None]


def response_loss(before, after, wanted, scales, slot):
    mask = torch.arange(15, device=after["sum"].device).ne(slot)
    scale = scales[:, None, None, None]
    change = {key: (after[key].reshape(len(wanted), len(SHAPES), 15, 400) - before[key][:, None]) * scale
              for key in joint.COMPONENTS}
    target_energy = wanted.square().mean(-1)
    if (target_energy <= 0).any():
        raise ValueError("nonzero known paired added voltage is required")
    local_sum = change["sum"][:, :, slot]
    total_nmse = (local_sum - wanted).square().mean(-1) / target_energy
    offslot = change["sum"][:, :, mask].square().mean((-1, -2)) / target_energy
    o_nmse = (change["O"][:, 0, slot] - wanted[:, 0]).square().mean(-1) / target_energy[:, 0]
    return dict(sum_delta_nmse=total_nmse.mean(), offslot_nmse=offslot.mean(),
                transient_sum_nmse=total_nmse[:, 0].mean(), alpha_sum_nmse=total_nmse[:, 1].mean(),
                transient_o_nmse=o_nmse.mean())


def objective(net, anchors, scales, settings, templates, cfg, arm, verify=False):
    tr = cfg["training"]
    clean = hard_forward(net, anchors["x"], tr["quantizer_surrogate"])
    base_loss, base = _state_refinement_loss(clean, anchors, tr["waveform"])
    site = torch.tensor(settings.site.to_numpy(), device=scales.device)
    record = torch.arange(len(site), device=scales.device)
    selected = 4 * record + site
    slot = cfg["injections"]["slot"]
    true = intervention_waveforms(settings, templates, scales.device)
    volts = scales[record, site]
    paired = anchors["x"][selected, None].expand(-1, len(SHAPES), -1, -1).clone()
    paired[:, :, slot] += true / volts[:, None, None]
    changed = hard_forward(net, paired.flatten(0, 1), tr["quantizer_surrogate"])
    if verify:
        for hard in (clean, changed):
            for branch in joint.BRANCHES:
                book = net.branches[branch]["quantizer"]
                torch.testing.assert_close(hard["codes"][branch].detach(), book.get_embedding(hard["ids"][branch]),
                                           rtol=0, atol=0)
            local.verify_hard(net, hard)
        torch.testing.assert_close(
            (paired[:, :, slot] - anchors["x"][selected, slot, None, :]) * volts[:, None, None],
            true, rtol=2e-5, atol=5e-5,
        )
    before = {key: clean[key][selected] for key in joint.COMPONENTS}
    response = response_loss(before, changed, true, volts, slot)
    weights = tr["weights"]
    common = (base_loss + weights["total_delta"] * response["sum_delta_nmse"]
              + weights["offslot_delta"] * response["offslot_nmse"]
              + weights["perturbed_commitment"] * changed["commitment"])
    difference = cfg["arms"][arm]["transient_O_weight"] * response["transient_o_nmse"]
    return common + difference, dict(waveform=base_loss, perturbed_commitment=changed["commitment"], **base, **response)


@torch.inference_mode()
def held_curve(model, parts, moments, templates, cfg, arm, step, device):
    rows = []
    limit = cfg["training"]["validation_crops_per_person"]
    for task_number, task in enumerate(TASKS):
        part = parts[task]
        for person, indices in part["events"].groupby("subject", sort=True).indices.items():
            sample = indices[np.linspace(0, len(indices) - 1, min(limit, len(indices)), dtype=int)]
            wave, scale = local.batch(part, sample, moments[task], device)
            settings = augment_settings(cfg, len(sample), task_number, 0)
            _, terms = objective(model.nets[0], wave, scale, settings, templates, cfg, arm)
            rows.append(dict(scope="held_train", task=task, subject=person, step=step, crops=len(sample),
                             **{key: float(value) for key, value in terms.items()}))
    return rows


def source_hashes(paths):
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def fit(cfg, arm, fold, device, pilot=False):
    folder = output_folder(arm, fold, pilot=pilot)
    tr = cfg["training"]
    steps = tr["pilot_steps"] if pilot else tr["steps"]
    panel = decision.load_panel("original", "candidate")
    membership = fitted_subjects(panel, fold)
    signature = dict(schema=cfg["schema"], parent=panel[-1], arm=arm, fold=str(fold), splits=membership,
                     steps=steps, pilot=pilot, config_sha256=file_sha256(CONFIG), sources=source_hashes(SOURCE_FILES),
                     device=str(device), torch=str(torch.__version__))
    terminal, resume = folder / "done.json", folder / "resume.pt"
    with owner_lock(folder):
        if terminal.exists():
            receipt = local.read(terminal)
            if receipt["identity"] != signature or any(file_sha256(folder / name) != digest
                                                        for name, digest in receipt["files"].items()):
                raise ValueError("completed perturbation fit identity changed")
            return
        started = time.monotonic()
        model = local.parent_model("original", panel).to(device)
        trainable = trainable_parameters(model, cfg["arms"][arm]["scope"])
        initial = {key: param.detach().clone() for key, param in trainable.items()}
        frozen = state_hashes(model, trainable)
        optimizer = torch.optim.AdamW(trainable.values(), lr=tr["learning_rate"], weight_decay=0.)
        fitting, fit_plan = isolated_anchors(membership, "fit")
        moments = {task: local.calibration(part, np.arange(len(part["events"])), cfg["attribute"])
                   for task, part in fitting.items()}
        pools = {task: part["events"].groupby("subject", sort=True).indices for task, part in fitting.items()}
        held, held_plan = isolated_anchors(membership, "held")
        if fit_plan != held_plan:
            raise ValueError("fit and held anchor panels must share a source")
        templates = fit_templates(cfg).to(device)
        first, elapsed, rows, draws, gradient_audit = 0, 0., [], [], {}
        if resume.is_file():
            saved = torch.load(resume, map_location="cpu", weights_only=True)
            if saved["identity"] != signature or saved["plan"] != fit_plan:
                raise ValueError("resumed perturbation fit belongs to another experiment")
            model.load_state_dict(saved["weights"], strict=False)
            optimizer.load_state_dict(saved["optimizer"])
            first, elapsed, rows, draws, gradient_audit = (
                saved[k] for k in ("step", "elapsed", "curve", "draws", "gradient_audit")
            )
        elif not pilot:
            rows = held_curve(model, held, moments, templates, cfg, arm, 0, device)
        for step in range(first + 1, steps + 1):
            step_start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for t, task in enumerate(TASKS):
                part = fitting[task]
                indices = local.draw(pools[task], t, step, tr)
                wave, scale = local.batch(part, indices, moments[task], device)
                settings = augment_settings(cfg, len(indices), t, step)
                loss, terms = objective(model.nets[0], wave, scale, settings, templates, cfg, arm, verify=step == 1)
                losses.append(loss)
                rows.append(dict(scope="fit", task=task, step=step, crops=len(indices),
                                 **{key: float(value.detach()) for key, value in terms.items()}))
                sampled = part["events"].iloc[indices].reset_index(drop=True).join(settings).assign(step=step)
                draws.extend(sampled.to_dict("records"))
            drift = local.projection_drift(trainable, initial)
            loss = torch.stack(losses).mean() + tr["drift_weight"] * drift
            loss.backward()
            if step == 1:
                gradient_audit = {key: float(param.grad.norm()) for key, param in trainable.items()}
                if any(not np.isfinite(value) or value <= 0 for value in gradient_audit.values()):
                    raise ValueError("loss failed to route a finite update to the admitted EEG tensors")
            grad = torch.nn.utils.clip_grad_norm_(trainable.values(), tr["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            rows.append(dict(scope="optimizer", step=step, loss=float(loss.detach()), gradient=float(grad),
                             drift=float(drift.detach().sqrt()), step_seconds=time.monotonic() - step_start))
            if step in tr["checkpoints"] or step == steps:
                if not pilot:
                    rows.extend(held_curve(model, held, moments, templates, cfg, arm, step, device))
                weights = {key: value.detach().cpu() for key, value in trainable.items()}
                FIXED.checkpoint(folder / f"weights_step_{step}.pt", weights)
                FIXED.checkpoint(resume, dict(identity=signature, plan=fit_plan, step=step, curve=rows, draws=draws,
                                             weights=weights, optimizer=optimizer.state_dict(),
                                             elapsed=elapsed + time.monotonic() - started, gradient_audit=gradient_audit))
                decision.full.csv_atomic(pd.DataFrame(rows), folder / "curve.csv")
                print(f"{arm} fold={fold} {step}/{steps} loss={float(loss.detach()):.5f} "
                      f"elapsed={elapsed + time.monotonic() - started:.2f}s", flush=True)
        if state_hashes(model, trainable) != frozen or any(torch.equal(p, initial[k]) for k, p in trainable.items()):
            raise ValueError("fixed tensors changed or selected EEG tensors did not update")
        decision.full.csv_atomic(pd.DataFrame(draws), folder / "draws.csv")
        files = [folder / "draws.csv", folder / "curve.csv", *folder.glob("weights_step_*.pt")]
        decision.full.json_atomic(terminal, dict(
            status="completed", identity=signature, g0_plan=fit_plan,
            files={p.name: file_sha256(p) for p in files}, frozen_tensor_hashes=frozen,
            draws_sha256=file_sha256(folder / "draws.csv"),
            denominators={task: {k: v.tolist() for k, v in table.items()} for task, table in moments.items()},
            support={scope: {task: dict(crops=len(part["events"]), people=sorted(part["events"].subject.unique()),
                                        excluded=part["excluded"]) for task, part in parts.items()}
                     for scope, parts in (("fit", fitting), ("held", held))},
            trainable_scalars=sum(p.numel() for p in trainable.values()), trainable_names=list(trainable),
            gradient_audit=gradient_audit, gpu_peak_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" else None, thread_count=torch.get_num_threads(),
            invocation=os.environ.get("INVOCATION_ID"), elapsed_seconds=elapsed + time.monotonic() - started,
        ))


def choose_step(cfg):
    files, rows = {}, []
    for fold in cfg["folds"]:
        signature = {}
        for arm in ARMS:
            folder = output_folder(arm, fold)
            done = local.read(folder / "done.json")
            curve = folder / "curve.csv"
            if (done["status"] != "completed" or done["identity"]["config_sha256"] != file_sha256(CONFIG)
                    or done["identity"]["steps"] != cfg["training"]["steps"]
                    or done["files"]["curve.csv"] != file_sha256(curve)):
                raise ValueError("selection needs all exact completed held-training curves")
            signature[arm] = done["draws_sha256"]
            data = pd.read_csv(curve).loc[lambda x: x.scope.eq("held_train")].copy()
            rows.append(data.assign(arm=arm, fold=fold))
            files[f"{fold}/{arm}"] = file_sha256(folder / "done.json")
        if len(set(signature.values())) != 1:
            raise ValueError("paired arms did not receive the same anchor, site, waveform and dose")
    held = pd.concat(rows, ignore_index=True)
    keys = ["task", "subject", "step"]
    by_arm = {arm: held.loc[held.arm.eq(arm)].set_index(keys).sort_index() for arm in ARMS}
    reference = by_arm[ARMS[0]]
    if (reference.index.has_duplicates or any(not table.index.equals(reference.index)
            or not table.crops.equals(reference.crops) or not table.fold.equals(reference.fold)
            for table in by_arm.values())):
        raise ValueError("held perturbation selection requires matching participants, steps and anchors")
    metrics = ["x", "s", "o", "alpha_sum_nmse", "transient_o_nmse"]
    if any(not np.isfinite(table[metrics]).all().all() for table in by_arm.values()):
        raise ValueError("nonfinite held perturbation curve")
    baseline = reference[metrics].xs(0, level="step").groupby("task").mean()
    rule = cfg["selection"]
    outcomes = []
    for step in cfg["training"]["checkpoints"]:
        pairs = []
        for scope, (control_arm, candidate_arm) in zip(SCOPES, PAIRS, strict=True):
            controls, candidate = by_arm[control_arm], by_arm[candidate_arm]
            current = candidate[metrics].xs(step, level="step").groupby("task").mean()
            control = controls[metrics].xs(step, level="step").groupby("task").mean()
            relative = current[["x", "s", "o"]] / baseline[["x", "s", "o"]] - 1
            macro = current[["x", "s", "o"]].mean(1) / baseline[["x", "s", "o"]].mean(1) - 1
            score = control["transient_o_nmse"] - current["transient_o_nmse"]
            alpha_harm = current["alpha_sum_nmse"] - control["alpha_sum_nmse"]
            eligible = (macro.le(rule["max_normal_macro_nmse_increase"]).all()
                        and relative.le(rule["max_normal_component_nmse_increase"]).all().all()
                        and alpha_harm.le(rule["max_alpha_sum_delta_nmse_increase_vs_augmentation"]).all())
            by_person_gain = (controls["transient_o_nmse"].xs(step, level="step")
                              - candidate["transient_o_nmse"].xs(step, level="step"))
            pairs.append(dict(
                scope=scope, eligible=bool(eligible), allocation_gain=float(score.mean()),
                macro_increase_by_task=macro.to_dict(),
                component_increase={"_".join(key): value for key, value in relative.stack().items()},
                O_gain_by_task=score.to_dict(), alpha_harm=alpha_harm.to_dict(),
                positive_people_fraction=by_person_gain.gt(0.).groupby("task").mean().to_dict(),
            ))
        outcomes.append(dict(
            step=step, eligible=all(pair["eligible"] for pair in pairs), pairs=pairs,
            allocation_gain=float(np.mean([pair["allocation_gain"] for pair in pairs])),
            maximum_normal_harm=max(value for pair in pairs for value in pair["macro_increase_by_task"].values()),
        ))
    eligible = [x for x in outcomes if x["eligible"]]
    if eligible:
        best = max(x["allocation_gain"] for x in eligible)
        selected = next(x for x in eligible if x["allocation_gain"] >= best - rule["best_held_O_delta_nmse_equivalence"])
    else:
        selected = min(outcomes, key=lambda x: (x["maximum_normal_harm"], x["step"]))
    with owner_lock(OUT, "selection"):
        result = dict(status="completed", config_sha256=file_sha256(CONFIG), fits=files, step=selected["step"],
                      diagnostic_only=not bool(eligible), rule=rule, held_shape="fit shapes and amplitudes",
                      outcomes=outcomes)
        if SELECTION.exists():
            if local.read(SELECTION) != result:
                raise ValueError("dose was already frozen using another curve")
        else:
            decision.full.json_atomic(SELECTION, result)
        print(json.dumps(result, indent=2), flush=True)


def selected_delta(parent, folder):
    cfg = contract()
    done = local.read(folder / "done.json")
    selection = local.read(SELECTION)
    fold, arm = (done["identity"][key] for key in ("fold", "arm"))
    if (parent != "original" or done["status"] != "completed" or done["identity"]["pilot"]
            or not folder.resolve().is_relative_to((OUT / "fits").resolve())
            or fold not in ("0", "1", "2") or arm not in ARMS or folder.resolve() != output_folder(arm, fold).resolve()
            or selection["status"] != "completed"
            or selection["config_sha256"] != file_sha256(CONFIG)
            or done["identity"]["config_sha256"] != selection["config_sha256"]
            or selection["fits"][f"{fold}/{arm}"] != file_sha256(folder / "done.json")
            or selection["step"] not in cfg["training"]["checkpoints"]):
        raise ValueError("observation allocation must use exact completed held-training selection")
    weights = folder / f"weights_step_{selection['step']}.pt"
    identity = file_sha256(weights)
    if done["files"][weights.name] != identity:
        raise ValueError("selected allocation payload changed")
    return weights, dict(done, weights_sha256=identity, selected_step=selection["step"],
                         selection_sha256=file_sha256(SELECTION))


def load_adapted(parent, arm, fold, panel, folder):
    path, done = selected_delta(parent, folder)
    identity = done["identity"]
    if identity["parent"] != panel[-1] or identity["arm"] != arm or identity["fold"] != str(fold):
        raise ValueError("reader/codec panel identity changed")
    base = local.parent_model(parent, panel)
    model = local.parent_model(parent, panel)
    keys = trainable_parameters(model, contract()["arms"][arm]["scope"])
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if set(payload) != set(keys) or set(done["trainable_names"]) != set(keys):
        raise ValueError("the restored allocation fit updates unexpected model tensors")
    model.load_state_dict(payload, strict=False)
    if state_hashes(model, keys) != done["frozen_tensor_hashes"] or state_hashes(base, keys) != done["frozen_tensor_hashes"]:
        raise ValueError("fixed dictionary, Hb model or unsupported EEG parameter changed")
    return base, model.eval().requires_grad_(False), done


def synthetic(cfg, device):
    from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer

    torch.manual_seed(311)
    tr = cfg["training"]
    typ = torch.device(device)
    codecount = 8192 if typ.type == "cuda" else 32
    config = dict(input_dim=400, patches=15, width=128, latent_dim=128, heads=4,
                  encoder_layers=2, decoder_layers=2, channels=1, waveform_io=True,
                  local_width=32, sample_strides=[5, 5, 4], geometry_each_forward=False)
    base = GlobalLatentComponentTokenizer(config, codebook_size=codecount)
    for branch in base.branches.values():
        q = branch["quantizer"]
        q.initialized.fill_(True)
        q.codebook.normal_(std=.3)
    templates = fit_templates(cfg).to(device)
    torch.testing.assert_close(templates.square().mean(-1), torch.ones(3, device=device))
    held = perturbation.injection_templates(perturbation.contract())
    for true in held.values():
        if any(torch.allclose(true / 8., pattern.cpu()) for pattern in templates):
            raise ValueError("held pattern duplicates an optimization waveform")
    settings = augment_settings(cfg, tr["crops_per_task"], 0, 2)
    levels = intervention_waveforms(settings, templates, device).square().mean(-1).sqrt()
    torch.testing.assert_close(levels.cpu(), torch.from_numpy(settings.amplitude_uV.to_numpy()).float()[:, None].expand_as(levels.cpu()))
    eeg = (torch.randn(4 * len(settings), 15, 400, device=device) + .2).requires_grad_(False)
    scales = torch.tensor([[2., 3., 4., 5.]], device=device).expand(len(settings), -1)
    batch = dict(x=eeg, s=eeg * .6, o=eeg * .4, mask=torch.ones_like(eeg, dtype=torch.bool))
    for c in ("x", "s", "o"):
        batch["v" + c] = torch.ones((len(eeg), 1, 1), device=device)
        batch["dv" + c] = torch.ones((len(eeg), 1), device=device)
    outputs = []
    for control, treatment in PAIRS:
        net = GlobalLatentComponentTokenizer(config, codebook_size=codecount).to(device)
        net.load_state_dict(base.state_dict())
        model = nn.Module()
        model.nets = nn.ModuleList([net])
        trainable = trainable_parameters(model, cfg["arms"][treatment]["scope"])
        exact = state_hashes(model, trainable)
        optimizer = torch.optim.AdamW(trainable.values(), lr=tr["learning_rate"])
        start = time.monotonic()
        for step in range(tr["pilot_steps"]):
            optimizer.zero_grad(set_to_none=True)
            ref, terms = objective(net, batch, scales, settings, templates, cfg, control, verify=step == 0)
            alt, other = objective(net, batch, scales, settings, templates, cfg, treatment)
            torch.testing.assert_close(ref + .25 * terms["transient_o_nmse"], alt)
            for k in terms:
                torch.testing.assert_close(terms[k], other[k], rtol=0, atol=0)
            alt.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in trainable.values()):
                raise ValueError("gradient does not reach the intended small update group")
            optimizer.step()
        if exact != state_hashes(model, trainable):
            raise ValueError("the frozen subset changed in a synthetic comparison")
        outputs.append(dict(update_group=cfg["arms"][treatment]["scope"], trainable=sum(p.numel() for p in trainable.values()),
                            vocab=codecount, pairs_per_task=len(settings), steps=tr["pilot_steps"], duration=time.monotonic() - start))
    print(json.dumps(outputs, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "pilot", "fit", "select", "emit"))
    parser.add_argument("--fold", type=int, action="append", choices=(0, 1, 2))
    parser.add_argument("--arm", action="append", choices=ARMS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", default=2, type=int)
    args = parser.parse_args()
    cfg = contract()
    if args.threads <= 0:
        parser.error("positive thread count required")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    if args.stage == "synthetic":
        return synthetic(cfg, args.device)
    if args.stage == "select":
        return choose_step(cfg)
    if not args.arm or not args.fold:
        parser.error("run only declared arms and person folds")
    typ = torch.device(args.device)
    for fold in args.fold:
        for arm in args.arm:
            if args.stage == "emit":
                local.emit(cfg, "original", arm, str(fold), "train", typ,
                           folder=output_folder(arm, fold), loader=load_adapted)
            else:
                fit(cfg, arm, fold, typ, pilot=args.stage == "pilot")


if __name__ == "__main__":
    main()
