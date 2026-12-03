"""Paired final-layer adaptation of fixed-vocabulary EEG to measured X-band retention."""

import argparse
from collections import OrderedDict
from types import SimpleNamespace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import retrain_single_vq_aligned as aligned
import run_single_vq_spectral_location as spectrum
import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import _state_refinement_loss, owner_lock
from src.analysis.dual_component_tokenizer import (
    base_training_metrics, eeg_residual_band_energy, eeg_spectral_attributes,
)
from src.data.dual_component_tokenizer import base_tokenizer_batch, base_tokenizer_training_data
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = fixed.ROOT
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_eeg_hard_attributes_v3.yaml"
TASKS = ("mental_arithmetic", "wg")
ANCHOR_COMPONENTS = ("sum", "S", "O")


def config(path):
    path = path.resolve()
    cfg = yaml.safe_load(path.read_text())
    suite = ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_iteration"
    out = (ROOT / cfg["output"]).resolve()
    if (cfg["scope"] != fixed.CFG["scope"] or cfg["parent_seed"] != 17
            or tuple(cfg["tasks"]) != TASKS
            or cfg["shape"] != dict(sites=4, patches=15, eeg_patch_samples=400,
                                    seconds_per_patch=2, eeg_codebook_sizes=[8192, 8192])
            or not out.is_relative_to(suite) or len(out.relative_to(suite).parts) != 2
            or out.relative_to(suite).parts[0] == "20261201_v1"
            or cfg["training"]["weights"].keys() != {"waveform", "hard_attributes"}
            or cfg["training"]["weights"]["waveform"] != 0
            or cfg["training"]["weights"]["hard_attributes"] <= 0
            or cfg["guardrails"]["support"] != spectrum.PLAN["support"]):
        raise ValueError("public fixed-vocabulary EEG traversal contract changed")
    return cfg, out


def tune_encoder(net):
    net.eval().requires_grad_(False)
    for branch in net.branches.values():
        branch["encoder"].layers[-1].requires_grad_(True)
        branch["to_latent"].requires_grad_(True)
    return [parameter for parameter in net.parameters() if parameter.requires_grad]


def hard_voltage(net, wave):
    """Use exact integer lookup in forward and an identity STE in backward."""
    latent = net.encode_continuous(wave)
    result, codes, ids, commitments = {}, {}, {}, []
    for branch, values in latent.items():
        book = net.branches[branch]["quantizer"]
        if book.training or not bool(book.initialized):
            raise ValueError("fixed initialized vocabulary required")
        assignment = book(values)
        ids[branch] = assignment.hard_ids
        hard = book.get_embedding(assignment.hard_ids) + (values - values.detach())
        codes[branch] = hard
        result[branch] = net._decode_component(branch, hard)
        commitments.append(assignment.commitment_loss)
    return dict(result, sum=result["S"] + result["O"], ids=ids, codes=codes, latent=latent,
                commitment=torch.stack(commitments).mean())


def x_spectrum(wave, scale, bands):
    """Log power in measured voltage units from the same four-position grid."""
    p = eeg_residual_band_energy(wave, bands) * scale[:, None, None].square()
    return 10 * p.clamp_min(1e-20).log10()


def mean_sd(values):
    z = values.flatten(0, -2)
    return z.mean(0), z.std(0, unbiased=False).clamp_min(1e-6)


def anchors(cfg, split):
    """Map the owning anchor ledger to its admissible prepared windows before opening arrays."""
    settings, _ = aligned.settings("eeg")
    manifest, scales, _, _ = base_tokenizer_training_data(
        settings, ROOT, recorded_root=spectrum.PLAN["recorded_root"],
    )
    rows = manifest["rows"]
    result = {}
    for task in cfg["tasks"]:
        ledger = pd.read_csv(fixed.PARENT / f"{task}_anchors.csv")
        dataset = fixed.expanded.task_dataset(task)
        sites = fixed.expanded.CFG["sites"][task][0]
        eligible = {(row["parent"], row["subject"]): i for i, row in enumerate(rows)
                    if row["modality"] == "eeg" and row["dataset"] == dataset and row["split"] == split}
        accepted, examples, excluded = [], [], []
        for row in ledger.loc[ledger.split.eq(split)].itertuples():
            i = eligible.get((row.parent, row.subject))
            if i is None:
                raise ValueError("retained anchor identity missing under its public split")
            source = rows[i]
            positions = [source["positions"].index(s) for s in sites]
            roles = ("score", "train") if split == "train" else ("score",)
            if not all(any(v["start_s"] == row.offset and set(positions) <= set(v["positions"])
                           for v in source["inputs"][role]) for role in roles):
                excluded.append(dict(parent=row.parent, offset=row.offset, subject=row.subject,
                                     reason="current_g0_window_qc"))
                continue
            accepted.append(dict(dataset=dataset, task=task, split=split, subject=row.subject,
                                 parent=row.parent, offset=row.offset, record=source["record"]))
            examples.extend((i, row.offset, j) for j in positions)
        if not accepted:
            raise ValueError(f"missing qualified anchor support for {task}/{split}")
        ref = scales["positions"]["eeg"][dataset]
        scale = torch.tensor([ref[site]["scale"] for site in sites]).repeat(len(accepted))
        cache = OrderedDict()
        fields = {k: [] for k in ("x", "s", "vx", "vs", "vo", "dvx", "dvs", "dvo")}
        for start in range(0, len(examples), 64):
            batch = base_tokenizer_batch(rows, examples[start:start+64], scales, array_cache=cache)
            if not batch["mask"].all() or not np.isfinite(batch["x"]).all():
                raise ValueError("retained matched anchor has invalid measurement/source")
            np.testing.assert_allclose(batch["x"] - batch["s"], batch["o"], atol=4e-6, rtol=4e-6)
            for key in fields:
                values = batch[key]
                if key.startswith("dv"):
                    values = values[:, 0, :1]
                elif key.startswith("v"):
                    values = values[:, :1, :1]
                fields[key].append(torch.as_tensor(values.astype(np.float32)))
        wave = {key: torch.cat(values) for key, values in fields.items()}
        result[task] = dict(events=pd.DataFrame(accepted), excluded=excluded, scale=scale, wave=wave)
    return result, manifest["plan_identity"]


def target_batch(part, indices, task, calibration, bands, device):
    wave = {key: value[indices].to(device) for key, value in part["wave"].items()}
    x, s = wave["x"], wave["s"]
    wave.update(o=x - s, mask=torch.ones_like(x, dtype=torch.bool))
    scale = part["scale"][indices].to(device)
    ss, oo, measured = [tuple(v.to(device) for v in calibration[task][key])
                        for key in ("S", "O", "measured")]
    wave["teacher_s"] = (eeg_spectral_attributes(s, scale) - ss[0]) / ss[1]
    wave["teacher_o"] = (eeg_spectral_attributes(wave["o"], scale) - oo[0]) / oo[1]
    wave["measured"] = (x_spectrum(x, scale, bands) - measured[0]) / measured[1]
    return wave


def batches(part, size):
    return [slice(lo, min(len(part["scale"]), lo + size)) for lo in range(0, len(part["scale"]), size)]


@torch.inference_mode()
def initialize_heads(model, panel, cfg, device):
    calibration = {}
    parent_calibration = aligned.objective()["calibration"]
    bands = cfg["attributes"]["bands_hz"]
    ridge = cfg["attributes"]["auxiliary_head_ridge"]
    for task, part in panel.items():
        scale = part["scale"]
        x, s = [part["wave"][k] for k in ("x", "s")]
        measured = x_spectrum(x, scale, bands)
        observed = mean_sd(measured)
        ref_s = parent_calibration[part["events"].dataset.iloc[0]]
        so = mean_sd(eeg_spectral_attributes(x - s, scale))
        y = ((measured - observed[0]) / observed[1]).flatten(0, 1).double()
        hard_rows = []
        for subset in batches(part, cfg["training"]["score_batch"]):
            net = model.nets[0]
            latent = net.encode_continuous(x[subset].to(device))
            codes = []
            for branch, value in latent.items():
                book = net.branches[branch]["quantizer"]
                ids = book(value).hard_ids
                codes.append(book.get_embedding(ids))
            hard_rows.append(torch.cat(codes, dim=-1).cpu())
        z = torch.cat(hard_rows).flatten(0, 1).double()
        z_mean, y_mean = z.mean(0), y.mean(0)
        z, y = z - z_mean, y - y_mean
        gram = z.T @ z / len(z)
        penalty = ridge * gram.diag().mean().clamp_min(1e-12)
        weights = torch.linalg.solve(gram + penalty * torch.eye(len(gram), dtype=z.dtype), z.T @ y / len(z))
        calibration[task] = dict(S=(torch.tensor(ref_s["mean"]), torch.tensor(ref_s["sd"])),
                                 O=so, measured=observed,
                                 head=(weights.float(), (y_mean - z_mean @ weights).float()))
    # The constants participate in later gradient computations as ordinary frozen tensors.
    return calibration


def objective(model, batch, head, aux_weight):
    net = model.nets[0]
    result = hard_voltage(net, batch["x"])
    reconstruction, terms = _state_refinement_loss(result, batch, dict(
        sum_weight=0.5, derivative_weight=0.1,
    ))
    branches = 0.5 * (
        (net.spectral_head(result["codes"]["S"]) - batch["teacher_s"]).square().mean()
        + (model.local[1](result["codes"]["O"]) - batch["teacher_o"]).square().mean()
    )
    h = torch.cat(tuple(result["codes"].values()), dim=-1)
    prediction = h @ head[0] + head[1]
    attributes = (prediction - batch["measured"]).square().mean()
    loss = reconstruction + fixed.base.TR["local_weight"] * branches + aux_weight * attributes
    return loss, dict(total=loss.item(), x=terms["x"].item(), s=terms["s"].item(),
                      o=terms["o"].item(), branch_attributes=branches.item(), attributes=attributes.item())


def person_groups(people):
    return [[rows.index.to_numpy() for _, rows in person.groupby("record")]
            for _, person in people.groupby("subject")]


def draw(rng, groups, crops):
    def choose(pool):
        return pool[rng.integers(len(pool))]
    starts = np.array([choose(choose(choose(groups))) for _ in range(crops)])
    return (4 * starts[:, None] + np.arange(4)).flatten()


def atomic_torch_save(path, state):
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    temp.replace(path)


def identity(cfg, config_path, anchor_id):
    files = {task: file_sha256(fixed.PARENT / f"{task}_anchors.csv") for task in cfg["tasks"]}
    return dict(contract=file_sha256(config_path), implementation=file_sha256(Path(__file__)),
                parent=fixed.panel_identity(), anchor_plan=anchor_id, anchor_ledgers=files)


def train(cfg, out, path, arm, device):
    settings = cfg["training"]
    torch.set_num_threads(settings["threads"])
    out = out / arm
    with owner_lock(out):
        started = time.monotonic()
        panel, anchor_id = anchors(cfg, "train")
        signature = dict(identity(cfg, path, anchor_id), arm=arm, device=device)
        if (out / "done.json").exists():
            done = json.loads((out / "done.json").read_text())
            if (done["identity"] != signature or done["weights_sha256"] != file_sha256(out / "weights.pt")):
                raise ValueError("completed adaptation identity changed")
            return
        model = fixed.load_parent(cfg["parent_seed"]).to(device)
        trainable = tune_encoder(model.nets[0])
        rng = np.random.default_rng(settings["seed"])
        optimizer = torch.optim.AdamW(trainable, lr=settings["encoder_lr"], weight_decay=0.0)
        checkpoint = out / "checkpoint.pt"
        progress = []
        step = 0
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if state["identity"] != signature:
                raise ValueError("adaptation checkpoint input identity changed")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            step, progress, calibration = [state[key] for key in ("steps", "progress", "calibration")]
            rng.bit_generator.state = state["rng"]
        else:
            # Snapshot even before the first update so an interruption preserves calibration.
            frozen = initialize_heads(model, panel, cfg, device)
            calibration = {task: {key: tuple(value.detach().clone() for value in pair)
                                  for key, pair in values.items()} for task, values in frozen.items()}
        parents = {task: person_groups(part["events"]) for task, part in panel.items()}
        for i in range(step, settings["steps"]):
            task = cfg["tasks"][i % len(cfg["tasks"])]
            indices = draw(rng, parents[task], settings["crops_per_batch"])
            batch = target_batch(panel[task], indices, task, calibration, cfg["attributes"]["bands_hz"], device)
            head = tuple(value.to(device) for value in calibration[task]["head"])
            optimizer.zero_grad(set_to_none=True)
            loss, row = objective(model, batch, head, settings["weights"][arm])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            progress.append(dict(step=i+1, task=task, ids=indices.tolist(), **row))
            if (i + 1) % settings["checkpoint_interval"] == 0 or i + 1 == settings["steps"]:
                atomic_torch_save(checkpoint, dict(identity=signature, model=model.state_dict(),
                    optimizer=optimizer.state_dict(), steps=i+1, progress=progress, calibration=calibration,
                    rng=rng.bit_generator.state))
                print(f"{arm} {i+1}/{settings['steps']} elapsed={time.monotonic()-started:.1f}s loss={row['total']:.5f}",
                      flush=True)
        atomic_torch_save(out / "weights.pt", model.state_dict())
        write_json(out / "done.json", dict(status="completed", identity=signature, steps=settings["steps"],
            weights_sha256=file_sha256(out / "weights.pt"), seconds=time.monotonic()-started,
            train_anchors={task: len(part["events"]) for task, part in panel.items()},
            exclusions={task: part["excluded"] for task, part in panel.items()}))


def synthetic():
    from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer

    torch.set_num_threads(1)
    torch.manual_seed(1229)
    net = GlobalLatentComponentTokenizer(dict(
        input_dim=400, patches=15, width=12, latent_dim=8, heads=2, encoder_layers=2,
        decoder_layers=1, channels=1, single_id_spectrum=True, geometry_each_forward=False,
    ), codebook_size=16)
    generator = torch.Generator().manual_seed(743)
    for branch in net.branches.values():
        q = branch["quantizer"]
        q.initialized.fill_(True)
        q.codebook.normal_(generator=generator)
    model = SimpleNamespace(nets=[net], local=[None, torch.nn.Linear(8, 4).requires_grad_(False)])
    trainable = tune_encoder(net)
    before = {key: value.clone() for key, value in net.state_dict().items()}
    time_s = torch.arange(400) / 200
    x = torch.randn(2, 15, 400, generator=generator) + torch.sin(2*torch.pi*10*time_s)
    s = x * 0.6
    bands = [[1, 4], [4, 8], [8, 13], [13, 30], [30, 45]]
    scale = torch.ones(len(x))
    batch = dict(x=x, s=s, o=x-s, mask=torch.ones_like(x, dtype=torch.bool),
                 measured=x_spectrum(x, scale, bands), teacher_s=eeg_spectral_attributes(s, scale),
                 teacher_o=eeg_spectral_attributes(x-s, scale))
    for component in "xso":
        batch["v" + component] = torch.ones(len(x), 1, 1)
        batch["dv" + component] = torch.ones(len(x), 1)
    prediction = hard_voltage(net, x)
    with torch.inference_mode():
        replay = net.decode_ids(prediction["ids"])
        inferred = net(x)
        for key in ANCHOR_COMPONENTS:
            torch.testing.assert_close(inferred[key], net.decode_ids(inferred["ids"])[key], rtol=0, atol=0)
            torch.testing.assert_close(prediction[key], replay[key], rtol=1e-5, atol=1e-6)
        for branch in "SO":
            actual = net.branches[branch]["quantizer"].get_embedding(prediction["ids"][branch])
            torch.testing.assert_close(prediction["codes"][branch], actual, rtol=0, atol=0)
    head = (torch.randn(16, 5, generator=generator), torch.zeros(5))
    gradients = []
    x_loss = []
    for weight in (0, 0.05):
        loss, trace = objective(model, batch, head, weight)
        x_loss.append(trace["x"])
        gradients.append(torch.autograd.grad(loss, trainable))
    assert x_loss[0] == x_loss[1]
    assert any(not torch.equal(a, b) for a, b in zip(*gradients, strict=True))
    optimizer = torch.optim.AdamW(trainable, lr=3e-5, weight_decay=0.0)
    for parameter, gradient in zip(trainable, gradients[1], strict=True):
        parameter.grad = gradient
    optimizer.step()
    trainable_names = {key for key, value in net.named_parameters() if value.requires_grad}
    after = net.state_dict()
    assert any(not torch.equal(after[key], before[key]) for key in trainable_names)
    assert all(torch.equal(after[key], before[key]) for key in before.keys() - trainable_names)
    print(json.dumps(dict(status="passed", integer_lookup_exact=True, evaluation_voltage_exact=True, frozen_weights_exact=True,
                          measured_alters_encoder_gradient=True, trainable_parameters=len(trainable_names),
                          x_nmse=x_loss[0])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("synthetic")
    p = commands.add_parser("train")
    p.add_argument("--arm", required=True, choices=("waveform", "hard_attributes"))
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    args = parser.parse_args()
    cfg, out = config(args.config)
    if args.command == "check":
        print(cfg["experiment_id"])
    elif args.command == "synthetic":
        synthetic()
    elif args.command == "train":
        train(cfg, out, args.config, args.arm, args.device)


if __name__ == "__main__":
    main()
