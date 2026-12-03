"""Train matched EEG tokenizer continuations with exact hard codes and v3 anchors."""

import argparse
import hashlib
import inspect
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml

import train_four_stream_eeg_hard_attributes as anchors
import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import _state_refinement_loss, owner_lock
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy, eeg_spectral_attributes
from src.utils.io import file_sha256, write_json


ROOT = fixed.ROOT
CONFIG = fixed.CONFIG.with_name("four_stream_joint_alpha_v1.yaml")
INDEPENDENT_CONFIG = CONFIG.with_name("four_stream_joint_alpha_independent_v1.yaml")
FIRST_RELEASE = "04f03d4adaf8a6cc0b8d631ec29a3506b4b84720"
ARMS = ("waveform", "alpha")
REFERENCE = "parent"
BRANCHES = ("S", "O")
COMPONENTS = ("sum", *BRANCHES)
FIT_TASK = "mental_arithmetic"
TASKS = (FIT_TASK, "wg")


def contract(path):
    cfg = yaml.safe_load(path.read_text())
    if cfg["schema"] == "four_stream_joint_alpha_independent_v1":
        expected_parent = dict(config=str(CONFIG.with_name("typed_span_expanded_replication_v3.yaml").relative_to(ROOT)),
                               aligned_seed=43, expanded_seed=17)
        if (set(cfg) != {"schema", "experiment_id", "basis", "output", "replication_parent"}
                or (ROOT / cfg["basis"]).resolve() != CONFIG.resolve()
                or cfg["replication_parent"] != expected_parent):
            raise ValueError("independent joint repetition requires the frozen D1 design and distinct aligned parent")
        basis = yaml.safe_load(CONFIG.read_text())
        cfg = dict(basis, **cfg)
        cfg["interpretation"] += " This repeat changes the independently initialized parent and reuses the same people."
    out = (ROOT / cfg["output"]).resolve()
    suite = ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v3"
    tr = cfg["training"]
    expected_shape = dict(sites=4, slots=15, seconds_per_slot=2, samples=[400, 40],
                          vocabularies=[8192, 8192, 1024, 1024])
    if (cfg["schema"] not in {"four_stream_joint_alpha_v1", "four_stream_joint_alpha_independent_v1"}
            or out.parent != suite
            or ("replication_parent" in cfg and out.name != "joint_alpha_independent_parent")
            or cfg["scope"] != fixed.CFG["scope"] or cfg["shape"] != expected_shape
            or cfg["parent_seed"] != fixed.CFG["parent_seed"] or cfg["fit_task"] != FIT_TASK
            or tuple(cfg["score_tasks"]) != TASKS or cfg["source"] != "physiology_so_supervision_v3"
            or tuple(tr["weights"]) != ARMS or tr["weights"]["waveform"] != 0
            or tr["weights"]["alpha"] <= 0 or tr["held_train_people"] < 2
            or min(tr[key] for key in ("steps", "crops_per_step", "checkpoint_interval", "lr",
                                       "held_crops_per_person", "score_events_per_batch")) <= 0
            or cfg["attribute"]["band_hz"] != [8, 13]
            or cfg["attribute"]["support"] != anchors.spectrum.PLAN["support"]):
        raise ValueError("changed fixed public joint-treatment contract")
    return cfg, out


def load_parent(cfg):
    if "replication_parent" not in cfg:
        return fixed.load_parent(cfg["parent_seed"]), fixed.panel_identity(), None
    choice = cfg["replication_parent"]
    source = ROOT / choice["config"]
    model, ids, events, identity = fixed.expanded.load_representation(source)
    if (identity["parent_seed"] != choice["expanded_seed"] or set(identity["aligned"]) != set(fixed.MODS)
            or any(v["seed"] != choice["aligned_seed"] for v in identity["aligned"].values())
            or identity["checkpoint_sha256"] == fixed.panel_identity()["checkpoint_sha256"]
            or events.split.isin(fixed.SPLITS).sum() != len(events)):
        raise ValueError("aligned EEG and Hb must both use the independently initialized parent")
    original = fixed.ledger()
    keys = ["id", "dataset", "subject", "split", "task", "record", "event", "eeg_start", "hb_start"]
    pd.testing.assert_frame_equal(events[keys].reset_index(drop=True), original[keys].reset_index(drop=True))
    cfg_parent, _ = fixed.expanded.replication_contract(source)
    folder = ROOT / cfg_parent["run"] / "fits" / f"joint_{choice['expanded_seed']}"
    gains = fixed.base.read(folder / "done.json")["gains"]
    if gains != fixed.base.read(fixed.PANEL_DIR / "panel.json")["gains"]:
        raise ValueError("independent parent does not share the frozen window coordinates")
    return model, identity, ids


def same_source_hash(observed, path, cfg):
    path = Path(path).resolve()
    if observed == file_sha256(path):
        return True
    if "replication_parent" in cfg:
        return False
    relative = path.relative_to(ROOT)
    result = subprocess.run(["git", "show", f"{FIRST_RELEASE}:{relative.as_posix()}"], cwd=ROOT,
                            capture_output=True, check=False)
    return result.returncode == 0 and observed == hashlib.sha256(result.stdout).hexdigest()


def configure_model(model):
    model.eval().requires_grad_(False)
    net = model.nets[0].requires_grad_(True)
    model.local[1].requires_grad_(True)
    return net, [p for p in model.parameters() if p.requires_grad]


def hard_forward(net, wave, *, update_dictionary=False, visible=None):
    """Read the exact pre-update integer entries with the inherited STE and EMA."""
    if visible is not None:
        if update_dictionary or visible.shape != wave.shape[:-1] or visible.dtype != torch.bool:
            raise ValueError("masked assignment is read-only and requires a Boolean patch mask")
        wave = torch.where(visible.unsqueeze(-1), wave, 0.)
    values = net.encode_continuous(wave)
    decoded, ids, codes, commitments = {}, {}, {}, []
    for branch in BRANCHES:
        q = net.branches[branch]["quantizer"]
        if q.training or not bool(q.initialized) or float(q.quantization_strength) != 1.:
            raise ValueError("start from a complete hard vocabulary in read-only mode")
        q.train(update_dictionary)
        try:
            old_book = q.codebook.detach().clone() if update_dictionary else q.codebook
            chosen = q(values[branch])
        finally:
            q.eval()
        z = F.normalize(values[branch], dim=-1) if q.normalize_latents else values[branch]
        ids[branch] = chosen.hard_ids
        code = F.embedding(chosen.hard_ids, old_book) + (z - z.detach())
        codes[branch] = code
        decoded[branch] = net._decode_component(branch, code)
        commitments.append(chosen.commitment_loss)
    return dict(decoded, sum=decoded["S"] + decoded["O"], ids=ids, codes=codes,
                commitment=torch.stack(commitments).mean())


def alpha_db(wave, scale, spec):
    """Two-second Hann-periodogram band energy in squared native EEG voltage."""
    power = eeg_residual_band_energy(wave, [spec["band_hz"]]).squeeze(-1) * scale[..., None].square()
    return 10 * power.clamp_min(spec["absolute_db_floor"]).log10()


def center_slots(alpha):
    return alpha - alpha.mean(-1, keepdim=True)


def flat_sites(indices):
    return (4 * np.asarray(indices)[:, None] + np.arange(4)).reshape(-1)


def load_fit(cfg):
    anchor_cfg, _ = anchors.config(anchors.CONFIG)
    panel, lineage = anchors.anchors(dict(anchor_cfg, tasks=[FIT_TASK]), "train")
    train = panel[FIT_TASK]
    person_rows = train["events"].groupby("subject", sort=True).indices
    tr = cfg["training"]
    seed = np.random.SeedSequence([tr["seed"], 0])
    rng = np.random.default_rng(seed)
    held_people = sorted(rng.choice(sorted(person_rows), size=tr["held_train_people"], replace=False).tolist())
    fit = np.flatnonzero(~train["events"].subject.isin(held_people).to_numpy())
    held_samples = [rng.choice(person_rows[p], size=min(len(person_rows[p]), tr["held_crops_per_person"]),
                               replace=False) for p in held_people]
    train_people = train["events"].iloc[fit]
    groups = anchors.person_groups(train_people)
    basis = dict(g0_plan=lineage, anchor_ledger=file_sha256(fixed.PARENT / f"{FIT_TASK}_anchors.csv"),
                 fitted_people=sorted(train_people.subject.unique()), held_people=held_people)
    return train, groups, fit, np.sort(np.concatenate(held_samples)), basis


def calibration(part, fit, spec):
    ix = flat_sites(fit)
    x, s, scale = part["wave"]["x"][ix], part["wave"]["s"][ix], part["scale"][ix]
    raw_alpha = alpha_db(x, scale, spec).reshape(-1, 4, 15)
    variation = center_slots(raw_alpha).square().mean((0, 2))
    if not bool(torch.isfinite(variation).all() and (variation > 1e-6).all()):
        raise ValueError("invalid training alpha variance")
    teacher = {k: anchors.mean_sd(eeg_spectral_attributes(v, scale)) for k, v in zip(BRANCHES, (s, x-s))}
    return dict(teacher=teacher, variation=variation)


def batch(part, indices):
    ix = flat_sites(indices)
    wave = {key: val[ix] for key, val in part["wave"].items()}
    wave.update(o=wave["x"] - wave["s"], mask=torch.ones_like(wave["x"], dtype=torch.bool))
    return wave, part["scale"][ix]


def objective(model, wave, scale, cal, spec, weight, *, update_dictionary, auxiliary=None):
    net = model.nets[0]
    hard = hard_forward(net, wave["x"], update_dictionary=update_dictionary)
    loss, terms = _state_refinement_loss(hard, wave, dict(sum_weight=.5, derivative_weight=.1))
    local = []
    for branch, head in (("S", net.spectral_head), ("O", model.local[1])):
        center, spread = cal["teacher"][branch]
        y = (eeg_spectral_attributes(wave[branch.lower()], scale) - center) / spread
        local.append(F.mse_loss(head(hard["codes"][branch]), y))
    branch_loss = torch.stack(local).mean()
    observed = alpha_db(wave["x"], scale, spec).reshape(-1, 4, 15)
    estimated = alpha_db(hard["sum"], scale, spec).reshape_as(observed)
    alpha = (center_slots(estimated - observed).square() / cal["variation"][None, :, None]).mean()
    waveform = loss + fixed.base.TR["local_weight"] * branch_loss
    terms = dict(terms, alpha_nmse=alpha, local_teacher=branch_loss, waveform=waveform)
    penalty = alpha
    if auxiliary is not None:
        penalty = auxiliary(hard, observed)
        terms["code_alpha_nmse"] = penalty
    total = waveform + weight * penalty
    return total, dict(terms, total=total)


def model_state(model):
    return dict(eeg=model.nets[0].state_dict(), local_o=model.local[1].state_dict())


def apply_state(model, state):
    model.nets[0].load_state_dict(state["eeg"])
    model.local[1].load_state_dict(state["local_o"])


def dictionary_counts(model):
    return [int(net.branches[branch]["quantizer"].update_count) for net in model.nets for branch in BRANCHES]


def signature(path, fit_source, threads, parent=None):
    code = (Path(__file__).resolve(), ROOT / "src/tokenizers/ema_vector_quantizer.py",
            ROOT / "src/tokenizers/dual_component_tokenizer.py")
    result = dict(config_sha256=file_sha256(path), files={str(p.relative_to(ROOT)): file_sha256(p) for p in code},
                  parent=fixed.panel_identity() if parent is None else parent, fit_source=fit_source,
                  torch=str(torch.__version__), numpy=np.__version__, torch_threads=threads)
    if parent is not None and parent.get("schema") == "independent_expanded_four_site_v1":
        result["design_basis_sha256"] = file_sha256(CONFIG)
    return result


def same_fit_identity(observed, expected, cfg):
    if observed == expected:
        return True
    script = str(Path(__file__).resolve().relative_to(ROOT))
    stated = observed.get("files", {}).get(script)
    if not same_source_hash(stated, __file__, cfg):
        return False
    observed = dict(observed, files=dict(observed["files"]))
    observed["files"][script] = expected["files"][script]
    return observed == expected


@torch.inference_mode()
def held_curve(model, part, held, cal, cfg, weight, step, auxiliary):
    people = part["events"].iloc[held].subject.to_numpy()
    entries = []
    for person in sorted(set(people)):
        before = dictionary_counts(model)
        wave, scale = batch(part, held[people == person])
        _, terms = objective(model, wave, scale, cal, cfg["attribute"], weight,
                             update_dictionary=False, auxiliary=auxiliary)
        if dictionary_counts(model) != before:
            raise AssertionError("held train curve updated a dictionary")
        entries.append(dict(split="held_train", step=step, subject=person, crops=int((people == person).sum()),
                            **{k: float(v) for k, v in terms.items()}))
    return entries


def fit(path, arm, threads, *, design=None, auxiliary_type=None, reference_draws=None):
    cfg, root = contract(path) if design is None else design
    tr = cfg["training"]
    weight = tr["weights"][arm] if auxiliary_type is None else cfg["code_auxiliary"]["weight"]
    folder = root / arm
    with owner_lock(folder):
        started, cpu_started = time.monotonic(), time.process_time()
        torch.set_num_threads(threads)
        model, parent, _ = load_parent(cfg)
        train, groups, fit_index, held, source = load_fit(cfg)
        identity = dict(signature(path, source, threads, parent=parent), arm=arm)
        draws_by_step = None
        if reference_draws is not None:
            identity["reference_draws_sha256"] = file_sha256(reference_draws)
            reference = pd.read_csv(reference_draws)
            draws_by_step = {step: group.drop(columns="step").reset_index(drop=True)
                             for step, group in reference.groupby("step")}
            if set(draws_by_step) != set(range(1, tr["steps"] + 1)):
                raise ValueError("reference draw steps are incomplete")
        if auxiliary_type is not None:
            auxiliary_path = Path(inspect.getfile(auxiliary_type)).resolve()
            identity["files"][str(auxiliary_path.relative_to(ROOT))] = file_sha256(auxiliary_path)
        cp = folder / "checkpoint.pt"
        terminal = folder / "done.json"
        if terminal.is_file():
            record = fixed.base.read(terminal)
            if (not same_fit_identity(record["identity"], identity, cfg)
                    or record["weights_sha256"] != file_sha256(folder / "weights.pt")):
                raise ValueError("completed fit identity changed")
            return
        net, parameters = configure_model(model)
        names = {name: p for name, p in model.named_parameters() if p.requires_grad}
        counts_before = dictionary_counts(model)
        cal = calibration(train, fit_index, cfg["attribute"])
        auxiliary = None
        if auxiliary_type is not None:
            auxiliary = auxiliary_type.prepare(model, train, fit_index, cal, cfg)
            parameters.extend(auxiliary.parameters())
        optim = torch.optim.AdamW(parameters, lr=tr["lr"], weight_decay=0.)
        step, rows, elapsed = 0, [], 0.
        if cp.is_file():
            state = torch.load(cp, map_location="cpu", weights_only=True)
            if state["identity"] != identity:
                raise ValueError("checkpoint identity changed")
            step, rows, elapsed = state["step"], state["rows"], state["elapsed_s"]
            apply_state(model, state["model"])
            if auxiliary is not None:
                auxiliary.load_state_dict(state["auxiliary"])
            optim.load_state_dict(state["optimizer"])
        else:
            rows.extend(held_curve(model, train, held, cal, cfg, weight, step, auxiliary))
        for i in range(step, tr["steps"]):
            rng = np.random.default_rng(np.random.SeedSequence([tr["seed"], i + 1]))
            indices = anchors.draw(rng, groups, tr["crops_per_step"])[::4] // 4
            if draws_by_step is not None:
                actual = train["events"].iloc[indices].reset_index(drop=True)
                pd.testing.assert_frame_equal(actual, draws_by_step[i+1], check_dtype=False)
            wave, scale = batch(train, indices)
            optim.zero_grad(set_to_none=True)
            loss, terms = objective(model, wave, scale, cal, cfg["attribute"], weight,
                                    update_dictionary=True, auxiliary=auxiliary)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(parameters, tr["gradient_clip"], error_if_nonfinite=True)
            optim.step()
            rows.append(dict(split="fit", step=i+1, crops=indices.tolist(), gradient=grad.item(),
                             **{k: float(v.detach()) for k, v in terms.items()}))
            if (i + 1) % tr["checkpoint_interval"] == 0 or i + 1 == tr["steps"]:
                counts = dictionary_counts(model)
                if counts != [c + i + 1 for c in counts_before[:2]] + counts_before[2:]:
                    raise ValueError("EMA updates differ from the number of complete training batches")
                rows.extend(held_curve(model, train, held, cal, cfg, weight, i+1, auxiliary))
                duration = elapsed + time.monotonic() - started
                state = dict(identity=identity, step=i+1, model=model_state(model),
                             optimizer=optim.state_dict(), rows=rows, elapsed_s=duration)
                if auxiliary is not None:
                    state["auxiliary"] = auxiliary.state_dict()
                fixed.checkpoint(cp, state)
                pd.DataFrame(rows).to_csv(folder / "learning_curve.csv", index=False)
                print(f"{arm} {i+1}/{tr['steps']} elapsed={duration:.1f}s alpha={float(terms['alpha_nmse']):.4f}",
                      flush=True)
        base_model, _, _ = load_parent(cfg)
        parent_parameters = dict(base_model.named_parameters())
        changed = [name for name, p in names.items() if not torch.equal(p, parent_parameters[name])]
        books = {b: bool(torch.any(net.branches[b]["quantizer"].codebook !=
                                    base_model.nets[0].branches[b]["quantizer"].codebook)) for b in BRANCHES}
        if (not all(books.values()) or not all(any(part in name for name in changed)
                  for part in (".input.", ".encoder.", ".to_latent.", ".decoder.", ".output."))):
            raise ValueError("continuation did not change the intended encoder, dictionary and decoder")
        fixed.checkpoint(folder / "weights.pt", model_state(model))
        draws = []
        for row in rows:
            if row["split"] == "fit":
                intended = train["events"].iloc[row["crops"]]
                draws.append(intended.assign(step=row["step"]))
        pd.concat(draws).to_csv(folder / "draws.csv.gz", index=False)
        write_json(terminal, dict(status="completed", identity=identity, steps=tr["steps"],
                                  weights_sha256=file_sha256(folder / "weights.pt"),
                                  seconds=elapsed+time.monotonic()-started,
                                  last_process_cpu_seconds=time.process_time()-cpu_started,
                                  last_process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  trainable_scalars=sum(p.numel() for p in parameters), changed_tensors=changed,
                                  eeg_codebooks_changed=books, dictionary_updates=dictionary_counts(model),
                                  fit_crops=len(fit_index), held_crops=len(held), quality_exclusions=train["excluded"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dry-run", "train"))
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--threads", default=8, type=int)
    args = parser.parse_args()
    cfg, folder = contract(args.config)
    if args.stage == "dry-run":
        print(f"{cfg['experiment_id']} | {cfg['fit_task']} | {','.join(ARMS)} | {folder.relative_to(ROOT)}")
    else:
        if args.arm is None or args.threads < 1:
            parser.error("training requires an arm and positive thread count")
        fit(args.config, args.arm, args.threads)


if __name__ == "__main__":
    main()
