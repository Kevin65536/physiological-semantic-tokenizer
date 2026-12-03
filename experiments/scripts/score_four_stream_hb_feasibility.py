"""Replay equal-energy two-color Hb directions through the original hard tokenizer."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_observation_perturbation as perturbation
import train_four_stream_local_dynamics as local
from four_stream_dynamics_panel import load_panel
from run_dual_component_tokenizer import owner_lock
from src.analysis.dual_component_tokenizer import paired_subject_bootstrap
from src.data.four_stream_units import hb_native_scale
from src.foundation.typed_span import observed_view
from src.utils.io import file_sha256


ROOT, FIXED, decision = local.ROOT, local.FIXED, local.decision
CONFIG = local.CONFIG.with_name("four_stream_hb_feasibility_v2.yaml")
OUT = perturbation.RUN / "hb_feasibility_v2"
C5 = {parent: decision.a5.RUN / name / "train" for parent, name in
      (("original", "neighbor_hb_spatial"), ("independent", "neighbor_spatial_independent"))}
DIRECTIONS = dict(common=[1, 1], opposite=[1, -1], hbo_only=[1, 0], hbr_only=[0, 1])
DECOMPOSITIONS = ("learned", "fixed_opponent_common", "fixed_single_color")
COMPONENTS = ("S", "O", "sum")


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    source = perturbation.contract()
    expected = dict(sites=4, slots=15, samples_per_slot=20, colors=["HbO", "HbR"], sample_rate_hz=10)
    pulse = cfg["injections"]
    if (cfg["schema"] != "four_stream_hb_feasibility_v2" or ROOT / cfg["output"] != OUT
            or cfg["scope"] != source["scope"] or cfg["parents"] != ["original", "independent"]
            or tuple(cfg["tasks"]) != local.TASKS or cfg["shape"] != expected
            or cfg["roster"] != dict(trials_per_person_class=2, salt=7291, folds=3)
            or pulse["slots"] != [5, 9] or pulse["shapes"] != ["tapered_plateau", "raised_cosine"]
            or pulse["directions"] != DIRECTIONS
            or pulse["amplitudes_fit_pooled_color_sd"] != [.5, 1.]):
        raise ValueError("invalid retained train-only Hb feasibility protocol")
    return cfg


def templates(cfg):
    n = np.diff(cfg["injections"]["slots"]).item() * cfg["shape"]["samples_per_slot"]
    pos = (torch.arange(n, dtype=torch.float64) + .5) / n
    edge = torch.minimum(pos, 1 - pos)
    shapes = {"tapered_plateau": torch.sin(2 * torch.pi * edge.clamp_max(.25)).square(),
              "raised_cosine": torch.sin(torch.pi * pos).square()}
    return {shape: (value / value.square().mean().sqrt()).float() for shape, value in shapes.items()}


def support(ledger, cfg, pilot):
    plan = perturbation.roster(ledger, cfg["roster"], pilot=False)
    plan = plan.groupby(["task", "condition", "sign"], sort=True).head(1) if pilot else plan
    keys = ["task", "condition"] if pilot else ["task", "subject", "condition"]
    signs = plan.groupby(keys).sign.apply(list)
    if not signs.map(lambda v: sorted(v) == [-1, 1]).all():
        raise ValueError("matched Hb directions require mirrored signs within each scored group")
    return plan


def clean_observation(wave):
    mask = torch.zeros(wave.shape[:-1], dtype=torch.bool, device=wave.device)
    return observed_view(wave, mask, 1, torch.ones(4, device=wave.device, dtype=wave.dtype))


def retained_hb_inputs(ledger, plan, panel_identity):
    fixed_identity = panel_identity["reader_initialization_panel"]
    owner = FIXED.PANEL_DIR / "panel.json"
    source = FIXED.PANEL_DIR / "train.npz"
    receipt = local.read(owner)
    if receipt["status"] != "completed" or receipt["identity"] != fixed_identity:
        raise ValueError("train waveform archive differs from the original Hb panel")
    rows = ledger.loc[ledger.split.eq("train")]
    if not plan.index.isin(rows.index).all():
        raise ValueError("data scope must be resolved before waveform access")
    with np.load(source, allow_pickle=False) as part:
        np.testing.assert_array_equal(part["events"], rows.id.to_numpy(dtype=str))
        offsets = np.flatnonzero(rows.task.isin(local.TASKS))
        wave, scale = [torch.from_numpy(part[key][offsets]) for key in ("hb", "scale")]
    gains = receipt["gains"]
    if any(not np.isfinite(gains[task]) or gains[task] <= 0 for task in local.TASKS):
        raise ValueError("missing real retained Hb task gain")
    scale = scale[:, 1, :].clone()
    for task in local.TASKS:
        indices = np.flatnonzero(rows.task.iloc[offsets].eq(task))
        scale[indices] = hb_native_scale(scale[indices], gains[task])
    if (wave.shape != (len(offsets), 4, 15, 40) or scale.shape != (len(offsets), 4)
            or not wave.isfinite().all() or not scale.isfinite().all() or (scale <= 0).any()):
        raise ValueError("complete simultaneous two-color support and positive shared scale required")
    rows = rows.iloc[offsets]
    return rows, wave, scale, {"archive_sha256": file_sha256(source), "owner_sha256": file_sha256(owner),
                               "inverted_task_gains": {task: gains[task] for task in local.TASKS}}


def fit_scales(rows, wave, native_scale, plan):
    # The native paired-color variance uses the measured time-varying part of each window.
    native = wave.reshape(len(wave), 4, 300, 2).double() * native_scale[:, :, None, None]
    within = (native - native.mean(dim=2, keepdim=True)).square().mean((2, 3))
    cases = np.zeros((len(plan), 4), dtype=np.float32)
    observed = np.zeros(len(plan), dtype=bool)
    receipts = []
    for task in local.TASKS:
        task_rows = rows.loc[rows.task.eq(task)]
        for fold, (fit, held) in enumerate(decision.full.person_folds(task_rows, 3)):
            use = np.flatnonzero(plan.task.eq(task) & plan.fold.eq(fold))
            if not len(use):
                continue
            if not plan.index[use].isin(held.index).all() or set(plan.iloc[use].subject) & set(fit.subject):
                raise ValueError("injection scale cannot see held people")
            positions = rows.index.get_indexer(fit.index)
            values = torch.stack([within[positions[indices]].mean(0)
                                  for indices in fit.groupby("subject", sort=True).indices.values()])
            native_rms = values.mean(0).sqrt().numpy()
            if not np.isfinite(native_rms).all() or (native_rms <= 0).any():
                raise ValueError("invalid fitted physiological scale")
            cases[use] = native_rms
            observed[use] = True
            receipts.append(dict(task=task, fold=fold, roster_fit_events=len(positions),
                                 people=sorted(fit.subject.unique()), sd_per_native_site=native_rms.tolist(),
                                 unit="relative Hb" if task == "mental_arithmetic" else "µM"))
    if not observed.all():
        raise ValueError("all held interventions need a frozen fit-only native scale")
    return torch.from_numpy(cases), receipts


def change_input(wave, scales, selected_sites, sign, span, envelope, direction, amplitude):
    total = wave.clone().reshape(len(wave), 4, 300, 2)
    event = torch.arange(len(wave), device=wave.device)
    color = direction / direction.square().mean().sqrt()
    injected = amplitude[:, None, None] * sign[:, None, None] * envelope[None, :, None] * color[None, None, :]
    total[event, selected_sites, span] += injected / scales[event, selected_sites][:, None, None]
    return total.reshape_as(wave), injected


def decode(net, ids):
    result = net.decode_ids({key: ids[:, j].flatten(0, 1) for j, key in enumerate(COMPONENTS[:2])})
    torch.testing.assert_close(result["sum"], result["S"] + result["O"], rtol=0, atol=0)
    return {key: wave.reshape(len(ids), 4, 300, 2) for key, wave in result.items()}


def response(change, injected, site, span, fit_scale):
    chosen = torch.arange(len(change), device=change.device)
    local_change = change[chosen, site]
    local = local_change[:, span]
    dot = (local * injected).sum((1, 2))
    energy = injected.square().sum((1, 2))
    norm = (energy * local.square().sum((1, 2))).sqrt()
    opposite_color = torch.stack((-injected[..., 1], injected[..., 0]), dim=-1)
    outside = torch.cat((local_change[:, :span.start], local_change[:, span.stop:]), dim=1)
    other = torch.arange(4, device=site.device).ne(site[:, None])
    rms = lambda values: values.flatten(1).square().mean(1).sqrt()
    return {
        "signed_gain": dot / energy,
        "waveform_mse_gain": 1 - (local - injected).square().sum((1, 2)) / energy,
        "shape_cosine": (dot / norm.clamp_min(1e-12)).masked_fill(norm <= 1e-12, float("nan")),
        "shape_cosine_defined": norm > 1e-12,
        "local_rms_ratio": rms(local) / rms(injected),
        "wrong_direction_gain": (local * opposite_color).sum((1, 2)) / energy,
        "offslot_rms_native": rms(outside),
        "offslot_rms_fit_sd": rms(outside) / fit_scale[chosen, site],
        "reference_rms_native": rms(local_change[:, :50]),
        "other_site_rms_native": rms(change[other].reshape(len(chosen), -1)),
    }


def algebraic_split(total, basis):
    if basis == "fixed_opponent_common":
        source = total - total.mean(-1, keepdim=True)
    elif basis == "fixed_single_color":
        source = total * total.new_tensor([1, 0])
    else:
        raise ValueError("unknown fixed basis")
    residual = total - source
    torch.testing.assert_close(source + residual, total)
    return {"S": source, "O": residual, "sum": total}


def add_fields(fields):
    return {name: value.cpu().numpy() for name, value in fields.items()}


@torch.inference_mode()
def run_batch(net, wave, scales, fit_scale, plan, exact, cfg):
    device = wave.device
    start, stop = cfg["injections"]["slots"]
    span = slice(start * 20, stop * 20)
    site = torch.as_tensor(plan.site.to_numpy(copy=True), device=device)
    sign = torch.as_tensor(plan.sign.to_numpy(copy=True), device=device)
    event = torch.arange(len(wave), device=device)
    baseline = perturbation.encode(net, wave, 1)
    sham = perturbation.encode(net, wave.clone(), 1)
    if not torch.equal(baseline, sham):
        raise ValueError("sham changed hard Hb assignments")
    normal = decode(net, baseline)
    for component, replayed in decode(net, sham).items():
        torch.testing.assert_close(normal[component], replayed, rtol=0, atol=0)
    original_native = clean_observation(wave).reshape(len(wave), 4, 300, 2) * scales[..., None, None]
    normal_native = normal["sum"] * scales[..., None, None]
    errors = normal_native - original_native
    normal_fields = add_fields(dict(
        hbo_rmse_native=errors[..., 0].square().mean((1, 2)).sqrt(),
        hbr_rmse_native=errors[..., 1].square().mean((1, 2)).sqrt(),
        hbo_nrmse=(errors[..., 0] / fit_scale[..., None]).square().mean((1, 2)).sqrt(),
        hbr_nrmse=(errors[..., 1] / fit_scale[..., None]).square().mean((1, 2)).sqrt(),
        hb_s_retained_agreement=baseline[:, 0].eq(exact[:, 0]).float().mean((1, 2)),
        hb_o_retained_agreement=baseline[:, 1].eq(exact[:, 1]).float().mean((1, 2)),
    ))
    records = []
    left = plan[["id", "task", "dataset", "subject", "condition", "fold", "site", "sign"]].reset_index(drop=True)
    for shape, template in templates(cfg).items():
        template = template.to(device)
        for dose in cfg["injections"]["amplitudes_fit_pooled_color_sd"]:
            for direction, vector in cfg["injections"]["directions"].items():
                perturbed, injected = change_input(wave, scales, site, sign, span, template, wave.new_tensor(vector),
                                                  dose * fit_scale[event, site])
                actual = (clean_observation(perturbed) - clean_observation(wave)).reshape(len(wave), 4, 300, 2)
                actual = actual * scales[..., None, None]
                expected = torch.zeros_like(actual)
                expected[event, site, span] = injected
                tolerance = torch.finfo(wave.dtype).eps * (original_native.abs().amax() + injected.abs().amax()) * 8
                torch.testing.assert_close(actual, expected, atol=float(tolerance), rtol=2e-6)
                changed = perturbation.encode(net, perturbed, 1)
                flips = changed.ne(baseline)[event, :, site]
                offsites = torch.arange(4, device=device).ne(site[:, None])
                changed_outside = changed.ne(baseline).permute(0, 2, 1, 3)[offsites]
                if changed_outside.any():
                    raise ValueError("single-site Hb intervention changed other-site IDs")
                components = decode(net, changed)
                deltas = {key: (components[key] - normal[key]) * scales[..., None, None] for key in COMPONENTS}
                decoded = {"learned": deltas,
                           **{name: algebraic_split(deltas["sum"], name) for name in DECOMPOSITIONS[1:]}}
                outside = torch.cat((flips[..., :start], flips[..., stop:]), dim=-1)
                metadata = dict(
                    shape=shape, dose=dose, direction=direction,
                    input_rms_native=injected.square().mean((1, 2)).sqrt().cpu().numpy(),
                    target_id_flip_s=flips[:, 0, start:stop].float().mean(1).cpu().numpy(),
                    target_id_flip_o=flips[:, 1, start:stop].float().mean(1).cpu().numpy(),
                    offslot_id_flip_s=outside[:, 0].float().mean(1).cpu().numpy(),
                    offslot_id_flip_o=outside[:, 1].float().mean(1).cpu().numpy(),
                )
                for name, waves in decoded.items():
                    for key, delta in waves.items():
                        fields = add_fields(response(delta, injected, site, span, fit_scale))
                        records.append(left.assign(decomposition=name, component=key, **metadata, **fields))
    return pd.concat(records, ignore_index=True), left.assign(**normal_fields)


def person_scores(events, normal):
    anchors = ["task", "dataset", "subject"]
    metrics = [
        "signed_gain", "waveform_mse_gain", "shape_cosine", "shape_cosine_defined", "local_rms_ratio", "wrong_direction_gain",
        "offslot_rms_native", "offslot_rms_fit_sd", "reference_rms_native", "other_site_rms_native", "input_rms_native",
        "target_id_flip_s", "target_id_flip_o", "offslot_id_flip_s", "offslot_id_flip_o",
    ]
    dimensions = ["decomposition", "shape", "dose", "direction", "component"]
    keys = [*anchors, *dimensions]
    people = events.groupby([*keys, "condition"], as_index=False)[metrics].mean().groupby(keys, as_index=False)[metrics].mean()
    keys = [*anchors, "decomposition", "condition", "id", "shape", "dose"]
    split = events.pivot(index=keys, columns=["direction", "component"], values="signed_gain")
    if split.isna().any().any():
        raise ValueError("paired directions require identical complete support")
    contrast = (split[("common", "O")] - split[("common", "S")]
                - split[("opposite", "O")] + split[("opposite", "S")])
    paired_people = contrast.rename("common_minus_opposite_O_minus_S").reset_index()
    keys = [*anchors, "decomposition", "shape", "dose"]
    paired_people = paired_people.groupby([*keys, "condition"], as_index=False).mean(numeric_only=True)
    paired_people = paired_people.groupby(keys, as_index=False).mean(numeric_only=True)
    cols = [c for c in normal if c.endswith(("_native", "_nrmse", "_agreement"))]
    baseline = normal.groupby([*anchors, "condition"], as_index=False)[cols].mean().groupby(anchors, as_index=False)[cols].mean()
    return people, paired_people, baseline


def summarize(people, paired, normal):
    summary = {}
    field = "common_minus_opposite_O_minus_S"
    for (task, name), participant in paired.groupby(["task", "decomposition"]):
        x = participant.groupby(["dataset", "subject"], as_index=False)[field].mean()
        zero = x.assign(**{field: 0.})
        interval = paired_subject_bootstrap(x.to_dict("records"), zero.to_dict("records"), value=field, seed=7291)
        interval["effect"] = "common minus opposite relative O allocation, no adjustment across sensitivity conditions"
        interval["people_positive"] = int(x[field].gt(0).sum())
        rows = people.loc[people.task.eq(task) & people.decomposition.eq(name)]
        values = rows.groupby(["direction", "component"]).mean(numeric_only=True).drop(columns=["dose"]).reset_index()
        cells = rows.groupby(["shape", "dose", "direction", "component"]).mean(numeric_only=True).reset_index()
        allocation = participant.groupby(["shape", "dose"])[field].agg(["mean", "size"]).reset_index()
        entry = summary.setdefault(task, dict(normal=normal.loc[normal.task.eq(task)].mean(numeric_only=True).to_dict()))
        entry[name] = {
            "direction_allocation": interval,
            "allocation_by_shape_dose": allocation.to_dict("records"),
            "shape_cosine_denominator": "Windows with nonzero decoded perturbed-minus-sham waveform on the injection support.",
            "direction_recovery": values.astype(object).where(pd.notna(values), None).to_dict("records"),
            "shape_dose_recovery": cells.astype(object).where(pd.notna(cells), None).to_dict("records"),
        }
    return summary


def c5_identity(parent, identity):
    folder = C5[parent]
    artifacts = folder / "summary.json", folder / "verification.json"
    summary, check = [local.read(path) for path in artifacts]
    if parent == "original":
        verified = (summary["hard_preserved_claims"]["hard_17"]["regional"] and
                    summary["lineage"]["17"]["weights_sha256"] == identity["reader_initialization_panel"]["checkpoint_sha256"])
    else:
        verified = (summary["representation_passes_regional"] and summary["ancestor_identity"] == identity["parent"]
                    and check["all_four_sites_two_streams_full_context_verified"])
    if summary["status"] != "completed" or summary["measured_split"] != "train" or check["status"] != "passed" or not verified:
        raise ValueError("missing prior matching frozen Hb regional control")
    return {"summary_sha256": file_sha256(artifacts[0]), "verification_sha256": file_sha256(artifacts[1]),
            "owner": str(folder.relative_to(ROOT))}


def run(cfg, parent, device, batch, pilot):
    started = time.monotonic()
    panel = load_panel(parent, "candidate")
    plan = support(panel[0], cfg, pilot)
    source = c5_identity(parent, panel[-1])
    folder = OUT / (f"{parent}_pilot" if pilot else parent)
    with owner_lock(folder):
        if (folder / "summary.json").is_file():
            raise ValueError("prior Hb feasibility evidence already complete")
        rows, wave, scales, wave_identity = retained_hb_inputs(panel[0], plan, panel[-1])
        fit_scale, memberships = fit_scales(rows, wave, scales, plan)
        source_rows = rows.index.get_indexer(plan.index)
        net = local.parent_model(parent, panel).nets[1].to(device)
        expected = torch.from_numpy(panel[1][plan.index, 2:].astype(np.int64))
        events, normal = [], []
        for start in range(0, len(plan), batch):
            seq = slice(start, start + batch)
            args = (wave[source_rows[seq]], scales[source_rows[seq]], fit_scale[seq])
            scored, base = run_batch(net, *(x.to(device) for x in args), plan.iloc[seq], expected[seq].to(device), cfg)
            events.append(scored)
            normal.append(base)
        events, normal = pd.concat(events, ignore_index=True), pd.concat(normal, ignore_index=True)
        baseline_agreement = normal[["hb_s_retained_agreement", "hb_o_retained_agreement"]].mean()
        if (baseline_agreement < .99).any():
            raise ValueError("untouched Hb ID replay drifted from the retained parent")
        people, pairs, baseline = person_scores(events, normal)
        files = {"events.csv.gz": events, "people.csv": people, "paired_people.csv": pairs, "normal_people.csv": baseline}
        for name, frame in files.items():
            decision.full.csv_atomic(frame, folder / name)
        decision.full.json_atomic(folder / "summary.json", dict(
            status="completed", label="same-site matched two-color Hb input perturbations",
            events=len(plan), tasks=plan.groupby("task").id.count().to_dict(),
            people=plan.groupby("task").subject.nunique().to_dict(), sham_exact=True,
            opposite_sign_pairs_matched=True, input_other_site_exact=True, other_site_words_exact=True,
            amplitude_balance="all color directions use the same site/event/sign/shape/dose and equal injected squared norm",
            waveform_unit={"mental_arithmetic": "relative Hb", "wg": "µM"},
            prior_c5_positive_control=source, normal_hard_replay=baseline_agreement.to_dict(),
            parent=panel[-1], held_rms_scales=memberships, source=wave_identity,
            protocol_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(__file__),
            paired=summarize(people, pairs, baseline), elapsed_s=time.monotonic() - started,
            max_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
            files={name: file_sha256(folder / name) for name in files}, service=os.environ.get("INVOCATION_ID"),
        ))
        print(f"{len(plan)} paired Hb training events in {time.monotonic() - started:.2f}s", flush=True)


def synthetic(cfg):
    from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer

    torch.manual_seed(73)
    x = torch.randn(2, 4, 15, 40)
    factors = torch.full((2, 4), 2.)
    sites, signs = torch.tensor([0, 2]), torch.tensor([1, -1])
    span = slice(100, 180)
    for shape in templates(cfg).values():
        first, second = [change_input(x, factors, sites, signs, span, shape, x.new_tensor(direction), x.new_ones(2))
                         for direction in list(DIRECTIONS.values())[:2]]
        torch.testing.assert_close(first[1].square(), second[1].square(), atol=0, rtol=0)
        for shifted, native in (first, second):
            delta = (clean_observation(shifted) - clean_observation(x)).reshape(2, 4, 300, 2) * factors[..., None, None]
            actual = response(delta, native, sites, span, x.new_ones(2, 4))
            torch.testing.assert_close(actual["signed_gain"], x.new_ones(2))
            torch.testing.assert_close(actual["wrong_direction_gain"], x.new_zeros(2))
            torch.testing.assert_close(actual["offslot_rms_native"], x.new_zeros(2), atol=0, rtol=0)
            torch.testing.assert_close(actual["other_site_rms_native"], x.new_zeros(2), atol=0, rtol=0)
    net = GlobalLatentComponentTokenizer(dict(input_dim=40, patches=15, width=12, latent_dim=6, heads=3,
                                              encoder_layers=1, decoder_layers=1), codebook_size=8).eval()
    for branch in net.branches.values():
        branch["quantizer"].initialized.fill_(True)
    rows = pd.DataFrame(dict(id=["test0", "test1"], task=["wg", "wg"], dataset=["test", "test"],
                             subject=["test0", "test1"], condition=["active", "baseline"], fold=[0, 1],
                             site=sites.tolist(), sign=signs.tolist()))
    exact = perturbation.encode(net, x, 1)
    scores, normal = run_batch(net, x, factors, torch.ones_like(factors), rows, exact, cfg)
    people, paired, baseline = person_scores(scores, normal)
    assert len(scores) == len(rows) * 2 * 2 * 4 * 3 * 3
    assert normal.hb_o_retained_agreement.eq(1).all()
    assert len(paired) == len(rows) * 2 * 2 * 3 and len(people) == len(scores)
    assert summarize(people, paired, baseline)["wg"]["learned"]["direction_allocation"]["subjects"] == 2
    print("synthetic matched energy, native sign, hard replay, reference, and support checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dry-run", "pilot", "score"))
    parser.add_argument("--parent", choices=local.PARENTS, default="original")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.threads, args.batch) < 1:
        parser.error("positive batch and thread count required")
    cfg = contract()
    torch.set_num_threads(args.threads)
    if args.stage == "dry-run":
        synthetic(cfg)
    else:
        run(cfg, args.parent, torch.device(args.device), args.batch, args.stage == "pilot")


if __name__ == "__main__":
    main()
