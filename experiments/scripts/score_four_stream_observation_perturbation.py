"""Measure hard-decoded response to paired EEG changes on the retained training panel."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import train_four_stream_decision as decision
from run_dual_component_tokenizer import owner_lock
from score_four_stream_dynamics_targets import ALPHA, _decoder, centered_alpha
from src.foundation.typed_span import observed_view, view_codes
from src.utils.io import file_sha256, save_npz_atomic


FIXED = decision.ordered.fixed
RUN = decision.RUN.with_name("20261202_v5")
CONFIG = decision.CONFIG.with_name("four_stream_observation_perturbation_v1.yaml")
OUT = RUN / "observation_perturbation"
COMPONENTS = ("S", "O", "sum")
TREATMENTS = ("transient", "alpha_like")


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    spec = cfg["selection"]
    shape = cfg["shape"]
    timing = cfg["injections"]
    if (decision.ROOT / cfg["output"] != OUT or cfg["parent"] != "original"
            or cfg["scope"] != dict(splits=["train"], test="forbidden", protected="forbidden")
            or tuple(cfg["tasks"]) != decision.shared.TASKS
            or shape != dict(sites=4, slots=15, eeg_samples=400, sample_rate_hz=200)
            or not 0 < spec["slot"] < shape["slots"] - 1 or spec["trials_per_person_class"] < 1
            or timing["native_slot_rms_uV"] <= 0
            or not 0 < timing["transient"]["gaussian_sd_s"] < timing["transient"]["half_support_s"]
            < timing["alpha_like"]["half_support_s"] <= 1
            or not ALPHA["band_hz"][0] <= timing["alpha_like"]["carrier_hz"] <= ALPHA["band_hz"][1]
            or not ALPHA["band_hz"][1] < timing["transient"]["carrier_hz"] <= 45):
        raise ValueError("invalid public train-only waveform perturbation contract")
    return cfg


def roster(ledger, spec, pilot):
    tasks = decision.shared.TASKS
    points = ledger.loc[ledger.split.eq("train") & ledger.task.isin(tasks)].copy()
    if points.id.duplicated().any():
        raise ValueError("perturbation needs unique retained events")
    found = []
    for task in tasks:
        task_points = points.loc[points.task.eq(task)]
        for fold, (_, held) in enumerate(decision.full.person_folds(task_points, 3)):
            for keys, group in held.groupby([*decision.full.PERSON, "condition"], sort=True):
                if len(group) < spec["trials_per_person_class"]:
                    raise ValueError(f"too few trials for {keys}")
                salted = str(spec["salt"])
                lookup = sorted(group.index, key=lambda i: sha256(f"{salted}:{group.id.at[i]}".encode()).digest())
                chosen = group.loc[lookup[:spec["trials_per_person_class"]]].copy()
                order = np.arange(len(chosen))
                offset = int.from_bytes(sha256(f"{salted}:{keys[:2]}".encode()).digest()[:2], "little")
                chosen["site"] = (order + offset) % 4
                chosen["sign"] = (-1) ** (order + offset)
                chosen["fold"] = fold
                found.append(chosen)
    plan = pd.concat(found).sort_index()
    if pilot:
        plan = plan.groupby(["task", "condition"], sort=True).head(1).copy()
    if not len(plan) or plan.index.has_duplicates or not plan.split.eq("train").all():
        raise ValueError("invalid train intervention roster")
    return plan


def injection_templates(cfg):
    shape, injection = cfg["shape"], cfg["injections"]
    t = (torch.arange(shape["eeg_samples"], dtype=torch.float64) + .5) / shape["sample_rate_hz"] - 1
    waves = {}
    for name in TREATMENTS:
        p = injection[name]
        support = p["half_support_s"]
        envelope = .5 + .5 * torch.cos(torch.pi * t / support)
        envelope = envelope.where(t.abs() < support, 0.)
        if name == "transient":
            envelope = envelope * torch.exp(-.5 * (t / p["gaussian_sd_s"]).square())
        wave = envelope * torch.sin(2 * torch.pi * p["carrier_hz"] * t)
        waves[name] = (wave * (injection["native_slot_rms_uV"] / wave.square().mean().sqrt())).float()
    return waves


def apply_change(eeg, scale, sites, signs, slot, wave):
    """Perturb the legacy scaled input by an exact native-voltage target."""
    changed = eeg.clone()
    events = torch.arange(len(eeg), device=eeg.device)
    native = signs[:, None] * wave
    changed[events, sites, slot] += native / scale[events, sites, None]
    return changed, native


def encode(net, wave, modality):
    hidden = torch.zeros(wave.shape[:-1], dtype=torch.bool, device=wave.device)
    gain = torch.ones(wave.shape[1], dtype=wave.dtype, device=wave.device)
    _, ids = view_codes(net, observed_view(wave, hidden, modality, gain))
    return torch.stack(ids, dim=1)


def decode_eeg(net, words):
    decoded = net.decode_ids({key: words[:, j].flatten(0, 1) for j, key in enumerate(("S", "O"))})
    torch.testing.assert_close(decoded["sum"], decoded["S"] + decoded["O"], rtol=0, atol=0)
    return {key: value.reshape(len(words), 4, 15, 400) for key, value in decoded.items()}


def components_response(change, native, sites, slot):
    """Signed recovery, fidelity against a fixed decoder, and localization diagnostics."""
    events = torch.arange(len(sites), device=sites.device)
    temporal = torch.arange(change.shape[-2], device=sites.device).ne(slot)
    remote = torch.arange(change.shape[1], device=sites.device).ne(sites[:, None])
    add_energy = native.square().sum(-1)
    local = change[events, sites, slot]
    return {
        "signed_gain": (local * native).sum(-1) / add_energy,
        "fixed_decode_mse_gain": 1. - (local - native).square().sum(-1) / add_energy,
        "local_uV_rms": local.square().mean(-1).sqrt(),
        "adjacent_slots_uV_rms": change[events, sites][:, [slot - 1, slot + 1]].square().mean((1, 2)).sqrt(),
        "same_site_off_slot_uV_rms": change[events, sites][:, temporal].square().mean((1, 2)).sqrt(),
        "other_site_uV_rms": change[remote].reshape(len(sites), -1).square().mean(-1).sqrt(),
    }


@torch.inference_mode()
def replay(nets, data, plan, cfg, device, batch, trace_ids):
    wave_eeg, wave_hb, scale, expected = data
    slot = cfg["selection"]["slot"]
    templates = {name: wave.to(device) for name, wave in injection_templates(cfg).items()}
    results, variants, traces = [], [], []
    for lower in range(0, len(plan), batch):
        batch_slice = slice(lower, lower + batch)
        trial = plan.iloc[batch_slice]
        eeg = torch.as_tensor(wave_eeg[batch_slice], device=device)
        hb = torch.as_tensor(wave_hb[batch_slice], device=device)
        factors = torch.as_tensor(scale[batch_slice], device=device)
        sites = torch.tensor(trial.site.to_numpy(copy=True), device=device)
        signs = torch.tensor(trial.sign.to_numpy(copy=True), device=device)
        at = torch.arange(len(trial), device=device)
        remote = torch.arange(4, device=device).ne(sites[:, None])
        trace_indices = np.flatnonzero(trial.id.isin(trace_ids))
        base_words = encode(nets[0], eeg, 0)
        base_hb = encode(nets[1], hb, 1)
        repeated_eeg, repeated_hb = encode(nets[0], eeg.clone(), 0), encode(nets[1], hb.clone(), 1)
        if not torch.equal(base_words, repeated_eeg) or not torch.equal(base_hb, repeated_hb):
            raise ValueError("sham re-encoding changed a hard ID")
        baseline = decode_eeg(nets[0], base_words)
        sham = decode_eeg(nets[0], repeated_eeg)
        for name in COMPONENTS:
            torch.testing.assert_close(sham[name], baseline[name], rtol=0, atol=0)
        original_alpha = centered_alpha(eeg, factors).squeeze(-1)
        baseline_alpha = centered_alpha(baseline["sum"], factors).squeeze(-1)
        retained = torch.as_tensor(expected[batch_slice].astype(np.int64), device=device)
        agreements = torch.cat((base_words, base_hb), dim=1).eq(retained).float().mean((2, 3))
        replay_evidence = {f"retained_agreement_{name}": agreements[:, j]
                           for j, name in enumerate(("eeg_s", "eeg_o", "hb_s", "hb_o"))}
        baseline_error = (baseline["sum"] - eeg) * factors[..., None, None]
        baseline_rmse = baseline_error.square().mean((1, 2, 3)).sqrt()
        words_by_variant = [torch.cat((base_words, base_hb), dim=1)]
        for name, wave in templates.items():
            changed, native = apply_change(eeg, factors, sites, signs, slot, wave)
            eeg_delta = (changed - eeg) * factors[..., None, None]
            torch.testing.assert_close(eeg_delta[at, sites, slot], native, rtol=2e-6, atol=4e-5)
            if int(torch.count_nonzero(eeg_delta)) != int(torch.count_nonzero(eeg_delta[at, sites, slot])):
                raise ValueError("the change touched samples outside the injection patch")
            words = encode(nets[0], changed, 0)
            est = decode_eeg(nets[0], words)
            words_by_variant.append(torch.cat((words, base_hb), dim=1))
            delta = {key: (est[key] - baseline[key]) * factors[..., None, None] for key in COMPONENTS}
            torch.testing.assert_close(delta["sum"], delta["S"] + delta["O"], rtol=2e-5, atol=4e-5)
            metrics = {f"{key}_{metric}": value for key in COMPONENTS
                       for metric, value in components_response(delta[key], native, sites, slot).items()}
            flips = words.ne(base_words)
            for index, key in enumerate(COMPONENTS[:2]):
                metrics.update({
                    f"{key}_local_ID_flip": flips[at, index, sites, slot],
                    f"{key}_same_site_off_slot_ID_flip": flips[:, index][at, sites].sum(-1).sub(
                        flips[at, index, sites, slot].int()).float() / 14,
                    f"{key}_other_site_ID_flip": flips[:, index][remote].reshape(len(trial), -1).float().mean(-1),
                })
            alpha_measured = centered_alpha(changed, factors).squeeze(-1) - original_alpha
            alpha_decoded = centered_alpha(est["sum"], factors).squeeze(-1) - baseline_alpha
            metrics.update(
                allocation_O_minus_S=metrics["O_signed_gain"] - metrics["S_signed_gain"],
                baseline_uV_RMSE=baseline_rmse,
                injection_uV_RMS=native.square().mean(-1).sqrt(),
                alpha_measured_delta_dB=alpha_measured[at, sites, slot],
                alpha_decoded_delta_dB=alpha_decoded[at, sites, slot],
                alpha_local_squared_error_gain_dB2=alpha_measured[at, sites, slot].square() -
                (alpha_decoded - alpha_measured)[at, sites, slot].square(),
                **replay_evidence,
            )
            if not all(torch.isfinite(v).all() for v in metrics.values()):
                raise ValueError("nonfinite response metric")
            results.append(trial.assign(treatment=name, **{k: v.cpu().numpy() for k, v in metrics.items()}))
            for i in trace_indices:
                site = int(sites[i])
                traces.append(dict(event=trial.id.iloc[i], treatment=name, native=native[i].cpu().numpy(),
                                   alpha_measured=alpha_measured[i, site].cpu().numpy(),
                                   alpha_decoded=alpha_decoded[i, site].cpu().numpy(),
                                   **{key: delta[key][i, site, slot].cpu().numpy() for key in COMPONENTS}))
        variants.append(torch.stack(words_by_variant, dim=1).cpu().numpy().astype(np.uint16))
    return pd.concat(results, ignore_index=True), np.concatenate(variants), traces


def summarize(scored):
    metrics = [key for key in scored if key.startswith(("S_", "O_", "sum_", "alpha_", "baseline_",
                                                        "allocation_", "injection_", "retained_"))]
    keys = ["task", *decision.full.PERSON]
    person_condition = scored.groupby([*keys, "treatment", "condition"])[metrics].mean()
    people = person_condition.groupby(level=[*keys, "treatment"]).mean()
    by_count = scored.groupby([*keys, "treatment"]).id.size().rename("events")
    person_table = people.join(by_count).reset_index()
    contrast = people.xs(TREATMENTS[0], level="treatment") - people.xs(TREATMENTS[1], level="treatment")
    return person_table, contrast.reset_index(), participant_intervals(contrast)


def participant_intervals(contrast):
    summary = []
    for task, group in contrast.groupby(level="task"):
        sample = group.to_numpy()
        draws = np.random.default_rng(5731).integers(0, len(group), (10000, len(group)))
        intervals = np.quantile(sample[draws].mean(1), [.025, .975], axis=0).T
        for key, values, bounds in zip(group, sample.T, intervals, strict=True):
            summary.append(dict(task=task, metric=key, people=len(group), mean=float(values.mean()),
                                low=float(bounds[0]), high=float(bounds[1]), people_positive=int((values > 0).sum())))
    return pd.DataFrame(summary)


def codec_comparisons(config):
    root = OUT / config["parent"]
    folder = root / "matched_codecs"
    treatments = ("d1", "waveform", "alpha")
    same_rows = ["id", "task", "subject", "condition", "fold", "site", "sign", "treatment"]
    evidence, readings, provenances = {}, {}, {}
    for arm in treatments:
        source = root / arm
        receipt = json.loads((source / "summary.json").read_text())
        identity = receipt["identity"]
        inputs = {k: identity[k] for k in ("protocol_sha256", "source_sha256", "panel", "roster_sha256")}
        if arm == "d1":
            expected = inputs
        if (receipt["status"] != "completed" or inputs != expected or identity["pilot"]
                or identity["arm"] != arm):
            raise ValueError("codec models use different intervention or training panel")
        read = {}
        for name in ("events.csv.gz", "people.csv", "paired_people.csv"):
            path = source / name
            if file_sha256(path) != receipt["files"][name]:
                raise ValueError(f"{arm} failed its saved evidence check")
            read[name] = pd.read_csv(path)
        shared = read["events.csv.gz"].sort_values(["id", "treatment"])[same_rows + [
            "injection_uV_RMS", "alpha_measured_delta_dB"
        ]].reset_index(drop=True)
        if arm == "d1":
            comparison_rows = shared
        else:
            pd.testing.assert_frame_equal(shared, comparison_rows, rtol=1e-5, atol=2e-5)
            provenances[arm] = receipt["local_projection_weights_sha256"]
        readings[arm] = read
        evidence[arm] = file_sha256(source / "summary.json")
    if set(provenances["waveform"]) != {"0", "1", "2"} or set(provenances["alpha"]) != {"0", "1", "2"}:
        raise ValueError("both local models require all three held-person checkpoints")
    person_keys = ["task", *decision.full.PERSON]
    paths = {}
    with owner_lock(folder):
        if (folder / "summary.json").exists():
            raise FileExistsError("completed codec contrasts are retained")
        people, intervals = [], []
        for mode, filename in (("waveform_contrast", "paired_people.csv"), ("individual_shapes", "people.csv")):
            keys = person_keys if mode == "waveform_contrast" else [*person_keys, "treatment"]
            fields = [name for name in readings["d1"][filename]
                      if name.startswith(("S_", "O_", "sum_", "alpha_", "allocation_"))]
            for candidate, control in (("waveform", "d1"), ("alpha", "d1"), ("alpha", "waveform")):
                higher, lower = [readings[arm][filename].set_index(keys)[fields].sort_index()
                                 for arm in (candidate, control)]
                if not higher.index.equals(lower.index) or higher.index.has_duplicates:
                    raise ValueError("codec comparison must pair exact within-person support")
                delta = higher - lower
                metadata = dict(candidate=candidate, reference=control, contrast=mode)
                people.append(delta.reset_index().assign(**metadata))
                if mode == "waveform_contrast":
                    intervals.append(participant_intervals(delta).assign(**metadata))
                else:
                    for name in TREATMENTS:
                        part = delta.xs(name, level="treatment")
                        intervals.append(participant_intervals(part).assign(**metadata, treatment=name))
        for name, frames in (("people.csv", people), ("paired_intervals.csv", intervals)):
            path = folder / name
            decision.full.csv_atomic(pd.concat(frames, ignore_index=True), path)
            paths[name] = file_sha256(path)
        decision.full.json_atomic(folder / "summary.json", dict(
            status="completed", scope="training participants, local codecs fit in disjoint participant folds",
            difference="candidate minus reference, with common interventions, events, sites, bands and waveforms",
            inputs=evidence, folds=provenances, files=paths,
        ))



def render_d1(config):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    root = OUT / config["parent"]
    baseline, replayed = root / "d1", root / "d1_replay"
    receipts = [json.loads((folder / "summary.json").read_text()) for folder in (baseline, replayed)]
    if (any(receipt["status"] != "completed" for receipt in receipts)
            or receipts[1]["prior_summary_sha256"] != file_sha256(baseline / "summary.json")):
        raise ValueError("figure requires the reproduced native rows")
    sources = [baseline / "people.csv", baseline / "events.csv.gz", replayed / "paired_traces.npz"]
    for path, receipt in zip(sources, (receipts[0], receipts[0], receipts[1]), strict=True):
        if file_sha256(path) != receipt["files"][path.name]:
            raise ValueError(f"figure input changed {path}")
    people = pd.read_csv(sources[0])
    meta = pd.read_csv(sources[1]).drop_duplicates("id").set_index("id")
    with np.load(sources[2], allow_pickle=False) as archive:
        events, treatments = archive["event"], archive["treatment"]
        data = {name: archive[name] for name in ("native", *COMPONENTS)}
    output = root / "figure_v3"
    with owner_lock(output):
        if (output / "summary.json").is_file():
            raise FileExistsError("the completed report figure is retained")
        fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), layout="constrained")
        rate = config["shape"]["sample_rate_hz"]
        start = 2 * config["selection"]["slot"] - 5
        time = start + np.arange(config["shape"]["eeg_samples"]) / rate
        colors = {"native": "#343A40", "sum": "#136F8A"}
        labels = {"mental_arithmetic": "Mental arithmetic", "wg": "Word generation"}
        for row, task in enumerate(config["tasks"]):
            pick = np.flatnonzero(meta.loc[events].task.eq(task).to_numpy() & (treatments == "alpha_like"))
            if len(pick) != 1:
                raise ValueError("expected one outcome-independent trace per task")
            trial = meta.loc[events[pick[0]]]
            channel = FIXED.expanded.CFG["sites"][task][0][int(trial.site)]
            axis = axes[row, 0]
            for key in ("native", "sum"):
                axis.plot(time, data[key][pick[0]], color=colors[key],
                          linewidth=1.7 if key == "sum" else 1, linestyle="-" if key == "native" else "--")
            axis.set(xlim=(start, start + 2), ylim=(-24, 24), ylabel="Change (µV)",
                     xticks=np.arange(start, start + 2.01, .5),
                     title=f"{labels[task]} · site {channel}")
            if row == 1:
                axis.set_xlabel("Seconds from event marker")
            alpha = people.loc[people.task.eq(task) & people.treatment.eq("alpha_like")]
            axis = axes[row, 1]
            for j, (field, key) in enumerate((
                ("alpha_measured_delta_dB", "native"),
                ("alpha_decoded_delta_dB", "sum"),
            )):
                coords = np.linspace(-.16, .16, len(alpha)) + j
                axis.scatter(coords, alpha[field], color=colors[key], s=16, alpha=.8)
                axis.hlines(alpha[field].mean(), j - .27, j + .27, color=colors[key], linewidth=2.4)
            axis.axhline(0, color="0.75", linewidth=.7, zorder=0)
            axis.set(xlim=(-.5, 1.5), ylim=(-1.5, 19), xticks=[0, 1],
                     xticklabels=["Measured", "Hard decode"],
                     ylabel="Centered alpha change (dB)", title=f"Participant responses · {len(alpha)} people")
        fig.legend(handles=[
            Line2D([0], [0], color=colors["native"], label="Added alpha-like voltage"),
            Line2D([0], [0], color=colors["sum"], linestyle="--", label="Change in hard-decoded S+O"),
        ], loc="outside lower center", frameon=False, ncols=2, fontsize=9)
        fig.suptitle("Controlled 10 Hz burst at one EEG site")
        path = output / "alpha_burst_response.png"
        fig.savefig(path, dpi=250)
        plt.close(fig)
        decision.full.json_atomic(output / "summary.json", dict(
            status="completed", asset=path.name, sha256=file_sha256(path),
            source_hashes={p.name: file_sha256(p) for p in sources}, trace_events=events.tolist(),
            y_ranges={"voltage_uV": [-24, 24], "centered_alpha_db": [-1.5, 19]},
        ))


def run(cfg, device, batch, pilot, arm, supplement=False):
    started = time.monotonic()
    device = torch.device(device)
    parent = cfg["parent"]
    panel = decision.load_panel(parent, "candidate")
    ledger, archived, _, _, identity = panel
    plan = roster(ledger, cfg["selection"], pilot)
    train = ledger.loc[ledger.split.eq("train")]
    record = FIXED.PANEL_DIR / "panel.json"
    receipt = json.loads(record.read_text())
    if receipt["status"] != "completed" or receipt["identity"] != identity["reader_initialization_panel"]:
        raise ValueError("waveform archive and hard-code panel have different identities")
    source = FIXED.PANEL_DIR / "train.npz"
    previous = OUT / parent / arm
    folder = OUT / parent / (f"{arm}_pilot" if pilot else f"{arm}_replay" if supplement else arm)
    config_sha = file_sha256(CONFIG)
    signature = dict(protocol_sha256=config_sha, implementation_sha256=file_sha256(Path(__file__)),
                     source_sha256=file_sha256(source), source_receipt_sha256=file_sha256(record),
                     panel=identity, roster_sha256=decision.a5.digest(plan.id.to_numpy(dtype=str)),
                     pilot=pilot, arm=arm, supplement=supplement)
    with owner_lock(folder):
        summary = folder / "summary.json"
        if summary.exists():
            saved = json.loads(summary.read_text())
            if saved["status"] != "completed" or saved["identity"] != signature or any(
                file_sha256(folder / filename) != expected for filename, expected in saved["files"].items()
            ):
                raise ValueError("completed perturbation evidence changed")
            return
        selected = train.index.get_indexer(plan.index)
        if (selected < 0).any():
            raise ValueError("only compared train events may enter the perturbation")
        with np.load(source, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["events"], train.id.to_numpy(dtype=str))
            observed = [data[key][selected].astype(np.float32, copy=False) for key in ("eeg", "hb", "scale")]
        observed[-1] = observed[-1][:, 0, :]
        if ([value.shape for value in observed] != [(len(plan), 4, 15, 400), (len(plan), 4, 15, 40),
                                                   (len(plan), 4)]
                or not all(np.isfinite(v).all() for v in observed) or (observed[-1] <= 0).any()):
            raise ValueError("invalid retained train inputs or voltage scales")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        states = {}
        trace_ids = set(plan.groupby("task", sort=True).head(1).id)
        if arm == "d1":
            scored, variants, traces = replay(_decoder(parent, panel, device), (*observed, archived[plan.index]),
                                              plan, cfg, device, batch, trace_ids)
        else:
            from train_four_stream_local_dynamics import load_adapted, output_folder

            folds = []
            variants = np.empty((len(plan), 3, 4, 4, 15), np.uint16)
            traces = []
            for fold in sorted(plan.fold.unique()):
                fit = output_folder(parent, arm, str(fold))
                _, model, done = load_adapted(parent, arm, str(fold), panel, fit)
                supported = plan.fold.eq(fold).to_numpy()
                fold_scores, variants[supported], fold_traces = replay(
                    model.nets.to(device), (*(x[supported] for x in observed), archived[plan.index[supported]]),
                    plan.loc[supported], cfg, device, batch, trace_ids,
                )
                folds.append(fold_scores)
                traces.extend(fold_traces)
                states[str(fold)] = done["weights_sha256"]
            scored = pd.concat(folds, ignore_index=True)
        ref_cols = [f"retained_agreement_{key}" for key in ("eeg_s", "eeg_o", "hb_s", "hb_o")]
        agreements = scored[ref_cols].mean()
        required = ref_cols if arm == "d1" else ref_cols[2:]
        if (agreements[required] < .99).any():
            raise ValueError(f"unchanged hard code drift exceeds tolerance on the retained panel: {agreements}")
        if variants.shape != (len(plan), 3, 4, 4, 15) or not np.array_equal(
                variants[:, :, 2:], np.broadcast_to(variants[:, :1, 2:], variants[:, :, 2:].shape)):
            raise ValueError("perturbation touched the retained Hb input words")
        traces = sorted(traces, key=lambda record: (record["event"], record["treatment"]))
        save_npz_atomic(folder / "hard_ids.npz", events=plan.id.to_numpy(dtype=str),
                        variants=np.array(("sham", *TREATMENTS)), words=variants)
        save_npz_atomic(folder / "paired_traces.npz",
                        **{key: np.stack([record[key] for record in traces]) for key in traces[0]})
        if supplement:
            original = json.loads((previous / "summary.json").read_text())
            if (original["identity"]["roster_sha256"] != signature["roster_sha256"]
                    or original["files"]["events.csv.gz"] != file_sha256(previous / "events.csv.gz")):
                raise ValueError("replay does not match the retained prior evidence")
            exact = pd.read_csv(previous / "events.csv.gz").sort_values(["id", "treatment"])
            reproduced = scored.sort_values(["id", "treatment"])
            pd.testing.assert_frame_equal(exact.reset_index(drop=True), reproduced.reset_index(drop=True),
                                          check_dtype=False, rtol=1e-5, atol=1e-6)
            files = {}
        else:
            people, contrasts, intervals = summarize(scored)
            files = {"events.csv.gz": scored, "people.csv": people, "paired_people.csv": contrasts,
                     "paired_intervals.csv": intervals}
        for filename, frame in files.items():
            if filename.endswith(".gz"):
                frame.to_csv(folder / filename, index=False)
            else:
                decision.full.csv_atomic(frame, folder / filename)
        decision.full.json_atomic(summary, dict(
            status="completed", identity=signature, local_projection_weights_sha256=states,
            scope="retained MA and WG train events only", waveform_unit="µV",
            events=len(plan), participants=plan.groupby("task").subject.nunique().to_dict(),
            per_task_events=plan.groupby("task").size().to_dict(),
            input_waveform=cfg["reference"], endpoints=dict(primary=cfg["primary"], secondary=cfg["secondary"]),
            events_per_class=int(cfg["selection"]["trials_per_person_class"]) if not pilot else 1,
            slot_relative_to_event_seconds=[2 * cfg["selection"]["slot"] - 5, 2 * (cfg["selection"]["slot"] + 1) - 5],
            independently_replayed_sham_ids_exact=True, independently_replayed_sham_eeg_decode_exact=True,
            hb_input_unmodified=True, unperturbed_agreement_with_retained=agreements.to_dict(),
            cpu_threads=torch.get_num_threads(), affinity=len(os.sched_getaffinity(0)),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            wall_seconds=time.monotonic() - started, service=os.environ.get("INVOCATION_ID"),
            trace_events=sorted(trace_ids),
            prior_summary_sha256=file_sha256(previous / "summary.json") if supplement else None,
            files={name: file_sha256(folder / name) for name in (*files, "hard_ids.npz", "paired_traces.npz")},
        ))
        print(f"{arm} {len(plan)} paired training events, seconds={time.monotonic() - started:.1f}", flush=True)


def synthetic(cfg):
    from types import SimpleNamespace

    class ToyBook:
        training = False
        initialized = True

        def __call__(self, latent):
            words = (latent > 0).long()
            return SimpleNamespace(hard_ids=words, quantized=words.unsqueeze(-1).float())

    class ToyNet:
        branches = {key: {"quantizer": ToyBook()} for key in ("S", "O")}

        def encode_continuous(self, x):
            return {"S": x[..., 83], "O": x[..., 257]}

        def decode_ids(self, words):
            s, o = [words[key].unsqueeze(-1).expand(-1, -1, 400).float() for key in ("S", "O")]
            return {"S": s, "O": o, "sum": s + o}

    slot = cfg["selection"]["slot"]
    values = injection_templates(cfg)
    rms = cfg["injections"]["native_slot_rms_uV"]
    for wave in values.values():
        assert abs(float(wave.square().mean().sqrt()) - rms) < 1e-6
        assert abs(float(wave.mean())) < 1e-6
    sites = torch.tensor([1, 3])
    sign = torch.tensor([-1, 1])
    eeg = torch.zeros(2, 4, 15, 400)
    scale = torch.tensor([[2., 3., 5., 6.], [1., 3., 5., 7.]])
    changes, native = apply_change(eeg, scale, sites, sign, slot, values["alpha_like"])
    score = components_response(changes * scale[..., None, None], native, sites, slot)
    torch.testing.assert_close(score["signed_gain"], torch.ones(2))
    torch.testing.assert_close(score["fixed_decode_mse_gain"], torch.ones(2))
    for key in ("same_site_off_slot_uV_rms", "adjacent_slots_uV_rms", "other_site_uV_rms"):
        torch.testing.assert_close(score[key], torch.zeros(2))
    toy = ToyNet()
    hard = encode(toy, changes, 0)
    parts = decode_eeg(toy, hard)
    torch.testing.assert_close(parts["sum"], parts["S"] + parts["O"], rtol=0, atol=0)
    print("Synthetic check passed for native RMS, hard assignment, closure and localization.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "pilot", "score", "supplement", "compare", "render"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--arm", choices=("d1", "waveform", "alpha"), default="d1")
    args = parser.parse_args()
    if args.batch < 1 or (args.arm != "d1" and args.stage != "score"):
        parser.error("positive batch required, local checkpoints are terminal scoring only")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = contract()
    if args.stage == "synthetic":
        synthetic(cfg)
    elif args.stage == "compare":
        codec_comparisons(cfg)
    elif args.stage == "render":
        render_d1(cfg)
    else:
        run(cfg, args.device, args.batch, args.stage == "pilot", args.arm,
            supplement=args.stage == "supplement")
