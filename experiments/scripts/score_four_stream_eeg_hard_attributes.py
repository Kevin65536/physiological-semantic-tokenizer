"""Score adapted EEG attributes, voltage fidelity, vocabulary health and fixed-panel tasks."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import evaluate_four_stream_readout_capacity as capacity
import score_four_stream_attribute_bridge as bridge
from score_single_vq_spectral_location import supported_ids
from train_four_stream_eeg_hard_attributes import (
    ANCHOR_COMPONENTS, CONFIG, ROOT, TASKS, anchors, batches, config, fixed, identity,
    tune_encoder, x_spectrum,
)
from run_dual_component_tokenizer import owner_lock
from src.analysis.dual_component_tokenizer import base_training_metrics
from src.utils.io import file_sha256, save_npz_atomic, write_json


ARMS = ("parent", "waveform", "hard_attributes")
COMPONENTS = ("X", "S", "O")


def load_adaptations(cfg, out, path, anchor_id):
    parent = fixed.load_parent(cfg["parent_seed"])
    tune_encoder(parent.nets[0])
    trainable = {"nets.0." + key for key, value in parent.nets[0].named_parameters() if value.requires_grad}
    state = parent.state_dict()
    expected = identity(cfg, path, anchor_id)
    output, measured = {"parent": parent}, {}
    draws = None
    for arm in ARMS[1:]:
        folder = out / arm
        done = json.loads((folder / "done.json").read_text())
        saved = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        signature = done["identity"]
        if (done["status"] != "completed" or done["steps"] != cfg["training"]["steps"]
                or any(signature[key] != value for key, value in expected.items()) or signature["arm"] != arm
                or file_sha256(folder / "weights.pt") != done["weights_sha256"]
                or saved.keys() != state.keys()
                or any(not torch.equal(saved[k], state[k]) for k in state.keys() - trainable)):
            raise ValueError(f"invalid trained or frozen model identity for {arm}")
        checkpoint = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
        progress = checkpoint["progress"]
        branch_draws = [(step["step"], step["task"], step["ids"]) for step in progress]
        if draws is not None and branch_draws != draws:
            raise ValueError("adaptation training support differs across arms")
        draws = branch_draws
        model = fixed.load_parent(cfg["parent_seed"])
        model.load_state_dict(saved)
        output[arm] = model.eval()
        measured[arm] = dict(weights_sha256=done["weights_sha256"], frozen_tensors=len(saved)-len(trainable),
                             updated_tensors=sum(not torch.equal(saved[k], state[k]) for k in trainable))
    return output, measured


@torch.inference_mode()
def score_anchors(arm, model, panel, cfg):
    wave = panel["wave"]
    people = panel["events"].loc[panel["events"].index.repeat(4)].reset_index(drop=True)
    people["site"] = np.tile(fixed.expanded.CFG["sites"][people.task.iloc[0]][0], len(people)//4)
    records = []
    for subset in batches(panel, cfg["training"]["score_batch"]):
        batch = {key: v[subset].numpy() for key, v in wave.items()}
        batch.update(o=batch["x"] - batch["s"], mask=np.ones_like(batch["x"], dtype=bool))
        inferred = model.nets[0](wave["x"][subset])
        decoded = model.nets[0].decode_ids(inferred["ids"])
        for branch in ANCHOR_COMPONENTS:
            torch.testing.assert_close(decoded[branch], inferred[branch], rtol=0, atol=0)
        recon = {key: decoded[key].cpu().numpy() for key in ANCHOR_COMPONENTS}
        scores = base_training_metrics(recon, batch, 1)
        fields = people.iloc[subset].reset_index(drop=True)
        for index, component in enumerate(COMPONENTS):
            row = fields.assign(arm=arm, component=component,
                                nmse=scores["nmse"][:, index, 0],
                                correlation=scores["correlation"][:, index, 0],
                                rmse_uv=scores["rmse"][:, index, 0] * panel["scale"][subset].numpy())
            for kind, s, o in (("teacher", batch["s"], batch["o"]), ("decoded", recon["S"], recon["O"])):
                identity_terms = (s*s, o*o, 2*s*o, (s+o)**2)
                for name, values in zip(("s", "o", "cross", "total"), identity_terms, strict=True):
                    row[kind + "_energy_" + name] = values.mean((1, 2)) * panel["scale"][subset].numpy()**2
            records.append(row)
    return pd.concat(records, ignore_index=True)


@torch.inference_mode()
def event_codes(net, eeg, indices, batch, exact=None):
    latent, tokens, embeds, waves = [], [], [], []
    for lo in range(0, len(indices), batch):
        waves_x = eeg[indices[lo:lo+batch]]
        n = len(waves_x)
        h = net.encode_continuous(waves_x.flatten(0, 1))
        hard = {branch: net.branches[branch]["quantizer"](values).hard_ids for branch, values in h.items()}
        latent.append(torch.stack([v.reshape(n, 4, 15, -1) for v in h.values()], dim=1).numpy())
        tokens.append(torch.stack([v.reshape(n, 4, 15) for v in hard.values()], dim=1).numpy().astype(np.uint16))
        z = [net.branches[b]["quantizer"].get_embedding(hard[b]).reshape(n, 4, 15, -1) for b in "SO"]
        embeds.append(torch.stack(z, dim=1).numpy())
        decode_ids = hard
        if exact is not None:
            decode_ids = {branch: torch.from_numpy(exact[lo:lo+n, j].astype(np.int64)).flatten(0, 1)
                          for j, branch in enumerate("SO")}
        waves.append(net.decode_ids(decode_ids)["sum"].reshape(n, 4, 15, 400).numpy())
    return tuple(np.concatenate(l) for l in (latent, tokens, embeds, waves))


def health(ids, meta, sizes, scope):
    groups = pd.factorize(meta.subject, sort=True)[0]
    train = meta.split.eq("train").to_numpy()
    scores = []
    for b, size in enumerate(sizes):
        support = supported_ids(ids[train, b].ravel(), np.repeat(groups[train], 4*15), size, scope)
        for split in ("train", "validation"):
            labels = ids[meta.split.eq(split), b].ravel()
            counts = np.bincount(labels, minlength=size)
            nonempty = counts[counts > 0]
            probability = nonempty / nonempty.sum()
            scores.append(dict(stream=("EEG-S", "EEG-O", "Hb-S", "Hb-O")[b], split=split,
                               ids=len(labels), codebook_size=size, emission_fraction=len(nonempty)/size,
                               normalized_perplexity=float(np.exp(-(probability*np.log(probability)).sum())/size),
                               supported_coverage=float(support[labels].mean())))
    return pd.DataFrame(scores)


def gates(physical, vitals, attributes, limits, thresholds):
    macro = physical.groupby(["arm", "subject", "component"])[["nmse", "correlation"]].mean()
    macro = macro.groupby(["arm", "component"]).mean().reindex(
        pd.MultiIndex.from_product([ARMS, COMPONENTS], names=["arm", "component"]),
    )
    parent = macro.loc["parent"]
    if not np.isfinite(macro.to_numpy()).all() or (parent.nmse <= 0).any():
        raise ValueError("invalid waveform comparison")
    baseline = vitals.loc[vitals.arm.eq("parent") & vitals.split.eq("validation")].set_index("stream")
    c = {}
    for arm in ARMS[1:]:
        scored = macro.loc[arm]
        relative = scored.nmse / parent.nmse - 1
        absolute = scored.nmse.mean() / parent.nmse.mean() - 1
        correlation = (scored.correlation - parent.correlation)
        evaluated = vitals.loc[vitals.arm.eq(arm) & vitals.split.eq("validation")].set_index("stream")
        coverage = evaluated.supported_coverage / baseline.supported_coverage
        if not np.isfinite(coverage.to_numpy()).all():
            raise ValueError("invalid vocabulary guardrail denominator")
        c[arm] = dict(
            macro_nmse_relative_change=float(absolute), component_nmse_relative_change=relative.to_dict(),
            component_correlation_change=correlation.to_dict(), matched_support_ratio=coverage.to_dict(),
            passed=bool(absolute <= limits["macro_nmse_relative_increase_max"]
                        and relative.max() <= limits["component_nmse_relative_increase_max"]
                        and correlation.min() >= -limits["component_correlation_drop_max"]
                        and coverage.min() >= limits["minimum_train_supported_development_coverage_ratio"]
                        and evaluated.normalized_perplexity.min() > 0 and evaluated.emission_fraction.min() > 0),
        )
    x = attributes.query("layer == 'id' & site == 'all' & branches == 'SO' & attribute == 'alpha_dB' & selected")
    values = x.pivot(index="person", columns="arm", values="nmse").loc[:, ARMS]
    primary = {}
    for reference in ARMS[:2]:
        gain = values[reference] - values["hard_attributes"]
        primary[reference] = dict(people=len(gain), reference_nmse=float(values[reference].mean()),
            candidate_nmse=float(values["hard_attributes"].mean()), paired_reduction=float(gain.mean()),
            positive_people=int(gain.gt(0).sum()),
            passed=bool(gain.mean() >= thresholds["promotion_nmse_gain"]
                        and gain.gt(0).mean() >= thresholds["promotion_positive_people_fraction"]))
    return dict(waveform_and_vocab=c, paired_alpha_nmse=primary)


def plot(out, task, pa, attr, ba):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 4.6), layout="constrained")
    attrs = attr.query("site == 'all' & branches == 'SO' & attribute == 'alpha_dB' & selected")
    vals = attrs.pivot(index="person", columns=["layer", "arm"], values="nmse")
    labels = ["Parent", "Waveform", "+ measured bands"]
    for layer, color in (("latent", "#2e877c"), ("id", "#b7642c")):
        y = vals.loc[:, [(layer, a) for a in ARMS]].to_numpy()
        axs[0].plot(y.T, ".-", color=color, alpha=.25)
        axs[0].plot(y.mean(0), "o-", label=layer, color=color)
    axs[0].set(title="MA/WG measured alpha readout", ylabel="MSE / train alpha variance", xticks=range(3),
               xticklabels=labels)
    axs[0].legend()
    voltage = pa.groupby(["arm", "subject", "component"]).nmse.mean().groupby(["arm", "component"]).mean()
    for component in COMPONENTS:
        axs[1].plot([voltage[a, component] for a in ARMS], "o-", label=component)
    axs[1].set(title="Native voltage reconstruction", ylabel="MSE / G0 train variance", xticks=range(3),
               xticklabels=labels)
    axs[1].legend()
    for method, label in (("id__selected", "Training-selected"), ("id__full", "Full vectors")):
        values = ba.loc[ba.method.eq(method), :].groupby("arm").ba.mean().reindex(ARMS)
        axs[2].plot(values, "o-", label=label)
    old = ba.loc[ba.method.eq("raw_ordered"), "ba"].mean()
    axs[2].axhline(old, color="#212121", lw=1, ls="--", label="Raw ordered")
    axs[2].set(title="Held-person task balanced accuracy", ylabel="Balanced accuracy", xticks=range(3),
               xticklabels=labels, ylim=(.42, .9))
    axs[2].legend()
    for ax in axs:
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(task.replace("_", " ").title() + " · exact 4-site and 15-slot support, paired people", fontsize=13)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def score(cfg, out, path, task):
    readout_root = out.parent / "readout"
    array_root = readout_root / task / "representations"
    old_run = readout_root / task
    out_run = out / "evaluation" / task
    with owner_lock(out_run):
        torch.set_num_threads(cfg["training"]["threads"])
        started = time.monotonic()
        panel = fixed.load_panel()
        meta_panel = panel["m"]
        indices = np.flatnonzero(meta_panel.task.eq(task))
        meta = meta_panel.iloc[indices].reset_index(drop=True)
        provenance = json.loads((old_run / "identity.json").read_text())
        if (provenance["task"] != task or provenance["data"] != fixed.panel_identity()
                or json.loads((array_root / "done.json").read_text())["status"] != "completed"):
            raise ValueError("incomplete fixed readout artifacts")
        np.testing.assert_array_equal(meta.id, pd.read_csv(old_run / "events.csv").id)
        anchor_panel, anchor_id = anchors(dict(cfg, tasks=[task]), "validation")
        models, model_records = load_adaptations(cfg, out, path, anchor_id)
        signature = dict(identity(cfg, path, anchor_id), scorer=file_sha256(Path(__file__)),
                         models=model_records, readout=file_sha256(old_run / "identity.json"),
                         readout_config=file_sha256(old_run / "resolved.yaml"),
                         attribute_config=file_sha256(bridge.CONFIG))
        if (out_run / "summary.json").exists():
            prior = json.loads((out_run / "summary.json").read_text())
            if prior["identity"] != signature:
                raise ValueError("completed task score uses a different identity")
            return
        cap_cfg = yaml.safe_load((old_run / "resolved.yaml").read_text())["readout"]
        attr_cfg = yaml.safe_load(bridge.CONFIG.read_text())["readout"]
        train, dev, folds = bridge.split_folds(meta, attr_cfg["person_folds"])
        native = np.load(array_root / "native_scale.npy", allow_pickle=False)[0]
        exact_ids = fixed.reference_ids(json.dumps(fixed.panel_identity(), sort_keys=True), panel)[indices]
        original = {
            layer: np.load(array_root / f"full__{layer}.npy", mmap_mode="r", allow_pickle=False)
            for layer in ("id", "latent", "raw")
        }
        physical, vitals, attrs, predictions, trials, attr_tuning, ledgers = [], [], [], [], [], [], {}
        measured = np.asarray(original["raw"][:, 0])
        measured_scale = bridge.target_scale(measured, train)
        sites = fixed.expanded.CFG["sites"][task][0]

        def attribute_rows(arm, layer, z, prediction=None):
            if prediction is None:
                by_view, winners, tuning = bridge.score_method(z[:, :2], measured, meta, train, dev, folds, 0, attr_cfg)
                attr_tuning.extend(dict(arm=arm, layer=layer, **r) for r in tuning)
            else:
                by_view = {("SO", "direct", 0): prediction}
                winners = {"SO": ("SO", "direct", 0)}
            for (branch, view, ridge), estimate in by_view.items():
                selected = winners[branch] == (branch, view, ridge)
                frame = bridge.measure(meta.subject.to_numpy()[dev], estimate, measured[dev], measured_scale, sites)
                frame["attribute"] = np.asarray(bridge.NAMES[0])[frame.attribute_index]
                attrs.append(frame.assign(arm=arm, layer=layer, branches=branch, selected=selected, view=view, ridge=ridge))
                if selected and branch == "SO":
                    ledgers[f"{arm}_{layer}_measured_predictions"] = estimate.astype(np.float32)

        baseline_replay = None
        for arm, model in models.items():
            x = score_anchors(arm, model, anchor_panel[task], cfg)
            physical.append(x)
            latent, ids, vectors, voltage = event_codes(
                model.nets[0], panel["raw"][0], indices, cfg["training"]["score_batch"],
                exact=exact_ids[:, :2] if arm == "parent" else None,
            )
            if arm == "parent":
                # Keep the exact original full-view targets and arithmetic for all paired references.
                evaluated = {k: original[k] for k in ("latent", "id")}
                baseline_replay = (ids == exact_ids[:, :2]).mean(axis=(0, 2, 3))
                if baseline_replay.min() < capacity.previous.CFG["id_replay_min_agreement"]:
                    raise ValueError("CPU parent replay falls below recorded verification rate")
                ids = exact_ids
            else:
                evaluated = {"latent": np.concatenate([latent, original["latent"][:, 2:]], axis=1),
                             "id": np.concatenate([vectors, original["id"][:, 2:]], axis=1)}
                ids = np.concatenate([ids, exact_ids[:, 2:]], axis=1)
            ledgers[arm + "_ids"] = ids
            vitals.append(health(ids, meta, [8192, 8192, 1024, 1024], cfg["guardrails"]["support"]).assign(arm=arm))
            for layer, z in evaluated.items():
                attribute_rows(arm, layer, z)
                pp, tune = capacity.fit_family(meta, z, layer, cap_cfg, curve=True)
                predictions.extend(p.assign(arm=arm) for p in pp)
                trials.extend(dict(arm=arm, **record) for record in tune)
            # Report bands after adding voltage components, then applying the common observed-X attribute map.
            scale = torch.tensor(native).repeat(len(dev))
            bands = x_spectrum(torch.from_numpy(voltage[dev].reshape(-1, 15, 400)), scale,
                               cfg["attributes"]["bands_hz"]).reshape(len(dev), 4, 15, -1).numpy()
            dummy = np.zeros((len(dev), 4, 15, 40), dtype=np.float32)
            voltage_uv = torch.from_numpy(voltage[dev]) * native[None, :, None, None]
            direct = capacity.previous.raw_features(voltage_uv, torch.from_numpy(dummy))[0].numpy()
            np.testing.assert_allclose(bands, direct[..., :5], atol=3e-5, rtol=3e-5)
            attribute_rows(arm, "decoded", None, direct)
            print(f"{task} {arm} scored after {time.monotonic()-started:.1f}s", flush=True)

        raw = pd.read_csv(old_run / "predictions.csv.gz")
        raw = raw.loc[raw.method.eq("raw_ordered") & raw.scope.eq("people")]
        np.testing.assert_array_equal(np.sort(raw.id), np.sort(meta.id.iloc[dev]))
        predictions.append(raw.assign(arm="raw"))
        predictions = pd.concat(predictions, ignore_index=True)
        metric = pd.concat([capacity.previous.metrics(rows).assign(arm=arm)
                            for arm, rows in predictions.groupby("arm")], ignore_index=True)
        physical, vitals, attrs = map(lambda v: pd.concat(v, ignore_index=True), (physical, vitals, attrs))
        judgement = gates(physical, vitals, attrs, cfg["guardrails"], cfg["attributes"])
        for name, frame in (("waveform_anchors", physical), ("vocabulary", vitals), ("attributes_people", attrs),
                            ("task_people", metric), ("attribute_selection", pd.DataFrame(attr_tuning)),
                            ("task_selection", pd.DataFrame(trials))):
            frame.to_csv(out_run / f"{name}.csv", index=False)
        predictions.to_csv(out_run / "task_predictions.csv.gz", index=False)
        save_npz_atomic(out_run / "replay.npz", events=meta.id.to_numpy(dtype=str),
                        development_events=meta.id.iloc[dev].to_numpy(dtype=str), measured=measured[dev], **ledgers)
        plot(out_run / "comparison.png", task, physical, attrs, metric)
        write_json(out_run / "summary.json", dict(status="completed", task=task, identity=signature,
            development_people=len(set(meta.subject.iloc[dev])), held_events=len(dev),
            waveform_anchors=len(anchor_panel[task]["events"]), anchor_exclusions=anchor_panel[task]["excluded"],
            baseline_id_cpu_agreement=baseline_replay.tolist(),
            elapsed_seconds=time.monotonic()-started, **judgement))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--task", required=True, choices=TASKS)
    args = parser.parse_args()
    cfg, out = config(args.config)
    score(cfg, out, args.config, args.task)


if __name__ == "__main__":
    main()
