"""Check the exact support and deterministic local fit for a larger EEG-S vocabulary."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
import yaml

from evaluate_four_stream_eeg_s_shortlist import code_rows, decoded_metrics, fit_head, guard
from evaluate_four_stream_readout_capacity import save_array
from run_dual_component_tokenizer import owner_lock
from score_single_vq_spectral_location import supported_ids
from train_four_stream_eeg_hard_attributes import anchors, batches
import retrain_single_vq_aligned as aligned
import run_single_vq_spectral_location as spectrum
import train_fixed_span_reader as fixed
from src.data.dual_component_tokenizer import base_tokenizer_training_data
from src.foundation.eeg_s_shortlist import measured_bands
from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer
from src.tokenizers.science_ablations import new_book
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = fixed.ROOT
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_eeg_s_capacity_v5.yaml"


def contract(path):
    cfg = yaml.safe_load(path.read_text())
    method = cfg["book"]
    out = (ROOT / cfg["output"]).resolve()
    version = ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v2"
    if (cfg["scope"] != fixed.CFG["scope"] or cfg["parent_seed"] != 17
            or cfg["fit_support"] != ["mental_arithmetic", "wg", "nback"]
            or cfg["interface"] != dict(sites=4, slots=15, seconds_per_slot=2,
                                        eeg_samples=400, latent_dimension=128)
            or method["sizes"] != [8192, 16384] or method["seeds"] != [1201, 1217]
            or method["lloyd_passes"] != 8 or method["chunk_patches"] != 1024
            or not out.is_relative_to(version) or len(out.relative_to(version).parts) != 1):
        raise ValueError("fixed-public K-only design contract changed")
    return cfg, out


def merge(parts):
    groups = defaultdict(set)
    for part in parts:
        for identity, starts in part.items():
            groups[identity].update(starts)
    return groups


def patch_support(groups, sizes, min_patches):
    """Maximal nonoverlapping 400-sample intervals on each original sensor clock."""
    people = defaultdict(int)
    for identity, grid in groups.items():
        previous_end = -1
        for start in sorted(grid):
            if start >= previous_end:
                previous_end = start + 400
                people[identity[:2]] += 1
    patches = sum(people.values())
    return dict(
        unique_starts=sum(map(len, groups.values())), nonoverlapping_patches=patches,
        people=len(people), smallest_person_patch_count=min(people.values()),
        largest_person_patch_count=max(people.values()),
        maximal_supported_id_fraction={size: min(1., (patches // min_patches) / size) for size in sizes},
    )


def support(cfg):
    """Use the owning ledger and G0 metadata only. No signal arrays are opened."""
    settings, _ = aligned.settings("eeg")
    data, _, _, _ = base_tokenizer_training_data(settings, ROOT, recorded_root=spectrum.PLAN["recorded_root"])
    train = {r["parent"]: r for r in data["rows"] if r["split"] == "train" and r["modality"] == "eeg"}
    anchors, task_events = {}, {}
    for task in cfg["fit_support"]:
        meta = pd.read_csv(fixed.PARENT / f"{task}_anchors.csv")
        eeg_sites = fixed.expanded.CFG["sites"][task][0]
        groups = defaultdict(set)
        for entry in meta.loc[meta.split.eq("train")].itertuples():
            source = train[entry.parent]
            if source["subject"] != entry.subject:
                raise ValueError("anchor parent and ledger person differ")
            requested = {source["positions"].index(site) for site in eeg_sites}
            if not all(any(v["start_s"] == entry.offset and requested <= set(v["positions"])
                           for v in source["inputs"][role]) for role in ("train", "score")):
                continue
            origin = round(source["native_start_sample"] * 200 / source["native_rate_hz"]) + entry.offset*200
            for site in eeg_sites:
                key = source["dataset"], source["subject"], source["record"], site
                groups[key].update(origin + 400*q for q in range(15))
        anchors[task] = groups
    meta = fixed.ledger()
    for task, events in meta.loc[meta.split.eq("train")].groupby("task"):
        groups = defaultdict(set)
        for event in events.itertuples():
            origin = round(event.eeg_start * 200)
            for site in fixed.expanded.CFG["sites"][task][0]:
                key = event.dataset, event.subject, event.record, site
                groups[key].update(origin + 400*q for q in range(15))
        task_events[task] = groups
    sets = {
        **{f"v3_{task}": groups for task, groups in anchors.items()},
        **{f"event_{task}": groups for task, groups in task_events.items()},
        "v3_ma_wg": merge([anchors[task] for task in ("mental_arithmetic", "wg")]),
        "all_v3_anchors": merge(anchors.values()),
        "all_event_windows": merge(task_events.values()),
        "union_events_and_v3": merge([*anchors.values(), *task_events.values()]),
    }
    summary = {key: patch_support(groups, cfg["book"]["sizes"], cfg["guardrails"]["support"]["min_train_patches"])
               for key, groups in sets.items()}
    anchor_people = defaultdict(int)
    for key, starts in sets["all_v3_anchors"].items():
        anchor_people[key[:2]] += len(starts)
    if sum(anchor_people.values()) != summary["all_v3_anchors"]["nonoverlapping_patches"]:
        raise ValueError("full G0 bound requires verified disjoint physical support")
    per_person = sorted(anchor_people)
    # Passing one stub per patch reproduces the score's group-balanced sample counts without reading arrays.
    meta = pd.DataFrame([(j, p) for j, p in enumerate(per_person) for _ in range(anchor_people[p])],
                        columns=["group", "unused"])
    fits = [dict(fit_patches=len(a), held_patches=len(b), fit_people=meta.group.iloc[a].nunique(),
                 held_people=meta.group.iloc[b].nunique(),
                 maximal_16384_supported_fraction=(len(a)//10)/16384)
            for a, b in GroupKFold(cfg["screen"]["subject_folds"]).split(meta, groups=meta.group)]
    return dict(status="metadata_only", panel=fixed.panel_identity(), g0_plan=data["plan_identity"], results=summary,
                matched_fit_folds=fits,
                interpretation="Upper bound on supported word types by patch count before the distinct-person minimum. "
                               "Held-person weighted token coverage needs realized assignments.")


@torch.inference_mode()
def nearest(x, centers, batch):
    """Exact ordinary squared Euclidean hard labels without allocating a posterior."""
    norms = centers.square().sum(-1)
    labels = []
    for block in x.split(batch):
        query = block @ centers.T
        query.mul_(-2).add_(block.square().sum(-1, keepdim=True)).add_(norms)
        labels.append(query.argmin(dim=-1))
    return torch.cat(labels)


@torch.inference_mode()
def fit_book(x, count, seed, passes, batch):
    if x.ndim != 2 or not torch.isfinite(x).all() or x.dtype != torch.float32 or x.device.type != "cpu":
        raise ValueError("complete CPU float32 fit-only patch vectors required")
    pool = torch.unique(x, dim=0)
    if len(pool) < count:
        raise ValueError("not enough distinct fit vectors for the declared vocabulary")
    generator = torch.Generator().manual_seed(seed)
    initial = torch.randperm(len(pool), generator=generator)[:count]
    centers = pool[initial].clone()
    for _ in range(passes):
        labels = nearest(x, centers, batch)
        usage = torch.bincount(labels, minlength=count)
        sums = torch.zeros_like(centers).index_add_(0, labels, x)
        active = usage > 0
        centers[active] = sums[active] / usage[active, None]
    return centers


@torch.inference_mode()
def replace_s_book(net, centers):
    """Install only the new prototype table and its size-bearing state."""
    old = net.branches["S"]["quantizer"]
    if centers.ndim != 2 or centers.shape[1] != old.embedding_dim or not torch.isfinite(centers).all():
        raise ValueError("identical latent coordinates and finite centers required")
    book = new_book(old, len(centers)).to(old.codebook.device)
    book.codebook.copy_(centers)
    book.ema_count.fill_(1)
    book.ema_sum.copy_(centers)
    book.initialized.fill_(True)
    net.branches["S"]["quantizer"] = book.eval().requires_grad_(False)
    return book


def synthetic():
    torch.set_num_threads(2)
    torch.manual_seed(23)
    d = 128
    gen = torch.Generator().manual_seed(31)
    distinct = torch.zeros(8, d)
    distinct[:, :8] = 10 * torch.eye(8)
    train = distinct.repeat_interleave(18, dim=0)
    test = distinct + .05*torch.randn(distinct.shape, generator=gen)
    comparisons = {}
    for seed in (1201, 1217):
        losses = []
        for k in (4, 8):
            proto = fit_book(train, k, seed, passes=4, batch=9)
            verify = fit_book(train, k, seed, passes=4, batch=40)
            torch.testing.assert_close(verify, proto, rtol=0, atol=0)
            match = nearest(test, proto, 3)
            losses.append(float((proto[match]-test).square().mean()))
        assert losses[1] < losses[0]
        comparisons[seed] = losses
    net = GlobalLatentComponentTokenizer(dict(input_dim=400, patches=15, width=8, latent_dim=d,
        heads=2, encoder_layers=1, decoder_layers=1, geometry_each_forward=False), codebook_size=4).eval()
    for name in "SO":
        net.branches[name]["quantizer"].initialized.fill_(True)
    before = {key: value.clone() for key, value in net.state_dict().items()}
    new = replace_s_book(net, fit_book(train, 8, seed=1201, passes=4, batch=13))
    with torch.inference_mode():
        second = net.state_dict()
        assert all(torch.equal(value, second[k]) for k, value in before.items()
                   if not k.startswith("branches.S.quantizer."))
        wave = torch.randn(2, 15, 400, generator=gen)
        out = net(wave)
        vectors = out["latent"]["S"]
        labels = nearest(vectors.flatten(0, 1), new.codebook, 7).reshape_as(out["ids"]["S"])
        assert torch.equal(labels, out["ids"]["S"])
        restored = net.decode_ids(out["ids"])
        torch.testing.assert_close(restored["sum"], out["sum"], rtol=0, atol=0)
    return dict(status="passed", errors_by_seed=comparisons, actual_d=d,
                only_s_prototypes_replaced=True, nearest_and_shared_voltage_exact=True)


BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
READOUT_RIDGE = 0.01
BASE = "original"


def signature(path, cfg, g0):
    return dict(panel=fixed.panel_identity(), g0_plan=g0, config_sha256=file_sha256(path),
                source_sha256=file_sha256(Path(__file__)), tasks=cfg["fit_support"])


@torch.inference_mode()
def prepare_screen(cfg, path, out):
    folder = out / "screen" / "prepared"
    with owner_lock(folder):
        source = support(cfg)
        stamp = signature(path, cfg, source["g0_plan"])
        status = folder / "done.json"
        if status.is_file():
            prior = json.loads(status.read_text())
            if prior["identity"] != stamp:
                raise ValueError("prepared screening data identity changed")
            return prior
        t0 = time.monotonic()
        panel, plan_id = anchors(dict(cfg, tasks=cfg["fit_support"]), "train")
        if plan_id != source["g0_plan"]:
            raise ValueError("training anchors differ from checked G0 metadata")
        model = fixed.load_parent(cfg["parent_seed"]).nets[0]
        assignment = [model.branches[b]["quantizer"] for b in "SO"]
        if any(q.training or q.assignment != "euclidean" or q.normalize_latents or not bool(q.initialized)
               for q in assignment):
            raise ValueError("frozen Euclidean parent required")
        layouts = {}
        for task, part in panel.items():
            meta = part["events"]
            wave = part["wave"]["x"]
            valid = source["results"][f"v3_{task}"]["nonoverlapping_patches"]
            if (not meta.split.eq("train").all() or len(wave) * 15 != valid
                    or not torch.isfinite(wave).all() or part["excluded"]):
                raise ValueError("training data do not match the disjoint v3 support")
            destination = folder / task
            destination.mkdir(parents=True, exist_ok=True)
            values, labels = [], []
            for sub in batches(part, 32):
                latent = model.encode_continuous(wave[sub])
                values.append(latent["S"].cpu().numpy())
                labels.append(torch.stack([q(latent[b]).hard_ids for b, q in zip("SO", assignment, strict=True)],
                                          dim=1).cpu().numpy().astype(np.uint16))
            arrays = dict(
                latent=np.concatenate(values), exact_parent_ids=np.concatenate(labels),
                measured=measured_bands(wave, part["scale"], BANDS).numpy(),
                scale=part["scale"].numpy(), **{key: v.numpy() for key, v in part["wave"].items()},
            )
            for name, values in arrays.items():
                save_array(destination / f"{name}.npy", values)
            meta.to_csv(destination / "events.csv", index=False)
            layouts[task] = dict(sites=len(wave), patches=valid, people=int(meta.subject.nunique()))
            print(f"prepared {task}: {valid} independent site-patches after {time.monotonic()-t0:.1f}s", flush=True)
        data = dict(status="completed", identity=stamp, anchor_support=layouts, physical_scope="train only",
                    elapsed_s=time.monotonic()-t0)
        write_json(status, data)
        return data


def load_prepared(prepared, cfg):
    arrays, metas, counts = {}, [], [0]
    for task in cfg["fit_support"]:
        folder = prepared / task
        meta = pd.read_csv(folder / "events.csv")
        if not meta.split.eq("train").all():
            raise ValueError("training arrays must stay inside the verified train partition")
        site = meta.loc[meta.index.repeat(4)].reset_index(drop=True)
        site["position"] = np.tile(fixed.expanded.CFG["sites"][task][0], len(meta))
        metas.append(site)
        counts.append(counts[-1]+len(site))
        fields = ["latent", "exact_parent_ids", "measured", "scale", "x", "s", "vx", "vs", "vo",
                  "dvx", "dvs", "dvo"]
        # mmap mode=c retains file-backed reads and protects source from updates.
        arrays[task] = {k: torch.from_numpy(np.load(folder / f"{k}.npy", mmap_mode="c", allow_pickle=False))
                        for k in fields}
        if any(len(value) != len(site) for value in arrays[task].values()):
            raise ValueError("training arrays and identities differ")
    return arrays, pd.concat(metas, ignore_index=True), counts


def summarize_usage(ids, mask, supported):
    counts = np.bincount(ids[mask].reshape(-1), minlength=len(supported))
    cells = counts[counts > 0]
    p = cells / cells.sum()
    return dict(patches=int(cells.sum()), active=int(len(cells)), nominal=int(len(supported)),
                fraction_active=float(len(cells)/len(supported)),
                perplexity=float(np.exp(-(p*np.log(p)).sum())),
                supported_word_fraction=float(supported.mean()),
                supported_token_fraction=float(supported[ids[mask]].mean()))


@torch.inference_mode()
def score_case(cfg, folder, case, k, seed):
    torch.set_num_threads(cfg["book"]["threads_per_arm"])
    run = folder / case
    with owner_lock(run):
        complete = run / "done.json"
        prepared_sha = file_sha256(folder / "prepared" / "done.json")
        if complete.is_file():
            record = json.loads(complete.read_text())
            if record["prepared_sha256"] != prepared_sha or record["case"] != case:
                raise ValueError("completed K case differs from the prepared panel")
            return case
        timer = time.monotonic()
        arrays, site, counts = load_prepared(folder / "prepared", cfg)
        latent = torch.cat([v["latent"] for v in arrays.values()])
        parent = torch.cat([v["exact_parent_ids"].to(torch.int64) for v in arrays.values()])
        groups = pd.factorize(site.dataset + "|" + site.subject, sort=True)[0]
        if len(latent) * 15 != 105420 or latent.shape[1:] != (15, 128) or len(np.unique(groups)) != 29:
            raise ValueError("unexpected disjoint latent or training count")
        model = fixed.load_parent(cfg["parent_seed"]).nets[0]
        books = [model.branches[b]["quantizer"].codebook for b in "SO"]
        profile, predictions, centroids, fold_rows = [], [], {}, []
        for fold, (fit, held) in enumerate(GroupKFold(cfg["screen"]["subject_folds"]).split(site, groups=groups)):
            if set(groups[fit]) & set(groups[held]):
                raise ValueError("K fit people overlap held people")
            ids = parent.clone()
            if case != BASE:
                prototype = fit_book(latent[fit].flatten(0, 1), k, seed, cfg["book"]["lloyd_passes"],
                                     cfg["book"]["chunk_patches"])
                book = replace_s_book(model, prototype)
                books[0] = book.codebook
                ids[:, 0] = nearest(latent.flatten(0, 1), prototype, cfg["book"]["chunk_patches"]).reshape(len(ids), 15)
                centroids[f"fold_{fold}"] = prototype.numpy()
            if not torch.equal(ids[:, 1], parent[:, 1]):
                raise ValueError("frozen EEG-O assignments were altered")
            support = []
            as_numpy = ids.numpy()
            for j, book in enumerate(books):
                support.append(supported_ids(as_numpy[fit, j].ravel(), np.repeat(groups[fit], 15),
                                             len(book), cfg["guardrails"]["support"]))
                for role, subset in (("fit", fit), ("held", held)):
                    profile.append(dict(fold=fold, branch="SO"[j], role=role,
                                        **summarize_usage(as_numpy[:, j], subset, support[-1])))
            for i, (task, part) in enumerate(arrays.items()):
                if task == "nback":
                    continue
                start, end = counts[i:i+2]
                role_fit = fit[(fit >= start) & (fit < end)]-start
                role_held = held[(held >= start) & (held < end)]-start
                signal = part["measured"]
                target = as_numpy[start:end]
                task_ids = ids[start:end]
                model_readout = fit_head(books, task_ids, signal, role_fit, READOUT_RIDGE, 1.)
                guess = (code_rows(books, task_ids[role_held]) @ model_readout.weights + model_readout.bias)
                error = guess*model_readout.sd + model_readout.mean - signal[role_held]
                norm = (error / model_readout.sd).square()
                fit_wave_data = dict(scale=part["scale"], wave={a: part[a] for a in
                    ("x", "s", "vx", "vs", "vo", "dvx", "dvs", "dvo")})
                wave = decoded_metrics(model, fit_wave_data, task_ids, role_held, 32)
                anchor = site.iloc[start + role_held].reset_index(drop=True)
                for key in ("dataset", "subject", "parent", "record", "offset", "position"):
                    wave[key] = anchor[key]
                for b, band in enumerate(("delta", "theta", "alpha", "beta", "gamma")):
                    wave[f"{band}_nmse"] = norm[..., b].mean(1).numpy()
                    wave[f"{band}_bias_db"] = error[..., b].mean(1).numpy()
                wave["alpha_rms_db"] = error[..., 2].square().mean(1).sqrt().numpy()
                wave["coverage_S"] = support[0][target[role_held, 0]].mean(axis=-1)
                wave["coverage_O"] = support[1][target[role_held, 1]].mean(axis=-1)
                wave["changed_s_fraction"] = (task_ids[role_held, 0] != parent[start+role_held, 0]).float().mean(1).numpy()
                predictions.append(wave.assign(case=case, fold=fold, task=task))
            print(f"{case} fold={fold} fit={len(fit)*15} elapsed={time.monotonic()-timer:.1f}s", flush=True)
            subjects = site.iloc[fit][["dataset", "subject"]].drop_duplicates().sort_values(["dataset", "subject"])
            fold_rows.append(dict(fold=fold, fit_patches=len(fit)*15, held_patches=len(held)*15,
                                  fit_people=subjects.values.tolist(), fit_indices=fit, held_indices=held))
        scored = pd.concat(predictions, ignore_index=True)
        if not np.isfinite(scored.select_dtypes("number").to_numpy()).all():
            raise ValueError("nonfinite held-training metrics")
        fields = ["case", "task", "dataset", "subject"]
        per_person = scored.drop(columns=["offset", "fold"]).groupby(fields, as_index=False).mean(numeric_only=True)
        scored.to_csv(run / "anchor_sites.csv.gz", index=False)
        per_person.to_csv(run / "people.csv", index=False)
        pd.DataFrame(profile).to_csv(run / "vocabulary.csv", index=False)
        save_npz_atomic(run / "fit_support.npz", **{f"fold_{r['fold']}_{key}": r[key] for r in fold_rows
                                                    for key in ("fit_indices", "held_indices")})
        if centroids:
            save_npz_atomic(run / "fold_centers.npz", **centroids)
        for row in fold_rows:
            row.pop("fit_indices")
            row.pop("held_indices")
        write_json(complete, dict(status="completed", case=case, k=k, seed=seed, folds=fold_rows,
            assignment="single global nearest S code per visible slot, fixed original O",
            prepared_sha256=prepared_sha, support_sha256=file_sha256(run / "fit_support.npz"),
            lloyd_passes=cfg["book"]["lloyd_passes"] if case != BASE else 0,
            fit_readout_ridge=READOUT_RIDGE, elapsed_s=time.monotonic()-timer))
    return case


def compare(candidate, reference, limits):
    index = ["task", "dataset", "subject"]
    paired = candidate.set_index(index).join(reference.set_index(index), how="outer", lsuffix="_candidate",
                                              rsuffix="_reference", validate="one_to_one")
    if paired.isna().any(axis=None):
        raise ValueError("K comparison has unequal held participants")
    paired["alpha_gain"] = paired["alpha_nmse_reference"] - paired["alpha_nmse_candidate"]
    contrasts = {}
    for task, row in paired.groupby(level="task"):
        a = candidate[candidate.task.eq(task)]
        b = reference[reference.task.eq(task)]
        gain = row.alpha_gain
        contrasts[task] = dict(alpha_reduction=float(gain.mean()), positive_people=int((gain > 0).sum()),
                               people=len(gain), positive_fraction=float((gain > 0).mean()),
                               C=guard(a, b, limits))
    return paired, contrasts


def draw_screen(folder, contrasts):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for row, task in enumerate(("mental_arithmetic", "wg")):
        for col, reference in enumerate((8192, BASE)):
            ax = axs[row, col]
            rows = [v for v in contrasts if v["reference"] == reference]
            ticks = np.arange(len(rows))
            gains = [v["tasks"][task]["alpha_reduction"] for v in rows]
            supports = [f"{v['tasks'][task]['positive_people']}/{v['tasks'][task]['people']}" for v in rows]
            ax.bar(ticks, gains, color=["#276a71", "#ad5e25"])
            for t, gain, count in zip(ticks, gains, supports, strict=True):
                ax.annotate(count, (t, gain), xytext=(0, 4 if gain >= 0 else -13), textcoords="offset points",
                            ha="center", color="#222222")
            ax.axhline(.02 if task == "mental_arithmetic" else -.01, color="#222222", lw=.8, ls="--")
            ax.axhline(0, color="#888888", lw=.8)
            ax.set(xticks=ticks, xticklabels=[str(v["seed"]) for v in rows], xlabel="Centroid initialization seed",
                   title=f"{task.replace('_', ' ').title()} vs {reference}", ylabel="Alpha NMSE reduction")
            ax.margins(y=.25)
    fig.suptitle("Held training people, hard 16K EEG-S · labels count positive people")
    fig.savefig(folder / "train_screen.png", dpi=170)
    plt.close(fig)


def finish(cfg, path, folder, prepared, cases):
    with owner_lock(folder):
        artifacts = {name: json.loads((folder / name / "done.json").read_text()) for name, _, _ in cases}
        baseline = artifacts[BASE]
        if any(v["prepared_sha256"] != baseline["prepared_sha256"] or v["folds"] != baseline["folds"]
               or v["support_sha256"] != baseline["support_sha256"] for v in artifacts.values()):
            raise ValueError("not an equal-exposure K comparison")
        stats, rows = [], []
        for seed in cfg["book"]["seeds"]:
            candidate = pd.read_csv(folder / f"k16384_seed{seed}" / "people.csv")
            for reference in (8192, BASE):
                path_ref = BASE if reference == BASE else f"k8192_seed{seed}"
                own = pd.read_csv(folder / path_ref / "people.csv")
                paired, effect = compare(candidate, own, cfg["guardrails"])
                ma, wg = (effect[t] for t in ("mental_arithmetic", "wg"))
                spec = cfg["screen"]
                passed = (ma["alpha_reduction"] >= spec["ma_id_alpha_nmse_reduction_each_fit"]
                          and ma["positive_fraction"] >= spec["positive_people_fraction_each_fit"]
                          and wg["alpha_reduction"] >= -spec["wg_allowed_alpha_nmse_increase"]
                          and ma["C"]["passed"] and wg["C"]["passed"])
                stats.append(dict(seed=seed, reference=reference, passed=passed, tasks=effect))
                rows.append(paired.assign(seed=seed, reference=reference))
        pd.concat(rows).to_csv(folder / "paired_people.csv")
        draw_screen(folder, stats)
        write_json(folder / "summary.json", dict(status="completed", gate_pass=all(v["passed"] for v in stats),
            evidence_scope="held public training people only", assay="MA primary; WG companion",
            preflight=prepared, cases=artifacts, comparisons=stats, launch_identity=prepared["identity"]))
        print(json.dumps(dict(status="completed", gate_pass=all(v["passed"] for v in stats), comparisons=stats)),
              flush=True)


def screen(cfg, path, out):
    torch.set_num_threads(cfg["book"]["threads_per_arm"])
    prepared = prepare_screen(cfg, path, out)
    folder = out / "screen"
    cases = [(BASE, 8192, None), *((f"k{k}_seed{s}", k, s)
             for s in cfg["book"]["seeds"] for k in cfg["book"]["sizes"])]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        running = [pool.submit(score_case, cfg, folder, name, k, seed) for name, k, seed in cases]
        for future in running:
            future.result()
    finish(cfg, path, folder, prepared, cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("command", choices=("metadata", "synthetic", "screen"))
    args = p.parse_args()
    cfg, out = contract(args.config)
    if args.command == "metadata":
        data = support(cfg)
        data.update(config_sha256=file_sha256(args.config), source_sha256=file_sha256(Path(__file__)))
        out.mkdir(exist_ok=True, parents=True)
        write_json(out / "preflight.json", data)
    elif args.command == "synthetic":
        print(json.dumps(synthetic()))
    else:
        screen(cfg, args.config, out)


if __name__ == "__main__":
    main()
