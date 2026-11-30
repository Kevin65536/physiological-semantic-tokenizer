"""Export frozen public-panel measurements and reader traces for the A–G atlas."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run_all_channel_span as native
import run_expanded_typed_span as expanded
from src.data.dual_component_tokenizer import base_tokenizer_batch, base_tokenizer_training_data
from src.foundation.all_channel_span import NativeSpanReader, masked_wave
from src.foundation.typed_span import view_codes
from src.tokenizers.dual_component_tokenizer import build_base_tokenizer
from src.utils.io import save_npz_atomic

PARENT = expanded.OUT
ALIGNED = PARENT.parents[1] / "single_vq_aligned/20261126_v1"
DEFAULT = PARENT / "physiology_atlas_20261130_v1"
BRANCH = ("EEG-S", "EEG-O", "Hb-S", "Hb-O")
read = native.base.read


def roster(seed):
    summary = read(PARENT / "summary.json")
    meta = pd.read_csv(PARENT / "events.csv")
    if (
        summary["status"] != "completed"
        or set(meta.split) != {"train", "validation"}
        or meta.id.duplicated().any()
        or meta.groupby(["dataset", "subject"]).split.nunique().max() != 1
    ):
        raise ValueError("expected completed, disjoint public event ledger")
    fit = PARENT / "fits" / f"joint_{seed}"
    with np.load(fit / "tokens.npz") as data:
        np.testing.assert_array_equal(data["events"], meta.id)
        ids = data["ids"]
    with np.load(fit / "families.npz") as data:
        maps = [data[f"stream{i}"] for i in range(4)]
    if ids.shape != (len(meta), 4, 4, 15) or any(
        ids[:, b].max() >= len(m) or m.max() > 7 for b, m in enumerate(maps)
    ):
        raise ValueError("unexpected emitted IDs or family assignments")
    return meta, ids, maps


def models(seed, device):
    fit = PARENT / "fits" / f"joint_{seed}"
    status = read(fit / "done.json")
    checkpoint = native.OUT / f"seed_{seed}"
    if (status["status"], status["arm"], status["seed"], status["steps"]) != (
        "completed",
        "joint",
        seed,
        1536,
    ):
        raise ValueError("incomplete tokenizer")
    nets = []
    for mod in ("eeg", "hb"):
        cfg = read(ALIGNED / mod / "resolved_config.json")
        nets.append(build_base_tokenizer(cfg["training"], cfg["task"], single_id_spectrum=mod == "eeg"))
    joint = native.base.Model("joint", nets)
    joint.load_state_dict(torch.load(fit / "weights.pt", map_location="cpu", weights_only=True))
    geometry = native.CFG["geometry"]
    model = NativeSpanReader(
        native.base.SIZES,
        96,
        native.base.P["paths"]["support_seconds"],
        geometry["neighbors"],
        geometry["maximum_unit_chord"],
    )
    ck = torch.load(checkpoint / "checkpoint.pt", map_location="cpu", weights_only=True)
    if (ck["step"], ck["seed"], read(checkpoint / "summary.json")["status"]) != (1536, seed, "completed"):
        raise ValueError("reader identity mismatch")
    model.load_state_dict(ck["reader"])
    return joint.nets.eval().to(device), model.eval().to(device), status["gains"]


def numpy(t):
    return t.detach().cpu().numpy()


def waveform_features(x, mod):
    """Final feature axis. Hb retains both slopes, in input units per second."""
    rms = x.square().mean(-1).sqrt()
    if mod:
        colors = x.unflatten(-1, (20, 2))
        t = torch.arange(20, device=x.device, dtype=x.dtype) / 10 - 0.95
        slope = (colors * t[:, None]).sum(-2) / t.square().sum()
        return torch.cat((rms[..., None], slope), -1)
    window = torch.hann_window(400, device=x.device)
    power = torch.fft.rfft((x - x.mean(-1, keepdim=True)) * window).abs().square() / (
        200 * window.square().sum()
    )
    alpha = power[..., 16:27].sum(-1)  # 2 * delta_f = 1
    peak = (power[..., 4:81].argmax(-1) + 4) * 0.5
    return torch.stack((rms, alpha, peak), -1)


def decode(net, ids):
    return net.decode_ids({b: ix.reshape(-1, 15).long() for b, ix in zip("SO", ids)})


def inspect_event(nets, reader, fields, site, out):
    raw, valid, xyz, xy = fields
    full = [view_codes(net, masked_wave(x, v, m)) for m, (net, x, v) in enumerate(zip(nets, raw, valid))]
    codes = [part[0] for part in full]
    tensors = {}
    for m in range(2):
        q = site[m]
        hidden = valid[m].clone()
        hidden[:] = False
        hidden[..., 5 : 5 + (3, 6)[m]] = valid[m][..., 5 : 5 + (3, 6)[m]]
        maskcodes = list(codes)
        masked = view_codes(nets[m], masked_wave(raw[m], valid[m] & ~hidden, m))
        maskcodes[m] = masked[0]
        trace = {}
        state = reader.encode_target(maskcodes, xyz, xy, valid, hidden, m, trace=trace)
        visible = reader.encode_target(codes, xyz, xy, valid, torch.zeros_like(hidden), m)
        # Move actual source codes while holding time/site embeddings and edge masks fixed.
        shifted = list(maskcodes)
        shifted[1 - m] = [t.roll(2, dims=2) for t in codes[1 - m]]
        ts = {}
        reader.encode_target(shifted, xyz, xy, valid, hidden, m, trace=ts)
        edited = [x.clone() for x in raw]
        src = 1 - m
        k = site[src]
        edited[src][:, k, 6] *= 0.95
        changed = view_codes(nets[src], masked_wave(edited[src], valid[src], src))
        perturbed = list(maskcodes)
        perturbed[src] = changed[0]
        near = reader.encode_target(perturbed, xyz, xy, valid, hidden, m)
        edited[src] = raw[src].clone()
        edited[src][:, k, [5, 6]] = raw[src][:, k, [6, 5]]
        swapped = list(maskcodes)
        swapped[src] = view_codes(nets[src], masked_wave(edited[src], valid[src], src))[0]
        swap = reader.encode_target(swapped, xyz, xy, valid, hidden, m)
        pred = []
        for b in range(2):
            stream = 2 * m + b
            prefix = str(stream)
            logits = reader.output[stream](state[b])
            prob, top = logits[0, q].softmax(-1).topk(5)
            clean_id = full[m][1][b][0, q]
            # Visible positions use only IDs obtained on the masked input.
            pred.append(torch.where(hidden[0, q], top[:, 0], masked[1][b][0, q]))
            tensors.update(
                {
                    prefix + key: numpy(t)
                    for key, t in {
                        "true": clean_id,
                        "top": top,
                        "prob": prob,
                        "visible": visible[b][0, q],
                        "book": codes[m][b][0, q],
                        "time": trace[stream, "temporal"][0, q],
                        "space": trace[stream, "spatial"][0, q],
                        "final": state[b][0, q],
                        "mask": hidden[0, q],
                        "state_delta": (near[b] - state[b]).norm(dim=-1)[0],
                        "source_id_delta": (changed[1][b] != full[src][1][b])[0],
                        "source_code_delta": (changed[0][b] - codes[src][b]).norm(dim=-1)[0],
                        "near_id": reader.output[stream](near[b]).argmax(-1)[0],
                        "base_id": logits.argmax(-1)[0],
                        "swap_id": reader.output[stream](swap[b]).argmax(-1)[0, q],
                        "swap_state": swap[b][0, q],
                        "valid": valid[m][0],
                        "src_valid": valid[src][0],
                    }.items()
                }
            )
            for a in range(2):
                trace_path = trace[stream, a]
                kpath = prefix + str(a)
                for name in ("weights", "kernel", "allowed", "message_norm", "value_norm", "indices"):
                    tensors[kpath + name] = numpy(trace_path[name][0, q])
                tensors[kpath + "shift"] = numpy(ts[stream, a]["weights"][0, q])
                tensors[kpath + "gate"] = numpy(trace_path["gate"])
        tensors[f"wave{m}"] = numpy(masked_wave(raw[m], valid[m], m)[0, q])
        tensors[f"completion{m}"] = numpy(decode(nets[m], pred)["sum"][0])
        tensors[f"shown{m}"] = numpy(masked_wave(raw[m], valid[m] & ~hidden, m)[0, q])
        tensors[f"site{m}"] = np.asarray(q)
    np.savez_compressed(out, **tensors)


@torch.inference_mode()
def export(args):
    expanded.check()
    native.check()
    seed, device = args.seed, args.device
    meta, ids, maps = roster(seed)
    nets, reader, gains = models(seed, device)
    folder = args.output / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    chosen = meta[meta.split.eq("validation")].groupby(["task", "subject"], sort=False).head(1).index
    books = {str(i): numpy(nets[i // 2].branches["SO"[i % 2]]["quantizer"].codebook) for i in range(4)}
    np.savez(folder / "books.npz", **books)
    # The full retained dictionary table covers both seeds; dense phenotype replay is seed 17.
    if seed == 43:
        selected = set(chosen)
    else:
        selected = set(meta.index)
    arrays = {}
    if seed == 17 and not args.pilot:
        for m, d in enumerate((400, 40)):
            for key in ("x", "S", "O"):
                arrays[m, key] = np.lib.format.open_memmap(
                    folder / f"{m}{key}.npy", mode="w+", dtype="f4", shape=(len(meta), 4, 15, d)
                )
        arrays["scale"] = np.lib.format.open_memmap(
            folder / "scale.npy", mode="w+", dtype="f4", shape=(len(meta), 2, 4)
        )
    start = time.monotonic()
    native_files = []
    for split in ("train", "validation"):
        idx = np.flatnonzero(meta.split == split)
        selected_local = [i for i, j in enumerate(idx) if j in selected]
        if args.pilot:
            selected_local = selected_local[:2]
        if not selected_local:
            continue
        panel = native.Panel(split, gains)
        np.testing.assert_array_equal(meta.id.to_numpy()[idx], panel.meta.id)
        batches = [selected_local[j : j + 4] for j in range(0, len(selected_local), 4)]
        for fields, indices in native.loader(panel, batches, args.workers):
            raw, valid, xyz, xy = native.to_device(fields, device)
            ix = idx[indices]
            for m in range(2):
                allwave = masked_wave(raw[m], valid[m], m)
                sites = []
                for i, j in zip(indices, ix):
                    row = meta.iloc[j]
                    layout = panel.layouts[panel.reader.samples[panel.index[i]]["join_key"]]
                    sites.append([layout["names"][m].index(n) for n in expanded.CFG["sites"][row.task][m]])
                    if arrays:
                        arrays["scale"][j, m] = layout["scales"][m][sites[-1]] / (gains[row.task] if m else 1)
                n = torch.arange(len(ix), device=device)[:, None]
                pick = torch.as_tensor(sites, device=device)
                if not valid[m][n, pick].all():
                    raise ValueError("lost admitted paired site")
                paired_wave = allwave[n, pick]
                retained = [
                    torch.as_tensor(ids[ix, 2 * m + b].astype("int64"), device=device) for b in range(2)
                ]
                decoded = decode(nets[m], retained)
                if arrays:
                    arrays[m, "x"][ix] = numpy(paired_wave)
                    for b in "SO":
                        arrays[m, b][ix] = numpy(decoded[b].reshape_as(paired_wave))
                if split == "validation" and (seed == 17 or args.pilot):
                    _, native_ids = view_codes(nets[m], allwave)
                    actual = torch.stack(native_ids, 1)
                    # GE kernels/rounding may change a boundary tie. Retained IDs own panel semantics.
                    native_dec = decode(nets[m], native_ids)["sum"].reshape_as(allwave)
                    feat = waveform_features(allwave, m)
                    deco = waveform_features(native_dec, m)
                    for k, (i, j) in enumerate(zip(indices, ix)):
                        layout = panel.layouts[panel.reader.samples[panel.index[i]]["join_key"]]
                        size = len(layout["names"][m])
                        sl = (k, slice(0, size))
                        path = folder / f"native_{j}_{m}.npz"
                        np.savez_compressed(
                            path,
                            ids=numpy(actual[k, :, :size]).astype("uint16"),
                            valid=numpy(valid[m][sl]),
                            names=layout["names"][m],
                            xy=layout["xy"][m],
                            xyz=layout["xyz"][m],
                            scale=layout["scales"][m] / (gains[meta.iloc[j].task] if m else 1),
                            obs=numpy(feat[sl]),
                            dec=numpy(deco[sl]),
                            paired_sites=sites[k],
                        )
                        native_files.append(path.name)
            for k, j in enumerate(ix):
                if j in chosen or (args.pilot and k == 0):
                    sub = [[t[k : k + 1] for t in pair] for pair in (raw, valid, xyz, xy)]
                    row = meta.iloc[j]
                    lay = panel.layouts[panel.reader.samples[panel.index[indices[k]]]["join_key"]]
                    pair = [lay["names"][m].index(expanded.CFG["sites"][row.task][m][0]) for m in range(2)]
                    inspect_event(nets, reader, sub, pair, folder / f"reader_{j}.npz")
            if indices[-1] % 200 < 4:
                print(split, indices[-1], round(time.monotonic() - start, 1), flush=True)
    if seed == 17 and not args.pilot:
        teachers(args, nets, folder)
    native.base.save(
        folder / "complete.json",
        dict(
            seed=seed,
            seconds=time.monotonic() - start,
            pilot=args.pilot,
            seed_events=len(selected),
            native_files=len(native_files),
            workers=args.workers,
            device=device,
        ),
    )


def teachers(args, nets, folder):
    cfg = read(ALIGNED / "eeg/resolved_config.json")["training"]
    manifest, scales, _, _ = base_tokenizer_training_data(cfg, args.data_root, recorded_root=args.data_root)
    rows = manifest["rows"]
    lookup = {(r["parent"], r["modality"]): i for i, r in enumerate(rows)}
    index = []
    for task in expanded.GROUPS:
        anchors = pd.read_csv(PARENT / f"{task}_anchors.csv")
        # Equal-case illustration: first eligible anchor per development participant/task.
        for a in anchors[anchors.split.eq("validation")].groupby("subject", sort=True).head(1).itertuples():
            for m, mod in enumerate(("eeg", "hb")):
                i = lookup[a.parent, mod]
                r = rows[i]
                names = expanded.CFG["sites"][task][m]
                pos = [r["positions"].index(n) for n in names]
                if (r["split"], r["subject"]) != ("validation", a.subject):
                    raise ValueError("anchor identity drift")
                batch = base_tokenizer_batch(rows, [(i, a.offset, p) for p in pos], scales)
                if not batch["mask"].all():
                    raise ValueError("invalid teacher support")
                wave = torch.as_tensor(batch["x"], device=args.device, dtype=torch.float32)
                result = nets[m](wave)
                fields = {k: batch[k] for k in ("x", "s", "o")}
                for b in "SO":
                    fields[b] = numpy(result[b])
                    fields["id" + b] = numpy(result["ids"][b])
                support = {v["start_s"]: set(v["positions"]) for v in r["inputs"]["score"]}
                for direction in (-1, 1):
                    adj = a.offset + 30 * direction
                    if not set(pos) <= support.get(adj, set()):
                        continue
                    nearby = base_tokenizer_batch(rows, [(i, adj, p) for p in pos], scales)
                    if not nearby["mask"].all():
                        continue
                    y = torch.as_tensor(nearby["x"], device=wave.device, dtype=wave.dtype)
                    shifted = (
                        torch.cat((y[:, -1:], wave[:, :-1]), 1)
                        if direction < 0
                        else torch.cat((wave[:, 1:], y[:, :1]), 1)
                    )
                    new = nets[m](shifted)
                    for b in "SO":
                        fields[f"shift{direction}{b}"] = numpy(new["ids"][b])
                        book = nets[m].branches[b]["quantizer"]
                        for prefix, res in (("orig", result), ("new", new)):
                            z = res["latent"][b]
                            code = book.get_embedding(res["ids"][b])
                            distance = (
                                1 - torch.nn.functional.cosine_similarity(z, code, dim=-1)
                                if book.assignment == "cosine"
                                else (z - code).norm(dim=-1)
                            )
                            fields[f"{prefix}{direction}{b}"] = numpy(distance)
                key = f"teacher_{len(index)}.npz"
                np.savez_compressed(folder / key, **fields)
                index.append(
                    dict(
                        file=key,
                        task=task,
                        subject=a.subject,
                        mod=m,
                        parent=a.parent,
                        offset=a.offset,
                        names="|".join(names),
                    )
                )
    pd.DataFrame(index).to_csv(folder / "teacher.csv", index=False)


@torch.inference_mode()
def context_population(args):
    """Visible, unmasked states at paired site 0 for every development event."""
    native.check()
    meta, _, _ = roster(args.seed)
    nets, reader, gains = models(args.seed, args.device)
    folder = args.output / f"seed_{args.seed}"
    completed = read(folder / "complete.json")
    if completed["pilot"] or completed["seed"] != args.seed:
        raise ValueError("population states require the matching completed export")
    if (folder / "context.npz").exists():
        raise FileExistsError("choose a fresh context export")
    panel = native.Panel("validation", gains)
    events = np.flatnonzero(meta.split == "validation")
    np.testing.assert_array_equal(panel.meta.id, meta.id.to_numpy()[events])
    states = []
    ids = []
    batches = [list(range(j, min(j + 4, len(panel)))) for j in range(0, len(panel), 4)]
    for fields, ix in native.loader(panel, batches, args.workers):
        raw, valid, xyz, xy = native.to_device(fields, args.device)
        enc = [view_codes(nets[m], masked_wave(raw[m], valid[m], m)) for m in range(2)]
        outputs, labels = [], []
        for m in range(2):
            site = [
                panel.layouts[panel.reader.samples[panel.index[i]]["join_key"]]["names"][m].index(
                    expanded.CFG["sites"][panel.meta.iloc[i].task][m][0]
                )
                for i in ix
            ]
            local = torch.arange(len(ix), device=args.device)
            result = reader.encode_target([v[0] for v in enc], xyz, xy, valid, torch.zeros_like(valid[m]), m)
            for b in range(2):
                outputs.append(numpy(result[b][local, site]))
                labels.append(numpy(enc[m][1][b][local, site]))
        states.append(np.stack(outputs, 1))
        ids.append(np.stack(labels, 1))
    save_npz_atomic(
        folder / "context.npz",
        events=events,
        states=np.concatenate(states),
        ids=np.concatenate(ids).astype("uint16"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT / "replay")
    parser.add_argument("--seed", type=int, choices=(17, 43), default=17)
    parser.add_argument(
        "--data-root", type=Path, default=expanded.ROOT, help="Repository holding the verified G0 cache"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()
    (context_population if args.context else export)(args)
