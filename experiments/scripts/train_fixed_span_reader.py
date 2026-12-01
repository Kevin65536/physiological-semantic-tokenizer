"""Public fixed-ID training with raw masks on the four-site expanded panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml

import run_all_channel_span as native
import run_expanded_typed_span as expanded
import run_typed_span as base
from run_dual_component_tokenizer import owner_lock
from src.foundation.all_channel_span import hidden_sites
from src.foundation.fixed_span_reader import PooledSpanReader
from src.foundation.typed_span import TypedSpanReader, observed_view, view_codes
from src.utils.io import file_sha256


BASE_CONFIG = base.CONFIG.with_name("fixed_span_reader_v1.yaml")
CONFIG = BASE_CONFIG
CFG = yaml.safe_load(BASE_CONFIG.read_text())
ROOT = base.ROOT
OUT = ROOT / CFG["output"]
PANEL_DIR = OUT
PARENT = ROOT / CFG["parent"]
TRAIN = CFG["training"]
SPLITS = ("train", "validation")
FAMILIES = ("span", "region", "whole")
ARMS = ("typed", "no_cross", "pooled")
TASKS = tuple(expanded.CFG["tasks"])
MODS = ("eeg", "hb")


def validate():
    expected_arms = {"continuation": ("typed", "no_cross"), "repeat": ARMS}
    variants = expected_arms.keys() & CFG.keys()
    if len(variants) > 1:
        raise ValueError("expected only one reader budget or initialization variant")
    variant = next(iter(variants), None)
    if (CFG["scope"] != dict(splits=list(SPLITS), test="forbidden", protected="forbidden")
            or PARENT != expanded.OUT or PARENT != native.PARENT
            or CFG["shape"] != dict(sites=4, slots=15, seconds_per_slot=2, samples=[400, 40],
                                    vocabs=base.SIZES, width=base.TR["reader_width"])
            or CFG["parent_seed"] not in expanded.TR["seeds"]
            or tuple(CFG["arms"]) != expected_arms.get(variant, ARMS)
            or CFG["mask"] != dict(cycle=list(FAMILIES), span_slots=[3, 6], region_sites=1,
                                   raw_before_tokenizer=True, shared_so=True)
            or TRAIN["steps"] % (2 * len(FAMILIES))
            or TRAIN["checkpoint_interval"] % (2 * len(FAMILIES))):
        raise ValueError("fixed-span protocol changed")
    if variant:
        previous = yaml.safe_load(BASE_CONFIG.read_text())
        details = CFG[variant]
        different = {"experiment_id", "output", "arms", "training", variant}
        if ({k: v for k, v in CFG.items() if k not in different}
                != {k: v for k, v in previous.items() if k not in different}
                or details["experiment"] != previous["experiment_id"]
                or OUT == PANEL_DIR):
            raise ValueError("expected an independent variant on the same fixed panel")
        if variant == "continuation" and (
            details["step"] != previous["training"]["steps"]
            or dict(TRAIN, steps=details["step"]) != previous["training"]
            or TRAIN["steps"] <= details["step"]
        ):
            raise ValueError("expected only a longer training budget")
        if variant == "repeat" and (
            TRAIN != previous["training"] or details["reader_seed"] == previous["training"]["seed"]
            or details["steps"] != {
                "typed": 1152, "no_cross": 1152, "pooled": previous["training"]["steps"]
            }
            or details["intermediate_no_cross"] != previous["training"]["steps"]
        ):
            raise ValueError("expected a new reader initialization with matched short and long comparison")


def parent_dir(seed):
    if seed not in expanded.TR["seeds"]:
        raise ValueError("expanded parent seed")
    return PARENT / "fits" / f"joint_{seed}"


def load_parent(seed=CFG["parent_seed"]):
    validate()
    parent = parent_dir(seed)
    status = base.read(parent / "done.json")
    if (status["status"], status["arm"], status["seed"], status["steps"]) != (
        "completed", "joint", seed, expanded.TR["steps"]
    ):
        raise ValueError("expected a completed expanded joint parent")
    model = base.load_model("joint", seed, "cpu")
    model.load_state_dict(torch.load(parent / "weights.pt", map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def make_reader(arm, seed=TRAIN["seed"], template=None):
    if arm not in ARMS:
        raise ValueError("unknown fixed-span arm")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        reader_type = PooledSpanReader if arm == "pooled" else TypedSpanReader
        reader = reader_type(base.SIZES, 128, CFG["shape"]["width"], base.P["paths"]["support_seconds"])
    if template is not None and set(reader.state_dict()) != set(template.state_dict()):
        raise ValueError("reader differs from parent parameter layout")
    return reader


def reader_seed():
    return CFG["repeat"]["reader_seed"] if "repeat" in CFG else TRAIN["seed"]


def steps_for_arm(arm):
    return CFG["repeat"]["steps"][arm] if "repeat" in CFG else TRAIN["steps"]


def ledger():
    meta = pd.read_csv(PARENT / "events.csv")
    prepared = base.read(PARENT / "prepared.json")
    if (prepared["status"] != "completed" or prepared["schema"] != "expanded_events_v2"
            or len(meta) != prepared["events"] or not meta.status.eq("complete").all()
            or set(meta.split) != set(SPLITS) or set(meta.task) != set(TASKS)
            or meta.id.duplicated().any()
            or meta.groupby(["dataset", "subject"]).split.nunique().max() != 1):
        raise ValueError("public paired event ledger")
    valid_donor = meta.donor.to_numpy() >= 0
    a, b = meta[valid_donor], meta.iloc[meta.loc[valid_donor, "donor"]]
    keys = ["dataset", "subject", "split", "task", "record", "condition"]
    paired = np.array_equal(a[keys].to_numpy(), b[keys].to_numpy())
    spacing = np.abs(a[["eeg_start", "hb_start"]].to_numpy() - b[["eeg_start", "hb_start"]].to_numpy())
    if not paired or (spacing < 30).any() or sorted(meta.loc[valid_donor, "donor"]) != a.index.tolist():
        raise ValueError("disjoint same-record donor identity")
    return meta


def panel_identity():
    seed = CFG["parent_seed"]
    root = parent_dir(seed)
    return dict(
        schema="fixed_expanded_four_site_v1",
        parent_seed=seed,
        checkpoint_sha256=file_sha256(root / "weights.pt"),
        scores_sha256=file_sha256(root / "tokens.npz"),
        ledger_sha256=file_sha256(PARENT / "events.csv"),
        cache_verification_sha256=file_sha256(native.CACHE / "verification.json"),
    )


def prepare_split(split, gains, pilot=False):
    start = time.monotonic()
    panel = native.Panel(split, gains)
    meta = panel.meta
    rows = min(len(meta), 24) if pilot else len(meta)
    values = [np.empty((rows, 4, 15, n), np.float32) for n in CFG["shape"]["samples"]]
    scales = np.empty((rows, 2, 4), np.float32)
    xyz = np.empty((rows, 2, 4, 3), np.float32)
    xy = np.empty((rows, 2, 4, 2), np.float32)
    for i, row in enumerate(meta.iloc[:rows].itertuples()):
        raw, valid, coords, positions, j = panel[i]
        if j != i:
            raise ValueError("panel order")
        layout = panel.layouts[panel.reader.samples[panel.index[i]]["join_key"]]
        for m, names in enumerate(expanded.CFG["sites"][row.task]):
            index = [layout["names"][m].index(n) for n in names]
            if not valid[m][index].all() or set(names) & set(layout["fallback"][m]):
                raise ValueError(f"incomplete four-site input {row.id}")
            values[m][i] = raw[m][index]
            xyz[i, m] = coords[m][index]
            xy[i, m] = positions[m][index]
            scales[i, m] = layout["scales"][m][index]
    if not all(np.isfinite(v).all() for v in [*values, xyz, xy, scales]):
        raise ValueError("nonfinite valid four-site input")
    if not pilot:
        path = PANEL_DIR / f"{split}.npz"
        temporary = path.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez(stream, eeg=values[0], hb=values[1], xyz=xyz, xy=xy, scale=scales,
                     events=meta.id.iloc[:rows].to_numpy(dtype=str))
        temporary.replace(path)
    elapsed = time.monotonic() - start
    print(f"panel {split} rows={rows} seconds={elapsed:.2f} rows/s={rows / elapsed:.2f}", flush=True)
    return {"rows": rows, "seconds": elapsed}


def prepare(pilot=False):
    validate()
    meta = ledger()
    gains = base.read(parent_dir(CFG["parent_seed"]) / "done.json")["gains"]
    if set(gains) != set(TASKS) or not all(np.isfinite(v) and v > 0 for v in gains.values()):
        raise ValueError("expected four frozen positive Hb gains")
    with owner_lock(PANEL_DIR, "panel"):
        record = PANEL_DIR / "panel.json"
        if not pilot and record.is_file():
            if base.read(record)["identity"] != panel_identity():
                raise ValueError("panel inputs changed")
            return
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as executor:
            jobs = {split: executor.submit(prepare_split, split, gains, pilot) for split in SPLITS}
            timings = {split: f.result() for split, f in jobs.items()}
        if not pilot:
            if sum(t["rows"] for t in timings.values()) != len(meta):
                raise ValueError("incomplete preparation")
            base.save(record, dict(status="completed", identity=panel_identity(), splits=timings, gains=gains))


def load_panel():
    validate()
    record = base.read(PANEL_DIR / "panel.json")
    if record["status"] != "completed" or record["identity"] != panel_identity():
        raise ValueError("fixed expanded panel identity")
    meta = ledger()
    where = {split: np.flatnonzero(meta.split.eq(split)) for split in SPLITS}
    arrays = {}
    for split in SPLITS:
        with np.load(PANEL_DIR / f"{split}.npz", allow_pickle=False) as part:
            ix = where[split]
            np.testing.assert_array_equal(part["events"], meta.id.iloc[ix])
            for key in ("eeg", "hb", "xyz", "xy", "scale"):
                arr = part[key]
                if key not in arrays:
                    arrays[key] = np.empty((len(meta), *arr.shape[1:]), np.float32)
                arrays[key][ix] = arr
    fields = {k: torch.from_numpy(v) for k, v in arrays.items()}
    return dict(m=meta, raw=[fields[m] for m in MODS], xy=fields["xy"], xyz=fields["xyz"],
                scale=fields["scale"], gain=torch.ones(4), gains=record["gains"],
                train=where["train"], dev=where["validation"])


def mask_for(data, ix, mod, family, generator):
    xyz = data["xyz"][ix, mod]
    valid = torch.ones((*xyz.shape[:2], 15), dtype=torch.bool)
    hidden = hidden_sites(valid, xyz, family, mod, generator)
    expected = {"span": 4 * CFG["mask"]["span_slots"][mod], "region": 15, "whole": 60}[family]
    if not (hidden.sum((1, 2)) == expected).all():
        raise ValueError("mask support changed")
    return hidden


@torch.no_grad()
def emit_ids(nets, data):
    ledger_path = parent_dir(CFG["parent_seed"]) / "tokens.npz"
    with np.load(ledger_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["events"], data["m"].id)
        ref = saved["ids"]
    result = np.empty((len(data["m"]), 4, 4, 15), dtype=np.uint16)
    for ix in np.array_split(np.arange(len(result)), 1 + len(result) // 16):
        visible = torch.zeros(len(ix), 4, 15, dtype=torch.bool)
        for m, net in enumerate(nets):
            view = observed_view(data["raw"][m][ix], visible, m, data["gain"])
            result[ix, 2 * m:2 * m + 2] = torch.stack(view_codes(net, view)[1], dim=1)
    agreement = np.mean(result == ref, axis=(0, 2, 3))
    if (agreement < 0.99).any():
        raise ValueError(f"full-input ID replay drift: {agreement}")
    base.save(PANEL_DIR / "fixed_id_replay.json", dict(
        events=len(result), per_branch_agreement=agreement.tolist(),
        comparison="CPU replay vs. retained expanded GPU IDs",
        target="retained expanded GPU IDs for every arm", parent=panel_identity(),
    ))
    return ref


def array_save(path, **fields):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **fields)
    tmp.replace(path)


def load_books(nets):
    return [[net.branches[b]["quantizer"].codebook.detach() for b in "SO"] for net in nets]


def code_vectors(books, ids):
    return [book[torch.as_tensor(ids[:, j], dtype=torch.long)] for j, book in enumerate(books)]


@torch.no_grad()
def target_codes(net, data, ix, mod, hidden):
    view = observed_view(data["raw"][mod][ix], hidden, mod, data["gain"])
    return view_codes(net, view)


def reference_ids(arm_state, data):
    with np.load(PANEL_DIR / "fixed_ids.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["events"], data["m"].id)
        if arm_state != str(z["identity"].item()):
            raise ValueError("fixed target lineage")
        return z["ids"]


def replay_setup():
    """Freeze complete-input IDs and reusable raw-masked evaluation views once."""
    identity = json.dumps(panel_identity(), sort_keys=True)
    with owner_lock(PANEL_DIR, "replay"):
        data = load_panel()
        parent = load_parent()
        if (PANEL_DIR / "fixed_ids.npz").exists():
            ids = reference_ids(identity, data)
        else:
            ids = emit_ids(parent.nets, data)
            array_save(PANEL_DIR / "fixed_ids.npz", ids=ids, events=data["m"].id.to_numpy(dtype=str),
                       identity=np.array(identity))
        path = PANEL_DIR / "eval_masks.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["identity"], identity)
            return
        seed = CFG["evaluation"]["seed"]
        rng = np.random.default_rng(seed)
        training = data["m"].iloc[data["train"]].groupby("task").indices
        small_train = np.sort(np.concatenate([
            data["train"][rng.choice(group, min(len(group), 48), replace=False)]
            for group in training.values()
        ]))
        ix = np.concatenate((small_train, data["dev"]))
        generator = torch.Generator().manual_seed(seed)
        result = dict(indices=ix, identity=np.array(identity))
        start = time.monotonic()
        for mod in range(2):
            for family in FAMILIES:
                hidden = mask_for(data, ix, mod, family, generator)
                corrupt = np.empty((len(ix), 2, 4, 15), dtype=np.uint16)
                for lo in range(0, len(ix), 16):
                    sl = slice(lo, lo + 16)
                    _, codes = target_codes(parent.nets[mod], data, ix[sl], mod, hidden[sl])
                    corrupt[sl] = torch.stack(codes, dim=1)
                key = f"{mod}_{family}"
                result[key + "_hidden"] = hidden.numpy()
                result[key + "_ids"] = corrupt
                print(f"eval prep {key} {time.monotonic() - start:.2f}s", flush=True)
        array_save(path, **result)


def score_batch(reader, source, target, xy, hidden, mod, labels, cross):
    vectors = reader.encode_target(source, target, xy, hidden, mod, (0, 1) if cross else (), "joint")
    # Every eligible event in one mask family exposes the same number of target positions.
    events = len(hidden)
    bits, acc, confidence = [], [], []
    for b, vector in enumerate(vectors):
        logits = reader.output[2 * mod + b](vector[hidden])
        actual = labels[:, b][hidden]
        loss = F.cross_entropy(logits, actual, reduction="none")
        bits.append(loss.reshape(events, -1).mean(-1) / math.log(2))
        with torch.no_grad():
            best, predicted = logits.max(-1)
            acc.append((predicted == actual).reshape(events, -1).float().mean(-1))
            prob = (best - logits.logsumexp(-1)).exp()
            confidence.append(prob.reshape(events, -1).mean(-1))
    return tuple(torch.stack(rows, dim=-1) for rows in (bits, acc, confidence))


def gradient_pair(reader, branch_mean):
    params = tuple(reader.context.parameters())
    gradients = [torch.cat([v.flatten() for v in torch.autograd.grad(loss, params, retain_graph=True)])
                 for loss in branch_mean]
    return [v.norm().item() for v in gradients] + [F.cosine_similarity(*gradients, dim=0).item()]


def model_signature(arm, phase, identity):
    return dict(parent=identity, contract=file_sha256(CONFIG), arm=arm, phase=phase)


def checkpoint(path, state):
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def train(arm, pilot=False):
    validate()
    folder = OUT / ("pilot" if pilot else "") / arm
    identity = json.dumps(panel_identity(), sort_keys=True)
    signature = model_signature(arm, "pilot" if pilot else "training", identity)
    with owner_lock(folder):
        start = time.monotonic()
        data = load_panel()
        parent = load_parent()
        nets = parent.nets
        books = load_books(nets)
        ids = reference_ids(identity, data)
        reader = make_reader(arm, seed=reader_seed(), template=parent.reader)
        optimizer = torch.optim.AdamW(reader.parameters(), lr=TRAIN["learning_rate"])
        generator = torch.Generator().manual_seed(TRAIN["seed"])
        rng = np.random.default_rng(TRAIN["seed"])
        steps = 12 if pilot else steps_for_arm(arm)
        repeat = CFG.get("repeat")
        milestone = repeat["intermediate_no_cross"] if repeat and arm == "no_cross" else 0
        short_checkpoint = folder / f"checkpoint_{milestone}.pt"
        batch = TRAIN["batch"]
        order = np.concatenate([
            rng.permutation(data["train"]) for _ in range(1 + steps * batch // len(data["train"]))
        ])
        seen, gradients, stats, curve = [], [], [], []
        coverage = [torch.zeros(size, dtype=torch.long) for size in base.SIZES]
        eval_data = load_eval_grid(identity)
        step = 0
        source = folder / "checkpoint.pt"
        expected = signature
        continuation = CFG.get("continuation")
        start_step = None
        if continuation and not source.exists():
            source = PANEL_DIR / arm / "checkpoint.pt"
            expected = dict(signature, contract=file_sha256(BASE_CONFIG))
            start_step = continuation["step"]
        if start_step is not None or source.exists():
            old = torch.load(source, weights_only=True, map_location="cpu")
            if old["signature"] != expected or (start_step is not None and old["step"] != start_step):
                raise ValueError("checkpoint lineage changed")
            step, seen, gradients, stats = old["step"], old["seen"], old["gradients"], old["stats"]
            coverage, curve = old["coverage"], old["curve"]
            reader.load_state_dict(old["reader"])
            optimizer.load_state_dict(old["optimizer"])
            generator.set_state(old["generator"])
        cross = arm != "no_cross"
        reader.train()
        initial = step
        training_start = time.monotonic()
        for i in range(step, steps):
            mod, family = i % 2, FAMILIES[i // 2 % len(FAMILIES)]
            ix = order[i * batch:(i + 1) * batch]
            hidden = mask_for(data, ix, mod, family, generator)
            source = 1 - mod
            src = code_vectors(books[source], ids[ix, 2 * source:2 * source + 2])
            tgt, _ = target_codes(nets[mod], data, ix, mod, hidden)
            target = torch.as_tensor(ids[ix, 2 * mod:2 * mod + 2].astype(np.int64))
            bits, acc, _ = score_batch(reader, src, tgt, data["xy"][ix], hidden, mod, target, cross)
            branch_mean = bits.mean(0) * math.log(2)
            loss = branch_mean.mean()
            optimizer.zero_grad(set_to_none=True)
            measure = i < 6 or i % TRAIN["report_interval"] == 0
            if measure:
                norms = gradient_pair(reader, branch_mean)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(reader.parameters(), TRAIN["clip"], error_if_nonfinite=True)
            if measure:
                gradients.append([i + 1, mod, family, *norms, norm.item()])
            optimizer.step()
            stats.append([i + 1, mod, family, *bits.detach().mean(0).tolist(),
                          *acc.mean(0).tolist()])
            seen.extend([i + 1, int(j), mod, family, int(count), *loss_bits]
                        for j, count, loss_bits in zip(ix, hidden.sum((1, 2)).tolist(), bits.detach().tolist()))
            for b in range(2):
                stream = 2 * mod + b
                coverage[stream] += target[:, b][hidden].bincount(minlength=base.SIZES[stream])
            if (i + 1) % TRAIN["checkpoint_interval"] == 0 or i + 1 == steps:
                for entry in validation_curve(reader, books, ids, data, eval_data, cross, TRAIN["batch"]):
                    curve.append([i + 1, *entry])
                reader.train()
                state = dict(signature=signature, step=i + 1, reader=reader.state_dict(),
                             optimizer=optimizer.state_dict(), generator=generator.get_state(),
                             seen=seen, gradients=gradients, stats=stats, coverage=coverage, curve=curve)
                if i + 1 == milestone and not short_checkpoint.exists():
                    checkpoint(short_checkpoint, state)
                checkpoint(folder / "checkpoint.pt", state)
                print(f"{arm} step={i+1}/{steps} train_s={time.monotonic()-training_start:.1f}", flush=True)
        pd.DataFrame(stats, columns=["step", "modality", "family", "S_bits", "O_bits", "S_acc", "O_acc"]
                     ).to_csv(folder / "training.csv", index=False)
        pd.DataFrame(gradients, columns=["step", "modality", "family", "S_grad", "O_grad", "cosine", "total_grad"]
                     ).to_csv(folder / "gradients.csv", index=False)
        pd.DataFrame(curve, columns=["step", "dataset", "task", "modality", "family", "S_bits", "O_bits", "N"]
                     ).to_csv(folder / "validation_curve.csv", index=False)
        array_save(folder / "training_id_counts.npz", **{b: v.numpy() for b, v in zip(base.BRANCHES, coverage)})
        exposure = pd.DataFrame(seen, columns=["step", "event_index", "modality", "family",
                                               "target_ids_per_branch", "S_bits", "O_bits"])
        columns = ["id", "dataset", "task", "subject", "record"]
        for column in columns:
            exposure[column] = data["m"][column].to_numpy()[exposure.event_index]
        exposure.to_csv(folder / "exposure.csv.gz", index=False)
        summary = dict(status="completed", steps=steps, steps_this_launch=steps-initial,
                       wall_seconds=time.monotonic() - start, training_seconds=time.monotonic() - training_start,
                       exposed_event_count=exposure.event_index.nunique(),
                       target_ids_per_branch={MODS[k]: int(v) for k, v in
                                              exposure.groupby("modality").target_ids_per_branch.sum().items()},
                       configuration=CFG, checkpoint_signature=signature, threads=torch.get_num_threads(),
                       continued_from=(str(PANEL_DIR / arm / "checkpoint.pt") if continuation else None),
                       reader_seed=reader_seed())
        base.save(folder / "done.json", summary)


def load_eval_grid(identity):
    with np.load(PANEL_DIR / "eval_masks.npz", allow_pickle=False) as z:
        if str(z["identity"].item()) != identity:
            raise ValueError("evaluation mask lineage")
        return {k: z[k] for k in z.files if k != "identity"}


def select_grid(grid, rows, mod, family):
    key = f"{mod}_{family}"
    return grid["indices"][rows], torch.from_numpy(grid[key + "_hidden"][rows]), grid[key + "_ids"][rows]


def fixed_labels(ids, ix, mod):
    return torch.as_tensor(ids[ix, 2 * mod:2 * mod + 2].astype(np.int64))


@torch.inference_mode()
def validation_curve(reader, books, ids, data, grid, cross, batch):
    reader.eval()
    meta = data["m"].iloc[grid["indices"]]
    rng = np.random.default_rng(CFG["evaluation"]["seed"])
    mask = meta.split == "validation"
    rows = np.flatnonzero(mask)
    for (dataset, task), g in meta[mask].groupby(["dataset", "task"]).indices.items():
        selected_rows = rows[rng.choice(g, min(len(g), 12), replace=False)]
        for mod in range(2):
            for family in FAMILIES:
                bits = []
                for i in range(0, len(selected_rows), batch):
                    ix, hidden, corrupted = select_grid(grid, selected_rows[i:i + batch], mod, family)
                    source = 1 - mod
                    src = code_vectors(books[source], ids[ix, 2 * source:2 * source + 2])
                    tgt = code_vectors(books[mod], corrupted)
                    bits.append(score_batch(reader, src, tgt, data["xy"][ix], hidden,
                                            mod, fixed_labels(ids, ix, mod), cross)[0])
                yield [dataset, task, mod, family, *torch.cat(bits).mean(0).tolist(), len(selected_rows)]


class EmpiricalBaselines:
    """Train-only probability backoffs in the same fixed ID coordinates."""

    def __init__(self, ids, data):
        self.index = data["m"].task.map({k: i for i, k in enumerate(TASKS)}).to_numpy()
        self.frequency, self.position, self.persistence = [], [], []
        train = data["train"]
        for b, size in enumerate(base.SIZES):
            frequencies = (np.bincount(ids[train, b].ravel(), minlength=size) + 0.5)
            freq = frequencies / frequencies.sum()
            self.frequency.append(freq)
            location = np.empty((len(TASKS), 4, 15, size), dtype=np.float32)
            persistence = np.zeros(16)
            for g in range(1, 15):
                match = ids[train, b, :, :-g] == ids[train, b, :, g:]
                persistence[g] = (match.sum() + 1) / (match.size + 2)
            self.persistence.append(persistence)
            for t in range(len(TASKS)):
                codes = ids[train[self.index[train] == t], b]
                for s in range(4):
                    for d in range(15):
                        n = np.bincount(codes[:, s, d], minlength=size)
                        location[t, s, d] = (n + 32 * freq) / (len(codes) + 32)
            self.position.append(location)

    def score(self, true, cor, hidden, ix, mod):
        count = hidden.sum(axis=(1, 2))
        distance = np.abs(np.arange(15)[:, None] - np.arange(15)[None])
        options = np.where((~hidden)[..., None, :], distance, 15)
        nearest, gap = options.argmin(-1), options.min(-1)
        coords = np.nonzero(hidden)
        event, site, slot = coords
        task = self.index[ix][event]
        arrays = {k: [] for k in ("frequency", "position", "nearest")}
        for b in range(2):
            stream = 2 * mod + b
            actual = true[:, b][coords]
            freq = self.frequency[stream][actual]
            pos = self.position[stream][task, site, slot, actual]
            candidate = cor[event, b, site, nearest[coords]]
            persistence = self.persistence[stream][gap[coords]]
            probs = (freq, pos, (1 - persistence) * pos + persistence * (actual == candidate))
            for arr, p in zip(arrays.values(), probs):
                arr.append(np.bincount(event, weights=-np.log2(p), minlength=len(ix)) / count)
        return {k: np.stack(v, axis=1) for k, v in arrays.items()}


@torch.inference_mode()
def evaluate(arm):
    folder = OUT / arm
    with owner_lock(folder, "score"):
        data = load_panel()
        identity = json.dumps(panel_identity(), sort_keys=True)
        ids = reference_ids(identity, data)
        grid = load_eval_grid(identity)
        if arm == "empirical":
            empirical = EmpiricalBaselines(ids, data)
        else:
            parent = load_parent()
            books = load_books(parent.nets)
            if arm == "parent":
                reader = parent.reader
            else:
                model_arm = "no_cross" if arm == "no_cross_192" else arm
                steps = CFG["repeat"]["intermediate_no_cross"] if arm == "no_cross_192" else steps_for_arm(model_arm)
                weights_path = folder / "checkpoint.pt"
                if arm == "no_cross_192":
                    weights_path = OUT / model_arm / f"checkpoint_{steps}.pt"
                weights = torch.load(weights_path, map_location="cpu", weights_only=True)
                if (weights["signature"] != model_signature(model_arm, "training", identity)
                        or weights["step"] != steps):
                    raise ValueError("incomplete training or mismatched lineage")
                reader = make_reader(model_arm, seed=reader_seed(), template=parent.reader)
                reader.load_state_dict(weights["reader"])
            reader.eval()
        records, donors = [], []
        batch = TRAIN["batch"]
        for mod in range(2):
            for family in FAMILIES:
                for lo in range(0, len(grid["indices"]), batch):
                    sl = slice(lo, lo + batch)
                    ix, hidden, corrupted = select_grid(grid, sl, mod, family)
                    labels = fixed_labels(ids, ix, mod)
                    count = hidden.sum((1, 2)).tolist()
                    if arm == "empirical":
                        models = empirical.score(labels.numpy(), corrupted, hidden.numpy(), ix, mod)
                        for model, bits in models.items():
                            records.extend([int(j), mod, family, model, n, *row, None, None, None, None]
                                           for j, n, row in zip(ix, count, bits.tolist()))
                        continue
                    source = 1 - mod
                    source_ids = ids[ix, 2 * source:2 * source + 2]
                    src = code_vectors(books[source], source_ids)
                    tgt = code_vectors(books[mod], corrupted)
                    xy = data["xy"][ix]
                    cross = arm not in ("no_cross", "no_cross_192")
                    bits, acc, confidence = score_batch(reader, src, tgt, xy, hidden, mod, labels, cross)
                    arms = [(arm, bits, acc, confidence)]
                    if arm in {"parent", "typed"}:
                        arms.append((arm + "_behavior_no_cross",
                                     *score_batch(reader, src, tgt, xy, hidden, mod, labels, cross=False)))
                    for model, vv, aa, cc in arms:
                        records.extend([int(j), mod, family, model, n, *row, *a, *c]
                                       for j, n, row, a, c in zip(ix, count, vv.tolist(), aa.tolist(), cc.tolist()))
                    if cross:
                        meta = data["m"].iloc[ix]
                        eligible = np.flatnonzero((meta.split == "validation") & (meta.donor >= 0))
                        if len(eligible) == 0:
                            continue
                        donor_ix = meta.donor.to_numpy()[eligible]
                        donor_ids = ids[donor_ix, 2 * source:2 * source + 2]
                        donor_z = code_vectors(books[source], donor_ids)
                        nb, _, _ = score_batch(reader, donor_z, [v[eligible] for v in tgt], xy[eligible],
                                               hidden[eligible], mod, labels[eligible], cross=True)
                        changed = (donor_ids != source_ids[eligible]).mean(axis=(2, 3))
                        donors.extend([int(j), int(k), mod, family, *c, *r, *s] for j, k, c, r, s in
                                      zip(ix[eligible], donor_ix, changed.tolist(), bits[eligible].tolist(), nb.tolist()))
                print(f"{arm} scored modality={mod} mask={family}", flush=True)
        table = pd.DataFrame(records, columns=[
            "event_index", "modality", "family", "model", "target_ids_per_branch",
            "S_bits", "O_bits", "S_top1", "O_top1", "S_confidence", "O_confidence",
        ])
        for column in ("id", "dataset", "split", "task", "subject", "record", "condition"):
            table[column] = data["m"][column].to_numpy()[table.event_index]
        table.to_csv(folder / "scores.csv.gz", index=False)
        if donors:
            table = pd.DataFrame(donors, columns=[
                "event_index", "donor_index", "modality", "family", "source_s_changed", "source_o_changed",
                "true_s_bits", "true_o_bits", "donor_s_bits", "donor_o_bits",
            ])
            for col in ("id", "subject", "task", "dataset"):
                table[col] = data["m"][col].to_numpy()[table.event_index]
            table["donor_id"] = data["m"].id.to_numpy()[table.donor_index]
            table.to_csv(folder / "donors.csv.gz", index=False)


def summarize():
    with owner_lock(OUT, "summary"):
        arms = tuple(CFG["arms"])
        tables = [pd.read_csv(OUT / arm / "scores.csv.gz") for arm in arms]
        if "repeat" in CFG:
            tables.append(pd.read_csv(OUT / "no_cross_192" / "scores.csv.gz"))
        tables.extend(pd.read_csv(PANEL_DIR / arm / "scores.csv.gz") for arm in ("parent", "empirical"))
        scores = pd.concat(tables, ignore_index=True)
        weights = scores["target_ids_per_branch"]
        if scores[["event_index", "modality", "family", "model"]].duplicated().any() or (weights < 1).any():
            raise ValueError("duplicate or empty score")
        keys = ["split", "dataset", "task", "subject", "modality", "family"]
        scores["bits"] = scores[["S_bits", "O_bits"]].mean(axis=1)
        group = scores.groupby([*keys, "model"])[["bits", "S_bits", "O_bits", "S_top1", "O_top1"]].mean()
        group.to_csv(OUT / "person_cells.csv")
        pivot = group.bits.unstack("model")
        if pivot.isna().any().any():
            raise ValueError("unpaired score")
        pivot.to_csv(OUT / "paired_bits.csv")
        dev = pivot.loc["validation"]
        person = dev.groupby(["dataset", "subject"]).mean()
        person.to_csv(OUT / "person_scores.csv")
        task = dev.groupby(["dataset", "task", "subject"]).mean().groupby(["dataset", "task"]).mean()
        task.to_csv(OUT / "task_scores.csv")
        mode = dev.groupby(["dataset", "subject", "modality", "family"]).mean().groupby(["modality", "family"]).mean()
        mode.to_csv(OUT / "mask_scores.csv")
        donors = []
        donor_sources = {"parent": PANEL_DIR / "parent", **{a: OUT / a for a in arms if a != "no_cross"}}
        for arm, folder in donor_sources.items():
            x = pd.read_csv(folder / "donors.csv.gz")
            x["S_donor_minus_true"] = x.donor_s_bits - x.true_s_bits
            x["O_donor_minus_true"] = x.donor_o_bits - x.true_o_bits
            x["model"] = arm
            donors.append(x)
        paired = pd.concat(donors, ignore_index=True)
        donor_group = paired.groupby(["model", "dataset", "task", "subject", "modality", "family"])
        metrics = ["S_donor_minus_true", "O_donor_minus_true", "source_s_changed", "source_o_changed"]
        donor_person = donor_group[metrics].mean()
        donor_person.to_csv(OUT / "donor_person.csv")
        donor_mean = donor_person.groupby(["model", "dataset", "subject"]).mean().groupby("model").mean()
        donor_mean["bits_donor_minus_paired"] = donor_mean[metrics[:2]].mean(axis=1)
        minimum = CFG["evaluation"]["differences_minimum_bits"]
        candidate = "typed" if "typed" in arms else "pooled"
        planned = ("no_cross", "parent") if "repeat" in CFG else ("no_cross", "pooled", "parent")
        compare = [c for c in planned if c in person and c != candidate]
        summary = dict(
            status="completed", estimand=CFG["primary"], parent=panel_identity(),
            data=CFG["scope"], development_people=len(person),
            bits_per_id=person.mean().to_dict(),
            candidate=candidate, practical_cross_gain=bool((person.no_cross - person[candidate]).mean() >= minimum),
            donor_event_count=int(paired.event_index.nunique()),
            donor_person_means=donor_mean.to_dict("index"),
            mask_population="All public development events, one deterministic draw per event and mask family.",
        )
        summary[f"paired_bits_improvement_{candidate}_vs"] = {
            k: float((person[k] - person[candidate]).mean()) for k in compare
        }
        summary[f"paired_people_favor_{candidate}_vs"] = {k: int((person[k] > person[candidate]).sum()) for k in compare}
        if "continuation" in CFG:
            earlier = pd.read_csv(PANEL_DIR / "person_scores.csv").set_index(["dataset", "subject"])
            pd.testing.assert_index_equal(earlier.index, person.index)
            change = earlier[list(arms)] - person[list(arms)]
            change.to_csv(OUT / "length_comparison.csv")
            summary["paired_bits_improvement_from_192_steps"] = change.mean().to_dict()
        if "repeat" in CFG:
            earlier = pd.read_csv(PANEL_DIR / "person_scores.csv").set_index(["dataset", "subject"])
            continuation = yaml.safe_load(BASE_CONFIG.with_name("fixed_span_reader_continuation_v1.yaml").read_text())
            long = pd.read_csv(ROOT / continuation["output"] / "person_scores.csv").set_index(["dataset", "subject"])
            pd.testing.assert_index_equal(earlier.index, person.index)
            pd.testing.assert_index_equal(long.index, person.index)
            reference = pd.DataFrame(dict(
                typed=long.typed, no_cross=long.no_cross, pooled=earlier.pooled, no_cross_192=earlier.no_cross,
            ))
            change = reference - person[reference.columns]
            change.to_csv(OUT / "initialization_comparison.csv")
            pooled_gain = person.no_cross_192 - person.pooled
            summary["paired_bits_improvement_from_original_initialization"] = change.mean().to_dict()
            summary["paired_bits_improvement_pooled_vs_no_cross_192"] = float(pooled_gain.mean())
            summary["paired_people_favor_pooled_vs_no_cross_192"] = int((pooled_gain > 0).sum())
        base.save(OUT / "summary.json", summary)


def render_scores():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(typed="#2F5EAC", no_cross="#955E0D", pooled="#237C75")
    fig, (curve_ax, paired_ax, donor_ax) = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained")
    markers = {"typed": "o", "no_cross": "s", "pooled": "^"}
    steps = set()
    for arm in CFG["arms"]:
        v = pd.read_csv(OUT / arm / "validation_curve.csv")
        t = pd.read_csv(OUT / arm / "training.csv")
        v["bits"] = v[["S_bits", "O_bits"]].mean(axis=1)
        t["bits"] = t[["S_bits", "O_bits"]].mean(axis=1)
        curve = v.groupby("step").bits.mean()
        steps.update(curve.index)
        curve_ax.plot(curve.index, curve, "-", marker=markers[arm], color=colors[arm], label=arm.replace("_", " "))
        train = t.groupby(((t.step - 1) // TRAIN["checkpoint_interval"] + 1)
                          * TRAIN["checkpoint_interval"]).bits.mean()
        curve_ax.plot(train.index, train, ":", color=colors[arm], alpha=0.8)
    curve_ax.set(title="Fixed ID learning curves", xlabel="Optimizer steps", ylabel="Bits per hidden ID")
    steps = sorted(steps)
    spacing = max(1, len(steps) // 6)
    curve_ax.set_xticks(sorted({*steps[::spacing], steps[-1]}))
    curve_ax.legend(frameon=False)
    curve_ax.text(.98, .98, "Solid · fixed validation subset\nDotted · training interval",
                  transform=curve_ax.transAxes, ha="right", va="top", fontsize=9)

    p = pd.read_csv(OUT / "person_scores.csv")
    candidate = "typed" if "typed" in CFG["arms"] else "pooled"
    if "repeat" in CFG:
        b = pd.DataFrame({"no-cross 1152 − typed 1152": p.no_cross - p.typed,
                          "no-cross 192 − pooled 192": p.no_cross_192 - p.pooled})
    else:
        b = p[[key for key in ("no_cross", "pooled") if key in p and key != candidate]] - p[candidate].to_numpy()[:, None]
    paired_ax.axvline(0, color="#444444", linewidth=0.8)
    margin = CFG["evaluation"]["differences_minimum_bits"]
    paired_ax.axvline(margin, color="#666666", linewidth=1, linestyle="--", label="Practical gain threshold")
    for i, (name, marker, color) in enumerate(zip(b, ("o", "s"), (colors["no_cross"], colors["pooled"]))):
        paired_ax.scatter(b[name], np.arange(len(p)) + 0.22 * (i - .5), marker=marker,
                          color=color, label=name.replace("_", " "))
    paired_ax.set(yticks=np.arange(len(p)), yticklabels=p.subject.tolist(),
                  xlabel="Comparator minus candidate  [bits/ID]", title="Held-person differences")
    paired_ax.invert_yaxis()
    paired_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=8)

    d = pd.read_csv(OUT / "donor_person.csv")
    d["bits"] = d[["S_donor_minus_true", "O_donor_minus_true"]].mean(axis=1)
    d = d.groupby(["model", "dataset", "subject"]).bits.mean()
    labels = [arm for arm in ("parent", "typed", "pooled") if arm in d.index.get_level_values("model")]
    x = np.arange(len(labels))
    donor_ax.axhline(0, color="#444444", linewidth=0.8)
    for i, arm in enumerate(labels):
        points = d.loc[arm].to_numpy()
        color = colors.get(arm, "#655583")
        donor_ax.scatter(x[i] + np.linspace(-.09, .09, len(points)), points,
                         color=color, s=24, alpha=0.8)
        donor_ax.plot([x[i] - .16, x[i] + .16], [points.mean()] * 2, color=color, linewidth=2)
    donor_ax.set(xticks=x, xticklabels=["Retained reader" if a == "parent" else a.capitalize() for a in labels],
                 ylabel="Wrong source minus true  [bits/ID]", title="Same-condition donor effect")
    donor_ax.text(.98, .97, "Point · one person\nLine · across-person mean",
                  transform=donor_ax.transAxes, ha="right", va="top", fontsize=9)
    donor_ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    for ax in (curve_ax, paired_ax, donor_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5, zorder=-5)
    fig.savefig(OUT / "reader_diagnostics.png", dpi=225)
    plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare-pilot", "prepare", "replay-setup", "pilot", "train",
                                    "score", "summarize", "plot"))
    p.add_argument("--arm", choices=(*ARMS, "parent", "empirical", "no_cross_192"))
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--continuation", action="store_true", help="Use the registered 1152-step continuation.")
    variant.add_argument("--repeat", action="store_true", help="Change only the reader initialization for the repeat.")
    args = p.parse_args()
    if args.stage in {"pilot", "train"} and args.arm not in ARMS:
        p.error("choose a trainable --arm")
    if args.stage == "score" and args.arm is None:
        p.error("score requires --arm")
    return args


if __name__ == "__main__":
    args = parser()
    variant = "continuation" if args.continuation else "repeat" if args.repeat else None
    if variant:
        CONFIG = BASE_CONFIG.with_name(f"fixed_span_reader_{variant}_v1.yaml")
        CFG = yaml.safe_load(CONFIG.read_text())
        OUT = ROOT / CFG["output"]
        TRAIN = CFG["training"]
        score_short = variant == "repeat" and args.stage == "score" and args.arm == "no_cross_192"
        if args.stage not in {"train", "score", "summarize", "plot"} or (
            args.arm is not None and args.arm not in CFG["arms"] and not score_short
        ):
            raise ValueError("the variant reuses frozen panel, masks and reference scores")
    elif args.arm == "no_cross_192":
        raise ValueError("the short comparator belongs to the repeated initialization")
    validate()
    torch.set_num_threads(TRAIN["threads_per_arm"])
    torch.set_num_interop_threads(1)
    if args.stage in ("prepare-pilot", "prepare"):
        prepare(pilot=args.stage == "prepare-pilot")
    elif args.stage == "replay-setup":
        replay_setup()
    elif args.stage in ("pilot", "train"):
        train(args.arm, pilot=args.stage == "pilot")
    elif args.stage == "score":
        evaluate(args.arm)
    elif args.stage == "summarize":
        summarize()
    elif args.stage == "plot":
        render_scores()
