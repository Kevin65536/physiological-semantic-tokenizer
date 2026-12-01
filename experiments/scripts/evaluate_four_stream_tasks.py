"""Compare frozen four-stream representations on identical public events."""

import argparse
import ast
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch
import yaml

from run_dual_component_tokenizer import owner_lock
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.analysis.nback_function_screen import join, probe
from src.foundation.fixed_span_reader import PooledPath, four_stream_hidden
from src.foundation.typed_span import TypedSpanReader, observed_view
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_task_readout_v1.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
PARENT = ROOT / CFG["parent"]
RUNS = ROOT / CFG["reader_runs"]
OUT = ROOT / CFG["output"]
TASKS = CFG["labels"]
READOUT = CFG["readout"]
MASKS = {"full": slice(0, 0), "span": slice(6, 8), "pre": slice(2, 15)}
PREVIOUS = {
    "candidate": ("historical",),
    "long": ("historical", "candidate"),
    "repeat": ("historical", "candidate", "long"),
}


def check():
    if (
        CFG["scope"] != dict(splits=["train", "validation"], test="forbidden", protected="forbidden")
        or CFG["tensor"] != dict(sites=4, slots=15, samples=[400, 40], seconds_per_slot=2, start_s=-5)
        or not isinstance(READOUT["coordinates_per_branch"], int)
        or READOUT["coordinates_per_branch"] != 4
        or READOUT["person_folds"] < 2
        or min(READOUT["ridge"]) <= 0
        or CFG["parent_seed"] != 17
    ):
        raise ValueError("readout scope or shape changed")


def raw_features(eeg, hb):
    """Offline EEG in µV and referenced Hb patches in the original cache units."""
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    spectrum = 10 * eeg_residual_band_energy(eeg, bands).clamp_min(1e-20).log10()
    diff = eeg.diff(dim=-1)
    waveform = torch.stack([
        eeg.square().mean(-1).clamp_min(1e-20).log(),
        diff.square().mean(-1).clamp_min(1e-20).log(),
        diff.abs().mean(-1).clamp_min(1e-20).log(),
    ], dim=-1)
    colors = hb.reshape(*hb.shape[:-1], 20, 2)
    t = torch.arange(20, dtype=hb.dtype, device=hb.device) / 10 - 0.95
    mean = colors.mean(-2)
    slope = (colors * t[:, None]).sum(-2) / t.square().sum()
    residual_sd = (colors - mean[..., None, :] - t[:, None] * slope[..., None, :]).square().mean(-2).sqrt()
    return torch.cat([spectrum, waveform], -1), torch.cat(
        [mean, colors[..., -1, :] - colors[..., 0, :], slope, residual_sd], -1
    )


def compact(streams):
    """Fixed, label-free projection preserves site/slot order and four branch identities."""
    values = []
    d = READOUT["coordinates_per_branch"]
    for j, x in enumerate(streams):
        rng = np.random.default_rng(CFG["projection_seed"] + j)
        basis, _ = np.linalg.qr(rng.standard_normal((x.shape[-1], d)))
        values.append(x @ torch.as_tensor(basis, dtype=x.dtype, device=x.device))
    return [torch.cat(values[i:i + 2], -1) for i in (0, 2)]


def code_streams(nets, waves):
    latents, values, ids = [], [], []
    for net, wave in zip(nets, waves, strict=True):
        latent = net.encode_continuous(wave.flatten(0, 1))
        for branch in "SO":
            z = latent[branch]
            book = net.branches[branch]["quantizer"]
            if book.training or not bool(book.initialized):
                raise ValueError("probes require initialized read-only quantizers")
            code = book(z)
            latents.append(z.reshape(*wave.shape[:3], -1))
            values.append(code.quantized.reshape(*wave.shape[:3], -1))
            ids.append(code.hard_ids.reshape(*wave.shape[:3]))
    return latents, values, torch.stack(ids, dim=1)


def reader_features(reader, values, xy, hidden, cross=True):
    hidden = four_stream_hidden(reader, [values[:2], values[2:]], xy, [hidden, hidden], cross=cross)
    return compact(hidden.unbind(1))


@torch.inference_mode()
def materialize(data, nets, readers, scales, part, batch, *, include_base, reference_ids=None):
    m = data["m"].iloc[part]
    features = defaultdict(list)
    ids = []
    for offset in range(0, len(part), batch):
        ix = part[offset:offset + batch]
        raws = [data["raw"][mod][ix] for mod in range(2)]
        for name, mask_slice in MASKS.items():
            hidden = torch.zeros(raws[0].shape[:3], dtype=torch.bool)
            hidden[..., mask_slice] = True
            waves = [observed_view(x, hidden, mod, data["gain"]) for mod, x in enumerate(raws)]
            lat, code, hard_ids = code_streams(nets, waves)
            if name == "full" and reference_ids is not None:
                retained = torch.as_tensor(reference_ids[ix].astype(np.int64))
                books = [net.branches[b]["quantizer"].codebook for net in nets for b in "SO"]
                code = [book[retained[:, j]] for j, book in enumerate(books)]
            mods = {}
            if include_base:
                native = [v * s[None, :, None, None] for v, s in zip(waves, scales, strict=True)]
                mods.update(raw=raw_features(*native), latent=compact(lat), id=compact(code))
            for tag, (reader, cross) in readers.items():
                if name == "pre" and (tag.startswith(("pooled", "no_cross")) or "random" in tag):
                    continue
                mods[tag] = reader_features(reader, code, data["xy"][ix], hidden, cross)
            if name == "full":
                ids.append(hard_ids.numpy().astype(np.uint16))
            support = slice(0, 2) if name == "pre" else slice(None)
            for tag, pair in mods.items():
                # Numeric features use only positions with observed raw samples.
                # For the masked reader, filled positions remain available as predictions.
                if tag in {"raw", "latent", "id"}:
                    pair = [x.masked_fill(hidden[..., None], 0) for x in pair]
                features[name + "__" + tag].append(
                    torch.stack([x[:, :, support] for x in pair], dim=1).numpy()
                )
    return dict(
        id=m.id.to_numpy(dtype=str),
        ids=np.concatenate(ids),
        **{k: np.concatenate(v) for k, v in features.items()},
    )


def make_historical_readers(model):
    from run_typed_span import SIZES, P, TR

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CFG["random_reader_seed"])
        random = TypedSpanReader(SIZES, 128, TR["reader_width"], P["paths"]["support_seconds"]).eval()
    return {
        "historical_reader": (model.reader, True),
        "random_reader": (random, True),
    }


def check_ledger(m):
    if (
        m.id.duplicated().any()
        or set(m.split) != set(CFG["scope"]["splits"])
        or not m.status.eq("complete").all()
        or set(m.task) != set(TASKS)
        or m.groupby(["dataset", "subject"]).split.nunique().max() != 1
    ):
        raise ValueError("train/development ledger changed")
    for task, labels in TASKS.items():
        events = m[m.task == task]
        names = events.groupby("split").condition.agg(set)
        if not all(group == set(labels) for group in names):
            raise ValueError("missing task class in " + task)
        validation = events[events.split == "validation"].groupby("subject").condition.agg(set)
        if not all(group == set(labels) for group in validation):
            raise ValueError("unscorable validation subject in " + task)


def fit_task(m, f):
    tr = np.flatnonzero(m.split == "train")
    ev = np.flatnonzero(m.split == "validation")
    labels = TASKS[m.task.iloc[0]]
    y = np.eye(len(labels))[m.condition.map(labels.index).to_numpy()]
    people = m.subject.to_numpy()
    rows = []

    def fit(x, a=tr, b=ev):
        return probe(x, y, people, a, b, classification=True,
                     ridge=READOUT["ridge"], folds=READOUT["person_folds"])[::2]

    def record(name, scores, alpha=None, indices=ev, scope="people"):
        pred = scores.argmax(1)
        frame = m.iloc[indices][["task", "dataset", "subject", "record", "event", "id", "condition"]].copy()
        frame["scope"] = scope
        frame["method"] = name
        frame["prediction"] = np.asarray(labels)[pred]
        frame["ridge"] = str(alpha) if alpha is not None else None
        for j, label in enumerate(labels):
            frame["score_" + label] = scores[:, j]
        rows.append(frame)

    def lookup(key):
        key = np.asarray(key)
        group = pd.DataFrame(y[tr]).groupby([key[i] for i in tr]).mean()
        return group.reindex([key[i] for i in ev]).fillna(dict(enumerate(y[tr].mean(0)))).to_numpy()

    def joined(part):
        return join(part[:, 0], part[:, 1])

    controls = ["raw", "latent", "id", "historical_reader"]
    arms = [k.removeprefix("full__") for k in f if k.startswith("full__")]
    names = {"raw": "raw_ordered", "latent": "latent_ordered", "id": "id_ordered"}
    direct = {}
    for tag in arms:
        part = f["full__" + tag]
        name = names.get(tag, tag)
        direct[name] = joined(part)
        record(name, *fit(direct[name]))
        if tag in controls:
            record(tag + "_pooled", *fit(joined(part.mean(axis=3))))
        if tag in ("raw", "latent", "id") or (tag.startswith("no_cross") and tag.endswith("_reader")):
            ee, aa = fit(part[:, 0])
            hh, bb = fit(part[:, 1])
            record(tag + "_eeg", ee, aa)
            record(tag + "_hb", hh, bb)
            if tag == "raw":
                record("raw_late_fusion", (ee + hh) / 2, [aa, bb])
        if "pre__" + tag in f:
            record(tag + "_pre", *fit(joined(f["pre__" + tag])), scope="precue")
        if "span__" + tag in f:
            record(name, *fit(joined(f["span__" + tag])), scope="span_masked")
    record("event_ordinal", lookup(m.record + "|" + m.event.astype(str)))
    record("record_identity", lookup(m.record))
    record("dataset_device_identity", lookup(m.dataset))
    if m.task.iloc[0] == "nback":
        n = m.event.to_numpy()
        ranges = [(n >= lo) & (n <= hi) for lo, hi in READOUT["nback_held_ordinal_ranges"]]
        if not np.all(sum(ranges) == 1):
            raise ValueError("n-back ordinal coverage")
        for name, x in direct.items():
            for hold in ranges:
                a, b = tr[~hold[tr]], ev[hold[ev]]
                record(name, *fit(x, a, b), indices=b, scope="people_and_ordinal_range")
    result = pd.concat(rows, ignore_index=True)
    if result.duplicated(["id", "scope", "method"]).any() or (result.groupby(["scope", "method"]).size() != len(ev)).any():
        raise ValueError("incomplete subject-out predictions")
    return result


def metrics(predictions):
    out = []
    for key, g in predictions.groupby(["task", "scope", "method", "subject"], sort=False):
        labels = TASKS[key[0]]
        truth = g.condition.to_numpy()
        pred = g.prediction.to_numpy()
        if set(truth) != set(labels):
            raise ValueError("person metric has incomplete class denominators")
        out.append((*key, len(g), balanced_accuracy_score(truth, pred),
                    f1_score(truth, pred, labels=labels, average="macro", zero_division=0)))
    return pd.DataFrame(out, columns=["task", "scope", "method", "subject", "events", "ba", "macro_f1"])


def contrasts(pp):
    anchor = [
        "id_ordered", "raw_ordered", "random_reader", "raw_late_fusion",
        "raw_eeg", "raw_hb", "latent_eeg", "latent_hb", "id_eeg", "id_hb", "historical_reader",
        *[name for name in pp.method.unique() if "random" in name or name.startswith("no_cross")],
        "typed_reader", "pooled_reader", "typed_long_reader", "pooled_repeat_reader", "typed_repeat_reader",
    ]
    readers = pp[pp.method.str.endswith("_reader") & ~pp.method.eq("random_reader")]
    key = ["task", "scope", "subject"]
    c = readers.merge(pp[pp.method.isin(anchor)], on=key, suffixes=("_candidate", "_reference"))
    c = c[c.method_candidate != c.method_reference].copy()
    c["delta_ba"] = c.ba_candidate - c.ba_reference
    c["delta_macro_f1"] = c.macro_f1_candidate - c.macro_f1_reference
    return c


def plot(people, out):
    import matplotlib.pyplot as plt

    show = ["raw_ordered", "latent_ordered", "id_ordered", "historical_reader", "random_reader",
            "typed_reader", "no_cross_reader", "pooled_reader", "typed_long_reader",
            "no_cross_long_reader", "pooled_repeat_reader", "typed_repeat_reader",
            "no_cross_repeat_reader", "no_cross_repeat_short_reader", "event_ordinal"]
    show = [name for name in show if name in set(people.method)]
    subset = people[(people.scope == "people") & people.method.isin(show)]
    fig, axes = plt.subplots(1, len(TASKS), figsize=(14, 1.2 + 0.32 * len(show)),
                             sharex=True, sharey=True, layout="constrained")
    for (task, labels), ax in zip(TASKS.items(), axes, strict=True):
        ax.axvline(1 / len(labels), color="#606060", lw=1, linestyle=":")
        for j, name in enumerate(show):
            g = subset[(subset.task == task) & (subset.method == name)]
            if g.empty:
                continue
            color = "#2d6283" if name.endswith("reader") else "#884d3d"
            ax.scatter(g.ba, j + np.linspace(-0.13, 0.13, len(g)), color=color, s=12, alpha=0.65)
            ax.scatter(g.ba.mean(), j, color="black", marker="|", s=70, zorder=4)
        ax.set_title(task.replace("_", " ").title())
        ax.set_yticks(range(len(show)), [x.replace("_", " ") for x in show])
        ax.set_xlim(0.15, 1.02)
        ax.set_xlabel("Balanced accuracy")
        ax.grid(axis="x", alpha=0.22)
    axes[0].invert_yaxis()
    fig.suptitle("Exploratory held-person classification | dots are participants, bars are means")
    fig.savefig(out / "people.png", dpi=220)
    plt.close(fig)


def report(m, features, out, identity, seconds):
    predictions = pd.concat([fit_task(m[m.task == k], v) for k, v in features.items()], ignore_index=True)
    people = metrics(predictions)
    paired = contrasts(people)
    predictions.to_csv(out / "predictions.csv.gz", index=False)
    people.to_csv(out / "people.csv", index=False)
    paired.to_csv(out / "paired_people.csv", index=False)
    scores = people.groupby(["task", "scope", "method"]).agg(
        ba=("ba", "mean"), macro_f1=("macro_f1", "mean"), people=("subject", "nunique"), events=("events", "sum")
    ).reset_index()
    scores.to_csv(out / "scores.csv", index=False)
    d = CFG["engineering_threshold"]
    diff = paired.groupby(["task", "scope", "method_candidate", "method_reference"]).agg(
        delta_ba=("delta_ba", "mean"), delta_macro_f1=("delta_macro_f1", "mean"),
        positive_people_fraction=("delta_ba", lambda x: x.gt(0).mean()),
    ).reset_index()
    diff["met_threshold"] = (
        diff.delta_ba.ge(d["paired_mean_ba_increase"])
        & diff.delta_macro_f1.ge(-d["allowed_mean_f1_decrease"])
        & diff.positive_people_fraction.ge(d["paired_positive_people_fraction"])
    )
    diff.to_csv(out / "paired_scores.csv", index=False)
    support = m.groupby(["task", "split", "subject", "condition"]).size().unstack(fill_value=0)
    support.to_csv(out / "class_support.csv")
    plot(people, out)
    write_json(out / "summary.json", dict(
        status="completed", experiment_id=CFG["experiment_id"], identity=identity,
        elapsed_s=time.monotonic() - seconds, rows=len(predictions),
        scores=scores.to_dict("records"), paired=diff.to_dict("records"),
        flagged_people=paired[
            (paired.scope == "people") & (paired.method_reference == "id_ordered") & (paired.delta_ba < 0)
        ][["task", "subject", "method_candidate", "delta_ba", "delta_macro_f1"]].to_dict("records"),
        scope="reused public development, exploratory",
    ))


def candidate_readers(template, stage):
    import train_fixed_span_reader as training

    if RUNS != training.OUT or PARENT != training.PARENT or CFG["parent_seed"] != training.CFG["parent_seed"]:
        raise ValueError("candidate and probe tokenizer contracts differ")
    suffix = {"candidate": "", "long": "_continuation", "repeat": "_repeat"}[stage]
    contract = training.CONFIG.with_name(f"fixed_span_reader{suffix}_v1.yaml")
    candidate = yaml.safe_load(contract.read_text())
    run = ROOT / candidate["output"]
    if (candidate["parent"], candidate["parent_seed"], candidate["scope"]) != (
        CFG["parent"], CFG["parent_seed"], CFG["scope"]
    ):
        raise ValueError("candidate contract targets a different panel")
    readers, identity = {}, {}
    parent = json.dumps(training.panel_identity(), sort_keys=True)

    def load(arm, tag, path, expected_steps, terminal):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        signature = training.model_signature(arm, "training", parent)
        signature["contract"] = file_sha256(contract)
        if checkpoint["signature"] != signature or checkpoint["step"] != expected_steps:
            raise ValueError("reader checkpoint does not match its contract")
        if terminal:
            status = json.loads((path.parent / "done.json").read_text())
            if status["status"] != "completed" or status["steps"] != expected_steps or status["checkpoint_signature"] != signature:
                raise ValueError("reader candidate has no matching completed training record")
        model = training.make_reader(arm, template=template)
        model.load_state_dict(checkpoint["reader"])
        readers[tag] = (model.eval().requires_grad_(False), arm != "no_cross")
        identity[tag] = dict(path=str(path.relative_to(ROOT)), sha256=file_sha256(path), steps=expected_steps)

    for arm in candidate["arms"]:
        tag = arm + ("_reader" if stage == "candidate" else f"_{stage}_reader")
        steps = candidate["repeat"]["steps"][arm] if stage == "repeat" else candidate["training"]["steps"]
        load(arm, tag, run / arm / "checkpoint.pt", steps, terminal=True)
    if stage == "repeat":
        initial_steps = candidate["repeat"]["intermediate_no_cross"]
        load("no_cross", "no_cross_repeat_short_reader",
             run / "no_cross" / f"checkpoint_{initial_steps}.pt", initial_steps, terminal=False)
        for seed in (training.TRAIN["seed"], candidate["repeat"]["reader_seed"]):
            for arm in candidate["arms"]:
                random = training.make_reader(arm, seed=seed, template=template)
                readers[f"{arm}_seed_{seed}_random"] = (random.eval().requires_grad_(False), arm != "no_cross")
    return readers, identity


@torch.inference_mode()
def reader_interface_replay(panel, model, before_sha, after_sha):
    """Permit evidence reuse after the native-reader dispatch-only correction."""
    import run_typed_span as typed

    snapshot = RUNS / "source" / "typed_span.py"
    current = ROOT / "src/foundation/typed_span.py"
    if file_sha256(snapshot) != before_sha or file_sha256(current) != after_sha:
        raise ValueError("retained and current core source identity")

    def without_dispatch(path):
        tree = ast.parse(path.read_text())
        reader = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TypedSpanReader")
        reader.body = [node for node in reader.body if not isinstance(node, ast.FunctionDef) or node.name != "forward"]
        return ast.dump(tree)

    if without_dispatch(snapshot) != without_dispatch(current):
        raise ValueError("reader compatibility requires unchanged inputs, state encoding and attention")
    spec = importlib.util.spec_from_file_location("retained_typed_span", snapshot)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)

    class RetainedPooledReader(legacy.TypedSpanReader):
        path_type = PooledPath

    readers = make_historical_readers(model)
    for stage in ("candidate", "long"):
        candidates, _ = candidate_readers(model.reader, stage)
        readers.update(candidates)
    ix = panel["m"].groupby(["task", "split"], sort=False).head(2).index.to_numpy()
    xy = panel["xy"][ix]
    views = {}
    for mode, span in MASKS.items():
        hidden = torch.zeros((len(ix), 4, 15), dtype=torch.bool)
        hidden[..., span] = True
        wave = [observed_view(x[ix], hidden, m, panel["gain"]) for m, x in enumerate(panel["raw"])]
        _, code, _ = code_streams(model.nets, wave)
        if mode == "full":
            with np.load(typed.ROOT / CFG["parent"] / "fits/joint_17/tokens.npz", allow_pickle=False) as ref:
                np.testing.assert_array_equal(ref["events"][ix], panel["m"].id.iloc[ix])
                ids = torch.as_tensor(ref["ids"][ix].astype(np.int64))
            books = [net.branches[b]["quantizer"].codebook for net in model.nets for b in "SO"]
            code = [book[ids[:, j]] for j, book in enumerate(books)]
        views[mode] = (hidden, [code[:2], code[2:]])
    results = []
    for tag, (reader, cross) in readers.items():
        reader_cls = RetainedPooledReader if tag.startswith("pooled") else legacy.TypedSpanReader
        old = reader_cls(typed.SIZES, 128, typed.TR["reader_width"], typed.P["paths"]["support_seconds"]).eval()
        old.load_state_dict(reader.state_dict())
        sources = (0, 1) if cross else ()
        for mode, (hidden, code) in views.items():
            a = four_stream_hidden(old, code, xy, [hidden, hidden], cross=cross)
            b = four_stream_hidden(reader, code, xy, [hidden, hidden], cross=cross)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            for mod in range(2):
                a = old(code[1 - mod], code[mod], xy, hidden, mod, sources, "joint")
                b = reader(code[1 - mod], code[mod], xy, hidden, mod, sources, "joint")
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            results.append(dict(reader=tag, support=mode, events=len(ix), exact_hidden_and_logits=True))
    return dict(
        previous_sha256=before_sha, current_sha256=after_sha,
        change="TypedSpanReader.forward dispatch only", events=panel["m"].id.iloc[ix].tolist(), checks=results,
    )


def feature_artifact(data, nets, readers, task, part, out, batch, retained_ids, *, include_base):
    path = out / (task + "_features.npz")
    if path.is_file():
        with np.load(path, allow_pickle=False) as npz:
            features = dict(npz)
    else:
        scale = data["scale"][part].clone()
        scale[:, 1] /= data["gains"][task]
        if not torch.equal(scale, scale[0:1].expand_as(scale)):
            raise ValueError("inconsistent native units/scales")
        features = materialize(data, nets, readers, scale[0], part, batch, include_base=include_base,
                               reference_ids=retained_ids)
        save_npz_atomic(path, **features)
    np.testing.assert_array_equal(features["id"], data["m"].id.iloc[part])
    return features


def replay_ids(observed, expected, m):
    same = observed == expected
    by = {}
    for task, ix in m.groupby("task").indices.items():
        by[task] = same[ix].mean(axis=(0, 2, 3)).tolist()
    replay = dict(
        total_ids=int(same.size), matched=int(same.sum()),
        per_stream_accuracy=same.mean(axis=(0, 2, 3)).tolist(),
        by_task=by,
    )
    return replay


def run(stage):
    import train_fixed_span_reader as training

    start = time.monotonic()
    panel = training.load_panel()
    m = panel["m"]
    check_ledger(m)
    model = training.load_parent(CFG["parent_seed"])
    folder = OUT / ("pilot_v2" if stage == "pilot" else stage)
    parent_identity = training.panel_identity()
    identity = dict(
        data=parent_identity, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        probe_source_sha256=file_sha256(Path(__file__)),
        reader_core_sha256=file_sha256(ROOT / "src/foundation/typed_span.py"),
        reader_hidden_sha256=file_sha256(ROOT / "src/foundation/fixed_span_reader.py"),
        config_sha256=file_sha256(CONFIG), projection_seed=CFG["projection_seed"],
        random_reader_seed=CFG["random_reader_seed"],
    )
    compatibility = None
    if stage in PREVIOUS:
        readers, checkpoints = candidate_readers(model.reader, stage)
        comparable = {key: value for key, value in identity.items() if key != "probe_source_sha256"}
        identity["candidate_checkpoints"] = checkpoints
        identity["reused_stages"] = {}
        for source in PREVIOUS[stage]:
            summary = json.loads((OUT / source / "summary.json").read_text())
            prior = summary["identity"]
            different = {key for key, value in comparable.items() if prior[key] != value}
            if summary["status"] != "completed" or different - {"reader_core_sha256"}:
                raise ValueError(f"{source} and {stage} have different probe inputs")
            if different:
                if compatibility is None:
                    compatibility = reader_interface_replay(panel, model, prior["reader_core_sha256"],
                                                            identity["reader_core_sha256"])
                if prior["reader_core_sha256"] != compatibility["previous_sha256"]:
                    raise ValueError("multiple unverified prior core sources")
            identity["reused_stages"][source] = {
                key: prior[key] for key in ("probe_source_sha256", "reader_core_sha256", "candidate_checkpoints") if key in prior
            }
    else:
        readers = make_historical_readers(model)
    batch = CFG["resources"]["event_batch"]
    with owner_lock(folder):
        launch = folder / "identity.json"
        if launch.is_file() and json.loads(launch.read_text()) != identity:
            raise ValueError("resumed feature extraction would mix incompatible identities")
        write_json(launch, identity)
        if compatibility is not None:
            write_json(folder / "reader_interface_replay.json", compatibility)
        (folder / "resolved.yaml").write_text(CONFIG.read_text())
        with np.load(training.parent_dir(CFG["parent_seed"]) / "tokens.npz", allow_pickle=False) as reference:
            np.testing.assert_array_equal(reference["events"], m.id)
            historical_ids = reference["ids"]
        if stage == "pilot":
            part = np.concatenate([m.index[(m.task == k) & (m.split == "train")][:batch] for k in TASKS])
            t = time.monotonic()
            matches = {}
            for task in TASKS:
                ix = part[m.task.iloc[part].to_numpy() == task]
                f = feature_artifact(panel, model.nets, readers, task, ix, folder, batch,
                                     historical_ids, include_base=True)
                matches[task] = replay_ids(f["ids"], historical_ids[ix], m.iloc[ix])
            elapsed = time.monotonic() - t
            write_json(folder / "throughput.json", dict(events=len(part), seconds=elapsed, events_per_s=len(part) / elapsed))
            write_json(folder / "id_replay.json", matches)
            return
        features = {}
        replay = {}
        for task, part in m.groupby("task").indices.items():
            t = time.monotonic()
            f = feature_artifact(panel, model.nets, readers, task, part, folder, batch,
                                 historical_ids, include_base=stage == "historical")
            replay[task] = replay_ids(f["ids"], historical_ids[part], m.iloc[part])
            if min(replay[task]["per_stream_accuracy"]) < CFG["id_replay_min_agreement"]:
                raise ValueError("CPU replay disagrees with retained IDs: " + str(replay[task]))
            for source in PREVIOUS.get(stage, ()):
                with np.load(OUT / source / (task + "_features.npz"), allow_pickle=False) as file:
                    np.testing.assert_array_equal(f["id"], file["id"])
                    np.testing.assert_array_equal(f["ids"], file["ids"])
                    f.update({k: file[k] for k in file.files if k not in {"id", "ids"}})
            features[task] = f
            print(f"{stage} {task}: {len(part)} events, {time.monotonic() - t:.2f} s", flush=True)
        write_json(folder / "id_replay.json", replay)
        m.to_csv(folder / "events.csv", index=False)
        report(m, features, folder, identity, start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "historical", *PREVIOUS))
    args = parser.parse_args()
    check()
    torch.set_num_threads(CFG["resources"]["threads"])
    run(args.stage)
