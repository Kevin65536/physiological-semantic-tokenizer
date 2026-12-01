"""Match a downstream gradient-through-hard-ID EEG update against a task-gradient stop."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import yaml

import score_four_stream_downstream as downstream
import score_four_stream_eeg_hard_attributes as validity
import train_fixed_span_reader as fixed
import train_four_stream_eeg_hard_attributes as physical
import train_four_stream_ordered_tasks as ordered
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_label_adaptation import OrderedCodeTaskHead, exact_eeg_codes, ordered_ridge_parameters
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = fixed.ROOT
CONFIG = fixed.CONFIG.with_name("four_stream_label_gradient_v5.yaml")
ARMS = ("flow_cross", "stop_cross", "flow_no_cross", "stop_no_cross")
EVENT_COLUMNS = downstream.EVENT_COLUMNS


def load_config(path):
    cfg = yaml.safe_load(path.read_text())
    if (cfg["scope"] != fixed.CFG["scope"] or cfg["parent_seed"] != fixed.CFG["parent_seed"]
            or {k: v["labels"] for k, v in cfg["tasks"].items()} != ordered.TASKS
            or any(v["ordered_ridge"] <= 0 for v in cfg["tasks"].values())
            or list(cfg["arms"]) != list(ARMS) or cfg["seeds"] != [1201, 1217]
            or cfg["arms"] != {name: dict(label_gradient=name.startswith("flow"), cross=name.endswith("_cross")
                                          and not name.endswith("_no_cross")) for name in ARMS}
            or not 0 < cfg["training"]["anchor_crops_per_step"] <= cfg["training"]["events_per_step"]
            or cfg["training"]["steps"] % len(cfg["tasks"])):
        raise ValueError("changed public panel, matched cells, or alternating-task design")
    output = (ROOT / cfg["output"]).resolve()
    if output.parent != downstream.SUITE / "20261201_v2":
        raise ValueError("only the new cycle may receive outputs")
    anchor_path = path.with_name(cfg["anchor_contract"])
    anchor_cfg, anchor_dir = physical.config(anchor_path)
    order_cfg = ordered.read_config(path.with_name(cfg["ordered_contract"]))
    gate = yaml.safe_load(path.with_name(cfg["continuation"]).read_text())["downstream"]["engineering_threshold"]
    return cfg, output, (anchor_cfg, anchor_dir, anchor_path), order_cfg, gate


def task_panel(meta, split, ids, tasks):
    if split not in fixed.SPLITS:
        raise ValueError("unsupported evaluation or training partition")
    locations = np.flatnonzero(meta.split.eq(split))
    rows = meta.iloc[locations].reset_index(drop=True)
    with np.load(fixed.PANEL_DIR / f"{split}.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["events"], rows.id)
        xy = torch.as_tensor(saved["xy"])
        eeg = torch.as_tensor(saved["eeg"])
        scale = torch.as_tensor(saved["scale"][:, 0])
    result = {}
    for task in tasks:
        ix = np.flatnonzero(rows.task.eq(task))
        result[task] = dict(meta=rows.iloc[ix].reset_index(drop=True), xy=xy[ix], eeg=eeg[ix], scale=scale[ix],
                            ids=ids[locations[ix]])
    return result


def panels(cfg, split):
    fixed.validate()
    signature = fixed.panel_identity()
    if fixed.base.read(fixed.PANEL_DIR / "panel.json")["identity"] != signature:
        raise ValueError("panel identity changed")
    meta = fixed.ledger()
    ids = fixed.reference_ids(json.dumps(signature, sort_keys=True), {"m": meta})
    return task_panel(meta, split, ids, cfg["tasks"]), signature


def exact_book_vectors(books, ids, mod):
    return torch.stack(fixed.code_vectors(books[mod], ids[:, 2 * mod:2 * mod + 2]), dim=1)


def anchor_calibration(anchor, anchor_id):
    cfg, folder, path = anchor
    latest = folder / "hard_attributes" / "checkpoint.pt"
    done = fixed.base.read(latest.with_name("done.json"))
    status = torch.load(latest, map_location="cpu", weights_only=False)
    provenance = physical.identity(cfg, path, anchor_id)
    if (done["status"] != "completed" or status["steps"] != cfg["training"]["steps"]
            or any(done["identity"][k] != value for k, value in provenance.items())
            or done["identity"] != status["identity"]):
        raise ValueError("R5 calibration lineage changed")
    return status["calibration"], file_sha256(latest)


def anchors_by_person(part, supervised):
    grouped = {person: [record.index.to_numpy() for _, record in person_rows.groupby("record")]
               for person, person_rows in part["events"].groupby("subject")}
    if set(grouped) != set(supervised.subject):
        raise ValueError("same-task G0 anchor and supervised train people differ")
    return grouped


def training_draws(train, people, seed, step, training):
    rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
    ix = rng.choice(len(train), size=training["events_per_step"], replace=True, p=ordered.event_probabilities(train))
    crop = []
    for person in train.subject.iloc[ix[:training["anchor_crops_per_step"]]]:
        record = people[person]
        crop.append(int(rng.choice(record[rng.integers(len(record))])))
    return ix, (4 * np.asarray(crop)[:, None] + np.arange(4)).ravel()


def heads(cfg, model, task_data, books, seed):
    heads = nn.ModuleDict()
    for task, task_cfg in cfg["tasks"].items():
        part = task_data[task]
        lookup = [exact_book_vectors(books, part["ids"], m) for m in range(2)]
        labels = task_cfg["labels"]
        y = np.eye(len(labels))[part["meta"].condition.map(labels.index).to_numpy()]
        weight, bias = ordered_ridge_parameters(torch.cat(lookup, dim=1).numpy(), y, task_cfg["ordered_ridge"])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + len(heads))
            heads[task] = OrderedCodeTaskHead(model.reader.norm.normalized_shape[0], weight, bias,
                                               cfg["training"]["head_rank"])
    return heads


def signature(config_path, parent, anchor_id, calibration, reader, arm, seed):
    return dict(config=file_sha256(config_path), parent=parent, anchor_plan=anchor_id,
                calibration=calibration, reader=reader, arm=arm, seed=seed,
                code={str(p.relative_to(ROOT)): file_sha256(p) for p in (Path(__file__).resolve(),
                    Path(physical.__file__).resolve(), ROOT / "src/foundation/four_stream_label_adaptation.py")})


def retain_draws(progress, data, anchors, folder):
    events, crops = [], []
    for row in progress:
        task = row["task"]
        event_meta = data[task]["meta"].iloc[row["events"]]
        crop_meta = anchors[task]["events"].iloc[np.asarray(row["anchors"])[::4] // 4]
        events.append(event_meta.loc[:, ["dataset", "task", "subject", "record", "id"]].assign(step=row["step"]))
        crops.append(crop_meta.assign(step=row["step"]))
    pd.concat(events, ignore_index=True).to_csv(folder / "labelled_train_draws.csv.gz", index=False)
    pd.concat(crops, ignore_index=True).to_csv(folder / "g0_anchor_draws.csv.gz", index=False)


def fit_cell(config_path, arm, seed):
    cfg, out, anchor, ordered_cfg, _ = load_config(config_path)
    tr = cfg["training"]
    design = cfg["arms"][arm]
    folder = out / arm / f"seed_{seed}"
    with owner_lock(folder):
        start = time.monotonic()
        data, parent_id = panels(cfg, "train")
        a_cfg = anchor[0]
        a_panel, a_id = physical.anchors(a_cfg, "train")
        calibration, calibration_id = anchor_calibration(anchor, a_id)
        reader, reader_id = ordered.init_reader(ordered_cfg, "pretrained_cross", seed, parent_id)
        identity = signature(config_path, parent_id, a_id, calibration_id, reader_id, arm, seed)
        terminal = folder / "done.json"
        if terminal.is_file():
            done = fixed.base.read(terminal)
            if done["status"] != "completed" or done["identity"] != identity:
                raise ValueError("completed task-gradient run has a different identity")
            return str(folder)
        model = fixed.load_parent(cfg["parent_seed"])
        net = model.nets[0]
        tunable = physical.tune_encoder(net)
        reader.requires_grad_(False).train()  # Nondropout context, same execution path in flow and stop.
        books = fixed.load_books(model.nets)
        task_heads = heads(cfg, model, data, books, seed)
        site_anchors = {task: anchors_by_person(a_panel[task], part["meta"]) for task, part in data.items()}
        optimizer = torch.optim.AdamW([dict(params=tunable, lr=tr["encoder_lr"]),
                                      dict(params=task_heads.parameters(), lr=tr["head_lr"])], weight_decay=0.0)
        checkpoint = folder / "checkpoint.pt"
        step, progress = 0, []
        if checkpoint.is_file():
            previous = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if previous["identity"] != identity:
                raise ValueError("task-gradient checkpoint identity changed")
            net.load_state_dict(previous["eeg"])
            task_heads.load_state_dict(previous["heads"])
            optimizer.load_state_dict(previous["optimizer"])
            step, progress = previous["step"], previous["progress"]
        tasks = tuple(data)
        task_truth = {task: torch.tensor(part["meta"].condition.map(cfg["tasks"][task]["labels"].index).to_numpy())
                      for task, part in data.items()}
        for i in range(step, tr["steps"]):
            task = tasks[i % len(tasks)]
            part = data[task]
            ix, anchor_ix = training_draws(part["meta"], site_anchors[task], seed, i, tr)
            anchor_batch = physical.target_batch(a_panel[task], anchor_ix, task, calibration,
                                                 a_cfg["attributes"]["bands_hz"], "cpu")
            hb_codes = exact_book_vectors(books, part["ids"][ix], 1)
            optimizer.zero_grad(set_to_none=True)
            _, eeg_codes = exact_eeg_codes(net, part["eeg"][ix])
            task_scores = task_heads[task](eeg_codes, hb_codes, part["xy"][ix], reader, **design)
            class_loss = F.cross_entropy(task_scores, task_truth[task][ix])
            anchor_loss, detail = physical.objective(model, anchor_batch, calibration[task]["head"],
                                                      a_cfg["training"]["weights"]["hard_attributes"])
            label_norm = 0.0
            if i < len(tasks) or (i + 1) % tr["checkpoint_interval"] == 0:
                gradients = torch.autograd.grad(class_loss, tunable, retain_graph=True, allow_unused=True)
                squared = [g.detach().square().sum() for g in gradients if g is not None]
                label_norm = float(torch.stack(squared).sum().sqrt()) if squared else 0.0
                if (label_norm > 0) != design["label_gradient"]:
                    raise ValueError("supervision gradient did not match the arm")
            (anchor_loss + tr["task_weight"] * class_loss).backward()
            nn.utils.clip_grad_norm_(tunable, tr["clip"], error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(task_heads.parameters(), tr["clip"], error_if_nonfinite=True)
            optimizer.step()
            progress.append(dict(step=i+1, task=task, events=ix.tolist(), anchors=anchor_ix.tolist(),
                                 task_loss=class_loss.item(), task_encoder_gradient=label_norm, **detail))
            if (i + 1) % tr["checkpoint_interval"] == 0 or i + 1 == tr["steps"]:
                fixed.checkpoint(checkpoint, dict(identity=identity, step=i+1, eeg=net.state_dict(),
                    heads=task_heads.state_dict(), optimizer=optimizer.state_dict(), progress=progress))
                print(f"{arm} seed={seed} step={i+1}/{tr['steps']} elapsed_s={time.monotonic()-start:.1f} "
                      f"task_loss={class_loss.item():.4f} task_grad={label_norm:.4f}", flush=True)
        retain_draws(progress, data, a_panel, folder)
        write_json(terminal, dict(status="completed", identity=identity, steps=tr["steps"],
                                  training_people={task: int(part["meta"].subject.nunique()) for task, part in data.items()},
                                  seconds=time.monotonic()-start, checkpoint_sha256=file_sha256(checkpoint)))
        return str(folder)


def worker_threads(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def benchmark(threads, repeat):
    from experiments.scripts import run_single_vq_capacity as capacity
    from src.analysis.dual_component_tokenizer import eeg_spectral_attributes
    from src.foundation.typed_span import TypedSpanReader
    from src.tokenizers.dual_component_tokenizer import build_base_tokenizer

    worker_threads(threads)
    torch.manual_seed(1201)
    cfg = capacity.resolved("eeg", 128, 17)
    net = build_base_tokenizer(cfg, capacity.model_task("eeg", 8192), single_id_spectrum=True)
    for branch in net.branches.values():
        branch["quantizer"].initialized.fill_(True)
    tunable = physical.tune_encoder(net)
    model = SimpleNamespace(nets=[net], local=[None, nn.Linear(128, 4).requires_grad_(False)])
    reader = TypedSpanReader(fixed.base.SIZES, 128, 96, fixed.base.P["paths"]["support_seconds"]).requires_grad_(False)
    head = OrderedCodeTaskHead(96, torch.randn(2, 4*4*15*128) * .001, torch.zeros(2), rank=2)
    x = torch.randn(8, 4, 15, 400)
    hb = torch.randn(8, 2, 4, 15, 128)
    xy = torch.randn(8, 2, 4, 2)
    voltage = torch.randn(16, 15, 400)
    s = 0.6 * voltage
    scale = torch.ones(len(voltage))
    bands = [[1, 4], [4, 8], [8, 13], [13, 30], [30, 45]]
    anchor = dict(x=voltage, s=s, o=voltage-s, mask=torch.ones_like(voltage, dtype=torch.bool),
                  measured=physical.x_spectrum(voltage, scale, bands), teacher_s=eeg_spectral_attributes(s, scale),
                  teacher_o=eeg_spectral_attributes(voltage-s, scale))
    for component in "xso":
        anchor["v"+component] = torch.ones(len(voltage), 1, 1)
        anchor["dv"+component] = torch.ones(len(voltage), 1)
    attr = torch.randn(256, 5) * .1, torch.zeros(5)
    optimizer = torch.optim.AdamW(tunable+list(head.parameters()), lr=3e-5)
    timings = []
    for i in range(repeat + 1):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        _, q = exact_eeg_codes(net, x)
        score = head(q, hb, xy, reader, cross=True)
        loss = F.cross_entropy(score, torch.arange(8) % 2)
        anchor_loss, _ = physical.objective(model, anchor, attr, .05)
        (anchor_loss+.25*loss).backward()
        optimizer.step()
        if i:
            timings.append(time.monotonic()-start)
    print(json.dumps(dict(threads=threads, batch=8, anchor_crops=4, steps=repeat,
                          median_step_s=float(np.median(timings)), per_step_s=timings)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "benchmark", "fit", "run"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=(1201, 1217))
    args = parser.parse_args()
    if args.stage == "benchmark":
        benchmark(args.threads, 5)
        return
    cfg, out, *_ = load_config(args.config)
    if args.stage == "check":
        print(cfg["experiment_id"])
        return
    if args.stage == "fit":
        if args.arm is None or args.seed is None:
            parser.error("fit requires a registered arm and seed")
        worker_threads(args.threads)
        fit_cell(args.config, args.arm, args.seed)
        return
    with owner_lock(out):
        resolved = out / "resolved.yaml"
        if resolved.is_file() and resolved.read_bytes() != args.config.read_bytes():
            raise ValueError("cannot change the frozen task-gradient experiment")
        resolved.write_bytes(args.config.read_bytes())
        jobs = [(arm, seed) for arm in cfg["arms"] for seed in cfg["seeds"]]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=worker_threads, initargs=(args.threads,)) as pool:
            futures = {pool.submit(fit_cell, args.config, *job): job for job in jobs}
            complete, failed = [], []
            for future in as_completed(futures):
                try:
                    complete.append(str(Path(future.result()).relative_to(out)))
                except Exception as error:
                    arm, seed = futures[future]
                    failed.append(dict(arm=arm, seed=seed, error=repr(error)))
                    print(f"failed {arm}/{seed}: {error!r}", flush=True)
        write_json(out / "training_status.json", dict(status="incomplete" if failed else "completed",
                                                       cells=sorted(complete), failed=failed))
        if failed:
            raise RuntimeError(f"{len(failed)} task-gradient cells failed")


if __name__ == "__main__":
    main()
