"""Replay the C4 fixed physiological windows using an independent tokenizer."""

import argparse
import resource
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import yaml

import score_four_stream_hb_neighbor_retention as c4
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = c4.fixed.ROOT
CONFIG = c4.CONFIG.with_name("four_stream_hb_neighbor_independent_v1.yaml")
PARENT_CONFIG = c4.CONFIG.with_name("typed_span_expanded_replication_v3.yaml")
SEED = 17
SOURCE_CHILD = 0


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    out = (ROOT / cfg["output"]).resolve()
    if (cfg["experiment_id"] != "TK-FOUR-STREAM-HB-NEIGHBOR-INDEPENDENT-v1"
            or (ROOT / cfg["basis"]).resolve() != c4.CONFIG.resolve()
            or (ROOT / cfg["representation"]).resolve() != PARENT_CONFIG.resolve()
            or cfg["scope"] != c4.CFG["scope"] or not 1 <= cfg["threads"] <= 4
            or out != c4.OUT.with_name("neighbor_hard_independent")
            or cfg["window_source"] != {
                "seed": SEED, "train": dict(anchors=84, scored_people=14, planned_people=14),
                "validation": dict(anchors=31, scored_people=3, planned_people=4),
            }):
        raise ValueError("the fixed C4 window, public split or independent lineage changed")
    return cfg, out


def parent(split):
    owner = c4.fixed.expanded
    resolved = owner.replication_contract(PARENT_CONFIG)
    cfg, aligned = resolved
    if (cfg["fit"] != {"arm": "joint", "seed": SEED}
            or cfg["replay_scope"]["fit_splits"] != ["train"]
            or cfg["replay_scope"]["export_splits"] != ["train", "validation"]
            or any(cfg["replay_scope"][k] != "forbidden" for k in ("test", "protected"))
            or aligned["seed"] != 43):
        raise ValueError("independently initialized public parent required")
    fit_path = ROOT / cfg["run"] / "fits" / f"joint_{SEED}" / "done.json"
    if c4.fixed.base.read(fit_path)["gains"] != c4.fixed.base.read(c4.fixed.PANEL_DIR / "panel.json")["gains"]:
        raise ValueError("independent parent does not use the fixed native waveform scales")
    if split == "validation":
        model, ids, events, identity = owner.load_representation(PARENT_CONFIG)
        return model, ids, events, identity
    # Verify the same atomically published payload, reading only the training
    # prefix as integers before the full-fit receipt and development replay.
    model, fit, folder, events = owner.replication_fit(resolved, device="cpu")
    archive_path = folder / "tokens.npz"
    identity = c4.fixed.base.read(folder / "representation.json")
    published = dict(schema="independent_expanded_four_site_v1", experiment=fit["experiment"],
                     parent_seed=fit["seed"], aligned=fit["aligned"],
                     checkpoint_sha256=fit["weights_sha256"], scores_sha256=file_sha256(archive_path),
                     rematerialized_sha256=fit["rematerialized_sha256"],
                     **fit["panel"])
    if identity != published:
        raise ValueError("independent hard ID export identity changed")
    n = int(events.split.eq("train").sum())
    with zipfile.ZipFile(archive_path) as archive:
        ids = c4.train_prefix(archive, "ids", len(events), n, (4, 4, 15), "u")
        emitted = c4.train_prefix(archive, "events", len(events), n, (), "U")
    train = events.iloc[:n]
    if (not train.split.eq("train").all() or ids.dtype != np.uint16
            or any(ids[:, j].max() >= size for j, size in enumerate(c4.fixed.base.SIZES))):
        raise ValueError("independent train prefix includes a different partition or dtype")
    np.testing.assert_array_equal(emitted, train.id)
    return model, ids, events, identity


def frozen_window_rows(meta, valid, support, retained):
    np.testing.assert_array_equal(support.id, meta.id)
    np.testing.assert_array_equal(support.event_row, np.arange(len(meta)))
    np.testing.assert_array_equal(support.data_valid, valid)
    np.testing.assert_array_equal(retained["ids"], meta.id)
    selected = support.loc[support.scored].copy()
    np.testing.assert_array_equal(selected.event_row, retained["event_row"])
    np.testing.assert_array_equal(selected.anchor, retained["anchor"])
    if not selected.anchor.isin(c4.STARTS).all():
        raise ValueError("the reference motif selected an unknown physical slot")
    pool = c4.c3.previous.donor_pool(meta)
    donors = {}
    for event, row in zip(selected.itertuples(index=False), retained["donor_event_rows"], strict=True):
        reference = row[row >= 0]
        matched = pool[event.event_row][valid[pool[event.event_row]]]
        np.testing.assert_array_equal(reference, matched)
        if len(reference) != event.donors or len(reference) < c4.c3.SUPPORT["minimum_matched_donors"]:
            raise ValueError("frozen donor support changed")
        donors[event.event_row] = reference
    return selected, donors


@torch.inference_mode()
def decode_source(net, ids, scale):
    if ids.shape != (len(scale), 2, 15) or ids.dtype != np.uint16 or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("invalid public native Hb code/scale")
    wave = []
    for start in range(0, len(ids), c4.CFG["decoder_batch"]):
        block = ids[start:start+c4.CFG["decoder_batch"]]
        indices = {b: torch.from_numpy(block[:, i].astype(np.int64)) for i, b in enumerate("SO")}
        decoded = net.decode_ids(indices)
        leaves = torch.stack([decoded[b] for b in "SO"], dim=1).numpy().astype(np.float64)
        native = leaves.reshape(len(block), 2, 15, 20, 2) * scale[start:start+len(block), None, None, None, None]
        wave.append(native)
    result = np.concatenate(wave)
    if not np.isfinite(result).all():
        raise ValueError("independent frozen codes did not yield finite two-color waveforms")
    return result


def fit_and_score(out, split, meta, levels, valid, native, selected, donors):
    context, _, target_grid = c4.c3.coordinates(meta, levels)
    raw, hard = [c4.slot_shape(arr, np.arange(13)) for arr in (levels[:, 0], native.mean(3).sum(1))]
    available = np.flatnonzero(valid)
    model_path = out / "train" / "models.npz"
    if split == "train":
        def fitting(indices):
            return c4.fitted_model(meta, context, raw[:, c4.STARTS], hard[:, c4.STARTS], target_grid, indices)

        fit, scale = fitting(available)
        save_npz_atomic(model_path, people=np.asarray(sorted(set(meta.subject.iloc[available])), dtype=str),
                        target_scale=scale, **{f"{h}_{k}": a for h, row in fit.items() for k, a in row.items()})
        records = [(j, hold, *fitting(train))
                   for j, (train, hold) in enumerate(c4.c3.folds(available, meta.subject.to_numpy(),
                                                               c4.c3.FIT["folds"]))]
    else:
        with np.load(model_path, allow_pickle=False) as trained:
            if set(trained["people"]) & set(meta.subject):
                raise ValueError("development participant entered the C4 independent fit")
            fit = {h: {k: trained[f"{h}_{k}"] for k in ("mean", "sd", "coefficient", "intercept")}
                   for h in c4.HEADS}
            records = [(0, available, fit, trained["target_scale"])]
    target = target_grid[selected.event_row, selected.anchor.to_numpy() - c4.STARTS[0]]
    predictions, scales = np.full((len(selected), len(c4.METHODS), 4), np.nan), np.full_like(target, np.nan)
    for fold, hold, models, scale in records:
        keep = selected.event_row.isin(hold)
        if keep.any():
            predictions[keep] = c4.forecast(context, (raw, hard), selected.loc[keep], donors, models, scale)
            scales[keep] = scale
            selected.loc[keep, "fold"] = fold
    if not all(np.isfinite(a).all() for a in (target, scales, predictions)):
        raise ValueError("frozen C4 output has incomplete predictions, target, or scale")
    people = c4.score_people(meta, selected, target, predictions, scales, raw, hard)
    return people, dict(target=target, predictions=predictions, fit_sd=scales)


def run_stage(cfg, out, split):
    _, c3_digest = c4.validate()
    config_sha, script_sha = (file_sha256(p) for p in (CONFIG, Path(__file__)))
    with owner_lock(out / split), threadpool_limits(limits=cfg["threads"]):
        torch.set_num_threads(cfg["threads"])
        started, cpu = time.monotonic(), time.process_time()
        receipt_path = out / "train" / "frozen_fit.json"
        model_path = out / "train" / "models.npz"
        rec = None
        if split == "validation":
            rec = c4.fixed.base.read(receipt_path)
            if (rec["fit_split"] != "train" or rec["config_sha256"] != config_sha or rec["script_sha256"] != script_sha
                    or rec["models_sha256"] != file_sha256(model_path)
                    or c4.fixed.base.read(out / "train" / "summary.json")["status"] != "completed"):
                raise ValueError("the independent C4 fitting receipt changed")
        model, codes, ledger, lineage = parent(split)
        if rec is not None and rec["parent"] != lineage:
            raise ValueError("independent C4 coefficients came from a different parent identity")
        reference = c4.OUT / split
        summary = c4.fixed.base.read(reference / "summary.json")
        check = c4.fixed.base.read(reference / "verification.json")
        if (summary["status"] != "completed" or summary["scored_split"] != split
                or summary["script_sha256"] != file_sha256(Path(c4.__file__))
                or summary["config_sha256"] != file_sha256(c4.CONFIG)
                or summary["c3_summary_sha256"] != c3_digest or check["status"] != "passed"):
            raise ValueError("the reference C4 identity changed")
        archive = reference / f"predictions_{SEED}.npz"
        archive_sha = file_sha256(archive)
        if archive_sha != check["recomputed"][str(SEED)]["predictions_sha256"]:
            raise ValueError("frozen C4 anchor or donor archive changed")
        stage = out / split
        status = stage / "summary.json"
        identity = dict(config_sha256=config_sha, implementation_sha256=script_sha, parent=lineage,
                        reference_predictions_sha256=archive_sha,
                        reference_support_sha256=file_sha256(reference / "anchor_support.csv"),
                        reference_summary_sha256=file_sha256(reference / "summary.json"))
        if status.exists():
            if c4.fixed.base.read(status)["identity"] != identity:
                raise ValueError("completed C4 repeat changed identity")
            return
        # Decode only the reference site. Motif IDs from the original
        # vocabulary choose the retained physical windows only.
        meta, levels, support = c4.cohort(ledger, split, c4.fixed.base.read(c4.c3.OUT / "summary.json")["lineage"])
        old_support = pd.read_csv(reference / "anchor_support.csv").query("seed == @SEED")
        with np.load(archive, allow_pickle=False) as old:
            selected, donors = frozen_window_rows(meta, support.data_valid.to_numpy(), old_support, old)
            expected = cfg["window_source"][split]
            if (len(selected), selected.subject.nunique(), meta.subject.nunique()) != (
                    expected["anchors"], expected["scored_people"], expected["planned_people"]):
                raise ValueError("frozen C4 anchors or person denominator changed")
            panel = c4.fixed.base.read(c4.fixed.PANEL_DIR / "panel.json")
            population = ledger.loc[ledger.split.eq(split)]
            local_indices = pd.Index(population.id).get_indexer(meta.id)
            independent_indices = pd.Index(ledger.id).get_indexer(meta.id)
            if (local_indices < 0).any() or (independent_indices < 0).any():
                raise ValueError("selected C4 event absent from independent vocabulary export")
            with np.load(c4.fixed.PANEL_DIR / f"{split}.npz", allow_pickle=False) as source:
                np.testing.assert_array_equal(source["events"], population.id)
                scale = source["scale"][local_indices, 1, SOURCE_CHILD] / panel["gains"][c4.c3.SUPPORT["task"]]
            ids = codes[independent_indices, 2:, SOURCE_CHILD]
            native = decode_source(model.nets[1], ids, scale)
            people, arrays = fit_and_score(out, split, meta, levels, support.data_valid.to_numpy(),
                                          native, selected, donors)
            np.testing.assert_allclose(arrays["target"], old["target"], rtol=1e-13, atol=1e-15)
            np.testing.assert_allclose(arrays["fit_sd"], old["fit_sd"], rtol=1e-13, atol=1e-15)
            np.testing.assert_allclose(arrays["predictions"][:, :5], old["predictions"][:, :5],
                                       rtol=1e-12, atol=1e-13)
            donor_rows = old["donor_event_rows"]
            arrays["prior_hard_predictions"] = old["predictions"][:, 5:]
            raw_surface = c4.slot_shape(old["native_source_raw_levels"], np.arange(13))
            hard_surface = c4.slot_shape(old["native_source_hard_leaves"].sum(1), np.arange(13))
            old_people = c4.score_people(meta, selected, old["target"], old["predictions"], old["fit_sd"],
                                         raw_surface, hard_surface)
        fields = ["hard", *(f"hard_{color}_NMSE" for color in c4.c3.SUPPORT["colors"])]
        pd.testing.assert_series_equal(people.subject, old_people.subject)
        paired = (people[fields] - old_people[fields]).add_prefix("independent_minus_reference_")
        paired.insert(0, "subject", people.subject)
        contrasts, decision = c4.interpret(people, expected["planned_people"])
        if split == "train":
            write_json(receipt_path, dict(fit_split=split, config_sha256=config_sha, script_sha256=script_sha,
                                         parent=lineage, models_sha256=file_sha256(model_path)))
        arrays.update(ids=meta.id.to_numpy(dtype=str), event_row=selected.event_row.to_numpy(),
                      anchor=selected.anchor.to_numpy(), donor_event_rows=donor_rows, methods=np.asarray(c4.METHODS),
                      native_source_raw_levels=levels[:, 0], native_source_hard_leaves=native.mean(3),
                      native_source_hard_waveforms=native, hard_ids=ids, native_scale=scale)
        artifact = stage / "predictions.npz"
        save_npz_atomic(artifact, **arrays)
        c4.make_cases(stage, SEED, selected, arrays).assign(
            reference_anchor_seed=SEED, aligned_parent_seed=43,
        ).to_csv(stage / "cases.csv", index=False)
        for name, frame in (("people", people), ("contrasts", contrasts), ("anchor_support", old_support),
                            ("paired_parent", paired)):
            frame.to_csv(stage / f"{name}.csv", index=False)
        verify(stage, meta, selected, people)
        (stage / "resolved.yaml").write_text(CONFIG.read_text())
        write_json(status, dict(status="completed", identity=identity, split=split, scoped=cfg["scope"],
                                fitted_receipt_sha256=file_sha256(receipt_path),
                                **expected, decision=decision,
                                parent_change_nmse=paired.drop(columns="subject").mean().to_dict(),
                                nmse=people.loc[people.status.eq("scored"), list(c4.METHODS)].mean().to_dict(),
                                wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
                                peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def verify(stage, meta, selected, people):
    from PIL import Image

    artifact = stage / "predictions.npz"
    with np.load(artifact, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["ids"], meta.id)
        np.testing.assert_array_equal(arrays["event_row"], selected.event_row)
        np.testing.assert_array_equal(arrays["anchor"], selected.anchor)
        np.testing.assert_array_equal(arrays["native_source_hard_leaves"], arrays["native_source_hard_waveforms"].mean(3))
        raw, hard = [c4.slot_shape(a, np.arange(13)) for a in (
            arrays["native_source_raw_levels"], arrays["native_source_hard_leaves"].sum(1))]
        scores = c4.score_people(meta, selected, arrays["target"], arrays["predictions"], arrays["fit_sd"], raw, hard)
        pd.testing.assert_frame_equal(scores, people)
        pd.testing.assert_frame_equal(scores, pd.read_csv(stage / "people.csv"), atol=1e-12, rtol=1e-12)
    with Image.open(stage / f"cases_{SEED}.png") as fig:
        figsize = fig.size
        fig.verify()
    write_json(stage / "verification.json", dict(
        status="passed", people_rows=len(people), scored_anchor_rows=len(selected), figure_px=figsize,
        predictions_sha256=file_sha256(artifact), both_hb_branches_and_colors_verified=True,
        same_reference_raw_history_donors_target_and_fit_scales=True, person_scores_recomputed=True,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dry-run", "train", "validation", "replay"))
    args = parser.parse_args()
    cfg, out = contract()
    if args.stage == "dry-run":
        print(f"{cfg['experiment_id']} | independent Hb S+O | fixed reference windows")
        return
    splits = ("train", "validation") if args.stage == "replay" else (args.stage,)
    for split in splits:
        run_stage(cfg, out, split)
    if len(splits) == 2:
        decisions = {split: c4.fixed.base.read(out / split / "summary.json")["decision"] for split in splits}
        write_json(out / "summary.json", dict(status="completed", experiment_id=cfg["experiment_id"],
                                             decisions=decisions, interpretation=cfg["interpretation"]))


if __name__ == "__main__":
    main()
