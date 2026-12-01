"""Check the native direction schedule and replay the frozen practical EEG substitutions."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import yaml

import train_open_mind_direction as primary
from run_dual_component_tokenizer import owner_lock
from src.foundation.mind_direction import DirectionReadout
from src.utils.io import file_sha256

CONFIG = primary.VENDOR_CONFIG.with_name("open_mind_schedule_replay_v1.yaml")
BASE = primary.ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind"
OUT = BASE / "schedule_replay_v1"


def phase_donors(meta, seed):
    # This predictor is constructed from the deployment-available trial order only.
    phase = meta.drop(columns="value").assign(value=meta.trial_ordinal % 2)
    return primary.matched_donors(phase, seed, conditional=True)


def schedule_audit(meta, seed):
    groups = [*primary.LEVEL]
    ordered = meta.sort_values([*groups, "trial_ordinal"]).copy()
    blocks = ordered.groupby(groups)
    if not blocks.trial_ordinal.apply(lambda x: np.array_equal(x, np.arange(1, 21))).all():
        raise ValueError("native acquisition half has missing or duplicate trial ordinals")
    if not (blocks[primary.CLOCKS].diff().dropna() > 0).all().all():
        raise ValueError("native clocks disagree with the within-half order")
    if set(meta.loc[meta.split.eq("train"), "subject"]) & set(meta.loc[meta.split.eq("validation"), "subject"]):
        raise ValueError("calibration and scoring participants overlap")
    ordered["first"] = blocks.value.transform("first")
    previous = blocks.value.shift()
    ordered["transition"] = previous.notna()
    ordered["switched"] = ordered.transition & ordered.value.ne(previous)
    starts = ordered[ordered.trial_ordinal.eq(1)]
    fit_start = starts[starts.split.eq("train")].copy()
    fit_start["second_class"] = fit_start.value % 2
    probability = fit_start.groupby(["session", "subject"]).second_class.mean().groupby("session").mean()
    unknown_bit = (probability > .5).astype(int)
    valid = ordered[ordered.split.eq("validation")].copy()
    anchored_bit = valid["first"].to_numpy() % 2
    alternation = (valid.trial_ordinal.to_numpy() - 1) % 2
    y = valid.value.to_numpy() % 2
    valid["unknown_correct"] = (valid.session.map(unknown_bit).to_numpy() ^ alternation) == y
    valid["anchored_correct"] = (anchored_bit ^ alternation) == y
    calibration = valid.trial_ordinal.gt(1).to_numpy()
    def accuracy(frame, field):
        return float(primary.by_person(frame[field].to_numpy(), frame.reset_index(drop=True),
                                       np.arange(len(frame))).mean())
    donors = {"original_nearest": meta.donor.to_numpy(), "same_parity": phase_donors(meta, seed)}
    quality = {}
    for method, donor in donors.items():
        if len(set(donor)) != len(meta) or np.any(donor < 0):
            raise ValueError("donor support is incomplete")
        source = meta.iloc[donor].reset_index(drop=True)
        pd.testing.assert_frame_equal(source[groups], meta[groups])
        match = (source.value == meta.value).to_numpy()
        gaps = np.abs(source[primary.CLOCKS].to_numpy() - meta[primary.CLOCKS].to_numpy())
        if np.any(gaps < 26):
            raise ValueError("substitution is not disjoint on both devices")
        quality[method] = {split:dict(rows=int(take.sum()), same_direction=int(match[take].sum()),
            median_gap_seconds=dict(zip(primary.CLOCKS, np.median(gaps[take], axis=0).tolist())),
            minimum_gap_seconds=dict(zip(primary.CLOCKS, gaps[take].min(axis=0).tolist())))
            for split in ("train", "validation") for take in [meta.split.eq(split).to_numpy()]}
    levels = []
    for (split, session), part in ordered.groupby(["split", "session"]):
        opening = part[part.trial_ordinal.eq(1)]
        levels.append(dict(split=split, session=int(session), halves=len(opening),
            first_direction_counts={str(int(k)):int(v) for k,v in opening.value.value_counts().items()},
            transitions=int(part.transition.sum()), direction_switches=int(part.switched.sum())))
    return dict(chronology=levels, substitution=quality,
        unknown_start=dict(scored=len(valid), ba=accuracy(valid, "unknown_correct"),
                           fit_start_probability_second={str(k):v for k,v in probability.items()}),
        revealed_start=dict(disclosed=int((~calibration).sum()), scored=int(calibration.sum()),
                            ba=accuracy(valid.iloc[calibration], "anchored_correct"))), donors


def score_frozen(p, meta, donors, cfg):
    held = np.flatnonzero(meta.split.eq("validation"))
    src = meta.source_trial_row.to_numpy()
    prep = p / "prepared_inputs_local.npz"
    if json.loads((p / "prepared_receipt.json").read_text())["files"][prep.name] != file_sha256(prep):
        raise ValueError("prepared inputs differ from the frozen analysis")
    with np.load(prep, allow_pickle=False) as pack:
        eeg = pack["eeg"][src, :, :8]
        hb = pack["history"][src, -3:].reshape(len(meta), -1)
    fits = json.loads((p / "fits.json").read_text())["final"]
    paired = [f for f in fits if f["family"]=="utility" and f["arm"]=="fusion_trainable"]
    if sorted(f["seed"] for f in paired) != sorted(cfg["training"]["seeds"]):
        raise ValueError("missing fitted early fusion seed")
    rows = []
    for f in paired:
        checkpoint = (primary.ROOT / f["path"]).with_suffix(".pt")
        receipt = p / "fit_receipts" / f"utility_fusion_trainable_all_{f['seed']}_final.json"
        if file_sha256(checkpoint) != json.loads(receipt.read_text())["files"][str(checkpoint.relative_to(primary.ROOT))]:
            raise ValueError("checkpoint differs from the parent fit")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = DirectionReadout(eeg.shape[2], hb.shape[-1], width=cfg["training"]["width"], bands=cfg["training"]["bands"])
        model.load_state_dict(ck["weights"])
        model.eval()
        normal = {k:tuple(a.numpy() for a in t) for k,t in ck["fit_state"].items()}
        with np.load(checkpoint.with_suffix(".npz"), allow_pickle=False) as ref:
            np.testing.assert_array_equal(held, ref["held"])
            for method, lookup in {"intact":None, **donors}.items():
                logits = primary.predict_utility(model, normal, eeg, hb, meta, held, donors=lookup)
                if method in ("intact", "original_nearest"):
                    key = "fusion_trainable" if method == "intact" else "label_blind_eeg_donor"
                    np.testing.assert_allclose(logits, ref[key], rtol=1e-6, atol=1e-6)
                metrics = primary.utility_metrics(logits, meta, held, False, cfg["scoring"]["probability_floor"])
                scores = {k:primary.by_person(metrics[v], meta, held) for k,v in (("ba","correct"),("nll","nll"))}
                for subj in scores["ba"].index:
                    rows.append(dict(subject=subj, seed=f["seed"], method=method,
                                     ba=scores["ba"][subj], nll=scores["nll"][subj]))
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "people_local.csv", index=False)
    people = scores.groupby(["subject","method"])[["ba","nll"]].mean()
    contrasts = []
    rng = np.random.default_rng(cfg["scoring"]["seed"])
    for metric, sign in (("ba",1),("nll",-1)):
        table = people[metric].unstack()
        for method in donors:
            delta = sign * (table.intact - table[method])
            contrasts.append(dict(metric=metric, reference=method,
                **primary.paired_interval(delta, cfg["scoring"]["bootstrap_people"], rng)))
    return dict(means=people.groupby("method").mean().to_dict(orient="index"), paired=contrasts)


def run(stage):
    scope = yaml.safe_load(CONFIG.read_text())
    cfg = primary.read_config(primary.VENDOR_CONFIG)
    p = BASE / scope["parent"]
    ledger = p / "utility_events_local.csv"
    meta = pd.read_csv(ledger)
    audit, donors = schedule_audit(meta, cfg["scoring"]["seed"])
    result = dict(status="completed", experiment_id=scope["experiment_id"], contract_sha256=file_sha256(CONFIG),
                  events_sha256=file_sha256(ledger), **audit)
    with owner_lock(OUT):
        dest = OUT / "chronology.json"
        if dest.exists():
            if json.loads(dest.read_text()) != result:
                raise ValueError("chronology differs on second replay")
        else:
            primary.atomic(dest, result)
        if stage == "frozen":
            if (OUT / "summary.json").exists():
                raise FileExistsError("terminal schedule replay already exists")
            if json.loads((p / "summary.json").read_text())["status"] != "completed":
                raise ValueError("requires terminal external direction fits")
            primary.atomic(OUT / "summary.json", dict(status="completed", chronology_sha256=file_sha256(dest),
                parent_sha256=file_sha256(p / "summary.json"), **score_frozen(p, meta, donors, cfg)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("chronology", "frozen"))
    torch.set_num_threads(1)
    run(parser.parse_args().stage)
