"""Distinguish the fitted model's state-dependent lag adjustment from its history prediction."""
import json
import numpy as np
import pandas as pd
import torch
import yaml

import train_open_mind_direction as parent
from run_dual_component_tokenizer import owner_lock
from src.foundation.mind_direction import LagReadout
from src.utils.io import file_sha256

CONFIG = parent.VENDOR_CONFIG.with_name("open_mind_lag_replay_v1.yaml")
BASE = parent.ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind"
OUTPUT = BASE / "lag_intervention_v1"


@torch.inference_mode()
def interventions(model, eeg, hist, delays, train_context):
    """Keep each episode's own baseline; clamp only the input to its lag-adjustment layer."""
    state = model.history(hist)
    paired = model(eeg, hist, delays)
    weights = model.lag_weights(state, delays)
    fixed_state = train_context.expand_as(state)
    fixed_weights = model.lag_weights(fixed_state, delays)
    handle = model.state_adjustment.register_forward_pre_hook(
        lambda module, args: (train_context.expand_as(args[0]),))
    try:
        fixed = model(eeg, hist, delays)
    finally:
        handle.remove()
    equal = model(eeg, hist, delays, equal_time=True)
    return {"paired": (paired, weights), "fixed_state": (fixed, fixed_weights),
            "uniform": (equal, torch.full_like(weights, 1 / weights.shape[2]))}


def replay_fit(meta, data, fit, checkpoint, cfg):
    side, seed = fit["side"], fit["seed"]
    eeg, history, target = parent.paired_inputs(data, meta, side, "paired", meta.donor.to_numpy())
    tr = np.flatnonzero(meta.split.eq("train"))
    val = np.flatnonzero(meta.split.eq("validation"))
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    transform = stored["fit_state"]
    h = parent.normalize(history, tuple(x.numpy() for x in transform["history"]))
    x = parent.normalize(eeg[val], tuple(a.numpy() for a in transform["eeg"]), waveform=True)
    d = torch.as_tensor(data["delay"][val])
    sd = transform["target_sd"].numpy()
    model = LagReadout(eeg.shape[2], history.shape[1], target.shape[-1], cfg["training"]["width"],
                       cfg["training"]["bands"])
    model.load_state_dict(stored["weights"])
    model.eval()
    w = parent.participant_weights(meta, tr)
    np.testing.assert_allclose(w.sum(), 1)
    with torch.inference_mode():
        context = torch.from_numpy(np.average(model.history(h[tr]).numpy(), weights=w, axis=0).astype("f"))
        predictions = interventions(model, x, h[val], d, context)
    paired, weights = predictions["paired"]
    with np.load(checkpoint.with_suffix(".npz"), allow_pickle=False) as retained:
        np.testing.assert_array_equal(val, retained["held"])
        np.testing.assert_array_equal(target[val], retained["truth"])
        np.testing.assert_array_equal(sd, retained["fitting_sd"])
        np.testing.assert_allclose(paired.numpy(), retained["paired"]/sd, atol=2e-6, rtol=3e-6)
        np.testing.assert_allclose(weights.numpy(), retained["lag_weights"], atol=2e-6, rtol=2e-6)
    rows = []
    for name, (pred, applied) in predictions.items():
        np.testing.assert_allclose(applied.sum(2).numpy(), 1, atol=2e-6)
        score = parent.by_person((pred.numpy() - target[val]/sd)**2, meta, val)
        movement = np.sqrt(parent.by_person((pred - paired).square().numpy(), meta, val))
        # With the target time held fixed, a change in expected lag is equal in
        # magnitude to the change in expected source time.
        shift = 1000 * ((applied - weights) * d[..., None]).sum(2).abs().numpy()
        millis = parent.by_person(shift, meta, val)
        for person in score.index:
            rows.append(dict(side=side, seed=seed, mode=name, subject=person, nmse=score[person],
                             normalized_prediction_rms=movement[person], mean_abs_lag_shift_ms=millis[person]))
    return rows


def summarize(table):
    per_person = table.groupby(["side", "mode", "subject"])[
        ["nmse", "normalized_prediction_rms", "mean_abs_lag_shift_ms"]].mean()
    summary = per_person.groupby(["side", "mode"]).mean().reset_index().to_dict("records")
    rng = np.random.default_rng(61205)
    contrasts = []
    for side in sorted(per_person.index.unique("side")):
        wide = per_person.loc[side].nmse.unstack("mode")
        draws = rng.integers(len(wide), size=(4000, len(wide)))
        for which in ("fixed_state", "uniform"):
            delta = (wide[which] - wide["paired"]).to_numpy()
            lo, hi = np.quantile(delta[draws].mean(1), (.025, .975))
            contrasts.append(dict(side=side, intervention=which, favorable=int((delta > 0).sum()),
                                  people=len(delta), gain=float(delta.mean()), low=float(lo), high=float(hi)))
    return summary, contrasts


def run():
    scope = yaml.safe_load(CONFIG.read_text())
    p = BASE / scope["parent"]
    result = json.loads((p / "summary.json").read_text())
    if result["status"] != "completed":
        raise ValueError("requires terminal MIND v5.1 paired fits")
    cfg = parent.read_config(parent.VENDOR_CONFIG)
    if result["identity"]["config_sha256"] != file_sha256(parent.VENDOR_CONFIG):
        raise ValueError("parent contract differs from the fitted model")
    with owner_lock(OUTPUT):
        if (OUTPUT / "summary.json").exists():
            raise FileExistsError("terminal lag intervention already exists")
        meta = pd.read_csv(p / "mechanism_events_local.csv")
        trial = meta.source_trial_row.to_numpy()
        pre = pd.read_csv(p / "prepared_events_local.csv").iloc[trial].reset_index(drop=True)
        keys = ["split", "subject", "run", "session", "trial_ordinal", "value"]
        pd.testing.assert_frame_equal(meta[keys], pre[keys])
        prep = p / "prepared_inputs_local.npz"
        receipt = json.loads((p / "prepared_receipt.json").read_text())
        if receipt["identity"] != result["identity"] or receipt["files"][prep.name] != file_sha256(prep):
            raise ValueError("prepared model inputs differ from the parent receipt")
        with np.load(prep, allow_pickle=False) as a:
            data = {k:a[k][trial] for k in ("history", "eeg", "target", "delay")}
        fits = json.loads((p / "fits.json").read_text())["final"]
        selected = [f for f in fits if f["family"] == "mechanism" and f["arm"] == "paired"]
        if {(f["side"], f["seed"]) for f in selected} != {
                (s, n) for s in parent.SIDES for n in cfg["training"]["seeds"]}:
            raise ValueError("missing frozen paired side or seed")
        table, identities = [], {}
        for fit in selected:
            checkpoint = (parent.ROOT / fit["path"]).with_suffix(".pt")
            recorded = p / "fit_receipts" / f"mechanism_paired_{fit['side']}_{fit['seed']}_final.json"
            digest = file_sha256(checkpoint)
            if digest != json.loads(recorded.read_text())["files"][str(checkpoint.relative_to(parent.ROOT))]:
                raise ValueError("trained checkpoint differs from the parent receipt")
            identities[checkpoint.name] = digest
            table.extend(replay_fit(meta, data, fit, checkpoint, cfg))
        table = pd.DataFrame(table)
        table.to_csv(OUTPUT / "people_local.csv", index=False)
        means, comparisons = summarize(table)
        payload = dict(status="completed", experiment_id=scope["experiment_id"],
                       parent_summary_sha256=file_sha256(p / "summary.json"),
                       contract_sha256=file_sha256(CONFIG), fitted_checkpoints=identities,
                       people=int(meta.loc[meta.split.eq("validation"), "subject"].nunique()),
                       validation_trials=int(meta.split.eq("validation").sum()), means=means, paired=comparisons)
        parent.atomic(OUTPUT / "summary.json", payload)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
