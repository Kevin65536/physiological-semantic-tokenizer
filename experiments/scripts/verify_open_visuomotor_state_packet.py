"""Replay installed state words and check participant-level physical and behavioral errors."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

import fit_open_visuomotor_latency as parent
import fit_open_visuomotor_state_packet as state
from fetch_open_cmx import atomic_json
from src.utils.io import file_sha256


def checked_decode(payload, sensor, book, mode):
    if mode == "full_byte":
        ids = payload
    else:
        # Decode the four received bits directly, independently of the encoding library.
        bits = np.unpackbits(payload, bitorder="big").reshape(-1, 8)
        ids = bits[:, 4 * sensor : 4 * (1 + sensor)] @ np.array([8, 4, 2, 1])
    axis = "eeg" if sensor == 0 else "optical"
    prefix = mode + "_" + axis + "_"
    return book[prefix + "centers"][ids] * book[prefix + "scale"] + book[prefix + "mean"]


def mean_by_person(meta, error):
    f = meta[["subject", "block"]].copy()
    f["loss"] = error
    return f.groupby(["subject", "block"]).loss.mean().groupby("subject").mean()


def run():
    cfg = yaml.safe_load(state.CONFIG.with_name("open_visuomotor_state_packet_v1_2.yaml").read_text())
    source_cfg = state.CONFIG.with_name(cfg["parent"])
    source = parent.ROOT / yaml.safe_load(source_cfg.read_text())["output"]
    out = parent.ROOT / cfg["output"]
    result = json.loads((out / "summary_public.json").read_text())
    if result["status"] != "completed":
        raise ValueError("packet verification requires a fitted and assessed study")
    for name, digest in result["evidence"].items():
        if file_sha256(out / name) != digest:
            raise ValueError(f"changing state evidence: {name}")
    meta, fields, offered, definitions, receipt = parent.read_prepared(
        source, contract_sha=file_sha256(source_cfg)
    )
    if receipt != result["parent_receipt_sha256"]:
        raise ValueError("state study does not match the source feature contract")
    idx = pd.read_csv(out / "packet_slot_indices_local.csv").trial_row.to_numpy()
    np.testing.assert_array_equal(idx, np.flatnonzero(offered[0] & offered[1]))
    slots = meta.iloc[idx].reset_index(drop=True)
    held = slots.split.eq("assessment").to_numpy()
    measured = [p[idx] for p in fields[1:]]
    feature_cols = [
        [definitions["eeg_names"].index(k) for k in state.SCALP],
        [definitions["optical_names"].index(k) for k in state.OPTICAL],
    ]
    observed = pd.read_csv(out / "seed_people_local.csv")
    checks = []
    for seed in state.SEEDS:
        with np.load(out / f"books_{seed}_local.npz", allow_pickle=False) as book, np.load(
            out / f"packets_{seed}_local.npz", allow_pickle=False
        ) as wire:
            for arm in ["vector", "product", "all_eeg", "all_optical"]:
                payload = wire[arm]
                if payload.dtype != np.uint8 or len(payload) != len(idx) or payload.nbytes != len(idx):
                    raise ValueError("wire size is not exactly one byte per registered event")
                if arm in ("vector", "product"):
                    recon = [checked_decode(payload, i, book, arm) for i in (0, 1)]
                elif arm == "all_eeg":
                    recon = [
                        checked_decode(payload, 0, book, "full_byte"),
                        book["all_eeg_conditional_decoder"][payload],
                    ]
                else:
                    recon = [
                        book["all_optical_conditional_decoder"][payload],
                        checked_decode(payload, 1, book, "full_byte"),
                    ]
                parts = []
                for i, port in enumerate(["eeg", "optical"]):
                    c = feature_cols[i]
                    delta = (measured[i][held][:, c] - recon[i][held][:, c]) / book[
                        "vector_" + port + "_scale"
                    ][c]
                    parts.append(np.square(delta).mean(axis=1))
                means = mean_by_person(slots[held], (parts[0] + parts[1]) / 2)
                reported = observed[
                    (observed.seed == seed) & (observed.arm == arm) & (observed.endpoint == "physical_nmse")
                ]
                np.testing.assert_allclose(
                    means, reported.set_index("subject").loc[means.index].value, rtol=1e-11, atol=1e-11
                )
                checks.append(
                    dict(seed=seed, arm=arm, decoded_bytes=len(payload), scored_trials=int(held.sum()))
                )
    # Reproduce the public receiver with the published book, then check the independent joystick endpoint.
    public = json.loads((out / "reference_receiver_public.json").read_text())
    if public["book_sha256"] != file_sha256(out / "reference_book_public.npz"):
        raise ValueError("installed public readout references a different book")
    model = parent.restore(public["model"]["readout"])
    seed = public["seed"]
    with np.load(out / "reference_book_public.npz", allow_pickle=False) as book, np.load(
        out / f"packets_{seed}_local.npz", allow_pickle=False
    ) as wire:
        decoded = [checked_decode(wire["vector"][held], i, book, "vector") for i in (0, 1)]
    estimated = model.predict(fields[0][idx][held], *decoded)
    with np.load(out / f"latencies_before_assessment_labels_{seed}_local.npz", allow_pickle=False) as frozen:
        np.testing.assert_allclose(estimated, frozen["byte_additive"], atol=1e-12, rtol=1e-12)
    rt, valid, _ = parent.read_targets(source / "targets_local.csv", meta, "assessment")
    correct = valid[idx][held]
    errors = np.abs(estimated[correct] - rt[idx][held][correct]) * 1000
    means = mean_by_person(slots[held].iloc[np.flatnonzero(correct)], errors)
    reported = observed[
        (observed.seed == seed) & (observed.arm == "byte_additive") & (observed.endpoint == "latency_mae_ms")
    ]
    np.testing.assert_allclose(
        means, reported.set_index("subject").loc[means.index].value, rtol=1e-11, atol=1e-11
    )
    predecessor = out.with_name("state_packet_v1_1")
    if file_sha256(predecessor / "summary_public.json") != cfg["predecessor_summary_sha256"]:
        raise ValueError("the comparison must preserve the original state/readout package")
    verified_arms = {}
    slot_replays = 0
    for seed in state.SEEDS:
        fitted = json.loads((out / f"receivers_{seed}_local.json").read_text())["models"]
        for name, active in {
            "task_history": (False, False),
            "byte_eeg": (True, False),
            "byte_optical": (False, True),
            "byte_additive": (True, True),
        }.items():
            installed = fitted[name]["readout"]
            present = tuple(installed[k + "_scale"] is not None for k in ("eeg", "optical"))
            if present != active:
                raise ValueError("receiver consumes signals outside its declared ports")
            verified_arms[name] = list(present)
        with np.load(predecessor / f"packets_{seed}_local.npz") as old, np.load(
            out / f"packets_{seed}_local.npz"
        ) as new:
            for name in old.files:
                np.testing.assert_array_equal(old[name], new[name])
                slot_replays += len(old[name])
        file = f"latencies_before_assessment_labels_{seed}_local.npz"
        with np.load(predecessor / file) as old, np.load(out / file) as new:
            for name in set(old.files) - {"byte_eeg", "byte_optical", "task_history"}:
                np.testing.assert_array_equal(old[name], new[name])
    atomic_json(
        out / "verification_public.json",
        dict(
            status="passed",
            summary_sha256=file_sha256(out / "summary_public.json"),
            public_receiver_held_replays=len(estimated),
            independent_behavioral_scores=len(errors),
            exact_publication_subject_unit=means.size,
            wire_checks=checks,
            independently_checked_receiver_ports=verified_arms,
            identical_predecessor_wire_bytes=slot_replays,
            unchanged_additive_predictions_all_seeds=True,
            verifier_sha256=file_sha256(__file__),
        ),
    )


if __name__ == "__main__":
    run()
