"""Train-person screen of paired EEG/Hb for a separately measured native EOG target."""

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

import evaluate_four_stream_tasks as task_features
import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import owner_lock
from score_four_stream_reverse_physiology import (
    alternatives, fit_fold, folds, hb_features, linear_kernel, predict_kernel, standardized,
)
from score_four_stream_whole_eeg import CONFIG as DONOR_CONTRACT, near_pairs
from src.data.downstream_input_cache import DownstreamInputDataset
from src.data.physiology_measurement_adapter import measurement_unit_conversion
from src.data.unified_physiology import load_native_eeg_record
from src.foundation.typed_span import observed_view
from src.utils.io import file_sha256, save_npz_atomic


CONFIG = fixed.CONFIG.with_name("four_stream_eog_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
TARGET = CFG["target"]
SITES = 4
SLOTS = 15
COLORS = (TARGET["primary"], TARGET["secondary"])
METHODS = ("paired", *CFG["references"])
INPUT_ONLY = ("donor_input", "shift_minus_3", "shift_plus_3", "spatial_swap")
FITTED = ("paired", "eeg_only", "eeg_capacity", "hb_only", "hb_amplitude", "donor_fit_and_input")


def validate():
    if (CFG["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
            or fixed.ROOT / CFG["panel"] != fixed.PANEL_DIR or CFG["task"] != "wg"
            or list(CFG["site_order"].values()) != [*fixed.expanded.CFG["sites"]["wg"], ["HbO", "HbR"]]
            or COLORS != ("VEOG", "HEOG") or TARGET["band_hz"] != [0.5, 15]
            or TARGET["rate_hz"] != 200 or TARGET["slot_s"] != 2 or TARGET["window"] != [-5, 25]
            or set(METHODS) != {*INPUT_ONLY, *FITTED, "phase_template"}
            or CFG["near_donor"]["owner"] != DONOR_CONTRACT.name
            or CFG["gate"] != {"minimum_nmse_gain": 0.02, "positive_people_fraction": 0.75}):
        raise ValueError("EOG physical endpoint, site or scope contract changed")


def eog_activity(window):
    rate = TARGET["rate_hz"]
    samples = rate * TARGET["slot_s"]
    if window.shape[-2:] != (SLOTS * samples, len(COLORS)) or not np.isfinite(window).all():
        raise ValueError("incomplete finite EOG window")
    square = window.reshape(*window.shape[:-2], SLOTS, samples, len(COLORS)) ** 2
    return 20 * np.log10(np.sqrt(square.mean(-2)).clip(min=TARGET["floor_uv"]))


def joined_record(cache, events):
    """Resolve only registered train events and their associated native EEG records."""
    keyed = {sample["id"]: sample for sample in cache.samples}
    for _, cells in events.groupby(["subject", "record"], sort=True):
        samples = [keyed[row.id] for row in cells.itertuples()]
        if (
            {s["split"] for s in samples} != {"train"}
            or {s["task"] for s in samples} != {"wg"}
            or {s["record"] for s in samples} != {"cnt_wg"}
            or {s["subject"] for s in samples} != {cells.subject.iloc[0]}
            or {s["dataset"] for s in samples} != {"simultaneous_eeg_nirs"}
            or any(s["event_relative_start_s"] != -5 or s["duration_s"] != 30 or s["partial"] for s in samples)
        ):
            raise ValueError("native EOG join would cross the registered training panel")
        np.testing.assert_allclose(
            np.asarray([[r[x] for x in ("eeg_start_s", "hb_start_s")] for r in samples]),
            cells[["eeg_start", "hb_start"]].to_numpy(), atol=1e-6, rtol=0,
        )
        keys = {s["join_key"] for s in samples}
        if len(keys) != 1:
            raise ValueError("multiple registered native EOG files within one record")
        yield cells, cache.records[keys.pop()]


def extract_eog(events):
    view = DownstreamInputDataset(fixed.native.CACHE, split="train", task="wg")
    rate = TARGET["rate_hz"]
    samples = SLOTS * rate * TARGET["slot_s"]
    waveform = np.full((len(events), samples, len(COLORS)), np.nan)
    traces = []
    sos = butter(4, TARGET["band_hz"], fs=rate, btype="bandpass", output="sos")
    for group, rec in joined_record(view, events):
        state = rec.manifest["measurement"]["eeg_preprocessing_state"]
        expected = Path(state["source_path"]).resolve()
        allowed = {Path(source["path"]).resolve(): source["sha256"] for source in rec.manifest["source_files"]}
        if (expected not in allowed or file_sha256(expected) != allowed[expected]
                or state["signal_branch"] != "raw_with_ocular_artifact"
                or set(COLORS) & set(rec.manifest["measurement"]["eeg_channel_names"])):
            raise ValueError("EOG must come from independent auxiliary channels of the registered EEG source")
        raw = load_native_eeg_record(fixed.ROOT, rec)
        if (raw.source_path.resolve() != expected or raw.sample_rate_hz != rate
                or raw.auxiliary_values is None or set(raw.auxiliary_channel_names) != set(COLORS)):
            raise ValueError("unexpected auxiliary EOG record identity or sampling rate")
        spec = measurement_unit_conversion(raw.native_unit, quantity="electric_potential",
                                           evidence=raw.unit_evidence, group=raw.native_unit)
        if spec["output_unit"] != "uV" or spec["unit_status"] != "verified":
            raise ValueError("EOG measurement conversion must be verified")
        channels = [raw.auxiliary_channel_names.index(c) for c in COLORS]
        source = raw.auxiliary_values[:, channels]
        if not np.isfinite(source).all():
            raise ValueError(f"nonfinite independent EOG in {rec.canonical_subject_id}")
        filtered = sosfiltfilt(sos, source * spec["factor"], axis=0)
        starts = np.rint(group.eeg_start.to_numpy() * rate).astype(int)
        if (starts < 0).any() or (starts + samples > len(source)).any():
            raise ValueError("unavailable original EOG clock support")
        waveform[group.index] = np.stack([filtered[a:a + samples] for a in starts])
        traces.append(dict(subject=rec.canonical_subject_id, record=rec.base_record_id,
                           path=str(expected.relative_to(fixed.ROOT)), hash=allowed[expected],
                           channels=list(COLORS), sample_rate=raw.sample_rate_hz, samples=len(source),
                           events=len(group), unit=spec))
    return eog_activity(waveform), waveform.astype(np.float32), traces


def features(eeg, hb, scales, gain):
    source = observed_view(hb, torch.zeros(hb.shape[:3], dtype=torch.bool), 1, hb.new_ones(SITES))
    hb_uv = source * (scales[:, 1] / gain)[:, :, None, None]
    ex, _ = task_features.raw_features(eeg * scales[:, 0, :, None, None], hb_uv)
    return ex.reshape(len(ex), -1).numpy().astype(float), hb_features(hb_uv).astype(float)


def estimate(eeg, source, amplitude, target, train, held, ridge):
    zero = np.zeros_like(target)
    paired = fit_fold(eeg, source, target, zero, train, held, ridge)
    z, q = standardized(eeg[train], eeg[held])
    ee, (qe,) = linear_kernel(z, q)
    z, q = standardized(amplitude[train], amplitude[held])
    hb, (qh,) = linear_kernel(z, q)
    paired["hb_amplitude"] = predict_kernel(ee + hb, qe + qh, target[train], ridge)
    paired["phase_template"] = target[train].mean(0)[None].repeat(len(held), axis=0)
    return paired


def fit_oof(meta, eeg, hb, target):
    people = meta.subject.to_numpy()
    source = {name: array.reshape(len(meta), -1) for name, array in
              alternatives(hb, meta.donor_index.to_numpy()).items()}
    amplitude = np.concatenate([hb.mean(2), hb.std(2)], -1).reshape(len(meta), -1)
    all_rows = np.arange(len(meta))
    settings = CFG["fit"]
    ridge = settings["ridge"]
    estimate_all = np.full((len(meta), len(METHODS), SLOTS, len(COLORS)), np.nan)
    variance = np.full((len(meta), SLOTS, len(COLORS)), np.nan)
    tuning = []
    for fit, held in folds(all_rows, people, settings["outer_person_folds"]):
        scores = {arm: [] for arm in FITTED}
        for a, b in folds(fit, people, settings["tuning_person_folds"]):
            alt = estimate(eeg, source, amplitude, target, a, b, ridge)
            scale = target[a, :, 0].std(0)
            if not (scale > 0).all():
                raise ValueError("no finite fitting VEOG activity variation")
            for arm, errors in scores.items():
                loss = (((alt[arm][..., 0] - target[b, :, 0]) / scale) ** 2).mean(-1)
                errors.extend(loss[:, people[b] == name].mean(1) for name in np.unique(people[b]))
        curves = {arm: np.mean(loss, axis=0) for arm, loss in scores.items()}
        pick = {arm: int(value.argmin()) for arm, value in curves.items()}
        alt = estimate(eeg, source, amplitude, target, fit, held, ridge)
        for j, arm in enumerate(METHODS):
            result = alt[arm]
            if arm != "phase_template":
                result = result[pick["paired" if arm in INPUT_ONLY else arm]]
            estimate_all[held, j] = result
        variance[held] = target[fit].var(0)
        tuning.append(dict(people=sorted(set(people[held])), penalties={arm: ridge[i] for arm, i in pick.items()},
                           train_score={arm: curve.tolist() for arm, curve in curves.items()}))
    if not np.isfinite(estimate_all).all() or not (np.isfinite(variance) & (variance > 0)).all():
        raise ValueError("nonfinite held predictions or unused variance")
    return estimate_all, variance, tuning


def assess(meta, fitted, y, variance):
    square = (fitted - y[:, None]) ** 2
    normalized = square / variance[:, None]
    rows = []
    for name, indices in meta.groupby("subject").indices.items():
        nmse = normalized[indices].mean((0, 2))
        rmse = np.sqrt(square[indices].mean((0, 2)))
        for j, arm in enumerate(METHODS):
            for c, channel in enumerate(COLORS):
                rows.append(dict(subject=name, channel=channel, method=arm, events=len(indices),
                                 nmse=nmse[j, c], delta_nmse=nmse[j, c] - nmse[0, c], rmse_db=rmse[j, c]))
    people = pd.DataFrame(rows)
    contrasts = people.groupby(["channel", "method"]).agg(
        people=("subject", "size"), events=("events", "sum"), nmse=("nmse", "mean"),
        delta_nmse=("delta_nmse", "mean"), positive_people=("delta_nmse", lambda x: int((x > 1e-12).sum())),
    ).reset_index()
    gate = CFG["gate"]
    contrasts["passes"] = contrasts.delta_nmse.ge(gate["minimum_nmse_gain"]) & (
        contrasts.positive_people / contrasts.people >= gate["positive_people_fraction"]
    )
    primary = contrasts[contrasts.channel.eq(TARGET["primary"]) & contrasts.method.ne("paired")]
    return people, contrasts, bool(len(primary) == len(METHODS) - 1 and primary.passes.all())


def synthetic():
    rng = np.random.default_rng(728)
    n = 240
    people = np.repeat([f"p{i:02d}" for i in range(n // 12)], 12)
    donor = np.roll(np.arange(n).reshape(-1, 12), 6, axis=1).ravel()
    meta = pd.DataFrame(dict(subject=people, donor_index=donor))
    eeg = rng.normal(size=(n, SLOTS))
    hb = rng.normal(size=(n, SITES, SLOTS, 2))
    residual = rng.normal(0, .03, (n, SLOTS, 2))
    single = .6 * eeg[..., None] + residual
    plant = 3 * hb[:, 0] + single
    checks = {}
    for name, target in (("positive", plant), ("eeg_only", single)):
        estimates, variance, _ = fit_oof(meta, eeg, hb, target)
        _, table, passed = assess(meta, estimates, target, variance)
        if passed != (name == "positive"):
            raise AssertionError(f"{name} failed: {table.to_dict('records')}")
        checks[name] = table.to_dict("records")
    return dict(status="passed", **checks)


def plot_cases(events, y, feats, predictions):
    slots = np.arange(SLOTS) * 2 - 4
    sample = np.random.default_rng(728).integers(1, len(events))
    loss = (predictions[:, 0, :, 0] - y[:, :, 0]) ** 2
    worst = next(i for i in np.argsort(-loss.mean(-1)) if i not in (0, sample))
    selection = {"fixed": 0, "random": int(sample), "difficult": int(worst)}
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex="col", sharey="col", layout="constrained")
    for (name, i), (left, right) in zip(selection.items(), axes, strict=True):
        left.plot(slots, y[i, :, 0], "k.-", label="Measured VEOG")
        for method, display in (("paired", "EEG + Hb"), ("eeg_only", "Only EEG"), ("donor_input", "Donor Hb")):
            left.plot(slots, predictions[i, METHODS.index(method), :, 0], "--", label=display)
        donor = int(events.donor_index.iloc[i])
        for c, color in enumerate(CFG["site_order"]["colors"]):
            line = right.plot(slots, feats[i, 0, :, c], label=color)[0]
            right.plot(slots, feats[donor, 0, :, c], "--", color=line.get_color(), label=f"Donor {color}")
        left.set(title=f"{name} · {events.subject.iloc[i]}", ylabel="VEOG activity (dB RMS)")
        right.set(title="Hb source · AFF3h", ylabel="Mean Hb (µM)")
    axes[0, 0].legend(ncol=2, fontsize=8)
    axes[0, 1].legend(ncol=2, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Seconds relative to event marker")
    fig.savefig(OUT / "cases.png", dpi=180)
    plt.close(fig)
    return selection


def run():
    with owner_lock(OUT):
        start = time.monotonic()
        if json.loads((OUT / "synthetic.json").read_text())["status"] != "passed":
            raise ValueError("complete the frozen synthetic checks before admitting native EOG")
        record = fixed.base.read(fixed.PANEL_DIR / "panel.json")
        if record["status"] != "completed" or record["identity"] != fixed.panel_identity():
            raise ValueError("fixed training panel lineage changed")
        wave = fixed.PANEL_DIR / "train.npz"
        identity = dict(cfg=file_sha256(CONFIG), donor=file_sha256(DONOR_CONTRACT), panel=record["identity"],
                        train_input=file_sha256(wave), code={name: file_sha256(Path(__file__).with_name(name)) for name in (
                            Path(__file__).name, "score_four_stream_whole_eeg.py", "score_four_stream_reverse_physiology.py",
                        )})
        resolved = OUT / "resolved.json"
        if resolved.exists() and json.loads(resolved.read_text()) != identity:
            raise ValueError("same output already contains a different experiment identity")
        if (OUT / "summary.json").exists():
            return
        fixed.base.save(resolved, identity)
        ledger = fixed.ledger()
        train = ledger[ledger.split.eq("train")]
        rows, missing = near_pairs(train.loc[train.task.eq("wg")])
        if (len(rows) != CFG["near_donor"]["expected_events"]
                or rows.subject.nunique() != CFG["near_donor"]["expected_people"]):
            raise ValueError("registered EOG matching support changed")
        rows.to_csv(OUT / "events.csv", index=False)
        missing.to_csv(OUT / "missing_near_donor.csv", index=False)
        y, wave_eog, lineage = extract_eog(rows)
        fixed.base.save(OUT / "native_sources.json", lineage)
        index = pd.Index(train.index).get_indexer(rows.panel_index)
        with np.load(wave, allow_pickle=False) as store:
            np.testing.assert_array_equal(store["events"], train.id)
            eeg, hb, scale = [torch.from_numpy(store[name][index]) for name in ("eeg", "hb", "scale")]
        ex, he = features(eeg, hb, scale, record["gains"]["wg"])
        prediction, denom, tuning = fit_oof(rows, ex, he, y)
        people, table, promoted = assess(rows, prediction, y, denom)
        selection = plot_cases(rows, y, he, prediction)
        cases = list(selection.values())
        save_npz_atomic(OUT / "predictions.npz", votes=prediction, eog_target=y, train_variance=denom,
                        case_eog_wave=wave_eog[cases], case_hb=he[cases],
                        case_id=rows.id.iloc[cases].to_numpy(dtype=str), channels=np.asarray(COLORS),
                        events=rows.id.to_numpy(dtype=str), methods=np.asarray(METHODS))
        people.to_csv(OUT / "people.csv", index=False)
        table.to_csv(OUT / "contrasts.csv", index=False)
        fixed.base.save(OUT / "tuning.json", tuning)
        fixed.base.save(OUT / "summary.json", dict(status="completed", promoted=promoted, events=len(rows),
                        people=rows.subject.nunique(), unmatched=len(missing), scope="train-person OOF",
                        elapsed_s=time.monotonic() - start, cases={name: rows.id.iloc[i] for name, i in selection.items()}))
        print(f"{len(rows)} WG windows, {rows.subject.nunique()} people, VEOG promotion={promoted}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "run"))
    args = parser.parse_args()
    validate()
    with threadpool_limits(limits=CFG["resources"]["math_threads"]):
        torch.set_num_threads(CFG["resources"]["math_threads"])
        if args.stage == "synthetic":
            result = synthetic()
            OUT.mkdir(parents=True, exist_ok=True)
            fixed.base.save(OUT / "synthetic.json", result)
            print("Measured EOG slot fitting finds planted Hb and rejects EEG-only source")
        else:
            run()
