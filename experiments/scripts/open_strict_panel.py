"""Open the verified public strict n-back coordinate for the next investigation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from run_four_stream_evidence import CFG, CONFIG, OUT, ROOT, voltage
from run_four_stream_evidence import prev as conditional
from src.analysis.four_stream_block_ridge import band_histories, block_predictions
from src.data.downstream_input_cache import DownstreamInputDataset
from src.data.event_alignment import window_within_alignment_support
from src.data.four_stream_future import event_observations, sample_limits
from src.data.unified_physiology import load_native_eeg_record, load_native_fnirs_record
from src.utils.io import file_sha256


NATIVE = conditional.PARENT / conditional.CFG["parents"]["native"]
STRICT = conditional.OUT / "strict_common"
NATIVE_CONFIG = CONFIG.with_name("four_stream_stage2_v1.yaml")
STRICT_CONFIG = CONFIG.with_name("four_stream_cutoff_coordinate_v2.yaml")
DATASET = "simultaneous_eeg_nirs"
SPLITS = {"train": (309, 15), "validation": (91, 4)}


def _validate_panel():
    native = yaml.safe_load(NATIVE_CONFIG.read_text())
    if (
        ROOT / native["run"] != NATIVE
        or native["dataset"] != DATASET
        or (native["task"], native["record"]) != ("nback", "cnt_nback")
        or native["scope"] != dict(splits=list(SPLITS), subjects="phase1_record_roster",
                                   test="forbidden", protected="forbidden")
        or native["timing"] != dict(history_seconds=30, cutoff_from_marker_s=4,
                                   horizon_starts_after_cutoff_s=[2, 4, 6], horizon_width_s=2)
        or (NATIVE / "resolved.yaml").read_bytes() != NATIVE_CONFIG.read_bytes()
        or (STRICT / "resolved.yaml").read_bytes() != STRICT_CONFIG.read_bytes()
        or CFG["A"]["coordinate"] != "strict_common"
        or CFG["scope"] != dict(nback_train=15, nback_dev=4, test="forbidden",
                                protected="forbidden", tokenizer="frozen")
    ):
        raise ValueError("strict public n-back contract changed")
    result = conditional.read(OUT / "summary.json")
    if (
        conditional.read(NATIVE / "summary.json")["status"] != "completed"
        or conditional.read(STRICT / "summary.json")["status"] != "completed"
        or result["status"] != "completed" or result["experiment_id"] != CFG["experiment_id"]
        or result["verification"]["verified_A_predictions"] is not True
        or result["protected_access"] is not False
    ):
        raise ValueError("strict n-back evidence lacks terminal verification")
    verified = conditional.read(NATIVE / "verification.json")
    if verified["status"] != "passed" or verified["paired_donor_and_native_clocks"] is not True:
        raise ValueError("strict n-back clocks and donors lack verification")

    meta = pd.read_csv(NATIVE / "panel.csv")
    supported = pd.read_csv(NATIVE / "support.csv")
    if (
        set(meta.split) != set(SPLITS) or set(supported.split) != set(SPLITS)
        or set(meta.dataset) != {DATASET} or set(meta.record) != {"cnt_nback"}
        or set(meta.condition) != set(CFG["A"]["conditions"])
        or not meta.id.is_unique or not supported.id.is_unique
        or set(meta.status) != {"complete"}
        or set(meta.id) != set(supported.loc[supported.status.eq("complete"), "id"])
        or not meta.groupby("subject").split.nunique().eq(1).all()
    ):
        raise ValueError("strict n-back cohort identity changed")
    for split, (events, people) in SPLITS.items():
        selected = meta.loc[meta.split.eq(split)]
        if len(selected) != events or selected.subject.nunique() != people:
            raise ValueError(f"strict n-back {split} count changed")
    donors = meta.iloc[meta.donor].reset_index(drop=True)
    keys = ["subject", "record", "condition", "split"]
    pd.testing.assert_frame_equal(meta[keys], donors[keys])
    if sorted(meta.donor) != list(range(len(meta))):
        raise ValueError("strict n-back donor permutation changed")
    for mod, rate in (("eeg", 200), ("hb", 10)):
        lo, hi, future = zip(*(sample_limits(t * 1000, rate) for t in meta[f"{mod}_marker"]))
        np.testing.assert_allclose(meta[f"{mod}_start"], np.array(lo) / rate, rtol=0, atol=1e-8)
        np.testing.assert_allclose(meta[f"{mod}_stop"], np.array(hi) / rate, rtol=0, atol=1e-8)
        np.testing.assert_allclose(meta[[f"{mod}_future_{i}_s" for i in range(3)]],
                                   np.array(future) / rate, rtol=0, atol=1e-8)
        if (np.abs(meta[f"{mod}_start"] - donors[f"{mod}_start"]) < 40 - 1e-8).any():
            raise ValueError("strict n-back donor windows overlap")
    return meta, native


def _registered_records(meta, native):
    """Validate every public record and event before opening any signal files."""
    if conditional.read(conditional.DATA / "verification.json")["status"] != "passed":
        raise ValueError("downstream event and source identities lack verification")
    atlas = ROOT / native["atlas"]
    if conditional.read(atlas / "summary.json")["status"] != "completed":
        raise ValueError("stage-2 source cohort lacks a completed atlas")
    roster = pd.read_csv(atlas / "records.csv")
    roster = roster.loc[roster.dataset.eq(DATASET) & roster.record.eq("cnt_nback")]
    expected = set(zip(meta.subject, meta.split))
    if roster.subject.duplicated().any() or set(zip(roster.subject, roster.split)) != expected:
        raise ValueError("strict n-back public record roster changed")

    records = []
    for split in SPLITS:
        reader = DownstreamInputDataset(conditional.DATA, split=split, task="nback")
        samples = {s["id"]: s for s in reader.samples if s["dataset"] == DATASET}
        for subject, rows in meta.loc[meta.split.eq(split)].groupby("subject", sort=False):
            if subject not in reader.plan["subject_partitions"][DATASET][split]:
                raise ValueError("strict n-back subject crosses its registered split")
            key = f"{DATASET}|{subject}|cnt_nback"
            record = reader.records[key]
            if (record.dataset_id, record.canonical_subject_id, record.base_record_id) != (
                DATASET, subject, "cnt_nback"
            ):
                raise ValueError("strict n-back selected an unexpected record")
            for row in rows.itertuples():
                sample = samples[row.id]
                event = sample["event"]
                if (
                    (sample["join_key"], sample["subject"], sample["split"], sample["condition"], sample["event_index"])
                    != (key, subject, split, row.condition, row.event)
                    or event["alignment_role"] != "paired_eeg_fnirs_marker"
                    or not event["metadata"].get("alignment_support_ms")
                    or not window_within_alignment_support(event, -26.1, 38.2)
                ):
                    raise ValueError("strict n-back source event identity or timing support changed")
                np.testing.assert_allclose([event["eeg_time_ms"], event["fnirs_time_ms"]],
                                           np.array([row.eeg_marker, row.hb_marker]) * 1000,
                                           rtol=0, atol=1e-6)

            registered = record.manifest["source_files"]
            sources = []
            for source in registered:
                original = Path(source["path"])
                folder = original.parent.name
                expected_folders = {f"{subject}-EEG", f"{subject}-NIRS"}
                if (folder not in expected_folders or original.parent.parent.name != "Simultaneous EEG&NIRS"
                        or original.name != "cnt_nback.mat" or len(source["sha256"]) != 64):
                    raise ValueError("strict n-back native source identity changed")
                path = ROOT / "data/Simultaneous EEG&NIRS" / folder / original.name
                if path.resolve() != path or not path.is_file():
                    raise ValueError("strict n-back native source unavailable or redirected")
                sources.append(dict(source, path=str(path)))
            if len(sources) != 2 or {Path(source["path"]).parent.name for source in sources} != expected_folders:
                raise ValueError("strict n-back requires both exact registered files")
            record = replace(record, manifest=dict(record.manifest, source_files=sources))
            records.append((record, rows))
    return records


def _replay_native(meta, native):
    records = _registered_records(meta, native)
    waves = np.empty((len(meta), 4, 15, 400), dtype=np.float32)
    histories = np.empty((len(meta), 4, 300, 2), dtype=np.float32)
    targets = np.empty((len(meta), 4, 3, 2), dtype=np.float32)
    for record, rows in records:
        for source in record.manifest["source_files"]:
            if file_sha256(source["path"]) != source["sha256"]:
                raise ValueError("strict n-back signal source changed since cache verification")
        eeg = load_native_eeg_record(ROOT, record)
        hb = load_native_fnirs_record(ROOT, record)
        if (eeg.native_unit, eeg.sample_rate_hz, hb["provenance"]["native_unit"], hb["sample_rate_hz"]) != (
            "uV", 200, "mmol/L", 10
        ):
            raise ValueError("strict n-back native units or sample rates changed")
        eeg_indices = [eeg.channel_names.index(name) for name in native["eeg_sites"]]
        hb_indices = [hb["channel_names"].index(name + "_HbO") // 2 for name in native["hb_sites"]]
        for site, index in zip(native["hb_sites"], hb_indices, strict=True):
            if hb["channel_names"][2 * index:2 * index + 2] != [site + "_HbO", site + "_HbR"]:
                raise ValueError("strict n-back Hb chromophore pairing changed")
        voltage_uv = eeg.values[:, eeg_indices]
        hemoglobin_um = hb["values"][:, hb_indices] * 1000
        for row in rows.itertuples():
            measured = event_observations(voltage_uv, hemoglobin_um, row.eeg_marker * 1000, row.hb_marker * 1000)
            if (measured["raw_stop"] > 4 + 1e-8).any():
                raise ValueError("strict n-back history exceeded the cutoff")
            waves[row.Index] = measured["eeg_wave"]
            histories[row.Index] = measured["hb_history"]
            targets[row.Index] = measured["hb_target"]
    return waves, histories, targets


def _verify_v3_h(meta, h, cond, eeg, target, reference):
    """Reproduce the established continuous Hb-only score at its fixed ridge."""
    selection = pd.read_csv(reference / "selection.csv")
    selected = selection.query("representation == 'continuous' and arm == 'H' and selected")
    if len(selected) != 1 or selected.eta.item() != 0 or selected.ridge.item() <= 0:
        raise ValueError("strict n-back reference Hb-only selection changed")
    train = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    _, prediction = next(block_predictions(h, eeg, cond, target.reshape(len(meta), -1),
                                           train, dev, [0.], [selected.ridge.item()]))
    prediction = prediction.reshape(target[dev].shape)
    error = np.square((prediction - target[dev]) / target[train].std(0)).mean(axis=(1, 2, 3))
    replay = pd.DataFrame(dict(subject=meta.subject.iloc[dev], nmse=error)).groupby("subject").nmse.mean()
    expected = (pd.read_csv(reference / "people.csv")
                .query("representation == 'continuous' and input == 'aligned' and arm == 'H'")
                .set_index("subject").nmse.sort_index())
    pd.testing.assert_index_equal(replay.index, expected.index)
    np.testing.assert_allclose(replay, expected, rtol=1e-6)
    return replay.to_dict()


def load_strict_panel():
    """Return ledger, released Hb, v3 H, conditions, EEG bands, Hb targets, and lineage."""
    meta, native = _validate_panel()
    coordinate = conditional.read(STRICT / "coordinates.json")
    scales = np.asarray(coordinate["site_scales"])
    gain = coordinate["gain"]
    if (coordinate["sites"] != native["hb_sites"] or scales.shape != (4,)
            or not np.isfinite(scales).all() or (scales <= 0).any() or not np.isfinite(gain) or gain <= 0):
        raise ValueError("strict n-back train scaling changed")
    if (NATIVE / "panel.npz").is_file() and (NATIVE / "records").is_dir():
        with np.load(NATIVE / "panel.npz", allow_pickle=False) as data:
            h_native, target = data["hb_history"], data["hb_target"]
        eeg_native = voltage(NATIVE, meta)
        source = "verified_retained_stage2_arrays"
    else:
        eeg_native, h_native, target = _replay_native(meta, native)
        source = "replayed_exact_registered_public_native_files"
    if (h_native.shape != (len(meta), 4, 300, 2) or target.shape != (len(meta), 4, 3, 2)
            or not np.isfinite(h_native).all() or not np.isfinite(target).all()):
        raise ValueError("strict n-back measurement shape or support changed")
    train = meta.split.eq("train").to_numpy()
    h_centered = h_native.astype(float)
    h_centered -= h_centered[:, :, :50].mean(2, keepdims=True)
    np.testing.assert_allclose(0.025 / np.sqrt(np.mean(h_centered[train] ** 2)), gain, rtol=1e-8)
    h_mean_input = (h_centered * gain / scales[None, :, None, None]).astype("float32")
    norm = conditional.read(NATIVE / "target_normalization.json")["hb"]
    np.testing.assert_allclose(target[train].astype(float).mean(0), norm["mean"], atol=1e-7)
    np.testing.assert_allclose(target[train].astype(float).std(0), norm["sd"], atol=1e-7)
    cond = np.stack([meta.condition == q for q in CFG["A"]["conditions"]], axis=1)
    eeg_band = band_histories(eeg_native, CFG["A"]["bands_hz"])
    reference = OUT / "a"
    reference_scores = _verify_v3_h(meta, h_mean_input, cond, eeg_band, target.astype(float), reference)
    identity = dict(
        coordinate="strict_common", source=source, stage2_contract=str(NATIVE_CONFIG.relative_to(ROOT)),
        strict_contract=str(STRICT_CONFIG.relative_to(ROOT)), evidence_contract=str(CONFIG.relative_to(ROOT)),
        panel=str((NATIVE / "panel.csv").relative_to(ROOT)), panel_sha256=file_sha256(NATIVE / "panel.csv"),
        eeg_sites=native["eeg_sites"], hb_sites=native["hb_sites"], hz=dict(eeg=200, hb=10),
        units=dict(eeg="uV", hb="uM"), hb_colors=CFG["shape"]["chromophores"],
        bands_hz=CFG["A"]["bands_hz"], horizon_starts_s=CFG["shape"]["horizon_starts_s"],
        reference_v3_people=str((reference / "people.csv").relative_to(ROOT)),
        reference_v3_selection=str((reference / "selection.csv").relative_to(ROOT)),
        reference_v3_h_nmse_by_subject=reference_scores,
    )
    return meta, h_native, h_mean_input, cond, eeg_band, target, identity
