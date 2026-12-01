"""Validate the separately receipted natural-record Curry auxiliary pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data import mind_aux, mind_mi2d as mind
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_mind_aux_pilot_v5.yaml"
OUTPUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind/aux_pilot"
PILOT = {"subject": "sub-01", "run": "run-01", "split": "train"}
SOURCE = ROOT / "data/MIND_sciencedb34326_v4"
SCHEMA = "mind_mi2d_sciencedb_v4_curry_pilot_v1"


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-MIND-AUX-PILOT-v5"
            or cfg["source"] != "open_mind_source_supplements_v5.yaml"
            or cfg["analysis"] != "open_mind_direction_v5.yaml"
            or cfg["record"] != PILOT or (ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["channels"] != [*mind_aux.AUX_CHANNELS, mind_aux.TRIGGER]
            or cfg["support"] != {k: list(v) for k, v in mind_aux.WINDOWS.items()}):
        raise ValueError("expected the separately authorized first training record")
    return cfg


def assets(cfg):
    pilot, receipt = SOURCE / "source_pilot.json", SOURCE / "source_curry_pilot.json"
    raw = json.loads(receipt.read_text())
    source_contract = CONFIG.with_name(cfg["source"])
    if (raw["schema"] != SCHEMA or raw["dataset_id"] != mind.DATASET
            or raw["status"] != "completed" or raw["record"] != PILOT
            or raw["primary_pilot_manifest_sha256"] != file_sha256(pilot)
            or raw["source_contract_sha256"] != file_sha256(source_contract)
            or raw["release"] != json.loads(pilot.read_text())["release"]):
        raise ValueError("native Curry receipt does not match the independently audited BIDS pilot")
    paths = {}
    for item in raw["assets"]:
        ext = item["role"].removeprefix("curry_")
        expected = Path(f"MIND_BIDS/sourcedata/sub-01/eeg/sub-01_task-mi2d_run-01.{ext}")
        path = SOURCE / expected
        if (ext not in ("dat", "dap", "rs3", "ceo") or ext in paths
                or item["role"] != f"curry_{ext}" or item["path"] != expected.as_posix()
                or {k: item[k] for k in PILOT} != PILOT or item["modality"] != "eeg"
                or path.resolve() != path or path.stat().st_size != item["bytes"]
                or file_sha256(path) != item["sha256"]):
            raise ValueError("native Curry file failed pilot source identity or byte validation")
        paths[ext] = path
    if set(paths) != {"dat", "dap", "rs3", "ceo"}:
        raise ValueError("the pilot receipt does not supply every native sidecar and signal")
    return paths, dict(curry_receipt_sha256=file_sha256(receipt), bids_receipt_sha256=file_sha256(pilot),
                       config_sha256=file_sha256(CONFIG), reader_sha256=file_sha256(mind_aux.__file__),
                       bids_reader_sha256=file_sha256(mind.__file__),
                       analysis_contract_sha256=file_sha256(CONFIG.with_name(cfg["analysis"])),
                       entrypoint_sha256=file_sha256(__file__))


def matched_pilot():
    paths, verified, _ = mind._verified_paths(ROOT, PILOT["subject"], PILOT["run"], PILOT["split"], pilot=True)
    signal = paths["eeg", "signal"]
    if file_sha256(signal) != verified["eeg", "signal"]["sha256"]:
        raise ValueError("independent BIDS waveform digest changed")
    names, fs, markers = mind.brainvision_links(paths["eeg","header"], paths["eeg","marker"], signal)
    e, h = (mind._strict_time_events(pd.read_csv(paths[m, "events"], sep="\t"), m) for m in ("eeg", "nirs"))
    mind._verify_eeg_event_markers(e, markers, fs)
    design = yaml.safe_load(CONFIG.with_name("open_mind_direction_v5.yaml").read_text())
    events = mind.match_trial_events(e, h, timing_bound_s=design["support"]["max_relative_pulse_residual_s"])
    return paths["eeg","header"], names, markers[["sample","value"]].to_numpy(), events


def independent_scalp(raw, spec, eeg_header, names, offset):
    import mne

    scalp = spec.slot(names)
    if any(spec.units[i] not in ("uV", "µV", "μV") for i in scalp):
        raise ValueError("native scalp calibration does not declare microvolts")
    bids = mne.io.read_raw_brainvision(eeg_header, preload=False, verbose="error")
    if list(bids.ch_names) != names or bids.info["sfreq"] != spec.sample_rate:
        raise ValueError("standard scalp channel declaration changed")
    begin, end = max(0, -offset), min(bids.n_times, spec.samples - offset)
    def chunks():
        for start in range(begin, end, 32768):
            stop = min(start + 32768, end)
            yield (raw[start + offset:stop + offset, scalp],
                   bids.get_data(start=start, stop=stop, units="uV").T)
    calibration = mind_aux.scalp_calibration(chunks())
    return pd.DataFrame(dict(channel=names, **calibration)), int(bids.n_times), int(end - begin)


def trial_features(raw, spec, use, metadata):
    selected = spec.slot(mind_aux.AUX_CHANNELS)
    rows, quality = [], []
    stats = ("rms", "p95_minus_p05", "diff_rms", "band1_power", "band2_power", "band3_power")
    for event, (sample, code) in zip(metadata.itertuples(index=False), use, strict=True):
        if code != event.value:
            raise ValueError("independent native event sequence changed during feature extraction")
        for name, support in mind_aux.WINDOWS.items():
            interval = mind_aux.native_window(spec.samples, sample, support, spec.sample_rate)
            values = raw[interval, selected]
            details = [mind_aux.channel_quality(values[:, j]) for j in range(values.shape[1])]
            valid = np.asarray([q["finite_fraction"] == 1 and not q["flat"] for q in details])
            row = dict(subject=PILOT["subject"], run=PILOT["run"], split=PILOT["split"], session=event.session,
                       value=event.value, trial_ordinal=event.trial_ordinal,
                       eeg_onset_s=event.eeg_onset_s, fnirs_onset_s=event.fnirs_onset_s,
                       window=name, start_sample=interval.start, stop_sample_exclusive=interval.stop,
                       complete_auxiliary=bool(valid.all()), usable_auxiliary_channels=int(valid.sum()))
            f = mind_aux.auxiliary_descriptors(np.where(valid, values, 0), spec.sample_rate)
            row.update({f"{ch}_{stat}": (f[j, k] if valid[j] else np.nan)
                        for j, ch in enumerate(mind_aux.AUX_CHANNELS) for k, stat in enumerate(stats)})
            rows.append(row)
            quality.extend(dict(session=event.session, trial_ordinal=event.trial_ordinal, window=name,
                                channel=ch, **details[j]) for j, ch in enumerate(mind_aux.AUX_CHANNELS))
    return pd.DataFrame(rows), pd.DataFrame(quality)


def retain_table(path, frame):
    data = frame.to_csv(index=False)
    if path.is_file():
        if path.read_text() != data:
            raise ValueError(f"retry changed retained {path.name}")
        return
    pending = path.with_suffix(".pending")
    pending.write_text(data)
    pending.replace(path)


def run():
    with owner_lock(OUTPUT):
        audit_native_pilot()


def audit_native_pilot():
    cfg = config()
    paths, identity = assets(cfg)
    summary = OUTPUT / "summary.json"
    if summary.is_file():
        if json.loads(summary.read_text())["identity"] != identity:
            raise ValueError("retained native Curry audit source changed")
        return
    eeg_header, names, bv, metadata = matched_pilot()
    spec = mind_aux.read_curry_spec(paths["dap"], paths["rs3"])
    events = mind_aux.read_curry_events(paths["ceo"], spec)
    native, standard, timing = mind_aux.align_direction_markers(events, bv)
    expected = np.rint(metadata.eeg_onset_s * spec.sample_rate).to_numpy(dtype=int)
    if (len(native) != 40 or not np.array_equal(standard[:, 0], expected)
            or not np.array_equal(native[:, 1], metadata.value)):
        raise ValueError("Curry/BIDS directional trials are not the signed pilot cohort")
    raw = spec.open_data(paths["dat"])
    calibration, n_bids, n_compared = independent_scalp(raw, spec, eeg_header, names, timing["curry_minus_bids_samples"])
    trigger = raw[:, spec.slot([mind_aux.TRIGGER])[0]]
    checks = mind_aux.assess_trigger(trigger, native[:, 0], native[:, 1])
    names = [*mind_aux.AUX_CHANNELS, mind_aux.TRIGGER]
    quality = {name: mind_aux.channel_quality(raw[:, j]) for name, j in zip(names, spec.slot(names), strict=True)}
    scalp_verified = bool(calibration.r.min() >= .9999
                          and (calibration.bids_per_raw_gain - 1).abs().max() <= .001
                          and calibration.offset_uv.abs().max() <= .01)
    retain_table(OUTPUT / "scalp_calibration.csv", calibration)
    report = dict(experiment=cfg["experiment_id"], status="completed", phase="single_record_engineering_pilot",
                  record=PILOT, identity=identity, curry_samples=spec.samples, standard_eeg_samples=n_bids,
                  shared_scalp_samples_per_channel=n_compared, sample_rate=spec.sample_rate,
                  dtype=spec.dtype, frame_columns=len(spec.channels),
                  declared_unit={name: spec.units[j] for name, j in zip(names, spec.slot(names), strict=True)},
                  quality=quality, marker_alignment=timing, matched_direction_trials=len(native),
                  trigger_code_matches=int(checks[:,0].sum()), trigger_transition_matches=int(checks[:,1].sum()),
                  scalp_verified=scalp_verified, min_scalp_r=float(calibration.r.min()),
                  max_abs_scalp_gain_error=float((calibration.bids_per_raw_gain - 1).abs().max()),
                  max_scalp_offset_uv=float(calibration.offset_uv.abs().max()),
                  max_scalp_sample_rmse_uv=float(calibration.sample_rmse_uv.max()))
    if scalp_verified:
        features, observations = trial_features(raw, spec, native, metadata)
        retain_table(OUTPUT / "features.csv", features)
        retain_table(OUTPUT / "window_quality.csv", observations)
        report.update(complete_feature_views=int(features.complete_auxiliary.sum()), planned_feature_views=len(features))
    atomic_json(summary, report)


def audit_trigger_register():
    """Verify the fixed register encoding on the completed independent pilot."""
    with owner_lock(OUTPUT):
        cfg = config()
        paths, identity = assets(cfg)
        prior = OUTPUT / "summary.json"
        result = json.loads(prior.read_text())
        if (result["status"] != "completed" or result["record"] != PILOT
                or result["identity"]["curry_receipt_sha256"] != identity["curry_receipt_sha256"]
                or result["identity"]["bids_receipt_sha256"] != identity["bids_receipt_sha256"]):
            raise ValueError("the register check requires the completed same-record scalp audit")
        spec = mind_aux.read_curry_spec(paths["dap"], paths["rs3"])
        native_events = mind_aux.read_curry_events(paths["ceo"], spec)
        raw = spec.open_data(paths["dat"])
        trigger = raw[:, spec.slot([mind_aux.TRIGGER])[0]]
        timing = mind_aux.verify_curry_hardware_trigger(trigger, native_events)
        path = OUTPUT / "hardware_trigger.json"
        report = dict(status="completed", record=PILOT, identity=identity, **timing,
                      sample_rate_hz=spec.sample_rate, prior_summary_sha256=file_sha256(prior),
                      earlier_literal_matches=int(result["trigger_code_matches"]),
                      interpretation="digital code word with a fixed 65280 idle register")
        if path.is_file():
            if json.loads(path.read_text()) != report:
                raise ValueError("retained hardware register evidence changed")
            return
        atomic_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "trigger"))
    args = parser.parse_args()
    if args.command == "check":
        config()
        print("valid scoped native Curry pilot")
    elif args.command == "trigger":
        audit_trigger_register()
    else:
        run()


if __name__ == "__main__":
    main()
