"""Replay registered DLR fits from retained descriptors and audit the donor support."""

import json

import numpy as np
import pandas as pd
from PIL import Image

import fit_open_dlr_coupling as study
from src.utils.io import file_sha256, write_json


def check_donor_ledger(ledger, window_width):
    identities = ["subject", "block", "scope", "channel"]
    time_columns = ["eeg_time", "optical_time"]
    minimum_gap = float("inf")
    verified_assignments = 0
    for _, scope in ledger.groupby(["scope", "channel"]):
        full = scope.reset_index(drop=True)
        matched = full.loc[full.donor_index.ge(0)]
        donor = full.iloc[matched.donor_index.to_numpy()]
        np.testing.assert_array_equal(np.sort(matched.donor_index.to_numpy()), matched.index.to_numpy())
        np.testing.assert_array_equal(matched[identities].to_numpy(), donor[identities].to_numpy())
        split = full.groupby(["subject", "block"]).ordinal.transform("max") // 2
        phases = full.ordinal.gt(split)
        np.testing.assert_array_equal(phases.loc[matched.index].to_numpy(), phases.loc[donor.index].to_numpy())
        separation = np.abs(matched[time_columns].to_numpy() - donor[time_columns].to_numpy())
        if not np.all(separation >= window_width):
            raise ValueError("a measured donor episode overlaps its held recipient")
        np.testing.assert_array_equal(matched.scored.to_numpy(), donor.scored.to_numpy())
        if matched.scored.any() and not matched.loc[matched.scored, "raw_valid"].all():
            raise ValueError("a scored recipient lacks complete waveform support")
        if separation.size:
            minimum_gap = min(minimum_gap, float(separation.min()))
        verified_assignments += len(matched)
    return verified_assignments, minimum_gap


def verify():
    out = study.OUT
    cfg = study.configuration(study.CONFIG)
    summary = json.loads((out / "summary.json").read_text())
    census = json.loads((out / "source_and_waveform_census.json").read_text())
    source = out / "input/source_manifest.json"
    ledger = out / "shared_event_window_support.csv"
    features = out / "features.npz"
    identity = dict(source_manifest=file_sha256(source), contract=file_sha256(study.CONFIG),
                    implementation=file_sha256(study.__file__))
    if (summary["status"] != "completed" or not summary["primary_evaluated"]
            or summary["identity"] != identity or census["identity"] != identity
            or census["features_sha256"] != file_sha256(features)
            or census["ledger_sha256"] != file_sha256(ledger)):
        raise ValueError("fitted DLR evidence lineage changed")
    meta = pd.read_csv(ledger, dtype={"subject": str})
    with np.load(features, allow_pickle=False) as z:
        scores, choices, intended, cases, coverage = study.experiment(
            meta, z["eeg"], z["optical"], z["common"], z["valid"], census["pairs"],
            {int(k): v for k, v in census["local_short"].items()}, census["region"], cfg)
    retained = pd.read_csv(out / "people.csv", dtype={"subject": str})
    pd.testing.assert_frame_equal(scores, retained, rtol=1e-10, atol=1e-13)
    paired = study.inference(scores, cfg["fitting"])
    pd.testing.assert_frame_equal(paired, pd.read_csv(out / "paired_contrasts.csv"), rtol=1e-10, atol=1e-13)
    retained_donors = pd.read_csv(out / "common_donor_support.csv", dtype={"subject": str})
    pd.testing.assert_frame_equal(intended, retained_donors, rtol=1e-13, atol=1e-13)
    if any(set(row["train_people"]) & set(row["held_people"]) for row in choices):
        raise ValueError("fit and held participant groups overlap")
    dimensions = cfg["timing"]["complete_episode"]
    verified_assignments, minimum_gap = check_donor_ledger(retained_donors, dimensions[1] - dimensions[0])
    previous = json.loads((out / "training_selection.json").read_text())
    setting_names = ["scope", "channel", "analysis", "fold", "method", "alpha", "mixing", "train_people", "held_people"]
    replayed_choices = [[row[k] for k in setting_names] for row in choices]
    saved_choices = [[row[k] for k in setting_names] for row in previous]
    if replayed_choices != saved_choices:
        raise ValueError("replayed fit settings differ from the retained settings")
    max_error = 0.
    with np.load(out / "primary_waveform_predictions.npz", allow_pickle=False) as z:
        for (channel, target), wave in cases.items():
            if target != "raw_long":
                continue
            prefix = channel.replace("-", "_") + "__"
            expected = dict(events=wave["events"], measured=wave["measured"], scale=wave["scale"], **wave["predicted"])
            for name, values in expected.items():
                np.testing.assert_allclose(values, z[prefix + name], atol=1e-13, rtol=1e-10)
                max_error = max(max_error, float(np.max(np.abs(values - z[prefix + name]))))
    images = ["paired_endpoints.png", "S1_D1_fixed_random_hard.png", "S1_D6_fixed_random_hard.png"]
    for image in images:
        with Image.open(out / "figures" / image) as figure:
            figure.verify()
    result = dict(status="passed", source_manifest_sha256=identity["source_manifest"],
                  summary_sha256=file_sha256(out / "summary.json"), scores_replayed=len(scores),
                  contrasts_replayed=len(paired), held_hyperparameter_choices_replayed=len(choices),
                  measured_optical_path_evaluations=len(coverage), donor_assignments=verified_assignments,
                  minimum_donor_gap_both_native_clocks_s=minimum_gap, waveform_replay_max_abs=max_error,
                  figure_sha256={name: file_sha256(out / "figures" / name) for name in images})
    write_json(out / "verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    verify()
