"""CMx context source identity, prompt timing, and private chronology diagnostics."""
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import cmx7_mm as ma_v1
from src.data import cmx7_mm_context as cmx
from src.utils.io import file_sha256


def _fixture(project):
    source_conf = project / cmx.CONTRACT
    source_conf.parent.mkdir(parents=True)
    source_root = Path("data/CMx7-MM_ds007554_v1.0.0")
    root = project / source_root
    root.mkdir(parents=True)
    prior = root / "source_manifest.json"
    prior.write_text("{}")
    analysis = source_conf.with_name("analysis.yaml")
    analysis.write_text("source_people: {train: [1], validation: [7]}\nlabels: [mentalarithmetic, nbackarithmetic]\n")
    scope = dict(tasks=list(cmx.TASKS), status="healthy_public",
                 prohibited=["test", "protected", "other_tasks_or_sessions"],
                 cohorts=dict(train=dict(people=[1], sessions=cmx.SESSIONS["train"]),
                              validation=dict(people=[7], sessions=cmx.SESSIONS["validation"])))
    release = dict(base_url=ma_v1.RELEASE_URL, license="CC0")
    cfg = dict(experiment_id="TK-OPEN-CMX-CONTEXT-SOURCE-v2", dataset_id=ma_v1.DATASET,
               root=str(source_root), scope=scope, release=release, analysis_contract=analysis.name,
               max_additional_bytes=10000, earlier_mentalarithmetic_manifest_sha256=file_sha256(prior))
    source_conf.write_text(yaml.safe_dump(cfg))
    keys = [("train", "sub-001", "ses-01"), ("train", "sub-001", "ses-02"), ("validation", "sub-007", "ses-03")]
    assets = []
    for split, subject, session in keys:
        for task in cmx.TASKS:
            for (modality, role), rel in cmx._role_paths(subject, session, task).items():
                file = root / rel
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("synthetic sidecar or waveform")
                origin = "verified_v1_MA" if (session, task) == ("ses-01", cmx.TASKS[0]) else "publisher_v1.0.0"
                assets.append(dict(split=split, subject=subject, session=session, task=task,
                                   modality=modality, role=role, path=rel, url=ma_v1.RELEASE_URL + rel,
                                   bytes=file.stat().st_size, sha256=file_sha256(file), origin=origin))
    manifest = root / cmx.MANIFEST
    receipt = dict(status="completed", schema=cmx.SCHEMA, dataset_id=ma_v1.DATASET,
                   records=[dict(split=s, subject=p, session=r) for s, p, r in keys],
                   release=release, scope=scope, previous_manifest=str(source_root / prior.name),
                   previous_manifest_sha256=file_sha256(prior), source_contract_sha256=file_sha256(source_conf),
                   analysis_contract=str(analysis.relative_to(project)), analysis_contract_sha256=file_sha256(analysis),
                   additional_bytes=sum(a["bytes"] for a in assets if a["origin"] != "verified_v1_MA"), assets=assets)
    manifest.write_text(json.dumps(receipt))
    return manifest, receipt


def test_v2_ordinary_session_identity_and_exact_asset_guards(tmp_path, monkeypatch):
    manifest, receipt = _fixture(tmp_path)
    paths, identity = cmx._verified_paths(tmp_path, "sub-007", "ses-03", "nbackarithmetic", "validation")
    assert len(paths) == len(identity["files"]) == 10
    assert all(f["session"] == "ses-03" for f in identity["files"])
    # The optical-only interface does not probe alternate instruments.
    paths["eeg", "signal"].unlink()
    optical, _ = cmx._verified_paths(tmp_path, "sub-007", "ses-03", "nbackarithmetic", "validation", optical_only=True)
    assert len(optical) == 4 and all(k[0] == "nirs" for k in optical)
    monkeypatch.setattr(cmx, "_optical", lambda *_: pytest.fail("unexpected waveform read"))
    for identity_args in [("sub-007", "ses-03", "nbackarithmetic", "test"),
                          ("sub-001", "ses-03", "nbackarithmetic", "validation"),
                          ("sub-007", "ses-01", "nbackarithmetic", "validation"),
                          ("sub-007", "ses-03", "nback", "validation")]:
        with pytest.raises(ValueError, match="subject"):
            cmx.load_cmx_context_record(tmp_path, *identity_args[:3], split=identity_args[3])
    receipt["assets"][0]["url"] = ma_v1.RELEASE_URL + "sub-008/wrong"
    manifest.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="source URIs"):
        cmx.load_cmx_context_record(tmp_path, "sub-007", "ses-03", "nbackarithmetic", split="validation")


def test_combined_prompt_sidecar_uses_native_support(tmp_path):
    path = tmp_path / "events.tsv"
    events = pd.DataFrame(dict(onset=np.r_[25., 26. + 2.5 * np.arange(72)], duration=[.5] + [1.5]*72,
                               trial_type=["start"] + ["trigger", "target", "trigger", "trigger"]*18))
    events.to_csv(path, sep="\t", index=False)
    pd.testing.assert_frame_equal(cmx._events(path, cmx.TASKS[1]), events)
    events.loc[2, "onset"] += 1
    events.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="paired prompt support"):
        cmx._events(path, cmx.TASKS[1])


def test_button_voltage_replay_requires_full_published_time_support():
    rng = np.random.default_rng(31)
    time = np.arange(216 * 148) / 148
    signal = rng.normal(0, .001, len(time))
    for begin in np.arange(27, 201, 8):
        signal[(time >= begin) & (time < begin + .1)] += 2
    intervals, status = cmx._button_intervals(signal, 0, 148, 25, 205.)
    assert status == "published_BIDS_relative_start_time_and_separated_voltage"
    np.testing.assert_allclose(intervals[:, 0], np.arange(27, 201, 8), atol=1/148.)
    assert cmx._button_intervals(signal[:1000], 0., 148., 25., 205.) == (None, "incomplete_published_task_support")
    assert cmx._button_intervals(np.zeros_like(signal), 0., 148., 25., 205.) == (
        None, "button_voltage_plateaus_not_separated")


def test_chronology_exports_only_relative_diff():
    start = datetime(2024, 1, 31, 14)
    ma = SimpleNamespace(subject="sub-007", session="ses-03", split="validation", task="mentalarithmetic",
                         _header_starts=(start, start - timedelta(seconds=27)))
    nb = SimpleNamespace(subject=ma.subject, session=ma.session, split=ma.split, task="nbackarithmetic",
                         _header_starts=tuple(t + timedelta(seconds=255) for t in ma._header_starts))
    assert cmx.paired_context_chronology(ma, nb) == dict(status="agrees_in_both_device_headers",
                                                       combined_after_ma=True, seconds_between_task_starts=255.)
    nb._header_starts = (nb._header_starts[0], None)
    assert cmx.paired_context_chronology(ma, nb)["status"] == "unverified_header_clock"
