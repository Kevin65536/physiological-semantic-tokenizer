from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from src.foundation import visuomotor_latency as model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_visuomotor_latency as runner
import verify_open_visuomotor_latency as verifier
from src.utils.io import file_sha256


def test_eeg_window_rejects_future_samples_and_preserves_motor_frequency_lateralization():
    fs = 500.
    times = np.arange(-2000, 1000) / fs
    values = np.column_stack((3 * np.sin(2 * np.pi * 10 * times), 2 * np.sin(2 * np.pi * 10 * times),
                              .4 * np.sin(2 * np.pi * 10 * times), .3 * np.sin(2 * np.pi * 10 * times),
                              np.sin(2 * np.pi * 18 * times), np.cos(2 * np.pi * 18 * times)))
    groups = dict(left_motor=[0, 1], right_motor=[2, 3], posterior=[4, 5])
    first = model.eeg_pre_stimulus(values, times, 0., groups)
    assert first.available and len(first.values) == 12
    assert first.native_samples == 1000 and first.first_time_s == -2.5 and first.last_time_s < -.5
    assert first.values[first.names.index("left_motor_minus_right_alpha_mu")] > 3
    assert first.values[first.names.index("posterior_beta_log_power")] > first.values[first.names.index("posterior_theta_log_power")]
    values[times >= -.5] = np.nan
    values[times < -2.5] = 1e6
    after = model.eeg_pre_stimulus(values, times, 0., groups)
    np.testing.assert_array_equal(first.values, after.values)
    corrupt = np.ones_like(values, dtype=bool)
    corrupt[np.argmin(np.abs(times + 1)), 0:2] = False
    failed = model.eeg_pre_stimulus(values, times, 0., groups, valid=corrupt)
    assert not failed.available and failed.qualified_by_cell["left_motor"] == 0


def test_optical_uses_signed_native_attenuation_and_per_cell_measured_support():
    time = np.arange(-151, 21) / 10. + .021
    recordings = np.zeros((len(time), 8, 2))
    for group, sign in ((slice(0, 4), 1), (slice(4, 8), -1)):
        recordings[:, group, 0] = (15 * np.exp(-sign * .04 * time))[:, None]
        recordings[:, group, 1] = (9 * np.exp(sign * .07 * time))[:, None]
    groups = dict(anterior=[0, 1, 2, 3], posterior=[4, 5, 6, 7])
    a = model.optical_pre_stimulus(recordings, time, 0., groups)
    assert a.native_samples == 120 and a.available
    np.testing.assert_allclose(a.values[1::2], [.04, -.07, -.04, .07], atol=1.e-12)
    np.testing.assert_allclose(a.values[0::2], np.array([.04, -.07, -.04, .07]) * 9, atol=1.e-12)
    recordings[time >= -1] = np.nan
    readings = model.optical_pre_stimulus(recordings, time, 0., groups)
    np.testing.assert_array_equal(readings.values, a.values)
    finite = np.ones_like(recordings, dtype=bool)
    corrupt = np.flatnonzero((time >= -13) & (time < -10))[:4]
    finite[corrupt, :2, 1] = False
    unsupported = model.optical_pre_stimulus(recordings, time, 0., groups, valid=finite)
    assert not unsupported.available and unsupported.qualified_by_cell["anterior_high_wavelength"] == 2


def test_past_behavior_window_never_uses_unfinished_current_or_nonresponses():
    deadline = np.array([1., 2., 3., 4., 5., 20.])
    available = np.array([2.5, 2.6, 3.2, 5.1, 6., 20.5])
    rt = np.array([.7, .3, 999., .4, .5, .9])
    valid = [True, False, True, True, True, True]
    groups = [2, 2, 2, 2, 2, 5]
    evidence = model.prior_rt_history(rt, available, deadline, groups, valid=valid)
    assert evidence[1, 2] == 0 and evidence[5, 2] == 0
    np.testing.assert_equal(evidence[2:5], [[.7, .7, 1]] * 3)
    changed = rt.copy()
    changed[2:] = .2
    np.testing.assert_equal(model.prior_rt_history(changed, available, deadline, groups, valid=valid)[:3], evidence[:3])


def test_grouped_interaction_beats_equal_width_single_port_nonlinear_on_synthetic_transport():
    rng = np.random.default_rng(16)
    people = np.repeat([f"p{x}" for x in range(12)], 60)
    blocks = np.tile(np.repeat([2, 5], 30), 12)
    x0 = rng.normal(size=(720, 3))
    eeg, optical = [rng.uniform(-1, 1, (720, 2)) for _ in range(2)]
    truth = np.exp(-.9 + .13 * x0[:, 0] + .10 * eeg[:, 0] + .07 * optical[:, 0] +
                   .45 * eeg[:, 0] * optical[:, 1] + rng.normal(0, .01, len(people)))
    ports = {arm: model.fit_latency_readout(x0[:540], eeg[:540], optical[:540], truth[:540], people[:540],
                                          arm=arm, blocks=blocks[:540])
             for arm in ("task_history", "additive", "within_eeg", "within_optical", "interaction")}
    score = {arm: np.mean(abs(entry.readout.predict(x0[540:], eeg[540:], optical[540:]) - truth[540:]))
             for arm, entry in ports.items()}
    assert score["interaction"] < .012 and score["interaction"] < .3 * score["additive"]
    assert len({len(ports[arm].readout.coefficients) for arm in ("within_eeg", "within_optical", "interaction")}) == 1
    assert score["interaction"] < .3 * min(score["within_eeg"], score["within_optical"])
    assert set(person for fold in ports["interaction"].fitting_folds for person in fold) == set(people[:540])
    assert not (set(people[540:]) & set(person for fold in ports["interaction"].fitting_folds for person in fold))
    with pytest.raises(ValueError, match="2.2 seconds"):
        model.fit_latency_readout(x0[:540], eeg[:540], optical[:540], np.full(540, 999.), people[:540], arm="additive")
    saved = runner.restore(runner.serial(asdict(ports["interaction"].readout)))
    np.testing.assert_array_equal(saved.predict(x0[540:], eeg[540:], optical[540:]),
                                  ports["interaction"].readout.predict(x0[540:], eeg[540:], optical[540:]))


def test_contextual_donors_require_native_gap_on_both_devices_and_do_not_use_target():
    records = [
        ("sub2", "assessment", 1, .00, 0., 2., 0., 12.),
        ("sub2", "assessment", 2, .01, 20., 22., 20., 32.),  # immediately adjacent scored trial
        ("sub2", "assessment", 4, .03, 14., 16., 10., 22.),  # optical overlap
        ("sub2", "assessment", 5, .05, 35., 37., 25., 37.),
        ("sub4", "assessment", 5, .05, 1., 3., 1., 13.),
        ("sub1", "train", 1, .00, 1., 3., 1., 13.),
        ("sub6", "assessment", 5, .35, 1., 3., 1., 13.),
    ]
    meta = pd.DataFrame(records, columns=("subject", "split", "trial", "phase", "eeg_start_s", "eeg_end_s",
                                         "optical_start_s", "optical_end_s"))
    meta = meta.assign(block=2, difficulty="easy", target_tag=2, soa_s=.2)
    planned = runner.calculate_donors(meta, np.ones(len(meta), dtype=bool))
    assert planned["within_person"][0] == 3
    assert planned["other_person"][0] == 4
    assert planned["other_person"][5] == -1 and planned["other_person"][6] == -1
    meta["rt1_s"] = [999, 0, np.nan, .7, .4, .2, 999]
    changed = runner.calculate_donors(meta, np.ones(len(meta), dtype=bool))
    for source in planned:
        np.testing.assert_array_equal(planned[source], changed[source])


def test_person_then_block_weighted_error_and_common_donor_comparison():
    meta = pd.DataFrame(dict(subject=["a"] * 4 + ["b"], block=[2, 2, 2, 5, 2],
                             difficulty="easy", target_tag=2))
    trial_s = np.array([.4, .4, .4, .4, .4])
    perfect = np.full(5, .4)
    forecast = pd.DataFrame({arm: perfect for arm in model.MODELS})
    forecast["task_history"] = [.5, .5, .5, .4, .4]
    forecast["within_person_eeg"] = [.5, .5, np.nan, np.nan, .4]
    stats, support, _ = runner.measured_statistics(forecast, trial_s, meta, "eeg", "interaction")
    all_stats = stats["all"]
    assert support.sum() == 5
    assert all_stats["model_mae_ms"]["task_history"]["mean_ms"] == pytest.approx(25.)
    audit = all_stats["substitutions"]["within_person"]["eeg"]
    assert audit["wrong_minus_true"]["mean_ms"] == pytest.approx(50.) and audit["true"]["trials"] == 3


def test_prepared_synthetic_runner_freezes_source_before_assessment(tmp_path, monkeypatch):
    grid = [(f"sub{i}", "train" if i % 2 else "assessment", b, j)
            for i in range(1, 7) for b in (2, 5) for j in range(1, 10)]
    path = tmp_path / "contract.yaml"
    path.write_text("experiment_id: synthetic-visuomotor\noutput: run\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "CONTRACT", path)
    monkeypatch.setattr(runner, "CONTRACT_SHA", file_sha256(path))
    extended = tmp_path / "layout.yaml"
    extended.write_text(f"experiment_id: TK-OPEN-VISUOMOTOR-LATENCY-v1.1\noutput: run\n"
                        f"inherits: {path.name}\ninherits_sha256: {file_sha256(path)}\n")
    monkeypatch.setattr(runner, "LAYOUT_V11_CONTRACT", extended)
    monkeypatch.setattr(runner, "LAYOUT_V11_SHA", file_sha256(extended))
    monkeypatch.setattr(runner, "EXPECTED_GRID", grid)
    out = tmp_path / "run"
    out.mkdir()
    original = tmp_path / "visuomotor_latency_v1"
    (original / "layout_pilot").mkdir(parents=True)
    original_files = dict(source_inventory_sha256=original / "source_inventory.json",
                          original_source_admission_sha256=original / "source_admission_public.json",
                          source_headers_sha256=original / "source_headers.json",
                          pilot_layout_sha256=original / "layout_pilot/layout_pilot_summary.json",
                          transport_contract_sha256=path.with_name("open_visuomotor_eeg_transport_v1.yaml"))
    for file in original_files.values():
        file.write_text("synthetic retained source")
    rows = pd.DataFrame(grid, columns=("subject", "split", "block", "trial")).assign(trial_row=np.arange(len(grid)))
    clock = rows.block * 1000 + rows.trial * 20
    rows.assign(phase=(rows.trial - 1) / 50, soa_s=.1, difficulty=np.where(rows.trial <= 4, "easy", "hard"), target_tag=1,
                eeg_start_s=clock - 2.5, eeg_end_s=clock - .5, optical_start_s=clock - 13.,
                optical_end_s=clock - 1.).to_csv(out / "trials_local.csv", index=False)
    rng = np.random.default_rng(4)
    n = len(grid)
    x0, eeg, optical = rng.normal(size=(n, 3)), rng.normal(size=(n, 12)), rng.normal(size=(n, 8))
    x0[:, 1:] = np.exp(-.9 + .15 * x0[:, 1:])
    x0[rows.split.eq("assessment").to_numpy() & rows.trial.eq(1).to_numpy(), 1:] = np.nan
    latencies = np.exp(-.8 + .1 * x0[:, 0] + .1 * eeg[:, 0] + .2 * optical[:, 0])
    latencies[-1] = 999.
    rows.assign(rt1_s=latencies, response_valid=latencies < 2.2,
                target_status=np.where(latencies < 2.2, "qualified", "native_no_response_249")).to_csv(
                    out / "targets_local.csv", index=False)
    np.savez(out / "prepared.npz", baseline=x0, eeg=eeg, optical=optical,
             baseline_names=np.array(["task_0", "previous_rt_s", "median_last_three_rt_s"]),
             eeg_names=np.array([f"eeg_{i}" for i in range(12)]),
             optical_names=np.array([f"optical_{i}" for i in range(8)]),
             trial_row=np.arange(n), eeg_available=np.ones(n, bool), optical_available=np.ones(n, bool))
    for name in ("records_local.csv", "source_manifest_local.json"):
        (out / name).write_text("synthetic provenance")
    (out / "source_manifest_local.json").write_text(json.dumps({"records": []}))
    needed = ("prepared.npz", "trials_local.csv", "targets_local.csv", "records_local.csv", "source_manifest_local.json")
    (out / "prepared_receipt.json").write_text(json.dumps(dict(
        status="completed", contract_sha256=runner.LAYOUT_V11_SHA, experiment_id="TK-OPEN-VISUOMOTOR-LATENCY-v1.1",
        inherited_contract_sha256=runner.CONTRACT_SHA, foundation_sha256=file_sha256(model.__file__),
        files={name: file_sha256(out / name) for name in needed},
        **{name: file_sha256(file) for name, file in original_files.items()})))
    runner.run("1.1")
    result = json.loads((out / "summary_public.json").read_text())
    assert result["fitting_people"] == 3 and result["fitting_trials"] == 54
    assert result["assessment"]["all"]["model_mae_ms"]["task_history"]["trials"] == 53
    assert "rt1_s" not in pd.read_csv(out / "assessment_before_outcomes_local.csv").columns
    assert result["coverage"]["assessment"]["all"]["outcome_status"]["native_no_response_249"] == 1
    monkeypatch.setattr(verifier, "LAYOUT_V11_SHA", runner.LAYOUT_V11_SHA)
    replay = verifier.verify(out)
    assert replay["assessment"]["all"]["scored_trials"] == 53
    assert replay["assessment"]["all"]["fallbacks_used"]["previous_rt_s"] == 6
    original_files["source_headers_sha256"].write_text("tampered old study metadata")
    with pytest.raises(ValueError, match="original source lineage"):
        runner.read_prepared(out, runner.LAYOUT_V11_SHA)


def test_layout_override_uses_two_exact_frozen_preparation_identities(tmp_path):
    for version in ("1", "1.1"):
        path, expected = runner.layout_contract(version)
        assert file_sha256(path) == expected
    with pytest.raises(ValueError, match="frozen visuomotor layout contract"):
        runner.read_prepared(tmp_path, "0" * 64)
