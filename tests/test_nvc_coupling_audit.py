"""Stage 0 only. All cache and checkpoint discovery tests use temporary fixtures."""

import json

import numpy as np
import pytest
import yaml

from experiments.scripts import run_nvc_coupling_audit as audit
from src.analysis import nvc_coupling as nvc


@pytest.fixture
def contract():
    return audit.load_contract(audit.CONFIG)


def test_contract(contract, tmp_path):
    assert contract["protected_data_access"] is False
    assert set(("signal_domain", "feature_extraction", "coupling_metric", "temporal_lag_handling")) <= contract["wu_2026"].keys()
    broken = tmp_path / "audit.yml"
    for key, value in [("protected_data_access", "false"), ("wu_2026", {}), ("stage_2", {})]:
        broken.write_text(yaml.safe_dump({**contract, key: value}))
        with pytest.raises(ValueError, match="contract"):
            audit.load_contract(broken)


def test_signal_utilities():
    hbo, hbr = [1., -2, np.nan, np.inf], [-2., 3, 1, 2]
    opp, com = nvc.decompose_hb_color_axes(hbo, hbr)
    np.testing.assert_allclose(opp[:2]**2 + com[:2]**2, [5, 13])
    np.testing.assert_allclose((opp + com)[:2]/np.sqrt(2), hbo[:2])
    assert np.isnan([opp[2:], com[2:]]).all()
    x = np.array([[1., 2, np.nan], [3, np.nan, np.nan]])
    mean, residual = nvc.separate_evoked_induced(x)
    np.testing.assert_allclose(mean, [2, 2, np.nan])
    np.testing.assert_allclose(mean + residual, x)
    np.testing.assert_allclose(np.nansum(residual, axis=0), 0)
    h, d = nvc.canonical_double_gamma_hrf(10)
    assert h.shape == d.shape == (240,)
    assert np.argmax(h) == 50 and h.min() < 0
    assert h.sum() == pytest.approx(1) and abs(d.sum()) < 1e-12
    np.testing.assert_allclose(nvc.bh_fdr([[.01, np.nan], [.04, .03]]), [[.03, np.nan], [.04, .04]])
    with pytest.raises(ValueError):
        nvc.bh_fdr([-.1])


def test_lag_overlap_and_masks():
    gen = np.random.default_rng(22)
    x = gen.normal(size=(6, 30))
    y = np.roll(x, 3, axis=1) * -1
    mask = np.ones_like(x, dtype=bool)
    mask[:, 5:9] = False
    y[~mask] = 1e10
    out = nvc.compute_lagged_xcorr(x, y, 2., -3, 3, .5, mask)
    assert out["peak_lag_s"] == 1.5 and out["peak_signed_r"] == pytest.approx(-1)
    assert abs(out["zero_lag_r"]) < .5
    out = nvc.compute_lagged_xcorr(np.ones(4), np.ones(4), 1, -5, 5, 1)
    assert np.isnan(out["peak_lag_s"]) and not out["valid_trials"].any()
    with pytest.raises(ValueError, match="sample grid"):
        nvc.compute_lagged_xcorr(x, y, 2, -1, 1, .25)


def test_held_subject_design_and_donor_strata():
    gen = np.random.default_rng(8)
    groups = np.repeat([1, 2, 3], 6)
    cond = np.tile([1, 1, 1, 2, 2, 2], 3)
    # Trial-invariant within a donor stratum, strongly predictive across time.
    prototypes = gen.normal(size=(3, 2, 61))
    x = prototypes[groups-1, cond-1]
    y = -np.roll(x, 3, axis=1) + .1 * gen.normal(size=x.shape)
    fir = nvc.evaluate_eeg_informed_fir_ridge(x, y, 1, [0, 3], [1], groups, 10, 4, conditions=cond)
    assert fir["delta_r2_vs_ar"] > .8
    assert fir["delta_r2_vs_donor"] == pytest.approx(0)
    assert fir["permutation_p"] == 1
    assert len(fir["paired"]["subject_r2"]) == 3
    cca = nvc.evaluate_tcca(x, y, [0, 3], groups=groups, conditions=cond, rng=10, n_perms=4)
    assert cca["held_out_correlations"].shape == (3, 1)
    assert np.min(cca["held_out_correlations"]) > .95 and cca["donor_p"] == 1
    with pytest.raises(ValueError, match="donor"):
        nvc.evaluate_tcca(x, y, [0], groups=np.arange(len(x)))
    with pytest.raises(ValueError, match="positive AR"):
        nvc.evaluate_eeg_informed_fir_ridge(x, y, 1, [0], [0], groups, 10)
    with pytest.raises(ValueError, match="symmetric"):
        nvc.compute_network_correspondence(np.eye(3), np.triu(np.ones((3, 3))))


def test_subject_amplitude_summary():
    ids = np.repeat([0, 1, 2], [4, 2, 3])
    out = nvc.summarize_within_vs_between_subject(ids, ids, -ids, {0: .1, 1: .3, 2: .2})
    assert out["between_subject_r"] == pytest.approx(-1) and out["within_median"] == .2
    assert out["between_n"] == 3


def test_preservation_and_discrete_null():
    raw = dict(lags_s=[0, .5, 1, 1.5], correlation=[.2, -.9, .4, .3])
    model = dict(lags_s=raw["lags_s"], correlation=[.1, -.2, .45, .15])
    scores = nvc.compute_nvc_preservation_metrics(raw, model)
    assert scores["peak_lag_drift_s"] == .5 and scores["amplitude_attenuation_ratio"] == .5
    assert scores["sign_agreement"] == 1
    rng = np.random.default_rng(13)
    tokens = rng.integers(0, 16, size=(12, 64))
    target = np.roll(tokens, 2, axis=1) * 10000 + 7
    mi = nvc.compute_lagged_discrete_mi(tokens, target, [-2, 0, 2], 11, 19)
    assert mi["excess_mi_bits"].argmax() == 2 and mi["excess_mi_bits"][2] > 3
    assert abs(mi["conditional_entropy_bits"][2]) < 1e-10 and mi["permutation_p"] == .05


def test_all_four_falsification_gates():
    evidence = dict(raw_gain=1, donor_gain=1, ar_gain=1, common_adjusted_gain=1,
                    eog_adjusted_gain=1, replication_gain=1, attribution_score=1)
    thresholds = dict.fromkeys(evidence, 0)
    assert nvc.evaluate_novel_pattern_gates(evidence, thresholds)["passed"]
    for metric in evidence:
        result = nvc.evaluate_novel_pattern_gates({**evidence, metric: np.nan}, thresholds)
        assert not result["passed"] and sum(g["passed"] for g in result["gates"].values()) == 3
    assert not nvc.evaluate_novel_pattern_gates(evidence, {})["passed"]


def test_synthetic_cli(tmp_path):
    assert audit.main(["--mode", "synthetic", "--output-dir", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "synthetic_verification.json").read_text())
    assert all(result["checks"].values())
    positive, negative = result["coupled"], result["uncoupled_null"]
    assert positive["opposite_profile"]["peak_signed_r"] < -.5
    assert abs(positive["opposite_profile"]["peak_lag_s"] - result["design"]["true_lag_s"]) <= 1
    assert positive["fir"]["paired"]["nrmse"] < positive["fir"]["ar"]["nrmse"]
    for estimator in ("fir", "network", "tcca"):
        assert positive[estimator]["permutation_p"] <= .05 < negative[estimator]["permutation_p"]
    assert not result["novel_pattern"]["passed"]


def test_dry_run_full_denominator(contract, tmp_path, monkeypatch):
    data = contract["data"]
    rows = [dict(dataset_id=d, subject=s, record_id="record", processing_schema="physiology_measurement_alignment_v5",
                 motion_method="none") for d in data["datasets"] for s in ("01", "02", "03")]
    keys = [audit.join_key(r["dataset_id"], r["subject"], r["record_id"]) for r in rows]
    for source in ("measurement", "downstream"):
        folder = tmp_path / data[source]
        folder.mkdir(parents=True)
        manifest = dict(schema="clean_eeg_fnirs_cache_v2", execution="completed", motion_method="none",
                        processing_schema="physiology_measurement_alignment_v5", records=rows, record_count=len(rows))
        if source == "measurement":
            manifest["measurement_cache_version"] = "physiology_semantic_clean_v6"
        else:
            manifest["downstream_input_schema"] = audit.SCHEMA_V2
            partitions = {d: dict(zip(("train", "validation", "test"),
                                      [[k.split("|")[1]] for k in keys if k.startswith(d+"|")])) for d in data["datasets"]}
            (folder / "migration_plan.json").write_text(json.dumps(dict(
                schema=audit.SCHEMA_V2, source_record_keys=keys, subject_partitions=partitions)))
        (folder / "cache_manifest.json").write_text(json.dumps(manifest))
    for name in [data["exclusions"], *(c["path"] for c in contract["stage_2"]["checkpoints"])]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("discovery fixture")
    inventory = audit.readiness_inventory
    monkeypatch.setattr(audit, "readiness_inventory", lambda cfg: inventory(cfg, tmp_path))
    out = tmp_path / "out"
    args = ["--mode", "dry-run", "--output-dir", str(out)]
    assert audit.main(args) == 0
    result = json.loads((out / "readiness_inventory.json").read_text())
    assert all(r["measurement"] == r["downstream"] == r["planned"] == {"subjects": 3, "records": 3}
               and r["public_partitions"]["train"]["planned"]["subjects"] == 1 for r in result["datasets"].values())
    path.unlink()  # One checkpoint is missing; all planned items must still be reported.
    (tmp_path / data["measurement"] / "cache_manifest.json").unlink()
    assert audit.main(args) == 1
    result = json.loads((out / "readiness_inventory.json").read_text())
    assert len(result["datasets"]) == 4 and sum(c["readable"] for c in result["checkpoints"]) == 6
    assert all(r["measurement"]["records"] == 0 and r["planned"]["records"] == 3 for r in result["datasets"].values())


@pytest.mark.parametrize("mode", ["smoke", "public-dev"])
def test_measured_mode_fails_before_io(mode, tmp_path):
    with pytest.raises(SystemExit) as err:
        audit.main(["--mode", mode, "--config", str(tmp_path/"absent.yaml")])
    assert err.value.code == 2
