from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))

import train_four_stream_joint_alpha as joint
import score_four_stream_joint_alpha as score
from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer


def tiny_net():
    torch.manual_seed(17)
    net = GlobalLatentComponentTokenizer(dict(input_dim=400, patches=15, width=12, latent_dim=8,
                                              heads=2, encoder_layers=1, decoder_layers=1, channels=1,
                                              geometry_each_forward=False), codebook_size=16).eval()
    for branch in net.branches.values():
        q = branch["quantizer"]
        q.initialized.fill_(True)
        q.codebook.normal_()
    return net


def test_hard_forward_uses_pre_update_codebook_and_real_encoder_gradients():
    net = tiny_net()
    original = deepcopy(net)
    wave = torch.randn(3, 15, 400)
    decoded = joint.hard_forward(net, wave, update_dictionary=True)
    replay = original.decode_ids(decoded["ids"])
    for name in joint.COMPONENTS:
        torch.testing.assert_close(decoded[name], replay[name], rtol=0, atol=0)
    decoded["sum"].square().mean().backward()
    for name, branch in net.branches.items():
        q = branch["quantizer"]
        assert int(q.update_count) == 1
        assert not q.training
        assert not torch.equal(q.codebook, original.branches[name]["quantizer"].codebook)
        for path in ("encoder", "to_latent", "decoder", "output"):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch[path].parameters())


def test_masked_forward_is_read_only_and_ignores_hidden_measurements():
    net = tiny_net()
    wave = torch.randn(3, 15, 400)
    visible = torch.ones_like(wave[..., 0], dtype=torch.bool)
    visible[..., 5:9] = False
    changed = wave.clone()
    changed[~visible] = float("nan")
    books = {name: deepcopy(branch["quantizer"].state_dict()) for name, branch in net.branches.items()}
    with pytest.raises(ValueError, match="read-only"):
        joint.hard_forward(net, wave, update_dictionary=True, visible=visible)
    a = joint.hard_forward(net, wave, visible=visible)
    b = joint.hard_forward(net, changed, visible=visible)
    torch.testing.assert_close(a["sum"], b["sum"], atol=0, rtol=0)
    for name, branch in net.branches.items():
        for field, values in branch["quantizer"].state_dict().items():
            assert torch.equal(values, books[name][field])


def test_alpha_objective_removes_calibration_intercept_but_detects_slot_changes():
    times = torch.arange(400) / 200
    x = torch.stack([torch.sin(2 * torch.pi * 10 * times), 2 * torch.sin(2 * torch.pi * 10 * times)])[None]
    spec = dict(band_hz=[8, 13], absolute_db_floor=1e-20)
    first = joint.alpha_db(x, torch.ones(1), spec)
    scaled = joint.alpha_db(x, torch.full((1,), 2.), spec)
    torch.testing.assert_close((scaled - first), torch.full_like(first, 6.0206), rtol=0, atol=1e-5)
    torch.testing.assert_close(joint.center_slots(first), joint.center_slots(scaled), rtol=0, atol=1e-5)
    assert not torch.equal(joint.center_slots(first), joint.center_slots(first.flip(-1)))


def test_joint_contract_rejects_protected_access_before_any_loader(tmp_path):
    cfg = tmp_path / "contract.yaml"
    cfg.write_text(joint.CONFIG.read_text().replace("protected: forbidden", "protected: allow"))
    with pytest.raises(ValueError, match="fixed public"):
        joint.contract(cfg)


def test_absolute_bias_tracking_and_flat_trajectory_have_separate_scores():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(24, 4, 15)) + 4 * rng.normal(size=(24, 4, 1))
    scale = score.training_scale(raw, np.repeat(["a", "b", "c"], 8))
    shifted = score.measurements(raw, raw+2., scale)
    assert shifted["absolute_db_bias"] == pytest.approx(2.)
    assert shifted["within_window_nmse"] == pytest.approx(0.)
    assert shifted["within_window_pearson"] == pytest.approx(1.)
    assert shifted["across_window_pearson"] == pytest.approx(1.)
    flat = score.measurements(raw, np.ones_like(raw), scale)
    assert flat["within_window_nmse"] == pytest.approx(1.)
    assert flat["within_window_sd_ratio"] == 0.
    assert np.isnan(flat["within_window_pearson"])


def test_independent_contract_inherits_training_and_rejects_reused_aligned_parent(tmp_path):
    main, _ = joint.contract(joint.CONFIG)
    repeat, folder = joint.contract(joint.INDEPENDENT_CONFIG)
    assert repeat["training"] == main["training"]
    assert repeat["attribute"] == main["attribute"]
    assert repeat["guards"] == main["guards"]
    assert folder.name == "joint_alpha_independent_parent"
    config = tmp_path / "replication.yaml"
    config.write_text(joint.INDEPENDENT_CONFIG.read_text().replace("aligned_seed: 43", "aligned_seed: 17"))
    with pytest.raises(ValueError, match="distinct aligned parent"):
        joint.contract(config)


def test_independent_loader_verifies_both_aligned_branches_and_preserves_new_ids(monkeypatch, tmp_path):
    cfg, _ = joint.contract(joint.INDEPENDENT_CONFIG)
    cols = ["id", "dataset", "subject", "split", "task", "record", "event", "eeg_start", "hb_start"]
    ledger = pd.DataFrame([("event", "public", "p", "train", "wg", "r", 1, 3., 4.)], columns=cols)
    identity = dict(parent_seed=17, checkpoint_sha256="independent", aligned={m: dict(seed=43) for m in joint.fixed.MODS})
    replica = object(); ids = np.zeros((1, 4, 4, 15), np.uint16)
    monkeypatch.setattr(joint.fixed.expanded, "load_representation", lambda path: (replica, ids, ledger, identity))
    monkeypatch.setattr(joint.fixed, "panel_identity", lambda: dict(checkpoint_sha256="historical"))
    monkeypatch.setattr(joint.fixed, "ledger", lambda: ledger)
    monkeypatch.setattr(joint.fixed, "PANEL_DIR", tmp_path)
    monkeypatch.setattr(joint.fixed.expanded, "replication_contract", lambda path: (dict(run=str(tmp_path)), None))
    parent = tmp_path / "fits" / "joint_17"
    parent.mkdir(parents=True)
    gains = json.dumps(dict(gains=dict(wg=1.)))
    (parent / "done.json").write_text(gains)
    (tmp_path / "panel.json").write_text(gains)
    model, lineage, expected = joint.load_parent(cfg)
    assert model is replica and expected is ids and lineage == identity
    identity["aligned"]["hb"]["seed"] = 17
    with pytest.raises(ValueError, match="both"):
        joint.load_parent(cfg)


def test_repeat_metric_treats_a_float32_constant_trajectory_as_degenerate():
    rng = np.random.default_rng(10)
    truth = rng.uniform(-25, 5, size=(12, 4, 15)).astype(np.float32)
    scale = score.training_scale(truth, np.repeat(["a", "b", "c"], 4))
    constant = np.broadcast_to(truth.mean((0, 2))[None, :, None], truth.shape)
    assert np.isnan(score.measurements(truth, constant, scale)["within_window_pearson"])
