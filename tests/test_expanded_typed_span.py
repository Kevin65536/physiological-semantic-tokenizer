from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import run_expanded_typed_span as run
from src.foundation.typed_span import TypedSpanReader
from src.tokenizers.ema_vector_quantizer import EMAVectorQuantizer
from src.utils.io import file_sha256


def test_scope_and_donors():
    run.check()
    m = pd.DataFrame(
        dict(
            dataset=["x"] * 5,
            subject=["p"] * 5,
            split=["train"] * 5,
            task=["t"] * 5,
            record=["a"] * 5,
            condition=["A"] * 4 + ["B"],
            eeg_start=[0, 10, 80, 120, 300],
            hb_start=[10, 20, 90, 130, 310],
        )
    )
    d = run.pair_donors(m)
    assert d[-1] == -1 and sorted(d[:-1]) == list(range(4))
    assert min(abs(m.eeg_start.values[:4] - m.eeg_start.values[d[:4]])) >= 30


def test_independent_expanded_scope(tmp_path):
    config = run.CFGFILE.with_name("typed_span_expanded_replication_v3.yaml")
    cfg, parent = run.replication_contract(config)
    assert parent["seed"] == 43 and cfg["fit"] == {"arm": "joint", "seed": 17}
    assert (run.ROOT / cfg["run"]).parent == (run.ROOT / parent["run"]).parent
    assert run.OUT != run.ROOT / cfg["run"]
    changed = tmp_path / "changed.yaml"
    for kwargs in ({"run": run.CFG["run"]}, {"aligned": str(run.CFGFILE.with_name("single_vq_aligned_v1.yaml"))},
                   {"replay_scope": dict(cfg["replay_scope"], fit_splits=["test"])}):
        changed.write_text(yaml.safe_dump(dict(cfg, **kwargs)))
        with pytest.raises(ValueError, match="independent"):
            run.replication_contract(changed)


def test_independent_expanded_replays_both_terminal_dictionaries(tmp_path, monkeypatch):
    import retrain_single_vq_aligned as aligned

    class Tokenizer(torch.nn.Module):
        def __init__(self, near):
            super().__init__()
            self.branches = torch.nn.ModuleDict({})
            for branch, index in zip("SO", near):
                q = EMAVectorQuantizer(2, 128)
                q.initialized.fill_(True)
                q.codebook.fill_(1)
                q.codebook[index].zero_()
                self.branches[branch] = torch.nn.ModuleDict({"quantizer": q.eval()})

        def encode_continuous(self, wave):
            return {branch: wave.new_zeros((*wave.shape[:-1], 128)) for branch in "SO"}

    # Replace only the heavy fit and waveform calculations. Exercise the registered
    # parent-to-terminal construction, real integer assignment, serialization and reload.
    cfg, parent = run.replication_contract(run.CFGFILE.with_name("typed_span_expanded_replication_v3.yaml"))
    cfg["replay_scope"] = dict(train_events=1, development_events=1, datasets=["d"], parent_tasks=["toy"])
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "OUT", tmp_path / "historical")
    monkeypatch.setattr(run, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(run, "replication_contract", lambda _: (cfg, parent))
    for path in (run.OUT, run.CACHE, tmp_path / "teacher"):
        path.mkdir()
    run.base.save(run.CACHE / "verification.json", {"status": "passed"})
    run.base.save(run.OUT / "prepared.json", dict(status="completed", schema="expanded_events_v2", events=2,
                                                  source="teacher"))
    run.base.save(tmp_path / "teacher/scales.json", {"fitting_split": "train"})
    events = pd.DataFrame(dict(dataset=["d", "d"], subject=["p1", "p2"], id=["trial-a", "trial-b"],
                               status=["complete", "complete"], split=["train", "validation"], task=["toy", "toy"]))
    events.to_csv(run.OUT / "events.csv", index=False)
    root = tmp_path / parent["run"]
    checkpoints, results = {}, {}
    for modality, near in {"eeg": [0, 1], "hb": [1, 0]}.items():
        prefix = root / modality
        prefix.mkdir(parents=True)
        warmup, checkpoint = prefix / "warm.pt", prefix / "checkpoint.pt"
        warmup.write_text(f"{modality} independent warmup")
        checkpoint.write_text(f"{modality} independent checkpoint")
        signature = {"toy_modality": modality}
        run.base.save(prefix / "trained.json", dict(status="completed", seed=parent["seed"],
                      checkpoint_sha256=file_sha256(checkpoint), from_scratch_warmup=str(warmup.relative_to(tmp_path)),
                      warmup_sha256=file_sha256(warmup)))
        candidate = dict(seed=parent["seed"], checkpoint=str(checkpoint.relative_to(tmp_path)),
                         signature=signature, sha256=file_sha256(checkpoint))
        results[modality] = dict(lineage=dict(candidate=candidate, reference={"sha256": "historical"}),
                                 decision={"status": "passed"})
        run.base.save(prefix / "quality.json", dict(status="completed", **results[modality]))
        checkpoints[modality] = (near, checkpoint, signature)
    run.base.save(root / "summary.json", dict(status="completed", contract=parent, results=results))

    def load_fitted(modality, spec, device):
        assert spec == parent
        near, checkpoint, signature = checkpoints[modality]
        return Tokenizer(near).eval().requires_grad_(False).to(device), checkpoint, signature

    monkeypatch.setattr(aligned, "load_fitted", load_fitted)
    model, lineage = run.replication_model("joint", 17, "cpu", parent)
    assert tuple(lineage) == ("eeg", "hb")
    assert [lineage[m]["seed"] for m in lineage] == [43, 43]
    eeg_s = model.nets[0].branches["S"]["quantizer"].codebook
    eeg_s.copy_(eeg_s.flip((0,)))
    folder = tmp_path / cfg["run"] / "fits/joint_17"
    folder.mkdir(parents=True)
    torch.save(model.state_dict(), folder / "weights.pt")
    panel, _ = run.replication_panel(cfg["replay_scope"])
    materialized = folder.parents[1] / "prepared.json"
    run.base.save(materialized, dict(replayed_panel=panel))
    run.base.save(folder / "done.json", dict(status="completed", experiment=cfg["experiment_id"], arm="joint", seed=17,
                   steps=run.TR["steps"], unique_exposed=1, train_windows=1, aligned=lineage, panel=panel,
                   weights_sha256=file_sha256(folder / "weights.pt"), rematerialized_sha256=file_sha256(materialized)))

    def load(device, out):
        assert out == folder.parents[1]
        data = dict(m=events, raw=[torch.zeros(2, 4, 15, k, device=device) for k in (400, 40)],
                    gain=torch.ones(4, device=device))
        return data, None

    monkeypatch.setattr(run, "load", load)
    run.export_replication((cfg, parent), "cpu")
    model, ids, ledger, identity = run.load_representation(None)
    assert (ids == np.array([1, 1, 1, 0], dtype=np.uint16)[None, :, None, None]).all()
    assert not model.training and ledger.id.tolist() == ["trial-a", "trial-b"]
    assert identity["aligned"] == lineage and identity["scores_sha256"] == file_sha256(folder / "tokens.npz")
    checkpoints["hb"][1].write_text("changed")
    with pytest.raises(ValueError, match="hb independent aligned checkpoint identity changed"):
        run.load_representation(None)


def test_attention_replays_forward_and_null():
    torch.manual_seed(28)
    net = TypedSpanReader([16] * 4, 8, 12, run.base.P["paths"]["support_seconds"]).eval()
    x = [torch.randn(3, 4, 15, 8) for _ in "SO"]
    xy = torch.randn(3, 2, 4, 2)
    for mod in (0, 1):
        mask = torch.rand(3, 4, 15) > 0.5
        z, w = net(x, x, xy, mask, mod, (0, 1), "joint", inspect=True)
        normal = net(x, x, xy, mask, mod, (0, 1), "joint")
        for u, v in zip(z, normal):
            torch.testing.assert_close(u, v)
        for i, a in w.items():
            torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]))
            allowed = net.paths[i].allowed if mod else net.paths[i].allowed.T
            assert a[..., :-1][..., ~allowed].count_nonzero() == 0


def test_order_ids_and_known_lags():
    from src.analysis.typed_span_patterns import pattern_codes, pattern_fields
    from score_expanded_typed_span import known_delay

    a = np.array([[1, 3, 2, 0, 6]], dtype=np.uint8)
    b = np.array([[0, 0, 5, 7, 0]], dtype=np.uint8)
    assert pattern_fields(pattern_codes(a, b, 2)[0, 0]) == [1, 3, 5, 7]
    checks = known_delay()
    assert [r["peak_s"] for r in checks if r["control"] == "true"] == [0, 4, 8]


def test_motif_freeze_and_label_transfer():
    from src.analysis.typed_span_patterns import comparisons, transfer_selected

    rng = np.random.default_rng(191)
    meta = pd.DataFrame(
        dict(
            task=["t"] * 24,
            split=["train"] * 16 + ["validation"] * 8,
            subject=np.repeat(list("abcdef"), 4),
            donor=np.arange(24).reshape(-1, 4)[:, [1, 2, 3, 0]].ravel(),
        )
    )
    fam = rng.integers(0, 8, (24, 4, 4, 15), dtype=np.uint8)
    selected, people, _ = comparisons(fam, meta)
    altered = fam.copy()
    altered[16:] = 0
    pd.testing.assert_frame_equal(comparisons(altered, meta)[0], selected)
    transferred, mapping = transfer_selected(fam, (fam + 1) % 8, selected, meta)
    assert all(v["train_agreement"] == 1 for v in mapping)
    for name in ["true_count", "wrong_count", "reverse_count", "opportunities"]:
        np.testing.assert_array_equal(transferred[name], people[name])
