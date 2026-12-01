from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "scripts"))
import train_open_joint_codec as runner


def sample_book(mode):
    gen = np.random.default_rng(687)
    whole = gen.normal(size=(64, 120)).astype(np.float32)
    local = gen.normal(size=(4 if mode == "whole_residual" else 16, 40)).astype(np.float32)
    if mode == "local":
        whole = np.empty((0, 0), dtype=np.float32)
    codec = runner.shape.codec.HBCodec(mode, np.array([2., -1.], np.float32), np.array([0.2, 3.0], np.float32),
                                       whole, local)
    values = gen.standard_normal((80, 60, 2)).astype(np.float32)
    wave = codec.location + values * codec.scale
    return codec, wave


def test_hard_training_decode_agrees_with_persisted_integer_decoder():
    for mode in runner.MODES:
        source, waves = sample_book(mode)
        model = runner.hb_task_codec.TaskHbCodec(source)
        normalized = model.normalize(torch.from_numpy(waves))
        decoded, ids = model.decode(normalized)
        frozen = model.freeze()
        expected = frozen.encode(waves)
        np.testing.assert_array_equal(ids.numpy(), expected)
        np.testing.assert_allclose(
            (decoded * model.scale + model.location).detach().numpy(), frozen.decode(expected)["full"], atol=1e-6,
        )
        assert ids.shape[1] == (3 if mode == "local" else 4)


def test_task_gradient_reaches_both_hard_books_but_head_gradient_is_matched():
    source, waves = sample_book("whole_residual")
    result = []
    for influence in (0.0, 0.3):
        model = runner.hb_task_codec.TaskHbCodec(source)
        with torch.no_grad():
            model.head.weight[1, :] = 0.2
        y = torch.tensor([0, 0, 1, 1])
        loss, _, _ = model.objective(model.normalize(torch.from_numpy(waves)), y, influence)
        loss.backward()
        result.append([p.grad.detach().numpy() for p in (model.local, model.coarse, model.head.weight, model.head.bias)])
    for a, b in zip(result[0][:2], result[1][:2], strict=True):
        assert np.linalg.norm(a - b) > 1e-3
    for a, b in zip(result[0][2:], result[1][2:], strict=True):
        np.testing.assert_array_equal(a, b)


def test_label_null_preserves_person_record_counts_and_training_margin_keeps_wave_incumbent():
    labels = np.tile([0, 1, 0, 1, 1, 1], 2)
    meta = pd.DataFrame(dict(subject=np.repeat(["a", "b"], 6), record=np.tile(np.repeat([1, 2], 3), 2)))
    swapped = runner.label_shuffle(meta, labels, 136)
    for ii in meta.groupby(["subject", "record"]).indices.values():
        np.testing.assert_array_equal(np.sort(labels[ii]), np.sort(swapped[ii]))
    assert (swapped != labels).any()
    scores = {(False, 0.0): dict(fit_cv_ba=.60, fit_cv_wave=.1),
              (False, 0.1): dict(fit_cv_ba=.61, fit_cv_wave=.13),
              (False, 0.3): dict(fit_cv_ba=.59, fit_cv_wave=.105)}
    assert runner.choose([.0, .1, .3], scores, dict(minimum_ba_gain=.01, waveform_margin=.005)) == (0.0, 0.1)


def test_short_optimizer_replays_exact_ids_and_changes_real_prototypes():
    initial, wave = sample_book("local")
    draws = np.array([[0, 1, 2, 3], [2, 1, 3, 0], [0, 1, 3, 2]])
    fitted, head, scores = runner.train_model(initial, wave, np.array([0, 0, 1, 1]), draws, 0.3,
                                              dict(book_lr=.002, head_lr=.008, gradient_clip=5, landmarks=[1, 3]))
    ids = fitted.encode(wave)
    assert (fitted.local != initial.local).any()
    assert ids.shape == (80, 3)
    assert runner.hb_task_codec.export_head_on_waveforms(fitted.decode(ids)["full"], fitted, head).shape == (4, 2)
    assert [d["step"] for d in scores] == [1, 3]
