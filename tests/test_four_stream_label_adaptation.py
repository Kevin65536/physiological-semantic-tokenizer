from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import evaluate_four_stream_readout_capacity as capacity
import score_four_stream_label_gradient as score
import train_four_stream_eeg_hard_attributes as physical
from src.foundation.four_stream_label_adaptation import (
    OrderedCodeTaskHead, exact_eeg_codes, ordered_ridge_parameters,
)
from src.foundation.typed_span import TypedSpanReader
from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer


def test_compiled_ordered_ridge_replays_retained_solver():
    rng = np.random.default_rng(5)
    observed = rng.normal(size=(20, 4, 4, 15, 4)).astype(np.float32)
    observed[:, :, 2, :, 0] = 99.0
    labels = np.eye(2)[np.arange(12) % 2]
    weight, bias = ordered_ridge_parameters(observed[:12], labels, alpha=1.0)
    expected = capacity.ridge_predictions(observed[:12], observed[12:], labels, [1.0])[0]
    calculated = F.linear(torch.from_numpy(observed[12:].reshape(8, -1)), weight, bias)
    np.testing.assert_allclose(calculated.numpy(), expected, atol=1e-6)


def test_hard_label_gradient_changes_only_eeg_encoder_and_preserves_forward():
    torch.manual_seed(1201)
    net = GlobalLatentComponentTokenizer(dict(input_dim=400, patches=15, width=12, latent_dim=8, heads=2,
                                             encoder_layers=2, decoder_layers=1, geometry_each_forward=False),
                                          codebook_size=20)
    for branch in net.branches.values():
        branch["quantizer"].initialized.fill_(True)
    tunable = physical.tune_encoder(net)
    saved = {key: value.detach().clone() for key, value in net.state_dict().items()}
    reader = TypedSpanReader([20] * 4, 8, 8, [(-6, 8)] * 4).requires_grad_(False)
    head = OrderedCodeTaskHead(8, torch.randn(2, 4 * 4 * 15 * 8) * .01, torch.zeros(2), rank=2)
    x = torch.randn(3, 4, 15, 400)
    hb = torch.randn(3, 2, 4, 15, 8)
    xy = torch.randn(3, 2, 4, 2)
    target = torch.tensor([0, 1, 1])
    ids, eeg = exact_eeg_codes(net, x)
    frozen_books = [net.branches[branch]["quantizer"] for branch in "SO"]
    for j, book in enumerate(frozen_books):
        torch.testing.assert_close(eeg[:, j], book.get_embedding(ids[:, j]), rtol=0, atol=0)
    flow = head(eeg, hb, xy, reader, cross=True)
    stop = head(eeg, hb, xy, reader, cross=True, label_gradient=False)
    no_cross = head(eeg, hb, xy, reader, cross=False)
    torch.testing.assert_close(flow, stop, rtol=0, atol=0)
    torch.testing.assert_close(flow, no_cross, rtol=0, atol=0)
    grads = torch.autograd.grad(F.cross_entropy(flow, target), tunable, allow_unused=False)
    assert any(g.norm() > 0 for g in grads)
    F.cross_entropy(stop, target).backward()
    assert all(p.grad is None for p in net.parameters())
    assert all(p.grad is None for p in reader.parameters())
    assert head.residual.weight.grad is not None and head.residual.weight.grad.norm() > 0
    for key, value in net.state_dict().items():
        torch.testing.assert_close(value, saved[key], rtol=0, atol=0)


def test_alpha_fit_joins_the_two_streams_at_the_same_site_and_time():
    rng = np.random.default_rng(52)
    bank = rng.normal(size=(24 * 15, 2, 2)).astype(np.float32)
    symbols = np.empty((24, 2, 4, 15, 2), dtype=np.float32)
    for site in range(4):
        rows = np.concatenate((rng.permutation(bank[:300]), rng.permutation(bank[300:])))
        symbols[:, :, site] = rows.reshape(24, 15, 2, 2).transpose(0, 2, 1, 3)
    measurement = 2 * symbols[:, 0, ..., 1] - 3 * symbols[:, 1, ..., 0]
    fit, dev = map(torch.from_numpy, (symbols[:20], symbols[20:]))
    predicted, scales = score.alpha_readout(fit, dev, measurement[:20], 1e-8)
    assert scales.shape == (1, 4, 1)
    np.testing.assert_allclose(predicted, measurement[20:], atol=3e-6)
