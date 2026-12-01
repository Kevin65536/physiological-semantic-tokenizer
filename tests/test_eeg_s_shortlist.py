"""Visible-waveform boundaries and integer compatibility of EEG-S shortlist selection."""

from pathlib import Path
import sys

import pytest
import torch
import yaml

from src.foundation.eeg_s_shortlist import BandCalibration, Shortlist, apply_shortlist, complete_or_masked_ids, eeg_shortlist
from src.foundation.typed_span import observed_view, view_codes
from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from evaluate_four_stream_eeg_s_shortlist import CONFIG, load_config


BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]


def toy_net(samples):
    cfg = dict(input_dim=samples, patches=15, width=8, latent_dim=4, heads=2,
               encoder_layers=1, decoder_layers=1, geometry_each_forward=False)
    model = GlobalLatentComponentTokenizer(cfg, codebook_size=12).requires_grad_(False).eval()
    generator = torch.Generator().manual_seed(samples)
    for b in model.branches.values():
        b["quantizer"].codebook.normal_(generator=generator)
        b["quantizer"].initialized.fill_(True)
    return model


def test_shortlist_can_move_only_visible_s():
    books = [torch.tensor([[0., 0.], [1., 0.]]), torch.zeros(2, 2)]
    cal = BandCalibration(torch.tensor([[2.], [0.], [0.], [0.]]), torch.zeros(1),
                          torch.zeros(1), torch.ones(1), torch.tensor(1.))
    nearest = torch.tensor([[[0, 0], [1, 1]]])
    short = Shortlist(nearest, torch.tensor([[[0, 1], [0, 1]]]),
                      torch.tensor([[[0., 0.25], [0., 0.25]]]),
                      torch.tensor([[[2.], [2.]]]), torch.tensor([[True, False]]))
    assert torch.equal(apply_shortlist(books, short, [cal], 0), nearest)
    assert torch.equal(apply_shortlist(books, short, [cal], .8), torch.tensor([[[1, 0], [1, 1]]]))


def test_real_encoder_replays_zero_and_erases_hidden_samples_before_all_streams():
    torch.manual_seed(84)
    torch.set_num_threads(1)
    eeg, hb = toy_net(400), toy_net(40)
    raw = [torch.randn(2, 4, 15, n) for n in (400, 40)]
    mask = [torch.zeros(2, 4, 15, dtype=torch.bool) for _ in raw]
    mask[0][:, :, 4:10] = True
    mask[1][:, :, :3] = True
    replacements = [torch.where(h[..., None], torch.full_like(w, float("nan")), w)
                    for w, h in zip(raw, mask, strict=True)]
    eeg_scale, hb_gain = torch.ones(2, 4), torch.ones(4)
    books = [eeg.branches[b]["quantizer"].codebook for b in "SO"]
    cal = BandCalibration(torch.randn(8, 5), torch.zeros(5), torch.zeros(5), torch.ones(5), torch.tensor(1.))
    baseline = complete_or_masked_ids([eeg, hb], raw, mask, eeg_scale, hb_gain, BANDS, books, [], 0)
    same_reference = [view_codes(net, observed_view(x, h, j, hb_gain))[1] for j, (net, x, h)
                      in enumerate(zip([eeg, hb], raw, mask, strict=True))]
    assert torch.equal(baseline, torch.stack(sum(same_reference, []), dim=1))
    altered = complete_or_masked_ids([eeg, hb], raw, mask, eeg_scale, hb_gain, BANDS, books, [cal], .8)
    replicated = complete_or_masked_ids([eeg, hb], replacements, mask, eeg_scale, hb_gain, BANDS, books, [cal], .8)
    assert torch.equal(altered, replicated)
    assert torch.equal(baseline[:, 1:], altered[:, 1:])
    assert torch.equal(baseline[:, 0][mask[0]], altered[:, 0][mask[0]])
    assert altered.shape == (2, 4, 4, 15)
    candidates = eeg_shortlist(eeg, raw[0].flatten(0, 1), mask[0].flatten(0, 1),
                               eeg_scale.flatten(), BANDS)
    assert torch.equal(candidates.nearest[:, 0], candidates.candidates[:, :, 0])
    assert (candidates.candidates.sort().values.diff(dim=-1) != 0).all()


def test_protected_boundary_rejects_before_measures(tmp_path):
    cfg, _ = load_config(CONFIG)
    cfg["scope"]["protected"] = "allowed"
    modified = tmp_path / "wrong.yaml"
    modified.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="public four-stream"):
        load_config(modified)
