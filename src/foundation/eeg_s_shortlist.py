"""One visible two-second EEG-S ID from a calibrated nearest-neighbor shortlist."""

from typing import NamedTuple

import torch

from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.foundation.typed_span import observed_view, view_codes


class Shortlist(NamedTuple):
    nearest: torch.Tensor
    candidates: torch.Tensor
    excess: torch.Tensor
    waveform_bands: torch.Tensor
    visible: torch.Tensor


class BandCalibration(NamedTuple):
    weights: torch.Tensor
    bias: torch.Tensor
    mean: torch.Tensor
    sd: torch.Tensor
    distance: torch.Tensor


def measured_bands(wave, scale, bands):
    power = eeg_residual_band_energy(wave, bands) * scale[:, None, None].square()
    return 10 * power.clamp_min(1e-20).log10()


@torch.inference_mode()
def eeg_shortlist(net, raw, hidden, scale, bands, size=8):
    """Always remove hidden input before the 30-second encoder and local spectrum."""
    if raw.ndim != 3 or hidden.shape != raw.shape[:-1] or hidden.dtype != torch.bool:
        raise ValueError("EEG input requires [position, slot, sample] and its slot mask")
    if scale.shape != (len(raw),) or not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("frozen per-position EEG scales required")
    waveform = observed_view(raw[:, None], hidden[:, None], 0, raw.new_ones(1))[:, 0]
    branches = net.encode_continuous(waveform)
    qs = [net.branches[b]["quantizer"] for b in "SO"]
    if any(q.training or not bool(q.initialized) or q.assignment != "euclidean" or q.normalize_latents for q in qs):
        raise ValueError("shortlist requires the frozen Euclidean vocabulary")
    s, o = [q(branches[name]) for q, name in zip(qs, "SO", strict=True)]
    if not 2 <= size <= s.logits.shape[-1]:
        raise ValueError("finite nearest-neighbor candidate size required")
    values, indices = torch.topk(s.logits, k=size, sorted=True)
    # The retained quantizer chooses the first ID on an exact tie after softmax.
    # Preserve that particular ID even when topk uses a different tie order.
    already = indices.eq(s.hard_ids[..., None])
    move = torch.argmax(already.int(), dim=-1, keepdim=True)
    replace = torch.where(already.any(-1, keepdim=True), move, torch.full_like(move, size - 1))
    first_id, first_val = indices[..., :1].clone(), values[..., :1].clone()
    indices.scatter_(-1, replace, first_id)
    values.scatter_(-1, replace, first_val)
    original = s.logits.gather(-1, s.hard_ids[..., None])
    indices[..., 0] = s.hard_ids
    values[..., :1] = original
    excess = ((original - values) * qs[0].temperature).clamp_min(0)
    physical = measured_bands(waveform, scale, bands)
    return Shortlist(torch.stack([s.hard_ids, o.hard_ids], dim=1), indices, excess, physical, ~hidden)


def calibrated_cost(books, shortlist, calibration):
    """Return separate trained-unit latent and X measurement costs per valid candidate."""
    ws, wo = calibration.weights.split([len(books[0][0]), len(books[1][0])])
    target = (shortlist.waveform_bands - calibration.mean) / calibration.sd
    projected_s = (books[0] @ ws)[shortlist.candidates]
    projected_o = (books[1] @ wo)[shortlist.nearest[:, 1]].unsqueeze(-2)
    residual = projected_s + projected_o + calibration.bias - target.unsqueeze(-2)
    spectral = residual.square().mean(dim=-1).masked_fill(~shortlist.visible[..., None], 0)
    return shortlist.excess / calibration.distance, spectral


def apply_shortlist(books, shortlist, calibrations, weight):
    if weight == 0:
        return shortlist.nearest
    if not calibrations or weight < 0:
        raise ValueError("non-negative calibrated shortlist weight required")
    costs = [d + weight * e for d, e in
             (calibrated_cost(books, shortlist, cal) for cal in calibrations)]
    position = torch.stack(costs).mean(0).argmin(-1, keepdim=True)
    new_s = shortlist.candidates.gather(-1, position).squeeze(-1)
    result = shortlist.nearest.clone()
    result[:, 0] = torch.where(shortlist.visible, new_s, shortlist.nearest[:, 0])
    return result


@torch.inference_mode()
def complete_or_masked_ids(nets, waves, masks, eeg_scale, hb_gain, bands, books, calibrations, weight, size=8):
    """Emit the original four-IDs interface on the same masked observation coordinates."""
    eeg, hb = waves
    hide_eeg, hide_hb = masks
    if eeg.ndim != 4 or hb.ndim != 4 or eeg.shape[:3] != hb.shape[:3]:
        raise ValueError("match four-stream observations to the same native site and slot view")
    support = eeg.shape[:3]
    candidates = eeg_shortlist(nets[0], eeg.flatten(0, 1), hide_eeg.flatten(0, 1),
                               eeg_scale.flatten(), bands, size)
    e_ids = apply_shortlist(books, candidates, calibrations, weight)
    visible_hb = observed_view(hb, hide_hb, 1, hb_gain)
    _, h_ids = view_codes(nets[1], visible_hb)
    return torch.cat((e_ids.reshape(*support[:2], 2, support[2]).permute(0, 2, 1, 3),
                      torch.stack(h_ids, dim=1)), dim=1)
