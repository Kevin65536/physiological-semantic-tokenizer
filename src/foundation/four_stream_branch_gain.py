"""Branch-separable alpha gain on the existing hard-code EEG voltage interface."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.analysis.dual_component_tokenizer import eeg_residual_band_energy


BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))


def condition_branch(wave):
    """Compute the carrier and conditional inputs exclusively from this branch's voltage."""
    if wave.ndim != 4 or wave.shape[1:] != (4, 15, 400):
        raise ValueError("expected four complete 30-second branch voltage sequences")
    power = eeg_residual_band_energy(wave, BANDS).clamp_min(1e-20).log()
    prev = torch.cat((power[:, :, :1], power[:, :, :-1]), dim=2)
    next_ = torch.cat((power[:, :, 1:], power[:, :, -1:]), dim=2)
    quantiles = torch.quantile(power[..., 2], wave.new_tensor([.25, .5, .75]), dim=1)
    field = torch.stack((quantiles[1], quantiles[2] - quantiles[0]), dim=-1)
    features = torch.cat((power, prev, next_, field[:, None].expand(-1, 4, -1, -1)), dim=-1)
    cutoff = torch.fft.rfftfreq(6000, 1 / 200, device=wave.device)
    coeff = torch.fft.rfft(wave.flatten(-2), dim=-1).masked_fill((cutoff < 8) | (cutoff >= 13), 0.0)
    carrier = torch.fft.irfft(coeff, n=6000, dim=-1)
    return features, carrier


class VoltageBranchGain(nn.Module):
    """Predict a smooth positive local gain without changing the branch output shape."""

    def __init__(self, center, scale, *, hidden, bound, smooth, conditional):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.site = nn.Parameter(torch.zeros(4))
        self.residual = nn.Sequential(nn.Linear(len(center), hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False))
        nn.init.zeros_(self.residual[-1].weight)
        self.residual.requires_grad_(conditional)
        self.conditional = conditional
        self.bound = math.log(bound)
        self.smooth = smooth

    def forward(self, wave, features=None, carrier=None):
        if not self.conditional and carrier is None:
            _, carrier = condition_branch(wave)
        elif features is None or carrier is None:
            features, carrier = condition_branch(wave)
        log_gain = self.site[None, :, None].expand(len(wave), -1, 15)
        if self.conditional:
            log_gain = log_gain + self.residual((features - self.center) / self.scale).squeeze(-1)
        capped = self.bound * log_gain.tanh()
        knots = capped.flatten(0, 1).unsqueeze(1)
        native = F.interpolate(knots, size=6000, mode="linear", align_corners=False)
        radius = self.smooth // 2
        filtered = F.avg_pool1d(F.pad(native, (radius, radius), mode="replicate"), self.smooth, stride=1)
        gain = filtered.exp().reshape(len(wave), 4, 6000)
        return wave + ((gain - 1) * carrier).reshape_as(wave)


class IntegerAlphaDecoder(nn.Module):
    """The original decoder with an independently applied output calibration for each branch."""

    def __init__(self, source, calibrations):
        super().__init__()
        self.source = source.eval().requires_grad_(False)
        self.calibrations = nn.ModuleDict(calibrations)

    def decode_branch(self, branch, ids):
        if (ids.ndim != 2 or ids.shape[-1] != 15 or len(ids) % 4
                or ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
            raise ValueError("expected one integer sequence for each of four sites")
        book = self.source.branches[branch]["quantizer"]
        if book.training or not bool(book.initialized) or (ids < 0).any() or (ids >= len(book.codebook)).any():
            raise ValueError("original initialized dictionary and in-range IDs required")
        with torch.no_grad():
            wave = self.source._decode_component(branch, book.get_embedding(ids.long())).reshape(-1, 4, 15, 400)
        return self.calibrations[branch](wave).reshape(len(ids), 15, 400)

    def decode_ids(self, ids):
        if set(ids) != {"S", "O"} or ids["S"].shape != ids["O"].shape:
            raise ValueError("aligned independent S and O sequences are required")
        waves = {branch: self.decode_branch(branch, ids[branch]) for branch in ("S", "O")}
        return dict(waves, sum=waves["S"] + waves["O"])
