"""Ordered low-rank EEG and Hb encoders for asynchronous masked reconstruction."""

import torch
from torch import nn


def interpolate_visible(values, visible):
    """Interpolate internal gaps without reading a held measurement."""
    if (values.ndim != 4 or values.shape[1:] != (2, 15, 32)
            or visible.shape != values.shape[:3] or visible.dtype != torch.bool
            or not visible[..., [0, -1]].all()):
        raise ValueError("expected ordered attributes and observed endpoints for both modalities")
    grid = torch.arange(values.shape[2], device=values.device).expand_as(visible)
    left = torch.cummax(grid.masked_fill(~visible, -1), -1).values
    right = torch.cummin(grid.masked_fill(~visible, values.shape[2]).flip((-1,)), -1).values.flip((-1,))
    clean = values.masked_fill(~visible.unsqueeze(-1), 0)
    start = clean.gather(2, left.unsqueeze(-1).expand_as(values))
    stop = clean.gather(2, right.unsqueeze(-1).expand_as(values))
    weight = ((grid - left) / (right - left).clamp_min(1)).unsqueeze(-1)
    return torch.lerp(start, stop, weight)


class OrderedMaskedRepresentation(nn.Module):
    def __init__(self, rank, *, use_partner):
        super().__init__()
        self.rank = rank
        self.use_partner = use_partner
        self.encoders = nn.ModuleList(nn.Conv1d(33, 2 * rank, 3, padding=1) for _ in range(2))
        self.decoders = nn.ModuleList(nn.Linear(2 * rank, 32) for _ in range(2))
        self.activation = nn.GELU()

    def components(self, interpolated, visible):
        x = torch.cat((interpolated, visible.unsqueeze(-1)), -1)
        return tuple(self.activation(encoder(x[:, modality].transpose(1, 2))).transpose(1, 2)
                     .split(self.rank, dim=-1) for modality, encoder in enumerate(self.encoders))

    def forward(self, values, visible, *, donor=None, disable_auxiliary=False):
        baseline = interpolate_visible(values, visible)
        own = self.components(baseline, visible)
        other = own if donor is None else self.components(interpolate_visible(donor, visible), visible)
        state = []
        for modality, (primary, local) in enumerate(own):
            secondary = other[1 - modality][1] if self.use_partner else local
            if disable_auxiliary:
                secondary = torch.zeros_like(secondary)
            state.append(torch.cat((primary, secondary), -1))
        representation = torch.stack(state, 1)
        correction = torch.stack([decoder(value) for decoder, value in zip(self.decoders, state, strict=True)], 1)
        return baseline + correction, representation
