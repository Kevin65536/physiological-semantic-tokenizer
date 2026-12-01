"""Compact paired-instrument reader trained on block labels."""

import torch
from torch import nn


class ContextReader(nn.Module):
    def __init__(self, eeg_inputs, optical_inputs, width):
        super().__init__()
        self.eeg = nn.Sequential(nn.Linear(eeg_inputs, width), nn.LayerNorm(width), nn.GELU())
        self.optical = nn.Sequential(nn.Linear(optical_inputs, width), nn.LayerNorm(width), nn.GELU())
        self.readout = nn.Linear(3 * width, 1)

    def forward(self, eeg, optical, instruments):
        if instruments.shape != (len(eeg), 2) or instruments.dtype != torch.bool or len(optical) != len(eeg):
            raise ValueError("expected one two-instrument mask per matched clip")
        has_eeg, has_hb = (instruments[:, i:i + 1] for i in range(2))
        a = self.eeg(eeg.masked_fill(~has_eeg, 0)).masked_fill(~has_eeg, 0)
        b = self.optical(optical.masked_fill(~has_hb, 0)).masked_fill(~has_hb, 0)
        return self.readout(torch.cat((a, b, a * b), dim=1)).squeeze(1)


def block_logits(logits, groups, clips_per_block):
    """Average admitted clip logits within each independently labeled block."""
    return logits.new_zeros(len(clips_per_block)).index_add_(0, groups, logits) / clips_per_block
