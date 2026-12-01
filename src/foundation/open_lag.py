"""Asymmetric distributed EEG-lag model for recovering a hidden Hb interval."""

import torch
from torch import nn


class LagResidual(nn.Module):
    """Learn signed source effects using several Hb-state-conditioned lag mixtures."""

    def __init__(self, hb_inputs, source_inputs, seconds, optical_outputs, offsets,
                 hb_width, heads, head_width):
        super().__init__()
        self.seconds = seconds
        self.optical_outputs = optical_outputs
        self.offsets = offsets
        self.heads = heads
        self.head_width = head_width
        self.optical = nn.Sequential(nn.Linear(hb_inputs, hb_width), nn.GELU())
        self.optical_out = nn.Linear(hb_width, seconds * optical_outputs)
        self.source = nn.Sequential(nn.Linear(source_inputs, heads * head_width), nn.GELU())
        self.offset_logits = nn.Linear(hb_width, heads * offsets)
        self.source_out = nn.Linear(heads * head_width, optical_outputs, bias=False)

    def lag_weights(self, state):
        return self.offset_logits(state).reshape(-1, self.heads, self.offsets).softmax(dim=-1)

    def forward(self, visible, source):
        state = self.optical(visible)
        optical = self.optical_out(state).reshape(-1, self.seconds, self.optical_outputs)
        values = self.source(source).unflatten(-1, (self.heads, self.head_width))
        weighted = torch.einsum("bhl,btlhd->bthd", self.lag_weights(state), values)
        return optical + self.source_out(weighted.flatten(-2))
