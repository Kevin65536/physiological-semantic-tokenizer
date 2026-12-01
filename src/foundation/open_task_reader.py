"""Phase-aware task readers for supervised continuous EEG and Hb attributes."""

import torch
from torch import nn


class TemporalModality(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(32, width, 3, padding=1), nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1), nn.GELU(),
        )
        self.phase = nn.Sequential(nn.Linear(3 * width, width), nn.LayerNorm(width), nn.Tanh())

    def forward(self, values):
        ordered = values.permute(0, 1, 3, 2).reshape(len(values), 32, 15)
        phase_means = self.temporal(ordered).unflatten(-1, (3, 5)).mean(-1)
        return self.phase(phase_means.flatten(1))


class OpenTaskReader(nn.Module):
    """Match learnable capacity across additive and paired interaction arms."""

    def __init__(self, width, *, interaction=False, modalities=(0, 1)):
        super().__init__()
        if modalities not in ((0, 1), (0,), (1,)) or (interaction and len(modalities) != 2):
            raise ValueError("invalid modality design")
        self.modalities = modalities
        self.interaction = interaction
        # Seeded paired arms share both encoder initializations. Single-modality
        # controls keep only their participating encoder after initialization.
        branches = [TemporalModality(width) for _ in range(2)]
        self.encoders = nn.ModuleList(branches[index] for index in modalities)
        self.head = nn.Linear(2 * width * len(modalities), 2)

    def forward(self, values, available):
        if (values.ndim != 5 or values.shape[1:] != (2, 4, 15, 8)
                or available.shape != values.shape[:2] or available.dtype != torch.bool):
            raise ValueError("expected event x modality x site x slot x attribute and modality availability")
        latent = []
        for encoder, index in zip(self.encoders, self.modalities, strict=True):
            shown = available[:, index]
            clean = values[:, index].masked_fill(~shown[:, None, None, None], 0)
            latent.append(encoder(clean).masked_fill(~shown[:, None], 0))
        quadratic = [value.square() for value in latent]
        if self.interaction:
            product = 0.5 * latent[0] * latent[1]
            quadratic = [value + product for value in quadratic]
        active = available[:, self.modalities].any(1)
        return self.head(torch.cat(latent + quadratic, dim=1)).masked_fill(~active[:, None], 0)
