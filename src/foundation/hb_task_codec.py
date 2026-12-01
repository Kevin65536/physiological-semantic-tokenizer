"""Train the emitted Hb codebook with waveform and task losses."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.foundation.hb_trajectory_codec import HBCodec


def nearest(values, book):
    # Integer assignments update as centers move. Within a step the assignments
    # are fixed and losses differentiate through the selected centers only.
    with torch.no_grad():
        return (book.square().sum(-1) - 2 * values @ book.T).argmin(-1)


def phase_features(values):
    """Two-color mean and slope for the 15 two-second slots of each site."""
    x = values.reshape(-1, 4, 300, 2)
    x = x - x[..., :50, :].mean(-2, keepdim=True)
    patches = x.reshape(-1, 4, 15, 20, 2)
    time = torch.arange(20, dtype=patches.dtype, device=patches.device) / 10 - 0.95
    level = patches.mean(-2)
    slope = (patches * time[:, None]).sum(-2) / time.square().sum()
    return torch.cat((level, slope), dim=-1).flatten(1)


class TaskHbCodec(nn.Module):
    """Exact hard vectors from a local or whole/residual v2 checkpoint."""

    def __init__(self, initial):
        super().__init__()
        if initial.mode not in ("local", "whole_residual"):
            raise ValueError("task codec requires the matched 12-bit local/whole comparison")
        self.mode = initial.mode
        self.register_buffer("location", torch.tensor(initial.location))
        self.register_buffer("scale", torch.tensor(initial.scale))
        self.coarse = nn.Parameter(torch.tensor(initial.coarse), requires_grad=initial.mode != "local")
        self.local = nn.Parameter(torch.tensor(initial.local))
        self.head = nn.Linear(4 * 15 * 4, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def normalize(self, wave):
        return (wave - self.location) / self.scale

    def decode(self, values):
        if values.ndim != 3 or values.shape[1:] != (60, 2):
            raise ValueError("expected normalized [clip, 60 times, 2 colors]")
        if self.mode == "local":
            ids = nearest(values.reshape(-1, 40), self.local)
            return self.local[ids].reshape_as(values), ids.reshape(-1, 3)
        first = nearest(values.flatten(1), self.coarse)
        base = self.coarse[first].reshape_as(values)
        fine = nearest((values - base).reshape(-1, 40), self.local)
        return base + self.local[fine].reshape_as(values), torch.column_stack((first, fine.reshape(-1, 3)))

    def objective(self, normalized, target, influence):
        decoded, _ = self.decode(normalized)
        features = phase_features(decoded)
        wave = F.mse_loss(decoded, normalized)
        task = F.cross_entropy(self.head(features.detach()), target)
        # All arms fit the same head on hard decodes. A separate gradient to
        # selected centers keeps the head's learning rate fixed across weights.
        labels_to_centers = F.cross_entropy(
            F.linear(features, self.head.weight.detach(), self.head.bias.detach()), target,
        )
        return wave + task + influence * labels_to_centers, wave, task

    def freeze(self):
        arrays = [value.detach().cpu().numpy().copy() for value in (self.location, self.scale, self.coarse, self.local)]
        return HBCodec(self.mode, *arrays)


def export_head_on_waveforms(decoded, codec, state):
    wave = torch.as_tensor((np.asarray(decoded) - codec.location) / codec.scale)
    with torch.inference_mode():
        return F.linear(phase_features(wave), torch.as_tensor(state["weight"]),
                        torch.as_tensor(state["bias"])).numpy()
