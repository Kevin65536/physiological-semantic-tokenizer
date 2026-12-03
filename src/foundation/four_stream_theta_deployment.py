"""Frozen ordinary reader plus a WG-only hard-code theta residual."""

import math

import torch
from torch import nn

from src.foundation.four_stream_centered_eeg_offset import centered_coordinates
from src.foundation.four_stream_eeg_offset import EEGMarginOffset


class SharedThetaOffset(nn.Module):
    """Apply one frozen scoring weight to the native two-stream θ lookup."""

    def __init__(self, lookup, scale, coefficients, gain, task="wg"):
        super().__init__()
        if (lookup.ndim != 3 or lookup.shape[:2] != (2, 4) or scale.shape != (4, 1)
                or coefficients.shape != (60,) or not math.isfinite(gain) or gain < 0
                or not torch.isfinite(lookup).all() or not torch.isfinite(scale).all()
                or not torch.isfinite(coefficients).all() or (scale <= 0).any()):
            raise ValueError("the shared theta offset needs a finite two-stream lookup and frozen score weight")
        self.register_buffer("lookup", lookup.double())
        self.register_buffer("scale", scale.double())
        self.register_buffer("coefficients", coefficients.double())
        self.register_buffer("gain", torch.as_tensor(gain, dtype=torch.float64))
        self.task = task

    def margin(self, words, *, kind="ordered"):
        if words.ndim != 4 or words.shape[1:] != (4, 4, 15) or words.dtype != torch.long:
            raise ValueError("the shared theta offset needs the native four-stream integer grid")
        sites = torch.arange(4, device=words.device)[None, :, None]
        theta = self.lookup[0, sites, words[:, 0]] + self.lookup[1, sites, words[:, 1]]
        # The assigning map emits a centered θ trajectory before teacher normalization.
        theta = (theta - theta.mean(dim=-1, keepdim=True))[..., None]
        coordinates = centered_coordinates(theta, self.scale, words=words, kind=kind)
        return self.gain * (coordinates @ self.coefficients)

    def forward(self, task, codes, heads, words):
        if task != self.task:
            raise ValueError("the shared theta offset belongs to the word generation task")
        return EEGMarginOffset.offset_heads(heads, self.margin(words))


class ThetaDecision(nn.Module):
    def __init__(self, ordinary, books, offset, temperature, task="wg"):
        super().__init__()
        if len(books) != 2 or any(len(pair) != 2 for pair in books) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("the frozen theta model needs four codebooks and a positive temperature")
        self.ordinary = ordinary
        self.offset = offset
        self.task = task
        self.register_buffer("temperature", torch.as_tensor(temperature, dtype=torch.float64))
        for index, book in enumerate(books[0] + books[1]):
            self.register_buffer(f"book_{index}", book)

    def nominal(self, task, words, geometry):
        if words.shape[1:] != (4, 4, 15) or geometry.shape != (len(words), 2, 4, 2) or words.dtype != torch.long:
            raise ValueError("theta inference expects native four-stream integer windows and static geometry")
        dictionary = [self.get_buffer(f"book_{index}") for index in range(4)]
        codes = [[dictionary[2 * modality + branch][words[:, 2 * modality + branch]] for branch in range(2)]
                 for modality in range(2)]
        return self.ordinary.tasks[task](codes, geometry), codes

    def forward(self, task, words, geometry):
        ordinary, codes = self.nominal(task, words, geometry)
        if task == self.task:
            return self.offset(task, codes, ordinary / self.temperature.to(ordinary), words)
        return ordinary
