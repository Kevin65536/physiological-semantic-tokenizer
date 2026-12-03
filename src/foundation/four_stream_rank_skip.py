"""Frozen ordered rank-four branch factors on the existing integer code grid."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def binary_probability_pool(reader_margin, skip_margin, skip_weight):
    """Return a convex pool of the two binary class probabilities."""
    if (reader_margin.shape != skip_margin.shape or reader_margin.ndim != 1
            or not math.isfinite(skip_weight) or not 0. <= skip_weight <= 1.):
        raise ValueError("expected matching binary margins and a finite probability-pooling weight in [0, 1]")
    reader = torch.sigmoid(torch.stack((-reader_margin, reader_margin), -1))
    skip = torch.sigmoid(torch.stack((-skip_margin, skip_margin), -1))
    return (1. - skip_weight) * reader + skip_weight * skip


class OrderedRankFourSkip(nn.Module):
    """Fuse the actual reader's margin with an ordered four-stream hard-code margin."""

    def __init__(self, left, right, intercept, reader_temperature, skip_temperature):
        super().__init__()
        left, right = (torch.as_tensor(x, dtype=torch.float64).detach().clone() for x in (left, right))
        intercept = torch.as_tensor(intercept, dtype=torch.float64).reshape(()).detach().clone()
        if (left.shape != (4, 60, 4) or right.ndim != 3 or right.shape[:2] != (4, 4)
                or not all(torch.isfinite(x).all() for x in (left, right, intercept))
                or not all(math.isfinite(t) and 0.25 <= t <= 8.0 for t in (reader_temperature, skip_temperature))):
            raise ValueError("expected four finite rank-four branch factors and bounded positive temperatures")
        self.register_buffer("left", left)
        self.register_buffer("right", right)
        self.register_buffer("intercept", intercept)
        self.register_buffer("reader_temperature", torch.tensor(reader_temperature, dtype=torch.float64))
        self.register_buffer("skip_temperature", torch.tensor(skip_temperature, dtype=torch.float64))

    def skip_margin(self, ids, dictionaries):
        if (ids.dtype != torch.int64 or ids.ndim != 4 or ids.shape[1:] != (4, 4, 15)
                or len(dictionaries) != 4 or any(b.ndim != 2 or b.shape[1] != self.right.shape[-1]
                                                  for b in dictionaries)):
            raise ValueError("expected four ordered hard-ID streams and matching frozen dictionaries")
        total = self.intercept.expand(len(ids)).clone()
        for branch, (book, left, right) in enumerate(zip(dictionaries, self.left, self.right, strict=True)):
            words = ids[:, branch].reshape(len(ids), 60)
            vectors = F.embedding(words, book).to(self.left.dtype)
            coefficient = torch.matmul(vectors, right.T)
            total += torch.einsum("ntr,tr->n", coefficient, left)
        return total

    def forward(self, reader_heads, ids, dictionaries, *, strength=0.5):
        if reader_heads.shape != (len(ids), 2, 2) or strength not in (0., 0.5):
            raise ValueError("use two actual reader heads and the fixed zero or half-strength blend")
        fused = reader_heads.mean(1)
        reader_margin = (fused[:, 1] - fused[:, 0]).to(self.left.dtype) / self.reader_temperature
        if strength == 0.:
            return torch.stack((torch.zeros_like(reader_margin), reader_margin), -1)
        skip = self.skip_margin(ids, dictionaries) / self.skip_temperature
        margin = (1. - strength) * reader_margin + strength * skip
        return torch.stack((torch.zeros_like(margin), margin), -1)

    def forward_probabilities(self, reader_heads, ids, dictionaries, *, skip_weight, calibrate_reader=False):
        """Use nominal reader probabilities and calibrated rank probabilities by default."""
        if reader_heads.shape != (len(ids), 2, 2):
            raise ValueError("expected two actual reader heads on the same hard-ID panel")
        fused = reader_heads.mean(1)
        reader_margin = (fused[:, 1] - fused[:, 0]).to(self.left.dtype)
        if calibrate_reader:
            reader_margin = reader_margin / self.reader_temperature
        skip_margin = self.skip_margin(ids, dictionaries) / self.skip_temperature
        return binary_probability_pool(reader_margin, skip_margin, skip_weight)
