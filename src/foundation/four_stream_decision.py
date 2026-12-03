"""Matched task-reader adapters for the existing four lag paths."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from src.foundation.typed_span import LagPath


class AdaptedLagPath(LagPath):
    """Keep the original Q/K/V and attention, and adapt its realized message."""

    def __init__(self, original, architecture):
        # Copy the inherited layers and buffers exactly, including their device and dtype.
        nn.Module.__init__(self)
        original = deepcopy(original)
        for name, layer in original.named_children():
            self.add_module(name, layer)
        for name, parameter in original.named_parameters(recurse=False):
            self.register_parameter(name, parameter)
        for name, buffer in original.named_buffers(recurse=False):
            self.register_buffer(name, buffer)
        self.architecture = architecture
        width = self.query.in_features
        options = dict(device=self.gate.device, dtype=self.gate.dtype)
        if architecture == "conditional":
            self.condition = nn.Linear(2 * width, 1, **options)
            nn.init.zeros_(self.condition.weight)
            nn.init.zeros_(self.condition.bias)
        elif architecture == "generic":
            self.down = nn.Linear(width, 1, **options)
            self.up = nn.Linear(1, width, bias=False, **options)
            nn.init.zeros_(self.up.weight)
        else:
            raise ValueError(f"unrecognized path adapter {architecture!r}")

    def attention(self, target, source, to_hb, timed, hidden=None):
        raise NotImplementedError("Inspect adapted task paths through their realized forward messages")

    def forward(self, target, source, to_hb, timed):
        weights = super().attention(target, source, to_hb, timed)[..., :-1]
        incoming = weights @ self.value(source)
        if self.architecture == "conditional":
            gain = self.gate + 0.1 * self.condition(torch.cat((target, incoming), dim=-1)).tanh()
            return gain * incoming
        residual = self.up(self.down(incoming).tanh())
        # Preserve abstention when every source weight is zero, including a learned down bias.
        return self.gate * incoming + 0.1 * residual * weights.sum(-1, keepdim=True)


def adapt_paths(reader, architecture, *, seed=0):
    """Replace lag paths once on a fully visible shared task-reader backbone."""
    if architecture == "fixed":
        return
    if len(reader.paths) != 4 or any(type(path) is not LagPath for path in reader.paths):
        raise ValueError("adapters require the four original lag paths")
    device = reader.paths[0].gate.device
    cuda_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        reader.paths = nn.ModuleList(AdaptedLagPath(path, architecture) for path in reader.paths)


def donor_indices(ledger, rows):
    """Restrict the registered disjoint 30-second donor permutation to the supplied rows."""
    rows = np.asarray(rows, dtype=np.int64)
    if (not np.array_equal(ledger.index.to_numpy(), np.arange(len(ledger))) or rows.ndim != 1
            or len(np.unique(rows)) != len(rows) or np.any((rows < 0) | (rows >= len(ledger)))):
        raise ValueError("donors require unique panel positions")
    allowed = ledger.iloc[rows]
    group = ["dataset", "subject", "split", "task", "record", "condition"]
    coordinates = ["eeg_start", "hb_start"]
    starts = allowed[coordinates].to_numpy(dtype=float)
    if (not set(allowed.split).issubset({"train", "validation"}) or allowed[group].isna().any().any()
            or not np.isfinite(starts).all() or allowed.id.isna().any() or allowed.id.duplicated().any()):
        raise ValueError("donor panel has a forbidden split or malformed event coordinates")
    mapped = allowed.donor.to_numpy()
    if not np.issubdtype(mapped.dtype, np.integer) or np.any((mapped < -1) | (mapped >= len(ledger))):
        raise ValueError("invalid registered donor positions")
    present = mapped >= 0
    recipient, donor = allowed.iloc[present], ledger.iloc[mapped[present]]
    gap = np.abs(recipient[coordinates].to_numpy() - donor[coordinates].to_numpy())
    if (not np.array_equal(recipient[group].to_numpy(), donor[group].to_numpy()) or not (gap >= 30).all()
            or donor.index.has_duplicates):
        raise ValueError("registered donors must be same-person matched, disjoint and one-to-one")
    paired = present & np.isin(mapped, rows)
    return np.where(paired, mapped, -1), paired.astype(np.int64)
