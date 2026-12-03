"""Matched short-time and slotwise residuals for the final task projection."""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


class _BranchTemporalResidual(nn.Module):
    def __init__(self, width, rank, *, pointwise):
        super().__init__()
        self.pointwise = pointwise
        self.down = nn.ModuleList(nn.Linear(width, rank) for _ in range(3))
        self.up = nn.Linear(3 * rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, center, left, right):
        inputs = (center, center, center) if self.pointwise else (center, left - center, right - center)
        hidden = [F.gelu(layer(x)) for layer, x in zip(self.down, inputs, strict=True)]
        return center + self.up(torch.cat(hidden, dim=-1))


def _edge_neighbors(value):
    """Gather adjacent slots at one site, replicating the first and last samples."""
    left = torch.cat((value[..., :1, :], value[..., :-1, :]), dim=-2)
    right = torch.cat((value[..., 1:, :], value[..., -1:, :]), dim=-2)
    return left, right


class OrderedTemporalResidual(nn.Module):
    """Adapt separate stream vectors immediately before the native ordered head."""

    architectures = ("temporal", "pointwise", "temporal_shuffled")
    sites = 4
    slots = 15

    def __init__(self, width, architecture, *, rank=2, seed=0):
        super().__init__()
        if architecture not in self.architectures or not 1 <= rank <= width:
            raise ValueError("invalid short-time architecture or rank")
        self.architecture = architecture
        self.width = width
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.branches = nn.ModuleList(
                _BranchTemporalResidual(width, rank, pointwise=architecture == "pointwise")
                for _ in range(4)
            )

        # The interior permutation has no originally adjacent pairs, including its boundary joins.
        order = torch.tensor((0, 1, 2, 7, 10, 4, 8, 11, 5, 9, 6, 3, 12, 13, 14))
        interior = torch.zeros(self.slots, dtype=torch.bool)
        interior[3:12] = True
        self.register_buffer("order", order, persistent=False)
        self.register_buffer("restore", order.argsort(), persistent=False)
        self.register_buffer("interior", interior[:, None], persistent=False)

    def neighbors(self, center):
        left, right = _edge_neighbors(center)
        if self.architecture == "temporal_shuffled":
            shuffled = _edge_neighbors(center.index_select(-2, self.order))
            left, right = (
                torch.where(self.interior, alternate.index_select(-2, self.restore), original)
                for alternate, original in zip(shuffled, (left, right), strict=True)
            )
        return left, right

    def forward(self, modality, ordered):
        if (modality not in (0, 1) or ordered.ndim != 2
                or ordered.shape[-1] != self.sites * self.slots * 2 * self.width):
            raise ValueError("short-time residual requires one native ordered task-head input")
        values = ordered.reshape(len(ordered), self.sites, self.slots, 2 * self.width)
        projected = []
        for branch, center in enumerate(values.split(self.width, dim=-1)):
            left, right = self.neighbors(center)
            projected.append(self.branches[2 * modality + branch](center, left, right))
        return torch.cat(projected, dim=-1).flatten(1)


@contextmanager
def temporal_head_inputs(task_model, temporal):
    """Run the temporal residual before any captures of the realized task-head inputs."""
    if temporal is None:
        yield
        return

    def adapt(modality, _head, args):
        return (temporal(modality, args[0]),)

    with ExitStack() as hooks:
        for modality, head in enumerate(task_model.ordered):
            handle = head.register_forward_pre_hook(partial(adapt, modality), prepend=True)
            hooks.callback(handle.remove)
        yield
