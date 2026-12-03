"""Task-reader residuals for ordered four-stream hard-code vectors."""

import torch
from torch import nn
from torch.nn import functional as F


class _BranchCoordination(nn.Module):
    """Use one site's companion code at the current slot and its immediate neighbors."""

    def __init__(self, dim, rank):
        super().__init__()
        self.own = nn.Linear(dim, rank)
        self.companion = nn.Linear(dim, rank)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, own, companion):
        # Replicate the two edge values so the temporal support never wraps.
        previous = torch.cat((companion[..., :1, :], companion[..., :-1, :]), dim=-2)
        following = torch.cat((companion[..., 1:, :], companion[..., -1:, :]), dim=-2)
        local = 0.5 * companion + 0.25 * (previous + following)
        interaction = F.gelu(self.own(own)) * self.companion(local).tanh()
        return own + self.up(interaction)


class LocalSOResidual(nn.Module):
    """Coordinate target-branch inputs to the native queries and keep their four identities."""

    def __init__(self, dim, architecture, *, rank=2, seed=0):
        super().__init__()
        if architecture not in {"local_so", "local_independent"}:
            raise ValueError(f"unknown S/O architecture {architecture!r}")
        if not 1 <= rank <= dim:
            raise ValueError("S/O residual rank must lie within the code-vector width")
        self.architecture = architecture
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.branches = nn.ModuleList(_BranchCoordination(dim, rank) for _ in range(4))

    def forward(self, codes):
        if len(codes) != 2 or any(len(pair) != 2 for pair in codes):
            raise ValueError("S/O coordination requires two branches in each of two modalities")
        result = []
        for modality, pair in enumerate(codes):
            companions = pair[::-1] if self.architecture == "local_so" else pair
            result.append([
                self.branches[2 * modality + branch](own, partner)
                for branch, (own, partner) in enumerate(zip(pair, companions, strict=True))
            ])
        return result


def forward_task(task_model, codes, xy, *, coordination=None, source_codes=None, source_xy=None, **kwargs):
    """Run the existing reader on local query inputs and original cross-path source keys."""
    if coordination is None:
        return task_model(codes, xy, source_codes=source_codes, source_xy=source_xy, **kwargs)
    sources = codes if source_codes is None else source_codes
    return task_model(coordination(codes), xy, source_codes=sources, source_xy=source_xy, **kwargs)
