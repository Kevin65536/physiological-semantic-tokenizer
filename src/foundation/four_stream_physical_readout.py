"""Measured short-time readout fitted on hard-code vectors and used in task logits."""

from itertools import permutations
import math

import torch
from torch import nn


ARCHITECTURES = ("physical", "physical_target_shuffled", "physical_phase_shuffled")


def fit_site_affine(features, target, weights, penalty):
    """Fit a standardized site-wise ridge, returning native affine coefficients."""
    slot_weights = weights / features.shape[2]

    def mean(value):
        return torch.einsum("n,nstf->sf", slot_weights, value)

    offset = mean(features)
    target_offset = mean(target)
    centered = features - offset[:, None]
    scale = mean(centered.square()).clamp_min(1e-12).sqrt()
    standardized = centered / scale[:, None]
    cov = torch.einsum("n,nstd,nste->sde", slot_weights, standardized, standardized)
    cross = torch.einsum("n,nstd,nste->sde", slot_weights, standardized, target - target_offset[:, None])
    penalty_eye = penalty * torch.eye(features.shape[-1], device=features.device, dtype=features.dtype)
    slope = torch.linalg.solve(cov + penalty_eye, cross) / scale[..., None]
    intercept = target_offset - torch.einsum("sd,sdf->sf", offset, slope)
    return slope, intercept


def coarsen_slots(values):
    """Mean each of the three consecutive five-slot intervals."""
    if values.ndim != 4 or values.shape[1:3] != (4, 15):
        raise ValueError("physical phase readout expects four sites and fifteen two-second slots")
    return values.reshape(len(values), 4, 3, 5, values.shape[-1]).mean(dim=3)


def gather_phases(phases, order):
    if phases.ndim != 4 or phases.shape[2] != 3 or order.shape != (len(phases), 3):
        raise ValueError("expected one phase permutation per event, shared across sites and descriptors")
    return torch.take_along_dim(phases, order[:, None, :, None], dim=2)


class _ModalityReadout(nn.Module):
    def __init__(self, code_dim, descriptors, *, center_slots):
        super().__init__()
        self.center_slots = center_slots
        self.register_buffer("slope", torch.zeros(4, 2 * code_dim, descriptors))
        self.register_buffer("intercept", torch.zeros(4, descriptors))
        self.register_buffer("phase_center", torch.zeros(4, descriptors))
        self.register_buffer("phase_scale", torch.ones(4, descriptors))
        self.logits = nn.Linear(12 * descriptors, 2, bias=False)
        nn.init.zeros_(self.logits.weight)

    def _vectors(self, codes):
        vectors = torch.cat(codes, dim=-1)
        if vectors.shape[1:3] != (4, 15) or vectors.shape[-1] != self.slope.shape[1]:
            raise ValueError("expected the combined S/O code vectors at all native sites and slots")
        if self.center_slots:
            vectors = vectors - vectors.mean(dim=2, keepdim=True)
        return vectors

    @torch.no_grad()
    def fit(self, codes, observed, weights, *, penalty):
        vectors = self._vectors([branch.double() for branch in codes])
        target = observed.to(vectors)
        if target.shape != (*vectors.shape[:-1], self.slope.shape[-1]):
            raise ValueError("observations differ from the fused S/O code grid")
        if not torch.isfinite(vectors).all() or not torch.isfinite(target).all():
            raise ValueError("physical map requires finite fit values")
        weights = weights.to(vectors)
        slope, intercept = fit_site_affine(vectors, target, weights, penalty)
        self.slope.copy_(slope)
        self.intercept.copy_(intercept)

        # Scale all three phase positions together, preserving within-event phase contrasts.
        # Reuse the persisted map so the registry, scoring and task path use identical values.
        predicted = coarsen_slots(self.describe(codes)).double()
        offset = torch.einsum("n,nspf->sf", weights / 3, predicted)
        scale = torch.einsum("n,nspf->sf", weights / 3, (predicted - offset[:, None]).square()).sqrt()
        if not torch.isfinite(scale).all() or (scale <= 1e-9).any():
            raise ValueError("physical map has a degenerate fitted phase scale")
        self.phase_center.copy_(offset)
        self.phase_scale.copy_(scale)

    def describe(self, codes):
        vectors = self._vectors(codes)
        return torch.einsum("nstd,sdf->nstf", vectors, self.slope) + self.intercept[:, None]

    def projected_logits(self, descriptors, order=None):
        phases = coarsen_slots(descriptors)
        if order is not None:
            phases = gather_phases(phases, order)
        features = (phases - self.phase_center[:, None]) / self.phase_scale[:, None]
        return self.logits(features.flatten(1))


class PhysicalPhaseReadout(nn.Module):
    """Add ordered 10-second features from each descriptor and site to the existing logits."""

    def __init__(self, code_dim, tasks, architecture):
        super().__init__()
        if architecture not in ARCHITECTURES or code_dim < 1:
            raise ValueError("unexpected physical phase readout settings")
        self.architecture = architecture
        self.tasks = nn.ModuleDict({
            name: nn.ModuleList((_ModalityReadout(code_dim, 1, center_slots=True),
                                _ModalityReadout(code_dim, 2, center_slots=False)))
            for name in tasks
        })
        if len(self.tasks) != len(tasks):
            raise ValueError("physical readout needs unique task names")
        # The chronology control needs a reproducible order derived solely from the hard IDs.
        # A signed int64 dot product is exact on CPU and GPU at the registered vocabulary sizes.
        j = torch.arange(1, 241, dtype=torch.int64)
        self.register_buffer("phase_weights", (16807 * j + 29 * j.pow(3)).remainder(2147483647) + 1)
        self.register_buffer("phase_orders", torch.tensor(list(permutations(range(3))), dtype=torch.int64))

    def phase_order(self, words):
        if words is None or words.ndim != 4 or words.shape[1:] != (4, 4, 15) or words.dtype != torch.long:
            raise ValueError("matched chronology control requires integer hard IDs on the fixed grid")
        indexes = (words.flatten(1) * self.phase_weights).sum(dim=1).remainder(2147483647).remainder(6)
        return self.phase_orders[indexes]

    @torch.no_grad()
    def fit_task(self, task, codes, measured, weights, *, penalty):
        if measured.shape != (len(weights), 4, 15, 3) or not weights.is_floating_point():
            raise ValueError("physical readout expects fit weights and paired EEG/Hb descriptor support")
        if not torch.isfinite(weights).all() or (weights <= 0).any() or not weights.sum().isclose(weights.new_tensor(1)):
            raise ValueError("fit event weights must be positive and normalized")
        if not math.isfinite(penalty) or penalty <= 0:
            raise ValueError("physical ridge penalty must be positive")
        target = (measured[..., :1], measured[..., 1:])
        for modality, vectors, observed in zip(self.tasks[task], codes, target, strict=True):
            modality.fit(vectors, observed, weights, penalty=penalty)

    def describe_modality(self, task, codes, modality):
        return self.tasks[task][modality].describe(codes)

    def describe(self, task, codes):
        return torch.cat([self.describe_modality(task, pair, mod) for mod, pair in enumerate(codes)], dim=-1)

    def residual(self, task, descriptors, order=None):
        features = (descriptors[..., :1], descriptors[..., 1:])
        return torch.stack([modality.projected_logits(values, order) for modality, values
                            in zip(self.tasks[task], features, strict=True)], dim=1)

    def forward(self, task, codes, logits, words=None):
        order = self.phase_order(words) if self.architecture == "physical_phase_shuffled" else None
        return logits + self.residual(task, self.describe(task, codes), order)
