"""Keep short-time band estimates from frozen EEG S/O word vectors in the task head."""

import math

import torch
from torch import nn

from src.foundation.four_stream_physical_readout import fit_site_affine


ARCHITECTURES = (
    "eeg_theta_slots", "eeg_alpha_slots", "eeg_theta_target_shuffled", "eeg_theta_order_shuffled",
)
BAND_INDEX = {"eeg_alpha_slots": 1, **{name: 0 for name in ARCHITECTURES if name != "eeg_alpha_slots"}}
PERMUTATION_MODULUS = 2147483647


def slot_order(words):
    """Derive an event-specific permutation from the four retained integer streams."""
    if words is None or words.ndim != 4 or words.shape[1:] != (4, 4, 15) or words.dtype != torch.long:
        raise ValueError("chronology control expects all four streams on the native integer grid")
    # An order-invariant key from EEG alone keeps the null independent of Hb and event metadata.
    eeg = words[:, :2]
    fingerprint = ((eeg + 1) * (eeg + 17) * 2654435761).remainder(PERMUTATION_MODULUS)
    sites = torch.arange(1, 9, dtype=torch.long, device=words.device)
    key = (fingerprint.sum(-1).reshape(len(words), 8) * (16807 * sites + 29 * sites.pow(3))).sum(1)
    slots = torch.arange(1, 16, dtype=torch.long, device=words.device)
    state = (key[:, None] + 104729 * slots.pow(3)).remainder(PERMUTATION_MODULUS)
    for _ in range(2):
        state = ((state ^ (state >> 16)) * 73244475).remainder(PERMUTATION_MODULUS)
    return state.argsort(dim=1, stable=True)


def change_slots(values, *, kind="ordered", center=None, words=None):
    """Controlled changes preserve the event's support and distinguish means from chronology."""
    if values.ndim != 4 or values.shape[1:] != (4, 15, 1):
        raise ValueError("expected four sites, fifteen native-time slots and one band")
    if kind == "ordered":
        return values
    if kind == "order_shuffled":
        order = slot_order(words)
        return torch.take_along_dim(values, order[:, None, :, None], dim=2)
    mean = values.mean(dim=2, keepdim=True)
    if kind == "centered":
        return values - mean
    if kind == "mean_only":
        return mean.expand_as(values)
    if center is None or center.shape != (4, 1):
        raise ValueError("mean replacement requires a four-site fit-only center")
    if kind == "fit_mean":
        return center[:, None].expand_as(values)
    if kind == "replace_mean":
        return values - mean + center[:, None]
    raise ValueError(f"unknown physical EEG slot intervention {kind!r}")


class _TaskEEGBand(nn.Module):
    def __init__(self, code_dim):
        super().__init__()
        self.register_buffer("slope", torch.zeros(4, 2 * code_dim, 1))
        self.register_buffer("intercept", torch.zeros(4, 1))
        self.register_buffer("center", torch.zeros(4, 1))
        self.register_buffer("scale", torch.ones(4, 1))
        self.logits = nn.Linear(4 * 15, 2, bias=False)
        nn.init.zeros_(self.logits.weight)

    def _vectors(self, eeg):
        values = torch.cat(eeg, dim=-1)
        if values.shape[1:] != (4, 15, self.slope.shape[1]):
            raise ValueError("slot readout needs the two EEG word vectors at every native site and time")
        return values

    def describe(self, eeg):
        return torch.einsum("nstd,sdf->nstf", self._vectors(eeg), self.slope) + self.intercept[:, None]

    @torch.no_grad()
    def fit(self, eeg, observed, weights, penalty):
        values = self._vectors(eeg).double()
        if observed.shape != (*values.shape[:3], 1) or weights.shape != (len(values),):
            raise ValueError("absolute band targets or weights differ from the fitting word grid")
        observed, weights = observed.to(values), weights.to(values)
        if (not math.isfinite(penalty) or penalty <= 0 or not torch.isfinite(values).all()
                or not torch.isfinite(observed).all() or not torch.isfinite(weights).all()
                or (weights <= 0).any() or not weights.sum().isclose(weights.new_tensor(1))):
            raise ValueError("physical band fitting needs finite values and normalized positive person weights")
        slope, intercept = fit_site_affine(values, observed, weights, penalty)
        self.slope.copy_(slope)
        self.intercept.copy_(intercept)

        prediction = self.describe(eeg).double()
        center = torch.einsum("n,nstf->sf", weights / 15, prediction)
        scale = torch.einsum("n,nstf->sf", weights / 15, (prediction - center[:, None]).square()).sqrt()
        if not torch.isfinite(scale).all() or (scale <= 1e-9).any():
            raise ValueError("fit EEG slot amplitudes have degenerate scale")
        self.center.copy_(center)
        self.scale.copy_(scale)

    def delta(self, values):
        return self.logits(((values - self.center[:, None]) / self.scale[:, None]).flatten(1))


class EEGSlotReadout(nn.Module):
    """Add a zero-start, equal-capacity 15-slot residual to the existing EEG head only."""

    def __init__(self, code_dim, tasks, architecture):
        super().__init__()
        if architecture not in ARCHITECTURES or code_dim < 1 or len(set(tasks)) != len(tasks):
            raise ValueError("unexpected EEG slot readout design")
        self.architecture = architecture
        self.tasks = nn.ModuleDict({task: _TaskEEGBand(code_dim) for task in tasks})

    def fit_task(self, task, codes, observed, weights, *, penalty):
        # The caller selects the band and any matched target permutation before fitting.
        self.tasks[task].fit(codes[0], observed, weights, penalty)

    def describe(self, task, codes):
        return self.tasks[task].describe(codes[0])

    def residual(self, task, values, words=None, *, intervention=None):
        head = self.tasks[task]
        default = "order_shuffled" if self.architecture == "eeg_theta_order_shuffled" else "ordered"
        changed = change_slots(values, kind=intervention or default, center=head.center, words=words)
        return head.delta(changed)

    def forward(self, task, codes, logits, words=None):
        delta = self.residual(task, self.describe(task, codes), words)
        return torch.stack((logits[:, 0] + delta, logits[:, 1]), dim=1)
