"""Apply a physically standardized within-event EEG margin to an unchanged reader."""

import torch

from src.foundation.four_stream_eeg_offset import EEGMarginOffset
from src.foundation.four_stream_eeg_slots import change_slots


def centered_coordinates(values, scale, *, words=None, kind="ordered"):
    if values.ndim != 4 or values.shape[1:] != (4, 15, 1) or scale.shape != (4, 1):
        raise ValueError("centered EEG coordinates require four sites and fifteen slots")
    centered = change_slots(values.double(), kind="centered")
    if kind in ("mean_only", "fit_mean"):
        return centered.new_zeros((len(centered), 60))
    changed = change_slots(centered, kind=kind, words=words)
    return (changed / scale[:, None]).flatten(1)


def centered_scale(values, weights):
    values = change_slots(values.double(), kind="centered")
    if weights.shape != (len(values),) or not weights.sum().isclose(weights.new_tensor(1.)):
        raise ValueError("centered scale expects normalized weights on fit rows")
    scale = torch.einsum("n,nstf->sf", weights.to(values) / 15, values.square()).sqrt()
    if not torch.isfinite(scale).all() or (scale <= 1e-9).any():
        raise ValueError("nonpositive population centered scale on the fitting participants")
    return scale


class CenteredEEGMarginOffset(EEGMarginOffset):
    """Learn per-task weights after removing each event's temporal mean at each site."""

    def __init__(self, code_dim, tasks, architecture):
        super().__init__(code_dim, tasks, architecture)
        self.register_buffer("centered_rms", torch.ones(len(tasks), 4, 1, dtype=torch.float64))

    @torch.no_grad()
    def fit_scale(self, task, codes, weights):
        self.centered_rms[self.task_positions[task]].copy_(centered_scale(self.band.describe(task, codes), weights))

    def coordinates(self, task, codes, words, *, intervention=None):
        values = self.band.describe(task, codes)
        default = "order_shuffled" if self.band.architecture == "eeg_theta_order_shuffled" else "ordered"
        return centered_coordinates(values, self.centered_rms[self.task_positions[task]],
                                    words=words, kind=intervention or default)
