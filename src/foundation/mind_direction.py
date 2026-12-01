"""Trainable local EEG filter banks and a finite-support early-to-late lag readout."""

import math

import torch
from torch import nn


class LearnedSpectrum(nn.Module):
    """One trainable spatial projection and FIR bank, scoped to each complete bin."""

    def __init__(self, channels, width, bands):
        super().__init__()
        self.spatial = nn.Conv1d(channels, width, 1, bias=False)
        self.filter = nn.Conv1d(width, width * bands, 51, groups=width, bias=False)
        time = (torch.arange(51) - 25) / 200
        centers = torch.linspace(9., 27., bands)
        kernels = torch.cos(2 * torch.pi * centers[:, None] * time) * torch.hann_window(51, periodic=False)
        kernels = kernels / kernels.square().sum(1, keepdim=True).sqrt()
        with torch.no_grad():
            self.filter.weight.copy_(kernels.repeat(width, 1).unsqueeze(1))

    def forward(self, eeg):
        if eeg.ndim != 4 or eeg.shape[-1] != 200:
            raise ValueError("expected [trial, second, EEG electrode, 200 local samples]")
        batch, seconds = eeg.shape[:2]
        signal = eeg.flatten(0, 1)
        signal = signal - signal.mean(-1, keepdim=True)
        projected = self.spatial(signal)
        width = projected.shape[1]
        taps = self.filter.weight.shape[-1]
        # Zero-padded convolution with reversed taps computes the same valid
        # cross-correlation as the grouped FIR and never crosses an observed bin.
        kernels = self.filter.weight.reshape(width, -1, taps).flip(-1)
        voltage = torch.fft.rfft(projected, n=256)[:, :, None]
        frequency_response = torch.fft.rfft(kernels, n=256)
        response = torch.fft.irfft(voltage * frequency_response, n=256)[..., taps-1:200]
        return torch.log(response.square().mean(-1).clamp_min(1e-7)).reshape(batch, seconds, -1)


class LagReadout(nn.Module):
    """Finite positive-lag source mixtures added to a trained known-history prediction."""

    def __init__(self, eeg_channels, history_features, outcome_channels, width=16, bands=3):
        super().__init__()
        self.spectrum = LearnedSpectrum(eeg_channels, width, bands)
        self.history = nn.Sequential(nn.Linear(history_features, width), nn.GELU())
        self.history_out = nn.Linear(width, 6 * outcome_channels)
        self.source = nn.Linear(width * bands, width)
        self.source_out = nn.Linear(width, outcome_channels, bias=False)
        self.center = nn.Parameter(torch.linspace(-1.1, 1.1, width))
        self.spread = nn.Parameter(torch.zeros(width))
        self.state_adjustment = nn.Linear(width, width, bias=False)
        self.output_channels = outcome_channels

    def lag_weights(self, history_state, delays):
        if delays.ndim != 3 or delays.shape[1:] != (6, 3) or not torch.isfinite(delays).all() or (delays <= 0).any():
            raise ValueError("all admitted early EEG bins precede all six late optical bins")
        center = 1 + 7.5 * torch.sigmoid(self.center + .4 * self.state_adjustment(history_state).tanh())
        spread = .35 + 3.65 * torch.sigmoid(self.spread)
        cost = ((delays[..., None] - center[:, None, None]) / spread).square() / 2
        return (-cost).softmax(2)

    def forward(self, eeg, history, delays, source_available=True, *, equal_time=False):
        state = self.history(history)
        baseline = self.history_out(state).reshape(-1, 6, self.output_channels)
        if isinstance(source_available, bool) and not source_available:
            return baseline
        source = torch.tanh(self.source(self.spectrum(eeg)))
        weights = self.lag_weights(state, delays)
        if equal_time:
            weights = torch.full_like(weights, 1 / weights.shape[2])
        delta = self.source_out(torch.einsum("btsh,bsh->bth", weights, source))
        present = torch.as_tensor(source_available, device=eeg.device, dtype=eeg.dtype).reshape(-1, 1, 1)
        return baseline + delta * present


class HistoryOnly(nn.Module):
    def __init__(self, inputs, outputs, width):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, 6 * outputs))
        self.outputs = outputs

    def forward(self, values):
        return self.readout(values).reshape(-1, 6, self.outputs)


class DirectionReadout(nn.Module):
    """Fit one motor-window EEG feature set for paired binary or unconditioned four-way logits."""

    def __init__(self, eeg_channels, hb_inputs, width=12, bands=3, four_way=False):
        super().__init__()
        if not eeg_channels and not hb_inputs:
            raise ValueError("one observed instrument is required")
        self.spectrum = LearnedSpectrum(eeg_channels, width, bands) if eeg_channels else None
        self.eeg_head = nn.Sequential(nn.Linear(3 * width * bands, width), nn.LayerNorm(width), nn.GELU()) if eeg_channels else None
        self.hb_head = nn.Sequential(nn.Linear(hb_inputs, width), nn.LayerNorm(width), nn.GELU()) if hb_inputs else None
        factor = 3 if self.eeg_head is not None and self.hb_head is not None else 1
        self.readout = nn.Linear(factor * width, 4)
        self.four_way = four_way

    def forward(self, eeg, hb, pair=None, observe=(True, True)):
        if self.four_way and pair is not None:
            raise ValueError("the unconditioned four-way reader cannot receive schedule metadata")
        if not self.four_way and pair is None:
            raise ValueError("paired binary diagnosis requires the known pair")
        left = self.eeg_head(self.spectrum(eeg).flatten(1)) if self.eeg_head is not None else None
        right = self.hb_head(hb) if self.hb_head is not None else None
        if left is not None and right is not None:
            if not observe[0]:
                left = torch.zeros_like(left)
            if not observe[1]:
                right = torch.zeros_like(right)
            view = torch.cat((left, right, left * right / math.sqrt(left.shape[1])), dim=1)
        else:
            view = left if left is not None else right
        logits = self.readout(view)
        return logits if self.four_way else logits.reshape(-1, 2, 2)[torch.arange(len(pair), device=pair.device), pair]
