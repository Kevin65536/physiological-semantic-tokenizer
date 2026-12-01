"""Hard-ID task gradients and a regularized ordered four-stream readout."""

import torch
from torch import nn
from torch.nn import functional as F
from scipy.linalg import solve
import numpy as np

from .fixed_span_reader import four_stream_hidden


def exact_eeg_codes(net, waves):
    """Use the frozen quantizer's exact forward values and identity backward values."""
    ids, codes = [], []
    for name, latent in net.encode_continuous(waves.flatten(0, 1)).items():
        book = net.branches[name]["quantizer"]
        if book.training or not bool(book.initialized):
            raise ValueError("task adaptation needs initialized, frozen dictionary lookup")
        with torch.no_grad():
            indices = book(latent).hard_ids
            values = book.get_embedding(indices)
        ids.append(indices.reshape(waves.shape[:3]))
        codes.append((values + (latent - latent.detach())).reshape(*waves.shape[:3], -1))
    return torch.stack(ids, dim=1), torch.stack(codes, dim=1)


def ordered_ridge_parameters(values, labels, alpha):
    """Compile a trace-normalized ordered ridge into a fixed differentiable affine map."""
    x = values.reshape(len(values), -1).astype(np.float64, copy=True)
    target = np.asarray(labels, dtype=np.float64)
    mean = x.mean(0)
    target_mean = target.mean(0)
    x -= mean
    scale = x.std(0)
    scale[scale == 0] = 1
    x /= scale
    kernel = x @ x.T
    denominator = max(np.diag(kernel).mean(), 1e-12)
    kernel /= denominator
    alpha_identity = alpha * np.eye(len(x))
    arguments = solve(kernel + alpha_identity, target - target_mean, assume_a="pos")
    weight = (x.T @ arguments) / (denominator * scale[:, None])
    bias = target_mean - mean @ weight
    return torch.from_numpy(weight.T.copy()).float(), torch.from_numpy(bias).float()


class OrderedCodeTaskHead(nn.Module):
    """Full ordered hard-code ridge plus a zero-initialized contextual residual."""

    def __init__(self, width, weight, bias, rank):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.project = nn.ModuleList(nn.Linear(width, rank, bias=False) for _ in range(4))
        self.residual = nn.Linear(4 * 4 * 15 * rank, len(bias), bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, eeg, hb, xy, reader, *, cross, label_gradient=True):
        if not label_gradient:
            eeg = eeg.detach()
        codes = torch.cat((eeg, hb), dim=1)
        baseline = F.linear(codes.flatten(1), self.weight, self.bias)
        hidden = torch.zeros(eeg[:, 0].shape[:-1], dtype=torch.bool, device=eeg.device)
        context = four_stream_hidden(reader, [eeg.unbind(1), hb.unbind(1)], xy, [hidden, hidden], cross=cross)
        low_rank = torch.stack([F.gelu(layer(context[:, j])) for j, layer in enumerate(self.project)], dim=1)
        return baseline + self.residual(low_rank.flatten(1))
