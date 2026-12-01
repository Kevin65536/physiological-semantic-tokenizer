"""Choose a complete optical packet at the encoder and dispatch by its transmitted header."""

import numpy as np

from .hb_short_codec import MODES, SHORT_PATHS
from .hb_short_masked_codec import PACKET_BYTES, path_mask


def distortion(truth, decoded, scale):
    valid = path_mask(truth)
    if not np.array_equal(path_mask(decoded), valid) or not valid.any(axis=1).all():
        raise ValueError("scored optical paths must match observed support in every packet")
    delta = np.where(valid[..., None, None], (decoded - truth) / scale, 0.).astype(np.float64)
    centered = delta - delta.mean(axis=2, keepdims=True)
    denom = valid.sum(axis=1) * truth.shape[2] * truth.shape[3]
    return tuple((err**2).sum(axis=(1, 2, 3)) / denom for err in (delta, centered))


def candidate_packets(waves, books):
    candidates, loss = {}, {}
    for mode, codec in books.items():
        packet = codec.encode(waves)
        decoded = codec.decode(packet)[0]
        loss[mode] = distortion(waves[:, SHORT_PATHS:], decoded, codec.scale)[0]
        candidates[mode] = packet
    return candidates, loss


def select_packets(modes, candidates, loss):
    order = np.stack([loss[m] for m in modes]).argmin(axis=0)
    packets = np.stack([candidates[m] for m in modes])
    return packets[order, np.arange(len(order))]


def receive_packets(packets, books):
    if packets.dtype != np.uint8 or packets.ndim != 2 or packets.shape[1] != PACKET_BYTES:
        raise ValueError("expected 42 bytes per packet")
    header = packets[:, 0] >> 4
    valid_modes = {MODES.index(name): name for name in books}
    if not len(header) or not set(np.unique(header)).issubset(valid_modes):
        raise ValueError("packet names a decoder outside the installed books")
    out = None
    for number in np.unique(header):
        mask = header == number
        decoded = books[valid_modes[number]].decode(packets[mask])[0]
        if out is None:
            out = np.empty((len(packets), *decoded.shape[1:]), dtype=decoded.dtype)
        out[mask] = decoded
    return out
