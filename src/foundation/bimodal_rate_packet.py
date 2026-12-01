"""Fixed 64-byte packets for offline four-site EEG attributes and Hb waveforms."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from src.foundation.hb_trajectory_codec import fit_book, nearest


MODES = ("adaptive", "static_precise", "static_padded", "shared_precise")
PACKET_BYTES = 64
COMBINATIONS = np.asarray(list(combinations(range(10), 4)))
COMBINATION_INDEX = np.full(1024, -1, dtype=np.int16)
COMBINATION_INDEX[(1 << COMBINATIONS).sum(axis=-1)] = np.arange(len(COMBINATIONS))
EEG_FIELDS = [4] * 60
HB_FIELDS = [6, 2, 2, 2] * 20


def assemble(fields, widths):
    values = np.column_stack(fields).astype(np.int64, copy=False)
    if (values.shape[1] != len(widths) or np.any(values < 0)
            or np.any(values >= (1 << np.asarray(widths)))):
        raise ValueError("field cannot be represented in the declared bit width")
    bits = np.concatenate(
        [(v[:, None] >> np.arange(w - 1, -1, -1)) & 1 for v, w in zip(values.T, widths, strict=True)], axis=1,
    )
    if bits.shape[1] != 8 * PACKET_BYTES:
        raise ValueError("packet size differs from the 64-byte budget")
    return np.packbits(bits.astype(np.uint8), axis=1, bitorder="big")


def disassemble(packets, widths):
    if packets.ndim != 2 or packets.shape[1] != PACKET_BYTES or packets.dtype != np.uint8:
        raise ValueError("expected an array of 64-byte packets")
    if sum(widths) != 8 * PACKET_BYTES:
        raise ValueError("field layout must consume 64 bytes")
    bits = np.unpackbits(packets, axis=1, bitorder="big")
    return np.stack([b @ (1 << np.arange(w - 1, -1, -1)) for b, w in zip(
        np.split(bits, np.cumsum(widths)[:-1], axis=1), widths, strict=True,
    )], axis=1)


def layout(mode):
    if mode == "adaptive":
        tail = [8, 5, 5, 5, 5]
    elif mode == "static_padded":
        tail = [5, 5, 5, 5, 8]
    elif mode in ("static_precise", "shared_precise"):
        tail = [7, 7, 7, 7]
    else:
        raise ValueError("unknown packet mode")
    return [2, 2, *EEG_FIELDS, *HB_FIELDS, *tail]


def encode_packet(mode, profile, eeg_ids, hb_ids, locations, indices):
    n = len(eeg_ids)
    if (profile not in (0, 1) or eeg_ids.shape != (n, 60) or hb_ids.shape != (n, 80)
            or locations.shape != (n, 4) or indices.shape != (n, 4)):
        raise ValueError("packet profile or field shape")
    fields = [np.full(n, MODES.index(mode)), np.full(n, profile), eeg_ids, hb_ids]
    if mode == "adaptive":
        if (locations < 0).any() or (locations > 9).any() or (np.diff(locations, axis=1) <= 0).any():
            raise ValueError("adaptive locations must be four sorted distinct options")
        selector = COMBINATION_INDEX[(1 << locations).sum(axis=1)]
        fields += [selector, indices]
    elif mode == "static_padded":
        fields += [indices, np.zeros(n, dtype=int)]
    else:
        fields += [indices]
    return assemble(fields, layout(mode))


def inspect_packet(packets, profile):
    if packets.ndim != 2 or packets.shape[1] != PACKET_BYTES or packets.dtype != np.uint8 or not len(packets):
        raise ValueError("empty or invalid 64-byte packet array")
    id_ = packets[0, 0] >> 6
    mode = MODES[id_]
    fields = disassemble(packets, layout(mode))
    if (fields[:, 0] != id_).any() or (fields[:, 1] != profile).any():
        raise ValueError("mixed codec modes or incorrect preregistered profile")
    tail = fields[:, 142:]
    if mode == "adaptive":
        if np.any(tail[:, 0] >= len(COMBINATIONS)):
            raise ValueError("unknown adaptive allocation header")
        loc, indices = COMBINATIONS[tail[:, 0]], tail[:, 1:]
    elif mode == "static_padded":
        if np.any(tail[:, -1]):
            raise ValueError("underfilled fixed-width packets require zero padding")
        loc, indices = None, tail[:, :-1]
    else:
        loc, indices = None, tail
    return mode, fields[:, 2:62], fields[:, 62:142], loc, indices


def eeg_blocks(data):
    return data.reshape(-1, 4, 5, 3, 8).transpose(0, 2, 1, 3, 4).reshape(-1, 5, 96)


def hb_blocks(data):
    return data.reshape(-1, 4, 5, 60, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 5, 480)


def unpack_eeg(data):
    return data.reshape(-1, 5, 4, 3, 8).transpose(0, 2, 1, 3, 4).reshape(-1, 4, 15, 8)


def unpack_hb(data):
    return data.reshape(-1, 5, 4, 60, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 60, 2)


def nearest_delta(residual, dictionary):
    z = residual.reshape(-1, residual.shape[-1])
    ids = nearest(z, dictionary).reshape(residual.shape[:-1])
    vector = dictionary[ids]
    gain = (2 * residual * vector - np.square(vector)).mean(axis=-1)
    return ids, gain


def select_top(gain, count):
    return np.sort(np.argsort(-gain, kind="stable", axis=-1)[..., :count], axis=-1)


@dataclass(frozen=True)
class RateBooks:
    hb: object
    eeg_center: np.ndarray
    eeg_scale: np.ndarray
    eeg: np.ndarray
    eeg_detail: dict
    hb_detail: dict
    shared_detail: np.ndarray

    def base(self, eeg, hb):
        eeg_norm = (eeg - self.eeg_center) / self.eeg_scale
        eeg_ids = nearest(eeg_norm.reshape(-1, 8), self.eeg).reshape(len(eeg), 60)
        hb_ids = self.hb.encode(hb).reshape(len(eeg), 80)
        observed = eeg_blocks(eeg_norm), hb_blocks((hb - self.hb.location) / self.hb.scale)
        base = self.decode_base(eeg_ids, hb_ids)
        return eeg_ids, hb_ids, base, tuple(a - b for a, b in zip(observed, base, strict=True))

    def decode_base(self, eeg_ids, hb_ids):
        eeg = eeg_blocks(self.eeg[eeg_ids])
        hb = hb_blocks((self.hb.decode(hb_ids.reshape(-1, 4))["full"] - self.hb.location) / self.hb.scale)
        return eeg, hb

    def physical(self, eeg, hb):
        return (unpack_eeg(eeg) * self.eeg_scale + self.eeg_center,
                unpack_hb(hb) * self.hb.scale + self.hb.location)

    def choices(self, residuals, mode):
        e, h = residuals
        if mode == "shared_precise":
            return nearest_delta(np.concatenate((e / np.sqrt(96), h / np.sqrt(480)), axis=-1).astype(np.float32),
                                 self.shared_detail)
        width = 7 if mode == "static_precise" else 5
        a, ga = nearest_delta(e, self.eeg_detail[width])
        b, gb = nearest_delta(h, self.hb_detail[width])
        return np.concatenate((a, b), axis=1), np.concatenate((ga, gb), axis=1)

    def packet(self, mode, profile, eeg, hb, fixed=None):
        ids_eeg, ids_hb, _, residuals = self.base(eeg, hb)
        indices, gains = self.choices(residuals, mode)
        loc = select_top(gains, 4) if mode == "adaptive" else np.broadcast_to(fixed, (len(eeg), 4))
        return encode_packet(mode, profile, ids_eeg, ids_hb, loc, np.take_along_axis(indices, loc, axis=1))

    def restore(self, packets, profile, static):
        mode, eeg_ids, hb_ids, loc, indices = inspect_packet(packets, profile)
        n = len(indices)
        e, h = self.decode_base(eeg_ids, hb_ids)
        if loc is None:
            loc = np.broadcast_to(static[mode], (n, 4))
        row = np.broadcast_to(np.arange(n)[:, None], loc.shape)
        if mode == "shared_precise":
            code = self.shared_detail[indices]
            e[row, loc] += code[..., :96] * np.sqrt(96)
            h[row, loc] += code[..., 96:] * np.sqrt(480)
        else:
            width = 7 if mode == "static_precise" else 5
            eeg_mask = loc < 5
            e[row[eeg_mask], loc[eeg_mask]] += self.eeg_detail[width][indices[eeg_mask]]
            h[row[~eeg_mask], loc[~eeg_mask] - 5] += self.hb_detail[width][indices[~eeg_mask]]
        return self.physical(e, h), loc


def fit_rate_books(eeg, hb, existing_hb, weights, seed, iterations):
    # Modality scales use fitting events only. Equal person weights apply to
    # EEG descriptors and the shared, modality-specific residual books.
    w = np.repeat(weights, 60)
    flat = eeg.reshape(-1, 8)
    center = np.average(flat, axis=0, weights=w).astype(np.float32)
    sd = np.sqrt(np.average(np.square(flat - center), axis=0, weights=w)).astype(np.float32)
    if (sd <= 0).any() or not np.isfinite(sd).all():
        raise ValueError("EEG feature scales must be finite and positive")
    first, _ = fit_book((flat - center) / sd, w, 16, seed, iterations)
    coarse = RateBooks(existing_hb, center, sd, first, {}, {}, np.empty((0, 0)))
    e, h = coarse.base(eeg, hb)[-1]
    details = [e, h, np.concatenate((e / np.sqrt(96), h / np.sqrt(480)), axis=-1).astype(np.float32)]
    fitted = []
    for j, values in enumerate(details):
        by_width = {}
        for k in ((7,) if j == 2 else (5, 7)):
            residual = values.reshape(-1, values.shape[-1])
            learned, _ = fit_book(residual, weights.repeat(5), (1 << k) - 1,
                                  seed + 11 * j + k, iterations)
            by_width[k] = np.vstack((np.zeros_like(learned[:1]), learned))
        fitted.append(by_width)
    return RateBooks(existing_hb, center, sd, first, fitted[0], fitted[1], fitted[2][7])
