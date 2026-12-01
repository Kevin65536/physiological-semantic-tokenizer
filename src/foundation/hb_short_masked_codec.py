"""DLR optical payload with a 25-path support bitmap and decoder-side short prediction."""
from dataclasses import dataclass

import numpy as np

from . import hb_short_codec as base
from .hb_budget_codec import BudgetHBCodec

PACKET_BYTES = 42
PATHS = base.SHORT_PATHS + base.LONG_PATHS


def path_mask(values):
    finite = np.isfinite(values)
    supported = finite.all(axis=(-2, -1))
    if np.any(finite.any(axis=(-2, -1)) != supported):
        raise ValueError("a path must be entirely observed or entirely missing")
    return supported


def encode_paths(values, book, valid):
    ids = np.zeros((*valid.shape, 4), dtype=np.uint8)
    if valid.any():
        ids[valid] = book.encode(values[valid])
    return ids


def design(short_z, short_valid, short_map, mode):
    # Missing references carry zero standardized contribution, known from the bitmap.
    present = np.where(short_valid[..., None, None], short_z, 0.)
    if mode == "global_short":
        present = present * (base.SHORT_PATHS / np.maximum(1, short_valid.sum(1)))[:, None, None, None]
    return base.predictors(present, short_map, mode)


def prediction(short_z, valid, short_map, mode, coefficients):
    if mode == "independent":
        return np.zeros((len(valid), base.LONG_PATHS, 60, 2), dtype=np.float32)
    return np.einsum("nlscf,lcf->nlsc", design(short_z, valid, short_map, mode), coefficients,
                     optimize=True).astype(np.float32)


def fit_coefficients(short_z, short_valid, long_z, long_valid, weights, mapping, mode, ridge):
    coefficients = np.zeros((base.LONG_PATHS, 2, 3), dtype=np.float32)
    if mode == "independent":
        return coefficients
    x = design(short_z, short_valid, mapping, mode)
    for j in range(base.LONG_PATHS):
        good = long_valid[:, j]
        if not good.any():
            continue
        xs, ys, w = x[good, j], long_z[good, j], weights[good, j]
        gram = np.einsum("nscf,nscg,n->cfg", xs, xs, w, optimize=True)
        rhs = np.einsum("nscf,nsc,n->cf", xs, ys, w, optimize=True)
        penalty = ridge * np.maximum(1e-12, gram.trace(axis1=1, axis2=2) / 3)
        coefficients[j] = np.linalg.solve(gram + penalty[:, None, None] * np.eye(3), rhs[..., None])[..., 0]
    return coefficients


def split_packet(packets):
    if packets.dtype != np.uint8 or packets.ndim != 2 or packets.shape[1] != PACKET_BYTES:
        raise ValueError("expected 42 bytes per event")
    mode, shorts, longs = base.unpack(packets[:, :base.PACKET_BYTES])
    bits = np.unpackbits(packets[:, base.PACKET_BYTES:], axis=1, bitorder="big")
    if bits[:, PATHS:].any():
        raise ValueError("nonzero mask padding")
    flags = bits[:, :PATHS].astype(bool)
    if shorts[~flags[:, :base.SHORT_PATHS]].any() or longs[~flags[:, base.SHORT_PATHS:]].any():
        raise ValueError("absent paths require canonical zero code fields")
    return mode, shorts, longs, flags


@dataclass(frozen=True)
class MaskedShortCodec:
    mode: str
    short: BudgetHBCodec
    residual: BudgetHBCodec
    location: np.ndarray
    scale: np.ndarray
    short_map: np.ndarray
    coefficients: np.ndarray

    def encode(self, waves):
        flags = path_mask(waves)
        short, long = waves[:, :base.SHORT_PATHS], waves[:, base.SHORT_PATHS:]
        short_valid, long_valid = flags[:, :base.SHORT_PATHS], flags[:, base.SHORT_PATHS:]
        short_ids = encode_paths(short, self.short, short_valid)
        decoded = base.decode_trajectory(short_ids, self.short)
        z = (decoded - self.short.location) / self.short.scale
        term = prediction(z, short_valid, self.short_map, self.mode, self.coefficients)
        long_ids = encode_paths((long - self.location) / self.scale - term, self.residual, long_valid)
        return np.column_stack((base.pack(self.mode, short_ids, long_ids),
                                np.packbits(flags, axis=1, bitorder="big")))

    def decode(self, packets, intervention=None):
        mode, short_ids, residual_ids, flags = split_packet(packets)
        if mode != self.mode or intervention not in (None, "zero", "wrong"):
            raise ValueError("unexpected decoder mode")
        if intervention and mode != "same_source":
            raise ValueError("intervention requires same-source fitted coefficients")
        short = base.decode_trajectory(short_ids, self.short)
        z = (short - self.short.location) / self.short.scale
        mode = {"zero": "independent", "wrong": "wrong_source"}.get(intervention, mode)
        term = prediction(z, flags[:, :base.SHORT_PATHS], self.short_map, mode, self.coefficients)
        residual = base.decode_trajectory(residual_ids, self.residual)
        full = (term + residual) * self.scale + self.location
        full[~flags[:, base.SHORT_PATHS:]] = np.nan
        short[~flags[:, :base.SHORT_PATHS]] = np.nan
        return full, short, term * self.scale, flags
