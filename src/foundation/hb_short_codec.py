"""Encode short and long optical trajectories with equal fixed-width packets."""

from dataclasses import dataclass

import numpy as np

from .hb_budget_codec import BudgetHBCodec, temporal_basis
from .hb_trajectory_codec import COLORS, SAMPLES


MODES = ("independent", "temporal_template", "same_source", "wrong_source", "global_short")
SHORT_PATHS = 8
LONG_PATHS = 17
PACKET_BYTES = 38
FIELD_WIDTHS = np.array([6, 2, 2, 2])
FIELD_SHIFTS = np.array([6, 4, 2, 0])
BASIS = temporal_basis(SAMPLES, 3) * np.sqrt(SAMPLES)


def pack(mode, short_codes, long_codes):
    """Store the mode, followed by one 12-bit word per preregistered path."""
    short_codes = np.asarray(short_codes)
    long_codes = np.asarray(long_codes)
    if (mode not in MODES or short_codes.ndim != 3 or short_codes.shape[1:] != (SHORT_PATHS, 4)
            or len(short_codes) == 0
            or long_codes.shape != (len(short_codes), LONG_PATHS, 4)
            or short_codes.dtype.kind not in "ui" or long_codes.dtype.kind not in "ui"):
        raise ValueError("invalid short/long code packet fields")
    codes = np.concatenate((short_codes, long_codes), axis=1)
    if np.any(codes < 0) or np.any(codes >= (1 << FIELD_WIDTHS)):
        raise ValueError("code does not fit its fixed-width field")
    words = (codes.astype(np.uint16) << FIELD_SHIFTS).sum(axis=-1)
    header = np.full(len(words), MODES.index(mode), dtype=np.uint8)
    bits = np.concatenate(((header[:, None] >> np.arange(3, -1, -1)) & 1,
                           ((words[..., None] >> np.arange(11, -1, -1)) & 1).reshape(len(words), -1)), axis=1)
    return np.packbits(bits.astype(np.uint8), axis=1, bitorder="big")


def unpack(packets):
    """Recover the mode, short codewords and long codewords from bytes alone."""
    if packets.dtype != np.uint8 or packets.ndim != 2 or packets.shape[1] != PACKET_BYTES or len(packets) == 0:
        raise ValueError("invalid 38-byte optical packet")
    bits = np.unpackbits(packets, axis=1, bitorder="big")
    mode_ids = bits[:, :4] @ (1 << np.arange(3, -1, -1))
    if mode_ids[0] >= len(MODES) or np.any(mode_ids != mode_ids[0]):
        raise ValueError("unknown or mixed optical packet modes")
    words = bits[:, 4:].reshape(len(packets), SHORT_PATHS + LONG_PATHS, 12) @ (1 << np.arange(11, -1, -1))
    codes = ((words[..., None] >> FIELD_SHIFTS) & ((1 << FIELD_WIDTHS) - 1)).astype(np.uint8)
    return MODES[mode_ids[0]], codes[:, :SHORT_PATHS], codes[:, SHORT_PATHS:]


def moments(values, weights):
    location = np.average(values.mean((1, 2), dtype=np.float64), axis=0, weights=weights)
    variance = np.average(np.square(values - location).mean((1, 2), dtype=np.float64), axis=0, weights=weights)
    if np.any(variance <= 0) or not np.isfinite(variance).all():
        raise ValueError("both color scales must be finite and positive")
    return location.astype(np.float32), np.sqrt(variance).astype(np.float32)


def fit_trajectory(values, weights, location, scale, seed, iterations):
    flat = values.reshape(-1, SAMPLES, COLORS)
    return BudgetHBCodec.fit(flat, weights.repeat(values.shape[1]), location, scale, seed, iterations)


def encode_trajectory(values, codec):
    return codec.encode(values.reshape(-1, SAMPLES, COLORS)).reshape(len(values), values.shape[1], 4)


def decode_trajectory(ids, codec):
    decoded = codec.decode(ids.reshape(-1, 4))["full"]
    return decoded.reshape(len(ids), ids.shape[1], SAMPLES, COLORS)


def predictors(decoded_short, short_map, mode):
    n = len(decoded_short)
    if mode == "temporal_template":
        return np.broadcast_to(BASIS[None, None, :, None], (n, LONG_PATHS, SAMPLES, COLORS, 3))
    if mode == "global_short":
        source = np.broadcast_to(decoded_short.mean(1, keepdims=True), (n, LONG_PATHS, SAMPLES, COLORS))
    else:
        if mode == "wrong_source":
            short_map = (short_map + SHORT_PATHS // 2) % SHORT_PATHS
        source = decoded_short[:, short_map]
    delta = np.diff(source, axis=2, prepend=source[:, :, :1])
    return np.stack((source, source[..., ::-1], delta), axis=-1)


def fit_map(decoded_short, long_z, weights, short_map, mode, ridge):
    """Fit a separate three-term prediction for each target path and color."""
    if mode == "independent":
        return np.zeros((LONG_PATHS, COLORS, 3), dtype=np.float32)
    design = predictors(decoded_short, short_map, mode)
    gram = np.einsum("nlscf,nlscg,n->lcfg", design, design, weights, optimize=True)
    rhs = np.einsum("nlscf,nlsc,n->lcf", design, long_z, weights, optimize=True)
    strength = ridge * np.maximum(1e-12, np.trace(gram, axis1=-2, axis2=-1) / gram.shape[-1])
    adjusted = gram + strength[..., None, None] * np.eye(3)
    return np.linalg.solve(adjusted, rhs[..., None])[..., 0].astype(np.float32)


def short_prediction(decoded_short, coefficients, short_map, mode, intervention):
    if mode == "independent" or intervention == "zero":
        return np.zeros((len(decoded_short), LONG_PATHS, SAMPLES, COLORS), dtype=np.float32)
    if intervention == "wrong":
        if mode != "same_source":
            raise ValueError("wrong-source switch is defined for the same-source receiver")
        mode = "wrong_source"
    return np.einsum("nlscf,lcf->nlsc", predictors(decoded_short, short_map, mode), coefficients, optimize=True)


@dataclass(frozen=True)
class ShortCodec:
    mode: str
    short: BudgetHBCodec
    residual: BudgetHBCodec
    location: np.ndarray
    scale: np.ndarray
    short_map: np.ndarray
    coefficients: np.ndarray

    def encode(self, short_values, long_values):
        short_ids = encode_trajectory(short_values, self.short)
        received_short = (decode_trajectory(short_ids, self.short) - self.short.location) / self.short.scale
        expected = short_prediction(received_short, self.coefficients, self.short_map, self.mode, None)
        residual_ids = encode_trajectory((long_values - self.location) / self.scale - expected, self.residual)
        return pack(self.mode, short_ids, residual_ids)

    def decode(self, packets, *, intervention=None):
        mode, short_ids, residual_ids = unpack(packets)
        if mode != self.mode or intervention not in (None, "zero", "wrong"):
            raise ValueError("inconsistent receiver mode or unknown intervention")
        short = decode_trajectory(short_ids, self.short)
        short_z = (short - self.short.location) / self.short.scale
        expected = short_prediction(short_z, self.coefficients, self.short_map, mode, intervention)
        residual = decode_trajectory(residual_ids, self.residual)
        return (expected + residual) * self.scale + self.location, short, expected * self.scale, residual * self.scale
