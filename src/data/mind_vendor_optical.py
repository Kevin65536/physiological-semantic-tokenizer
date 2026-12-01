"""Read the original LABNIRS signed absorbance and its native task pulses."""

import numpy as np

from .mind_mi2d import DIRECTIONS, absorbance_hb_indices, native_optical_clock
from .mind_optical_audit import read_labnirs_export


def read_mind_vendor_optical(path, plan, bids_events):
    """Match numbered columns and native optical events before the fixed demixing."""
    source = read_labnirs_export(path)
    _, geometry_pairs, _, available, metadata = plan
    time = native_optical_clock(source.timestamps_s, "s", metadata["sampling_rate_hz"])
    order = np.asarray(metadata["channel_numbers"]) - 1
    hardware_pairs = tuple((f"S{source.hardware_pair_ids[i][0]}", f"D{source.hardware_pair_ids[i][1]}") for i in order)
    pair_valid = np.array([native == cap for native, cap in zip(hardware_pairs, geometry_pairs, strict=True)])
    absorbance = source.absorbance[:, order]
    raw_valid = np.broadcast_to(available, absorbance.shape) & np.isfinite(absorbance)

    codes = (3, *DIRECTIONS)
    native_rows = np.flatnonzero(np.isin(source.task_code, codes))
    annotations = bids_events[bids_events.value.isin(codes)].reset_index(drop=True)
    if not len(native_rows) or not np.array_equal(source.task_code[native_rows], annotations.value):
        raise ValueError("MIND LABNIRS native Task columns and released BIDS direction vocabulary disagree")
    events = annotations.assign(onset=time[native_rows])
    discrepancy = events.onset.to_numpy() - annotations.onset.to_numpy()

    # A time point is transformed without consulting any other time point.
    hb, valid, transform = absorbance_hb_indices(absorbance, raw_valid)
    ranges = np.max(hb, axis=0, where=valid, initial=-np.inf) - np.min(hb, axis=0, where=valid, initial=np.inf)
    has_observation = valid.any(axis=(0, 2))
    flat = has_observation & (ranges == 0).all(axis=1)
    measurement = dict(
        metadata, **transform, native_optical_file="LABNIRS signed absorbance TXT",
        optical_event_basis="native TXT Task code at sample time (BIDS directions and nominal durations)",
        vendor_vs_bids_marker_max_abs_s=float(np.max(np.abs(discrepancy))),
        known_absorption_dependency="one native sample per projected sample", publisher_signal_history="unverified",
        geometry_match_count=int(pair_valid.sum()),
        geometry_conflict_channel_numbers=(order[~pair_valid] + 1).tolist(),
        exact_flat_two_color_channel_numbers=(order[flat] + 1).tolist(),
        whole_record_flat_is_reporting_only=True,
        no_per_wave_absolute_unit_claim=True,
    )
    return time, absorbance, hb, valid, events, hardware_pairs, pair_valid, measurement
