"""Cross-check MIND absorbance and chromophore sign against the native export."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .mind_mi2d import EXTINCTION, WAVELENGTHS


# The published LABNIRS device study uses the same three nominal wavelengths.
# This is a separate diagnostic formula with fixed coefficients, kept distinct
# from the Prahl transform and MIND vendor-exported response.
LABNIRS_REFERENCE = np.array([[-1.4887, .5970, 1.4847],
                               [1.8545, -.2394, -1.0947]])
LABNIRS_REFERENCE_DOI = "10.3389/fnhum.2017.00571"


def match_absorbance_support(vendor_time, vendor_abs, bids_time, bids_abs, *, atol=2e-6, rtol=2e-6):
    """Identify the exact contiguous vendor samples represented in BIDS."""
    if (
        vendor_abs.ndim != 3 or bids_abs.shape[1:] != vendor_abs.shape[1:]
        or len(vendor_time) != len(vendor_abs) or len(bids_time) != len(bids_abs)
        or not len(bids_time) or len(vendor_time) < len(bids_time) or bids_abs.shape[-1] != len(WAVELENGTHS)
        or not np.isfinite(vendor_time).all() or not np.isfinite(bids_time).all()
        or np.any(np.diff(vendor_time) <= 0) or np.any(np.diff(bids_time) <= 0)
    ):
        raise ValueError("optical wiring comparison requires the native vendor and BIDS sample grids")
    limit = len(vendor_abs) - len(bids_abs) + 1
    rng = np.random.default_rng(34326)
    selected = rng.choice(bids_abs.size // len(bids_abs), size=min(16, bids_abs.size // len(bids_abs)), replace=False)
    native = vendor_abs.reshape(len(vendor_abs), -1)
    standard = bids_abs.reshape(len(bids_abs), -1)
    valid = np.flatnonzero(np.isfinite(standard[0, selected]))
    if len(valid) < min(3, len(selected)):
        raise ValueError("too few finite identity coordinates at BIDS origin")
    labels = selected[valid]
    candidates = np.flatnonzero(np.isclose(native[:limit][:, labels], standard[0, labels], atol=atol, rtol=rtol).all(1))
    accepted = []
    for first in candidates:
        stop = first + len(bids_time)
        clock = vendor_time[first:stop] - vendor_time[first]
        values = vendor_abs[first:stop]
        if (
            np.allclose(clock, bids_time - bids_time[0], rtol=0, atol=.002)
            and np.allclose(values, bids_abs, atol=atol, rtol=rtol, equal_nan=True)
        ):
            accepted.append((int(first), int(stop)))
    if len(accepted) != 1:
        raise ValueError("vendor/BIDS absorbance has no unique identical sample-and-channel alignment")
    start, stop = accepted[0]
    delta_time = (vendor_time[start:stop] - vendor_time[start]) - (bids_time - bids_time[0])
    delta_abs = vendor_abs[start:stop] - bids_abs
    return slice(start, stop), dict(
        vendor_origin_sample_zero_based=start, samples=stop-start,
        max_abs_elapsed_difference_s=float(np.max(np.abs(delta_time))),
        max_abs_absorbance_error=float(np.nanmax(np.abs(delta_abs))),
    )


def color_agreement(absorbance, vendor_hb):
    """Centered shape and positive scale comparisons on common finite samples."""
    if absorbance.shape[:-1] != vendor_hb.shape[:-1] or absorbance.shape[-1] != 3 or vendor_hb.shape[-1] != 2:
        raise ValueError("expected matched native absorbance wavelengths and vendor colors")
    pair = (0, 2)
    transforms = {
        "prahl_three_wavelength": np.linalg.pinv(EXTINCTION),
        "labnirs_published_reference": LABNIRS_REFERENCE,
        "prahl_two_end_wavelength": np.linalg.pinv(EXTINCTION[list(pair)]),
    }
    supported = np.isfinite(absorbance).all(-1) & np.isfinite(vendor_hb).all(-1)
    observations = []
    for model, transform in transforms.items():
        use = absorbance[..., list(pair)] if transform.shape[1] == 2 else absorbance
        prediction = use @ transform.T
        for i in range(vendor_hb.shape[1]):
            keep = supported[:, i]
            if keep.sum() < 3:
                continue
            true, derived = vendor_hb[keep, i], prediction[keep, i]
            true -= true.mean(0)
            derived -= derived.mean(0)
            amplitude = np.sqrt(np.mean(true**2, axis=0))
            proposal = np.sqrt(np.mean(derived**2, axis=0))
            cov = np.mean(true * derived, 0)
            for c, name in enumerate(("HbO", "HbR")):
                if min(amplitude[c], proposal[c]) <= 1e-12:
                    continue
                raw_mse = np.mean((true[:, c] - derived[:, c])**2)
                observations.append(dict(
                    transform=model, pair=i+1, color=name, samples=int(keep.sum()),
                    correlation=float(cov[c] / (amplitude[c] * proposal[c])),
                    index_over_vendor_SD=float(proposal[c] / amplitude[c]),
                    vendor_slope_per_index=float(cov[c] / proposal[c]**2),
                    centered_nmse_native_numbers=float(raw_mse / (amplitude[c]**2)),
                ))
    if not observations:
        raise ValueError("vendor color check has no supported wavelength and color pairs")
    return observations


@dataclass(frozen=True)
class VendorOptical:
    timestamps_s: np.ndarray
    absorbance: np.ndarray
    hemoglobin: np.ndarray
    total_hemoglobin: np.ndarray
    hardware_pair_ids: tuple[tuple[int, int], ...]
    task_code: np.ndarray | None = None


def read_labnirs_export(path):
    """Read the paired fit-only LABNIRS export by its named channels and columns."""
    channels = 51
    block = ("oxyHb", "deoxyHb", "totalHb", "Abs780nm", "Abs805nm", "Abs830nm")
    header_fields = ["Time(sec)", "Task", "Mark", "Count"] + list(block) * channels
    expected = ["ch-" + str(i) for i in range(1, channels + 1) for _ in block]
    marker = None
    with Path(path).open(encoding="utf-8-sig") as handle:
        earlier = []
        for row, line in enumerate(handle):
            if row >= 150:
                break
            cells = [cell.strip() for cell in line.rstrip("\r\n").split("\t")]
            if cells == header_fields:
                marker = row
                break
            earlier.append(cells)
    if marker is None or len(earlier) < 2:
        raise ValueError("LABNIRS export lacks its expected named Hb and absorbance table")
    channel_line = [re.sub(r"\s+", "", item) for item in earlier[-1]]
    if channel_line != ["", "", "", ""] + expected:
        raise ValueError("LABNIRS export channel labels differ from their complete identity order")
    if not any(line[-2:] == ["Data Type", "Hb&abs"] for line in earlier):
        raise ValueError("LABNIRS export does not identify the native Hb and absorbance signals")
    pairs = tuple((int(a), int(b)) for a, b in re.findall(r"\((\d+),(\d+)\)", earlier[-2][0]))
    if len(pairs) != channels or len(set(pairs)) != channels:
        raise ValueError("LABNIRS vendor hardware pair table is absent or ambiguous")
    use = [0, 1, *range(4, len(header_fields))]
    fields = pd.read_csv(path, sep="\t", header=None, skiprows=marker + 1, usecols=use, dtype=np.float64)
    values = fields.to_numpy()
    time = values[:, 0]
    if not np.isfinite(time).all() or len(time) < 3 or np.any(np.diff(time) <= 0):
        raise ValueError("LABNIRS vendor export timestamps lack native monotonic support")
    task = values[:, 1]
    if not np.isfinite(task).all() or not np.equal(task, np.floor(task)).all() or (task < 0).any():
        raise ValueError("LABNIRS export has invalid native task codes")
    wave = values[:, 2:].reshape(len(time), channels, len(block))
    return VendorOptical(time, wave[..., 3:], wave[..., :2], wave[..., 2], pairs, task.astype(np.int64))


@dataclass(frozen=True)
class PublishedHb:
    timestamps_s: np.ndarray
    values: np.ndarray
    pair_ids: tuple[tuple[str, str], ...]
    data_unit_fields: tuple[str | None, ...]
    declared_wavelength_tags_nm: tuple[float, ...]


def read_published_hb(path, expected_pairs, sample_rate_hz):
    """Inspect explicit HHb species and source-detector IDs in the receipted HDF5."""
    import h5py
    from .mind_mi2d import native_optical_clock, _text

    colors = ("HbO", "HbR")
    with h5py.File(path, "r") as file:
        root = file["nirs"]
        data = root["data1"]
        clock = native_optical_clock(data["time"][()], _text(root["metaDataTags"]["TimeUnit"][()]), sample_rate_hz)
        probe = root["probe"]
        src = list(map(_text, probe["sourceLabels"][()]))
        det = list(map(_text, probe["detectorLabels"][()]))
        tags = tuple(np.asarray(probe["wavelengths"][()], dtype=float).tolist())
        shape = data["dataTimeSeries"].shape
        if shape != (len(clock), 2 * len(expected_pairs)) or len(src) != 18 or len(det) != 18:
            raise ValueError("MIND pilot HDF5 does not contain 51 pairs of two explicit Hb species")
        keys = []
        units = []
        for index in range(shape[1]):
            m = data[f"measurementList{index+1}"]
            i, j, kind = [np.asarray(m[name][()]).item() for name in ("sourceIndex", "detectorIndex", "dataType")]
            if i != int(i) or j != int(j) or not 1 <= i <= len(src) or not 1 <= j <= len(det):
                raise ValueError("processed Hb has unverified optical source or detector index")
            color = _text(m["dataTypeLabel"][()])
            if kind != 99999 or color not in colors:
                raise ValueError("MIND pilot HDF5 species labels do not identify processed Hb")
            keys.append((src[int(i)-1], det[int(j)-1], color))
            units.append(_text(m["dataUnit"][()]) if "dataUnit" in m else None)
        expected = [(a, b, c) for a, b in expected_pairs for c in colors]
        if set(keys) != set(expected) or len(set(keys)) != len(keys):
            raise ValueError("processed Hb does not match the complete registered optical pair identities")
        if not isinstance(data.get("dataTimeSeries", getlink=True), h5py.HardLink):
            raise ValueError("processed Hb series must be local to the receipted SNIRF file")
        ds = data["dataTimeSeries"]
        if ds.is_virtual or ds.external:
            raise ValueError("processed Hb series must not resolve external files")
        indices = [keys.index(k) for k in expected]
        values = ds[()][:, indices].reshape(len(clock), len(expected_pairs), 2)
    return PublishedHb(clock, values, expected_pairs, tuple(units[i] for i in indices), tags)


def vendor_clock_agreement(vendor, published):
    """Compare each color only after an independent complete clock/identity match."""
    if (
        vendor.hemoglobin.shape != published.values.shape
        or len(vendor.timestamps_s) != len(published.timestamps_s)
        or np.any(~np.isfinite(vendor.timestamps_s)) or np.any(~np.isfinite(published.timestamps_s))
    ):
        raise ValueError("vendor and released HDF5 do not have the same sample and site shapes")
    residual = vendor.timestamps_s - published.timestamps_s
    if np.max(np.abs(residual)) > .002:
        raise ValueError("vendor and released HDF5 timestamps differ on the independent local clock")
    ref, released = vendor.hemoglobin, published.values
    cast = ref.astype(released.dtype)
    jointly_finite = np.isfinite(ref) & np.isfinite(released)
    if not jointly_finite.any() or np.any(np.isfinite(ref) != np.isfinite(released)):
        raise ValueError("vendor and released HDF5 do not share finite color support")
    delta = np.where(jointly_finite, released - ref, 0)
    pairs = []
    for i in range(ref.shape[1]):
        valid = jointly_finite[:, i].all(1)
        if valid.sum() < 3:
            raise ValueError("insufficient direct vendor identity samples for an optical pair")
        raw, source = ref[valid, i], released[valid, i].astype(float)
        raw_center, source_center = raw - raw.mean(0), source - source.mean(0)
        var = np.mean(raw_center**2, 0)
        var_source = np.mean(source_center**2, 0)
        product = np.mean(source_center * raw_center, 0)
        for c, color in enumerate(("HbO", "HbR")):
            if min(var[c], var_source[c]) <= 0:
                continue
            pairs.append(dict(
                transform="released_hdf5_vs_vendor_txt", pair=i+1, color=color, samples=int(valid.sum()),
                correlation=float(product[c] / np.sqrt(var[c] * var_source[c])),
                index_over_vendor_SD=float(np.sqrt(var_source[c] / var[c])),
                vendor_slope_per_index=float(product[c] / var_source[c]),
                centered_nmse_native_numbers=float(np.mean((source_center[:, c] - raw_center[:, c])**2) / var[c]),
            ))
    slope_raw = np.diff(ref, axis=0)
    slope_released = np.diff(released, axis=0)
    safe = np.isfinite(slope_raw) & np.isfinite(slope_released) & (np.abs(slope_raw) >= 1.e-5)
    if not safe.any():
        raise ValueError("vendor color records lack nonflat sample-to-sample slopes")
    check = dict(
        samples=len(ref), pairs=ref.shape[1], max_abs_clock_difference_s=float(np.max(np.abs(residual))),
        max_abs_native_number_delta=float(np.max(np.abs(delta))),
        exactly_equal_after_serial_float_cast=bool(np.array_equal(cast, released, equal_nan=True)),
        slope_sign_agreement_on_nonzero_vendor_steps=float(np.mean(np.sign(slope_raw[safe]) == np.sign(slope_released[safe]))),
        finite_matched_fraction=float(np.mean(jointly_finite)),
        checked_without_data_driven_time_shift=True,
    )
    return check, pairs
