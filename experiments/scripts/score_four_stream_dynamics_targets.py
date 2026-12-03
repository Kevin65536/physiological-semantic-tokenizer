"""Export and probe fold-held measured and hard-decoded short-time dynamics."""

import argparse
from functools import lru_cache
from hashlib import sha256
import inspect
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import torch
import yaml

from run_dual_component_tokenizer import owner_lock
import train_four_stream_decision as decision
from four_stream_shared_independent_panel import hb_state_hash
from four_stream_dynamics_panel import load_panel
from src.utils.io import file_sha256, save_npz_atomic


FIXED = decision.ordered.fixed
JOINT = decision.a5.joint
RUN = decision.RUN.with_name("20261202_v5")
CONFIG = JOINT.CONFIG.with_name("four_stream_dynamics_v1.yaml")
TARGETS = RUN / "dynamics_targets" / "ma_wg"
TASKS = tuple(decision.shared.TASKS)
FEATURES = ("eeg_alpha", "hbo_slope", "hbr_slope")
TARGET_FIELDS = ("measured", "decoded_native", "decoded_code")
SHAPE = (4, 15, len(FEATURES))
PENALTY = 0.01
# Preserve the existing 8–13 Hz energy definition and floor.
ALPHA = yaml.safe_load(JOINT.CONFIG.read_text())["attribute"]
DESCRIPTIONS = {
    "eeg_alpha": "Two-second Hann band energy in 8–13 Hz, log dB, centered across 15 slots within each site/window.",
    "hbo_slope": "Least-squares slope of the 20 retained HbO samples within each 2 s slot, per second.",
    "hbr_slope": "Least-squares slope of the 20 retained HbR samples within each 2 s slot, per second.",
}


def centered_alpha(eeg, scale):
    if eeg.shape[1:] != (4, 15, 400) or scale.shape != eeg.shape[:2]:
        raise ValueError("expected four native EEG sites with fifteen 200 Hz patches")
    return JOINT.center_slots(JOINT.alpha_db(eeg, scale, ALPHA)).unsqueeze(-1)


def hb_slopes(hb, scale):
    if hb.shape[1:] != (4, 15, 40) or scale.shape != hb.shape[:2]:
        raise ValueError("expected four native Hb sites with fifteen paired 10 Hz patches")
    time_centered = (torch.arange(20, dtype=hb.dtype, device=hb.device) - 9.5) / 10.
    colors = hb.reshape(*hb.shape[:-1], 20, 2)
    colors = colors - colors.mean(dim=-2, keepdim=True)
    slopes = torch.einsum("...tc,t->...c", colors, time_centered) / time_centered.square().sum()
    return slopes * scale[:, :, None, None]


def describe(eeg, hb, scale):
    if scale.shape != (len(eeg), 2, 4) or len(eeg) != len(hb):
        raise ValueError("expected paired scale for all EEG/Hb native sites")
    return torch.cat((centered_alpha(eeg, scale[:, 0]), hb_slopes(hb, scale[:, 1])), dim=-1)


def _decoder(parent, panel, device):
    path = JOINT.CONFIG if parent == "original" else JOINT.INDEPENDENT_CONFIG
    spec, historical = JOINT.contract(path)
    model, lineage, _ = JOINT.load_parent(spec)
    receipt = panel[-1]
    checkpoint = historical / receipt["intervention"] / "weights.pt"
    if (receipt.get("parent", receipt["reader_initialization_panel"]) != lineage
            or receipt["tokenizer_sha256"] != file_sha256(checkpoint)):
        raise ValueError("decoder lineage differs from the retained reader inputs")
    JOINT.apply_state(model, torch.load(checkpoint, map_location="cpu", weights_only=True))
    eeg_books, hb_books = FIXED.load_books(model.nets)
    dictionaries = {key: decision.a5.digest(book.numpy()) for key, book in
                    zip(decision.a5.STREAMS, eeg_books + hb_books, strict=True)}
    if dictionaries != receipt["dictionaries"] or hb_state_hash(model) != receipt["Hb_model_state_sha256"]:
        raise ValueError("decoder state differs from the corrected reader dictionaries or Hb state")
    return model.nets.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def _collect(ids, observed, scale, nets, device, batch):
    features = {key: [] for key in TARGET_FIELDS}
    for start in range(0, len(ids), batch):
        window = slice(start, start + batch)
        factor = torch.from_numpy(scale[window]).to(device)
        waves = [torch.from_numpy(wave[window]).to(device) for wave in observed]
        features["measured"].append(describe(*waves, factor).cpu().numpy())
        samples = []
        for modality, net in enumerate(nets):
            offset = 2 * modality
            words = torch.from_numpy(ids[window, offset:offset + 2].astype(np.int64)).to(device)
            signals = net.decode_ids({
                key: words[:, j].flatten(0, 1) for j, key in enumerate(JOINT.BRANCHES)
            })
            torch.testing.assert_close(signals["sum"], signals["S"] + signals["O"], rtol=0, atol=0)
            samples.append(signals["sum"].reshape_as(waves[modality]))
        native = describe(*samples, factor)
        code = describe(*samples, torch.ones_like(factor))
        torch.testing.assert_close(native[..., 0], code[..., 0], rtol=0, atol=2e-5)
        features["decoded_native"].append(native.cpu().numpy())
        features["decoded_code"].append(code.cpu().numpy())
    arrays = {field: np.concatenate(chunks).astype(np.float32) for field, chunks in features.items()}
    _check_arrays(arrays, len(ids))
    return arrays


def _check_arrays(arrays, count):
    for key in TARGET_FIELDS:
        value = arrays[key]
        if value.shape != (count, *SHAPE) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"invalid fixed-site dynamics values for {key}")


def _implementation_hash():
    sources = (export, _decoder, _collect, describe, centered_alpha, JOINT.alpha_db, JOINT.center_slots, hb_slopes)
    text = repr((ALPHA, DESCRIPTIONS, FEATURES)) + "\n".join(map(inspect.getsource, sources))
    return sha256(text.encode()).hexdigest()


def _restore_sidecar(archive, expected_hash, payload):
    with TemporaryDirectory(prefix="restore-", dir=archive.parent) as directory:
        candidate = Path(directory) / archive.name
        save_npz_atomic(candidate, **payload)
        if file_sha256(candidate) != expected_hash:
            raise ValueError("recomputed targets differ from the retained byte fingerprint")
        candidate.replace(archive)


def export(parent, split, *, device, batch, pilot=False, output=TARGETS, selection=None, restore_sidecar=False):
    if split not in FIXED.SPLITS or (pilot and split != "train") or batch < 1:
        raise ValueError("expected positive batch size and retained public training or development split")
    if split == "validation" and (selection is None or not selection.is_file()):
        raise ValueError("record the frozen training-person decision before reading public development waveforms")
    spec = yaml.safe_load(CONFIG.read_text())
    if (spec["scope"] != FIXED.CFG["scope"] or decision.ROOT / spec["output"] != RUN
            or tuple(spec["tasks"]) != tuple(decision.shared.TASKS)):
        raise ValueError("unexpected dynamics configuration scope")
    started = time.monotonic()
    device = torch.device(device)
    panel = load_panel(parent)
    ledger, words, _, _, identity = panel
    split_rows = np.flatnonzero(ledger.split.eq(split))
    tasks = ledger.task.iloc[split_rows].to_numpy()
    positions = np.flatnonzero(np.isin(tasks, TASKS))
    if pilot:
        positions = np.sort(np.concatenate([np.flatnonzero(tasks == task)[:16] for task in TASKS]))
    rows = split_rows[positions]
    recorded_panel = FIXED.PANEL_DIR / "panel.json"
    record = decision.a5.read(recorded_panel)
    if (record["status"] != "completed" or record["identity"] != FIXED.panel_identity()
            or record["identity"] != identity["reader_initialization_panel"]):
        raise ValueError("retained measured waveform coordinates differ from D1 reader inputs")
    source = FIXED.PANEL_DIR / f"{split}.npz"
    folder = output / parent / (f"{split}_pilot" if pilot else split)
    signature = {
        "schema": "four_stream_dynamics_targets_v1",
        "source": str(source.relative_to(decision.ROOT)),
        "source_sha256": file_sha256(source),
        "source_receipt_sha256": file_sha256(recorded_panel),
        "export_implementation_sha256": _implementation_hash(),
        "selection_sha256": file_sha256(selection) if selection else None,
        "tokenizer": identity,
        "hard_ids_sha256": decision.a5.digest(words[rows]),
        "events_sha256": decision.a5.digest(ledger.id.iloc[rows].to_numpy(dtype=str)),
        "split": split, "tasks": list(TASKS), "pilot": pilot,
    }
    with owner_lock(folder):
        summary = folder / "summary.json"
        archive = folder / "targets.npz"
        previous = decision.a5.read(summary) if summary.is_file() else None
        if previous is not None:
            # The producing code digest remains provenance in the immutable receipt.
            expected = previous["identity"]
            check = dict(signature, export_implementation_sha256=expected["export_implementation_sha256"])
            if previous["status"] != "completed" or expected != check:
                raise ValueError("completed dynamics export data or tokenizer identity changed")
            if archive.is_file():
                if previous["targets_sha256"] != file_sha256(archive):
                    raise ValueError("completed dynamics target bytes changed")
                return previous
            if not restore_sidecar or batch != previous["batch_size"]:
                raise ValueError("restore the missing target sidecar with --restore-sidecar and the original batch size")
        elif restore_sidecar:
            raise ValueError("a completed target receipt is required for exact sidecar restoration")
        with np.load(source, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["events"], ledger.id.iloc[split_rows])
            scale = saved["scale"][positions]
            waves = [saved[key][positions] for key in FIXED.MODS]
        expected = [(len(rows), 4, 15, width) for width in FIXED.CFG["shape"]["samples"]]
        if ([wave.shape for wave in waves] != expected or scale.shape != (len(rows), 2, 4)
                or not all(np.isfinite(value).all() for value in [*waves, scale]) or (scale <= 0).any()):
            raise ValueError("invalid native measured four-site waveforms or scales")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        nets = _decoder(parent, panel, device)
        arrays = _collect(words[rows], waves, scale, nets, device, batch)
        payload = dict(events=ledger.id.iloc[rows].to_numpy(dtype=str), **arrays)
        if previous is not None:
            _restore_sidecar(archive, previous["targets_sha256"], payload)
            return previous
        save_npz_atomic(archive, **payload)
        receipt = {
            "status": "completed", "identity": signature, "targets_sha256": file_sha256(archive),
            "features": DESCRIPTIONS, "shape": [len(rows), *SHAPE],
            "native_units": {
                "mental_arithmetic": ["dB", "relative Hb/s", "relative Hb/s"],
                "wg": ["dB", "µM/s", "µM/s"],
            },
            "coordinates": {
                "window": "[-5,+25) s relative to the admitted native event anchor.",
                "measured": "Existing measured fixed panel in native scale. Hb slope is invariant to the constant prefix subtraction.",
                "decoded_native": "Sum of each pair decoded from exact hard IDs, scaled by the retained measurement reference.",
                "decoded_code": "Same exact hard IDs, decoded in tokenizer units. Centered EEG dB verified against the native result.",
            },
            "complete_support": True,
            "events_by_task": ledger.task.iloc[rows].value_counts().sort_index().to_dict(),
            "batch_size": batch,
            "device": torch.cuda.get_device_properties(device).name if device.type == "cuda" else str(device),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "affinity_count": len(os.sched_getaffinity(0)), "threads": torch.get_num_threads(),
            "invocation": os.environ.get("INVOCATION_ID"),
            "seconds": time.monotonic() - started,
        }
        decision.full.json_atomic(summary, receipt)
        return receipt


@lru_cache(maxsize=8)
def _read_targets(folder, events_hash, ids_hash):
    receipt = decision.a5.read(folder / "summary.json")
    archive = folder / "targets.npz"
    identity = receipt["identity"]
    if (receipt["status"] != "completed" or not receipt["complete_support"]
            or identity["schema"] != "four_stream_dynamics_targets_v1"
            or identity["events_sha256"] != events_hash or identity["hard_ids_sha256"] != ids_hash
            or receipt["targets_sha256"] != file_sha256(archive)):
        raise ValueError("dynamics target artifact differs from the retained split, IDs or support")
    with np.load(archive, allow_pickle=False) as source:
        values = {key: source[key] for key in ("events", *TARGET_FIELDS)}
    if decision.a5.digest(values["events"]) != events_hash:
        raise ValueError("dynamics archive event order differs from the requested split")
    _check_arrays(values, len(values["events"]))
    return receipt, values


def load_targets(folder, panel, rows):
    """Read only requested public split artifacts and verify order/IDs before indexing."""
    ledger, words, _, _, identity = panel
    rows = np.asarray(rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) == 0:
        raise ValueError("expected nonempty integer ledger rows")
    if (rows < 0).any() or (rows >= len(ledger)).any() or len(np.unique(rows)) != len(rows):
        raise ValueError("dynamics rows outside the public ledger or duplicated")
    if not ledger.task.iloc[rows].isin(TASKS).all():
        raise ValueError("dynamics targets are scoped to MA and WG")
    result = {"events": ledger.id.iloc[rows].to_numpy(dtype=str)}
    result.update({field: np.empty((len(rows), *SHAPE), np.float32) for field in TARGET_FIELDS})
    splits = ledger.split.iloc[rows].to_numpy()
    for split in np.unique(splits):
        if split not in FIXED.SPLITS:
            raise ValueError("dynamics targets permit only fixed public training and development rows")
        match = splits == split
        split_rows = np.flatnonzero(ledger.split.eq(split) & ledger.task.isin(TASKS))
        file_rows = np.searchsorted(split_rows, rows[match])
        events_hash = decision.a5.digest(ledger.id.iloc[split_rows].to_numpy(dtype=str))
        ids_hash = decision.a5.digest(words[split_rows])
        receipt, saved = _read_targets(Path(folder) / split, events_hash, ids_hash)
        saved_identity = receipt["identity"]
        if (saved_identity["split"] != split or tuple(saved_identity["tasks"]) != TASKS
                or saved_identity["pilot"] or saved_identity["tokenizer"] != identity):
            raise ValueError("dynamics archive uses a different tokenizer or split")
        np.testing.assert_array_equal(saved["events"][file_rows], result["events"][match])
        for field in TARGET_FIELDS:
            result[field][match] = saved[field][file_rows]
    return result


def _weights(events, device):
    if len(events) == 0 or events.task.nunique() != 1:
        raise ValueError("fit one task and native unit at a time")
    counts = events.groupby(decision.full.PERSON).id.transform("size").to_numpy()
    weights = torch.tensor(1. / counts, device=device, dtype=torch.float64)
    return weights / weights.sum()


def fit_scale(values, events):
    """Equal-person fit RMS relative to zero dynamics, independently by site and feature."""
    values = torch.as_tensor(values, dtype=torch.float64)
    if values.ndim != 4 or values.shape[:3] != (len(events), *SHAPE[:2]):
        raise ValueError("dynamics scale expects one target tensor for every fit event")
    weights = _weights(events, values.device) / values.shape[2]
    scale = torch.einsum("n,nstf->sf", weights, values.square()).sqrt()
    if not torch.isfinite(scale).all() or (scale <= 1e-12).any():
        raise ValueError("fit target has nonpositive or nonfinite RMS")
    return scale


def ridge_prediction(fit, target, query, events, *, center_slots=False):
    """Fit site-local standardized ridge with intercept and equal weight for every fit person."""
    fit = torch.as_tensor(fit, dtype=torch.float64)
    query, target = [torch.as_tensor(value, dtype=fit.dtype, device=fit.device) for value in (query, target)]
    if (fit.ndim != 4 or query.shape[1:] != fit.shape[1:] or fit.shape[:3] != (len(events), *SHAPE[:2])
            or target.shape[:3] != fit.shape[:3] or target.ndim != 4):
        raise ValueError("ridge expects matched fit and query site/slot/feature grids")
    if center_slots:
        fit, query = (value - value.mean(dim=2, keepdim=True) for value in (fit, query))
    weights = _weights(events, fit.device) / fit.shape[2]

    def average(values):
        return torch.einsum("n,nstf->sf", weights, values)[None, :, None]

    offset = average(fit)
    target_offset = average(target)
    fit, query = fit - offset, query - offset
    scale = average(fit.square()).clamp_min(1e-12).sqrt()
    fit, query = fit / scale, query / scale
    cov = torch.einsum("n,nstd,nste->sde", weights, fit, fit)
    cross = torch.einsum("n,nstd,nstf->sdf", weights, fit, target - target_offset)
    reg = PENALTY * torch.eye(fit.shape[-1], device=fit.device, dtype=fit.dtype)
    coef = torch.linalg.solve(cov + reg, cross)
    return torch.einsum("nstd,sdf->nstf", query, coef) + target_offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="original", choices=("original", "independent"))
    parser.add_argument("--split", default="train", choices=FIXED.SPLITS)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--restore-sidecar", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    receipt = export(args.parent, args.split, device=args.device, batch=args.batch, pilot=args.pilot,
                     selection=args.selection, restore_sidecar=args.restore_sidecar)
    print(f"{args.parent} {args.split} targets {receipt['shape']} in {receipt['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
