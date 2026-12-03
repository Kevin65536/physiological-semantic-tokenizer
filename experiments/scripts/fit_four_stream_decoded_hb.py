"""Bind the direct decoder side path to exact hard Hb words and fitted-person scales."""

import numpy as np
import torch

import score_four_stream_dynamics_targets as targets
from src.foundation.four_stream_decoded_hb import decode_hb_waveform, describe_hb_waveform
from src.utils.io import file_sha256


BATCH = 32


def verify_archived_layout(decoder, device_panel, original_panel, folder, archive):
    """Check two complete export batches in their recorded order and shape."""
    ledger = original_panel[0]
    train = np.flatnonzero(ledger.split.eq("train") & ledger.task.isin(targets.TASKS))
    batch_size = targets.decision.a5.read(archive)["batch_size"]
    if batch_size < 1 or len(train) < 2 * batch_size:
        raise ValueError("insufficient train batches to verify the exact archived Hb layout")
    last = (len(train) // batch_size - 1) * batch_size
    positions = np.concatenate((train[:batch_size], train[last:last + batch_size]))
    archived = targets.load_targets(folder, original_panel, positions)
    expected = torch.as_tensor(archived["decoded_code"][..., 1:], device=device_panel.device)
    replay = torch.cat([
        describe_hb_waveform(decode_hb_waveform(decoder, words), "slope")
        for words in device_panel.ids[positions, 2:].split(batch_size)
    ])
    torch.testing.assert_close(replay, expected, rtol=2e-4, atol=2e-6)
    return dict(events=len(positions), batch_size=batch_size,
                max_abs_diff=float((replay - expected).abs().max()),
                fit_panel_events_sha256=targets.decision.a5.digest(archived["events"]))


@torch.no_grad()
def fit_decoded_hb_readout(readout, decoder, device_panel, original_panel, support, parent):
    if set(support) != set(readout.tasks):
        raise ValueError("hard-decoded readout requires both registered task fitting cohorts")
    folder = targets.TARGETS / parent
    archive = folder / "train" / "summary.json"
    ledger = original_panel[0]
    result = {
        "architecture": readout.architecture,
        "target_receipt_sha256": file_sha256(archive),
        "Hb_model_state_sha256": original_panel[-1]["Hb_model_state_sha256"],
        "Hb_descriptor": readout.hb_descriptor,
        "Hb_coordinate": "contextual hard S+O decoder units, no per-window measured scale",
        "Hb_baseline_seconds": [-5, -1] if readout.hb_descriptor == "level" else None,
        "EEG_alpha_ridge_penalty": targets.PENALTY,
        "archived_layout_replay": verify_archived_layout(decoder, device_panel, original_panel, folder, archive),
        "tasks": {},
    }
    for task, fit in support.items():
        positions = fit.index.to_numpy()
        if (not fit.split.eq("train").all() or not fit.task.eq(task).all() or fit.id.duplicated().any()
                or not fit.id.equals(ledger.id.iloc[positions])):
            raise ValueError("decoded Hb scaling admits only exact fit-participant rows")
        observed = targets.load_targets(folder, original_panel, positions)
        weights = 1. / fit.groupby(targets.decision.full.PERSON).id.transform("size").to_numpy()
        weights = torch.as_tensor(weights, device=device_panel.device, dtype=torch.float64)
        words = device_panel.ids[positions]
        eeg_codes = [book[words[:, index]] for index, book in enumerate(device_panel.books[0])]
        measured_eeg = torch.as_tensor(observed["measured"][..., :1], device=device_panel.device)
        decoded, slopes = [], []
        for batch in words[:, 2:].split(BATCH):
            wave = decode_hb_waveform(decoder, batch)
            slope = describe_hb_waveform(wave, "slope")
            slopes.append(slope)
            decoded.append(slope if readout.hb_descriptor == "slope" else describe_hb_waveform(wave, "level"))
        slope = torch.cat(slopes)
        reference = torch.as_tensor(observed["decoded_code"][..., 1:], device=slope.device)
        # Subset grouping can change CUDA kernel arithmetic. Check magnitude and global RMS.
        discrepancy = (slope - reference).double()
        maximum = float(discrepancy.abs().max())
        rms = float(discrepancy.square().mean().sqrt())
        reference_rms = float(reference.double().square().mean().sqrt())
        if reference_rms <= 1e-12 or maximum > .005 * reference_rms or rms > .001 * reference_rms:
            raise ValueError(
                f"live Hb hard-only task-layout decoder differs from the archived tokenizer-unit slopes "
                f"for {task}: max={maximum:.9g}, RMS={rms:.9g}, reference RMS={reference_rms:.9g}"
            )
        readout.fit_decoded_hb_task(task, eeg_codes, measured_eeg, torch.cat(decoded), weights / weights.sum(),
                                    penalty=targets.PENALTY)
        result["tasks"][task] = {
            "fit_events_sha256": targets.decision.a5.digest(observed["events"]),
            "fit_hard_ids_sha256": targets.decision.a5.digest(words.cpu().numpy()),
            "decoder_slope_archive_max_abs_diff": maximum,
            "decoder_slope_archive_rms_diff": rms,
            "decoder_slope_archive_normalized_rms_diff": rms / reference_rms,
            "phase_centers": [mod.phase_center.tolist() for mod in readout.tasks[task]],
            "phase_scales": [mod.phase_scale.tolist() for mod in readout.tasks[task]],
        }
    return result
