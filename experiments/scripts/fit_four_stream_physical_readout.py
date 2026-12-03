"""Fit the four-site physical phase readout on a reader's fitting participants."""

from hashlib import sha256

import numpy as np
import torch

from score_four_stream_dynamics_targets import PENALTY, TARGETS, load_targets
import train_four_stream_decision as decision
from src.utils.io import file_sha256


def scramble_slots(target, events):
    """Break token–target slot correspondence while preserving each event's measured distribution."""
    orders = np.stack([
        np.random.default_rng(int.from_bytes(sha256(str(event).encode()).digest()[:8], "little")).permutation(15)
        for event in events
    ])
    selected = torch.as_tensor(orders, device=target.device)
    return torch.take_along_dim(target, selected[:, None, :, None], dim=2)


@torch.no_grad()
def fit_physical_readout(readout, device_panel, original_panel, support, parent):
    """Bind a fitted physical map to the exact measured artifact and fitting draws."""
    folder = TARGETS / parent
    ledger = original_panel[0]
    if not set(support) == set(readout.tasks):
        raise ValueError("physical fitting support must contain all registered reader tasks")
    artifact = folder / "train" / "summary.json"
    provenance = dict(target_source=str(artifact.relative_to(decision.ROOT)), target_receipt_sha256=file_sha256(artifact),
                      architecture=readout.architecture, ridge_penalty=PENALTY, tasks={})
    for task, fit in support.items():
        ids = fit.index.to_numpy()
        if (not fit.split.eq("train").all() or not fit.task.eq(task).all() or fit.id.duplicated().any()
                or not fit.id.equals(ledger.id.iloc[ids])):
            raise ValueError("physical readout admits only the reader's fitting training participants")
        observed = load_targets(folder, original_panel, ids)
        words = device_panel.ids[ids]
        codes = decision.ordered.vectors(device_panel.books, words)
        measured = torch.as_tensor(observed["measured"], device=device_panel.device)
        if readout.architecture == "physical_target_shuffled":
            measured = scramble_slots(measured, observed["events"])
        counts = fit.groupby(decision.full.PERSON).id.transform("size").to_numpy()
        weights = torch.as_tensor(1. / counts, dtype=torch.float64, device=device_panel.device)
        readout.fit_task(task, codes, measured, weights / weights.sum(), penalty=PENALTY)
        provenance["tasks"][task] = dict(
            scored_descriptors="EEG alpha centered dB and HbO/HbR native slope per second",
            events=len(fit),
            people=fit.groupby(decision.full.PERSON).ngroups,
            fit_event_sha256=decision.a5.digest(observed["events"]),
            fit_hard_ids_sha256=decision.a5.digest(words.cpu().numpy()),
            phase_centers=[m.phase_center.tolist() for m in readout.tasks[task]],
            phase_scales=[m.phase_scale.tolist() for m in readout.tasks[task]],
        )
    return provenance
