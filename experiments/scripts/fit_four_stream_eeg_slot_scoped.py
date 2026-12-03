"""Bind separately verified training measurements to a specific active EEG word grid."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import torch

import score_four_stream_eeg_slots as slots
import train_four_stream_dynamics as trainer
from src.foundation.four_stream_eeg_slots import BAND_INDEX
from src.utils.io import file_sha256


decision = trainer.decision
FIXED = decision.ordered.fixed
KEYS = ("id", "dataset", "subject", "record", "event", "task", "condition", "split", "eeg_start", "hb_start")
PARENTS = ("original", "independent")


def dictionary_hashes(books):
    return {
        name: decision.a5.digest(book.detach().cpu().numpy())
        for name, book in zip(decision.a5.STREAMS, books[0] + books[1], strict=True)
    }



def signed_local_release(active, nominal, words_sha256, count):
    emitted = active.get("exact_assignment_grid")
    if emitted is not None:
        lineage = sha256(json.dumps(emitted, sort_keys=True).encode()).hexdigest()
        if (active.get("source") != nominal or active.get("fold") not in (0, 1, 2)
                or emitted.get("frozen_tokenizer") != nominal["tokenizer_sha256"]
                or emitted.get("hard_ids") != words_sha256 or emitted.get("arm") != active["intervention"]
                or active["tokenizer_sha256"] != lineage
                or not active.get("assignment_receipt_sha256") or not emitted.get("physical_encoder")):
            raise ValueError("the theta assignment grid or bound encoder receipt changed")
        return dict(fold=active["fold"], release=emitted, receipt_sha256=active["assignment_receipt_sha256"])
    local = active.get("local_tokenizer", {})
    release = local.get("published_splits", {}).get("train", {})
    if (active.get("origin") != nominal or local.get("fold") is None
            or release.get("events") != count or release.get("hard_ids_sha256") != words_sha256
            or not release.get("receipt_sha256") or not active.get("tokenizer_sha256")):
        raise ValueError("changed hard grids require a verified fold-bound release tied to this parent")
    return dict(fold=local["fold"], release=release, tokenizer_sha256=active["tokenizer_sha256"])

def scope_grid(ledger, ids, xy, books, active, expected):
    authority = expected["identity"]
    shape = (len(ledger), 4, 4, 15)
    if (ids.shape != shape or ids.dtype != np.uint16 or xy.shape != (len(ledger), 2, 4, 2)
            or not torch.isfinite(xy).all() or set(ledger.task) != set(slots.targets.TASKS)
            or not ledger.split.eq("train").all() or ledger.id.duplicated().any() or not len(ledger)):
        raise ValueError("the active grid must contain only the complete MA/WG training roster")
    recorded = decision.a5.digest(ledger.id.to_numpy(dtype=str))
    actual = decision.a5.digest(ids)
    hashes = dictionary_hashes(books)
    if (recorded != authority["events_sha256"] or not expected["complete_support"]
            or authority["split"] != "train" or authority["pilot"] or expected["status"] != "completed"
            or hashes != active["dictionaries"] or
            any(int(ids[:, i].max()) >= len(book) for i, book in enumerate(books[0] + books[1]))):
        raise ValueError("trained EEG word grid or dictionaries do not match their completed identity")
    nominal = authority["tokenizer"]
    if active == nominal:
        if actual != authority["hard_ids_sha256"]:
            raise ValueError("the active unchanged D1 grid differs from the verified train hard IDs")
        change = None
    else:
        if (active["reader_initialization_panel"] != nominal["reader_initialization_panel"]
                or active["Hb_model_state_sha256"] != nominal["Hb_model_state_sha256"]
                or any(hashes[name] != nominal["dictionaries"][name] for name in decision.a5.STREAMS[2:])):
            raise ValueError("changed EEG grids require scope binding and the exact retained Hb path")
        change = signed_local_release(active, nominal, actual, len(ids))
    return dict(events_sha256=recorded, hard_ids_sha256=actual, dictionaries=hashes, local_change=change)


def bound_training_bands(panel, base_parent):
    """Return θ/α rows and separate physical and hard-grid provenance for a train-only panel."""
    if base_parent not in PARENTS:
        raise ValueError("expected a registered original or independently fitted D1 parent")
    ledger, words, xy, books, active = panel
    basis_path = slots.targets.TARGETS / base_parent / "train" / "summary.json"
    original_path = slots.targets.TARGETS / "original" / "train" / "summary.json"
    basis = decision.a5.read(basis_path)
    original = decision.a5.read(original_path)
    proof = scope_grid(ledger, words, xy, books, active, basis)

    band_path = slots.OUT / "summary.json"
    band = decision.a5.read(band_path)
    root_reference = original["identity"]
    stable = (
        basis["identity"]["tokenizer"]["reader_initialization_panel"]
        == active["reader_initialization_panel"]
        == root_reference["tokenizer"]["reader_initialization_panel"]
    )
    if (not stable or band["parent"] != root_reference["tokenizer"]
            or basis["identity"]["source_sha256"] != root_reference["source_sha256"]
            or basis["identity"]["source_receipt_sha256"] != root_reference["source_receipt_sha256"]):
        raise ValueError("the EEG target bank and active grid use different fixed native positions")

    full = FIXED.ledger()
    train = full.loc[full.split.eq("train")]
    used = train.task.isin(slots.targets.TASKS).to_numpy()
    pd.testing.assert_frame_equal(ledger[list(KEYS)].reset_index(drop=True),
                                  train.loc[used, list(KEYS)].reset_index(drop=True))
    with np.load(FIXED.PANEL_DIR / "train.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["events"], train.id)
        measured_xy = saved["xy"][used]
    np.testing.assert_array_equal(measured_xy, xy.detach().cpu().numpy())
    if proof["local_change"] is not None:
        unchanged_hb_on_local_grid(ledger, words, full, base_parent)
    values, band_sha = slots.load_training_bands(ledger)
    return values, proof | {
        "parent": base_parent, "tokenizer_sha256": active["tokenizer_sha256"],
        "nominal_grid_receipt_sha256": file_sha256(basis_path), "measured_target_receipt_sha256": band_sha,
        "native_panel_receipt_sha256": basis["identity"]["source_receipt_sha256"],
        "static_positions_sha256": decision.a5.digest(measured_xy), "absolute_bands_sha256": decision.a5.digest(values),
    }



def unchanged_hb_on_local_grid(ledger, words, full, base_parent):
    if base_parent == "original":
        from score_four_stream_strong_oof import d1_assets as loader
    else:
        from score_four_stream_task_conditional_pool import independent_assets as loader
    _, _, reference, _, _ = loader(full)
    for task in slots.targets.TASKS:
        np.testing.assert_array_equal(words[ledger.task.eq(task), 2:], reference[task][:, 2:])

def signed_map(map_state):
    """Bind exact stored physical coefficients and their population coordinates."""
    fields = {name: decision.a5.digest(value.detach().cpu().numpy()) for name, value in map_state.named_buffers()}
    return dict(parameters=fields, sha256=sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest())


@torch.no_grad()
def fit_eeg_slot_readout_scoped(readout, device_panel, fitted_panel, fit, held, *, base_parent):
    """Fit label-free native band maps on event rows whose participants are excluded from held support."""
    if set(fit) != set(held) or set(fit) != set(readout.tasks):
        raise ValueError("one exact fit/held split is required per active EEG task")
    bands, lineage = bound_training_bands(fitted_panel, base_parent)
    ledger, word_grid = fitted_panel[:2]
    if dictionary_hashes(device_panel.books) != lineage["dictionaries"]:
        raise ValueError("device codebooks differ from the active scoped hard grid")
    column = BAND_INDEX[readout.architecture]
    penalty = slots.contract()[0]["site_ridge_penalty"]
    state = {}
    for task, events in fit.items():
        query = held[task]
        columns = list(KEYS)
        if (events.empty or query.empty or not events.task.eq(task).all() or not query.task.eq(task).all()
                or not events.split.eq("train").all() or not query.split.eq("train").all()
                or not set(events.subject).isdisjoint(query.subject)
                or not events[columns].equals(ledger.loc[events.index, columns])
                or not query[columns].equals(ledger.loc[query.index, columns])):
            raise ValueError("scoped EEG map fits require exact held-person exclusion on the target panel")
        rows = events.index.to_numpy()
        ids = device_panel.ids[rows]
        np.testing.assert_array_equal(ids.cpu().numpy(), word_grid[rows])
        codes = trainer.ordered.vectors(device_panel.books, ids)
        target = torch.as_tensor(bands[rows, ..., column:column + 1], device=device_panel.device)
        if readout.architecture == "eeg_theta_target_shuffled":
            target = slots.scramble_slots(target, events.id)
        weights = torch.as_tensor(slots.weights(events), device=device_panel.device)
        readout.fit_task(task, codes, target, weights, penalty=penalty)
        state[task] = signed_map(readout.tasks[task]) | {
            "fit_events_sha256": decision.a5.digest(events.id.to_numpy(dtype=str)),
            "held_events_sha256": decision.a5.digest(query.id.to_numpy(dtype=str)),
            "fit_hard_sha256": decision.a5.digest(word_grid[rows]), "fit_people": sorted(events.subject.unique().tolist()),
        }
    return lineage | {
        "map": state, "ridge_penalty": penalty, "absolute_band": ["theta_4_8", "alpha_8_13"][column],
        "target_receipt_sha256": lineage["measured_target_receipt_sha256"],
    }
