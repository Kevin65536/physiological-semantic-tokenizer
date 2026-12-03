"""Attach the independently initialized D1 tokenizer pair to the fixed A6 task panel."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import torch

import score_four_stream_hb_spatial_independent as c5
import score_four_stream_joint_alpha as d1
import train_four_stream_changed_tokenizer_reader as a5
from src.utils.io import file_sha256


ROLES = {"candidate": "alpha", "control": "waveform"}


def verify_task_ids(path, meta, roles, books, independent_ids):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["all_events"], meta.id)
        np.testing.assert_array_equal(archive["evaluated_events"], meta.loc[meta.split.eq("validation"), "id"])
        np.testing.assert_array_equal(archive["parent_ids"], independent_ids)
        result = {}
        for role, arm in roles.items():
            ids = archive[arm + "_ids"]
            if ids.shape != independent_ids.shape or ids.dtype != np.uint16:
                raise ValueError("independent D1 task scoring used a different hard ID grid")
            np.testing.assert_array_equal(ids[:, 2:], independent_ids[:, 2:])
            if any(int(ids[:, i].max()) >= len(book) for i, book in enumerate(books[role][0] + books[role][1])):
                raise ValueError("independent D1 task hard ID exceeds its tokenizer's dictionary")
            result[role] = ids
    return result


def verify_physical_coordinate(model, lineage, ledger, ids):
    identity = {}
    c5.validate()
    for split in a5.full.ordered.fixed.SPLITS:
        folder = c5.OUT / split
        summary, verification = [a5.read(folder / p) for p in ("summary.json", "verification.json")]
        path = folder / "predictions.npz"
        digest = file_sha256(path)
        if (summary["status"] != "completed" or summary["measured_split"] != split
                or summary["ancestor_identity"] != lineage or verification["status"] != "passed"
                or not verification["all_four_sites_two_streams_full_context_verified"]
                or summary["predictions_sha256"] != digest or verification["predictions_sha256"] != digest):
            raise ValueError("C5 must use the same independently initialized Hb representation and public split")
        meta, _, _, selected, donor_rows, _, _, reference = c5.frozen_panel(split, ledger)
        recorded = dict(summary["reference_lineage"])
        words_digest = recorded.pop("independent_hard_ids_sha256")
        if reference != recorded:
            raise ValueError("verified C5 physical coordinates changed")
        split_ids = ids[ledger.split.eq(split)] if split == "train" else ids
        leaves, words = c5.native_leaves(model, ledger, split, meta, split_ids)
        if a5.digest(words) != words_digest:
            raise ValueError("C5 hard Hb streams differ from the independent D1 panel")
        with np.load(path, allow_pickle=False) as evidence:
            np.testing.assert_array_equal(evidence["event_ids"], meta.id)
            np.testing.assert_array_equal(evidence["row"], selected.event_row)
            np.testing.assert_array_equal(evidence["anchor"], selected.anchor)
            np.testing.assert_array_equal(evidence["donor_event_rows"], donor_rows[selected.event_row])
            np.testing.assert_array_equal(evidence["independent_hard_ids"], words)
            np.testing.assert_allclose(evidence["native_hard_leaf_slot_levels"], leaves, rtol=1e-6, atol=1e-9)
        identity[split] = dict(
            summary=str((folder / "summary.json").relative_to(a5.ROOT)),
            summary_sha256=file_sha256(folder / "summary.json"), predictions_sha256=digest,
            independent_Hb_ids_sha256=words_digest, events=len(meta), anchors=len(selected),
            regional_result=summary["representation_passes_regional"],
            source_geometry=reference["geography"],
        )
    return identity


def hb_state_hash(model):
    state = {key: a5.digest(value.detach().numpy()) for key, value in model.nets[1].state_dict().items()}
    return sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def load_independent():
    """Return the A5 panel tuple for each independently initialized D1 treatment."""
    fixed = a5.full.ordered.fixed
    m, _, xy, _, reader_panel = a5.full.ordered.load_panel(str(a5.full.ordered.DEFAULT_CONFIG))
    path = d1.joint.INDEPENDENT_CONFIG
    cfg, root = d1.joint.contract(path)
    checked = a5.read(root / "verification.json")
    if checked["status"] != "passed":
        raise ValueError("the independent D1 controls require complete paired scoring evidence")
    model, sources, lineage, independent_ids = d1.load_completed(cfg, root, path)
    parent_state = hb_state_hash(model)
    original_hb_books = fixed.load_books(model.nets)[1]
    books = {}
    for role, arm in ROLES.items():
        state = torch.load(root / arm / "weights.pt", map_location="cpu", weights_only=True)
        if set(state) != {"eeg", "local_o"}:
            raise ValueError("the D1 treatment must only update the EEG state")
        d1.joint.apply_state(model, state)
        books[role] = fixed.load_books(model.nets)
        if hb_state_hash(model) != parent_state or any(
            not torch.equal(a, b) for a, b in zip(books[role][1], original_hb_books, strict=True)
        ):
            raise ValueError("the D1 treatment changed the C5 Hb decoder or lookup tables")

    known = {role: independent_ids.copy() for role in ROLES}
    task_identity = {role: {} for role in ROLES}
    for task in a5.TASKS:
        pos = np.flatnonzero(m.task.eq(task))
        task_run = root / "evaluation" / task
        artifact = task_run / "predictions.npz"
        scored = a5.read(task_run / "summary.json")
        if (scored["status"] != "completed" or scored["identity"]["parent"] != lineage
                or scored["identity"]["fits"] != sources or not checked["checks"][task]["paired_hb_ids_equal"]):
            raise ValueError("independent D1 score and released tokenizer lineage differ")
        result = verify_task_ids(artifact, m.iloc[pos], ROLES, books, independent_ids[pos])
        for role, ids in result.items():
            known[role][pos] = ids
            task_identity[role][task] = dict(events=len(pos), sha256=a5.digest(ids), Hb_lookup_mismatches=0,
                                             scoring_archive_sha256=file_sha256(artifact),
                                             score_summary_sha256=file_sha256(task_run / "summary.json"))
    np.testing.assert_array_equal(known["candidate"][:, 2:], known["control"][:, 2:])
    physical = verify_physical_coordinate(model, lineage, m, known["candidate"])
    output = {}
    for role, arm in ROLES.items():
        identity = dict(
            reader_initialization_panel=reader_panel, tokenizer_sha256=sources[arm]["weights_sha256"],
            Hb_model_state_sha256=parent_state, intervention=arm, task_hard_ids=task_identity[role],
            parent=lineage, physical_C5=physical,
            dictionaries={name: a5.digest(book.numpy()) for name, book in
                          zip(a5.STREAMS, books[role][0] + books[role][1], strict=True)},
        )
        output[role] = m, known[role], xy, books[role], identity
    return output
