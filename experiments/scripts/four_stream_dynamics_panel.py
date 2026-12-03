"""Resolve the v5 D1 reader panel without replaying historical C5 measurements."""

from functools import lru_cache

import numpy as np
import torch

import train_four_stream_decision as prior
from four_stream_shared_independent_panel import c5, d1, hb_state_hash, verify_task_ids
from src.utils.io import file_sha256


def check_c5_receipts(root, directory, reference, lineage):
    """Validate the retained C5 identity from its completed evidence metadata."""
    if set(reference) != {"train", "validation"}:
        raise ValueError("expected both retained C5 split receipts")
    for split, expected in reference.items():
        path = directory / split / "summary.json"
        summary = prior.a5.read(path)
        checked = prior.a5.read(path.with_name("verification.json"))
        if (
            str(path.relative_to(root)) != expected["summary"]
            or file_sha256(path) != expected["summary_sha256"]
            or summary["status"] != "completed"
            or summary["measured_split"] != split
            or summary["ancestor_identity"] != lineage
            or summary["representation_passes_regional"] != expected["regional_result"]
            or checked["status"] != "passed"
            or not checked["all_four_sites_two_streams_full_context_verified"]
            or checked["support_rows"] != expected["anchors"]
            or summary["predictions_sha256"] != expected["predictions_sha256"]
            or checked["predictions_sha256"] != expected["predictions_sha256"]
        ):
            raise ValueError(f"retained independent C5 metadata changed for {split}")


@lru_cache(maxsize=1)
def independent_panels():
    fixed = prior.ordered.fixed
    ledger, _, xy, _, base = prior.ordered.load_panel(str(prior.ordered.DEFAULT_CONFIG))
    path = d1.joint.INDEPENDENT_CONFIG
    cfg, root = d1.joint.contract(path)
    checked = prior.a5.read(root / "verification.json")
    if checked["status"] != "passed":
        raise ValueError("independent D1 hard IDs require verified archival scoring")
    model, sources, lineage, parent_ids = d1.load_completed(cfg, root, path)
    hb_books = fixed.load_books(model.nets)[1]
    hb_identity = hb_state_hash(model)

    legacy_path = prior.shared.OUT / "independent" / "tokenizer_inputs.json"
    legacy = prior.a5.read(legacy_path)
    correction = prior.a5.read(prior.RUN / "waveforms/independent/historical_lookup_audit.json")
    legacy_sha = file_sha256(legacy_path)
    if legacy_sha != correction["historical_independent_a6_input_sha256"]:
        raise ValueError("the v4 correction no longer points at the retained A6 receipt")
    if legacy["candidate"]["physical_C5"] != legacy["control"]["physical_C5"]:
        raise ValueError("independent D1 roles must share the optical control evidence")
    check_c5_receipts(prior.ROOT, c5.OUT, legacy["candidate"]["physical_C5"], lineage)

    roles = {"candidate": "alpha", "control": "waveform"}
    books, identities, ids = {}, {}, {}
    for role, arm in roles.items():
        receipt = legacy[role]
        weight = root / arm / "weights.pt"
        if (receipt["tokenizer_sha256"] != sources[arm]["weights_sha256"]
                or receipt["intervention"] != arm or receipt["reader_initialization_panel"] != base
                or receipt["Hb_model_state_sha256"] != hb_identity or receipt["parent"] != lineage):
            raise ValueError(f"independent {role} tokenizer and fixed panel identity changed")
        state = torch.load(weight, map_location="cpu", weights_only=True)
        books[role] = [prior.eeg_books(state), [book.clone() for book in hb_books]]
        digests = {stream: prior.a5.digest(book.numpy()) for stream, book in zip(
            prior.a5.STREAMS, books[role][0] + books[role][1], strict=True)}
        if digests != correction["corrected_dictionary_sha256"][role]:
            raise ValueError(f"independent {role} dictionary differs from the corrected v4 reader input")
        identities[role] = dict(receipt, dictionaries=digests, legacy_dictionary_receipt={
            "sha256": legacy_sha, "dictionaries": receipt["dictionaries"],
        })
        ids[role] = parent_ids.copy()

    for task in prior.shared.TASKS:
        rows = np.flatnonzero(ledger.task.eq(task))
        folder = root / "evaluation" / task
        summary_path = folder / "summary.json"
        archive_path = folder / "predictions.npz"
        summary = prior.a5.read(summary_path)
        if (summary["status"] != "completed" or summary["identity"]["parent"] != lineage
                or summary["identity"]["fits"] != sources or not checked["checks"][task]["paired_hb_ids_equal"]):
            raise ValueError(f"independent D1 {task} score has different tokenizer lineage")
        summary_hash, archive_hash = file_sha256(summary_path), file_sha256(archive_path)
        resolved = verify_task_ids(archive_path, ledger.iloc[rows], roles, books, parent_ids[rows])
        for role, words in resolved.items():
            expected = legacy[role]["task_hard_ids"][task]
            if (len(words) != expected["events"] or prior.a5.digest(words) != expected["sha256"]
                    or summary_hash != expected["score_summary_sha256"]
                    or archive_hash != expected["scoring_archive_sha256"]):
                raise ValueError(f"independent D1 {role} {task} exact hard IDs changed")
            ids[role][rows] = words
    return {role: (ledger, ids[role], xy, books[role], identities[role]) for role in roles}


def load_panel(parent, role="candidate"):
    """Load original panel or independently verified role-specific state and fixed IDs."""
    if parent == "independent" and role in prior.shared.ROLES:
        return independent_panels()[role]
    return prior.load_panel(parent, role)
