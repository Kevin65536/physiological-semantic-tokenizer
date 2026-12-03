"""Release native four-stream IDs for the frozen public-development grid."""

import json
from hashlib import sha256

import numpy as np
import torch

import score_four_stream_theta_assignment as assignment
import score_four_stream_theta_assignment_full as full
from four_stream_dynamics_panel import load_panel
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic

ROOT, RUN = assignment.ROOT, assignment.RUN
OUT = RUN / "theta_shared_teacher/deployment/public_ids"
FREEZE = RUN / "final_freeze.json"


def sources():
    import four_stream_theta_constrained_normal as constrained_normal
    import four_stream_theta_normal as normal

    return dict(
        provider_sha256=file_sha256(__file__), normal_encoder=normal.recipe_identity(),
        constrained_normal_encoder=constrained_normal.recipe_identity(),
        native_loader_sha256=file_sha256(assignment.local.__file__),
        emission_operator_sha256=file_sha256(assignment.assign.__code__.co_filename),
    )


def authorized(job, plan, digest):
    if (file_sha256(FREEZE) != digest or assignment.local.read(FREEZE) != plan
            or sum(row == job for row in plan.get("theta_jobs", ())) != 1
            or job["input_provider"] != sources() or job["family"] != "shared_theta"):
        raise ValueError("the single final freeze must bind this exact public integer provider")


def load_frozen_measurements(job, plan, digest, ledger):
    """Read the authorized public split once from its canonical observation owner."""
    authorized(job, plan, digest)
    return assignment.local.measured_panel(ledger, "validation")


def retained_arrays(folder, expected, meta, historical, arms):
    proof_path, archive = folder / "summary.json", folder / "assignments.npz"
    proof = assignment.local.read(proof_path)
    fresh_arms = sorted(f"fresh__{name}" for name in ("historical", *arms))
    keys = sorted([*arms, *fresh_arms])
    if (proof["status"] != "completed" or proof["bound"] != expected or proof["file_sha256"] != file_sha256(archive)
            or sorted(proof["hard_ids"]) != keys):
        raise ValueError("the public word archive differs from the frozen selected release")
    with np.load(archive, allow_pickle=False) as frozen:
        np.testing.assert_array_equal(frozen["events"], meta.id.to_numpy(dtype=str))
        covered = {arm: frozen[arm] for arm in keys}
    for arm, ids in covered.items():
        if (ids.shape != historical.shape or ids.dtype != np.uint16
                or assignment.decision.a5.digest(ids) != proof["hard_ids"][arm]):
            raise ValueError("public four-stream IDs fail the retained emitted-grid fingerprint")
        reference = historical if not arm.startswith("fresh__") else covered["fresh__historical"]
        np.testing.assert_array_equal(ids[:, 2:], reference[:, 2:])
    return covered, proof


@torch.inference_mode()
def load_validation_panel(job, plan, digest, device):
    import four_stream_theta_constrained_normal as constrained_normal
    import four_stream_theta_normal as normal
    import score_four_stream_theta_constrained_train as constrained_full

    authorized(job, plan, digest)
    parent, arm = job["parent"], job["grid"]
    train = assignment.training_panel(parent)
    fit_folder, _, fit = full.fit_source(train, parent)
    r10_release = fit_folder / "release.json"
    queries = [row for row in plan["theta_jobs"] if row["family"] == job["family"] and row["parent"] == parent]
    grids = sorted({row["grid"] for row in queries})
    r12_arms = tuple(name for name in constrained_normal.PUBLIC_GRIDS if name in grids)
    if not set(grids).issubset(set(normal.ARMS) | set(r12_arms)):
        raise ValueError("the final freeze names an unknown exact EEG encoder")
    r12_release = constrained_full.full_folder(parent) / "summary.json" if r12_arms else None
    release_hash = {name: file_sha256(r12_release if name in r12_arms else r10_release) for name in grids}
    train_inputs = {}
    for name in grids:
        if name == "historical":
            train_inputs[name] = train
        elif name in r12_arms:
            train_inputs[name] = constrained_full.load_full_constrained_panel(train, parent, name)
        else:
            train_inputs[name] = full.load_full_assignment_panel(train, parent, name, fit_folder)
    if any(row["provider_fit_sha256"] != release_hash[row["grid"]]
           or row["input_code_identity"] != train_inputs[row["grid"]][-1] for row in queries):
        raise ValueError("the final fit proof must bind each exact complete training encoder and reader grid")
    held_arms = [grid for grid in grids if grid != "historical"]
    all_train = train_inputs[arm]
    bound = dict(parent=parent, final_freeze_sha256=digest, fit=fit, train_release_sha256=file_sha256(r10_release),
                 per_grid_train_release_sha256=release_hash, sources=sources(), grids=grids)
    source_panel = load_panel(parent, "candidate")
    ledger, original, geometry, books, native = source_panel
    if not ledger.split.isin(["train", "validation"]).all():
        raise ValueError("the fixed public panel must contain only the training and development partitions")
    if any(native[key] != train[-1][key] for key in ("tokenizer_sha256", "dictionaries", "reader_initialization_panel")):
        raise ValueError("the fixed public codebooks do not match the full-train reader")
    blocks = {name: assignment.local.panel_rows(ledger, name) for name in ("train", "validation")}
    np.testing.assert_array_equal(ledger.id.iloc[blocks["train"]], train[0].id)
    np.testing.assert_array_equal(original[blocks["train"]], train[1])
    meta = ledger.iloc[blocks["validation"]].reset_index(drop=True)
    folder = OUT / parent
    with owner_lock(folder):
        if not (folder / "summary.json").exists():
            indices, (eeg, hb), _, provenance = load_frozen_measurements(job, plan, digest, ledger)
            np.testing.assert_array_equal(indices, blocks["validation"])
            state = torch.load(fit_folder / "encoder.pt", map_location="cpu", weights_only=True)
            encoder = assignment.local.parent_model(parent, train).to(device).eval()
            first = normal.emit_four_ids(encoder, state, meta, eeg, hb, device)
            repeat = normal.emit_four_ids(encoder, state, meta, eeg, hb, device)
            if r12_arms:
                selected = torch.load(r12_release.with_name("encoder.pt"), map_location="cpu", weights_only=True)
                if selected["parent"] != parent or selected["r10"] != fit or selected["scope"] != assignment.contract(parent)["scope"]:
                    raise ValueError("the R12 callback uses a different ancestor or training scope")
                first.update(constrained_normal.emit_four_ids(encoder, selected, meta, eeg, first, device))
                repeat.update(constrained_normal.emit_four_ids(encoder, selected, meta, eeg, repeat, device))
            exact = {}
            for name in ("historical", *held_arms):
                fresh = first[name]
                np.testing.assert_array_equal(fresh, repeat[name])
                exact[f"fresh__{name}"] = fresh
                if name != "historical":
                    candidate = fresh.copy()
                    candidate[:, 2:] = original[indices, 2:]
                    exact[name] = candidate
            release = folder / "assignments.npz"
            save_npz_atomic(release, events=meta.id.to_numpy(dtype=str), **exact)
            assignment.decision.full.json_atomic(folder / "summary.json", dict(
                status="completed", bound=bound, split="validation", measurements=provenance,
                file_sha256=file_sha256(release), hard_ids={name: assignment.decision.a5.digest(x) for name, x in exact.items()},
                event_ids=assignment.decision.a5.digest(meta.id.to_numpy(dtype=str)), duplicate_raw_forward_identical=True,
                fresh_vs_archived_Hb_ids={task: (first["historical"][meta.task.eq(task), 2:]
                                               != original[indices[meta.task.eq(task)], 2:]).sum((0, 2, 3)).tolist()
                                         for task in assignment.TASKS},
            ))
        released, proof = retained_arrays(folder, bound, meta, original[blocks["validation"]], held_arms)
    raw = original.copy()
    raw[blocks["train"]] = all_train[1]
    raw[blocks["validation"]] = released[f"fresh__{arm}"]
    if arm == "historical":
        return source_panel, source_panel, proof, raw
    words = original.copy()
    words[blocks["train"]] = all_train[1]
    words[blocks["validation"]] = released[arm]
    stamp = dict(all_train[-1]["exact_assignment_grid"], hard_ids=assignment.decision.a5.digest(words))
    identity = dict(
        native, source=native, tokenizer_sha256=sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest(),
        intervention=arm, exact_assignment_grid=stamp, task_hard_ids=full.task_digests(words, ledger),
        assigned_splits=["train", "validation"], training_input=all_train[-1],
        public_release_sha256=file_sha256(folder / "summary.json"),
    )
    return source_panel, (ledger, words, geometry, books, identity), proof | {"identity": identity}, raw
