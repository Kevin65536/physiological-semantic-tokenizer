"""Link the retained public four-stream inputs into a separate worktree."""

import argparse
import csv
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path("experiments/runs/physiology_semantic_tokenizer")
ITERATION = RUNS / "four_stream_iteration"
V3 = ITERATION / "20261201_v3"
V4 = ITERATION / "20261202_v4"
FIXED = ITERATION / "20261201_v1/reader"
ALIGNED = RUNS / "single_vq_aligned/20261126_v1"
HISTORICAL_BASE = RUNS / "dual_component_tokenizer/20261123_joint_baseline_v1"
G0 = RUNS / "dual_component_tokenizer/20261122_unified_base_g0_v1"
EXPANDED = RUNS / "typed_span_expanded/20261127_v2"
INDEPENDENT = V3 / "independent_parent"
MODALITY_MODELS = {"eeg": "eeg__waveform__vq8192", "hb": "hb__waveform__vq1024"}
TASKS = ("mental_arithmetic", "wg")
ROLES = ("alpha", "waveform")


def role_files(run):
    return [
        *(run / arm / name for arm in ROLES for name in ("weights.pt", "draws.csv.gz")),
        *(run / "evaluation" / task / "predictions.npz" for task in TASKS),
    ]


def aligned_files(run):
    return [
        run / mod / "models" / model / name
        for mod, model in MODALITY_MODELS.items()
        for name in ("checkpoint.pt", "summary.json")
    ]


def inputs(profile):
    fixed_views = ("panel.json", "train.npz") if profile == "train-replay" else (
        "panel.json", "fixed_ids.npz", "train.npz", "validation.npz",
    )
    paths = [
        Path(".venv"),
        Path("data/EEG+NIRS Single-Trial/Open access dataset for simultaneous EEG and NIRS Brain-Computer Interfaces (BCIs).html"),
        Path("data/Simultaneous EEG&NIRS/Dataset description_MATLAB.pdf"),
        Path("data/Simultaneous EEG&NIRS/Dataset description_BrainVision and NIRx.pdf"),
        Path("data/Simultaneous EEG&NIRS/brain_image_data_classification/README.md"),
        Path("data/cache/physiology_downstream_v2/verification.json"),
        HISTORICAL_BASE / "panel.json",
        HISTORICAL_BASE / "development_audit/as_local_gain_v1/spatial/summary.json",
        RUNS / "single_vq_spectral_location/20261125_v1/calibration.json",
        RUNS / "single_vq_spectral_location/20261125_v1/seed_17/C/summary.json",
        EXPANDED / "fits/joint_17/weights.pt",
        *(FIXED / name for name in fixed_views),
        *aligned_files(ALIGNED),
        *role_files(V3 / "joint_alpha"),
    ]
    copies = []
    if profile in ("confirm", "train-replay"):
        paths.extend([
            G0 / "scales.json",
            INDEPENDENT / "expanded/fits/joint_17/weights.pt",
            INDEPENDENT / "expanded/fits/joint_17/tokens.npz",
            *aligned_files(INDEPENDENT / "aligned"),
            *role_files(V3 / "joint_alpha_independent_parent"),
        ])
        # The independent parent checks that the resolved warmup file stays under its run.
        copies.extend(
            INDEPENDENT / "aligned" / mod / "models" / f"{mod}__waveform__warmup" / "checkpoint.pt"
            for mod in MODALITY_MODELS
        )
    if profile == "local":
        paths.extend(G0 / name for name in (
            "summary.json", "verification.json", "cache/manifest.json", "scales.json",
            "resolved_config.json", "sampling_audit.json",
        ))
    if profile == "historical":
        reader = V4 / "decision_reader/original/candidate"
        paths.extend(reader / name / "seed_1201/monitor/model.pt" for name in ("baseline", "wide"))
    return paths, copies


def prepare_train_anchors(source_root):
    from train_four_stream_eeg_hard_attributes import aligned, fixed, spectrum
    from src.data.dual_component_tokenizer import base_tokenizer_training_data

    settings, _ = aligned.settings("eeg")
    if Path(settings["data"]["run"]) != G0:
        raise ValueError("expected the registered local-fit anchor cache")
    manifest, _, _, _ = base_tokenizer_training_data(
        settings, ROOT, recorded_root=spectrum.PLAN["recorded_root"],
    )
    folders = set()
    for task in TASKS:
        dataset = fixed.expanded.task_dataset(task)
        with (ROOT / EXPANDED / f"{task}_anchors.csv").open(newline="") as stream:
            anchors = {(row["parent"], row["subject"]) for row in csv.DictReader(stream)
                       if row["split"] == "train"}
        eligible = {(row["parent"], row["subject"]): Path(row["folder"])
                    for row in manifest["rows"] if row["dataset"] == dataset
                    and row["modality"] == "eeg" and row["split"] == "train"}
        if not anchors or anchors - eligible.keys():
            raise ValueError(f"retained {task} anchor ledger differs from the admitted training rows")
        folders.update(eligible[identity] for identity in anchors)

    arrays = [folder / f"{key}.npy" for folder in sorted(folders) for key in ("x", "s", "o", "mask")]
    for destination in arrays:
        relative = destination.relative_to(ROOT)
        source = source_root / relative
        if not source.is_file() or not source.resolve().is_relative_to(source_root / G0):
            raise FileNotFoundError(f"missing retained training array {relative}")
        if destination.is_symlink() or (destination.exists() and not destination.samefile(source)):
            raise ValueError(f"training array differs from the retained source {relative}")
    for destination in arrays:
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Read-only mmap owner requires a file inside the admitted parent directory.
            destination.hardlink_to(source_root / destination.relative_to(ROOT))
    print(f"Available {len(arrays)} training EEG arrays in {len(folders)} admitted source folders")


def prepare(source_root, profile):
    if source_root == ROOT:
        raise ValueError("source-root must name a separate checkout with the retained inputs")
    links, copies = inputs(profile)
    missing = [relative for relative in (*links, *copies)
               if not (ROOT / relative).exists() and not (source_root / relative).exists()]
    if missing:
        raise FileNotFoundError("missing retained inputs:\n" + "\n".join(map(str, missing)))
    for relative in (*links, *copies):
        destination = ROOT / relative
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = source_root / relative
        if relative in copies:
            temporary = destination.with_suffix(".partial")
            shutil.copy2(source, temporary)
            temporary.replace(destination)
        else:
            destination.symlink_to(source, target_is_directory=source.is_dir())
        print(relative)
    if profile == "local":
        sys.path.insert(0, str(ROOT))
        prepare_train_anchors(source_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--profile", choices=("screen", "local", "confirm", "historical", "train-replay"),
                        default="screen")
    args = parser.parse_args()
    prepare(args.source_root.resolve(strict=True), args.profile)


if __name__ == "__main__":
    main()
