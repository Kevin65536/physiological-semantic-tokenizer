"""Export DLR source QC counts and clock-fit statistics without event traces."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/dlr_alignment"
COUNTER_FIELDS = (
    "study", "source_doi", "article_doi", "license", "eeg_marker_people", "raw_optical_people",
    "common_people", "eligible_people", "raw_code_clock_matches", "published_command_count",
    "shared_repeat_code_technical_clock_match", "command_semantic_mapping_in_publisher_readme",
    "waveform_values_read", "identity",
)
CLOCK_FIELDS = (
    "group", "optical_native_code", "normalized_eeg_candidate", "optical_count", "eeg_count", "same_count",
    "drift_ppm", "max_first_referenced_residual_s", "max_drift_adjusted_residual_s", "tolerance_s",
    "plausible_clock_match",
)


def public_summary(raw):
    retained = json.loads(raw)
    if (retained["status"] != "completed" or retained["study"] != "TK-OPEN-DLR-ALIGNMENT-v1"
            or retained["waveform_values_read"] is not False):
        raise ValueError("expected the completed DLR metadata-only result")
    eeg = retained["selected_eeg_counts"]
    optical = retained["optical_group_counts"]
    if (set(eeg) != {"S 1", "S 2", "S 8", "R 8"} or set(optical) != {"1", "2", "8", "128"}
            or any(type(count) is not int or count < 0 for count in (*eeg.values(), *optical.values()))):
        raise ValueError("unexpected native marker inventory")
    geometry = retained["geometry_counts"]
    clocks = [
        {key: row[key] for key in CLOCK_FIELDS if key in row} for row in retained["candidate_clock_comparisons"]
    ]
    if (any(not isinstance(value, (int, float)) for value in geometry["wavelength_support"])
            or any(not isinstance(value, (str, int, float, bool)) for row in clocks for value in row.values())
            or any(not isinstance(value, str) for field in ("identity", "raw_code_clock_matches")
                   for value in retained[field].values())):
        raise ValueError("the public export requires scalar source QC statistics")
    return dict(
        status="completed", source_summary_sha256=sha256(raw).hexdigest(),
        **{key: retained[key] for key in COUNTER_FIELDS},
        selected_eeg_counts=eeg, optical_group_counts=optical,
        geometry_counts={key: geometry[key] for key in ("pairs", "short", "wavelength_support")},
        candidate_clock_comparisons=clocks,
    )


def plot(path, result):
    figure, panels = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    published = result["published_command_count"]
    inventories = result["selected_eeg_counts"], result["optical_group_counts"]
    upper = 1.15 * max(published, *(count for table in inventories for count in table.values()))
    for axis, label, counts, color in zip(
        panels, ("EEG", "Optical"), inventories, ("#22577a", "#945f25"), strict=True,
    ):
        bars = axis.bar(list(counts), list(counts.values()), color=color)
        axis.bar_label(bars, label_type="edge", padding=3)
        axis.axhline(published, color="#424242", linestyle="--", linewidth=1)
        axis.set_title(label)
        axis.set_xlabel("Native marker code")
        axis.set_ylim(0, upper)
        axis.spines[["top", "right"]].set_visible(False)
    panels[0].set_ylabel("Marker count")
    figure.suptitle("DLR marker counts in the selected recording")
    figure.text(.5, .015, f"Dashed line denotes {published} commands in the published schedule. Codes are device-specific.",
                ha="center", fontsize=8)
    figure.tight_layout(rect=(0, .06, 1, .93))
    figure.savefig(path, dpi=210)
    plt.close(figure)


def export(source, output):
    names = ("marker_counts.png", "public_summary.json")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in names):
        raise FileExistsError("choose a fresh output for this publication export")
    summary = public_summary(source.read_bytes())
    with TemporaryDirectory(dir=output) as temp:
        directory = Path(temp)
        plot(directory / names[0], summary)
        (directory / names[1]).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for name in names:
            (directory / name).replace(output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUN / "summary.json")
    parser.add_argument("--output", type=Path, default=RUN)
    args = parser.parse_args()
    export(args.source, args.output)
