"""Export the grouped optical admission census without individual source records."""
from collections import Counter
import json
from pathlib import Path

from src.utils.io import file_sha256

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind/vendor_source_qualification_v5_1"


def export(folder=FOLDER):
    source = folder / "summary.json"
    evidence = json.loads(source.read_text())
    if (evidence["status"] != "completed" or evidence["uses_eeg_waveforms"]
            or evidence["uses_classifier_or_forecast_targets"]):
        raise ValueError("expected terminal source-only qualification")
    rows = evidence["records"]
    ids = {(row["record"]["subject"], row["record"]["run"]) for row in rows}
    if len(rows) != len(ids) or {row["record"]["split"] for row in rows} != {"train", "validation"}:
        raise ValueError("unexpected optical source record roster")
    result = {}
    for split, expected_count in (("train", 26), ("validation", 6)):
        cohort = [row for row in rows if row["record"]["split"] == split]
        valid = [row for row in cohort if row["status"] == "qualified"]
        counts = dict(planned_records=len(cohort), qualified_records=len(valid),
                      planned_people=len({row["record"]["subject"] for row in cohort}),
                      qualified_people=len({row["record"]["subject"] for row in valid}),
                      planned_directions=40 * len(cohort),
                      qualified_directions=sum(row["observed"]["directions_within_timing_bound"] for row in valid))
        if counts != evidence["summary"][split] or counts["planned_records"] != expected_count:
            raise ValueError("source and split denominators differ")
        result[split] = dict(counts, record_status_counts=dict(Counter(row["status"] for row in cohort)))
    output = dict(status="completed", canonical_summary_sha256=file_sha256(source), split_summary=result,
                  scope="MIND v4.0.0 CC BY-NC 4.0. Native optical and event support for this academic study. "
                        "The subsequent joint source and fitted-model denominators are evaluated separately.")
    path = folder / "public_summary.json"
    if path.exists() and json.loads(path.read_text()) != output:
        raise ValueError("retained qualification export differs from the current source")
    if not path.exists():
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(output, indent=2) + "\n")
        pending.replace(path)


if __name__ == "__main__":
    export()
