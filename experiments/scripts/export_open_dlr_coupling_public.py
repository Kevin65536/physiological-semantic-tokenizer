"""Publish aggregate DLR evidence from the verified local result."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


OUT = (
    Path(__file__).resolve().parents[1]
    / "runs/physiology_semantic_tokenizer/open_research/20261201_v5/dlr_coupling"
)
SUMMARY_FIELDS = (
    "status", "experiment_id", "identity", "qualified_recorded_events", "qualified_people",
    "common_primary_waveforms", "primary_matched_scored_events", "primary_scored_people",
    "published_104_is_protocol_design", "retained_event_semantics", "model_params",
    "optical_scale", "max_observed_cross_clock_mismatch_seconds",
    "primary_span_after_recorded_code_s", "late_phase_rule", "primary_evaluated",
    "primary_support_nonzero_specificity", "geometry_support", "secondary_long_paths",
    "primary_effects", "diagnostic_pooled_effects", "seconds",
)


def publish(out: Path = OUT) -> None:
    canonical = (out / "summary.json").read_bytes()
    digest = sha256(canonical).hexdigest()
    summary = json.loads(canonical)
    verification = json.loads((out / "verification.json").read_text())
    if (summary["status"] != "completed" or summary["experiment_id"] != "TK-OPEN-DLR-COUPLING-v1"
            or verification["status"] != "passed" or verification["summary_sha256"] != digest):
        raise ValueError("expected the verified terminal DLR result")

    source = summary["source"]
    output = {field: summary[field] for field in SUMMARY_FIELDS}
    output["canonical_summary_sha256"] = digest
    output["source"] = {key: source[key] for key in (
        "DOI", "license", "role", "recorded_events", "published_protocol_commands"
    )}
    output["candidate_people"] = len(source["accepted_pseudonyms"])
    output["exclusion_counts"] = dict(Counter(summary["waveform_exclusions"].values()))
    path = out / "public_summary.json"
    content = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError("existing public result differs from the verified canonical result")
        return
    path.write_text(content)


if __name__ == "__main__":
    publish()
