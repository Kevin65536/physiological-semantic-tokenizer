"""Synthetic checks for authored onset families and retained-window audit counts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.visuomotor import EEGTiming

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import audit_open_visuomotor_display_edges as audit  # noqa: E402


def test_display_audit_keeps_extra_opcode_ambiguous_and_detects_a_late_window(monkeypatch, tmp_path):
    samples = 2_100_000
    start = np.arange(6) * 350000
    end = start + 340000
    block = 2
    orientation = start[block - 1] + 1000 + np.arange(172) * 1800
    tag = np.tile([2, 5, 1, 6], 43)
    difficulty = np.where(np.arange(172) < 43, "easy", "hard")
    base = np.where(difficulty == "easy", 0, np.where(tag <= 3, 100, 200))
    first = orientation - 98
    first[100] = orientation[100] - 275  # one verified start lies 550 ms earlier
    data = [*zip(start, [252] * 6), *zip(end, [253] * 6),
            *zip(orientation, tag + 80), *zip(first, base + 12)]
    data.append((orientation[80] - 1000, 2))  # extraneous easy member in a hard trial
    events = np.array(sorted(data))

    files = {ext: {"role": f"fixture.{ext}", "sha256": ext + ".digest"} for ext in ("dpa", "ceo")}
    monkeypatch.setattr(audit, "file_sha256", lambda path: path.suffix[1:] + ".digest")
    monkeypatch.setattr(audit, "eeg_timing", lambda path: EEGTiming(samples, 500., 34))
    monkeypatch.setattr(audit, "read_curry_events", lambda path, spec: events)
    source = {"subject": "fixture", "files": files, "blocks": [
        {"block": block, "trial_identity_status": "ok", "native_clock": {"maximum_abs_s": .1}}]}
    markers = dict(Blk_Begin=252, Blk_End=253, Target1=81, Target6=86)
    trials = pd.DataFrame(dict(block=block, difficulty=difficulty, target_tag=tag, split="assessment",
                               eeg_available=True, optical_available=True, response_valid=True,
                               eeg_end_s=orientation / 500. - .5, optical_last_relative_s=-1.02))
    rows = pd.DataFrame(audit.inspect_record(tmp_path, trials, source, markers))
    report = audit.summarize(rows)
    assert report["pairing"] == {"paired": 171, "ambiguous_onset_code": 1}
    assert report["eeg"]["provably_before_display_code"] == 170
    assert report["eeg"]["at_or_after_display_code"] == 1
    assert report["eeg"]["margin_ms"]["minimum"] == pytest.approx(-50.)
    assert report["optical"]["provably_before_display_code"] == 171
    assert report["optical_margin_after_max_block_anchor_error_ms"]["minimum"] == pytest.approx(370.)
    mismatched = trials.copy()
    mismatched.loc[80, "target_tag"] = 99
    with pytest.raises(AssertionError):
        audit.inspect_record(tmp_path, mismatched, source, markers)
