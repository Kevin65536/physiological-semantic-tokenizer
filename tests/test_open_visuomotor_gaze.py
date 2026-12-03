import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import audit_open_visuomotor_gaze as gaze


def test_one_subject_eye_source_and_repo_local_converter():
    cfg, folder, out = gaze.plan()
    assert cfg["asset"]["member"] == "sub1.edf" and folder.name == "eye" and folder.parent.name == "sub1"
    assert out.name == "visuomotor_gaze_pilot_v1"


def test_native_markers_require_the_actual_display_code_and_correct_side_family():
    import numpy as np
    from src.data.visuomotor_gaze import display_stamps

    tags = np.array([1] * 43 + [5])
    msgs = []
    for i, tag in enumerate(tags):
        msgs.extend([(i * 1400, 1 if i < 43 else 201), (i * 1400 + 196, 80 + tag), (i * 1400 + 600, 251)])
    times, code = display_stamps(msgs, tags)
    assert np.isfinite(times).all() and code[-1] == 201
    msgs[-3] = (msgs[-3][0], 101)
    assert np.isnan(display_stamps(msgs, tags)[0][-1])


def test_saccade_ends_are_inclusive_but_window_ends_are_exclusive():
    import numpy as np
    from src.data.visuomotor_gaze import overlap_any

    event = np.array([[100, 109]])
    assert overlap_any(event, 109, 120)
    assert not overlap_any(event, 90, 100)
