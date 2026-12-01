"""Synthetic native timing, acquisition range and leakage locks for OSF cfdsz."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

from src.data import visuomotor_panel as panel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/scripts"))
from prepare_open_visuomotor_latency import empty_block, target_history  # noqa: E402


def test_native_range_respects_half_open_prestimulus_window():
    layout = panel.EEGLayout(8000, 500., 34, ())
    start, stop = panel.eeg_prefix(3000, layout)
    assert (start, stop) == (1750, 2750)
    low, high = panel.source_bytes(layout, start, stop)
    assert low == 1750 * 136 and high == 2750 * 136 - 1
    assert high - low + 1 == 136000
    with pytest.raises(ValueError, match="sample support"):
        panel.source_bytes(layout, -1, stop)

    grid = np.arange(1, 800) / 10.
    index, time = panel.optical_prefix(grid, 30., {"slope": 1., "offset_s": 0.})
    np.testing.assert_allclose(time[[0, -1]], [-13., -1.1])
    assert 120 == len(time) == index.stop - index.start
    assert grid[index.stop] == 29.


def test_transient_http_honors_retry_after_and_never_reads_wrong_range(monkeypatch):
    class Reply:
        def __init__(self, status, content_range):
            self.status_code = status
            self.headers = {"Content-Length": "3", "Content-Range": content_range,
                            "ETag": '"object"', "Retry-After": "7"}
            self.url = "https://objects.example/" + "a" * 64
            self.raw = io.BytesIO(b"abc")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    good = Reply(206, "bytes 3-5/10")
    bad = Reply(206, "bytes 2-4/10")
    responses = iter([Reply(429, None), good, bad])
    sleeps = []
    monkeypatch.setattr(panel.requests, "get", lambda *args, **kwargs: next(responses))
    monkeypatch.setattr(panel.time, "sleep", sleeps.append)
    body, receipt = panel.fetch("https://osf.io/download/test/?revision=1", 10, start=3, stop=5,
                                expected_etag='"object"', object_sha256="a" * 64)
    assert body == b"abc" and sleeps == [7.]
    assert receipt["range"] == [3, 5] and receipt["status"] == 206
    with pytest.raises(ValueError, match="extent"):
        panel.fetch("https://osf.io/download/test/?revision=1", 10, start=3, stop=5)
    assert bad.raw.tell() == 0


def test_marker_mismatch_remains_in_its_own_block_and_clock_uses_only_earlier(monkeypatch):
    tags = np.resize(np.arange(1, 7), (6, panel.TRIALS))
    events, expected, pairs = [], {}, {}
    for block, target in enumerate(tags, 1):
        start = block * 1_000_000
        events.append((start, 252))
        onset = start + 1500 * np.arange(1, panel.TRIALS + 1)
        response = onset + 300
        for i, (sample, parsed, tag) in enumerate(zip(onset, response, target, strict=True)):
            events.append((sample, tag + (79 if block == 3 and i == 5 else 80)))
            if block != 4 or i != 40:
                events.append((parsed, 249 if i == 9 else 251))
        events.append((onset[-1] + 900, 253))
        expected[block] = response / 500.
        pairs[block] = np.r_[0., expected[block][:-1] + 2.05]
    monkeypatch.setattr(panel, "read_curry_events", lambda *_: np.asarray(events))
    native = panel.response_blocks(None, panel.EEGLayout(7_000_000, 500., 34, ()), tags)
    assert native[3]["status"] == "bad_eeg_target_identity"
    assert native[4]["response_code"][40] == 0
    assert native[2]["response_code"][9] == 249
    assert native[5]["status"] == "ok"
    fit = panel.clock_fits(native, pairs)
    assert fit[2]["fitting_blocks"] == [1]
    assert fit[5]["fitting_blocks"] == [1, 2]
    assert fit[5]["p95_abs_s"] < 1.e-8
    pairs[5] += 1.
    repeated = panel.clock_fits(native, pairs)
    assert repeated[5]["slope"] == fit[5]["slope"] and repeated[5]["offset_s"] == fit[5]["offset_s"]
    assert repeated[5]["status"] == "clock_p95_exceeds_threshold"


def test_two_optical_target_sequences_must_agree_by_block():
    tags = np.resize(np.arange(1, 7), (6, panel.TRIALS))
    blocks = [np.r_[10, 10, np.repeat(row, 2), 0] for row in tags]
    blocks[3][17] = 0
    markers = np.concatenate(blocks)
    result = panel.optical_anchors(markers, tags)
    assert set(result) == {1, 2, 3, 5, 6}


def test_response_249_and_future_completion_excluded_from_task_history():
    layout = panel.EEGLayout(999999, 500., 34, ())
    rt = np.full((6, panel.TRIALS), .5)
    rt[1, 1] = 999.
    # First response is 0.8 s before trial 2, inside the forbidden final second.
    onset = (20 + np.arange(panel.TRIALS) * 3.) * layout.fs
    rt3 = np.full_like(rt, 2.2)
    markers = {"onset": onset, "response_s": onset / 500. + 1.9,
               "response_code": np.full(panel.TRIALS, 251)}
    markers["response_code"][1] = 249
    behavior = {"Rt1": rt, "Rt3": rt3}
    _, y, eligible, status, history = target_history(behavior, markers, layout, 2)
    assert np.isnan(history[1, 0]) and history[1, 2] == 0
    assert np.isnan(y[1]) and not eligible[1] and status[1] == "native_no_response_249"
    assert history[2, 0] == .5 and history[2, 2] == 1
    mutated = rt.copy()
    mutated[1, 2:] = 1.2
    _, _, _, _, repeat = target_history(dict(behavior, Rt1=mutated), markers, layout, 2)
    np.testing.assert_allclose(repeat[:3], history[:3])


def test_missing_person_preserves_rows_across_both_nominal_blocks():
    row = {"subject": 8, "split": "assessment"}
    block2, labels2, base, eeg, optic = empty_block(row, 2, "missing", ("band",), ("slope",))
    block5, labels5, *_ = empty_block(row, 5, "missing", ("band",), ("slope",))
    assert len(block2) == len(block5) == 172
    assert block2.trial_row.iloc[-1] + 1 == block5.trial_row.iloc[0]
    assert not labels2.response_valid.any() and not labels5.response_valid.any()
    assert np.isnan(base).all() and np.isnan(eeg).all() and np.isnan(optic).all()
    assert list(block5.difficulty.value_counts().sort_index()) == [43, 129]


def test_layout_migration_accepts_only_missing_m1_and_views_only_scalp_samples(tmp_path):
    standard = tuple(["M1", *[f"Ch{i}" for i in range(31)]])

    def make(labels):
        n = len(labels)
        path = tmp_path / "test.cdt.dpa"
        scalp = "\n".join(labels)
        path.write_text(f"""DATA_PARAMETERS START
DataSampOrder = SAMP
DataByteOrder = INTEL
DataFormat = 6
NumLinesSkip = 0
NumColumnsSkip = 0
FrequencyDomain = 0
SampleFreqHz = 500
SampleTimeUsec = 2000
NumTrials = 1
NumChannels = {n + 2}
NumSamples = 3000
DATA_PARAMETERS END
DEVICE_PARAMETERS START
DataUnit = uV
CommonScale = 1
CommonOffset = 0
NumChanThisGroup = {n}
DEVICE_PARAMETERS END
LABELS START_LIST
{scalp}
LABELS END_LIST
LABELS_OTHERS START_LIST
EKG
Trigger
LABELS_OTHERS END_LIST
""")
        return path

    path = make(standard)
    assert panel.read_layout(path).frame_bytes == 136
    path = make(standard[1:])
    with pytest.raises(ValueError, match="layout"):
        panel.read_layout(path)
    layout = panel.read_layout(path, missing_m1_reference=standard)
    assert layout.frame_bytes == 132 and len(layout.scalp) == 31
    values = np.arange(5 * 33, dtype="<f4").reshape(5, 33)
    wave = panel.scalp_prefix(values.view(np.uint8), layout, 1, 2)
    np.testing.assert_array_equal(wave, values[1:3, :31])
    assert wave.shape == (2, 31)
    with pytest.raises(ValueError, match="layout"):
        panel.read_layout(make(standard[:-1]), missing_m1_reference=standard)
