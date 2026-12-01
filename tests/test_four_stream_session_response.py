from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_session_response as run


def test_two_supported_sessions_and_disjoint_native_half_windows():
    run.validate()
    rows = []
    for person in ("p1", "p2"):
        for record in run.RECORDS:
            for event in range(20):
                time = 28.0 * event
                # Two p2 records have less than 30 seconds between full half supports.
                hb_time = time if person == "p1" or record == "session_01" or event < 10 else time - 70
                rows.append(dict(task="mental_arithmetic", split="train", subject=person, record=record,
                                 event=event, id=f"{person}-{record}-{event}", condition=("MA", "BL")[event % 2],
                                 eeg_start=time, hb_start=hb_time))
    admitted, coverage = run.pair_records(pd.DataFrame(rows))
    assert set(admitted) == {("p1", record) for record in run.RECORDS}
    assert coverage.query("subject == 'p2'").half_supported.sum() == 1
    for pair in admitted.values():
        assert len(pair[0]) == 4
        assert len(pair[1]) == 5


def test_averaged_response_is_invariant_to_reordering_within_half_condition():
    values = np.random.default_rng(18).normal(size=(10, 2, 15))
    pairs = np.arange(len(values)).reshape(-1, 2)
    after = pairs.copy()
    after[:, 0] = np.roll(after[:, 0], 2)
    np.testing.assert_allclose(run.summarize_block_responses(values, pairs),
                               run.summarize_block_responses(values, after))


def test_synthetic_record_specific_complement_and_independent_source():
    evidence = run.synthetic()
    assert evidence["planted_record_response"]["admitted"]
    assert not evidence["independent_response"]["admitted"]
