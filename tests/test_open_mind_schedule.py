import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_mind_direction as primary
from audit_open_mind_schedule import phase_donors, schedule_audit


def test_disclosed_first_trial_is_excluded_and_substitution_never_reads_direction():
    rows = []
    for person, split, start in (("t","train",0), ("a","validation",0), ("b","validation",1)):
        for session in (1, 2):
            for ordinal in range(1, 21):
                rows.append(dict(subject=person, run="r", split=split, session=session, trial_ordinal=ordinal,
                                 value=2+2*session+(start+ordinal-1)%2, eeg_onset_s=27*ordinal,
                                 fnirs_onset_s=27*ordinal+.12))
    f = pd.DataFrame(rows)
    f["donor"] = primary.matched_donors(f, 13, conditional=False)
    result, donors = schedule_audit(f, 13)
    assert result["unknown_start"]["ba"] == .5
    assert result["revealed_start"] == dict(disclosed=4, scored=76, ba=1.)
    assert result["substitution"]["original_nearest"]["validation"]["same_direction"] == 0
    assert result["substitution"]["same_parity"]["validation"]["same_direction"] == 80
    changed = f.assign(value=np.arange(len(f)) % 9)
    np.testing.assert_array_equal(donors["same_parity"], phase_donors(changed, 13))
