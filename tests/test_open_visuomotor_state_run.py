import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_visuomotor_state_packet as runner


def test_real_byte_sender_freezes_estimates_without_held_behavior(tmp_path):
    rng = np.random.default_rng(162)
    trials = 72
    n = trials * 9
    time = np.tile(np.arange(trials) * 5.0, 9)
    site = np.repeat(np.arange(9), trials)
    meta = pd.DataFrame(
        dict(
            subject=np.array([f"s{j}" for j in site]),
            block=2,
            split=np.where(site < 6, "train", "assessment"),
            trial=np.tile(np.arange(trials), 9),
            difficulty="easy",
            target_tag=1,
            soa_s=3.0,
            phase=np.tile(np.arange(trials) / 171, 9),
            eeg_start_s=time - 2.5,
            eeg_end_s=time - 0.5,
            optical_start_s=time - 13,
            optical_end_s=time - 1,
        )
    )
    x = rng.normal(size=(n, 4))
    e = rng.normal(size=(n, 12))
    o = rng.normal(size=(n, 8))
    train = site < 6
    target = np.where(train, np.exp(-0.9 + 0.12 * e[:, 0] + 0.1 * o[:, 1]), np.nan)
    donors = runner.parent.calculate_donors(meta, np.ones(n, bool))
    with threadpool_limits(1):
        frame, stat = runner.fit_seed(
            2401,
            (
                meta,
                x,
                e,
                o,
                target,
                train,
                donors["within_person"],
                donors["other_person"],
                ([9], [1, 3, 5, 7]),
            ),
            tmp_path,
        )
    import json

    models = json.loads((tmp_path / "receivers_2401_local.json").read_text())["models"]
    for name, active_ports in {
        "task_history": (False, False),
        "byte_eeg": (True, False),
        "byte_optical": (False, True),
        "byte_additive": (True, True),
    }.items():
        saved = models[name]["readout"]
        assert tuple(saved[k + "_scale"] is not None for k in ("eeg", "optical")) == active_ports
        reader = runner.parent.restore(saved)
        y = reader.predict(x, e, o)
        if not active_ports[0]:
            np.testing.assert_array_equal(y, reader.predict(x, e + 54, o))
        if not active_ports[1]:
            np.testing.assert_array_equal(y, reader.predict(x, e, o - 136))
    assert {"physical_nmse", "eeg_state_brier", "optical_state_brier"} <= set(frame.endpoint)
    assert stat["common_external_transitions"] > 0
    with np.load(tmp_path / "packets_2401_local.npz") as a:
        assert a["vector"].dtype == np.uint8 and a["vector"].nbytes == n
    with np.load(tmp_path / "latencies_before_assessment_labels_2401_local.npz") as a:
        assert np.isfinite(a["byte_additive"]).all() and len(a["byte_additive"]) == sum(~train)
