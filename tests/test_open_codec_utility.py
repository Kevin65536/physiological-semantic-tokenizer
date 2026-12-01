from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "scripts"))
import score_open_codec_utility as candidate


def test_primal_checkpoint_round_trips_the_same_ridge_prediction():
    gen = np.random.default_rng(522)
    x = np.column_stack((np.ones(20), gen.normal(size=(20, 30))))
    y = np.eye(2)[gen.integers(2, size=20)]
    state = candidate.readout_state(x[:13], y[:13], alpha=0.1)
    with_state = candidate.predict_readout(x[13:], state)
    reference = candidate.task.ridge.ridge_predictions(x[:13], x[13:], y[:13], [0.1])[0]
    np.testing.assert_allclose(with_state, reference, atol=2e-14)


def test_hb_permutation_preserves_synchronized_spatial_clips_and_leaves_eeg_fixed():
    eeg = np.arange(4 * 7).reshape(4, 7)
    hb = np.arange(4 * 4 * 5 * 6).reshape(4, 4, 5, 6)
    order = candidate.permutation(len(hb), 247)
    design = candidate.ordered_views(eeg, hb, order)
    shuffled = design["full_shuffled_hb"][:, 7:].reshape(hb.shape)
    np.testing.assert_array_equal(design["full_shuffled_hb"][:, :7], eeg)
    for event, site in np.ndindex(4, 4):
        np.testing.assert_array_equal(shuffled[event, site], hb[event, site, order[event]])


def test_hard_id_types_preserve_clip_alignment_and_integer_assignment():
    local = np.tile(np.arange(3), (2, 4, 5, 1))
    typed = np.concatenate((np.full((2, 4, 5, 1), 61), local), axis=-1)
    local_encoded = candidate.onehot_ids(local, "local")
    whole_encoded = candidate.onehot_ids(typed, "whole_residual")
    np.testing.assert_array_equal(local_encoded.argmax(-1), local)
    np.testing.assert_array_equal(whole_encoded[..., :64].argmax(-1), typed[..., 0])
    np.testing.assert_array_equal(whole_encoded[..., 64:].reshape(2, 4, 5, 3, 4).argmax(-1), local)
    assert candidate.waveform_descriptors(np.zeros((40, 60, 2), np.float32), 0.025).shape == (2, 4, 5, 3, 8)


def test_grouped_penalty_selection_ignores_development_labels_and_feature_scale():
    gen = np.random.default_rng(426)
    cohort = pd.DataFrame(dict(task="mental_arithmetic", subject=np.repeat(np.arange(8), 4),
                               split=np.repeat(["train", "validation"], [24, 8]),
                               condition=np.tile(["BL", "MA"], 16)))
    design = gen.normal(size=(len(cohort), 40))
    folds = [(a, b, design[:24]) for a, b in candidate.task.ridge.folds_for(cohort, 3)]
    first = candidate.readout(cohort, folds, design, [0.01, 0.1, 1])
    cohort.loc[24:, "condition"] = cohort.loc[24:, "condition"].to_numpy()[::-1]
    second = candidate.readout(cohort, folds, design * np.r_[np.ones(24), np.full(8, 100)][:, None], [0.01, 0.1, 1])
    assert first[5] == second[5]
    np.testing.assert_array_equal(first[6], second[6])
    for key in first[4]:
        np.testing.assert_array_equal(first[4][key], second[4][key])
