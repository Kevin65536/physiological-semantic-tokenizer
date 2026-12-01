from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import evaluate_four_stream_readout_capacity as run


def fixture():
    rng = np.random.default_rng(93)
    rows = []
    for person in range(6):
        for event, label in enumerate(["BL", "MA"] * 2):
            rows.append(dict(task="mental_arithmetic", dataset="fixture", subject=str(person), record="one",
                             split="train" if person < 4 else "validation", event=event,
                             id=f"{person}_{event}", condition=label))
    tab = pd.DataFrame(rows)
    return tab, rng.standard_normal((len(tab), 4, 4, 15, 8), dtype=np.float32)


def test_capacity_matches_v1_four_projections_and_ridge():
    meta, x = fixture()
    columns = [run.random_basis(8, 8, 61201 + j)[:, :4] for j in range(4)]
    low = np.stack([x[:, j] @ columns[j] for j in range(4)], axis=1)
    old = torch.stack(run.previous.compact(torch.from_numpy(x).unbind(1)), dim=1).numpy()
    new = np.stack([np.concatenate((low[:, j], low[:, j + 1]), axis=-1) for j in (0, 2)], axis=1)
    np.testing.assert_allclose(old, new, atol=1e-6)
    original = run.previous.fit_task(meta, {"full__latent": old})
    readouts, trials = run.fit_family(meta, x, "latent", {**run.previous.READOUT, "projection_seed": 61201,
                                      "random_dimensions": [4, 8], "pca_dimensions": [4]}, curve=True)
    four = next(frame for frame in readouts if frame.method.iloc[0] == "latent__random_4")
    assert run.check_predictions(four, original, {"score_atol": 1e-6}, "latent_ordered") < 1e-6
    assert sum(row["selected_setting"] for row in trials) == 1


def test_held_subject_values_do_not_choose_width_or_projection():
    meta, x = fixture()
    config = {**run.previous.READOUT, "projection_seed": 61201, "random_dimensions": [4, 8], "pca_dimensions": [4]}
    train = np.flatnonzero(meta.split.eq("train"))
    unchanged = run.pca_basis(x[:, 0], train, 4)
    _, before = run.fit_family(meta, x, "id", config, curve=True)
    x[meta.split.eq("validation")] *= 50
    fitted = run.pca_basis(x[:, 0], train, 4)
    _, after = run.fit_family(meta, x, "id", config, curve=True)
    np.testing.assert_array_equal(unchanged, fitted)
    assert before == after


def test_validation_scope_fails_closed_before_loading_panel():
    stem = "four_stream_readout_capacity_v2.yaml"
    path = run.previous.CONFIG.with_name(stem)
    config = yaml.safe_load(path.read_text())
    run.check(config)
    config["scope"]["splits"].append("test")
    with pytest.raises(ValueError, match="same public panel"):
        run.check(config)
