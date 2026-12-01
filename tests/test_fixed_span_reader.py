import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.foundation.fixed_span_reader import PooledSpanReader, four_stream_hidden
from src.foundation.all_channel_span import NativeSpanReader
from src.foundation.typed_span import TypedSpanReader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/scripts"))
import train_fixed_span_reader as run


@pytest.mark.parametrize("reader_type", [TypedSpanReader, PooledSpanReader])
def test_no_cross_and_hidden_source(reader_type):
    run.validate()
    generator = torch.Generator().manual_seed(601)
    reader = reader_type([9] * 4, 8, 8, [[-2, 12]] * 4).eval()
    xy = torch.rand(2, 2, 4, 2, generator=generator)
    codes = [[torch.rand(2, 4, 15, 8, generator=generator) for _ in range(2)] for _ in range(2)]
    mask = torch.zeros(2, 4, 15, dtype=torch.bool)
    hidden = [mask.clone(), mask.clone()]
    hidden[1][..., 2:] = True
    substitute = [codes[0], [v.masked_fill(hidden[1][..., None], 1000) for v in codes[1]]]
    fit = four_stream_hidden(reader, codes, xy, hidden)
    assert fit.shape == (2, 4, 4, 15, 8) and fit.isfinite().all()
    torch.testing.assert_close(fit[:, :2], four_stream_hidden(reader, substitute, xy, hidden)[:, :2])
    source_changed = [codes[0], [v + 10 for v in codes[1]]]
    target = lambda inputs: four_stream_hidden(reader, inputs, xy, hidden, cross=False)[:, :2]
    torch.testing.assert_close(target(codes), target(source_changed))
    assert not torch.allclose(fit[:, :2], four_stream_hidden(reader, source_changed, xy, hidden)[:, :2])


def test_fixed_grid_and_empirical_fallback(monkeypatch):
    monkeypatch.setattr(run.base, "SIZES", [9] * 4)
    rng = np.random.default_rng(21)
    data = {
        "xyz": torch.ones(12, 2, 4, 3),
        "train": np.arange(8),
        "m": pd.DataFrame({"task": list(run.TASKS) * 3}),
    }
    ids = rng.integers(0, 9, size=(12, 4, 4, 15))
    baselines = run.EmpiricalBaselines(ids, data)
    ix = np.arange(8, 12)
    gen = torch.Generator().manual_seed(13)
    for mod in range(2):
        for family in run.FAMILIES:
            hidden = run.mask_for(data, ix, mod, family, gen).numpy()
            score = baselines.score(ids[ix, 2 * mod:2 * mod + 2], ids[ix, 2 * mod:2 * mod + 2], hidden, ix, mod)
            assert all((v.shape == (4, 2)) and np.isfinite(v).all() for v in score.values())
            if family in {"whole", "region"}:
                np.testing.assert_allclose(score["nearest"], score["position"], rtol=2e-8)


def test_legacy_paired_forward_on_native_reader():
    args = ([9] * 4, 8, [[-2, 12]] * 4)
    typed = TypedSpanReader(args[0], 128, args[1], args[2]).eval()
    native = NativeSpanReader(*args, count=3, radius=0.75).eval()
    native.load_state_dict(typed.state_dict(), strict=False)
    values = [torch.rand(2, 4, 15, 128) for _ in range(2)]
    xy = torch.rand(2, 2, 4, 2)
    hidden = torch.zeros(2, 4, 15, dtype=torch.bool)
    parameters = (values, values, xy, hidden, 0, (0, 1), "joint")
    expected = typed(*parameters, inspect=True)
    actual = native(*parameters, inspect=True)
    torch.testing.assert_close(actual, expected)
