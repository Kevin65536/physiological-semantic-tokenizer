from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import evaluate_four_stream_tasks as run
from src.foundation.typed_span import TypedSpanReader


class FrozenToyBook(nn.Module):
    initialized = True

    def forward(self, z):
        ids = z.argmax(-1)
        return SimpleNamespace(hard_ids=ids, quantized=nn.functional.one_hot(ids, 8).to(z.dtype))


class FrozenToyTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleDict({b: nn.ModuleDict({"quantizer": FrozenToyBook()}) for b in "SO"})

    def encode_continuous(self, x):
        z = x[..., :8] + x.mean((1, 2), keepdim=True)
        return {"S": z, "O": -z}


def test_probe_mask_started_before_encoder_and_hb_reference():
    torch.manual_seed(2)
    nets = [FrozenToyTokenizer().eval() for _ in range(2)]
    reader = TypedSpanReader([8] * 4, 8, 16, [(-4, 8)] * 4).eval()
    data = dict(
        m=pd.DataFrame({"id": ["sample"]}),
        raw=[torch.randn(1, 4, 15, s) for s in (400, 40)],
        xy=torch.zeros(1, 2, 4, 2),
        gain=torch.ones(4),
    )
    scale = [torch.ones(4), torch.ones(4)]
    args = (nets, {"historical_reader": (reader, True)}, scale, np.array([0]), 1)
    original = run.materialize(data, *args, include_base=True)
    for x in data["raw"]:
        x[:, :, 6:8] += torch.randn_like(x[:, :, 6:8]) * 100
    perturbed = run.materialize(data, *args, include_base=True)
    for method in ("raw", "latent", "id", "historical_reader"):
        assert original["full__" + method].shape == (1, 2, 4, 15, 8)
        assert original["pre__" + method].shape == (1, 2, 4, 2, 8)
        assert not np.allclose(original["full__" + method], perturbed["full__" + method])
        for support in ("span", "pre"):
            key = support + "__" + method
            np.testing.assert_array_equal(original[key], perturbed[key])


def test_subject_and_ordinal_holdout_records_every_prediction():
    rng = np.random.default_rng(234)
    rows = []
    for split, people in (("train", range(3)), ("validation", range(3, 5))):
        for person in people:
            for event in range(27):
                rows.append(dict(
                    task="nback", split=split, dataset="fixture", subject=str(person), record="cnt",
                    event=event, id=f"{person}_{event}", condition=run.TASKS["nback"][event % 3],
                ))
    m = pd.DataFrame(rows, index=np.arange(len(rows)) + 123)
    signal = rng.normal(size=(len(m), 2, 4, 15, 8))
    result = run.fit_task(m, {"full__raw": signal})
    held = result[(result.method == "raw_ordered") & (result.scope == "people_and_ordinal_range")]
    assert set(held.id) == set(m.loc[m.split == "validation", "id"])
    pp = run.metrics(result)
    assert pp.ba.between(0, 1).all() and pp.macro_f1.between(0, 1).all()
    assert pp[pp.method == "event_ordinal"].ba.eq(1).all()
