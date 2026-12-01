import numpy as np
import pytest

from src.foundation.hb_budget_codec import BudgetHBCodec, temporal_basis
from src.foundation.hb_packet_selection import candidate_packets, distortion, receive_packets, select_packets
from src.foundation.hb_short_codec import MODES
from src.foundation.hb_short_masked_codec import MaskedShortCodec


def test_encoder_choice_roundtrips_through_per_packet_header_and_ties():
    rng = np.random.default_rng(42)
    book = BudgetHBCodec(np.zeros(2, "f"), np.ones(2, "f"), temporal_basis(60, 4), temporal_basis(20, 16),
                         rng.normal(size=(64, 8)).astype("f"), np.zeros((4, 32), "f"))
    modes = ("independent", "same_source")
    models = {name: MaskedShortCodec(name, book, book, book.location, book.scale, np.arange(17) % 8,
                                     np.ones((17, 2, 3), "f")) for name in modes}
    wave = rng.normal(size=(3, 25, 60, 2)).astype("f")
    wave[0, 9] = np.nan
    candidates, loss = candidate_packets(wave, models)
    selected = select_packets(modes, candidates, loss)
    observed = receive_packets(selected, models)
    np.testing.assert_array_equal(distortion(wave[:, 8:], observed, book.scale)[0],
                                  np.minimum(loss[modes[0]], loss[modes[1]]))
    varied = np.stack([candidates[modes[i % 2]][i] for i in range(3)])
    decoded = receive_packets(varied, models)
    for i in range(3):
        m = modes[i % 2]
        np.testing.assert_array_equal(decoded[i], models[m].decode(varied[i:i+1])[0][0])
    equal = {m: np.zeros(3) for m in modes}
    assert (select_packets(modes[::-1], candidates, equal)[:, 0] >> 4 == MODES.index("same_source")).all()
    with pytest.raises(ValueError, match="outside"):
        receive_packets(varied, {"independent": models["independent"]})
