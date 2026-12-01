import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
from score_open_mind_shape_transfer import align, normalize_book, pack4, unit_shapes, unpack4


def test_shape_is_invariant_to_positive_color_scales_and_aligns_without_ids():
    rng=np.random.default_rng(18)
    wave=rng.normal(size=(16,6,2))
    ref=normalize_book(wave)
    np.testing.assert_allclose(normalize_book(wave*[10.,1e-3]+[300.,-.7]),ref,atol=1e-6)
    order=rng.permutation(16)
    np.testing.assert_array_equal(align(ref,ref[order]),order)
    flat=wave.copy()
    flat[7,:,1]=4
    _,valid=unit_shapes(flat)
    assert valid.sum()==15 and not valid[7]


def test_four_bit_payload_handles_odd_slot_and_rejects_noncanonical_padding():
    ids=np.array([0,15,8],dtype=np.uint8)
    bits=pack4(ids)
    np.testing.assert_array_equal(bits,[15,128])
    np.testing.assert_array_equal(unpack4(bits,3),ids)
    bits[-1] |= 1
    with pytest.raises(ValueError,match="terminal"):
        unpack4(bits,3)
