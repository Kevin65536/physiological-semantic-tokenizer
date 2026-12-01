import numpy as np
import pytest

from src.foundation.hb_binned_shapes import normalize_book, pack4, unpack4
from src.foundation.hb_shape_polarity import decode, encode, fit_polarity_book, opposite_colors, orient


def test_sign_lives_in_the_nibble_and_free_reflection_can_only_reduce_distortion():
    rng=np.random.default_rng(900)
    waves=normalize_book(rng.normal(size=(201,6,2)))
    book=fit_polarity_book(waves[:150],np.ones(150),1301,align_training=True)
    x=waves[150:]
    fixed=encode(x,book,measured_sign=True)
    free=encode(x,book,measured_sign=False)
    np.testing.assert_array_equal(fixed>>3,opposite_colors(x))
    actual=decode(unpack4(pack4(fixed),len(x)),book)
    np.testing.assert_array_equal(opposite_colors(actual),opposite_colors(x))
    mirrored=orient(x,np.ones(len(x),bool))
    np.testing.assert_array_equal(encode(mirrored,book,measured_sign=True),fixed^8)
    assert np.all(((decode(free,book)-x)**2).mean((1,2))<=((actual-x)**2).mean((1,2))+1e-6)
    with pytest.raises(ValueError,match="four-bit"):
        decode(np.array([16],np.uint8),book)
