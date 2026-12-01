"""Four-bit six-bin joint Hb shapes with a transmitted orientation bit for the second color."""
import numpy as np

from .hb_binned_shapes import fit_shape_book
from .hb_trajectory_codec import nearest


def opposite_colors(shapes):
    return (shapes[:,:,0] * shapes[:,:,1]).mean(1) < 0


def orient(shapes, negative):
    result = shapes.copy()
    result[negative,:,1] *= -1
    return result


def fit_polarity_book(shapes, weights, seed, *, align_training):
    values = orient(shapes,opposite_colors(shapes)) if align_training else shapes
    book = fit_shape_book(values,weights,8,seed)
    return orient(book,opposite_colors(book))


def encode(shapes, book, *, measured_sign):
    if book.shape != (8,6,2) or opposite_colors(book).any():
        raise ValueError("the receiver requires eight consistently oriented joint prototypes")
    if measured_sign:
        bit = opposite_colors(shapes)
        canonical = orient(shapes,bit)
        low = nearest(canonical.reshape(-1,12),book.reshape(8,12))
        return (bit.astype(np.uint8)<<3) | low
    expanded = np.concatenate((book,orient(book,np.ones(8,dtype=bool))))
    return nearest(shapes.reshape(-1,12),expanded.reshape(16,12))


def decode(ids, book):
    if ids.dtype != np.uint8 or np.any(ids >= 16):
        raise ValueError("polarity and shape must fit one four-bit identifier")
    return orient(book[ids & 7],(ids>>3).astype(bool))
