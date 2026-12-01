"""Controls for a fixed-vocabulary, four-stream span reader."""

import math

import torch

from .typed_span import LagPath, TypedSpanReader


class PooledPath(LagPath):
    """Pool the visible source at its paired site before one gated exchange."""

    def attention(self, target, source, to_hb, timed, hidden=None):
        available = torch.ones_like(source[..., 0], dtype=torch.bool) if hidden is None else ~hidden
        average = available.to(source.dtype) / available.sum(-1, keepdim=True).clamp_min(1)
        projected = self.key((average[..., None] * source).sum(-2))
        score = (self.query(target) * projected.unsqueeze(-2)).sum(-1) / math.sqrt(target.shape[-1])
        mass = score.sigmoid() * available.any(-1, keepdim=True)
        return torch.cat((mass[..., None] * average.unsqueeze(-2), (1 - mass)[..., None]), dim=-1)


class PooledSpanReader(TypedSpanReader):
    path_type = PooledPath


def four_stream_hidden(reader, codes, xy, hidden, cross=True):
    """Return [event, stream, site, slot, feature] in EEG-S/O, Hb-S/O order.

    Codes come from the raw-masked views. Each modality uses its own site-by-slot
    mask for target context and when it serves as the opposite-modality source.
    """
    visible = (0, 1) if cross else ()
    vectors = []
    for mod in range(2):
        vectors.extend(reader.encode_target(codes[1 - mod], codes[mod], xy, hidden[mod], mod, visible, "joint",
                                            source_hidden=hidden[1 - mod]))
    return torch.stack(vectors, dim=1)
