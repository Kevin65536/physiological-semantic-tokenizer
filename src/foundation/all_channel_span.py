"""Variable-size native sensor sets for masked EEG/Hb code prediction."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .typed_span import TypedSpanReader


def neighbors(target_xyz, source_xyz, count, radius, *, source_live=None):
    """Unit-head chord neighborhoods. NaN positions have no spatial edges."""
    distance = torch.cdist(target_xyz.nan_to_num(), source_xyz.nan_to_num())
    known = target_xyz.isfinite().all(-1)[:, :, None] & source_xyz.isfinite().all(-1)[:, None, :]
    if source_live is not None:
        known &= source_live[:, None, :]
    width = min(count, distance.shape[-1])
    nearest, indices = distance.masked_fill(~known, torch.inf).topk(width, largest=False)
    return indices, nearest <= radius


def slot_neighbors(xyz, shown, count, radius, distant=False):
    """Choose nearest or matched-count distant visible sites in each slot."""
    distance = torch.cdist(xyz.nan_to_num(), xyz.nan_to_num())
    known = xyz.isfinite().all(-1)
    allowed = known[:, :, None, None] & known[:, None, None, :] & shown.transpose(1, 2)[:, None]
    width = min(count, xyz.shape[1])
    nearest, indices = distance[:, :, None].masked_fill(~allowed, torch.inf).topk(width, largest=False)
    edges = nearest <= radius
    if distant:
        _, indices = distance[:, :, None].masked_fill(~allowed, -torch.inf).topk(width, largest=True)
    return indices, edges


def gather_sites(values, indices):
    batch = torch.arange(len(values), device=values.device)[:, None, None]
    return values[batch, indices]


def pool_native_slots(values, valid):
    """Average supported native sites separately for each ordered time slot."""
    count = valid.sum(1)
    total = values.masked_fill(~valid[..., None], 0).sum(1)
    return total / count[..., None].clamp_min(1), count > 0


def masked_wave(raw, shown, modality):
    wave = raw.masked_fill(~shown[..., None], 0)
    if modality == 0:
        return wave
    colors = wave.unflatten(-1, (20, 2)).flatten(2, 3)
    valid = shown.repeat_interleave(20, dim=-1)
    ref_count = valid[..., :50].sum(-1, keepdim=True)
    early = colors[:, :, :50].sum(-2) / ref_count.clamp_min(1)
    fallback = colors.sum(-2) / valid.sum(-1, keepdim=True).clamp_min(1)
    ref = torch.where(ref_count > 0, early, fallback)
    return (colors - ref.unsqueeze(-2)).reshape_as(raw).masked_fill(~shown[..., None], 0)


def hidden_sites(valid, xyz, family, modality, generator):
    batch, sites, slots = valid.shape
    if family == "whole":
        return valid.clone()
    if family == "span":
        length = (3, 6)[modality]
        starts = torch.randint(slots - length + 1, (batch, 1, 1), generator=generator, device=valid.device)
        t = torch.arange(slots, device=valid.device)
        return valid & (t >= starts) & (t < starts + length)
    if family != "region":
        raise ValueError("unknown mask family")
    live = valid.any(-1)
    ranks = torch.rand(live.shape, generator=generator, device=valid.device).masked_fill(~live, 2)
    anchor = ranks.argmin(-1)
    centers = xyz[torch.arange(batch, device=valid.device), anchor]
    d = (xyz - centers[:, None]).square().sum(-1).nan_to_num(nan=torch.inf)
    d.scatter_(1, anchor[:, None], -1)
    # Each event's region size depends on its own support, never on batch padding.
    order = d.masked_fill(~live, torch.inf).argsort(-1).argsort(-1)
    region = (order < ((live.sum(-1, keepdim=True) + 3) // 4)) & d.isfinite()
    return valid & region[..., None]


class NativeSpanReader(TypedSpanReader):
    def __init__(self, vocab, width, supports, count, radius):
        super().__init__(vocab, 128, width, supports)
        self.count, self.radius = count, radius
        self.spatial = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in vocab)

    def encode_target(
        self, codes, xyz, xy, valid, hidden, mod, cross=True, *,
        trace=None, live_edges=False, distant=False, cross_neighbors=None,
    ):
        """Encode target sites; optional (indices, edge mask) fixes opposite-modality neighbors."""
        source = 1 - mod
        def project(stream, values, positions, mask=None):
            z = self.project[stream](values)
            if mask is not None:
                z = torch.where(mask[..., None], self.mask[stream], z)
            return z + self.stream.weight[stream] + self.time.weight + self.position(positions.nan_to_num())[:, :, None]

        if live_edges:
            local_idx, local_edge = slot_neighbors(
                xyz[mod], valid[mod] & ~hidden, self.count, self.radius, distant
            )
        else:
            local_idx, local_edge = neighbors(xyz[mod], xyz[mod], self.count, self.radius)
        if cross:
            other_live = valid[source].any(-1) if live_edges else None
            if cross_neighbors is None:
                other_idx, other_edge = neighbors(
                    xyz[mod], xyz[source], self.count, self.radius, source_live=other_live
                )
            else:
                other_idx, other_edge = cross_neighbors
            source_keys = [project(2 * source + a, v, xy[source]) for a, v in enumerate(codes[source])]
        outputs = []
        for b, value in enumerate(codes[mod]):
            stream = 2 * mod + b
            z = project(stream, value, xy[mod], hidden)
            # Transformer requires one unmasked key even for a fully padded site.
            pad = ~valid[mod].flatten(0, 1)
            safe_pad = pad & ~pad.all(-1, keepdim=True)
            query = self.context(z.flatten(0, 1), src_key_padding_mask=safe_pad).reshape_as(z)
            if trace is not None:
                trace[stream, "temporal"] = query
            if live_edges:
                batch = torch.arange(len(z), device=z.device)[:, None, None, None]
                slots = torch.arange(z.shape[-2], device=z.device)[None, None, :, None]
                local = z[batch, local_idx, slots].transpose(-2, -3)
                available = local_edge.transpose(-1, -2)
            else:
                local = gather_sites(z, local_idx)
                available = gather_sites(valid[mod] & ~hidden, local_idx) & local_edge[..., None]
            scores = (local * query[:, :, None]).sum(-1) / math.sqrt(z.shape[-1])
            scores = scores.masked_fill(~available, -torch.inf)
            weights = F.pad(scores.transpose(-1, -2), (0, 1)).softmax(-1)[..., :-1].transpose(-1, -2)
            query = query + self.spatial[stream]((weights[..., None] * local).sum(2))
            if trace is not None:
                trace[stream, "spatial"] = query
            message = torch.zeros_like(query)
            if cross:
                for a, keys in enumerate(source_keys):
                    path = self.paths[2 * a + b if mod else 2 * b + a]
                    key = gather_sites(path.key(keys), other_idx).flatten(2, 3)
                    val = gather_sites(path.value(keys), other_idx).flatten(2, 3)
                    allowed = gather_sites(valid[source], other_idx) & other_edge[..., None]
                    lag = (path.prior + path.basis @ path.kernel).masked_fill(~path.allowed, -torch.inf)
                    bias = (lag if mod else lag.T).repeat(1, other_idx.shape[-1])
                    logits = path.query(query) @ key.transpose(-2, -1) / math.sqrt(z.shape[-1])
                    logits = (logits + bias).masked_fill(~allowed.flatten(2, 3)[:, :, None], -torch.inf)
                    probability = F.pad(logits, (0, 1)).softmax(-1)
                    contribution = path.gate * (probability[..., :-1] @ val)
                    message = message + contribution
                    if trace is not None:
                        prior = bias.expand_as(logits).masked_fill(~allowed.flatten(2, 3)[:, :, None], -torch.inf)
                        trace[stream, a] = dict(weights=probability, kernel=F.pad(prior, (0, 1)).softmax(-1),
                            allowed=prior.isfinite(), indices=other_idx, gate=path.gate,
                            value_norm=val.norm(dim=-1), message_norm=contribution.norm(dim=-1))
            outputs.append(self.norm(query + message))
        return outputs

    def encode_ordered(self, codes, xyz, xy, valid, *, cross=True, distant=False):
        """Pool all visible sites while retaining ordered slots and explicit support."""
        enabled = (cross, cross) if isinstance(cross, bool) else cross
        controls = (distant, distant) if isinstance(distant, bool) else distant
        outputs, support = [], []
        for mod in range(2):
            vectors = self.encode_target(
                codes, xyz, xy, valid, torch.zeros_like(valid[mod]), mod, enabled[mod],
                live_edges=True, distant=controls[mod],
            )
            pooled, available = pool_native_slots(torch.cat(vectors, -1), valid[mod])
            outputs.append(pooled)
            support.append(available)
        return outputs, support
