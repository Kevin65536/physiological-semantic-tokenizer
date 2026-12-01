"""Ordered task adaptation of the existing fixed-vocabulary four-stream reader."""

import torch
from torch import nn
from torch.nn import functional as F


class OrderedFourStreamTasks(nn.Module):
    """Keep the masked vocabulary interface and train a separate task head per modality."""

    def __init__(self, reader, classes, coordinates, *, cross):
        super().__init__()
        self.reader = reader.requires_grad_(False)
        self.cross = cross
        # Only path weights and the supervised task heads can change from initialization.
        self.reader.paths.requires_grad_(cross)
        self.project = nn.ModuleList(nn.Linear(reader.norm.normalized_shape[0], coordinates) for _ in range(4))
        self.ordered = nn.ModuleList(nn.Linear(2 * 4 * 15 * coordinates, classes) for _ in range(2))

    def forward(self, codes, xy, *, source_codes=None, source_xy=None, use_cross=True, inspect=False):
        """Return [event, modality, class] scores in EEG then Hb order."""
        sources = codes if source_codes is None else source_codes
        visible = (0, 1) if self.cross and use_cross else ()
        hidden = torch.zeros(codes[0][0].shape[:-1], dtype=torch.bool, device=xy.device)
        scores, attributes = [], []
        values, hooks = {}, []
        if inspect:
            def capture(path):
                def record(module, args, output):
                    values[path] = output
                return record

            hooks = [link.value.register_forward_hook(capture(path)) for path, link in enumerate(self.reader.paths)]
        try:
            for mod in range(2):
                context = self.reader.encode_target(
                    sources[1 - mod], codes[mod], xy, hidden, mod, visible, "joint", inspect=inspect,
                    source_xy=None if source_xy is None else source_xy[:, 1 - mod],
                )
                if inspect:
                    context, weights = context
                    attributes.append({
                        path: (w, self.reader.paths[path].gate * (w[..., :-1] @ values[path]))
                        for path, w in weights.items()
                    })
                ordered = torch.cat([F.gelu(self.project[2 * mod + b](z)) for b, z in enumerate(context)], dim=-1)
                scores.append(self.ordered[mod](ordered.flatten(1)))
        finally:
            for hook in hooks:
                hook.remove()
        logits = torch.stack(scores, dim=1)
        return (logits, attributes) if inspect else logits
