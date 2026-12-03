"""A matched four-stream task readout using the actual contextual Hb hard decoder."""

import torch

from .four_stream_physical_readout import PhysicalPhaseReadout, coarsen_slots


ARCHITECTURES = (
    "decoded_hb_slope", "decoded_hb_level", "decoded_hb_level_shuffled", "decoded_hb_level_mean",
)


@torch.no_grad()
def decode_hb_waveform(decoder, words):
    """Produce the frozen S+O waveform for the full pair of Hb integer streams."""
    if words.ndim != 4 or words.shape[1:] != (2, 4, 15) or words.dtype != torch.long:
        raise ValueError("Hb decoding requires the actual two integer streams at four sites and fifteen slots")
    if decoder.training or any(parameter.requires_grad for parameter in decoder.parameters()):
        raise ValueError("the Hb decoder must be frozen in evaluation mode")
    result = decoder.decode_ids({
        branch: words[:, index].flatten(0, 1) for index, branch in enumerate(("S", "O"))
    })
    return result["sum"].reshape(len(words), 4, 15, 40)


def describe_hb_waveform(waveform, descriptor):
    """Compute per-slot code-unit HbO/HbR slopes or pre-anchor-referenced levels."""
    if waveform.ndim != 4 or waveform.shape[1:] != (4, 15, 40):
        raise ValueError("expected four sites with fifteen interleaved two-color Hb patches")
    colors = waveform.reshape(len(waveform), 4, 15, 20, 2)
    mean = colors.mean(dim=3)
    if descriptor == "level":
        return mean - mean[:, :, :2].mean(dim=2, keepdim=True)
    if descriptor == "slope":
        time = (torch.arange(20, dtype=waveform.dtype, device=waveform.device) - 9.5) / 10.
        return torch.einsum("...tc,t->...c", colors - mean[..., None, :], time) / time.square().sum()
    raise ValueError(f"unknown decoded Hb descriptor {descriptor!r}")


class DecodedHbPhaseReadout(PhysicalPhaseReadout):
    """Keep the original EEG physical map and compute only Hb descriptors from hard decoding."""

    def __init__(self, code_dim, tasks, architecture):
        if architecture not in ARCHITECTURES:
            raise ValueError("unregistered hard-decoded Hb readout")
        super().__init__(code_dim, tasks, "physical")
        self.architecture = architecture
        self.hb_descriptor = "slope" if architecture == "decoded_hb_slope" else "level"

    @torch.no_grad()
    def fit_decoded_hb_task(self, task, eeg_codes, measured_eeg, decoded_hb, weights, *, penalty):
        """Use the unchanged EEG map and fit phase scaling solely on decoded fit-participant Hb."""
        if (measured_eeg.shape != (len(weights), 4, 15, 1)
                or decoded_hb.shape != (len(weights), 4, 15, 2)
                or not torch.isfinite(decoded_hb).all()
                or not torch.isfinite(weights).all()
                or (weights <= 0).any() or not weights.sum().isclose(weights.new_tensor(1))):
            raise ValueError("invalid original EEG and hard-decoded Hb fitting coordinates")
        eeg, hb = self.tasks[task]
        eeg.fit(eeg_codes, measured_eeg, weights, penalty=penalty)
        phase = coarsen_slots(decoded_hb.double())
        weights = weights.to(phase)
        center = torch.einsum("n,nspc->sc", weights / 3, phase)
        scale = torch.einsum("n,nspc->sc", weights / 3, (phase - center[:, None]).square()).sqrt()
        if not torch.isfinite(scale).all() or (scale <= 1e-9).any():
            raise ValueError("hard-decoded Hb phase scale is degenerate on fit participants")
        hb.phase_center.copy_(center)
        hb.phase_scale.copy_(scale)

    def describe_modality(self, task, codes, modality, *, words=None, hb_decoder=None):
        if modality == 0:
            return super().describe_modality(task, codes, modality)
        if modality != 1 or words is None or hb_decoder is None:
            raise ValueError("Hb side path requires its exact hard words and frozen decoder")
        return describe_hb_waveform(decode_hb_waveform(hb_decoder, words), self.hb_descriptor)

    def describe(self, task, codes, words, *, hb_decoder):
        eeg = self.describe_modality(task, codes[0], 0)
        hb = self.describe_modality(task, codes[1], 1, words=words[:, 2:], hb_decoder=hb_decoder)
        return torch.cat((eeg, hb), dim=-1)

    def residual(self, task, descriptors, order=None):
        hb_values = descriptors[..., 1:]
        if self.architecture == "decoded_hb_level_mean":
            hb_values = hb_values.mean(dim=2, keepdim=True).expand_as(hb_values)
        eeg, hb = self.tasks[task]
        # Apply the Hb intervention only to its branch contribution.
        return torch.stack((eeg.projected_logits(descriptors[..., :1]),
                            hb.projected_logits(hb_values, order)), dim=1)

    def forward(self, task, codes, logits, words, *, hb_decoder):
        order = self.phase_order(words) if self.architecture == "decoded_hb_level_shuffled" else None
        descriptors = self.describe(task, codes, words, hb_decoder=hb_decoder)
        return logits + self.residual(task, descriptors, order)
