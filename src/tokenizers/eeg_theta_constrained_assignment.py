"""Choose among existing physical EEG proposals under a trajectory constraint."""

import torch


def select_site_mix(nearest, trajectory, evidence, measured, variance, template):
    """Choose one complete proposal per site from the sixteen allowed combinations."""
    if (measured.ndim != 3 or measured.shape[1:] != (4, 15)
            or any(values.shape != measured.shape for values in (nearest, trajectory, evidence))
            or variance.shape != (4,) or template.shape != (4, 15)):
        raise ValueError("expected four site trajectories and a fixed native temporal template")
    residual = torch.stack((trajectory - measured, evidence - measured), dim=-1)
    score = (residual.square() / variance[None, :, None, None]).sum(dim=2)
    closest = ((nearest - measured).square() / variance[None, :, None]).sum(dim=-1)
    gains = closest[..., None] - score
    required = gains[..., 0].sum(-1) * (2 / 3)
    local_q_error = (residual * template[None, ..., None]).sum(dim=2)
    sites = torch.arange(4, device=measured.device)
    masks = torch.arange(16, device=measured.device)[:, None].bitwise_right_shift(sites[None]).bitwise_and(1).bool()

    def combine(value):
        return torch.where(masks[None], value[:, None, :, 1], value[:, None, :, 0])

    site_gain = combine(gains)
    total_gain = site_gain.sum(-1)
    feasible = (site_gain >= -1e-10).all(-1) & (total_gain >= required[:, None] - 1e-10)
    if not feasible[:, 0].all():
        raise ValueError("registered trajectory proposal must satisfy its own constraint")
    q_error = combine(local_q_error).sum(-1).abs().masked_fill(~feasible, torch.inf)
    best_q = q_error.eq(q_error.amin(-1, keepdim=True))
    # torch.argmax selects the first mask on an exact tie in both q and trajectory gains.
    choice = total_gain.masked_fill(~best_q, -torch.inf).argmax(-1)
    return masks[choice], {
        "feasible_masks": feasible.sum(-1), "proposal_r10_gain": total_gain[:, 0],
        "selected_gain": total_gain.gather(-1, choice[:, None]).squeeze(-1),
        "absolute_q_error": q_error.gather(-1, choice[:, None]).squeeze(-1),
    }
