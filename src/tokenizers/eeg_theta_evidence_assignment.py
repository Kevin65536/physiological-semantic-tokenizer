"""Sparse EEG code selection by physically constrained temporal-template error."""

import torch

from .eeg_theta_assignment import center_slots, expand_pairs, pairs


def select_evidence_pairs(physical, allowed, target, native_template, budget):
    """Select neighboring pairs while improving local, trajectory, and evidence error.

    ``physical`` holds each eligible pair's uncentered per-site theta estimate.
    ``target`` is the measured centered trajectory and ``native_template`` is a
    fixed linear weight in inverse native dB. Pair zero is the original nearest
    pair at every site and slot. A slot can change once and there are at most
    ``budget`` changes per site.
    """
    if (physical.ndim != 4 or physical.shape != allowed.shape or physical.shape[:-1] != target.shape
            or native_template.shape != target.shape[1:] or not 0 < budget <= target.shape[-1]):
        raise ValueError("invalid sparse evidence coordinates or site budget")

    _, sites, slots, pair_count = physical.shape
    template = native_template - native_template.mean(dim=-1, keepdim=True)
    baseline = physical[..., 0].contiguous()
    selected = torch.zeros_like(baseline, dtype=torch.long)
    used = torch.zeros_like(selected[..., 0])
    values = baseline.clone()
    delta = physical - baseline[..., None]
    centered_fraction = 1 - 1 / slots
    evidence_delta = delta * template[..., None]
    for _ in range(sites * budget):
        residual = center_slots(values) - target
        evidence_residual = (residual * template).sum(dim=(1, 2))
        q_gain = -evidence_delta * (2 * evidence_residual[:, None, None, None] + evidence_delta)
        local_delta = centered_fraction * delta
        local_gain = -local_delta * (2 * residual[..., None] + local_delta)
        trajectory_gain = -delta * (2 * residual[..., None] + local_delta)
        unused = selected.eq(0)[..., None] & used.lt(budget)[..., None, None]
        valid = allowed & unused & local_gain.gt(0) & trajectory_gain.gt(0) & q_gain.gt(0)
        gain, choice = q_gain.masked_fill(~valid, -torch.inf).flatten(1).max(-1, keepdim=True)
        active = gain.isfinite()
        site = choice // (slots * pair_count)
        slot = choice // pair_count
        pair = choice % pair_count
        pick = physical.flatten(1).gather(-1, choice)
        curr = values.flatten(1)
        words = selected.flatten(1)
        curr.scatter_(-1, slot, torch.where(active, pick, curr.gather(-1, slot)))
        words.scatter_(-1, slot, torch.where(active, pair, words.gather(-1, slot)))
        used.scatter_add_(-1, site, active.long())
    return selected


def assign_evidence(words, costs, lookup, target, native_template, options):
    """Return the candidate and same-capacity phase-rotated-template control."""
    physical, _, allowed = pairs(words, costs, lookup, options["max_branch_relative_distance"])
    budget = options["max_changed_slots_per_site"]
    control = native_template.roll(5, dims=-1)
    selected = select_evidence_pairs(physical, allowed, target, native_template, budget)
    rotated = select_evidence_pairs(physical, allowed, target, control, budget)
    return {"evidence": expand_pairs(words, selected), "rotated_template": expand_pairs(words, rotated)}
