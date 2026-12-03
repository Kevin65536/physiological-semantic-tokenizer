"""Sparse, joint S/O assignment within frozen EEG word neighborhoods."""

import torch
from torch.nn import functional as F


def center_slots(values):
    return values - values.mean(dim=2, keepdim=True)


def nearest_words(net, eeg, count):
    """Use the existing quantizer metric and retain its exact selected nearest word."""
    ids, costs = [], []
    for branch, latent in net.encode_continuous(eeg.flatten(0, 1)).items():
        quantizer = net.branches[branch]["quantizer"]
        if quantizer.training or not bool(quantizer.initialized) or float(quantizer.quantization_strength) != 1.:
            raise ValueError("assignment requires the frozen, initialized hard tokenizer")
        z = latent.flatten(0, 1)
        if quantizer.normalize_latents:
            z = F.normalize(z, dim=-1)
        logits = quantizer._assignment_logits(z)
        nearest = logits.softmax(-1).argmax(dim=-1, keepdim=True)
        zero = logits.gather(-1, nearest)
        logits.scatter_(-1, nearest, -torch.inf)
        other_values, other_ids = logits.topk(count - 1, dim=-1)
        ranked = torch.cat((nearest, other_ids), dim=-1)
        distances = (zero - torch.cat((zero, other_values), dim=-1)) * quantizer.temperature
        denominator = (-zero if quantizer.assignment == "euclidean" else 1. - zero * quantizer.temperature)
        if quantizer.assignment == "euclidean":
            denominator = denominator * quantizer.temperature
        relative = (distances.clamp_min(0.) / denominator.clamp_min(1e-8)).double()
        ids.append(ranked.reshape(-1, 4, 15, count))
        costs.append(relative.reshape(-1, 4, 15, count))
    return tuple(ids), tuple(costs)


def pairs(words, costs, lookup, max_cost):
    site = torch.arange(words[0].shape[1], device=words[0].device)[None, :, None, None]
    score = tuple(table[site, ids] for table, ids in zip(lookup, words, strict=True))
    physical = (score[0][..., :, None] + score[1][..., None, :]).flatten(-2)
    distance = (costs[0][..., :, None] + costs[1][..., None, :]).flatten(-2)
    allowed = (costs[0][..., :, None].le(max_cost) & costs[1][..., None, :].le(max_cost)).flatten(-2)
    return physical, distance, allowed


def improvements(values, target, delta, cost, variance, penalty):
    residual = center_slots(values) - target
    n = values.shape[-1]
    # Sum of centered squared errors changes by exactly the numerator below.
    return (-2 * residual[..., None] * delta - (1 - 1 / n) * delta.square()) / variance - penalty * cost


def ranked_choices(physical, cost, allowed, target, variance, penalty, budget):
    count = physical.shape[-1]
    baseline = physical[..., 0].clone()
    delta = physical - baseline[..., None]
    values = baseline.clone()
    selected = torch.zeros_like(baseline, dtype=torch.long)
    steps = []
    for _ in range(budget):
        score = improvements(values, target, delta, cost, variance, penalty)
        selected_opportunity = allowed & selected[..., None].eq(0)
        gain, index = score.masked_fill(~selected_opportunity, -torch.inf).flatten(-2).max(-1)
        slot, choice = (index // count)[..., None], (index % count)[..., None]
        active = gain[..., None] > 0
        steps.append(slot[..., 0].masked_fill(~active[..., 0], -1))
        options = physical.gather(-2, slot[..., None].expand(*slot.shape, count)).squeeze(-2)
        proposed = options.gather(-1, choice)
        values.scatter_(-1, slot, torch.where(active, proposed, values.gather(-1, slot)))
        selected.scatter_(-1, slot, torch.where(active, choice, selected.gather(-1, slot)))
    return selected, torch.stack(steps, dim=-1)


def matched_choices(physical, cost, allowed, target, variance, penalty, directed, steps, size, ratio):
    """Same directed slots/branch changes, with a separately chosen shuffled target."""
    kernel = torch.arange(physical.shape[-1], device=physical.device)
    source, residual = kernel // size, kernel % size
    baseline = physical[..., 0].clone()
    delta = physical - baseline[..., None]
    target_cost = cost.gather(-1, directed[..., None])
    same_mask = (source.ne(0) == (directed // size).ne(0)[..., None]) & (
        residual.ne(0) == (directed % size).ne(0)[..., None])
    near_distance = (cost <= ratio * target_cost) & (cost >= target_cost / ratio)
    alternatives = allowed & same_mask & near_distance & (kernel != directed[..., None])
    selected = torch.zeros_like(directed)
    values = baseline.clone()
    for event_slots in steps.unbind(-1):
        slot = event_slots.clamp_min(0)[..., None]
        active = event_slots.ge(0)[..., None]
        row = slot[..., None].expand(*slot.shape, len(kernel))
        scores = improvements(values, target, delta, cost, variance, penalty).gather(-2, row).squeeze(-2)
        eligible = alternatives.gather(-2, row).squeeze(-2)
        index = scores.masked_fill(~eligible, -torch.inf).argmax(-1, keepdim=True)
        use = torch.where(eligible.any(-1, keepdim=True), index, directed.gather(-1, slot))
        selected.scatter_(-1, slot, torch.where(active, use, selected.gather(-1, slot)))
        prediction = physical.gather(-2, row).squeeze(-2).gather(-1, use)
        values.scatter_(-1, slot, torch.where(active, prediction, values.gather(-1, slot)))
    return selected


def expand_pairs(words, pair):
    size = words[0].shape[-1]
    selected = [
        word.gather(-1, choice[..., None]).squeeze(-1)
        for word, choice in zip(words, (pair // size, pair % size), strict=True)
    ]
    return torch.stack(selected, dim=1)


def assign(words, costs, lookup, target, shuffled, variance, options):
    physical, cost, allowed = pairs(words, costs, lookup, options["max_branch_relative_distance"])
    penalty, budget = options["distance_penalty"], options["max_changed_slots_per_site"]
    arguments = (physical, cost, allowed)
    directed, steps = ranked_choices(*arguments, target, variance, penalty, budget)
    free_shuffle, _ = ranked_choices(*arguments, shuffled, variance, penalty, budget)
    matched = matched_choices(*arguments, shuffled, variance, penalty, directed, steps, words[0].shape[-1],
                              options["matched_displacement_ratio"])
    choices = {"nearest": torch.zeros_like(directed), "theta": directed,
               "shuffled": free_shuffle, "matched": matched}
    return {name: expand_pairs(words, pair) for name, pair in choices.items()}, {
        "candidate_pairs": allowed.sum(-1),
        "selected_relative_distance": {name: cost.gather(-1, pick[..., None]).squeeze(-1) for name, pick in choices.items()},
        "matched_distinct": directed.ne(matched), "directed_slots": directed.ne(0),
    }
