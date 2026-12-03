"""One-branch specialization of the frozen centered-theta hard assignment."""

import torch

from .eeg_theta_assignment import matched_choices, pairs, ranked_choices


def one_branch(words, costs, lookup, target, variance, settings, branch, *, shuffled=None):
    """Keep one branch at its exact nearest word and apply the unchanged greedy objective."""
    if branch not in (0, 1):
        raise ValueError("the editable EEG branch must be S (0) or O (1)")
    grid = tuple(value if index == branch else value[..., :1] for index, value in enumerate(words))
    branch_costs = tuple(value if index == branch else value[..., :1] for index, value in enumerate(costs))
    physical, distance, allowed = pairs(grid, branch_costs, lookup, settings["max_branch_relative_distance"])
    settings_keys = ("distance_penalty", "max_changed_slots_per_site")
    penalty, budget = (settings[key] for key in settings_keys)
    arguments = (physical, distance, allowed)
    directed, steps = ranked_choices(*arguments, target, variance, penalty, budget)
    choice = {"theta": directed}
    if shuffled is not None:
        free, _ = ranked_choices(*arguments, shuffled, variance, penalty, budget)
        matched = matched_choices(*arguments, shuffled, variance, penalty, directed, steps, grid[1].shape[-1],
                                  settings["matched_displacement_ratio"])
        choice.update(nearest=torch.zeros_like(directed), shuffled=free, matched=matched)

    def emit(selected):
        s, o = selected // grid[1].shape[-1], selected % grid[1].shape[-1]
        return torch.stack([
            ids.gather(-1, index[..., None]).squeeze(-1) for ids, index in zip(grid, (s, o), strict=True)
        ], dim=1)

    return {key: emit(value) for key, value in choice.items()}, {
        "candidate_pairs": allowed.sum(-1),
        "relative_distance": {key: distance.gather(-1, value[..., None]).squeeze(-1) for key, value in choice.items()},
        "distinct_matched": directed.ne(choice["matched"]) if "matched" in choice else None,
    }
