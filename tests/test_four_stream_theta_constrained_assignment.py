import pytest
import torch

from src.tokenizers.eeg_theta_constrained_assignment import select_site_mix


def test_enumerates_only_combinations_that_preserve_broad_trajectory():
    pattern = torch.zeros(4, 15, dtype=torch.float64)
    pattern[:, 0] = 1
    pattern[:, 1] = -1
    measured = pattern[None]
    nearest = torch.zeros_like(measured)
    trajectory = 0.625 * measured
    evidence = 1.75 * measured
    choose, audit = select_site_mix(nearest, trajectory, evidence, measured, torch.ones(4), pattern)
    assert choose.sum().item() == 1
    assert choose[0, 0]
    assert audit["feasible_masks"].item() == 11
    assert audit["selected_gain"] >= (2 / 3) * audit["proposal_r10_gain"]


def test_excludes_a_site_worse_than_nearest_and_uses_r10_for_complete_ties():
    measured = torch.zeros(2, 4, 15, dtype=torch.float64)
    nearest = torch.ones_like(measured)
    trajectory = 0.5 * nearest
    evidence = trajectory.clone()
    evidence[:, 1, :] = 1.01
    choose, audit = select_site_mix(nearest, trajectory, evidence, measured, torch.ones(4), torch.zeros(4, 15))
    assert not choose.any()
    assert audit["feasible_masks"].tolist() == [8, 8]
    with pytest.raises(ValueError, match="must satisfy"):
        select_site_mix(nearest, evidence, trajectory, measured, torch.ones(4), torch.zeros(4, 15))
