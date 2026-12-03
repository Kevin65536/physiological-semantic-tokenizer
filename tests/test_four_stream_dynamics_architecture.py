import pytest
import torch
from torch import nn

from src.foundation.four_stream_dynamics import LocalSOResidual, forward_task
from src.foundation.ordered_four_stream import OrderedFourStreamTasks
from src.foundation.typed_span import TypedSpanReader


def _codes():
    generator = torch.Generator().manual_seed(4)
    return [[torch.randn(2, 4, 15, 6, generator=generator) for _ in range(2)] for _ in range(2)]


def test_so_arms_match_capacity_initialization_and_historical_outputs():
    torch.manual_seed(3)
    reader = TypedSpanReader([11] * 4, dim=6, width=8, supports=[(0, 8)] * 4)
    task = OrderedFourStreamTasks(reader, 2, 8, cross=True).eval()
    codes = _codes()
    xy = torch.rand(2, 2, 4, 2)
    before = torch.random.get_rng_state()
    joint = LocalSOResidual(6, "local_so", seed=11)
    separate = LocalSOResidual(6, "local_independent", seed=11)
    torch.testing.assert_close(before, torch.random.get_rng_state(), rtol=0, atol=0)
    torch.testing.assert_close(joint.state_dict(), separate.state_dict(), rtol=0, atol=0)
    assert sum(p.numel() for p in joint.parameters()) == 4 * (2 * (2 * 6 + 2) + 2 * 6)
    with torch.no_grad():
        original = task(codes, xy)
        for coordination in (None, joint, separate):
            torch.testing.assert_close(
                forward_task(task, codes, xy, coordination=coordination), original, rtol=0, atol=0
            )


def test_so_intervention_support_and_independent_control():
    codes = _codes()
    controls = [LocalSOResidual(6, name, seed=11) for name in ("local_so", "local_independent")]
    for adapter in controls:
        with torch.no_grad():
            for branch in adapter.branches:
                branch.own.weight.fill_(0.1)
                branch.own.bias.fill_(0.2)
                branch.companion.weight.fill_(0.1)
                branch.companion.bias.zero_()
                branch.up.weight.fill_(0.2)

    changed = [[branch.clone() for branch in modality] for modality in codes]
    changed[0][1][0, 2, 14] += 3
    joint, separate = controls
    original, perturbed = joint(codes), joint(changed)
    response = perturbed[0][0] - original[0][0]
    expected_support = torch.zeros_like(response[..., 0], dtype=torch.bool)
    expected_support[0, 2, 13:15] = True
    torch.testing.assert_close(response.ne(0).any(-1), expected_support)
    torch.testing.assert_close(perturbed[1], original[1], rtol=0, atol=0)
    torch.testing.assert_close(separate(changed)[0][0], separate(codes)[0][0], rtol=0, atol=0)


@pytest.mark.parametrize("alternate", [False, True])
def test_so_joint_path_keeps_an_unmodified_cross_source(alternate):
    class CaptureTask(nn.Module):
        def forward(self, codes, xy, *, source_codes, source_xy):
            return codes, source_codes, xy, source_xy


    codes = _codes()
    other = _codes() if alternate else None
    xy = torch.zeros(2, 2, 4, 2)
    donor_xy = torch.ones_like(xy) if alternate else None
    coordinator = LocalSOResidual(6, "local_so", seed=11)
    with torch.no_grad():
        coordinator.branches[0].up.weight.fill_(0.1)
    target, source, output_xy, output_donor_xy = forward_task(
        CaptureTask(), codes, xy, coordination=coordinator, source_codes=other, source_xy=donor_xy
    )
    assert not torch.equal(target[0][0], codes[0][0])
    assert source is (other if alternate else codes)
    assert output_xy is xy
    assert output_donor_xy is donor_xy


@pytest.mark.parametrize("architecture", ["local_so", "local_independent"])
def test_so_zero_residual_has_gradients_to_all_four_output_maps(architecture):
    coordinator = LocalSOResidual(6, architecture, seed=11)
    output = coordinator(_codes())
    loss = sum(branch.square().mean() for modality in output for branch in modality)
    loss.backward()
    for branch in coordinator.branches:
        assert torch.count_nonzero(branch.up.weight.grad)
        torch.testing.assert_close(branch.own.weight.grad, torch.zeros_like(branch.own.weight))
        torch.testing.assert_close(
            branch.companion.weight.grad, torch.zeros_like(branch.companion.weight)
        )
