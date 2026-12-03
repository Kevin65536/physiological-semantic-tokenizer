"""Pure, full-fit R12 normal encoder supplement for the one public ID provider."""

import numpy as np
import torch
import yaml

import four_stream_theta_normal as normal
import score_four_stream_theta_constrained_assignment as constrained
from src.utils.io import file_sha256


CONFIG = constrained.CONFIG.with_name("four_stream_theta_constrained_normal_v1.yaml")
PUBLIC_GRIDS = ("constrained", "rotated_constrained")


def recipe():
    spec = yaml.safe_load(CONFIG.read_text())
    base, _ = constrained.contract()
    if (spec["schema"] != "four_stream_theta_constrained_normal_v1"
            or constrained.ROOT / spec["normal_basis"] != normal.CONFIG
            or constrained.ROOT / spec["assignment_basis"] != constrained.CONFIG
            or spec["batch"] != normal.recipe()["batch"] or tuple(spec["public_grids"]) != PUBLIC_GRIDS
            or spec["task_routing"] != base["task_routing"]):
        raise ValueError("R12 normal encoding must use the exact bounded raw recipe")
    return spec


def recipe_identity():
    return dict(protocol_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(__file__),
                operator_sha256=file_sha256(constrained.select_site_mix.__code__.co_filename),
                proposal_sha256=file_sha256(constrained.proposals.__wrapped__.__code__.co_filename),
                batch=recipe()["batch"])


@torch.inference_mode()
def emit_four_ids(model, state, ledger, eeg, base_words, device):
    """Reuse normal R10 Hb and MA, assigning WG from the same continuous input."""
    spec = recipe()
    frozen = state["native_state"]
    if (eeg.shape != (len(ledger), 4, 15, 400) or eeg.dtype != torch.float32 or model.training
            or state["routing"] != spec["task_routing"] or not torch.isfinite(state["template"]).all()
            or state["template"].shape != (4, 15) or frozen["fold"] != "all_train"
            or set(ledger.task) != set(constrained.r10.TASKS) or not ledger.id.is_unique or ledger.split.nunique() != 1
            or not ledger.split.isin(("train", "validation")).all()
            or any(base_words[arm].shape != (len(ledger), 4, 4, 15) or base_words[arm].dtype != np.uint16 for arm in constrained.r10.ARMS)):
        raise ValueError("R12 inputs differ from the complete fixed native recipe")
    backbone = model.nets[0]
    books = [backbone.branches[key]["quantizer"].codebook for key in ("S", "O")]
    rows = np.flatnonzero(ledger.task.eq(constrained.TASK))
    before = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        proposals, _ = constrained.proposals(backbone, frozen, state["template"].to(device),
                                             eeg[rows], ledger.id.iloc[rows].to_numpy(), books, device, spec["batch"])
    finally:
        torch.backends.mha.set_fastpath_enabled(before)
    for arm in constrained.r10.ARMS:
        np.testing.assert_array_equal(proposals[arm], base_words[arm][rows, :2])
    result = {arm: base_words["theta"].copy() for arm in PUBLIC_GRIDS}
    for arm, words in result.items():
        words[rows, :2] = proposals[arm]
    return result
