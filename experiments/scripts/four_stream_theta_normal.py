"""Pure normal raw-to-four-ID callback for the existing evaluation owner."""

import numpy as np
import torch
import yaml

import score_four_stream_theta_assignment as assignment
from src.utils.io import file_sha256


BASE_CONFIG = assignment.CONFIG.with_name("four_stream_theta_normal_replay_v1.yaml")
CONFIG = assignment.CONFIG.with_name("four_stream_theta_normal_replay_v2.yaml")
ARMS = ("historical",) + assignment.ARMS


def recipe(version=2):
    cfg = yaml.safe_load(BASE_CONFIG.read_text())
    if (cfg["schema"] != "four_stream_theta_normal_replay_v1" or tuple(cfg["parents"]) != assignment.local.PARENTS
            or tuple(cfg["tasks"]) != assignment.TASKS or cfg["batch"] != 24
            or cfg["permitted_split_scope"] != ["train", "validation"]
            or assignment.ROOT / cfg["owner"] != assignment.ROOT / "experiments/scripts/four_stream_theta_normal.py"):
        raise ValueError("normal encoding replay must match the fixed portability recipe")
    if version == 1:
        return dict(cfg, mha_fastpath=dict(historical_eeg=False, stock_hb=False, assignment_eeg=False))
    if version != 2:
        raise ValueError("unregistered normal replay recipe version")
    revised = yaml.safe_load(CONFIG.read_text())
    expected = dict(historical_eeg=True, stock_hb=True, assignment_eeg=False)
    if (revised["schema"] != "four_stream_theta_normal_replay_v2" or assignment.ROOT / revised["extends"] != BASE_CONFIG
            or revised["owner"] != cfg["owner"] or revised["batch"] != cfg["batch"] or revised["mha_fastpath"] != expected):
        raise ValueError("normal replay must independently bind both modalities' evaluation backends")
    return dict(cfg, **revised)


def hard_words(net, signal):
    leaves = assignment.local.hard_emit(net, signal.flatten(0, 1))
    return torch.stack([leaves[name].reshape(len(signal), 4, 15) for name in ("S", "O")], dim=1)


@torch.inference_mode()
def emit_four_ids(model, state, ledger, eeg, hb, device, *, version=2):
    """Return native-order hard words without loading any split or accessing labels."""
    spec = recipe(version)
    size = len(ledger)
    if (len(set(ledger.split)) != 1 or not ledger.split.isin(spec["permitted_split_scope"]).all()
            or not ledger.id.is_unique or set(ledger.task) != set(spec["tasks"])
            or eeg.shape != (size, 4, 15, 400) or hb.shape != (size, 4, 15, 40)
            or eeg.dtype != torch.float32 or hb.dtype != torch.float32
            or not all(value.isfinite().all() for value in (eeg, hb))
            or model.training or state["fold"] != "all_train" or state["assignment"] != assignment.contract()["assignment"]):
        raise ValueError("expected one fully staged, allowed split and an unchanged full-trained R10 encoder")
    encoder, optical = model.nets
    if encoder.training or optical.training:
        raise ValueError("paired encoders must be in evaluation mode")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if any(next(net.parameters()).device != device for net in (encoder, optical)):
        raise ValueError("stage the model on the frozen inference device before encoding")
    output = {arm: np.empty((size, 4, 4, 15), dtype=np.uint16) for arm in ARMS}
    before = torch.backends.mha.get_fastpath_enabled()
    backend = spec["mha_fastpath"]
    try:
        for task in spec["tasks"]:
            rows = np.flatnonzero(ledger.task.eq(task))
            for chunk in range(0, len(rows), spec["batch"]):
                current = rows[chunk:chunk + spec["batch"]]
                e, h = eeg[current].to(device), hb[current].to(device)
                torch.backends.mha.set_fastpath_enabled(backend["stock_hb"])
                optical_ids = hard_words(optical, h)
                torch.backends.mha.set_fastpath_enabled(backend["historical_eeg"])
                historical = hard_words(encoder, e)
                torch.backends.mha.set_fastpath_enabled(backend["assignment_eeg"])
                eeg_ids, _ = assignment.infer_arms(encoder, state, task, e, ledger.id.iloc[current].to_numpy())
                eeg_ids["historical"] = historical
                for arm, ids in eeg_ids.items():
                    output[arm][current] = torch.cat((ids, optical_ids), dim=1).cpu().numpy().astype(np.uint16)
    finally:
        torch.backends.mha.set_fastpath_enabled(before)
    anchor = output["historical"][:, 2:]
    if any(not np.array_equal(anchor, words[:, 2:]) for words in output.values()):
        raise ValueError("normal replay must share fresh Hb IDs for every method")
    return output


def recipe_identity(version=2):
    spec = recipe(version)
    return {"protocol_sha256": file_sha256(BASE_CONFIG if version == 1 else CONFIG),
            "implementation_sha256": file_sha256(__file__), "mha_fastpath": spec["mha_fastpath"],
            "operator_sha256": file_sha256(assignment.assign.__code__.co_filename), "batch": spec["batch"], "version": version}
