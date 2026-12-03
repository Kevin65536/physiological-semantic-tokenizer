import json
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))

import train_four_stream_dynamics as trainer


def test_auxiliary_modality_assignment_preserves_both_task_heads():
    heads = nn.ModuleList((nn.Linear(2, 1, bias=False), nn.Linear(2, 2, bias=False)))
    for head in heads:
        nn.init.zeros_(head.weight)
    projected = (torch.zeros(2, 4, 15, 2), torch.zeros(2, 4, 15, 2))
    target = torch.ones(2, 4, 15, 3)
    target[..., 1:] = 2.0

    def losses(task):
        return [trainer.auxiliary_loss(heads, projected, target, task, mode).item()
                for mode in ("both", "focused", "swapped")]

    assert losses("mental_arithmetic") == [2.5, 4.0, 1.0]
    assert losses("wg") == [2.5, 1.0, 4.0]


def test_development_freeze_checks_exact_job_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "RUN", tmp_path)
    path = tmp_path / "final_freeze.json"
    reader = dict(phase_config="versions/phase.yaml", phase_config_sha256="frozen-phase",
                  reader_sources={"src/model.py": "source"})
    job = dict(parent="original", arm="dynamic8", seed=1201, epoch=2,
               tag="local", local_tokenizer="relative/export", tokenizer_sha256="tokenizer", **reader)
    plan = dict(base_config_sha256=trainer.file_sha256(trainer.CONFIG),
                trainer_sha256=trainer.file_sha256(trainer.__file__), jobs=[job])
    path.write_text(json.dumps(plan))
    arguments = ("original", "dynamic8", 1201, 2, "local", "relative/export")
    assert trainer.frozen_development(*arguments, reader) == (
        "tokenizer", {"development_plan_sha256": trainer.file_sha256(path)},
    )
    with pytest.raises(ValueError, match="exact parent"):
        trainer.frozen_development(*arguments[:2], 1217, *arguments[3:], reader)
    with pytest.raises(ValueError, match="different tokenizer"):
        trainer.frozen_development(*arguments[:-1], "other", reader)
    with pytest.raises(ValueError, match="phase_config_sha256"):
        trainer.frozen_development(*arguments, dict(reader, phase_config_sha256="changed"))
    with pytest.raises(ValueError, match="reader_sources"):
        trainer.frozen_development(*arguments, dict(reader, reader_sources={"src/model.py": "changed"}))
    plan["trainer_sha256"] = "changed"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="reader implementation"):
        trainer.frozen_development(*arguments, reader)


def test_deployment_proof_uses_contract_metadata_without_loading_panel(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("proof construction opened the data panel")

    monkeypatch.setattr(trainer.decision, "load_panel", deny)
    phase = trainer.CONFIG.with_name("four_stream_dynamics_historical_deploy_v1.yaml")
    proof = trainer.deployment_proof("historical_baseline8", "original", phase)
    assert proof["phase_config_sha256"] == trainer.file_sha256(phase)
    assert proof["phase_arm_owner"]["path"].endswith("four_stream_dynamics_historical_v1.yaml")
    assert proof["reader_sources"]["experiments/scripts/train_four_stream_dynamics.py"] == trainer.file_sha256(trainer.__file__)


def test_complete_training_preflight_rejects_even_one_validation_row():
    from fit_four_stream_assignment_full_reader import contract, training_support

    spec, _, _, _, _ = contract()
    assert spec["scope"]["splits"] == ["train"]
    ledger = pd.DataFrame([
        dict(id=f"{task}_{label}", task=task, condition=label, split="train", dataset="fixture", subject="P1")
        for task, labels in trainer.ordered.TASKS.items()
        for label in labels
    ])
    assert {task: len(rows) for task, rows in training_support((ledger,)).items()} == {
        task: 2 for task in trainer.TASKS
    }
    ledger.loc[0, "split"] = "validation"
    with pytest.raises(ValueError, match="only unique admitted training events"):
        training_support((ledger,))
