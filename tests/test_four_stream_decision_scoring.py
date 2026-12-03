"""Synthetic checks for person-level selection and saved decision logits."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
    import score_four_stream_decision
    return score_four_stream_decision


def test_monitor_selection_uses_matching_held_people_and_fixed_priority(scorer):
    held = pd.DataFrame([
        dict(task=task, arm=arm, epoch=epoch, dataset=task, subject=person, events=count,
             scope="held_training_person", output="fused", ba=ba, nll=.4)
        for task in scorer.TASKS
        for person, count in (("one", 2), ("two", 16))
        for arm, ba in zip(scorer.A_ARMS, (.501, .506, .505, .503), strict=True)
        for epoch in scorer.LANDMARKS
    ])
    train = held.assign(scope="fit_training_person", ba=.0)
    dev = held.assign(scope="validation", ba=1.0)
    scores = pd.concat([held, train, dev], ignore_index=True)
    answer = scorer.monitor_choice(scores, scorer.A_ARMS)
    assert answer["selected"] == "baseline"
    assert len(answer["per_task"]) == 2 * len(scorer.A_ARMS)
    changed = scores.loc[~(scores.task.eq("wg") & scores.arm.eq("wide") & scores.subject.eq("two")
                           & scores.epoch.eq(8) & scores.scope.eq("held_training_person"))]
    with pytest.raises(ValueError, match="folds, epochs, or event counts"):
        scorer.monitor_choice(changed, scorer.A_ARMS)


def test_class_balanced_nll_confusion_and_fixed_logit_fusion(scorer):
    task = "mental_arithmetic"
    labels = np.asarray(scorer.downstream.TASK_LABELS[task])
    events = pd.DataFrame([
        dict(task=task, dataset="d", subject="p", record="r", event=i, id=f"d/p/{i}", condition=truth)
        for i, truth in enumerate(("BL", "BL", "MA"))
    ])
    logits = pd.DataFrame({"logit_0": [2., 2., 2.], "logit_1": [0., 0., 0.]})
    logits_hb = logits.iloc[:, ::-1].set_axis(logits.columns, axis=1)
    heads = {"eeg": logits, "hb": logits_hb, "fused": (logits + logits_hb) / 2}
    predictions = []
    for name, z in heads.items():
        p = softmax(z.to_numpy(), axis=1)
        predictions.append(pd.concat([events, z], axis=1).assign(
            output=name, split="validation", prediction=labels[p.argmax(1)],
            prob_0=p[:, 0], prob_1=p[:, 1]))
    frame = pd.concat(predictions, ignore_index=True)
    checked = scorer.validation_probabilities(frame, task)
    score, table = scorer.score_variant(checked.loc[checked.output.eq("eeg")], events, task)
    assert score.ba.iloc[0] == .5
    assert score.nll.iloc[0] == pytest.approx(-np.log(frame.prob_0.iloc[0]) + 1.)
    assert dict(zip(zip(table.condition, table.prediction, strict=True), table.events, strict=True)) == {
        ("BL", "BL"): 2, ("BL", "MA"): 0, ("MA", "BL"): 1, ("MA", "MA"): 0,
    }
    errors = scorer.decision_errors(checked, task)
    assert errors.heads_disagree.iloc[0] == 3
    assert errors.fused_loses_hb.iloc[0] == 1
    changed = frame.copy()
    changed.loc[changed.output.eq("fused"), "logit_0"] = .1
    with pytest.raises(ValueError, match="mean of the two heads"):
        scorer.validation_probabilities(changed, task)


def test_matched_draws_reject_exposure_changes_within_split_and_support(scorer):
    register = pd.DataFrame([
        dict(parent="original", role="candidate", arm=arm, seed=1201, scope="complete",
             family="supervised", fit_status="completed", design='{"pairing":"matched"}')
        for arm in ("baseline", "fusion")
    ])
    draws = register[["parent", "role", "arm", "seed", "scope"]].rename(columns={"scope": "fit_scope"}).assign(
        task="mental_arithmetic", epoch=1, draws=723, exact_draw_ids_sha256="paired")
    assert scorer.draw_match(draws, register).jobs.iloc[0] == 2
    draws.loc[draws.arm.eq("fusion"), "exact_draw_ids_sha256"] = "changed"
    with pytest.raises(ValueError, match="identical draw"):
        scorer.draw_match(draws, register)


def test_transfer_followup_reuses_baseline_and_registers_only_wide(scorer, monkeypatch, tmp_path):
    monkeypatch.setattr(scorer, "ROOT", tmp_path)
    monkeypatch.setattr(scorer, "RUN", tmp_path)
    original = tmp_path / "transfer"
    supplement = original / "wide_supplement_v1"
    plan = dict(arms=["baseline", "fusion"], seed=1201, supervised_epochs=8)
    scorer.save_json(original / "plan.json", plan)

    def register_fit(folder, arm):
        output = folder / "fits" / arm
        output.mkdir(parents=True)
        checkpoint = output / "model.pt"
        checkpoint.write_bytes(arm.encode())
        digest = scorer.file_sha256(checkpoint)
        scorer.save_json(output / "fit.json", dict(
            status="completed", epochs=8, checkpoint_sha256=digest,
            identity=dict(arm=arm, scope="source_only",
                          transfer_plan_sha256=scorer.file_sha256(folder / "plan.json"))))
        return digest

    baseline = register_fit(original, "baseline")
    register_fit(original, "fusion")
    followup = dict(plan, arms=["baseline", "wide"], original_baseline_checkpoint_sha256=baseline,
                    original_transfer_plan_sha256=scorer.file_sha256(original / "plan.json"))
    path = supplement / "plan.json"
    scorer.save_json(path, followup)
    wide = register_fit(supplement, "wide")
    summary = dict(status="completed", plan_sha256=scorer.file_sha256(path),
                   checkpoint_sha256={"baseline": baseline, "wide": wide})
    scorer.save_json(supplement / "summary.json", summary)
    rows = scorer.register_extensions()
    assert [row["arm"] for row in rows] == ["baseline", "fusion", "wide"]
    assert rows[-1]["score_status"] == "completed"
    summary["checkpoint_sha256"]["baseline"] = wide
    scorer.save_json(supplement / "summary.json", summary)
    with pytest.raises(ValueError, match="changed the source baseline"):
        scorer.register_extensions()
