import copy
import re

import pytest

from src.utils.project_state import (
    DEFAULT_REGISTRY,
    ProjectStateError,
    current_records,
    current_snapshot,
    load_registry,
    render_agent_summary,
    render_readme_block,
    render_status_markdown,
    validate_registry,
)


def _registry():
    return load_registry(DEFAULT_REGISTRY)


def _sample_registry():
    """Small self-contained fixture for registry schema and lifecycle rules."""
    return {
        "schema": "research_state_registry_v1",
        "updated_at": "2026-12-10T10:00:00+08:00",
        "tracks": [
            {
                "id": "main",
                "label": "主研究线",
                "order": 0,
                "headline_entity": "main.program",
            },
            {
                "id": "legacy",
                "label": "历史归档",
                "order": 1,
                "headline_entity": "legacy.campaign",
            },
        ],
        "evidence": [
            {
                "id": "e.plan",
                "label": "实验计划",
                "path": "docs/EXPERIMENT_PLAN.md",
                "role": "protocol",
            },
            {
                "id": "e.result",
                "label": "结果摘要",
                "path": "experiments/RESULTS_INDEX.md",
                "role": "result_summary",
            },
            {
                "id": "e.decision",
                "label": "阶段决定",
                "path": "docs/METHOD_RATIONALE.md",
                "role": "decision",
            },
        ],
        "records": [
            {
                "state_id": "main.program@2026-12-01.initial",
                "entity": "main.program",
                "label": "当前主线",
                "track": "main",
                "order": 0,
                "entity_kind": "project",
                "execution": "planned",
                "scientific_verdict": "unreviewed",
                "analysis_intent": "exploratory",
                "summary": "初始计划。",
                "evidence_ids": ["e.plan"],
                "updated_at": "2026-12-01",
                "headline": True,
            },
            {
                "state_id": "main.program@2026-12-10.active",
                "entity": "main.program",
                "label": "当前主线",
                "track": "main",
                "order": 0,
                "entity_kind": "project",
                "execution": "planned",
                "scientific_verdict": "unreviewed",
                "analysis_intent": "exploratory",
                "summary": "当前路线讨论中。",
                "evidence_ids": ["e.plan"],
                "supersedes": ["main.program@2026-12-01.initial"],
                "updated_at": "2026-12-10",
                "next_step": "确定下一阶段实验合同。",
                "headline": True,
            },
            {
                "state_id": "main.abandoned_item@2026-08-25.dropped",
                "entity": "main.abandoned_item",
                "label": "废弃支路",
                "track": "main",
                "order": 1,
                "entity_kind": "experiment",
                "execution": "abandoned",
                "scientific_verdict": "unreviewed",
                "analysis_intent": "exploratory",
                "summary": "旧支路已废弃。",
                "evidence_ids": ["e.decision"],
                "updated_at": "2026-08-25",
                "headline": False,
            },
            {
                "state_id": "legacy.campaign@2026-08-25.stopped",
                "entity": "legacy.campaign",
                "label": "历史对比汇总",
                "track": "legacy",
                "order": 0,
                "entity_kind": "aggregate",
                "execution": "stopped",
                "scientific_verdict": "mixed",
                "analysis_intent": "confirmatory",
                "summary": "历史对比已停止，保留混合结论。",
                "evidence_ids": ["e.result", "e.decision"],
                "progress": {"completed": 10, "total": 10, "unit": "cells"},
                "outcome_counts": {"passed": 6, "rejected": 4},
                "updated_at": "2026-08-25",
                "headline": True,
            },
        ],
    }


def _materialize_evidence(registry, root):
    for source in registry["evidence"]:
        path = root / source["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Test-only evidence-link placeholder.\n", encoding="utf-8")
    return root


@pytest.fixture
def registry_repo(tmp_path):
    """Exercise link/schema rules for the live repository registry."""
    return _materialize_evidence(_registry(), tmp_path)


@pytest.fixture
def sample_repo(tmp_path):
    """Exercise schema and lifecycle invariants on a small synthetic fixture."""
    return _materialize_evidence(_sample_registry(), tmp_path)


def _current_by_entity(registry):
    return {record["entity"]: record for record in current_records(registry)}


def test_current_registry_is_lightweight_and_views_are_readable(registry_repo):
    registry = _registry()
    validate_registry(registry, repo_root=registry_repo)

    # Keep the live registry compact and free of superseded bloat.
    assert len(registry["records"]) <= 25
    assert len(registry["records"]) == len(current_records(registry))

    status = render_status_markdown(registry, repo_root=registry_repo)
    assert "| Item | Status | Conclusion | Evidence | Next | Updated |" in status
    assert "## Evidence registry" not in status

    terminal_rows = [
        line
        for line in status.splitlines()
        if line.startswith("| ")
        and line.count("|") >= 7
        and ("已停止（此前已完成）" in line or "已废弃（未完成且不再开展）" in line)
    ]
    assert terminal_rows
    assert all(re.search(r"\| — \| \d{4}-\d{2}-\d{2} \|$", line) for line in terminal_rows)

    readme = render_readme_block(registry)
    current = _current_by_entity(registry)
    for track in registry["tracks"]:
        headline = current[track["headline_entity"]]
        assert f"**{track['label']}**（{headline['label']}）" in readme
        assert headline["summary"] in readme

    snapshot = current_snapshot(registry)
    assert snapshot["status_axes"] == ["execution", "scientific_verdict"]
    assert {source["id"] for source in snapshot["evidence"]} == {
        evidence_id
        for record in snapshot["records"]
        for evidence_id in record["evidence_ids"]
    }
    assert all(
        not record.get("next_step")
        for record in current.values()
        if record["execution"] in {"stopped", "abandoned"}
    )


@pytest.mark.parametrize(
    "execution,next_step,visible",
    [
        ("running", "Synthetic next action.", True),
        ("planned", "Synthetic next action.", True),
        ("blocked", "Synthetic next action.", True),
        ("running", None, False),
        ("completed", "Synthetic next action.", False),
        ("stopped", None, False),
        ("abandoned", None, False),
    ],
)
def test_readme_next_steps_follow_the_fixture_lifecycle(execution, next_step, visible):
    registry = _sample_registry()
    current = _current_by_entity(registry)
    for track in registry["tracks"]:
        current[track["headline_entity"]]["next_step"] = None
    headline = current[registry["tracks"][0]["headline_entity"]]
    headline.update(execution=execution, next_step=next_step)

    readme = render_readme_block(registry)
    assert ("### Next steps" in readme) is visible
    if next_step:
        assert (next_step in readme) is visible


def test_registry_does_not_scan_authorization_names_recursively(sample_repo):
    registry = _sample_registry()
    campaign = _current_by_entity(registry)["legacy.campaign"]
    campaign["outcome_counts"]["authorization_status"] = 1

    validate_registry(registry, repo_root=sample_repo)


def test_registry_rejects_scientific_verdict_before_execution(sample_repo):
    registry = _sample_registry()
    record = _current_by_entity(registry)["main.program"]
    record["scientific_verdict"] = "qualified"

    with pytest.raises(ProjectStateError, match="planned work cannot"):
        validate_registry(registry, repo_root=sample_repo)


def test_registry_rejects_scientific_verdict_for_abandoned_work(sample_repo):
    registry = _sample_registry()
    record = _current_by_entity(registry)["main.abandoned_item"]
    record["scientific_verdict"] = "qualified"

    with pytest.raises(ProjectStateError, match="abandoned work cannot"):
        validate_registry(registry, repo_root=sample_repo)


def test_stopped_work_requires_complete_progress_and_no_next_step(sample_repo):
    registry = _sample_registry()
    record = _current_by_entity(registry)["legacy.campaign"]
    record["progress"]["completed"] -= 1

    with pytest.raises(ProjectStateError, match="stopped execution requires completed == total"):
        validate_registry(registry, repo_root=sample_repo)

    record["progress"]["completed"] += 1
    record["next_step"] = "旧队列"
    with pytest.raises(ProjectStateError, match="stopped execution cannot carry next_step"):
        validate_registry(registry, repo_root=sample_repo)


def test_registry_rejects_mixed_verdict_without_mixed_outcomes(sample_repo):
    registry = _sample_registry()
    campaign = _current_by_entity(registry)["legacy.campaign"]
    campaign["outcome_counts"] = {"passed": 10}

    with pytest.raises(ProjectStateError, match="two non-zero outcome counts"):
        validate_registry(registry, repo_root=sample_repo)


def test_registry_accepts_a_date_only_snapshot_timestamp(sample_repo):
    registry = _sample_registry()
    registry["updated_at"] = "2026-12-10"

    validate_registry(registry, repo_root=sample_repo)


def test_evidence_entries_use_path_only():
    assert all(
        set(source) == {"id", "label", "path", "role"}
        for source in _registry()["evidence"]
    )


def test_registry_rejects_missing_evidence(registry_repo):
    registry = _registry()
    (registry_repo / registry["evidence"][0]["path"]).unlink()

    with pytest.raises(ProjectStateError, match="evidence file is missing"):
        validate_registry(registry, repo_root=registry_repo)


def test_current_record_can_be_updated_in_place_without_supersedes(sample_repo):
    registry = _sample_registry()
    record = _current_by_entity(registry)["main.program"]
    registry["records"] = [
        row for row in registry["records"]
        if row["entity"] != record["entity"] or row is record
    ]
    record["summary"] = "状态摘要可在当前记录中直接更新。"
    record.pop("supersedes", None)
    record.pop("depends_on", None)

    validate_registry(registry, repo_root=sample_repo)


def test_effective_snapshot_timestamp_follows_a_current_record_update(sample_repo):
    registry = _sample_registry()
    record = _current_by_entity(registry)["main.abandoned_item"]
    record["updated_at"] = "2099-09-01"

    validate_registry(registry, repo_root=sample_repo)
    assert current_snapshot(registry)["updated_at"] == "2099-09-01"
    assert "updated_at=2099-09-01" in render_agent_summary(registry)
    assert "_Registry snapshot: `2099-09-01`" in render_status_markdown(
        registry, repo_root=sample_repo
    )


def test_superseding_record_replaces_exactly_one_current_state(sample_repo):
    registry = _sample_registry()
    previous = _current_by_entity(registry)["main.abandoned_item"]
    replacement = copy.deepcopy(previous)
    replacement.update(
        {
            "state_id": "main.abandoned_item@2026-08-26.reviewed",
            "supersedes": [previous["state_id"]],
            "updated_at": "2026-08-26T09:00:00+08:00",
        }
    )
    registry["records"].append(replacement)
    registry["updated_at"] = replacement["updated_at"]

    validate_registry(registry, repo_root=sample_repo)
    current = _current_by_entity(registry)
    assert current["main.abandoned_item"]["state_id"] == replacement["state_id"]


def test_optional_supersedes_cannot_replace_a_newer_snapshot_with_an_older_one(sample_repo):
    registry = _sample_registry()
    previous = _current_by_entity(registry)["main.abandoned_item"]
    replacement = copy.deepcopy(previous)
    replacement.update(
        {
            "state_id": "main.abandoned_item@2020-01-01.backfill",
            "supersedes": [previous["state_id"]],
            "updated_at": "2020-01-01",
        }
    )
    registry["records"].append(replacement)

    with pytest.raises(ProjectStateError, match="newer than superseded"):
        validate_registry(registry, repo_root=sample_repo)


def test_registry_rejects_supersedes_cycle_and_missing_current_state(sample_repo):
    registry = _sample_registry()
    first = _current_by_entity(registry)["main.abandoned_item"]
    second = copy.deepcopy(first)
    second.update(
        {
            "state_id": "main.abandoned_item@2026-08-26.revision",
            "supersedes": [first["state_id"]],
            "updated_at": "2026-08-26T09:00:00+08:00",
        }
    )
    first["supersedes"] = [second["state_id"]]
    registry["records"].append(second)
    registry["updated_at"] = second["updated_at"]

    with pytest.raises(ProjectStateError, match="newer than superseded|cycle|current state"):
        validate_registry(registry, repo_root=sample_repo)


def test_agent_summary_has_only_the_two_status_axes():
    summary = render_agent_summary(_registry())

    assert "status_axes=execution,scientific_verdict" in summary
    assert "main.program" in summary
    assert "authorization" not in summary
    assert "authorized" not in summary
