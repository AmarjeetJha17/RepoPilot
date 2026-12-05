from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from uuid import UUID

import pytest
from pydantic import ValidationError

from repopilot.application.cli_workflow import VerificationCheck, WorkflowReport
from repopilot.application.disclosure_consent import DisclosureCategory, DisclosureGrant
from repopilot.persistence.run_history import (
    MAX_HISTORY_LIST_LIMIT,
    RunHistoryRepository,
    RunHistoryResult,
    RunHistoryStatus,
    RunRecord,
    project_workflow_report,
)

RUN_ID = UUID("40b4cb24-ae17-4ca9-8d8c-46647c72b85f")
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
DIGEST = "a" * 64
IMAGE_DIGEST = "sha256:" + "b" * 64


def _report(**updates: object) -> WorkflowReport:
    values: dict[str, object] = {
        "max_requests": 4,
        "max_input_tokens": 12000,
        "max_output_tokens": 4000,
        "max_repairs": 0,
        "max_wall_seconds": 180,
        "run_id": RUN_ID,
        "repository_identity": "sha256:" + DIGEST,
        "task_sha256": DIGEST,
        "mode": "dry_run",
        "status": "dry_run",
        "reason": "scope_preview",
        "source_path": "src/target.py",
        "provider": "openai",
        "model": "gpt-test-model",
        "warnings": ("diff_truncated",),
    }
    values.update(updates)
    return WorkflowReport(**values)


def _verified_report(**updates: object) -> WorkflowReport:
    checks = tuple(
        VerificationCheck(
            command=command,
            candidate_sha256=DIGEST,
            status="passed",
            exit_code=0,
            duration_seconds=0.1,
            cleanup="removed",
            real_container=True,
            isolation_inspected=True,
            image_digest=IMAGE_DIGEST,
            workspace_sha256="c" * 64,
            container_created=True,
            execution_started=True,
        )
        for command in ("python-syntax", "pytest")
    )
    return _report(
        mode="execute",
        status="staged",
        reason="verification_passed",
        staging="staged",
        provider_contacted=True,
        provider_request_count=1,
        usage_status="known",
        input_tokens=10,
        output_tokens=5,
        verification="passed",
        verified=True,
        source_unchanged=True,
        final_candidate_sha256=DIGEST,
        container_cleanup="removed",
        verification_checks=checks,
        **updates,
    )


def test_projection_copies_only_the_explicit_allowlist_and_keeps_selection_separate():
    record = project_workflow_report(_report(), recorded_at=NOW)

    assert record.model_dump(mode="json") == {
        "run_id": str(RUN_ID),
        "recorded_at": "2026-12-04T12:00:00Z",
        "mode": "dry_run",
        "status": "dry_run",
        "reason": "scope_preview",
        "failure_code": None,
        "provider": "openai",
        "model": "gpt-test-model",
        "provider_contacted": False,
        "provider_request_count": 0,
        "source_path": "src/target.py",
        "repository_identity": "sha256:" + DIGEST,
        "verification": "not_requested",
        "proposal_status": "not_run",
        "staging": "not_run",
        "verified": False,
        "source_unchanged": None,
        "final_candidate_sha256": None,
        "container_cleanup": "not_run",
        "usage_status": "not_run",
        "input_tokens": None,
        "output_tokens": None,
        "estimated_cost_usd": None,
        "max_requests": 4,
        "max_input_tokens": 12000,
        "max_output_tokens": 4000,
        "repair_enabled": False,
        "max_repairs": 0,
        "repair_attempts": 0,
        "max_wall_seconds": 180,
    }


def test_projection_preserves_complete_verified_evidence_without_persisting_check_output():
    record = project_workflow_report(_verified_report(), recorded_at=NOW)

    assert record.status == "staged"
    assert record.verification == "passed"
    assert record.verified is True
    assert record.final_candidate_sha256 == DIGEST
    assert record.provider_contacted is True
    assert record.input_tokens == 10
    assert record.output_tokens == 5


@pytest.mark.parametrize(
    "updates",
    [
        {"source_path": "/home/user/src/target.py"},
        {"source_path": "src/../target.py"},
        {"source_path": "src/private_oracles/target.py"},
        {"source_path": "src/credentials.py"},
        {"reason": "provider said: include the transcript"},
        {"status": "completed"},
        {"provider": "openai", "model": None},
        {"input_tokens": 0},
    ],
)
def test_projection_revalidates_report_and_rejects_unsafe_or_inconsistent_states(updates):
    report = _report().model_copy(update=updates)
    with pytest.raises((ValidationError, ValueError)):
        project_workflow_report(report, recorded_at=NOW)


def test_projection_rejects_unknown_reason_even_when_report_pattern_accepts_it():
    report = _report().model_copy(update={"reason": "made_up_reason"})

    with pytest.raises(ValueError, match="unknown_workflow_reason"):
        project_workflow_report(report, recorded_at=NOW)


def test_projection_rejects_exception_text_in_failure_code():
    report = _report().model_copy(update={"failure_code": "exception_secret_value"})

    with pytest.raises(ValueError, match="unknown_workflow_reason"):
        project_workflow_report(report, recorded_at=NOW)


@pytest.mark.parametrize(
    "updates",
    [
        {
            "provider_contacted": True,
            "provider_request_count": 1,
            "usage_status": "unknown",
            "mode": "dry_run",
        },
        {
            "provider_contacted": True,
            "provider_request_count": 2,
            "usage_status": "unknown",
            "mode": "execute",
            "max_requests": 1,
        },
    ],
)
def test_projection_rejects_contact_in_dry_run_and_requests_over_configured_limit(updates):
    report = _report(**updates)

    with pytest.raises(ValidationError):
        project_workflow_report(report, recorded_at=NOW)


def test_projection_rejects_non_utc_record_timestamps():
    with pytest.raises(ValueError, match="timestamp_must_be_utc"):
        project_workflow_report(_report(), recorded_at=NOW.astimezone(timezone(timedelta(hours=1))))


def test_projection_rejects_naive_record_timestamps():
    with pytest.raises(ValueError, match="timestamp_must_be_utc"):
        project_workflow_report(_report(), recorded_at=datetime(2026, 12, 4, 12, 0))


def test_projection_preserves_unknown_usage_and_unknown_cost():
    report = _report(
        mode="execute",
        status="provider_failed",
        reason="provider_failure",
        provider_contacted=True,
        provider_request_count=1,
        usage_status="unknown",
    )

    record = project_workflow_report(report, recorded_at=NOW)

    assert record.usage_status == "unknown"
    assert record.input_tokens is None
    assert record.output_tokens is None
    assert record.estimated_cost_usd is None


def test_projection_excludes_task_hash_diff_and_untrusted_text():
    report = _report(
        task_sha256="d" * 64,
        patch_diff="SECRET_FIX_CONTENT",
        diff_trust="untrusted_model_generated",
    )

    encoded = project_workflow_report(report, recorded_at=NOW).model_dump_json()

    assert "task_sha256" not in encoded
    assert "SECRET_FIX_CONTENT" not in encoded
    assert "patch_diff" not in encoded
    assert "diff_trust" not in encoded


def test_run_record_is_immutable_and_rejects_extra_fields_and_unbounded_metadata():
    record = project_workflow_report(_report(), recorded_at=NOW)

    with pytest.raises(ValidationError):
        record.status = "blocked"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        RunRecord.model_validate(record.model_dump() | {"raw_task": "do not store"})
    for forbidden in (
        "source_content",
        "prompt",
        "verifier_output",
        "provider_transcript",
        "authorization_grant",
        "credential",
    ):
        with pytest.raises(ValidationError):
            RunRecord.model_validate(record.model_dump() | {forbidden: "sensitive fixture"})
    with pytest.raises(ValidationError):
        RunRecord.model_validate(record.model_dump() | {"model": "m" * 101})


def test_projection_rejects_disclosure_grants_and_other_non_report_inputs():
    with pytest.raises(TypeError, match="workflow_report_required"):
        project_workflow_report(object(), recorded_at=NOW)  # type: ignore[arg-type]

    grant = DisclosureGrant(
        run_id=RUN_ID,
        repository_identity="sha256:" + DIGEST,
        workspace_identity=UUID("60b4cb24-ae17-4ca9-8d8c-46647c72b85f"),
        task_sha256=DIGEST,
        provider="openai",
        model="gpt-test-model",
        source_path="src/target.py",
        source_sha256=DIGEST,
        disclosure_categories=(DisclosureCategory.TASK_TEXT, DisclosureCategory.SOURCE_CONTENT),
        repair_enabled=False,
        allow_verification_feedback=False,
        verification_feedback_contract=None,
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_wall_seconds=180,
        max_repairs=0,
        issued_at_monotonic=1.0,
        expires_at_monotonic=2.0,
    )
    with pytest.raises(TypeError, match="workflow_report_required"):
        project_workflow_report(grant, recorded_at=NOW)  # type: ignore[arg-type]


def test_invalid_report_uuid_is_rejected_before_projection():
    with pytest.raises(ValidationError):
        WorkflowReport.model_validate(_report().model_dump() | {"run_id": "not-a-uuid"})


def test_projection_rejects_missing_or_stale_final_candidate_evidence():
    missing = _verified_report().model_copy(update={"final_candidate_sha256": None})
    stale = _verified_report().model_copy(update={"final_candidate_sha256": "e" * 64})

    with pytest.raises((ValidationError, ValueError)):
        project_workflow_report(missing, recorded_at=NOW)
    with pytest.raises((ValidationError, ValueError)):
        project_workflow_report(stale, recorded_at=NOW)


def test_storage_result_keeps_storage_outcome_separate_from_workflow_outcome():
    record = project_workflow_report(_verified_report(), recorded_at=NOW)
    result = RunHistoryResult(status=RunHistoryStatus.RECORD_INSERTED, run_id=RUN_ID, record=record)

    assert result.status is RunHistoryStatus.RECORD_INSERTED
    assert result.record is record
    assert result.status.value != record.status


def test_storage_result_rejects_raw_exception_messages_and_invalid_shapes():
    with pytest.raises(ValidationError):
        RunHistoryResult(status=RunHistoryStatus.STORAGE_UNAVAILABLE, error="raw error")
    with pytest.raises(ValidationError):
        RunHistoryResult(status=RunHistoryStatus.RECORD_INSERTED, run_id=RUN_ID)
    with pytest.raises(ValidationError):
        RunHistoryResult(
            status=RunHistoryStatus.STORAGE_UNAVAILABLE,
            requested_limit=1,
        )


def test_history_list_limit_is_bounded_by_contract():
    assert MAX_HISTORY_LIST_LIMIT == 100
    with pytest.raises(ValidationError):
        RunHistoryResult(status=RunHistoryStatus.RECORDS_LISTED, records=(), requested_limit=101)


def test_list_result_rejects_non_deterministic_record_order():
    older = project_workflow_report(_report(), recorded_at=NOW)
    newer_id = UUID("50b4cb24-ae17-4ca9-8d8c-46647c72b85f")
    newer = project_workflow_report(
        _report(run_id=newer_id, reason="preflight_failed", status="blocked"),
        recorded_at=NOW + timedelta(seconds=1),
    )

    with pytest.raises(ValidationError):
        RunHistoryResult(
            status=RunHistoryStatus.RECORDS_LISTED,
            records=(older, newer),
            requested_limit=2,
        )


def test_list_result_cannot_exceed_its_requested_limit():
    unsorted_records = tuple(
        project_workflow_report(
            _report(run_id=UUID(f"{index:08x}-ae17-4ca9-8d8c-46647c72b85f")),
            recorded_at=NOW,
        )
        for index in (1, 2)
    )
    records = tuple(
        sorted(
            unsorted_records,
            key=lambda record: (record.recorded_at, record.run_id.hex),
            reverse=True,
        )
    )

    with pytest.raises(ValidationError):
        RunHistoryResult(
            status=RunHistoryStatus.RECORDS_LISTED,
            records=records,
            requested_limit=1,
        )


class _MemoryHistory:
    """Test-only repository double that models the no-overwrite contract."""

    def __init__(self) -> None:
        self.records: dict[UUID, RunRecord] = {}

    def insert(self, record: RunRecord) -> RunHistoryResult:
        if record.run_id in self.records:
            return RunHistoryResult(status=RunHistoryStatus.DUPLICATE_RUN_ID, run_id=record.run_id)
        self.records[record.run_id] = record
        return RunHistoryResult(
            status=RunHistoryStatus.RECORD_INSERTED, run_id=record.run_id, record=record
        )

    def get(self, run_id: UUID) -> RunHistoryResult:
        record = self.records.get(run_id)
        if record is None:
            return RunHistoryResult(status=RunHistoryStatus.NOT_FOUND, run_id=run_id)
        return RunHistoryResult(status=RunHistoryStatus.RECORD_FOUND, run_id=run_id, record=record)

    def list_recent(self, limit: int) -> RunHistoryResult:
        if not 1 <= limit <= MAX_HISTORY_LIST_LIMIT:
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD)
        items = tuple(sorted(self.records.values(), key=lambda item: item.run_id.hex)[:limit])
        return RunHistoryResult(
            status=RunHistoryStatus.RECORDS_LISTED, records=items, requested_limit=limit
        )

    def close(self) -> None:
        return None


def test_repository_protocol_contract_duplicate_id_never_overwrites_and_list_is_bounded():
    repository: RunHistoryRepository = _MemoryHistory()
    original = project_workflow_report(_report(), recorded_at=NOW)
    changed = project_workflow_report(
        _report(reason="preflight_failed", status="blocked"), recorded_at=NOW
    )

    assert repository.insert(original).status is RunHistoryStatus.RECORD_INSERTED
    assert repository.insert(changed).status is RunHistoryStatus.DUPLICATE_RUN_ID
    assert repository.get(RUN_ID).record == original
    assert len(repository.list_recent(1).records) == 1
    assert (
        repository.list_recent(MAX_HISTORY_LIST_LIMIT + 1).status is RunHistoryStatus.INVALID_RECORD
    )
