"""Contracts for evidence-bound approval and source-application reports."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from repopilot.application.source_application import (
    ApplicationApprovalState,
    ApplicationDurabilityState,
    ApplicationMutationState,
    ApplicationVerificationState,
    SourceApplicationReport,
    SourceApplicationStatus,
    SourceIntegrityState,
)
from repopilot.security.approval import (
    ApprovalConsumptionState,
    ApprovalLedger,
    ApprovalReasonCode,
    PatchManifestEntry,
    ReviewedPatchManifest,
)

_A = "a" * 64
_B = "b" * 64
_C = "c" * 64


def _manifest(now: datetime | None = None) -> ReviewedPatchManifest:
    created = now or datetime(2026, 1, 1, tzinfo=UTC)
    return ReviewedPatchManifest(
        run_id="run-verified",
        operation_id="operation-verified",
        repository_identity=f"sha256:{_A}",
        staging_workspace_identity="workspace:verified",
        entries=(PatchManifestEntry("src/target.py", _B, _C),),
        diff_digest=f"sha256:{_A}",
        limits=(1, 1_000, 1_000, 1_000, 1_000, 1),
        created_at=created,
        expires_at=created + timedelta(minutes=2),
        version=2,
        source_snapshot_digest=f"sha256:{_B}",
        candidate_revision=1,
        verification_evidence_digest=f"sha256:{_C}",
    )


def test_version_two_manifest_digest_binds_snapshot_revision_and_evidence() -> None:
    manifest = _manifest()

    assert '"schema":"repopilot.reviewed-patch-manifest.v2"' in manifest.canonical_json()
    assert manifest.digest != replace(manifest, source_snapshot_digest=f"sha256:{_C}").digest
    assert manifest.digest != replace(manifest, candidate_revision=2).digest
    assert manifest.digest != replace(manifest, verification_evidence_digest=f"sha256:{_A}").digest


def test_new_manifest_rejects_partial_evidence_binding() -> None:
    with pytest.raises(ValueError):
        replace(_manifest(), verification_evidence_digest=None)


def test_version_two_manifest_rejects_paths_outside_one_src_python_file() -> None:
    manifest = _manifest()
    with pytest.raises(ValueError):
        replace(
            manifest,
            entries=(
                PatchManifestEntry("src/target.py", _B, _C),
                PatchManifestEntry("src/other.py", _B, _C),
            ),
        )
    with pytest.raises(ValueError):
        replace(manifest, entries=(PatchManifestEntry("module.py", _B, _C),))
    with pytest.raises(ValueError):
        replace(manifest, version=True)


def test_ledger_revocation_is_idempotent_and_prevents_consumption() -> None:
    manifest = _manifest()
    ledger = ApprovalLedger()
    receipt = ledger._issue(manifest, manifest.created_at)

    assert ledger.revoke(receipt, manifest.created_at)
    assert ledger.revoke(receipt, manifest.created_at)
    consumed = ledger.consume(receipt, manifest, manifest.created_at)

    assert not consumed.valid
    assert consumed.state is ApprovalConsumptionState.REVOKED
    assert consumed.reason is ApprovalReasonCode.CANCELLED


def test_revoking_outstanding_receipts_is_run_scoped_and_terminal() -> None:
    first = _manifest()
    other = replace(
        first,
        run_id="other-run",
        operation_id="other-operation",
        created_at=first.created_at,
        expires_at=first.expires_at,
    )
    ledger = ApprovalLedger()
    first_receipt = ledger._issue(first, first.created_at)
    other_receipt = ledger._issue(other, other.created_at)

    assert ledger.revoke_outstanding(first.run_id, first.created_at) == 1
    assert (
        ledger.consume(first_receipt, first, first.created_at).state
        is ApprovalConsumptionState.REVOKED
    )
    assert ledger.consume(other_receipt, other, other.created_at).valid


def test_application_report_keeps_application_verification_and_integrity_separate() -> None:
    report = SourceApplicationReport(
        status=SourceApplicationStatus.NOT_ATTEMPTED,
        approval=ApplicationApprovalState.APPROVED,
        verification=ApplicationVerificationState.PASSED,
        mutation=ApplicationMutationState.NOT_ATTEMPTED,
        source_integrity=SourceIntegrityState.UNCHANGED,
        durability=ApplicationDurabilityState.NOT_APPLICABLE,
        source_path="src/target.py",
        source_sha256=_A,
        replacement_sha256=_B,
        source_snapshot_digest=f"sha256:{_C}",
        verification_evidence_digest=f"sha256:{_B}",
    )

    assert report.status is SourceApplicationStatus.NOT_ATTEMPTED
    assert report.verification is ApplicationVerificationState.PASSED
    assert "SECRET" not in report.model_dump_json()
    assert "/home/" not in report.model_dump_json()


@pytest.mark.parametrize(
    "updates",
    [
        {"status": SourceApplicationStatus.APPLIED_CONFIRMED},
        {"status": SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN},
        {"status": SourceApplicationStatus.APPLIED_DURABILITY_UNCERTAIN},
        {"status": SourceApplicationStatus.POST_WRITE_INTEGRITY_FAILED},
    ],
)
def test_application_report_rejects_status_without_matching_evidence(updates) -> None:
    report = SourceApplicationReport(
        status=SourceApplicationStatus.NOT_ATTEMPTED,
        approval=ApplicationApprovalState.NOT_REQUESTED,
        verification=ApplicationVerificationState.NOT_RUN,
        mutation=ApplicationMutationState.NOT_ATTEMPTED,
        source_integrity=SourceIntegrityState.UNKNOWN,
        durability=ApplicationDurabilityState.NOT_APPLICABLE,
        source_path="src/target.py",
    )
    with pytest.raises(ValueError):
        report.model_copy(update=updates).model_validate(
            report.model_copy(update=updates).model_dump()
        )


def _application_report(**updates) -> SourceApplicationReport:
    values = {
        "status": SourceApplicationStatus.APPLIED_CONFIRMED,
        "approval": ApplicationApprovalState.CONSUMED,
        "verification": ApplicationVerificationState.PASSED,
        "mutation": ApplicationMutationState.APPLIED,
        "source_integrity": SourceIntegrityState.MATCHES_REPLACEMENT,
        "durability": ApplicationDurabilityState.SYNCED,
        "source_path": "src/target.py",
        "source_sha256": _A,
        "replacement_sha256": _B,
        "observed_source_sha256": _B,
        "source_snapshot_digest": f"sha256:{_C}",
        "candidate_revision": 1,
        "candidate_sha256": _B,
        "verification_evidence_digest": f"sha256:{_A}",
        "writer_invoked": True,
        "replacement_operation_attempted": True,
        "replacement_operation_observed": True,
        "readback_confirmed": True,
        "file_fsync_completed": True,
        "directory_fsync_completed": True,
        "temporary_cleanup_succeeded": True,
        "owned_descriptors_closed": True,
    }
    values.update(updates)
    return SourceApplicationReport(**values)


def test_rejected_prewrite_report_can_confirm_source_unchanged() -> None:
    report = SourceApplicationReport(
        status=SourceApplicationStatus.REJECTED,
        approval=ApplicationApprovalState.DENIED,
        verification=ApplicationVerificationState.PASSED,
        mutation=ApplicationMutationState.NOT_ATTEMPTED,
        source_integrity=SourceIntegrityState.UNCHANGED,
        durability=ApplicationDurabilityState.NOT_APPLICABLE,
        source_path="src/target.py",
        replacement_operation_observed=False,
        readback_confirmed=None,
        file_fsync_completed=None,
        directory_fsync_completed=None,
        temporary_cleanup_succeeded=True,
        owned_descriptors_closed=True,
    )

    assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
    assert report.source_integrity is SourceIntegrityState.UNCHANGED


def test_applied_confirmed_requires_all_independent_completion_facts() -> None:
    report = _application_report()

    assert report.status is SourceApplicationStatus.APPLIED_CONFIRMED
    assert report.replacement_operation_observed is True
    assert report.readback_confirmed is True

    for field in (
        "readback_confirmed",
        "file_fsync_completed",
        "directory_fsync_completed",
        "owned_descriptors_closed",
    ):
        with pytest.raises(ValueError):
            _application_report(**{field: False})


def test_durability_uncertain_cannot_claim_all_syncs_completed() -> None:
    with pytest.raises(ValueError):
        _application_report(
            status=SourceApplicationStatus.APPLIED_DURABILITY_UNCERTAIN,
            durability=ApplicationDurabilityState.UNCERTAIN,
        )


def test_integrity_failure_requires_observed_replacement_and_conflicting_readback() -> None:
    with pytest.raises(ValueError):
        _application_report(
            status=SourceApplicationStatus.POST_WRITE_INTEGRITY_FAILED,
            source_integrity=SourceIntegrityState.MISMATCH,
            observed_source_sha256=_B,
            replacement_operation_observed=False,
        )
    with pytest.raises(ValueError):
        _application_report(
            status=SourceApplicationStatus.POST_WRITE_INTEGRITY_FAILED,
            source_integrity=SourceIntegrityState.MISMATCH,
            observed_source_sha256=_B,
        )


def test_unknown_mutation_cannot_claim_unchanged_or_confirmed_source() -> None:
    for changes in (
        {"source_integrity": SourceIntegrityState.UNCHANGED},
        {"readback_confirmed": True},
    ):
        values = {
            "status": SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN,
            "mutation": ApplicationMutationState.ATTEMPTED,
            "source_integrity": SourceIntegrityState.UNKNOWN,
            "durability": ApplicationDurabilityState.UNKNOWN,
            "replacement_operation_observed": None,
            "readback_confirmed": None,
            "file_fsync_completed": False,
            "directory_fsync_completed": False,
        }
        values.update(changes)
        with pytest.raises(ValueError):
            _application_report(**values)

    observed_but_unreadable = {
        "status": SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN,
        "mutation": ApplicationMutationState.ATTEMPTED,
        "source_integrity": SourceIntegrityState.UNKNOWN,
        "durability": ApplicationDurabilityState.UNKNOWN,
        "replacement_operation_observed": True,
        "readback_confirmed": None,
        "file_fsync_completed": False,
        "directory_fsync_completed": False,
    }
    assert _application_report(**observed_but_unreadable).status is (
        SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN
    )


def test_application_mutation_facts_are_strict_booleans() -> None:
    with pytest.raises(ValueError):
        _application_report(readback_confirmed="yes")
    with pytest.raises(ValueError):
        _application_report(unexpected_fact=True)


def test_application_report_distinguishes_writer_invocation_and_rename_attempt() -> None:
    report = _application_report()

    assert report.writer_invoked is True
    assert report.replacement_operation_attempted is True

    with pytest.raises(ValueError):
        _application_report(writer_invoked=False)
    with pytest.raises(ValueError):
        _application_report(replacement_operation_attempted=False)
    with pytest.raises(ValueError):
        _application_report(
            replacement_operation_attempted=False, replacement_operation_observed=True
        )
