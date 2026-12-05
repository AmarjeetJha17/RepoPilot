"""Immutable, redacted reporting contracts for the application-only source workflow."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceApplicationStatus(StrEnum):
    NOT_ATTEMPTED = "not_attempted"
    REJECTED = "rejected"
    MUTATION_ATTEMPTED_UNKNOWN = "mutation_attempted_unknown"
    APPLIED_CONFIRMED = "applied_confirmed"
    APPLIED_DURABILITY_UNCERTAIN = "applied_durability_uncertain"
    POST_WRITE_INTEGRITY_FAILED = "post_write_integrity_failed"


class ApplicationApprovalState(StrEnum):
    NOT_REQUESTED = "not_requested"
    DENIED = "denied"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    REVOKED = "revoked"
    UNKNOWN = "unknown"
    APPROVED = "approved"
    CONSUMED = "consumed"


class ApplicationVerificationState(StrEnum):
    NOT_RUN = "not_run"
    INCOMPLETE = "incomplete"
    FAILED = "failed"
    PASSED = "passed"


class ApplicationMutationState(StrEnum):
    NOT_ATTEMPTED = "not_attempted"
    ATTEMPTED = "attempted"
    APPLIED = "applied"
    UNKNOWN = "unknown"


class SourceIntegrityState(StrEnum):
    UNKNOWN = "unknown"
    UNCHANGED = "unchanged"
    MATCHES_REPLACEMENT = "matches_replacement"
    MISMATCH = "mismatch"


class ApplicationDurabilityState(StrEnum):
    NOT_APPLICABLE = "not_applicable"
    SYNCED = "synced"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"


class SourceApplicationReport(BaseModel):
    """Bounded application outcome, distinct from candidate staging/verification status."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    status: SourceApplicationStatus
    approval: ApplicationApprovalState
    verification: ApplicationVerificationState
    mutation: ApplicationMutationState
    source_integrity: SourceIntegrityState
    durability: ApplicationDurabilityState
    cancelled: bool = False
    source_path: str | None = Field(default=None, max_length=256)
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    replacement_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    observed_source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    source_snapshot_digest: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    candidate_revision: int | None = Field(default=None, ge=0)
    candidate_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    verification_evidence_digest: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    reason_code: str | None = Field(default=None, max_length=64)
    warnings: tuple[str, ...] = Field(default=(), max_length=4)
    writer_invoked: bool = False
    replacement_operation_attempted: bool | None = None
    replacement_operation_observed: bool | None = None
    readback_confirmed: bool | None = None
    file_fsync_completed: bool | None = None
    directory_fsync_completed: bool | None = None
    temporary_cleanup_succeeded: bool | None = None
    owned_descriptors_closed: bool | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.source_path is not None and not _valid_source_path(self.source_path):
            raise ValueError("invalid_source_application_path")
        if self.reason_code is not None and not _SAFE_CODE.fullmatch(self.reason_code):
            raise ValueError("invalid_source_application_reason")
        if any(not _SAFE_CODE.fullmatch(item) for item in self.warnings):
            raise ValueError("invalid_source_application_warning")
        if self.reason_code in {"cancelled", "workflow_cancelled"} and not self.cancelled:
            raise ValueError("cancelled_reason_requires_cancellation_flag")
        if self.approval is ApplicationApprovalState.CANCELLED and not self.cancelled:
            raise ValueError("cancelled_approval_requires_cancellation_flag")
        if self.replacement_operation_observed is True and (
            self.replacement_operation_attempted is not True or not self.writer_invoked
        ):
            raise ValueError("observed_replacement_requires_attempted_writer_operation")
        if not self.writer_invoked and (
            self.replacement_operation_attempted is True
            or self.replacement_operation_observed is True
            or self.readback_confirmed is True
        ):
            raise ValueError("writer_facts_require_writer_invocation")
        if (self.source_sha256 is None) != (self.replacement_sha256 is None):
            raise ValueError("application_hashes_must_be_paired")
        if (self.candidate_revision is None) != (self.candidate_sha256 is None):
            raise ValueError("candidate_revision_and_digest_must_be_paired")
        if self.status in {
            SourceApplicationStatus.NOT_ATTEMPTED,
            SourceApplicationStatus.REJECTED,
        }:
            if (
                self.mutation is not ApplicationMutationState.NOT_ATTEMPTED
                or self.durability is not ApplicationDurabilityState.NOT_APPLICABLE
                or self.replacement_operation_observed is True
                or self.readback_confirmed is True
                or self.source_integrity is SourceIntegrityState.MATCHES_REPLACEMENT
            ):
                raise ValueError("not_attempted_status_has_mutation_evidence")
            if self.status is SourceApplicationStatus.NOT_ATTEMPTED and self.writer_invoked:
                raise ValueError("not_attempted_status_cannot_invoke_writer")
        elif self.status is SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN:
            if (
                not self.writer_invoked
                or self.replacement_operation_attempted is False
                or self.approval is not ApplicationApprovalState.CONSUMED
                or self.verification is not ApplicationVerificationState.PASSED
                or self.mutation
                not in {ApplicationMutationState.ATTEMPTED, ApplicationMutationState.UNKNOWN}
                or self.source_integrity is not SourceIntegrityState.UNKNOWN
                or self.durability
                not in {
                    ApplicationDurabilityState.UNKNOWN,
                    ApplicationDurabilityState.UNCERTAIN,
                }
                or self.readback_confirmed is True
            ):
                raise ValueError("unknown_mutation_status_has_conflicting_evidence")
        elif self.status is SourceApplicationStatus.APPLIED_CONFIRMED:
            if (
                not self.writer_invoked
                or self.replacement_operation_attempted is not True
                or self.approval is not ApplicationApprovalState.CONSUMED
                or self.verification is not ApplicationVerificationState.PASSED
                or self.mutation is not ApplicationMutationState.APPLIED
                or self.source_integrity is not SourceIntegrityState.MATCHES_REPLACEMENT
                or self.observed_source_sha256 != self.replacement_sha256
                or self.durability is not ApplicationDurabilityState.SYNCED
                or self.source_snapshot_digest is None
                or self.verification_evidence_digest is None
                or self.replacement_operation_observed is not True
                or self.readback_confirmed is not True
                or self.file_fsync_completed is not True
                or self.directory_fsync_completed is not True
                or self.temporary_cleanup_succeeded is not True
                or self.owned_descriptors_closed is not True
            ):
                raise ValueError("confirmed_application_requires_complete_evidence")
        elif self.status is SourceApplicationStatus.APPLIED_DURABILITY_UNCERTAIN:
            if (
                not self.writer_invoked
                or self.replacement_operation_attempted is not True
                or self.approval is not ApplicationApprovalState.CONSUMED
                or self.verification is not ApplicationVerificationState.PASSED
                or self.mutation is not ApplicationMutationState.APPLIED
                or self.durability
                not in {
                    ApplicationDurabilityState.UNCERTAIN,
                    ApplicationDurabilityState.UNKNOWN,
                }
                or self.replacement_operation_observed is not True
                or self.readback_confirmed is not True
                or self.source_integrity is not SourceIntegrityState.MATCHES_REPLACEMENT
                or self.observed_source_sha256 != self.replacement_sha256
                or (
                    self.file_fsync_completed is True
                    and self.directory_fsync_completed is True
                    and self.temporary_cleanup_succeeded is True
                    and self.owned_descriptors_closed is True
                )
            ):
                raise ValueError("uncertain_application_status_has_conflicting_evidence")
        elif self.status is SourceApplicationStatus.POST_WRITE_INTEGRITY_FAILED and (
            not self.writer_invoked
            or self.replacement_operation_attempted is not True
            or self.approval is not ApplicationApprovalState.CONSUMED
            or self.verification is not ApplicationVerificationState.PASSED
            or self.mutation is not ApplicationMutationState.APPLIED
            or self.source_integrity is not SourceIntegrityState.MISMATCH
            or self.observed_source_sha256 is None
            or self.observed_source_sha256 == self.replacement_sha256
            or self.replacement_operation_observed is not True
            or self.readback_confirmed is not False
        ):
            raise ValueError("integrity_failure_status_has_conflicting_evidence")
        if self.mutation in {
            ApplicationMutationState.ATTEMPTED,
            ApplicationMutationState.APPLIED,
            ApplicationMutationState.UNKNOWN,
        } and any(
            value is None
            for value in (
                self.source_path,
                self.source_sha256,
                self.replacement_sha256,
                self.source_snapshot_digest,
                self.candidate_revision,
                self.candidate_sha256,
                self.verification_evidence_digest,
            )
        ):
            raise ValueError("mutation_outcome_requires_exact_bound_evidence")
        return self


_SAFE_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def _valid_source_path(value: str) -> bool:
    return (
        value.startswith("src/")
        and value.endswith(".py")
        and len(value.split("/")) == 2
        and all(part not in {"", ".", ".."} for part in value.split("/"))
        and "\\" not in value
        and ":" not in value
    )
