"""Run-scoped in-memory consent for a narrow, future provider request."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from enum import StrEnum
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Annotated, Literal, Protocol
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from repopilot.application.patch_approval import (
    PatchApprovalError,
    repository_identity_for_handle,
    verify_source_snapshot_for_handle,
)
from repopilot.sandbox.workspace import (
    WorkspaceError,
    WorkspaceHandle,
    WorkspaceManager,
    _is_excluded,
)


class DisclosureCategory(StrEnum):
    """Content categories that can be disclosed to an external provider."""

    TASK_TEXT = "task_text"
    SOURCE_CONTENT = "source_content"
    VERIFICATION_FEEDBACK = "verification_feedback"


class ConsentDecision(StrEnum):
    """Non-secret outcome from the trusted terminal consent presenter."""

    APPROVED = "approved"
    DENIED = "denied"
    UNAVAILABLE = "unavailable"
    TIMED_OUT = "timed_out"
    INTERRUPTED = "interrupted"


class GrantLifecycle(StrEnum):
    """Process-local state; no lifecycle state is persisted to disk."""

    ISSUED = "issued"
    CONSUMED = "consumed"
    EXPIRED = "expired"
    INVALIDATED = "invalidated"


class ConsentRequest(Protocol):
    """Trusted validated request fields needed to bind disclosure consent."""

    repository: Path
    mode: Literal["dry_run", "execute"]
    task: str
    source_path: str
    provider: Literal["openai"] | None
    model: str | None
    max_requests: int
    max_input_tokens: int
    max_output_tokens: int
    max_wall_seconds: int
    max_repairs: int
    repair_enabled: bool
    allow_verification_feedback: bool


_Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_RepositoryIdentity = Annotated[str, Field(pattern=r"^sha256:[a-f0-9]{64}$")]
_Model = Annotated[
    str,
    Field(
        min_length=2,
        max_length=100,
        pattern=r"^(?:gpt-[A-Za-z0-9][A-Za-z0-9._-]*|o[1-9][A-Za-z0-9._-]*)$",
    ),
]


def _validate_source_scope(value: str) -> str:
    parts = value.split("/")
    if (
        not re.fullmatch(r"src/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py", value)
        or any(part in {"", ".", ".."} for part in parts)
        or any(_is_excluded("/".join(parts[:index])) for index in range(1, len(parts) + 1))
        or {"private", "private_oracles", "oracle_private"}.intersection(
            part.casefold() for part in parts
        )
    ):
        raise ValueError("invalid_source_scope")
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)


class ConsentPreview(_StrictModel):
    """Bounded, content-free details shown before terminal approval."""

    run_id: UUID
    repository_identity: _RepositoryIdentity
    task_sha256: _Digest
    provider: Literal["openai"]
    model: _Model
    source_path: Annotated[
        str, Field(min_length=1, max_length=256), AfterValidator(_validate_source_scope)
    ]
    source_sha256: _Digest
    disclosure_categories: tuple[DisclosureCategory, ...]
    repair_enabled: bool
    allow_verification_feedback: bool
    verification_feedback_contract: Literal["safe-verification-v1"] | None
    max_requests: int = Field(ge=1, le=4)
    max_input_tokens: int = Field(ge=1, le=32_000)
    max_output_tokens: int = Field(ge=16, le=8_000)
    max_wall_seconds: int = Field(ge=1, le=300)
    max_repairs: int = Field(ge=0, le=2)
    estimated_cost_usd: None = None
    cost_limit_note: Literal["not_estimated_provider_may_charge"] = (
        "not_estimated_provider_may_charge"
    )


class DisclosureGrant(_StrictModel):
    """Immutable consent binding for one run, source snapshot, and model identity."""

    run_id: UUID
    repository_identity: _RepositoryIdentity
    workspace_identity: UUID
    task_sha256: _Digest
    provider: Literal["openai"]
    model: _Model
    source_path: Annotated[
        str, Field(min_length=1, max_length=256), AfterValidator(_validate_source_scope)
    ]
    source_sha256: _Digest
    disclosure_categories: tuple[DisclosureCategory, ...]
    repair_enabled: bool
    allow_verification_feedback: bool
    verification_feedback_contract: Literal["safe-verification-v1"] | None
    max_requests: int = Field(ge=1, le=4)
    max_input_tokens: int = Field(ge=1, le=32_000)
    max_output_tokens: int = Field(ge=16, le=8_000)
    max_wall_seconds: int = Field(ge=1, le=300)
    max_repairs: int = Field(ge=0, le=2)
    issued_at_monotonic: float = Field(ge=0)
    expires_at_monotonic: float = Field(gt=0)

    @model_validator(mode="after")
    def valid_binding(self) -> DisclosureGrant:
        if self.expires_at_monotonic <= self.issued_at_monotonic:
            raise ValueError("invalid_grant_expiry")
        expected: tuple[DisclosureCategory, ...] = (
            DisclosureCategory.TASK_TEXT,
            DisclosureCategory.SOURCE_CONTENT,
        )
        if self.allow_verification_feedback:
            expected += (DisclosureCategory.VERIFICATION_FEEDBACK,)
        if self.disclosure_categories != expected:
            raise ValueError("invalid_disclosure_categories")
        if (
            self.repair_enabled != self.allow_verification_feedback
            or self.allow_verification_feedback
            != (self.verification_feedback_contract == "safe-verification-v1")
            or (self.repair_enabled and self.max_repairs < 1)
            or (not self.repair_enabled and self.max_repairs != 0)
        ):
            raise ValueError("invalid_feedback_disclosure_contract")
        return self


class ConsentGrantError(ValueError):
    """A stable, redacted failure to issue, validate, or consume a grant."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def task_digest(task: str) -> str:
    """Return the only task representation allowed in consent reports and grants."""
    return sha256(task.encode("utf-8")).hexdigest()


def disclosure_categories(request: ConsentRequest) -> tuple[DisclosureCategory, ...]:
    categories: tuple[DisclosureCategory, ...] = (
        DisclosureCategory.TASK_TEXT,
        DisclosureCategory.SOURCE_CONTENT,
    )
    if request.allow_verification_feedback:
        categories += (DisclosureCategory.VERIFICATION_FEEDBACK,)
    return categories


def build_consent_preview(
    request: ConsentRequest,
    *,
    run_id: UUID,
    repository_identity: str,
    source_sha256: str,
) -> ConsentPreview:
    if request.provider != "openai" or request.model is None:
        raise ConsentGrantError("provider_model_required")
    return ConsentPreview(
        run_id=run_id,
        repository_identity=repository_identity,
        task_sha256=task_digest(request.task),
        provider="openai",
        model=request.model,
        source_path=request.source_path,
        source_sha256=source_sha256,
        disclosure_categories=disclosure_categories(request),
        repair_enabled=request.repair_enabled,
        allow_verification_feedback=request.allow_verification_feedback,
        verification_feedback_contract=(
            "safe-verification-v1" if request.allow_verification_feedback else None
        ),
        max_requests=request.max_requests,
        max_input_tokens=request.max_input_tokens,
        max_output_tokens=request.max_output_tokens,
        max_wall_seconds=request.max_wall_seconds,
        max_repairs=request.max_repairs,
    )


class DisclosureGrantAuthority:
    """Issue and atomically consume short-lived grants within one process."""

    def __init__(
        self,
        *,
        monotonic_clock: Callable[[], float] = time.monotonic,
        lifetime_seconds: float = 300.0,
    ) -> None:
        if (
            isinstance(lifetime_seconds, bool)
            or not isinstance(lifetime_seconds, int | float)
            or not isfinite(lifetime_seconds)
            or not 0 < lifetime_seconds <= 600
        ):
            raise ValueError("grant lifetime must be at most 600 seconds")
        self._clock = monotonic_clock
        self._lifetime = float(lifetime_seconds)
        self._lock = threading.Lock()
        self._records: dict[UUID, tuple[DisclosureGrant, GrantLifecycle]] = {}

    def issue(
        self,
        request: ConsentRequest,
        preview: ConsentPreview,
        *,
        approval: ConsentDecision,
        run_id: UUID,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
    ) -> DisclosureGrant:
        """Bind one validated request after the operator explicitly approves its preview."""
        if approval is not ConsentDecision.APPROVED:
            raise ConsentGrantError("consent_not_approved")
        if request.mode != "execute" or request.provider != "openai" or request.model is None:
            raise ConsentGrantError("grant_scope_invalid")
        try:
            if request.repository != handle.source_root:
                raise ConsentGrantError("grant_scope_mismatch")
            if not manager.check_integrity(handle).matches_baseline:
                raise ConsentGrantError("grant_workspace_stale")
            repository_identity = repository_identity_for_handle(handle)
            source_sha256 = verify_source_snapshot_for_handle(handle, request.source_path)
            workspace_identity = handle.identity.value
        except ConsentGrantError:
            raise
        except (OSError, WorkspaceError, PatchApprovalError) as error:
            raise ConsentGrantError("grant_workspace_stale") from error
        expected_preview = build_consent_preview(
            request,
            run_id=run_id,
            repository_identity=repository_identity,
            source_sha256=source_sha256,
        )
        if preview != expected_preview:
            raise ConsentGrantError("consent_preview_mismatch")
        now = float(self._clock())
        if not isfinite(now) or now < 0:
            raise ConsentGrantError("grant_clock_invalid")
        grant = DisclosureGrant(
            run_id=run_id,
            repository_identity=repository_identity,
            workspace_identity=workspace_identity,
            task_sha256=task_digest(request.task),
            provider="openai",
            model=request.model,
            source_path=request.source_path,
            source_sha256=source_sha256,
            disclosure_categories=disclosure_categories(request),
            repair_enabled=request.repair_enabled,
            allow_verification_feedback=request.allow_verification_feedback,
            verification_feedback_contract=(
                "safe-verification-v1" if request.allow_verification_feedback else None
            ),
            max_requests=request.max_requests,
            max_input_tokens=request.max_input_tokens,
            max_output_tokens=request.max_output_tokens,
            max_wall_seconds=request.max_wall_seconds,
            max_repairs=request.max_repairs,
            issued_at_monotonic=now,
            expires_at_monotonic=now + self._lifetime,
        )
        with self._lock:
            if run_id in self._records:
                raise ConsentGrantError("run_already_bound")
            self._records[run_id] = (grant, GrantLifecycle.ISSUED)
        return grant

    def validate_and_consume(
        self,
        grant: DisclosureGrant,
        request: ConsentRequest,
        *,
        run_id: UUID,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
    ) -> None:
        """Revalidate every bound value at the trusted provider-request boundary."""
        if not isinstance(grant, DisclosureGrant):
            raise ConsentGrantError("grant_unavailable")
        with self._lock:
            record = self._records.get(grant.run_id)
            if record is None or record[0] != grant:
                raise ConsentGrantError("grant_unavailable")
            _, lifecycle = record
            if lifecycle is GrantLifecycle.CONSUMED:
                raise ConsentGrantError("grant_consumed")
            if lifecycle is not GrantLifecycle.ISSUED:
                raise ConsentGrantError(f"grant_{lifecycle.value}")
            now = float(self._clock())
            if not isfinite(now) or now < 0:
                self._records[grant.run_id] = (grant, GrantLifecycle.INVALIDATED)
                raise ConsentGrantError("grant_clock_invalid")
            if now >= grant.expires_at_monotonic:
                self._records[grant.run_id] = (grant, GrantLifecycle.EXPIRED)
                raise ConsentGrantError("grant_expired")
            if request.source_path != grant.source_path:
                self._records[grant.run_id] = (grant, GrantLifecycle.INVALIDATED)
                raise ConsentGrantError("grant_scope_mismatch")
            try:
                integrity = manager.check_integrity(handle)
                repository_identity = repository_identity_for_handle(handle)
                source_sha256 = verify_source_snapshot_for_handle(handle, request.source_path)
            except (OSError, WorkspaceError, PatchApprovalError) as error:
                self._records[grant.run_id] = (grant, GrantLifecycle.INVALIDATED)
                raise ConsentGrantError("grant_workspace_stale") from error
            if not integrity.matches_baseline:
                self._records[grant.run_id] = (grant, GrantLifecycle.INVALIDATED)
                raise ConsentGrantError("grant_workspace_stale")
            workspace_identity = handle.identity.value
            if not self._matches(
                grant,
                request,
                run_id=run_id,
                handle_source_root=handle.source_root,
                repository_identity=repository_identity,
                workspace_identity=workspace_identity,
                source_sha256=source_sha256,
            ):
                self._records[grant.run_id] = (grant, GrantLifecycle.INVALIDATED)
                raise ConsentGrantError("grant_scope_mismatch")
            self._records[grant.run_id] = (grant, GrantLifecycle.CONSUMED)

    def invalidate(self, run_id: UUID) -> None:
        """Invalidate an unconsumed grant after trusted code observes stale workspace state."""
        with self._lock:
            record = self._records.get(run_id)
            if record is not None and record[1] is GrantLifecycle.ISSUED:
                self._records[run_id] = (record[0], GrantLifecycle.INVALIDATED)

    def grant_for_run(self, run_id: UUID) -> DisclosureGrant | None:
        """Return an active grant to trusted orchestration without serializing it."""
        with self._lock:
            record = self._records.get(run_id)
            if record is None or record[1] is not GrantLifecycle.ISSUED:
                return None
            grant = record[0]
            now = float(self._clock())
            if not isfinite(now) or now < 0:
                self._records[run_id] = (grant, GrantLifecycle.INVALIDATED)
                return None
            if now >= grant.expires_at_monotonic:
                self._records[run_id] = (grant, GrantLifecycle.EXPIRED)
                return None
            return grant

    def lifecycle(self, run_id: UUID) -> GrantLifecycle | None:
        """Return process-local lifecycle for deterministic trusted orchestration."""
        with self._lock:
            record = self._records.get(run_id)
            return record[1] if record else None

    @staticmethod
    def _matches(
        grant: DisclosureGrant,
        request: ConsentRequest,
        *,
        run_id: UUID,
        handle_source_root: Path,
        repository_identity: str,
        workspace_identity: UUID,
        source_sha256: str,
    ) -> bool:
        return (
            request.mode == "execute"
            and request.repository == handle_source_root
            and run_id == grant.run_id
            and repository_identity == grant.repository_identity
            and workspace_identity == grant.workspace_identity
            and task_digest(request.task) == grant.task_sha256
            and request.provider == grant.provider
            and request.model == grant.model
            and request.source_path == grant.source_path
            and source_sha256 == grant.source_sha256
            and disclosure_categories(request) == grant.disclosure_categories
            and request.repair_enabled == grant.repair_enabled
            and request.allow_verification_feedback == grant.allow_verification_feedback
            and ("safe-verification-v1" if request.allow_verification_feedback else None)
            == grant.verification_feedback_contract
            and request.max_requests == grant.max_requests
            and request.max_input_tokens == grant.max_input_tokens
            and request.max_output_tokens == grant.max_output_tokens
            and request.max_wall_seconds == grant.max_wall_seconds
            and request.max_repairs == grant.max_repairs
        )
