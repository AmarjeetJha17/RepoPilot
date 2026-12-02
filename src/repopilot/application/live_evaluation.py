"""Strict authorization and operator pricing for live model evaluation."""

from __future__ import annotations

import hashlib
import os
import stat
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_ImageDigest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class LiveDisclosureGrant(_StrictModel):
    """Exact categories of repository material an authorized provider may see."""

    allow_public_task: bool
    allow_candidate_source: bool
    allow_patch_content: bool
    allow_public_verification_feedback: bool
    source_paths: tuple[str, ...]

    @field_validator("source_paths")
    @classmethod
    def validate_source_paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("source_paths must be nonempty and unique")
        if any(
            not path
            or path.startswith("/")
            or "\\" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
            for path in value
        ):
            raise ValueError("source_paths must be safe relative paths")
        return value


class LiveEvaluationAuthorization(_StrictModel):
    """Operator-approved, bounded scope for one live evaluation run."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    authorization_id: Annotated[str, Field(min_length=1, max_length=120)]
    run_id: UUID
    provider_id: Annotated[str, Field(min_length=1, max_length=80)]
    model_id: Annotated[str, Field(min_length=1, max_length=160)]
    suite_id: Annotated[str, Field(min_length=1, max_length=120)]
    suite_version: Annotated[str, Field(min_length=1, max_length=80)]
    manifest_sha256: _Digest
    case_ids: tuple[Annotated[str, Field(min_length=1, max_length=120)], ...]
    disclosure: LiveDisclosureGrant
    approved_image_digest: _ImageDigest
    max_cases: Annotated[int, Field(ge=1, le=1)]
    max_repetitions: Annotated[int, Field(ge=1, le=1)]
    max_model_requests: Annotated[int, Field(ge=1, le=4)]
    max_input_tokens: Annotated[int, Field(ge=1, le=32_000)]
    max_output_tokens: Annotated[int, Field(ge=16, le=8_000)]
    max_repair_attempts: Annotated[int, Field(ge=0, le=1)]
    max_wall_seconds: Annotated[int, Field(ge=1, le=600)]
    max_estimated_spend_usd: Annotated[Decimal, Field(gt=0, max_digits=12, decimal_places=6)]
    max_concurrency: Annotated[int, Field(ge=1, le=1)]
    expires_at: datetime

    @field_validator("case_ids")
    @classmethod
    def validate_case_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("case_ids must be nonempty and unique")
        return value

    @model_validator(mode="after")
    def validate_request_reserve(self) -> LiveEvaluationAuthorization:
        if self.max_model_requests < 1 + self.max_repair_attempts:
            raise ValueError("max_model_requests must reserve one request per allowed repair")
        return self


class LivePricingConfiguration(_StrictModel):
    """Operator-maintained model pricing; no prices are inferred by RepoPilot."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    version: Annotated[str, Field(min_length=1, max_length=120)]
    provider_id: Annotated[str, Field(min_length=1, max_length=80)]
    model_id: Annotated[str, Field(min_length=1, max_length=160)]
    currency: Annotated[str, Field(pattern=r"^USD$")]
    input_usd_per_million_tokens: Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=6)]
    output_usd_per_million_tokens: Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=6)]
    effective_at: datetime
    expires_at: datetime

    @model_validator(mode="after")
    def validate_effective_window(self) -> LivePricingConfiguration:
        if (
            self.effective_at.tzinfo is None
            or self.expires_at.tzinfo is None
            or self.expires_at <= self.effective_at
        ):
            raise ValueError("pricing validity window must be ordered and timezone-aware")
        return self


class LiveEvaluationPreflight(_StrictModel):
    """Validated, non-secret summary used to gate provider construction."""

    run_id: UUID
    case_count: Annotated[int, Field(ge=1, le=1)]
    max_model_requests: Annotated[int, Field(ge=1, le=4)]
    max_concurrency: Annotated[int, Field(ge=1, le=1)]
    pricing_version: Annotated[str, Field(min_length=1)]
    worst_case_estimated_cost_usd: Annotated[Decimal, Field(ge=0)]


def validate_live_authorization(
    authorization: LiveEvaluationAuthorization,
    pricing: LivePricingConfiguration,
    *,
    run_id: UUID,
    provider_id: str,
    model_id: str,
    suite_id: str,
    suite_version: str,
    manifest_sha256: str,
    case_ids: tuple[str, ...],
    source_paths: tuple[str, ...],
    image_digest: str,
    now: datetime,
) -> LiveEvaluationPreflight:
    """Fail closed unless authorization and prices match the exact run inputs."""

    if authorization.run_id != run_id:
        raise ValueError("authorization_run_mismatch")
    if authorization.provider_id != provider_id:
        raise ValueError("authorization_provider_mismatch")
    if authorization.model_id != model_id:
        raise ValueError("authorization_model_mismatch")
    if (authorization.suite_id, authorization.suite_version) != (suite_id, suite_version):
        raise ValueError("authorization_suite_mismatch")
    if authorization.manifest_sha256 != manifest_sha256:
        raise ValueError("authorization_manifest_mismatch")
    if authorization.approved_image_digest != image_digest:
        raise ValueError("authorization_image_mismatch")
    if authorization.case_ids != case_ids or authorization.max_cases != len(case_ids):
        raise ValueError("authorization_cases_mismatch")
    if authorization.disclosure.source_paths != source_paths:
        raise ValueError("authorization_disclosure_mismatch")
    if not (
        authorization.disclosure.allow_public_task
        and authorization.disclosure.allow_candidate_source
        and authorization.disclosure.allow_public_verification_feedback
    ):
        raise ValueError("authorization_disclosure_mismatch")
    if authorization.max_repair_attempts and not authorization.disclosure.allow_patch_content:
        raise ValueError("authorization_disclosure_mismatch")
    if now.tzinfo is None or authorization.expires_at.tzinfo is None:
        raise ValueError("authorization_expiry_invalid")
    if authorization.expires_at <= now:
        raise ValueError("authorization_expired")
    if pricing.provider_id != provider_id:
        raise ValueError("pricing_provider_mismatch")
    if pricing.model_id != model_id:
        raise ValueError("pricing_model_mismatch")
    if (
        now.tzinfo is None
        or pricing.effective_at.tzinfo is None
        or pricing.expires_at.tzinfo is None
        or pricing.effective_at > now
        or pricing.expires_at <= now
    ):
        raise ValueError("pricing_stale")

    worst_cost = Decimal(
        authorization.max_input_tokens
    ) * pricing.input_usd_per_million_tokens / Decimal(1_000_000) + Decimal(
        authorization.max_output_tokens
    ) * pricing.output_usd_per_million_tokens / Decimal(1_000_000)
    if worst_cost > authorization.max_estimated_spend_usd:
        raise ValueError("spend_ceiling_too_low")
    return LiveEvaluationPreflight(
        run_id=run_id,
        case_count=len(case_ids),
        max_model_requests=authorization.max_model_requests,
        max_concurrency=authorization.max_concurrency,
        pricing_version=pricing.version,
        worst_case_estimated_cost_usd=worst_cost,
    )


def claim_live_authorization_once(
    authorization: LiveEvaluationAuthorization,
    *,
    state_root: Path | None = None,
) -> None:
    """Atomically consume a run grant before provider construction or paid I/O."""
    if not isinstance(authorization, LiveEvaluationAuthorization):
        raise TypeError("authorization must be a validated live-evaluation contract")
    if state_root is None:
        if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
            base = Path(os.environ["LOCALAPPDATA"])
        elif os.environ.get("XDG_STATE_HOME"):
            base = Path(os.environ["XDG_STATE_HOME"])
        else:
            base = Path.home() / ".local" / "state"
        state_root = base / "repopilot" / "live-evaluation-claims"
    state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and stat.S_IMODE(state_root.stat().st_mode) & 0o077:
        raise ValueError("authorization_claim_store_permissions_too_broad")
    identity = str(authorization.run_id).encode()
    claim = state_root / (hashlib.sha256(identity).hexdigest() + ".claimed")
    try:
        descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError("live_authorization_replayed") from error
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
