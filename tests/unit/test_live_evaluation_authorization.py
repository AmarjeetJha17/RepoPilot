"""Strict live-evaluation consent and operator-supplied pricing contracts."""

from __future__ import annotations

import stat
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest

from repopilot.application.live_evaluation import (
    LiveDisclosureGrant,
    LiveEvaluationAuthorization,
    LivePricingConfiguration,
    claim_live_authorization_once,
    validate_live_authorization,
)

pytestmark = pytest.mark.unit


def _contracts() -> tuple[LiveEvaluationAuthorization, LivePricingConfiguration, datetime]:
    now = datetime(2026, 11, 30, tzinfo=UTC)
    run_id = uuid4()
    authorization = LiveEvaluationAuthorization(
        schema_version=1,
        authorization_id="approval-2026-11-30-a",
        run_id=run_id,
        provider_id="openai",
        model_id="gpt-test-model",
        suite_id="python-maintenance-heldout-v2",
        suite_version="2.0.0",
        manifest_sha256="a" * 64,
        case_ids=("case-101",),
        disclosure=LiveDisclosureGrant(
            allow_public_task=True,
            allow_candidate_source=True,
            allow_patch_content=True,
            allow_public_verification_feedback=True,
            source_paths=("src/target.py",),
        ),
        approved_image_digest="sha256:" + "b" * 64,
        max_cases=1,
        max_repetitions=1,
        max_model_requests=4,
        max_input_tokens=1_000,
        max_output_tokens=500,
        max_repair_attempts=1,
        max_wall_seconds=180,
        max_estimated_spend_usd=Decimal("0.02"),
        max_concurrency=1,
        expires_at=now + timedelta(hours=1),
    )
    pricing = LivePricingConfiguration(
        schema_version=1,
        version="operator-prices-2026-11",
        provider_id="openai",
        model_id="gpt-test-model",
        currency="USD",
        input_usd_per_million_tokens=Decimal("5"),
        output_usd_per_million_tokens=Decimal("15"),
        effective_at=now - timedelta(days=1),
        expires_at=now + timedelta(days=1),
    )
    return authorization, pricing, now


def _validate(
    authorization: LiveEvaluationAuthorization,
    pricing: LivePricingConfiguration,
    now: datetime,
) -> object:
    return validate_live_authorization(
        authorization,
        pricing,
        run_id=authorization.run_id,
        provider_id="openai",
        model_id=authorization.model_id,
        suite_id="python-maintenance-heldout-v2",
        suite_version="2.0.0",
        manifest_sha256="a" * 64,
        case_ids=("case-101",),
        source_paths=("src/target.py",),
        image_digest="sha256:" + "b" * 64,
        now=now,
    )


def _claim_in_process(authorization: LiveEvaluationAuthorization, root: str, queue: object) -> None:
    try:
        claim_live_authorization_once(authorization, state_root=Path(root))
    except ValueError as error:
        queue.put(str(error))  # type: ignore[attr-defined]
    else:
        queue.put("claimed")  # type: ignore[attr-defined]


def test_matching_explicit_authorization_and_pricing_produce_a_bounded_preflight() -> None:
    authorization, pricing, now = _contracts()

    preflight = _validate(authorization, pricing, now)

    assert preflight.run_id == authorization.run_id
    assert preflight.case_count == 1
    assert preflight.max_model_requests == 4
    assert preflight.max_concurrency == 1
    assert preflight.pricing_version == "operator-prices-2026-11"
    assert preflight.worst_case_estimated_cost_usd == Decimal("0.0125")


def test_zero_token_prices_are_valid_for_google_free_tier() -> None:
    authorization, pricing, now = _contracts()
    authorization = authorization.model_copy(
        update={"provider_id": "gemini", "model_id": "gemini-3.5-flash-lite"}
    )
    pricing = pricing.model_copy(
        update={
            "provider_id": "gemini",
            "model_id": "gemini-3.5-flash-lite",
            "input_usd_per_million_tokens": Decimal("0"),
            "output_usd_per_million_tokens": Decimal("0"),
        }
    )

    result = validate_live_authorization(
        authorization,
        pricing,
        run_id=authorization.run_id,
        provider_id="gemini",
        model_id="gemini-3.5-flash-lite",
        suite_id="python-maintenance-heldout-v2",
        suite_version="2.0.0",
        manifest_sha256="a" * 64,
        case_ids=("case-101",),
        source_paths=("src/target.py",),
        image_digest="sha256:" + "b" * 64,
        now=now,
    )

    assert result.worst_case_estimated_cost_usd == Decimal("0")


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("run_id", uuid4(), "authorization_run_mismatch"),
        ("provider_id", "other", "authorization_provider_mismatch"),
        ("provider_id", "gemini", "authorization_provider_mismatch"),
        ("model_id", "other-model", "authorization_model_mismatch"),
        ("suite_id", "other-suite", "authorization_suite_mismatch"),
        ("suite_version", "9.0.0", "authorization_suite_mismatch"),
        ("manifest_sha256", "c" * 64, "authorization_manifest_mismatch"),
        ("image_digest", "sha256:" + "d" * 64, "authorization_image_mismatch"),
    ],
)
def test_authorization_is_bound_to_exact_run_inputs(field: str, value: object, code: str) -> None:
    authorization, pricing, now = _contracts()
    args = {
        "run_id": authorization.run_id,
        "provider_id": "openai",
        "model_id": "gpt-test-model",
        "suite_id": "python-maintenance-heldout-v2",
        "suite_version": "2.0.0",
        "manifest_sha256": "a" * 64,
        "case_ids": ("case-101",),
        "source_paths": ("src/target.py",),
        "image_digest": "sha256:" + "b" * 64,
        "now": now,
    }
    args[field] = value

    with pytest.raises(ValueError, match=code):
        validate_live_authorization(authorization, pricing, **args)


def test_case_and_disclosure_scope_must_match_the_exact_selected_case() -> None:
    authorization, pricing, now = _contracts()
    with pytest.raises(ValueError, match="authorization_cases_mismatch"):
        validate_live_authorization(
            authorization,
            pricing,
            run_id=authorization.run_id,
            provider_id="openai",
            model_id=authorization.model_id,
            suite_id="python-maintenance-heldout-v2",
            suite_version="2.0.0",
            manifest_sha256="a" * 64,
            case_ids=("case-102",),
            source_paths=("src/target.py",),
            image_digest="sha256:" + "b" * 64,
            now=now,
        )

    narrowed = authorization.model_copy(
        update={
            "disclosure": authorization.disclosure.model_copy(
                update={"source_paths": ("src/other.py",)}
            )
        }
    )
    with pytest.raises(ValueError, match="authorization_disclosure_mismatch"):
        _validate(narrowed, pricing, now)


def test_expired_authorization_is_rejected() -> None:
    authorization, pricing, now = _contracts()
    expired = authorization.model_copy(update={"expires_at": now})

    with pytest.raises(ValueError, match="authorization_expired"):
        _validate(expired, pricing, now)


def test_missing_required_disclosure_scope_is_rejected() -> None:
    authorization, pricing, now = _contracts()
    no_feedback = authorization.model_copy(
        update={
            "disclosure": authorization.disclosure.model_copy(
                update={"allow_public_verification_feedback": False}
            )
        }
    )

    with pytest.raises(ValueError, match="authorization_disclosure_mismatch"):
        _validate(no_feedback, pricing, now)

    no_patch = authorization.model_copy(
        update={
            "disclosure": authorization.disclosure.model_copy(update={"allow_patch_content": False})
        }
    )
    with pytest.raises(ValueError, match="authorization_disclosure_mismatch"):
        _validate(no_patch, pricing, now)


def test_stale_or_mismatched_pricing_fails_closed() -> None:
    authorization, pricing, now = _contracts()
    stale = pricing.model_copy(update={"expires_at": now})
    wrong_model = pricing.model_copy(update={"model_id": "other-model"})

    with pytest.raises(ValueError, match="pricing_stale"):
        _validate(authorization, stale, now)
    with pytest.raises(ValueError, match="pricing_model_mismatch"):
        _validate(authorization, wrong_model, now)


def test_priced_worst_case_token_budget_must_fit_operator_spend_ceiling() -> None:
    authorization, pricing, now = _contracts()
    too_low = authorization.model_copy(update={"max_estimated_spend_usd": Decimal("0.01")})

    with pytest.raises(ValueError, match="spend_ceiling_too_low"):
        _validate(too_low, pricing, now)


def test_invalid_unbounded_authorization_values_are_rejected_by_schema() -> None:
    authorization, _, _ = _contracts()

    with pytest.raises(ValueError):
        LiveEvaluationAuthorization.model_validate(
            authorization.model_dump() | {"max_concurrency": 2}, strict=True
        )
    with pytest.raises(ValueError):
        LiveEvaluationAuthorization.model_validate(
            authorization.model_dump() | {"max_repair_attempts": 2}, strict=True
        )


def test_live_authorization_is_atomically_consumed_once(tmp_path: Path) -> None:
    authorization, _, _ = _contracts()
    state_root = tmp_path / "state"

    claim_live_authorization_once(authorization, state_root=state_root)

    claims = tuple(state_root.glob("*.claimed"))
    assert len(claims) == 1
    assert claims[0].read_bytes() == b""
    assert stat.S_IMODE(claims[0].stat().st_mode) == 0o600
    with pytest.raises(ValueError, match="live_authorization_replayed"):
        claim_live_authorization_once(authorization, state_root=state_root)


def test_gemini_authorization_cannot_replay_consumed_openai_run(tmp_path: Path) -> None:
    openai_authorization, _, _ = _contracts()
    gemini_authorization = openai_authorization.model_copy(
        update={"provider_id": "gemini", "model_id": "gemini-3.5-flash-lite"}
    )
    state_root = tmp_path / "state"

    claim_live_authorization_once(openai_authorization, state_root=state_root)

    with pytest.raises(ValueError, match="live_authorization_replayed"):
        claim_live_authorization_once(gemini_authorization, state_root=state_root)


def test_replay_claim_is_atomic_across_competing_threads(tmp_path: Path) -> None:
    authorization, _, _ = _contracts()
    state_root = tmp_path / "state"
    barrier = Barrier(2)

    def attempt_claim() -> bool:
        barrier.wait(timeout=2)
        try:
            claim_live_authorization_once(authorization, state_root=state_root)
            return True
        except ValueError as error:
            if str(error) != "live_authorization_replayed":
                raise
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = tuple(pool.map(lambda _: attempt_claim(), range(2)))

    assert sorted(outcomes) == [False, True]
    assert len(tuple(state_root.glob("*.claimed"))) == 1


def test_replay_claim_is_atomic_across_processes(tmp_path: Path) -> None:
    authorization, _, _ = _contracts()
    state_root = tmp_path / "state"
    context = get_context("spawn")
    queue = context.Queue()
    workers = [
        context.Process(
            target=_claim_in_process,
            args=(authorization, str(state_root), queue),
        )
        for _ in range(2)
    ]
    for worker in workers:
        worker.start()
    outcomes = [queue.get(timeout=10) for _ in workers]
    for worker in workers:
        worker.join(timeout=10)
        assert worker.exitcode == 0

    assert sorted(outcomes) == ["claimed", "live_authorization_replayed"]
    assert len(tuple(state_root.glob("*.claimed"))) == 1


@pytest.mark.parametrize(
    "failed_sync", ["file", "directory"], ids=["claim-file", "claim-directory"]
)
def test_claim_sync_failures_fail_closed_and_keep_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_sync: str
) -> None:
    import repopilot.application.live_evaluation as live_evaluation

    authorization, _, _ = _contracts()
    state_root = tmp_path / "state"
    original_fsync = live_evaluation.os.fsync

    def fail_selected_sync(descriptor: int) -> None:
        descriptor_stat = live_evaluation.os.fstat(descriptor)
        is_claim_file = stat.S_ISREG(descriptor_stat.st_mode)
        root_stat = state_root.stat()
        is_claim_directory = stat.S_ISDIR(descriptor_stat.st_mode) and (
            descriptor_stat.st_dev,
            descriptor_stat.st_ino,
        ) == (root_stat.st_dev, root_stat.st_ino)
        if (failed_sync == "file" and is_claim_file) or (
            failed_sync == "directory" and is_claim_directory
        ):
            raise OSError("injected sync failure")
        original_fsync(descriptor)

    monkeypatch.setattr(live_evaluation.os, "fsync", fail_selected_sync)
    with pytest.raises(OSError, match="injected sync failure"):
        claim_live_authorization_once(authorization, state_root=state_root)

    claims = tuple(state_root.glob("*.claimed"))
    assert len(claims) == 1
    assert stat.S_IMODE(claims[0].stat().st_mode) == 0o600


def test_gpt_5_mini_proposed_token_caps_cost_eleven_mills_at_current_standard_rates() -> None:
    authorization, pricing, now = _contracts()
    authorization = authorization.model_copy(
        update={
            "model_id": "gpt-5-mini",
            "max_input_tokens": 12_000,
            "max_output_tokens": 4_000,
            "max_estimated_spend_usd": Decimal("0.02"),
        }
    )
    pricing = pricing.model_copy(
        update={
            "model_id": "gpt-5-mini",
            "input_usd_per_million_tokens": Decimal("0.25"),
            "output_usd_per_million_tokens": Decimal("2.00"),
        }
    )

    preflight = _validate(authorization, pricing, now)

    assert preflight.worst_case_estimated_cost_usd == Decimal("0.011")
    assert preflight.worst_case_estimated_cost_usd < authorization.max_estimated_spend_usd
