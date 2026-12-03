"""Live CLI dry-run validation performs no provider I/O."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from scripts.run_evaluation import _parser, _run

from repopilot.application.live_evaluation import (
    LiveDisclosureGrant,
    LiveEvaluationAuthorization,
    LivePricingConfiguration,
)
from repopilot.evaluation.manifest import load_manifest

pytestmark = pytest.mark.unit


def test_provider_selector_accepts_gemini_without_live_execution() -> None:
    args = _parser().parse_args(["--mode", "live_model", "--provider", "gemini"])

    assert args.provider == "gemini"
    assert args.execute_live is False


@pytest.mark.parametrize(
    ("provider", "model", "pass_model"),
    [
        ("openai", "gpt-test-model", True),
        ("gemini", "gemini-3.5-flash-lite", False),
    ],
)
def test_live_dry_run_reports_limits_without_constructing_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str,
    pass_model: bool,
) -> None:
    monkeypatch.delenv("REPOPILOT_PRIVATE_BENCHMARK_ROOT", raising=False)
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    suite = load_manifest(
        suite_root / "manifest.json",
        benchmark_root=suite_root / "fixtures",
    )
    case = suite.manifest.cases[0]
    run_id = uuid4()
    now = datetime.now(UTC)
    authorization = LiveEvaluationAuthorization(
        schema_version=1,
        authorization_id="approval-test",
        run_id=run_id,
        provider_id=provider,
        model_id=model,
        suite_id=suite.manifest.suite_id,
        suite_version=suite.manifest.suite_version,
        manifest_sha256=suite.manifest_sha256,
        case_ids=(case.id,),
        disclosure=LiveDisclosureGrant(
            allow_public_task=True,
            allow_candidate_source=True,
            allow_patch_content=True,
            allow_public_verification_feedback=True,
            source_paths=case.allowed_modification_paths,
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
        version="test-pricing",
        provider_id=provider,
        model_id=model,
        currency="USD",
        input_usd_per_million_tokens=Decimal("5"),
        output_usd_per_million_tokens=Decimal("15"),
        effective_at=now - timedelta(minutes=1),
        expires_at=now + timedelta(hours=1),
    )
    authorization_path = tmp_path / "authorization.json"
    pricing_path = tmp_path / "pricing.json"
    authorization_path.write_text(authorization.model_dump_json(), encoding="utf-8")
    pricing_path.write_text(pricing.model_dump_json(), encoding="utf-8")
    authorization_path.chmod(0o600)
    pricing_path.chmod(0o600)
    args = _parser().parse_args(
        [
            "--mode",
            "live_model",
            "--suite-root",
            str(suite_root),
            "--case",
            case.id,
            "--image",
            "example.invalid/python@sha256:" + "b" * 64,
            "--live-authorization",
            str(authorization_path),
            "--pricing",
            str(pricing_path),
            "--provider",
            provider,
            *(["--model", model] if pass_model else []),
            "--confirm-live-run",
            str(run_id),
            "--dry-run-live",
        ]
    )

    result = json.loads(_run(args))

    assert result == {
        "status": "NOT_RUN",
        "case_count": 1,
        "max_model_requests": 4,
        "max_concurrency": 1,
        "model": model,
        "pricing_version": "test-pricing",
        "worst_case_estimated_cost_usd": "0.0125",
        "provider_contacted": False,
    }
