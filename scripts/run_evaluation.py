"""Run the versioned synthetic evaluation suite in an explicit execution mode."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import stat
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from repopilot.application.live_evaluation import (
    LiveEvaluationAuthorization,
    LivePricingConfiguration,
)
from repopilot.evaluation.manifest import load_manifest
from repopilot.evaluation.models import EvaluationMode
from repopilot.evaluation.reporting import report_json
from repopilot.evaluation.runner import EvaluationConfig, EvaluationRunner
from repopilot.providers.base import ModelIdentifier, ModelProvider


def _repo_revision(repository: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        capture_output=True,
        check=True,
        text=True,
        timeout=5,
    )
    revision = result.stdout.strip()
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise ValueError("Git returned an invalid repository revision")
    return revision


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=tuple(mode.value for mode in EvaluationMode),
        default=EvaluationMode.STATIC.value,
    )
    parser.add_argument(
        "--case", dest="case_ids", action="append", help="Select a case ID; repeatable."
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--randomize-order", action="store_true")
    parser.add_argument(
        "--suite-root",
        type=Path,
        help="Public suite directory containing manifest.json and fixtures/.",
    )
    parser.add_argument(
        "--image",
        help="Pre-provisioned local image@sha256 digest for real Docker mode; never pulled.",
    )
    parser.add_argument(
        "--private-root",
        type=Path,
        default=Path(os.environ["REPOPILOT_PRIVATE_BENCHMARK_ROOT"])
        if os.environ.get("REPOPILOT_PRIVATE_BENCHMARK_ROOT")
        else None,
        help="Operator-provided private evaluator data directory outside this repository.",
    )
    parser.add_argument("--docker-context", choices=("default", "rootless"), default="default")
    parser.add_argument(
        "--live-authorization", type=Path, help="External operator authorization JSON file."
    )
    parser.add_argument("--pricing", type=Path, help="External operator pricing JSON file.")
    parser.add_argument("--provider", choices=("openai", "gemini"), default="openai")
    parser.add_argument("--model", dest="live_model_id")
    parser.add_argument(
        "--confirm-live-run",
        help="Exact authorization run UUID typed by the operator; never a blanket approval.",
    )
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="Explicitly opt into the paid provider request after all preflight gates pass.",
    )
    parser.add_argument(
        "--dry-run-live",
        action="store_true",
        help=(
            "Validate live authorization and print bounded case/spend limits without provider I/O."
        ),
    )
    return parser


def _suite_root(repository: Path, configured: Path | None) -> Path:
    root = configured or (repository / "benchmarks" / "suites" / "python-maintenance-v1")
    return root.resolve(strict=True)


def _run(args: argparse.Namespace) -> str:
    repository = Path(__file__).resolve().parents[1]
    suite_root = _suite_root(repository, args.suite_root)
    suite = load_manifest(
        suite_root / "manifest.json",
        benchmark_root=suite_root / "fixtures",
        private_root=args.private_root,
    )
    authorization = None
    pricing = None
    if args.live_authorization is not None:
        authorization = LiveEvaluationAuthorization.model_validate_json(
            _read_operator_configuration(args.live_authorization, repository), strict=True
        )
    if args.pricing is not None:
        pricing = LivePricingConfiguration.model_validate_json(
            _read_operator_configuration(args.pricing, repository), strict=True
        )
    model_id = args.live_model_id or (
        "gemini-3.5-flash-lite" if args.provider == "gemini" else None
    )
    if args.provider == "gemini" and model_id != "gemini-3.5-flash-lite":
        raise ValueError("unsupported_gemini_model")
    config = EvaluationConfig(
        mode=EvaluationMode(args.mode),
        case_ids=None if args.case_ids is None else tuple(args.case_ids),
        repetitions=args.repetitions,
        seed=args.seed,
        randomize_order=args.randomize_order,
        image=args.image,
        docker_context=args.docker_context,
        live_authorization=authorization,
        live_pricing=pricing,
        live_confirmed_run_id=args.confirm_live_run,
        live_model_id=model_id,
        live_provider_id=args.provider,
        live_execute=args.execute_live or args.dry_run_live,
    )
    runner = EvaluationRunner(
        suite,
        repo_revision=_repo_revision(repository),
        live_session_factory=(
            _openai_live_session if args.provider == "openai" else _gemini_live_session
        )
        if args.execute_live
        else None,
    )
    if args.dry_run_live:
        if config.mode is not EvaluationMode.LIVE_MODEL:
            raise ValueError("--dry-run-live requires --mode live_model")
        cases = runner._select_cases(config)
        image_digest = None if config.image is None else _image_digest(config.image)
        preflight, code = runner._live_preflight(config, cases, image_digest)
        if code is not None or preflight is None:
            raise ValueError(code or "live_preflight_failed")
        return json.dumps(
            {
                "status": "NOT_RUN",
                "case_count": preflight.case_count,
                "max_model_requests": preflight.max_model_requests,
                "max_concurrency": preflight.max_concurrency,
                "model": config.live_model_id,
                "pricing_version": preflight.pricing_version,
                "worst_case_estimated_cost_usd": str(preflight.worst_case_estimated_cost_usd),
                "provider_contacted": False,
            },
            sort_keys=True,
        )
    if args.execute_live and config.mode is not EvaluationMode.LIVE_MODEL:
        raise ValueError("--execute-live requires --mode live_model")
    report = asyncio.run(runner.run(config))
    return report_json(report)


def _image_digest(image: str) -> str:
    from repopilot.evaluation.runner import _pinned_image_digest

    return _pinned_image_digest(image)


def _read_operator_configuration(path: Path, repository: Path) -> str:
    resolved = path.resolve(strict=True)
    if resolved.is_relative_to(repository.resolve()):
        raise ValueError("live_configuration_must_be_external")
    if os.name == "posix" and stat.S_IMODE(resolved.stat().st_mode) & 0o077:
        raise ValueError("live_configuration_permissions_too_broad")
    return resolved.read_text(encoding="utf-8")


@asynccontextmanager
async def _openai_live_session(
    run_id: UUID,
    model: ModelIdentifier,
    workspace_binding: object,
    approved_path: str,
    approved_sha256: str,
    authorization: LiveEvaluationAuthorization,
) -> AsyncIterator[ModelProvider]:
    """Construct a no-retry OpenAI session only after runner preflight is complete."""
    from repopilot.providers.adapters.openai import OpenAIModelProvider

    provider = OpenAIModelProvider()
    try:
        with provider.live_evaluation_session(
            run_id=run_id,
            model=model,
            workspace_binding=workspace_binding,
            approved_path=approved_path,
            approved_sha256=approved_sha256,
            max_requests=authorization.max_model_requests,
            max_input_tokens=authorization.max_input_tokens,
            max_output_tokens=authorization.max_output_tokens,
        ) as session:
            yield session
    finally:
        await provider.close()


@asynccontextmanager
async def _gemini_live_session(
    run_id: UUID,
    model: ModelIdentifier,
    workspace_binding: object,
    approved_path: str,
    approved_sha256: str,
    authorization: LiveEvaluationAuthorization,
) -> AsyncIterator[ModelProvider]:
    """Construct a no-retry Gemini session only after runner preflight is complete."""
    from repopilot.providers.adapters.gemini import GeminiModelProvider

    provider = GeminiModelProvider()
    try:
        with provider.live_evaluation_session(
            run_id=run_id,
            model=model,
            workspace_binding=workspace_binding,
            approved_path=approved_path,
            approved_sha256=approved_sha256,
            max_requests=authorization.max_model_requests,
            max_input_tokens=authorization.max_input_tokens,
            max_output_tokens=authorization.max_output_tokens,
        ) as session:
            yield session
    finally:
        await provider.close()


def main() -> int:
    args = _parser().parse_args()
    try:
        print(_run(args))
    except (OSError, RuntimeError, TimeoutError, ValueError, subprocess.SubprocessError) as error:
        print(f"evaluation failed: {type(error).__name__}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
