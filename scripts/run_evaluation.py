"""Run the versioned synthetic evaluation suite in an explicit execution mode."""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
from pathlib import Path

from repopilot.evaluation.manifest import load_manifest
from repopilot.evaluation.models import EvaluationMode
from repopilot.evaluation.reporting import report_json
from repopilot.evaluation.runner import EvaluationConfig, EvaluationRunner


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
    config = EvaluationConfig(
        mode=EvaluationMode(args.mode),
        case_ids=None if args.case_ids is None else tuple(args.case_ids),
        repetitions=args.repetitions,
        seed=args.seed,
        randomize_order=args.randomize_order,
        image=args.image,
        docker_context=args.docker_context,
    )
    runner = EvaluationRunner(suite, repo_revision=_repo_revision(repository))
    report = asyncio.run(runner.run(config))
    return report_json(report)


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
