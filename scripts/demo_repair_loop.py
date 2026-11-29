"""Run the offline repair demonstration or an explicit pinned-image Docker probe."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.application.repair_demo import run_repair_loop_demo
from repopilot.sandbox.docker_backend import DockerContext, ReadinessStatus, diagnose_docker
from repopilot.sandbox.execution import SandboxConfig


async def _run(image: str | None, context: DockerContext) -> dict[str, object]:
    if image is None:
        return asdict(await run_repair_loop_demo())
    config = SandboxConfig(image)
    with TemporaryDirectory(prefix="repopilot-repair-preflight-") as temporary:
        readiness = await diagnose_docker(config, Path(temporary), docker_context=context)
    if readiness.status is not ReadinessStatus.READY:
        return {
            "outcome": "staged_not_verified",
            "docker_probe": "NOT_RUN",
            "reason": readiness.reason.value,
            "real_backend_used": False,
            "live_application_enabled": False,
        }
    return asdict(await run_repair_loop_demo(approved_image=image, docker_context=context.value))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="Explicitly approved local image@sha256 digest")
    parser.add_argument(
        "--docker-context",
        choices=[context.value for context in DockerContext],
        default=DockerContext.DEFAULT.value,
    )
    parser.add_argument("--json", action="store_true", help="Print the metadata report as JSON")
    args = parser.parse_args()
    report = asyncio.run(_run(args.image, DockerContext(args.docker_context)))
    if args.json or args.image:
        print(json.dumps(report, sort_keys=True))
    else:
        print(
            f"outcome={report['outcome']} docker_probe={report['docker_probe']} "
            f"candidates={report['candidate_count']} repairs={report['repair_attempts']} "
            f"source_unchanged={report['source_repository_unchanged']}"
        )
    return 0 if report.get("outcome") in {"staged_not_verified", "verified_checks_passed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
