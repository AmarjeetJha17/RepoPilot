"""Run the offline synthetic model-generated patch proposal demonstration."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict

from repopilot.application.patch_proposal_demo import run_patch_proposal_demo


def main() -> int:
    report = asyncio.run(run_patch_proposal_demo())
    print(json.dumps(asdict(report), sort_keys=True))
    return 0 if report.outcome == "staged" else 1


if __name__ == "__main__":
    raise SystemExit(main())
