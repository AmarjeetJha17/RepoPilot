"""The Gemini demo uses injected responses only and exposes only approved tools."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.integration


def test_gemini_offline_demo_is_deterministic_and_never_contacts_provider() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/demo_gemini_offline.py"],
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    )

    assert json.loads(result.stdout) == {
        "mode": "offline_injected_gemini",
        "provider_contacted": False,
        "automatic_function_execution": False,
        "request_count": 1,
        "tool_calls": ["propose_patch"],
        "tool_schema_names": ["repo_read_text", "propose_patch"],
    }
