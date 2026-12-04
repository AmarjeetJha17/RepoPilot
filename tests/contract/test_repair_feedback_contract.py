import pytest
from pydantic import ValidationError

from repopilot.application.repair_loop import (
    VerificationFeedbackCheck,
    VerificationFeedbackProjection,
)


def test_feedback_contract_has_only_safe_fields_and_fixed_version():
    projection = VerificationFeedbackProjection(
        schema="safe-verification-v1",
        candidate_sha256="a" * 64,
        checks=(
            VerificationFeedbackCheck(
                check_id="pytest",
                status="failed",
                failure_category="check_failed",
                exit_code=1,
                relative_paths=("tests/test_public.py",),
            ),
        ),
    )

    assert projection.model_dump(mode="json", by_alias=True) == {
        "schema": "safe-verification-v1",
        "candidate_sha256": "a" * 64,
        "checks": [
            {
                "check_id": "pytest",
                "status": "failed",
                "failure_category": "check_failed",
                "exit_code": 1,
                "relative_paths": ["tests/test_public.py"],
            }
        ],
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"relative_paths": ("/home/user/tests/test.py",)},
        {"relative_paths": ("tests/../private.py",)},
        {"exit_code": 256},
        {"stdout": "private output"},
    ],
)
def test_feedback_contract_rejects_unbounded_or_unreviewed_fields(changes):
    values = {
        "check_id": "pytest",
        "status": "failed",
        "failure_category": "check_failed",
        "exit_code": 1,
        "relative_paths": ("tests/test_public.py",),
    }
    with pytest.raises(ValidationError):
        VerificationFeedbackCheck(**(values | changes))
