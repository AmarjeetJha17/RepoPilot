"""Pure report-mapping contracts for verified source application."""

from __future__ import annotations

import pytest

from repopilot.application.source_application import ApplicationApprovalState
from repopilot.application.verified_source_application import _approval_state
from repopilot.security.approval import (
    ApprovalConsumptionState,
    ApprovalReasonCode,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("reason", "state", "expected"),
    [
        (
            ApprovalReasonCode.EXPIRED,
            ApprovalConsumptionState.EXPIRED,
            ApplicationApprovalState.EXPIRED,
        ),
        (
            ApprovalReasonCode.CANCELLED,
            None,
            ApplicationApprovalState.CANCELLED,
        ),
        (
            ApprovalReasonCode.CANCELLED,
            ApprovalConsumptionState.REVOKED,
            ApplicationApprovalState.REVOKED,
        ),
        (
            ApprovalReasonCode.USER_DENIED,
            ApprovalConsumptionState.REJECTED,
            ApplicationApprovalState.DENIED,
        ),
        (None, None, ApplicationApprovalState.DENIED),
    ],
)
def test_approval_outcome_maps_to_distinct_safe_report_state(
    reason: ApprovalReasonCode | None,
    state: ApprovalConsumptionState | None,
    expected: ApplicationApprovalState,
) -> None:
    assert _approval_state(reason, state) is expected
