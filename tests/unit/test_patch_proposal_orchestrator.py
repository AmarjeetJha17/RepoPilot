"""Application workflow tests for authorized proposal staging."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID

import pytest

from repopilot.agent.budget import BudgetConfig
from repopilot.agent.contracts import ToolCall
from repopilot.agent.multistep import MultiStepConfig
from repopilot.application.patch_proposals import (
    PatchProposalOrchestrator,
    PatchProposalStatus,
    PatchProposalWorkflowError,
)
from repopilot.providers.base import (
    FinishReason,
    InvalidProviderResponseError,
    ModelIdentifier,
    ProviderIncompleteError,
    ProviderTimeoutError,
    TextResponse,
    TokenUsage,
    ToolCallResponse,
)
from repopilot.providers.mock import MockModelProvider
from repopilot.sandbox.patches import (
    DiffPreview,
    FileChangeSummary,
    PatchComparisonResult,
    PatchFailure,
    PatchStagingResult,
    PatchStagingStatus,
    PatchValidationResult,
)
from repopilot.tools import create_readonly_tool_registry

pytestmark = pytest.mark.unit

MODEL = ModelIdentifier("mock", "proposal-test")
RUN_ID = UUID("019b8cf0-7f3f-7a8b-a27b-46eea4b67920")
PROPOSAL = ToolCall(
    "proposal-1",
    "propose_patch",
    {
        "schema_version": 1,
        "replacements": [
            {
                "path": "src/add.py",
                "operation": "replace_text",
                "expected_sha256": "a" * 64,
                "content": "def add(a, b):\n    return a + b\n",
            }
        ],
    },
)


class _Dispatcher:
    run_id = str(RUN_ID)

    def __init__(self, bound: bool = True) -> None:
        self.bound = bound
        self.calls: list[ToolCall] = []

    def is_bound_to(self, _manager, _handle, run_id: UUID) -> bool:
        return self.bound and run_id == RUN_ID

    def dispatch(self, call: ToolCall):
        self.calls.append(call)
        raise AssertionError("Proposal calls must not reach the read-only dispatcher.")


class _Stager:
    def __init__(
        self,
        staging: PatchStagingResult | None = None,
        valid: bool = True,
        diff: DiffPreview | None = None,
        stage_error: bool = False,
        cancel_validation: bool = False,
        cancel_stage: bool = False,
    ) -> None:
        self.staging = staging or PatchStagingResult(
            PatchStagingStatus.STAGED,
            (FileChangeSummary("src/add.py", "a" * 64, "b" * 64),),
        )
        self.valid = valid
        self.diff = diff or DiffPreview("--- a/src/add.py\n+++ b/src/add.py\n", False, 30, 2)
        self.stage_error = stage_error
        self.cancel_validation = cancel_validation
        self.cancel_stage = cancel_stage
        self.stage_calls = 0
        self.comparison = PatchComparisonResult((), (), ())

    def is_bound_to_run(self, _manager, _handle, run_id: str) -> bool:
        return run_id == str(RUN_ID)

    def compare_to_baseline(self) -> PatchComparisonResult:
        return self.comparison

    def validate_proposal(self, _proposal) -> PatchValidationResult:
        if self.cancel_validation:
            asyncio.current_task().cancel()
        return PatchValidationResult(
            self.valid, None if self.valid else PatchFailure.SOURCE_CHANGED
        )

    def stage(self, _proposal) -> PatchStagingResult:
        self.stage_calls += 1
        if self.stage_error:
            raise OSError("synthetic stage failure")
        if self.cancel_stage:
            asyncio.current_task().cancel()
        return self.staging

    def generate_diff(self) -> DiffPreview:
        return self.diff


def _workflow(
    *, bound: bool = True, stager: _Stager | None = None, baseline_digest: str = "a" * 64
):
    dispatcher = _Dispatcher(bound)
    stager = stager or _Stager()
    handle = SimpleNamespace(
        baseline=SimpleNamespace(
            files=(SimpleNamespace(path="src/add.py", sha256=baseline_digest),)
        )
    )
    workflow = PatchProposalOrchestrator(
        provider=MockModelProvider(
            (ToolCallResponse(MODEL, (PROPOSAL,), FinishReason.TOOL_CALLS),)
        ),
        registry=create_readonly_tool_registry(),
        dispatcher=dispatcher,
        manager=object(),
        handle=handle,
        stager=stager,
    )
    config = MultiStepConfig(
        "Fix addition.",
        MODEL,
        RUN_ID,
        budget_limits=BudgetConfig(
            max_model_requests=2,
            max_run_seconds=20,
            max_tool_calls_per_response=2,
            max_total_tool_calls=2,
        ),
    )
    return workflow, dispatcher, stager, config


def test_staging_defaults_to_proposal_only() -> None:
    workflow, dispatcher, stager, config = _workflow()

    result = asyncio.run(workflow.run(config))

    assert result.status is PatchProposalStatus.PROPOSAL_ONLY
    assert result.run.patch_proposal is not None
    assert stager.stage_calls == 0
    assert result.staging is None
    assert dispatcher.calls == []


def test_trusted_staging_gate_calls_stager_and_returns_labeled_diff() -> None:
    workflow, _dispatcher, stager, config = _workflow()

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.STAGED
    assert stager.stage_calls == 1
    assert result.staging.status is PatchStagingStatus.STAGED
    assert result.diff.text.startswith("--- a/src/add.py")
    assert result.diff_trust == "untrusted_model_generated"


def test_deadline_expiring_during_provider_work_blocks_late_patch_staging() -> None:
    clock_value = 10.0
    deadline_at = 12.0

    class SlowProvider:
        allows_repository_feedback = False

        async def next_action(self, _request):
            nonlocal clock_value
            clock_value = deadline_at
            return ToolCallResponse(MODEL, (PROPOSAL,), FinishReason.TOOL_CALLS)

    dispatcher = _Dispatcher()
    stager = _Stager()
    handle = SimpleNamespace(
        baseline=SimpleNamespace(files=(SimpleNamespace(path="src/add.py", sha256="a" * 64),))
    )
    workflow = PatchProposalOrchestrator(
        provider=SlowProvider(),  # type: ignore[arg-type]
        registry=create_readonly_tool_registry(),
        dispatcher=dispatcher,
        manager=object(),
        handle=handle,
        stager=stager,
        monotonic=lambda: clock_value,
    )
    config = MultiStepConfig(
        "Fix addition.",
        MODEL,
        RUN_ID,
        budget_limits=BudgetConfig(
            max_model_requests=2,
            max_run_seconds=20,
            max_tool_calls_per_response=2,
            max_total_tool_calls=2,
            deadline_at=deadline_at,
        ),
    )

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.PARTIAL
    assert result.failure_code == "wall_time_deadline_exceeded"
    assert stager.stage_calls == 0


def test_deadline_expiring_during_proposal_validation_blocks_staging() -> None:
    clock_value = 10.0
    deadline_at = 12.0

    class ExpiringStager(_Stager):
        def validate_proposal(self, proposal):
            nonlocal clock_value
            result = super().validate_proposal(proposal)
            clock_value = deadline_at
            return result

    dispatcher = _Dispatcher()
    stager = ExpiringStager()
    handle = SimpleNamespace(
        baseline=SimpleNamespace(files=(SimpleNamespace(path="src/add.py", sha256="a" * 64),))
    )
    workflow = PatchProposalOrchestrator(
        provider=MockModelProvider(
            (ToolCallResponse(MODEL, (PROPOSAL,), FinishReason.TOOL_CALLS),)
        ),
        registry=create_readonly_tool_registry(),
        dispatcher=dispatcher,
        manager=object(),
        handle=handle,
        stager=stager,
        monotonic=lambda: clock_value,
    )
    config = MultiStepConfig(
        "Fix addition.",
        MODEL,
        RUN_ID,
        budget_limits=BudgetConfig(
            max_model_requests=2,
            max_run_seconds=20,
            max_tool_calls_per_response=2,
            max_total_tool_calls=2,
            deadline_at=deadline_at,
        ),
    )

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.PARTIAL
    assert result.failure_code == "wall_time_deadline_exceeded"
    assert stager.stage_calls == 0


def test_workspace_or_run_mismatch_rejects_before_provider_request() -> None:
    workflow, _dispatcher, _stager, config = _workflow(bound=False)

    with pytest.raises(PatchProposalWorkflowError) as caught:
        asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert caught.value.reason is PatchFailure.WORKSPACE_MISMATCH


def test_partial_staging_is_not_reported_as_success() -> None:
    partial = PatchStagingResult(PatchStagingStatus.PARTIAL, reason=PatchFailure.PARTIAL)
    workflow, _dispatcher, _stager, config = _workflow(stager=_Stager(staging=partial))

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.PARTIAL
    assert result.staging.status is PatchStagingStatus.PARTIAL


def test_stale_proposal_hash_fails_before_staging() -> None:
    workflow, _dispatcher, stager, config = _workflow(baseline_digest="c" * 64)

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.INVALID_PROPOSAL
    assert result.failure_code == PatchFailure.SOURCE_CHANGED.value
    assert stager.stage_calls == 0


def test_trusted_modification_allowlist_rejects_unlisted_proposal_before_staging() -> None:
    workflow, _dispatcher, stager, config = _workflow()

    result = asyncio.run(
        workflow.run(
            config,
            allow_staged_writes=True,
            allowed_paths=("src/other.py",),
        )
    )

    assert result.status is PatchProposalStatus.INVALID_PROPOSAL
    assert result.failure_code == "disallowed_source_path"
    assert stager.stage_calls == 0


def test_malformed_proposal_uses_stable_redacted_failure_code() -> None:
    dispatcher = _Dispatcher()
    stager = _Stager()
    handle = SimpleNamespace(
        baseline=SimpleNamespace(files=(SimpleNamespace(path="src/add.py", sha256="a" * 64),))
    )
    workflow = PatchProposalOrchestrator(
        provider=MockModelProvider(
            (
                ToolCallResponse(
                    MODEL,
                    (ToolCall("proposal-invalid", "propose_patch", {}),),
                    FinishReason.TOOL_CALLS,
                ),
            )
        ),
        registry=create_readonly_tool_registry(),
        dispatcher=dispatcher,
        manager=object(),
        handle=handle,
        stager=stager,
    )
    config = MultiStepConfig("Fix addition.", MODEL, RUN_ID)

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.NO_PROPOSAL
    assert result.failure_code == "malformed_arguments"
    assert stager.stage_calls == 0


def test_invalid_workspace_validation_fails_before_staging() -> None:
    workflow, _dispatcher, stager, config = _workflow(stager=_Stager(valid=False))

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.INVALID_PROPOSAL
    assert result.staging.reason is PatchFailure.SOURCE_CHANGED
    assert stager.stage_calls == 0


def test_cancellation_before_stage_does_not_write() -> None:
    workflow, _dispatcher, stager, config = _workflow(stager=_Stager(cancel_validation=True))

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.CANCELLED
    assert result.cancelled
    assert stager.stage_calls == 0


def test_trusted_generated_patch_byte_cap_is_checked_before_staging() -> None:
    workflow, _dispatcher, stager, config = _workflow()

    result = asyncio.run(
        workflow.run(config, allow_staged_writes=True, max_generated_patch_bytes=4)
    )

    assert result.status is PatchProposalStatus.INVALID_PROPOSAL
    assert result.failure_code == PatchFailure.LIMIT_EXCEEDED.value
    assert stager.stage_calls == 0


def test_denied_stage_and_truncated_diff_are_reported() -> None:
    denied = PatchStagingResult(PatchStagingStatus.FAILED, reason=PatchFailure.POLICY_DENIED)
    workflow, _dispatcher, _stager, config = _workflow(stager=_Stager(staging=denied))

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.STAGING_FAILED
    assert result.failure_code == PatchFailure.POLICY_DENIED.value
    assert result.diff is None


def test_successful_staging_preserves_diff_truncation_metadata() -> None:
    truncated = DiffPreview("--- a/src/add.py\n... truncated ...\n", True, 900, 40)
    workflow, _dispatcher, _stager, config = _workflow(stager=_Stager(diff=truncated))

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.STAGED
    assert result.diff.truncated
    assert result.diff.total_bytes == 900
    assert result.diff_trust == "untrusted_model_generated"


def test_stage_exception_returns_safe_failure_without_retry() -> None:
    workflow, _dispatcher, stager, config = _workflow(stager=_Stager(stage_error=True))

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.STAGING_FAILED
    assert result.failure_code == PatchFailure.STAGING_FAILED.value
    assert stager.stage_calls == 1


def test_cancellation_during_stage_reports_observed_stage_result() -> None:
    workflow, _dispatcher, stager, config = _workflow(stager=_Stager(cancel_stage=True))

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.STAGED
    assert result.cancelled
    assert stager.stage_calls == 1


def test_staging_workspace_changed_before_run_fails_closed() -> None:
    stager = _Stager()
    stager.comparison = PatchComparisonResult(("src/add.py",), (), ())
    workflow, _dispatcher, _stager, config = _workflow(stager=stager)

    with pytest.raises(PatchProposalWorkflowError) as caught:
        asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert caught.value.reason is PatchFailure.WORKSPACE_MISMATCH
    assert stager.stage_calls == 0


def test_plain_text_response_is_not_reported_as_an_undifferentiated_no_proposal() -> None:
    dispatcher = _Dispatcher()
    stager = _Stager()
    handle = SimpleNamespace(
        baseline=SimpleNamespace(files=(SimpleNamespace(path="src/add.py", sha256="a" * 64),))
    )
    workflow = PatchProposalOrchestrator(
        provider=MockModelProvider(
            (TextResponse(MODEL, "I will inspect the task.", FinishReason.STOP),)
        ),
        registry=create_readonly_tool_registry(),
        dispatcher=dispatcher,
        manager=object(),
        handle=handle,
        stager=stager,
    )
    config = MultiStepConfig(
        "Fix addition.",
        MODEL,
        RUN_ID,
        budget_limits=BudgetConfig(
            max_model_requests=2,
            max_run_seconds=20,
            max_tool_calls_per_response=2,
            max_total_tool_calls=2,
        ),
    )

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.status is PatchProposalStatus.NO_PROPOSAL
    assert result.failure_code == "plain_text_response"
    assert result.run.outcome.value == "text_response"
    assert result.run.budget_snapshot.model_requests == 1
    assert stager.stage_calls == 0


def test_invalid_provider_tool_output_is_classified_and_keeps_usage() -> None:
    dispatcher = _Dispatcher()
    stager = _Stager()
    handle = SimpleNamespace(
        baseline=SimpleNamespace(files=(SimpleNamespace(path="src/add.py", sha256="a" * 64),))
    )
    provider_error = InvalidProviderResponseError(
        TokenUsage(input_tokens=17, output_tokens=9), failure_code="invalid_tool_call"
    )
    workflow = PatchProposalOrchestrator(
        provider=MockModelProvider((provider_error,)),
        registry=create_readonly_tool_registry(),
        dispatcher=dispatcher,
        manager=object(),
        handle=handle,
        stager=stager,
    )
    config = MultiStepConfig(
        "Fix addition.",
        MODEL,
        RUN_ID,
        budget_limits=BudgetConfig(
            max_model_requests=2,
            max_run_seconds=20,
            max_tool_calls_per_response=2,
            max_total_tool_calls=2,
        ),
    )

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.failure_code == "malformed_arguments"
    assert result.run.outcome.value == "invalid_tool_call"
    assert result.run.budget_snapshot.usage.input_tokens == 17
    assert result.run.budget_snapshot.usage.output_tokens == 9
    assert result.run.budget_snapshot.model_requests == 1
    assert stager.stage_calls == 0


@pytest.mark.parametrize(
    ("provider_error", "expected_failure"),
    [
        (
            ProviderIncompleteError(TokenUsage(input_tokens=17, output_tokens=9)),
            "incomplete_response",
        ),
        (ProviderTimeoutError(), "provider_timeout"),
    ],
)
def test_terminal_provider_failures_are_distinguished_without_retry(
    provider_error, expected_failure: str
) -> None:
    dispatcher = _Dispatcher()
    stager = _Stager()
    handle = SimpleNamespace(
        baseline=SimpleNamespace(files=(SimpleNamespace(path="src/add.py", sha256="a" * 64),))
    )
    provider = MockModelProvider((provider_error,))
    workflow = PatchProposalOrchestrator(
        provider=provider,
        registry=create_readonly_tool_registry(),
        dispatcher=dispatcher,
        manager=object(),
        handle=handle,
        stager=stager,
    )
    config = MultiStepConfig(
        "Fix addition.",
        MODEL,
        RUN_ID,
        budget_limits=BudgetConfig(
            max_model_requests=2,
            max_run_seconds=20,
            max_tool_calls_per_response=2,
            max_total_tool_calls=2,
        ),
    )

    result = asyncio.run(workflow.run(config, allow_staged_writes=True))

    assert result.failure_code == expected_failure
    assert result.run.budget_snapshot.model_requests == 1
    assert provider.invocation_count == 1
    assert stager.stage_calls == 0
    if expected_failure == "incomplete_response":
        assert result.run.budget_snapshot.usage.input_tokens == 17
        assert result.run.budget_snapshot.usage.output_tokens == 9
    else:
        assert result.run.budget_snapshot.usage.input_tokens is None
        assert result.run.budget_snapshot.usage.output_tokens is None
