import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
import typer
from pydantic import ValidationError
from rich.console import Console

from repopilot.agent.multistep import MultiStepOutcome
from repopilot.application.cli_workflow import (
    VerificationCheck,
    WorkflowFacade,
    WorkflowReport,
    WorkflowRequest,
    _finalize_verification_report,
    _proposal_workflow_report,
    _repair_workflow_report,
)
from repopilot.application.disclosure_consent import (
    ConsentDecision,
    DisclosureGrantAuthority,
    GrantLifecycle,
)
from repopilot.application.inspection import _git_head
from repopilot.application.patch_proposals import PatchProposalStatus
from repopilot.application.repair_loop import RepairOutcome
from repopilot.cli.main import _display
from repopilot.sandbox.execution import CleanupStatus, ExecutionStatus, VerificationCommand
from repopilot.sandbox.patches import PatchStagingStatus
from repopilot.sandbox.workspace import (
    IntegrityChange,
    IntegrityChangeKind,
    IntegrityReport,
    WorkspaceManager,
)
from repopilot.ui.workflow import render_workflow


@pytest.mark.parametrize(
    "updates",
    [
        {"source_path": "/src/x.py"},
        {"source_path": "src/../x.py"},
        {"source_path": "src/credentials.py"},
        {"task": " "},
        {"task": "x" * 4097},
        {"max_requests": 5},
        {"max_wall_seconds": 301},
        {"max_input_tokens": 32001},
        {"max_output_tokens": 8001},
        {"max_repairs": 3},
        {"max_repairs": 1},
        {"repair_enabled": True},
        {"repair_enabled": True, "max_repairs": 1, "allow_verification_feedback": True},
        {"allow_verification_feedback": True},
        {"provider": "gemini"},
        {"provider": "openai", "model": "gpt-"},
        {"source_path": "src/private_oracles/check.py"},
        {"model": "gpt-4"},
        {"repository": Path("relative")},
    ],
)
def test_reject_invalid_request(tmp_path, updates):
    args = dict(repository=tmp_path, source_path="src/x.py", task="repair")
    with pytest.raises(ValidationError):
        WorkflowRequest(**(args | updates))


def test_execution_requires_an_exact_provider_and_model(tmp_path):
    with pytest.raises(ValidationError):
        WorkflowRequest(repository=tmp_path, source_path="src/x.py", task="fix", mode="execute")


def test_verification_accepts_multiple_fixed_test_targets(tmp_path):
    request = WorkflowRequest(
        repository=tmp_path,
        task="fix",
        source_path="src/x.py",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
        verification={
            "image": "example.invalid/repopilot@sha256:" + "a" * 64,
            "test_paths": ("tests/test_unit.py", "tests/integration/test_flow.py"),
            "context": "rootless",
        },
    )

    assert request.verification.test_paths == (
        "tests/test_unit.py",
        "tests/integration/test_flow.py",
    )


def test_repair_requires_explicit_verification_feedback_consent_and_cumulative_requests(
    tmp_path,
):
    request = WorkflowRequest(
        repository=tmp_path,
        task="fix",
        source_path="src/x.py",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
        max_requests=3,
        max_repairs=1,
        repair_enabled=True,
        allow_verification_feedback=True,
        verification={
            "image": "example.invalid/repopilot@sha256:" + "a" * 64,
            "test_paths": ("tests/test_x.py",),
            "context": "rootless",
        },
    )

    assert request.repair_enabled is True
    assert request.max_repairs == 1


def test_repair_rejects_insufficient_provider_request_budget(tmp_path):
    with pytest.raises(ValidationError):
        WorkflowRequest(
            repository=tmp_path,
            task="fix",
            source_path="src/x.py",
            mode="execute",
            provider="openai",
            model="gpt-test-model",
            max_requests=2,
            max_repairs=1,
            repair_enabled=True,
            allow_verification_feedback=True,
            verification={
                "image": "example.invalid/repopilot@sha256:" + "a" * 64,
                "test_paths": ("tests/test_x.py",),
                "context": "rootless",
            },
        )


@pytest.mark.parametrize(
    "test_paths",
    [
        (),
        ("tests/test_unit.py", "tests/test_unit.py"),
        ("tests/../private/test_hidden.py",),
        ("/tests/test_unit.py",),
        ("tests/private_oracles/test_hidden.py",),
        ("tests/test.py::test_secret",),
        tuple(f"tests/test_{index}.py" for index in range(65)),
    ],
)
def test_verification_rejects_untrusted_or_unbounded_targets(tmp_path, test_paths):
    with pytest.raises(ValidationError):
        WorkflowRequest(
            repository=tmp_path,
            task="fix",
            source_path="src/x.py",
            mode="execute",
            provider="openai",
            model="gpt-test-model",
            verification={
                "image": "example.invalid/repopilot@sha256:" + "a" * 64,
                "test_paths": test_paths,
                "context": "rootless",
            },
        )


def test_verification_requires_digest_pinned_image_and_trusted_context(tmp_path):
    base = {
        "repository": tmp_path,
        "task": "fix",
        "source_path": "src/x.py",
        "mode": "execute",
        "provider": "openai",
        "model": "gpt-test-model",
        "verification": {
            "image": "example.invalid/repopilot@sha256:" + "a" * 64,
            "test_paths": ("tests/test_unit.py",),
            "context": "rootless",
        },
    }
    with pytest.raises(ValidationError):
        WorkflowRequest(
            **(base | {"verification": base["verification"] | {"image": "repo:latest"}})
        )
    with pytest.raises(ValidationError):
        WorkflowRequest(**(base | {"verification": base["verification"] | {"context": "default"}}))


def test_facade_approved_verification_image_requires_digest_pinning():
    image = "example.invalid/repopilot@sha256:" + "a" * 64
    facade = WorkflowFacade(approved_verification_image=image)

    assert facade.approved_verification_image == image
    with pytest.raises(ValueError):
        WorkflowFacade(approved_verification_image="example.invalid/repopilot:latest")


def test_execution_without_presenter_fails_closed_before_workspace(tmp_path):
    req = WorkflowRequest(
        repository=tmp_path,
        source_path="src/x.py",
        task="fix",
        mode="execute",
        provider="openai",
        model="gpt-4",
    )
    report = WorkflowFacade(workspace=lambda: pytest.fail("workspace opened")).prepare(req)
    assert report.reason == "approval_unavailable"
    with pytest.raises(ValidationError):
        WorkflowReport(**(report.model_dump() | {"verified": True}))


def test_approved_scope_creates_only_an_in_memory_run_bound_grant(tmp_path):
    source = tmp_path / "src/x.py"
    source.parent.mkdir()
    source.write_text("print('synthetic')\n")
    run_id = UUID("12345678-1234-5678-1234-567812345678")
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 100.0)
    previews = []
    request = WorkflowRequest(
        repository=tmp_path,
        source_path="src/x.py",
        task="Keep this task out of the report",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
    )
    report = WorkflowFacade(
        run_id=lambda: run_id,
        consent_presenter=lambda preview: previews.append(preview) or ConsentDecision.APPROVED,
        grant_authority=authority,
    ).prepare(request)

    assert report.status == "blocked" and report.reason == "execution_unavailable"
    assert report.consent_status == "approved" and not report.provider_contacted
    assert previews[0].source_path == "src/x.py"
    assert previews[0].disclosure_categories == ("task_text", "source_content")
    assert previews[0].estimated_cost_usd is None
    assert authority.lifecycle(run_id) is GrantLifecycle.INVALIDATED
    assert authority.grant_for_run(run_id) is None
    assert "Keep this task" not in report.model_dump_json()
    assert str(tmp_path) not in report.model_dump_json()
    assert source.read_text() == "print('synthetic')\n"


@pytest.mark.parametrize(
    ("decision", "reason", "status"),
    [
        (ConsentDecision.DENIED, "consent_denied", "denied"),
        (ConsentDecision.UNAVAILABLE, "approval_unavailable", "unavailable"),
        (ConsentDecision.TIMED_OUT, "consent_timeout", "timed_out"),
        (ConsentDecision.INTERRUPTED, "consent_interrupted", "interrupted"),
    ],
)
def test_denial_timeout_and_unavailable_scope_create_no_grant_or_source_change(
    tmp_path, decision, reason, status
):
    source = tmp_path / "src/x.py"
    source.parent.mkdir()
    source.write_text("original\n")
    run_id = UUID("12345678-1234-5678-1234-567812345678")
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 100.0)
    request = WorkflowRequest(
        repository=tmp_path,
        source_path="src/x.py",
        task="fix",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
    )
    report = WorkflowFacade(
        run_id=lambda: run_id,
        consent_presenter=lambda _preview: decision,
        grant_authority=authority,
    ).prepare(request)
    assert report.reason == reason and report.consent_status == status
    if decision is ConsentDecision.INTERRUPTED:
        assert report.status == "cancelled"
    else:
        assert report.status == "blocked"
    assert authority.lifecycle(run_id) is None
    assert source.read_text() == "original\n"


def test_workspace_changed_during_consent_invalidates_approval(tmp_path, monkeypatch):
    source = tmp_path / "src/x.py"
    source.parent.mkdir()
    source.write_text("original\n")
    run_id = UUID("12345678-1234-5678-1234-567812345678")
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 100.0)
    request = WorkflowRequest(
        repository=tmp_path,
        source_path="src/x.py",
        task="fix",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
    )
    monkeypatch.setattr(
        WorkspaceManager,
        "check_integrity",
        lambda *_: IntegrityReport(
            changes=(IntegrityChange("src/x.py", IntegrityChangeKind.MODIFIED),),
            file_count=1,
            total_bytes=1,
        ),
    )
    report = WorkflowFacade(
        run_id=lambda: run_id,
        consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        grant_authority=authority,
    ).prepare(request)
    assert report.reason == "consent_invalidated" and report.consent_status == "invalidated"
    assert authority.lifecycle(run_id) is None
    assert source.read_text() == "original\n"


def test_git_head_is_read_with_a_fixed_bounded_command(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    expected = "a" * 40
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=(expected + "\n").encode())

    monkeypatch.setattr("repopilot.application.inspection.subprocess.run", run)
    assert _git_head(tmp_path) == expected
    command, kwargs = calls[0]
    assert command == ["git", "--git-dir", str(tmp_path / ".git"), "rev-parse", "--verify", "HEAD"]
    assert kwargs["timeout"] == 2 and kwargs["cwd"] == "/"
    assert kwargs["stdin"] is not None and kwargs["stderr"] is not None


def test_git_metadata_symlink_is_unknown(tmp_path, monkeypatch):
    actual = tmp_path / "actual"
    actual.mkdir()
    (tmp_path / ".git").symlink_to(actual, target_is_directory=True)
    monkeypatch.setattr(
        "repopilot.application.inspection.subprocess.run",
        lambda *_args, **_kwargs: pytest.fail("git metadata symlink must not be followed"),
    )
    assert _git_head(tmp_path) is None


def test_workflow_report_can_describe_a_staged_but_unverified_candidate(tmp_path):
    report = WorkflowReport(
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_repairs=0,
        max_wall_seconds=180,
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        repository_identity="sha256:" + "a" * 64,
        task_sha256="b" * 64,
        mode="execute",
        status="staged",
        reason="patch_staged",
        source_path="src/x.py",
        provider="openai",
        model="gpt-test-model",
        consent_status="approved",
        proposal_status="proposed",
        staging="staged",
        verification="not_run",
        verified=False,
        provider_contacted=True,
        provider_request_count=2,
        usage_status="known",
        input_tokens=100,
        output_tokens=50,
        source_unchanged=True,
        patch_diff="--- a/src/x.py\n+++ b/src/x.py\n",
        diff_trust="untrusted_model_generated",
    )

    assert report.status == "staged"
    assert report.verified is False and report.verification == "not_run"
    assert report.source_unchanged is True
    assert report.estimated_cost_usd is None

    finalized = _finalize_verification_report(report, verification_requested=True)
    assert finalized.status == "staging_failed"
    assert finalized.reason == finalized.failure_code == "verification_evidence_incomplete"
    assert finalized.verification == "not_run" and finalized.verified is False


def test_workflow_report_rejects_oversized_diff_and_inconsistent_usage(tmp_path):
    base = WorkflowReport(
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_repairs=0,
        max_wall_seconds=180,
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        repository_identity=None,
        task_sha256="b" * 64,
        mode="execute",
        status="staged",
        reason="patch_staged",
        source_path="src/x.py",
        provider="openai",
        model="gpt-test-model",
        proposal_status="proposed",
        staging="staged",
        patch_diff="--- a/src/x.py\n+++ b/src/x.py\n",
        diff_trust="untrusted_model_generated",
        provider_contacted=True,
        provider_request_count=1,
        usage_status="known",
        input_tokens=10,
        output_tokens=5,
    )
    with pytest.raises(ValidationError):
        WorkflowReport(**(base.model_dump() | {"patch_diff": "x" * 32769}))
    with pytest.raises(ValidationError):
        WorkflowReport(**(base.model_dump() | {"output_tokens": None}))


def test_verified_report_requires_complete_real_evidence(tmp_path):
    base = {
        "max_requests": 4,
        "max_input_tokens": 12000,
        "max_output_tokens": 4000,
        "max_repairs": 0,
        "repair_enabled": False,
        "repair_attempts": 0,
        "final_candidate_sha256": "e" * 64,
        "container_cleanup": "removed",
        "max_wall_seconds": 180,
        "run_id": UUID("12345678-1234-5678-1234-567812345678"),
        "repository_identity": "sha256:" + "a" * 64,
        "task_sha256": "b" * 64,
        "mode": "execute",
        "status": "staged",
        "reason": "patch_staged",
        "source_path": "src/x.py",
        "provider": "openai",
        "model": "gpt-test-model",
        "consent_status": "approved",
        "proposal_status": "proposed",
        "staging": "staged",
        "provider_contacted": True,
        "provider_request_count": 1,
        "usage_status": "known",
        "input_tokens": 10,
        "output_tokens": 5,
        "source_unchanged": True,
        "patch_diff": "--- a/src/x.py\n+++ b/src/x.py\n",
        "diff_trust": "untrusted_model_generated",
    }
    workspace_digest = "c" * 64
    image_digest = "sha256:" + "d" * 64
    candidate_digest = "e" * 64
    checks = tuple(
        {
            "command": command,
            "candidate_sha256": candidate_digest,
            "status": "passed",
            "exit_code": 0,
            "duration_seconds": 0.5,
            "cleanup": "removed",
            "real_container": True,
            "isolation_inspected": True,
            "image_digest": image_digest,
            "workspace_sha256": workspace_digest,
            "container_created": True,
            "execution_started": True,
            "output_truncated": False,
        }
        for command in ("python-syntax", "pytest")
    )

    verified = WorkflowReport(
        **(
            base
            | {
                "verification": "passed",
                "verified": True,
                "verification_checks": checks,
            }
        )
    )
    assert verified.verified is True
    assert verified.verification == "passed"
    with pytest.raises(ValidationError):
        WorkflowReport(
            **(
                base
                | {
                    "verification": "passed",
                    "verified": True,
                    "verification_checks": tuple(
                        {**item, "real_container": False} for item in checks
                    ),
                }
            )
        )


def test_verified_report_rejects_check_evidence_for_another_candidate(tmp_path):
    assert "candidate_sha256" in VerificationCheck.model_fields
    base = {
        "max_requests": 4,
        "max_input_tokens": 12000,
        "max_output_tokens": 4000,
        "max_repairs": 0,
        "repair_enabled": False,
        "repair_attempts": 0,
        "max_wall_seconds": 180,
        "run_id": UUID("12345678-1234-5678-1234-567812345678"),
        "repository_identity": "sha256:" + "a" * 64,
        "task_sha256": "b" * 64,
        "mode": "execute",
        "status": "staged",
        "reason": "verification_passed",
        "source_path": "src/x.py",
        "provider": "openai",
        "model": "gpt-test-model",
        "proposal_status": "proposed",
        "staging": "staged",
        "verification": "passed",
        "verified": True,
        "final_candidate_sha256": "e" * 64,
        "container_cleanup": "removed",
        "verification_checks": tuple(
            {
                "command": command,
                "candidate_sha256": "f" * 64,
                "status": "passed",
                "exit_code": 0,
                "duration_seconds": 0.1,
                "cleanup": "removed",
                "real_container": True,
                "isolation_inspected": True,
                "image_digest": "sha256:" + "d" * 64,
                "workspace_sha256": "c" * 64,
                "container_created": True,
                "execution_started": True,
            }
            for command in ("python-syntax", "pytest")
        ),
        "provider_contacted": True,
        "provider_request_count": 2,
        "usage_status": "known",
        "input_tokens": 20,
        "output_tokens": 10,
        "source_unchanged": True,
        "patch_diff": "--- a/src/x.py\n+++ b/src/x.py\n",
        "diff_trust": "untrusted_model_generated",
    }

    with pytest.raises(ValidationError, match="verified report"):
        WorkflowReport(**base)


def test_repair_report_does_not_certify_another_candidate_revision(tmp_path):
    request = WorkflowRequest(
        repository=tmp_path,
        task="Fix selected source.",
        source_path="src/x.py",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
    )
    candidate_digest = "a" * 64
    checks = tuple(
        SimpleNamespace(
            command=command,
            candidate_sha256=candidate_digest,
            status=ExecutionStatus.PASSED,
            exit_code=0,
            duration_seconds=0.1,
            cleanup=CleanupStatus.REMOVED,
            real_container=True,
            isolation_inspected=True,
            image_digest="sha256:" + "d" * 64,
            workspace_sha256="c" * 64,
            container_created=True,
            execution_started=True,
            output_truncated=False,
            timeout_phase=None,
        )
        for command in (VerificationCommand.PYTHON_SYNTAX, VerificationCommand.PYTEST)
    )
    result = SimpleNamespace(
        attempts=(SimpleNamespace(candidate_sha256=candidate_digest, check_records=checks),),
        outcome=RepairOutcome.VERIFIED_CHECKS_PASSED,
        all_required_checks_passed=True,
        real_backend_used=True,
        repair_attempts=0,
        candidate_count=1,
        model_requests=2,
        input_tokens=20,
        output_tokens=10,
        diff=None,
        cleanup_status=CleanupStatus.REMOVED,
        initial_proposal_status=PatchProposalStatus.STAGED,
        source_unchanged=True,
        final_candidate_sha256="e" * 64,
        image_digest="sha256:" + "d" * 64,
        failure_reason=None,
    )

    report = _repair_workflow_report(
        lambda status, reason, **values: SimpleNamespace(status=status, reason=reason, **values),
        request,
        result,
    )

    assert report.verified is False
    assert report.verification == "incomplete"
    assert report.reason == report.failure_code == "candidate_revision_mismatch"


def test_repair_report_normalizes_incomplete_final_evidence(tmp_path):
    request = WorkflowRequest(
        repository=tmp_path,
        task="Fix selected source.",
        source_path="src/x.py",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
    )
    candidate_digest = "a" * 64
    checks = tuple(
        SimpleNamespace(
            command=command,
            candidate_sha256=candidate_digest,
            status=(
                ExecutionStatus.PASSED
                if command is VerificationCommand.PYTHON_SYNTAX
                else ExecutionStatus.COMMAND_FAILED
            ),
            exit_code=0 if command is VerificationCommand.PYTHON_SYNTAX else 1,
            duration_seconds=0.1,
            cleanup=CleanupStatus.REMOVED,
            real_container=True,
            isolation_inspected=True,
            image_digest="sha256:" + "d" * 64,
            workspace_sha256="c" * 64,
            container_created=True,
            execution_started=True,
            output_truncated=False,
            timeout_phase=None,
        )
        for command in (VerificationCommand.PYTHON_SYNTAX, VerificationCommand.PYTEST)
    )
    result = SimpleNamespace(
        attempts=(SimpleNamespace(candidate_sha256=candidate_digest, check_records=checks),),
        outcome=RepairOutcome.VERIFIED_CHECKS_PASSED,
        all_required_checks_passed=True,
        real_backend_used=True,
        repair_attempts=0,
        candidate_count=1,
        model_requests=2,
        input_tokens=20,
        output_tokens=10,
        diff=None,
        cleanup_status=CleanupStatus.REMOVED,
        initial_proposal_status=PatchProposalStatus.STAGED,
        source_unchanged=True,
        final_candidate_sha256=candidate_digest,
        image_digest="sha256:" + "d" * 64,
        failure_reason=None,
    )

    report = _repair_workflow_report(
        lambda status, reason, **values: SimpleNamespace(status=status, reason=reason, **values),
        request,
        result,
    )

    assert report.status == "verification_failed"
    assert report.verified is False
    assert report.verification == "incomplete"
    assert report.reason == report.failure_code == "verification_evidence_incomplete"


def test_proposal_report_omits_known_secret_patterns_from_diff(tmp_path):
    request = WorkflowRequest(
        repository=tmp_path,
        task="synthetic task",
        source_path="src/x.py",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
    )
    staged = SimpleNamespace(status=PatchStagingStatus.STAGED)
    run = SimpleNamespace(
        budget_snapshot=SimpleNamespace(
            model_requests=1,
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        ),
        patch_proposal=object(),
        outcome=MultiStepOutcome.PATCH_PROPOSED,
        budget_reason_code=None,
        error_code=None,
    )
    result = SimpleNamespace(
        run=run,
        status=PatchProposalStatus.STAGED,
        staging=staged,
        diff=SimpleNamespace(
            truncated=False,
            text="+api_key = 'synthetic-secret-value-123456'\n",
        ),
        failure_code=None,
    )
    captured = {}

    def capture(status, reason, **kwargs):
        captured.update(status=status, reason=reason, **kwargs)
        return captured

    _proposal_workflow_report(capture, request, result)

    assert captured["status"] == "staged"
    assert captured["patch_diff"] is None
    assert captured["diff_trust"] is None
    assert "diff_redacted" in captured["warnings"]


def test_rich_report_renders_untrusted_diff_as_a_reviewable_patch(capsys):
    report = WorkflowReport(
        max_requests=1,
        max_input_tokens=100,
        max_output_tokens=50,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        repository_identity=None,
        task_sha256="b" * 64,
        mode="execute",
        status="staged",
        reason="patch_staged",
        source_path="src/x.py",
        provider="openai",
        model="gpt-test-model",
        consent_status="approved",
        proposal_status="proposed",
        staging="staged",
        provider_contacted=True,
        provider_request_count=1,
        usage_status="known",
        input_tokens=10,
        output_tokens=5,
        source_unchanged=True,
        patch_diff="--- a/src/x.py\n+++ b/src/x.py\n@@ -1 +1 @@\n-old\n+new\n",
        diff_trust="untrusted_model_generated",
    )

    render_workflow(report, as_json=False)

    output = capsys.readouterr().out
    assert "Patch preview (untrusted_model_generated)" in output
    assert "-old" in output and "+new" in output


@pytest.mark.parametrize(
    ("status", "expected_exit"),
    [
        ("dry_run", 0),
        ("staged", 0),
        ("blocked", 3),
        ("cancelled", 130),
        ("provider_failed", 1),
        ("proposal_rejected", 1),
        ("staging_failed", 1),
        ("budget_exhausted", 1),
        ("verification_failed", 1),
    ],
)
def test_cli_exit_code_matches_workflow_outcome(status, expected_exit, monkeypatch):
    report = WorkflowReport(
        max_requests=1,
        max_input_tokens=100,
        max_output_tokens=50,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        repository_identity=None,
        task_sha256="b" * 64,
        mode="dry_run",
        status="dry_run",
        reason="scope_preview",
        source_path="src/x.py",
        provider=None,
        model=None,
    ).model_copy(update={"status": status})
    monkeypatch.setattr("repopilot.cli.main.render_workflow", lambda *_args: None)

    if expected_exit:
        with pytest.raises(typer.Exit) as raised:
            _display(lambda: report, as_json=True)
        assert raised.value.exit_code == expected_exit
    else:
        _display(lambda: report, as_json=True)


def test_json_report_is_single_bounded_uncolored_object(capsys):
    report = WorkflowReport(
        max_requests=1,
        max_input_tokens=100,
        max_output_tokens=50,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        repository_identity=None,
        task_sha256="b" * 64,
        mode="execute",
        status="staged",
        reason="patch_staged",
        source_path="src/x.py",
        provider="openai",
        model="gpt-test-model",
        proposal_status="proposed",
        staging="staged",
        provider_contacted=True,
        provider_request_count=1,
        usage_status="unknown",
        patch_diff="+" + "x" * 32_000,
        diff_trust="untrusted_model_generated",
    )

    render_workflow(report, as_json=True)

    output = capsys.readouterr().out
    assert json.loads(output) == report.model_dump(mode="json")
    assert len(output.encode("utf-8")) <= 40_000
    assert "\x1b[" not in output


def test_rich_report_wraps_narrow_no_color_terminal(monkeypatch):
    output = StringIO()
    console = Console(file=output, width=32, force_terminal=True, no_color=True)
    monkeypatch.setattr("repopilot.ui.workflow.Console", lambda: console)
    report = WorkflowReport(
        max_requests=1,
        max_input_tokens=100,
        max_output_tokens=50,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        repository_identity=None,
        task_sha256="b" * 64,
        mode="execute",
        status="staged",
        reason="patch_staged",
        source_path="src/x.py",
        provider="openai",
        model="gpt-test-model",
        proposal_status="proposed",
        staging="staged",
        provider_contacted=True,
        provider_request_count=1,
        usage_status="unknown",
        patch_diff="--- a/src/x.py\n+++ b/src/x.py\n+" + "x" * 80,
        diff_trust="untrusted_model_generated",
    )

    render_workflow(report, as_json=False)

    rendered = output.getvalue()
    assert "untrusted_model_generated" in rendered
    assert "\x1b[" not in rendered
    assert max(map(len, rendered.splitlines())) <= 32
