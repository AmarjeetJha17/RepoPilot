import sys
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from repopilot.application.cli_workflow import WorkflowRequest
from repopilot.application.disclosure_consent import (
    ConsentDecision,
    ConsentGrantError,
    DisclosureGrantAuthority,
    GrantLifecycle,
    build_consent_preview,
)
from repopilot.application.patch_approval import repository_identity_for_handle
from repopilot.sandbox.workspace import WorkspaceError, WorkspaceManager

RUN_ID = UUID("12345678-1234-5678-1234-567812345678")

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="secure workspaces require Linux"
)


@pytest.fixture
def active_scope(tmp_path):
    root = tmp_path / "repo"
    source = root / "src/target.py"
    source.parent.mkdir(parents=True)
    source.write_text("print('synthetic')\n")
    manager = WorkspaceManager()
    try:
        handle = manager.prepare(root)
    except WorkspaceError as error:
        pytest.skip(f"secure workspaces unavailable: {error.code.value}")
    try:
        yield root, manager, handle
    finally:
        manager.close()


def _request(root, **updates):
    values = {
        "repository": root,
        "task": "Fix the parser",
        "source_path": "src/target.py",
        "mode": "execute",
        "provider": "openai",
        "model": "gpt-test-model",
    }
    return WorkflowRequest(**(values | updates))


def _issue(authority, request, manager, handle):
    source = next(entry for entry in handle.baseline.files if entry.path == request.source_path)
    repository_identity = repository_identity_for_handle(handle)
    preview = build_consent_preview(
        request,
        run_id=RUN_ID,
        repository_identity=repository_identity,
        source_sha256=source.sha256,
    )
    grant = authority.issue(
        request,
        preview,
        approval=ConsentDecision.APPROVED,
        run_id=RUN_ID,
        manager=manager,
        handle=handle,
    )
    return grant


def _consume(authority, grant, request, manager, handle, *, run_id=RUN_ID):
    authority.validate_and_consume(
        grant,
        request,
        run_id=run_id,
        manager=manager,
        handle=handle,
    )


def test_grant_binds_exact_scope_and_is_consumed_once(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    grant = _issue(authority, request, manager, handle)

    _consume(authority, grant, request, manager, handle)

    assert authority.lifecycle(RUN_ID) is GrantLifecycle.CONSUMED
    with pytest.raises(ConsentGrantError, match="grant_consumed"):
        _consume(authority, grant, request, manager, handle)


@pytest.mark.parametrize(
    "request_changes",
    [
        {"task": "Different task"},
        {"model": "gpt-other-model"},
        {"provider": "gemini", "model": "gemini-test"},
        {"source_path": "src/other.py"},
        {"allow_verification_feedback": True},
        {"max_requests": 5},
        {"max_input_tokens": 12001},
        {"max_output_tokens": 4001},
        {"max_wall_seconds": 181},
        {"max_repairs": 1},
        {"repair_enabled": True},
    ],
)
def test_changed_request_scope_invalidates_grant(active_scope, request_changes):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    grant = _issue(authority, request, manager, handle)
    changed = request.model_copy(update=request_changes)

    with pytest.raises(ConsentGrantError, match="grant_scope_mismatch"):
        _consume(authority, grant, changed, manager, handle)
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.INVALIDATED


def test_expired_grant_cannot_be_consumed(active_scope):
    root, manager, handle = active_scope
    clock = [10.0]
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: clock[0])
    request = _request(root)
    grant = _issue(authority, request, manager, handle)
    clock[0] = grant.expires_at_monotonic

    with pytest.raises(ConsentGrantError, match="grant_expired"):
        _consume(authority, grant, request, manager, handle)
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.EXPIRED


def test_different_run_id_invalidates_grant(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    grant = _issue(authority, request, manager, handle)
    with pytest.raises(ConsentGrantError, match="grant_scope_mismatch"):
        _consume(authority, grant, request, manager, handle, run_id=uuid4())
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.INVALIDATED


def test_request_cannot_be_transferred_to_another_repository(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    grant = _issue(authority, request, manager, handle)

    changed = request.model_copy(update={"repository": root.parent / "other-repository"})

    with pytest.raises(ConsentGrantError, match="grant_scope_mismatch"):
        _consume(authority, grant, changed, manager, handle)
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.INVALIDATED


def test_a_run_id_cannot_receive_a_second_grant(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    _issue(authority, request, manager, handle)
    with pytest.raises(ConsentGrantError, match="run_already_bound"):
        _issue(authority, request, manager, handle)


def test_denied_or_mismatched_preview_cannot_issue_a_grant(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    source = next(entry for entry in handle.baseline.files if entry.path == request.source_path)
    repository_identity = repository_identity_for_handle(handle)
    preview = build_consent_preview(
        request,
        run_id=RUN_ID,
        repository_identity=repository_identity,
        source_sha256=source.sha256,
    )
    with pytest.raises(ConsentGrantError, match="consent_not_approved"):
        authority.issue(
            request,
            preview,
            approval=ConsentDecision.DENIED,
            run_id=RUN_ID,
            manager=manager,
            handle=handle,
        )
    changed_preview = preview.model_copy(update={"model": "gpt-other-model"})
    with pytest.raises(ConsentGrantError, match="consent_preview_mismatch"):
        authority.issue(
            request,
            changed_preview,
            approval=ConsentDecision.APPROVED,
            run_id=RUN_ID,
            manager=manager,
            handle=handle,
        )
    assert authority.lifecycle(RUN_ID) is None


def test_verification_feedback_requires_its_own_explicit_category(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(
        root,
        allow_verification_feedback=True,
        repair_enabled=True,
        max_repairs=1,
        max_requests=3,
        verification={
            "image": "example.invalid/repopilot@sha256:" + "a" * 64,
            "test_paths": ("tests/test_target.py",),
        },
    )
    grant = _issue(authority, request, manager, handle)
    assert grant.allow_verification_feedback is True
    assert grant.repair_enabled is True
    assert grant.verification_feedback_contract == "safe-verification-v1"
    assert grant.disclosure_categories == (
        "task_text",
        "source_content",
        "verification_feedback",
    )
    with pytest.raises(ValidationError):
        grant.model = "gpt-other-model"


def test_feedback_projection_contract_is_part_of_preview_and_grant_scope(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(
        root,
        allow_verification_feedback=True,
        repair_enabled=True,
        max_repairs=1,
        max_requests=3,
        verification={
            "image": "example.invalid/repopilot@sha256:" + "a" * 64,
            "test_paths": ("tests/test_target.py",),
        },
    )
    grant = _issue(authority, request, manager, handle)
    preview = build_consent_preview(
        request,
        run_id=RUN_ID,
        repository_identity=repository_identity_for_handle(handle),
        source_sha256=grant.source_sha256,
    )

    assert preview.verification_feedback_contract == "safe-verification-v1"
    changed_grant = grant.model_copy(update={"verification_feedback_contract": None}, deep=True)
    with pytest.raises(ConsentGrantError, match="grant_unavailable"):
        _consume(authority, changed_grant, request, manager, handle)


def test_changed_workspace_and_source_snapshot_invalidate(active_scope, tmp_path):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    grant = _issue(authority, request, manager, handle)

    other_root = tmp_path / "other"
    (other_root / "src").mkdir(parents=True)
    (other_root / "src/target.py").write_text("print('synthetic')\n")
    other_manager = WorkspaceManager()
    other_handle = other_manager.prepare(other_root)
    try:
        with pytest.raises(ConsentGrantError, match="grant_scope_mismatch"):
            _consume(authority, grant, request, other_manager, other_handle)
    finally:
        other_manager.close()

    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    grant = _issue(authority, request, manager, handle)
    staged = handle.staging_root / "src/target.py"
    staged.write_text("changed after approval\n")
    with pytest.raises(ConsentGrantError, match="grant_workspace_stale"):
        _consume(authority, grant, request, manager, handle)
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.INVALIDATED


def test_changed_repository_source_invalidates_grant(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    grant = _issue(authority, request, manager, handle)

    (root / "src/target.py").write_text("repository changed after snapshot\n")

    with pytest.raises(ConsentGrantError, match="grant_workspace_stale"):
        _consume(authority, grant, request, manager, handle)
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.INVALIDATED


def test_closed_workspace_cannot_be_used_at_request_boundary(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src/target.py").write_text("pass\n")
    manager = WorkspaceManager()
    handle = manager.prepare(root)
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    grant = _issue(authority, request, manager, handle)
    manager.close()

    with pytest.raises(ConsentGrantError, match="grant_workspace_stale"):
        _consume(authority, grant, request, manager, handle)
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.INVALIDATED


def test_concurrent_consumption_has_exactly_one_winner(active_scope):
    root, manager, handle = active_scope
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    request = _request(root)
    grant = _issue(authority, request, manager, handle)

    def consume():
        try:
            _consume(authority, grant, request, manager, handle)
            return "consumed"
        except ConsentGrantError as error:
            return error.reason

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda _index: consume(), range(8)))
    assert outcomes.count("consumed") == 1
    assert outcomes.count("grant_consumed") == 7
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.CONSUMED
