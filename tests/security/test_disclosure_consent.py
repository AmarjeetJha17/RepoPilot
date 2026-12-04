import sys
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from repopilot.application.cli_workflow import WorkflowRequest
from repopilot.application.disclosure_consent import (
    ConsentDecision,
    ConsentGrantError,
    DisclosureGrantAuthority,
    build_consent_preview,
)
from repopilot.application.patch_approval import repository_identity_for_handle
from repopilot.sandbox.workspace import WorkspaceManager

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="secure workspaces require Linux"
)


def _request(root=None, **updates):
    values = {
        "repository": root or Path("/tmp/synthetic-repo"),
        "task": "Task text must never be copied into the grant",
        "source_path": "src/target.py",
        "mode": "execute",
        "provider": "openai",
        "model": "gpt-test-model",
    }
    return WorkflowRequest(**(values | updates))


def _issue(authority, request, manager, handle):
    source = next(entry for entry in handle.baseline.files if entry.path == "src/target.py")
    repository_identity = repository_identity_for_handle(handle)
    run_id = UUID("12345678-1234-5678-1234-567812345678")
    preview = build_consent_preview(
        request,
        run_id=run_id,
        repository_identity=repository_identity,
        source_sha256=source.sha256,
    )
    return authority.issue(
        request,
        preview,
        approval=ConsentDecision.APPROVED,
        run_id=run_id,
        manager=manager,
        handle=handle,
    )


def test_grant_contains_digests_and_relative_scope_but_no_content_or_host_path(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src/target.py").write_text("pass\n")
    manager = WorkspaceManager()
    handle = manager.prepare(root)
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    try:
        grant = _issue(authority, _request(root), manager, handle)
        serialized = grant.model_dump_json()
        assert grant.source_path == "src/target.py"
        assert "Task text must never" not in serialized
        assert str(root) not in serialized
        assert "OPENAI_API_KEY" not in serialized
        assert grant.repository_identity in serialized
    finally:
        manager.close()


def test_authority_rejects_a_protected_path_even_if_contract_was_bypassed(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src/target.py").write_text("pass\n")
    manager = WorkspaceManager()
    handle = manager.prepare(root)
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    try:
        request = _request(root).model_copy(update={"source_path": "src/private_oracles/fix.py"})
        with pytest.raises(ValidationError):
            _issue(authority, request, manager, handle)
    finally:
        manager.close()


def test_another_authority_cannot_consume_a_foreign_grant(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src/target.py").write_text("pass\n")
    manager = WorkspaceManager()
    handle = manager.prepare(root)
    first = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    second = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    try:
        request = _request(root)
        grant = _issue(first, request, manager, handle)
        with pytest.raises(ConsentGrantError, match="grant_unavailable"):
            second.validate_and_consume(
                grant,
                request,
                run_id=grant.run_id,
                manager=manager,
                handle=handle,
            )
    finally:
        manager.close()
