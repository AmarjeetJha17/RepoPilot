from uuid import UUID

import pytest
from pydantic import ValidationError

from repopilot.application.disclosure_consent import (
    ConsentPreview,
    DisclosureCategory,
    DisclosureGrant,
)


def _grant(**updates):
    fields = {
        "run_id": UUID("12345678-1234-5678-1234-567812345678"),
        "repository_identity": "sha256:" + "a" * 64,
        "workspace_identity": UUID("87654321-4321-8765-4321-876543218765"),
        "task_sha256": "b" * 64,
        "provider": "openai",
        "model": "gpt-test-model",
        "source_path": "src/target.py",
        "source_sha256": "c" * 64,
        "disclosure_categories": (
            DisclosureCategory.TASK_TEXT,
            DisclosureCategory.SOURCE_CONTENT,
        ),
        "allow_verification_feedback": False,
        "repair_enabled": False,
        "verification_feedback_contract": None,
        "max_requests": 4,
        "max_input_tokens": 12000,
        "max_output_tokens": 4000,
        "max_wall_seconds": 180,
        "max_repairs": 0,
        "issued_at_monotonic": 100.0,
        "expires_at_monotonic": 400.0,
    }
    return DisclosureGrant(**(fields | updates))


def test_grant_is_immutable_and_contains_only_digests_and_exact_scope():
    grant = _grant()
    encoded = grant.model_dump_json()
    assert grant.source_path == "src/target.py"
    assert "Fix the parser" not in encoded and "source bytes" not in encoded
    assert str(grant.repository_identity) in encoded
    with pytest.raises(ValidationError):
        grant.model = "gpt-changed"


def test_grant_rejects_path_traversal_extra_fields_and_unapproved_categories():
    with pytest.raises(ValidationError):
        _grant(source_path="src/../outside.py")
    with pytest.raises(ValidationError):
        _grant(unexpected="value")
    with pytest.raises(ValidationError):
        _grant(disclosure_categories=(DisclosureCategory.SOURCE_CONTENT,))


def test_preview_has_unknown_cost_instead_of_invented_pricing():
    preview = ConsentPreview(
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        repository_identity="sha256:" + "a" * 64,
        task_sha256="b" * 64,
        provider="openai",
        model="gpt-test-model",
        source_path="src/target.py",
        source_sha256="c" * 64,
        disclosure_categories=(
            DisclosureCategory.TASK_TEXT,
            DisclosureCategory.SOURCE_CONTENT,
        ),
        allow_verification_feedback=False,
        repair_enabled=False,
        verification_feedback_contract=None,
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_wall_seconds=180,
        max_repairs=0,
    )
    assert preview.estimated_cost_usd is None
    assert preview.cost_limit_note == "not_estimated_provider_may_charge"
