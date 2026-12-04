from io import StringIO
from uuid import UUID

from rich.console import Console

from repopilot.application.disclosure_consent import (
    ConsentDecision,
    ConsentPreview,
    DisclosureCategory,
)
from repopilot.ui.disclosure_consent import RichDisclosureConsent


def _preview() -> ConsentPreview:
    return ConsentPreview(
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        repository_identity="sha256:" + "a" * 64,
        task_sha256="b" * 64,
        provider="openai",
        model="gpt-test-model",
        source_path="src/example.py",
        source_sha256="c" * 64,
        disclosure_categories=(DisclosureCategory.TASK_TEXT, DisclosureCategory.SOURCE_CONTENT),
        repair_enabled=False,
        allow_verification_feedback=False,
        verification_feedback_contract=None,
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_wall_seconds=180,
        max_repairs=0,
    )


def test_interactive_yes_approves_and_preview_omits_content_and_paths():
    output = StringIO()
    presenter = RichDisclosureConsent(
        console=Console(file=output, force_terminal=True, width=50),
        input_isatty=lambda: True,
        read_input=lambda _timeout: " y ",
    )

    decision = presenter.request(_preview())

    assert decision is ConsentDecision.APPROVED
    assert "gpt-test-model" in output.getvalue()
    assert "src/example.py" in output.getvalue()
    assert "task_text" in output.getvalue() and "source_content" in output.getvalue()
    assert ("sha256:" + "a" * 64) in output.getvalue().replace("\n", "")
    assert "provider may charge" in output.getvalue().replace("\n", "")
    assert "Secret filtering is best-effort" in output.getvalue()
    assert "safe-verification-v1" not in output.getvalue()
    assert "/home/" not in output.getvalue()
    assert "b" * 64 not in output.getvalue()  # Task digest is not needed in the prompt.


def test_empty_or_non_yes_response_denies():
    for answer in ("", "N", "yes", "yess"):
        presenter = RichDisclosureConsent(
            console=Console(file=StringIO(), force_terminal=True),
            input_isatty=lambda: True,
            read_input=lambda _timeout, answer=answer: answer,
        )
        assert presenter.request(_preview()) is ConsentDecision.DENIED


def test_non_tty_fails_closed_without_prompt():
    output = StringIO()
    presenter = RichDisclosureConsent(
        console=Console(file=output, force_terminal=False),
        input_isatty=lambda: False,
        read_input=lambda _timeout: (_ for _ in ()).throw(AssertionError("prompted")),
    )
    assert presenter.request(_preview()) is ConsentDecision.UNAVAILABLE
    assert output.getvalue() == ""


def test_timeout_and_interrupt_are_denials():
    timed_out = RichDisclosureConsent(
        console=Console(file=StringIO(), force_terminal=True),
        input_isatty=lambda: True,
        read_input=lambda _timeout: None,
    )
    interrupted = RichDisclosureConsent(
        console=Console(file=StringIO(), force_terminal=True),
        input_isatty=lambda: True,
        read_input=lambda _timeout: (_ for _ in ()).throw(KeyboardInterrupt),
    )
    assert timed_out.request(_preview()) is ConsentDecision.TIMED_OUT
    assert interrupted.request(_preview()) is ConsentDecision.INTERRUPTED


def test_feedback_approval_displays_the_exact_projection_fields():
    preview = _preview().model_copy(
        update={
            "disclosure_categories": (
                DisclosureCategory.TASK_TEXT,
                DisclosureCategory.SOURCE_CONTENT,
                DisclosureCategory.VERIFICATION_FEEDBACK,
            ),
            "allow_verification_feedback": True,
            "repair_enabled": True,
            "verification_feedback_contract": "safe-verification-v1",
            "max_repairs": 1,
        }
    )
    output = StringIO()
    presenter = RichDisclosureConsent(
        console=Console(file=output, force_terminal=True, width=100),
        input_isatty=lambda: True,
        read_input=lambda _timeout: "y",
    )

    assert presenter.request(preview) is ConsentDecision.APPROVED
    rendered = output.getvalue()
    assert "safe-verification-v1" in rendered
    for field in (
        "check_id",
        "status",
        "failure_category",
        "exit_code",
        "relative_paths",
        "candidate_sha256",
    ):
        assert field in rendered
