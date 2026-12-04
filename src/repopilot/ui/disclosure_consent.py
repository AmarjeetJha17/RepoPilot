"""TTY-only disclosure preview and explicit default-no approval input."""

from __future__ import annotations

import select
import sys
from collections.abc import Callable
from io import TextIOBase
from math import isfinite

from rich.console import Console
from rich.text import Text

from repopilot.application.disclosure_consent import ConsentDecision, ConsentPreview

_FEEDBACK_FIELDS = (
    "check_id, status, failure_category, bounded exit_code, relative_paths, candidate_sha256"
)

_CONSENT_TIMEOUT_SECONDS = 60.0


class ConsentInputUnavailable(RuntimeError):
    """The platform cannot safely wait for terminal input with a finite timeout."""


class RichDisclosureConsent:
    """Show exactly what an OpenAI request may disclose and require a typed `y`."""

    def __init__(
        self,
        *,
        console: Console | None = None,
        input_isatty: Callable[[], bool] | None = None,
        read_input: Callable[[float], str | None] | None = None,
        timeout_seconds: float = _CONSENT_TIMEOUT_SECONDS,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int | float)
            or not isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 300
        ):
            raise ValueError("consent timeout must be bounded")
        self._console = console or Console(stderr=True)
        self._input_isatty = input_isatty or (lambda: sys.stdin.isatty())
        self._read_input = read_input or self._read_terminal_input
        self._timeout = timeout_seconds

    def request(self, preview: ConsentPreview) -> ConsentDecision:
        """Return a decision only after an interactive terminal responds before timeout."""
        if not self._console.is_terminal or not self._input_isatty():
            return ConsentDecision.UNAVAILABLE
        self._render(preview)
        try:
            answer = self._read_input(self._timeout)
        except KeyboardInterrupt:
            return ConsentDecision.INTERRUPTED
        except EOFError:
            return ConsentDecision.DENIED
        except ConsentInputUnavailable:
            return ConsentDecision.UNAVAILABLE
        if answer is None:
            return ConsentDecision.TIMED_OUT
        return (
            ConsentDecision.APPROVED if answer.strip().casefold() == "y" else ConsentDecision.DENIED
        )

    def _render(self, preview: ConsentPreview) -> None:
        lines = (
            ("Provider", preview.provider),
            ("Exact model", preview.model),
            ("Run", str(preview.run_id)),
            ("Repository identity", preview.repository_identity),
            ("Authorized source", preview.source_path),
            ("Task disclosure", "task text"),
            ("Source disclosure", "selected source file contents"),
            (
                "Verification feedback",
                "yes" if preview.allow_verification_feedback else "no",
            ),
            (
                "Feedback projection",
                preview.verification_feedback_contract or "not authorized",
            ),
            (
                "Feedback fields",
                _FEEDBACK_FIELDS if preview.allow_verification_feedback else "none",
            ),
            (
                "Disclosure categories",
                ", ".join(category.value for category in preview.disclosure_categories),
            ),
            ("Maximum requests", str(preview.max_requests)),
            ("Maximum input tokens", str(preview.max_input_tokens)),
            ("Maximum output tokens", str(preview.max_output_tokens)),
            ("Maximum repairs", str(preview.max_repairs)),
            ("Maximum wall time", f"{preview.max_wall_seconds} seconds"),
            ("Estimated spend", "not estimated; provider may charge"),
        )
        self._console.print(Text("RepoPilot external disclosure review"))
        for label, value in lines:
            self._console.print(Text(f"{label}: {value}"))
        self._console.print(
            Text(
                "External model processing will disclose the selected task and source content "
                "to OpenAI."
            )
        )
        self._console.print(
            Text("Secret filtering is best-effort; review the selected file before approving.")
        )
        self._console.print(Text("Type y to approve; any other response denies. [y/N]"))

    @staticmethod
    def _read_terminal_input(timeout_seconds: float) -> str | None:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], timeout_seconds)
        except (OSError, ValueError, TypeError, AttributeError, NotImplementedError) as error:
            raise ConsentInputUnavailable from error
        if not ready:
            return None
        if not isinstance(sys.stdin, TextIOBase):
            raise ConsentInputUnavailable
        return sys.stdin.readline(64).rstrip("\r\n")
