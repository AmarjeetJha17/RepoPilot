"""Stable JSON serialization for content-minimized evaluation reports."""

from __future__ import annotations

import json

from repopilot.evaluation.models import EvaluationReport


def report_json(report: EvaluationReport) -> str:
    """Serialize a validated report deterministically without provider or oracle output."""
    if not isinstance(report, EvaluationReport):
        raise TypeError("report must be a validated EvaluationReport")
    return json.dumps(
        report.model_dump(mode="json"),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


def parse_report(value: str) -> EvaluationReport:
    """Validate a previously serialized evaluation report."""
    if not isinstance(value, str) or len(value.encode("utf-8")) > 4_000_000:
        raise ValueError("report is outside the trusted JSON size limit")
    return EvaluationReport.model_validate_json(value, strict=True)
