"""Render a single safe application report to stdout."""

import json

import typer
from pydantic import BaseModel
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from repopilot.application.run_history import HistoryOperation, HistoryReadResult, HistoryReadStatus
from repopilot.application.run_recording import WorkflowRecordingOutcome


def render_workflow(report: BaseModel, as_json: bool) -> None:
    if as_json:
        typer.echo(report.model_dump_json())
        return
    console = Console()
    values = report.model_dump(mode="json")
    patch_diff = values.pop("patch_diff", None)
    diff_trust = values.pop("diff_trust", None)
    for key, value in values.items():
        console.print(Text(f"{key}: {json.dumps(value, ensure_ascii=True)}"))
    if patch_diff is not None:
        console.print(Text(f"Patch preview ({diff_trust})"))
        console.print(Syntax(patch_diff, "diff", word_wrap=False))


def render_workflow_recording(outcome: WorkflowRecordingOutcome, as_json: bool) -> None:
    """Render workflow and opt-in persistence outcomes without merging their statuses."""
    if as_json:
        typer.echo(outcome.model_dump_json())
        return
    render_workflow(outcome.workflow, as_json=False)
    recording = outcome.recording
    fields = f"Recording: {recording.status.value}"
    if recording.reason is not None:
        fields += f" ({recording.reason})"
    if recording.run_id is not None:
        fields += f" · run {recording.run_id}"
    Console().print(Text(fields))


def render_history_result(result: HistoryReadResult, as_json: bool) -> None:
    """Render trusted history contracts without interpreting stored values as markup."""
    if as_json:
        typer.echo(result.model_dump_json())
        return

    console = Console()
    if result.operation is HistoryOperation.HISTORY:
        if result.status is HistoryReadStatus.DATABASE_MISSING:
            console.print(Text("No run history database exists yet."))
            return
        if result.status is HistoryReadStatus.LISTED and not result.records:
            console.print(Text("No recorded runs."))
            return
        if result.status is HistoryReadStatus.LISTED:
            table = Table(title="RepoPilot run history", box=None, safe_box=True)
            for heading in (
                "Run ID",
                "Recorded",
                "Workflow",
                "Verification",
                "Provider",
                "Usage / Cost",
            ):
                table.add_column(heading)
            for record in result.records:
                if record.provider is None:
                    provider = "not selected"
                elif record.provider_contacted:
                    provider = f"{record.provider} contacted"
                else:
                    provider = f"{record.provider} selected"
                tokens = (
                    f"{record.input_tokens} in / {record.output_tokens} out"
                    if record.usage_status == "known"
                    else "unknown"
                )
                cost = (
                    f"${record.estimated_cost_usd:.6f}"
                    if record.estimated_cost_usd is not None
                    else "unknown"
                )
                verification = (
                    f"{record.verification} / verified"
                    if record.verified
                    else f"{record.verification} / not verified"
                )
                table.add_row(
                    Text(str(record.run_id)),
                    Text(record.recorded_at.isoformat()),
                    Text(record.status),
                    Text(verification),
                    Text(provider),
                    Text(f"{tokens}; cost {cost}"),
                )
            console.print(table)
            return
    elif result.status is HistoryReadStatus.FOUND and result.record is not None:
        table = Table(title="RepoPilot recorded run", box=None, safe_box=True)
        table.add_column("Field", no_wrap=True)
        table.add_column("Value")
        for key, value in result.record.model_dump(mode="json").items():
            table.add_row(Text(key), Text(json.dumps(value, ensure_ascii=True)))
        console.print(table)
        return

    console.print(Text(f"{result.operation.value}: {result.status.value}"))
