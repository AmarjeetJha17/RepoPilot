"""Typer command registration for the RepoPilot command-line application."""

from collections.abc import Callable
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import BaseModel
from typer import _click
from typer._click.exceptions import UsageError
from typer.core import TyperCommand

from repopilot.application.cli_workflow import WorkflowFacade, WorkflowReport, WorkflowRequest
from repopilot.application.disclosure_consent import ConsentGrantError
from repopilot.application.inspection import inspect_repository
from repopilot.application.run_history import (
    HistoryOperation,
    HistoryReadResult,
    HistoryReadStatus,
    RunHistoryReader,
)
from repopilot.application.run_recording import (
    RecordingResult,
    RecordingStatus,
    RunRecordingService,
    WorkflowRecordingOutcome,
    WorkflowRunFailure,
)
from repopilot.application.services import inspect_environment
from repopilot.context.models import IntelligenceError
from repopilot.sandbox.workspace import WorkspaceError
from repopilot.ui.disclosure_consent import RichDisclosureConsent
from repopilot.ui.doctor import render_doctor
from repopilot.ui.workflow import render_history_result, render_workflow, render_workflow_recording

app = typer.Typer(add_completion=False, no_args_is_help=True)
PERSISTENCE_ERROR_EXIT_CODE = 4
HISTORY_NOT_FOUND_EXIT_CODE = 5


def _version_callback(value: bool | None) -> None:
    if value:
        typer.echo(f"RepoPilot {package_version('repopilot')}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = None,
) -> None:
    """Inspect the local environment for RepoPilot."""


@app.command()
def doctor() -> None:
    """Check Python, local tools, and whether this directory is a Git repository."""
    report = inspect_environment()
    render_doctor(report)
    if report.exit_code:
        raise typer.Exit(code=report.exit_code)


def main() -> None:
    """Run the shared Typer application from the console script or module entry."""
    app()


def _recording_service_factory() -> RunRecordingService:
    """Construct the storage service only after an explicit CLI recording request."""
    return RunRecordingService()


def _history_reader_factory() -> RunHistoryReader:
    """Construct the read-only application service without opening storage."""
    return RunHistoryReader()


def _display_history(
    operation: Callable[[], HistoryReadResult],
    operation_kind: HistoryOperation,
    as_json: bool,
) -> None:
    try:
        result = operation()
    except KeyboardInterrupt:
        result = HistoryReadResult(operation=operation_kind, status=HistoryReadStatus.CANCELLED)
    except Exception:
        result = HistoryReadResult(
            operation=operation_kind,
            status=HistoryReadStatus.INTERNAL_STORAGE_FAILURE,
        )
    render_history_result(result, as_json)
    if result.status is HistoryReadStatus.CANCELLED:
        raise typer.Exit(130)
    if result.status in {
        HistoryReadStatus.INVALID_INPUT,
        HistoryReadStatus.INVALID_LIMIT,
        HistoryReadStatus.INVALID_UUID,
    }:
        raise typer.Exit(2)
    if result.status is HistoryReadStatus.NOT_FOUND:
        raise typer.Exit(HISTORY_NOT_FOUND_EXIT_CODE)
    if result.status is HistoryReadStatus.DATABASE_MISSING:
        if operation_kind is HistoryOperation.SHOW:
            raise typer.Exit(HISTORY_NOT_FOUND_EXIT_CODE)
        return
    if result.status not in {HistoryReadStatus.LISTED, HistoryReadStatus.FOUND}:
        raise typer.Exit(PERSISTENCE_ERROR_EXIT_CODE)


def _display(
    operation: Callable[[], BaseModel],
    as_json: bool,
    *,
    record_requested: bool = False,
    source_repository: Path | None = None,
) -> None:
    code = 0
    report: BaseModel
    try:
        report = operation()
        if isinstance(report, WorkflowReport):
            if report.status == "cancelled":
                code = 130
            elif report.status == "blocked":
                code = 3
            elif report.status in {
                "provider_failed",
                "proposal_rejected",
                "staging_failed",
                "budget_exhausted",
                "verification_failed",
            }:
                code = 1
    except ConsentGrantError:
        report = WorkflowRunFailure(status="blocked", reason="consent_invalidated")
        code = 3
    except (WorkspaceError, IntelligenceError):
        report = WorkflowRunFailure(status="blocked", reason="preflight_failed")
        code = 3
    except ValueError:
        report = WorkflowRunFailure(status="blocked", reason="invalid_input")
        code = 2
    except KeyboardInterrupt:
        report = WorkflowRunFailure(status="cancelled", reason="interrupted")
        code = 130
    except Exception:
        report = WorkflowRunFailure(status="failed", reason="internal_error")
        code = 1
    if record_requested:
        if isinstance(report, WorkflowReport):
            try:
                if source_repository is None:
                    raise ValueError("source_repository_required")
                recording = _recording_service_factory().record(report, source_repository)
            except KeyboardInterrupt:
                recording = RecordingResult(
                    status=RecordingStatus.FAILED,
                    reason="recording_interrupted",
                    run_id=report.run_id,
                )
                code = 130
            except Exception:
                recording = RecordingResult(
                    status=RecordingStatus.FAILED,
                    reason="internal_storage_failure",
                    run_id=report.run_id,
                )
                if code != 130:
                    code = PERSISTENCE_ERROR_EXIT_CODE
            if recording.status is not RecordingStatus.RECORDED:
                if recording.reason == "recording_interrupted":
                    code = 130
                elif code != 130:
                    code = PERSISTENCE_ERROR_EXIT_CODE
            workflow_outcome: WorkflowReport | WorkflowRunFailure = report
        else:
            recording = RecordingResult.not_attempted()
            workflow_outcome = (
                report
                if isinstance(report, WorkflowRunFailure)
                else WorkflowRunFailure(status="failed", reason="internal_error")
            )
        render_workflow_recording(
            WorkflowRecordingOutcome(workflow=workflow_outcome, recording=recording), as_json
        )
    else:
        render_workflow(report, as_json)
    if code:
        raise typer.Exit(code)


class _WorkflowCommand(TyperCommand):
    """Keep rejected argument values out of parser diagnostics."""

    def parse_args(self, ctx: _click.Context, args: list[str]) -> list[str]:
        as_json = "--json" in args
        record_requested = "--record" in args
        try:
            return super().parse_args(ctx, args)
        except UsageError:
            failure = WorkflowRunFailure(status="blocked", reason="invalid_input")
            if record_requested:
                render_workflow_recording(
                    WorkflowRecordingOutcome(
                        workflow=failure,
                        recording=RecordingResult.not_attempted(),
                    ),
                    as_json,
                )
            else:
                render_workflow(failure, as_json)
            raise typer.Exit(2) from None


class _HistoryCommand(TyperCommand):
    """Render safe JSON/Rich results instead of raw parser values on invalid input."""

    def parse_args(self, ctx: _click.Context, args: list[str]) -> list[str]:
        as_json = "--json" in args
        limit_requested = "--limit" in args
        operation = (
            HistoryOperation.HISTORY if ctx.info_name == "history" else HistoryOperation.SHOW
        )
        try:
            return super().parse_args(ctx, args)
        except UsageError:
            status = HistoryReadStatus.INVALID_INPUT
            if operation is HistoryOperation.HISTORY and limit_requested:
                status = HistoryReadStatus.INVALID_LIMIT
            render_history_result(HistoryReadResult(operation=operation, status=status), as_json)
            raise typer.Exit(2) from None


@app.command("inspect", cls=_WorkflowCommand)
def inspect_command(
    repo: Annotated[Path, typer.Option("--repo")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List eligible Python and test files from a disposable local snapshot."""
    _display(lambda: inspect_repository(repo.absolute()), as_json)


@app.command(cls=_HistoryCommand)
def history(
    limit: Annotated[
        int, typer.Option("--limit", help="Maximum recorded runs to list (1–100).")
    ] = 10,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List previously recorded workflow reports without changing storage."""
    _display_history(
        lambda: _history_reader_factory().history(limit),
        HistoryOperation.HISTORY,
        as_json,
    )


@app.command(cls=_HistoryCommand)
def show(
    run_id: Annotated[str, typer.Argument(help="Canonical UUID of a previously recorded run.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Display one previously recorded workflow report without resuming it."""
    _display_history(
        lambda: _history_reader_factory().show(run_id),
        HistoryOperation.SHOW,
        as_json,
    )


@app.command(cls=_WorkflowCommand)
def run(
    repo: Annotated[Path, typer.Option("--repo")],
    task: Annotated[str, typer.Option("--task")],
    path: Annotated[str, typer.Option("--path")],
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    execute: Annotated[bool, typer.Option("--execute")] = False,
    provider: Annotated[Literal["openai"] | None, typer.Option("--provider")] = None,
    model: Annotated[str | None, typer.Option("--model")] = None,
    max_requests: Annotated[int, typer.Option("--max-requests")] = 4,
    max_input_tokens: Annotated[int, typer.Option("--max-input-tokens")] = 12000,
    max_output_tokens: Annotated[int, typer.Option("--max-output-tokens")] = 4000,
    max_wall_seconds: Annotated[int, typer.Option("--max-wall-seconds")] = 180,
    record: Annotated[
        bool,
        typer.Option(
            "--record",
            help="Explicitly save the finalized, privacy-minimized run report locally.",
        ),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Preview disclosure scope and budgets locally. Execution is unavailable."""

    def prepare() -> WorkflowReport:
        if dry_run and execute:
            raise ValueError("conflicting_modes")
        return WorkflowFacade(consent_presenter=RichDisclosureConsent().request).prepare(
            WorkflowRequest(
                repository=repo.absolute(),
                task=task,
                source_path=path,
                mode="execute" if execute else "dry_run",
                provider=provider,
                model=model,
                max_requests=max_requests,
                max_input_tokens=max_input_tokens,
                max_output_tokens=max_output_tokens,
                max_wall_seconds=max_wall_seconds,
                output_format="json" if as_json else "rich",
            )
        )

    _display(
        prepare,
        as_json,
        record_requested=record,
        source_repository=repo.absolute(),
    )
