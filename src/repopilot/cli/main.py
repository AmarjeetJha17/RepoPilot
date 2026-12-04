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
from repopilot.application.services import inspect_environment
from repopilot.context.models import IntelligenceError
from repopilot.sandbox.workspace import WorkspaceError
from repopilot.ui.disclosure_consent import RichDisclosureConsent
from repopilot.ui.doctor import render_doctor
from repopilot.ui.workflow import render_workflow

app = typer.Typer(add_completion=False, no_args_is_help=True)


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


class _Failure(BaseModel):
    status: Literal["blocked", "failed", "cancelled"]
    reason: Literal[
        "invalid_input",
        "preflight_failed",
        "internal_error",
        "interrupted",
        "consent_invalidated",
    ]


def _display(operation: Callable[[], BaseModel], as_json: bool) -> None:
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
        report = _Failure(status="blocked", reason="consent_invalidated")
        code = 3
    except (WorkspaceError, IntelligenceError):
        report = _Failure(status="blocked", reason="preflight_failed")
        code = 3
    except ValueError:
        report = _Failure(status="blocked", reason="invalid_input")
        code = 2
    except KeyboardInterrupt:
        report = _Failure(status="cancelled", reason="interrupted")
        code = 130
    except Exception:
        report = _Failure(status="failed", reason="internal_error")
        code = 1
    render_workflow(report, as_json)
    if code:
        raise typer.Exit(code)


class _WorkflowCommand(TyperCommand):
    """Keep rejected argument values out of parser diagnostics."""

    def parse_args(self, ctx: _click.Context, args: list[str]) -> list[str]:
        as_json = "--json" in args
        try:
            return super().parse_args(ctx, args)
        except UsageError:
            render_workflow(_Failure(status="blocked", reason="invalid_input"), as_json)
            raise typer.Exit(2) from None


@app.command("inspect", cls=_WorkflowCommand)
def inspect_command(
    repo: Annotated[Path, typer.Option("--repo")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List eligible Python and test files from a disposable local snapshot."""
    _display(lambda: inspect_repository(repo.absolute()), as_json)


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

    _display(prepare, as_json)
