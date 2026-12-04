"""Render a single safe application report to stdout."""

import json

import typer
from pydantic import BaseModel
from rich.console import Console
from rich.syntax import Syntax
from rich.text import Text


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
