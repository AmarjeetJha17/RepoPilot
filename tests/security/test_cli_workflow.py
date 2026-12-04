import pytest

from repopilot.application.cli_workflow import WorkflowFacade, WorkflowRequest


@pytest.mark.parametrize("kind", ["valid", "symlink", "missing", "missing_root"])
def test_preflight_is_local_and_metadata_only(tmp_path, monkeypatch, kind):
    root = tmp_path / "repo"
    source = root / "src/x.py"
    source.parent.mkdir(parents=True)
    secret = "private-marker-for-test"
    if kind == "valid":
        source.write_text("pass\n")
    elif kind == "symlink":
        source.symlink_to(tmp_path / "outside.py")

    def forbidden(*args, **kwargs):
        pytest.fail("external dependency constructed")

    for name in (
        "repopilot.providers.adapters.openai.OpenAIModelProvider",
        "repopilot.providers.adapters.gemini.GeminiModelProvider",
        "repopilot.sandbox.docker_backend.DockerCliBackend",
    ):
        monkeypatch.setattr(name + ".__init__", forbidden)
    report = WorkflowFacade().prepare(
        WorkflowRequest(
            repository=root if kind != "missing_root" else root / "missing",
            task=secret,
            source_path="src/x.py",
        )
    )
    assert report.status == ("dry_run" if kind == "valid" else "blocked")
    assert report.input_tokens is report.output_tokens is report.estimated_cost_usd is None
    assert not report.verified and not report.provider_contacted
    output = report.model_dump_json()
    assert secret not in output and str(root) not in output and len(output) < 1024
    if kind == "valid":
        assert source.read_text() == "pass\n"
