# RepoPilot

RepoPilot is a local-first, terminal-based coding-agent prototype focused on
producing reviewable patches and measuring their quality with independent
evaluation.

## Planned capabilities

- Inspect Python repositories and gather bounded code context.
- Propose changes through policy-checked tools and stage patches for review.
- Verify changes in an isolated environment and report evidence and failures.
- Run reproducible evaluations and retain redacted local run history.

These are project goals, not claims about implemented functionality. See
[PRD.md](PRD.md) and [ARCHITECTURE.md](ARCHITECTURE.md) for the project contracts.

## Install and run

Install [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. From the
repository root, sync the project and run the CLI:

```bash
uv sync
uv run repopilot --help
uv run repopilot --version
uv run repopilot doctor
uv run python -m repopilot --help
```

`doctor` checks the Python version, Git, uv, Docker CLI, and whether the current
directory is inside a Git repository. It does not contact the network or Docker
daemon, inspect credentials, or modify files. Missing tools and a non-Git
directory are warnings; it exits with status 1 only when Python is older than
3.12. Other warnings return status 0.

## OpenAI provider adapter

The offline `MockModelProvider` remains available for deterministic tests. Code
that needs the live Responses API can explicitly instantiate
`repopilot.providers.adapters.openai.OpenAIModelProvider`. Live evaluation uses
it only when `--provider openai` is selected and a matching fresh authorization
is supplied. The SDK reads `OPENAI_API_KEY` from the process environment. Keep
the key outside the repository and never put it in source files or command
output.

## Gemini live evaluation adapter

Phase 5.6 adds `--provider gemini` using the official `google-genai` SDK and
`GEMINI_API_KEY`. Gemini defaults to `gemini-3.5-flash-lite` when `--model` is
omitted; the deprecated 2.5 model is rejected rather than remapped. Provider
selection does not authorize a request: live evaluation still requires a fresh
Gemini-bound authorization and pricing record, explicit
disclosure scope, `--execute-live`, and the exact confirmed run UUID. The
adapter disables SDK retries and automatic function execution. Run
`uv run python scripts/demo_gemini_offline.py` for the injected, no-network
demonstration. When present, the SDK's `model_version` response field is checked
against the exact authorized model and recorded in each case; absent identity is
recorded as unknown. Google lists free-tier input and output token pricing for
this model, but project eligibility and usable quota are separate and must not be
assumed from a Free-tier label. A zero-price pricing file reports a zero local
estimate; it is not a provider-enforced spending cap.

This is an experimental evaluation path. A real Gemini 3.5 Flash-Lite read
continuation was rejected by the provider with HTTP 400; its response body is no
longer available, so the cause is unknown. Local injected-client and SDK
serialization tests pass, but they do not establish provider acceptance or
successful live task completion.

The OpenAI adapter sends the `ModelRequest` messages and function schemas to
OpenAI. Do not send private repository content unless you have chosen to do so.
API requests may incur charges. Normal tests, lint, type checking, and builds use
mocked responses and make no API calls.

For an explicit, minimal live check, configure `OPENAI_API_KEY` and run:

```bash
uv run python scripts/openai_smoke.py --model YOUR_MODEL_ID
```

This sends only a fixed “reply with OK” prompt, has a 15-second timeout, and
does not read repository files or execute tools. It reports success without
printing the model response. The single-decision adapter supports completed text
responses and function-call proposals. It rejects mixed text and function-call
outputs, reasoning items, refusals, incomplete responses, and other output
types because the provider-neutral response contract cannot preserve their
continuation data safely. It also rejects assistant history entries that
combine text and tool calls because their ordering is not represented.

## Current status

The initial CLI and read-only environment check, agent lifecycle contracts,
mock provider, OpenAI Responses API adapter, explicit typed tool registry,
security policy engine, bounded single-decision orchestrator, and Linux copy-based
repository workspace preparation are implemented. Phase 4.2 adds read-only,
bounded repository discovery, UTF-8 excerpts, literal search, Python AST symbol
indexing, and deterministic context selection over that staged copy. The
original single-decision orchestrator validates and authorizes proposals but does
not execute them. Phase 4.7 adds a separate opt-in multi-step orchestrator that
uses the policy-enforced dispatcher for the four bounded read-only repository
tools. Git mutation and agent-trace history are not implemented; finalized-run persistence is
available only through explicit `run --record`. Phase 4.4 adds a bounded safe patch proposal/staging API for
existing UTF-8 files in an owned staging workspace. It does not apply patches to
the source repository or execute replacement content. Phase 5.3 adds a separate
model-generated one-file proposal workflow with trusted opt-in staging in the
manager-owned workspace; staging defaults off. It never applies changes to the
source repository. Phase 5.4 adds a separate opt-in bounded verification and
repair workflow for one staged file. It uses fixed Python syntax and trusted
pytest targets in the existing sandbox, allows up to two current-hash repairs,
and reports `verified_checks_passed` only with complete real-container evidence.
The offline fake-backend demo reports simulated passes as `staged_not_verified`.
External repair feedback needs a separate per-run disclosure grant. No workflow
applies staged changes to the source repository.

Phase 5.5 adds a versioned ten-case synthetic evaluation suite with separate
private task/regression oracles, explicit static/simulated/real-Docker/live-model
modes, reproducibility metadata, and denominator-aware metrics. Run
`uv run python scripts/run_evaluation.py --mode static` to validate the suite,
or use `--mode offline_simulated` for the non-scoring fake-backend loop. Real
Docker evaluation is a separate opt-in requiring a local pre-provisioned,
digest-pinned image; it never pulls an image. Live-model evaluation remains
disabled by default. It requires an external exact-run authorization, current
operator pricing, explicit execution opt-in, exact UUID confirmation, a local
digest-pinned image, external private oracle data, API credentials, and ready
rootless Docker. The CLI dry run validates scope and estimated token cost
without provider or Docker execution. See
[`docs/evaluation-framework.md`](docs/evaluation-framework.md).

Run the offline repair demonstration with `uv run python scripts/demo_repair_loop.py`.
An optional real rootless Docker probe accepts an explicitly reviewed local image
digest using `--image registry/repository@sha256:<digest>`; unavailable Docker
prerequisites are reported as `NOT_RUN`, and the script never pulls images.
Use Linux or WSL2 for workspace preparation and the stored-response probe below.
The OpenAI adapter has not been tested against a live API invocation. Phase 4.5 adds a policy-gated
Docker runner for fixed Python syntax and pytest checks. Phase 5.4 connects it to
the trusted application-level repair workflow; the interactive coding CLI still
does not invoke that workflow. The concrete Docker backend requires Linux, a local isolated daemon, and an operator-provided
digest-pinned image that already contains the required dependencies; the backend also requires a
rootless daemon socket owned by the staging user. Real Docker isolation has not
been verified by fake-backend tests.

Phase 4.6 adds local exact-action patch review and a process-local one-time approval
receipt. The approval preflight is Linux-only and read-only. Live patch application
remains disabled: applying a valid receipt consumes it and reports that source
mutation is unsupported. There is no CLI, agent-loop, or model-callable live-write
path. The receipt ledger and audit metadata do not survive process exit and do not
provide cross-process replay prevention.

Phase 5.9.0 adds ephemeral Linux source identity snapshots tied to the workspace's initial source
inode/parent metadata and content baseline, a canonical candidate-bound projection of complete
verification evidence, version-two approval-manifest bindings, process-local receipt revocation,
and a separate source-application report contract. Phase 5.9.1 adds an application-internal
low-level writer for one exact existing `src/*.py` file when given a sealed trusted intent. It uses
descriptor-relative operations, a private temporary file, final revalidation, rename reconciliation,
fsync, readback, and bounded physical-outcome reporting. The writer does not issue consent or
verification evidence and is not wired into the CLI, provider, model tools, approval workflow,
Docker, Git, or SQLite; production source application remains disabled. Source snapshots are not
stored in SQLite. Synthetic writer/evidence tests use disposable repositories and do not establish
real Docker acceptance, same-user race freedom, or absolute crash durability. Post-rename uncertain
outcomes are reported without automatic rollback.

Phase 5.9.3 tightens report consistency and lifecycle handling. Reports separately state whether the
writer was invoked, whether replacement was attempted, whether the replacement was observed, and
whether readback, sync, cleanup, and descriptor closure completed. If a syscall may have changed the
file before raising, the outcome remains unknown unless trusted identity and readback evidence resolve
it. Cancellation or a failed receipt revocation prevents further use of the approval through the
application service. Filesystem cleanup failures are reported as uncertain, without retry or rollback.
These controls remain process-local and do not make filesystem operations
race-free or guarantee rollback.

Repository-intelligence defaults cap discovery at 20,000 entries, 2,000 files,
and depth 20; each input file at 1 MB; returned text at 64 KB and 400 lines;
search at 500 files, 4 MB, and 500 matches; Python indexing at 500 files, 8 MB,
and 50,000 AST nodes; and combined selected context at 64 KB. These operations
read only an active workspace owned by its `WorkspaceManager`. Secret filtering
is best-effort, and AST results are syntactic rather than semantic. Trusted
application configuration can change these defaults but must keep them bounded.
The separate dispatcher caps each structured result at 16 KB by default and uses
a five-second soft execution budget; synchronous filesystem operations cannot be
interrupted while in progress. Read results are not independent verification.

### Offline coding-task demonstration

Run the synthetic empty-input bug demonstration with:

```bash
uv run python scripts/demo_coding_task.py
uv run python scripts/demo_coding_task.py --json
```

The demonstration creates an isolated disposable repository, makes two scripted
decisions with `MockModelProvider`, performs a real bounded repository read through
the existing read-only dispatcher, and stages a known fixture correction in its
manager-owned workspace. The patch comes from trusted fixture data; model output
does not supply patch contents. The report separates AST/fixture checks from
independent sandbox verification. Sandbox tests are `NOT_RUN` by default.

To request sandbox tests, provide a reviewed digest-pinned image and a working
rootless Docker environment:

```bash
uv run python scripts/demo_coding_task.py --run-sandbox \
  --docker-image registry.example/repopilot-tests@sha256:REPLACE_WITH_REVIEWED_DIGEST
```

This demonstration does not execute commands on the host, apply changes to a live
repository, or request approval. Linux is the supported workspace security target.
Windows users can use an Ubuntu WSL distribution; WSL and Docker availability and
isolation must be checked separately. A demonstration run is not independent
verification unless the sandbox tests actually run successfully.

### Opt-in multi-step read-only workflow

Trusted application code can explicitly invoke `MultiStepAgentOrchestrator` with
the exact read-only registry and a dispatcher already bound to the active staging
workspace and run. It validates the whole proposed tool-call batch before any
dispatch, reuses the dispatcher's policy and workspace checks, preserves call IDs
and order, and returns actual bounded results as untrusted tool feedback. Any
invalid, denied, approval-required, or failed call stops the workflow. Request,
tool-call, run-time, feedback, conversation, and event budgets are finite.

The default feedback workflow uses the deterministic mock. For an operator-approved
live probe, configure `OPENAI_API_KEY` and choose an exact Responses model snapshot
that supports stored responses and custom functions. From Linux or WSL2, run

```bash
uv run python scripts/verify_openai_continuation.py --model "$MODEL_SNAPSHOT" --approve-paid-stored-fixture
```

This authorizes paid requests and OpenAI storage of a fixed prompt and a generated
`example.py` fixture. The probe accepts no repository path. Its limits are three requests,
1,024 output tokens per request, 4 KiB total result content, and 90 seconds overall.
Earlier context can incur input-token charges on each turn. Reported usage limits apply
after responses arrive. The default data retention for stored responses is at least 30 days.
Zero Data Retention projects cannot use this strategy. See [OpenAI data controls](https://developers.openai.com/api/docs/guides/your-data).

`continuation_observed` means the model returned text after a real read. The probe grants
only staging reads and has no integration with Git, Docker, patch staging, or live writes.
A model's text response ends the run as `PARTIAL`, never `COMPLETED` or verified.

### Linux workspace checks from Windows

Run the project from an Ubuntu WSL distribution, preferably from its Linux filesystem (for example,
`~/src/RepoPilot`), then run `uv sync --frozen`, `uv run pytest -q`, and
`uv run pytest tests/security/test_repository_intelligence.py -q`. Workspace and repository
intelligence tests are Linux-only; native Windows skips do not verify those boundaries. Check that
WSL is available separately with `wsl --status` in PowerShell and confirm the shell reports Linux
with `uname -s`.
To exercise the concrete sandbox backend, use Linux (or WSL2 with Docker Desktop integration
verified separately) and configure an already available digest-pinned image. RepoPilot does not
install or configure WSL or Docker. Rootless/user-namespace isolation and image contents must be
verified independently; regular CI runner tests use a fake backend and do not claim real Docker
isolation.

The project pins Python 3.12 in `.python-version`; `pyproject.toml` supports
Python 3.12 and newer.

## Offline agent demonstration

Run the five-scenario, deterministic demonstration with:

```bash
uv run python scripts/demo_offline_agent.py
```

It creates a synthetic repository in a temporary directory and demonstrates an
authorized read proposal, a denied host operation, a change requiring human
approval, a text response, and a provider failure. The output contains run
metadata and policy decisions only. It uses the mock provider, makes no network
requests, and never executes proposed tools or modifies a user repository.
The authorization outcomes are illustrative; no tool result or independent
verification is produced.

Example output:

```text
RepoPilot offline simulation (mock provider; proposed tools are never executed)

Scenario: allowed_proposal
  Status: PARTIAL
  Termination reason: authorized_proposal_not_executed
  Authorization: ALLOW (capability_allowed)
  Tools executed: no
  Independently verified: no
```

## Continuous integration

GitHub Actions runs the quality checks on pushes to `main`, pull requests
targeting `main`, and manual `workflow_dispatch` runs. The workflow uses Ubuntu
and Python 3.12, installs dependencies from `uv.lock`, checks Ruff formatting
and lint, runs mypy and pytest, measures coverage, validates the pre-commit
configuration, runs workspace and repository-intelligence, patch-staging, and
patch-approval integration/security targets on Ubuntu, runs the offline coding-task
E2E test, and builds the package. The default workflow does not start Docker; the
demonstration's Docker tests remain opt-in and are not part of the CI proof. When
generated, `coverage.xml` is
uploaded as a workflow artifact; no third-party coverage service is used.

Run the same checks locally after `uv sync`:

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy src/repopilot
uv run --no-sync pytest -q
uv run --no-sync pytest --cov=repopilot --cov-report=term-missing --cov-report=xml
uv run --no-sync pre-commit validate-config
uv build
```

The initial workflow is a single Ubuntu/Python 3.12 job. It does not yet run a
Windows matrix, Docker sandbox smoke tests, live-model evaluations, or enforce a
coverage threshold. Workflow behavior still needs confirmation on GitHub after
the repository is pushed.

## Real Docker verification (Phase 5.1)

See [the controlled Linux workflow](docs/docker-verification.md) for image review,
read-only readiness diagnostics and the explicit synthetic smoke command. Real
Docker verification is NOT_RUN in the Windows development session; ordinary CI
passes only offline contracts. No approved image digest is shipped.

## Model-generated patch proposal demonstration

On Linux or WSL2, run the deterministic synthetic proposal workflow:

```bash
uv run python scripts/demo_patch_proposal.py
```

The mock model reads a generated Python file and supplies a complete replacement
through the strict `propose_patch` function schema. RepoPilot validates the
replacement against the source hash and existing patch limits. Staging is a
trusted application decision and defaults to proposal-only; this demonstration
explicitly enables the existing staged-write capability. It changes only the
manager-owned staging copy, returns a bounded diff labeled as untrusted model
content, and checks that the source hash is unchanged. It does not run Docker,
contact a provider, apply to the source repository, or independently verify the
code. See [the patch proposal protocol](docs/patch-proposals.md) for the exact
format and limitations.

### Local CLI preflight

Use `repopilot inspect --repo .` to list a bounded selection of eligible Python
files and discovered test filenames. Git HEAD is null when unavailable.
Use `repopilot run --repo . --task "Handle empty input" --path src/example.py`
to preview the selected scope and limits. Dry run is the default. Both commands
accept `--json` for stdout reporting. Preflight prepares a disposable Linux
workspace. It makes no provider or Docker requests. Explicit `--execute`
requires an exact provider/model and interactive disclosure consent; non-TTY use
is blocked, and even affirmative consent still returns `execution_unavailable`.

For the consent-only workflow, specify both provider and exact model:

```bash
uv run repopilot run --repo . --task "Handle empty input" --path src/example.py \
  --execute --provider openai --model gpt-4.1-mini
```

This performs local preflight and asks for TTY-only disclosure approval. Even after approval, this
phase reports `execution_unavailable`, sends no model request, and cleans up its temporary workspace.
The consent grant is process-local and is not saved. `--json` keeps the machine-readable report on
stdout and uses stderr for any interactive preview. Gemini execution is not available in this CLI.

The application-only injected workflow can optionally verify a successfully staged proposal using
fixed syntax and pytest checks in rootless Docker. It requires an exact digest-pinned image already
approved by trusted facade configuration and a bounded tuple of existing test files. The same run
deadline covers provider and verification work; cleanup and OS scheduling may overrun the cooperative
deadline. Only complete real-container evidence can report `verified=true`; simulated checks remain
incomplete. A caller may separately authorize up to two repairs and disclosure of the fixed
`safe-verification-v1` feedback projection. Raw test output is never sent to the repair provider, and
each repaired candidate is verified again against the same fixed checks and cumulative budgets. This
does not enable provider execution in the CLI, apply a patch to the source repository, or establish
held-out benchmark success.

### Opt-in local run recording

Phase 5.8.2 adds an application-layer SQLite repository for a minimized finalized run record,
Phase 5.8.3 adds the opt-in CLI integration, and Phase 5.8.5 hardens storage initialization and
stored-row validation. The `repopilot run --record` option asks the application
service to initialize or use that store after preflight finalizes. Phase 5.8.4 adds read-only lookup:

```bash
uv run repopilot history [--limit 1..100] [--json]
uv run repopilot show RUN_ID [--json]
```

These commands read only runs previously saved with `run --record`; they do not initialize, migrate,
repair, or change the database. A missing database is empty history for `history` and a
`database_missing` result for `show`; an existing empty database is `listed` with no records. A
missing run returns `not_found`. `history` exits 0 for listed or missing-database results, `show`
exits 5 when the database or run is missing, invalid input exits 2, storage failures exit 4, and
`Ctrl-C` exits 130.

The Linux database defaults to `~/.local/share/repopilot/repopilot.db`, uses the packaged Alembic
`0001_run_history` migration, and is restricted to supported local filesystems with
user-owned `0700` directory and `0600` database permissions. It stores no task text, source content,
patch, raw test output, credentials, grants, or private benchmark data. Default runs never open the
database. When requested, JSON contains separate `workflow` and `recording` results; storage failure
uses exit code 4 and leaves the workflow status intact. Recording retains selected metadata locally
until explicit out-of-band deletion; no deletion or export command exists. History/show display only
the approved stored record fields and never resume a workflow or recover consent. See
[DATABASE.md](DATABASE.md) for schema and filesystem limitations.

### Phase 5.9.2 verified source application boundary

Phase 5.9.2 adds an application-only path that can connect a current staged single-file Python
candidate, fresh complete verification, exact human consent and one-use manifest-v2 approval to the
Linux source writer. Production CLI source application remains unavailable; no apply command, model
tool, provider path, or history replay can invoke it. Synthetic contract tests use temporary
repositories and do not demonstrate independently executed rootless Docker verification or live-model
repair success. Same-user filesystem races and filesystem durability limits remain; application is
not rolled back automatically after an uncertain mutation.

Reports distinguish approval, verification, writer invocation, replacement-attempt and observation,
source integrity, and durability. Unexpected operational errors become bounded reason codes; raw
exception text is not included. Missing readback evidence remains unknown; cleanup and sync uncertainty
remain explicit separate facts. Terminal approval
closure rejects new requests and revokes unused receipts; concurrent requests for one operation ID
cannot issue multiple receipts. This is an in-process lifecycle guarantee, not persistent or
cross-process revocation.
