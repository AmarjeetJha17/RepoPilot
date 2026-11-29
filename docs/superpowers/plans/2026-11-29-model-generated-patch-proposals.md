# Model-Generated Patch Proposals Implementation Plan

> **For agentic workers:** Execute inline task by task using the repository's existing contracts. Steps use checkbox syntax for tracking.

**Goal:** Add a bounded workflow that lets a model propose a single existing-file replacement, validates it, and stages it only under trusted application authorization.

**Architecture:** Keep the existing read-only multi-step orchestrator's default behavior unchanged. Add an opt-in `propose_patch` schema whose validated arguments become the existing `PatchProposal`; a separate application workflow binds the dispatcher and `PatchStager` to the same run, manager, and handle. The model never calls `stage_patch`; trusted application code invokes `PatchStager.stage()` only when staging is enabled.

**Tech Stack:** Python 3.12+, Pydantic v2, existing provider-neutral tool registry, `MultiStepAgentOrchestrator`, `PatchStager`, pytest.

**Spec:** User-pasted Phase 5.3 request.

## Global Constraints

- Proposal payloads are capped by the existing registry's 16,384-byte argument limit and Responses' 32,768-byte ceiling.
- One model proposal may replace exactly one existing UTF-8 file; no create, delete, shell, Git, Docker, or source application.
- Staging defaults off and must pass the existing `PatchStager` authorization and preflight.
- Provider feedback remains subject to the Phase 5.2 disclosure grant; never send staged source, diffs, or errors back to the provider.
- No retry after ambiguous provider or partial staging outcomes; no automated repair cycle.

## Review Focus

- A response mixing a proposal with read calls must fail before any read or write executes; test atomic batch rejection.
- A malformed or over-limit proposal must fail before staging; test schema and argument byte ceilings.
- A stale workspace or source hash must stop staging; test identity and baseline checks.
- A disabled staging flag must return proposal-only without modifying staged bytes; test source and staging hashes.
- A partial single-file write or truncated diff must be reported accurately; test partial result and explicit truncation.

## Files and Responsibilities

- `src/repopilot/tools/proposals.py`: strict one-file model-facing schema and proposal registry.
- `src/repopilot/agent/multistep.py`: optional proposal response handling; preserve read-only defaults.
- `src/repopilot/application/patch_proposals.py`: trusted run/workspace binding, validation, optional staging, bounded diff result.
- `src/repopilot/application/patch_staging.py`, `src/repopilot/tools/dispatcher.py`: expose exact object/run binding checks only if needed; retain current authorization path.
- `src/repopilot/providers/adapters/openai.py`: allow only the known proposal schema within a stored read session and terminate without feeding proposal data back.
- `scripts/` and `tests/`: generated Python fixture demo plus unit/contract/integration/security coverage.
- `README.md`, `ARCHITECTURE.md`, `SECURITY.md`, `TESTING.md`, and patch workflow documentation: document format, authorization, limitations, and evidence boundary.

## Tasks

### Task 1: Strict proposal contract

- [x] Add a Pydantic tool-argument model requiring schema version 1 and exactly one `replace_text` item.
- [x] Add unit tests for valid proposal, unknown fields/version/operation, empty or multi-file batches, and invalid digests.
- [x] Verify `ToolRegistry` rejects oversized JSON before staging.

### Task 2: Opt-in model proposal outcome

- [x] Add an optional proposal registry to `MultiStepAgentOrchestrator`; default registry and existing read-only behavior stay unchanged.
- [x] Validate the complete call batch; accept exactly one proposal-only call and reject mixed or duplicate proposal calls before dispatcher invocation.
- [x] Return the existing `PatchProposal` as run metadata without calling a handler or claiming verification.
- [x] Add unit/security tests for proposal validation, call limits, mixed batches, and unchanged existing orchestrator tests.

### Task 3: Trusted application staging workflow

- [x] Add `PatchProposalOrchestrator.run(config, *, allow_staged_writes=False)` returning safe proposal/staging metadata and optional bounded diff.
- [x] Bind run ID, dispatcher, manager, handle, stager, workspace identity, baseline hashes, and trusted limits before provider work or staging.
- [x] Validate proposals with `PatchStager.validate_proposal`; if enabled, call `PatchStager.stage()` once and report `STAGED`, `FAILED`, or `PARTIAL` exactly.
- [x] Generate diffs only through `PatchStager.generate_diff()` and include truncation metadata and an explicit untrusted-content label.
- [x] Test proposal-only behavior, mismatches, denied capability, stale source, partial stage, diff truncation, and cancellation.

### Task 4: OpenAI continuation and offline demonstration

- [x] Permit the exact trusted `repo_read_text` and `propose_patch` schemas in a stored session; preserve existing call/output correlation and invalidate the session after proposal or ambiguity.
- [x] Keep repository contents flowing only under the existing per-run disclosure grant; do not echo proposal/diff/errors to the provider.
- [x] Add an offline synthetic `add(a, b)` demonstration where the mock response itself supplies the replacement; assert staging and unchanged source hashes.
- [x] Test provider cancellation and ensure proposal calls never execute through the read-only dispatcher.

### Task 5: Documentation and verification

- [x] Update README, architecture, security, testing, and patch workflow docs.
- [x] Run targeted tests after each task, then the full unit/integration/security, coverage, lint, format, type, build, and diff checks on Windows and Ubuntu 24.04 WSL where supported.
- [x] Confirm no paid OpenAI requests and no live source application occurred.

## Self-Review

- All proposal, authorization, staging, provider, diff, lifecycle, security, demo, and documentation requirements map to Tasks 1–5.
- Multi-file proposals fail schema validation; partial writes remain explicitly surfaced by the existing stager.
- No new write primitive or rollback path is introduced.
- No independent workstream exists; the application, provider, and proposal contracts must change together.
