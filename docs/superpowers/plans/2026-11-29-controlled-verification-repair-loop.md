# Controlled Verification and Repair Loop Implementation Plan

> **For agentic workers:** Execute inline task-by-task with existing repository contracts. Steps use checkbox syntax for tracking.

**Goal:** Add an opt-in bounded loop that stages one model proposal, runs fixed sandbox checks, and permits at most two safe same-file repairs.

**Architecture:** Keep proposal creation, staging, verification, and repair in a trusted application orchestrator. Add a revision-specific compare-and-swap method to `PatchStager`; use the existing `SandboxRunner` and require complete real-backend evidence for `VERIFIED_CHECKS_PASSED`. Fake backends can demonstrate repair behavior but can only return simulated/unverified outcomes.

**Tech Stack:** Python 3.12+, Pydantic v2, existing provider, staging, and sandbox contracts; deterministic pytest fakes.

**Spec:** User-pasted Phase 5.4 request.

## Global Constraints

- Loop, verification, staged writes, and external repair feedback are opt-in and trusted-configuration controlled.
- Initial hash binds to the original baseline; each repair hash binds to the current staged bytes.
- Only the initially authorized existing UTF-8 Python file may be revised.
- Verification uses fixed syntax and explicitly trusted pytest targets with no host execution.
- Only a trusted real Docker backend with verified evidence may produce `VERIFIED_CHECKS_PASSED`.
- No source application, paid provider call, implicit image pull, or Phase 5.5 work.

## Review Focus

- A stale second repair must fail compare-and-swap without changing the staged file.
- Any unrelated staged mutation must stop verification/repair before model feedback.
- A fake backend returning exit code zero must never be labeled verified.
- A passing syntax check with missing test targets must remain partial.
- External repair must fail before transmission without a matching feedback grant.

## Files and Responsibilities

- `src/repopilot/application/patch_staging.py`: narrowly scoped revision validation and atomic CAS through the existing writer.
- `src/repopilot/sandbox/execution.py`: expose exact manager/handle/run binding and trusted image/limit metadata.
- `src/repopilot/application/repair_loop.py`: typed lifecycle, cumulative limits, bounded feedback, attempts, evidence report, and terminal outcomes.
- `src/repopilot/application/repair_demo.py`, `scripts/demo_repair_loop.py`: synthetic fixture and fake/optional real modes.
- `tests/security/test_patch_staging_revision.py`, `tests/unit/test_repair_loop.py`, `tests/integration/test_repair_loop_demo.py`: CAS, state/evidence, provider, and deterministic end-to-end coverage.
- `README.md`, `ARCHITECTURE.md`, `SECURITY.md`, `TESTING.md`, `docs/patch-proposals.md`, `docs/docker-verification.md`: describe the actual boundaries and evidence.

## Tasks

### Task 1: Revision-specific staging contract

- [x] Add Linux tests for a current-hash revision, stale hash, wrong file, unrelated mutation, symlink/hardlink substitution, policy denial, and concurrent CAS attempts.
- [x] Implement `PatchStager.revise(proposal, *, authorized_path, expected_current_sha256)` using strict proposal parsing, existing shape/limits, fresh authorization, workspace comparison, and `WorkspaceWriteAccess.replace_bytes` CAS.
- [x] Preserve the original baseline and existing `stage()` behavior; verify final diff still compares against initial baseline.

### Task 2: Typed repair lifecycle and trusted verification

- [x] Define loop config, attempt/evidence records, terminal result statuses, and deterministic transitions.
- [x] Add tests for default disabled behavior, fixed targets, real-evidence gating, same snapshot across syntax/pytest, missing targets, cleanup failure, command failure, timeout, cancellation, and budgets.
- [x] Implement bounded cumulative request/tool/repair/time/token/feedback/event accounting and bind runner to the same manager, handle, run, and workspace.

### Task 3: Repair provider and disclosure boundary

- [x] Add typed proposal-only repair requests in fresh provider sessions with no fabricated continuation history.
- [x] Test malformed/multiple/replayed proposals, exhausted budgets, provider timeout/rate limit, cancellation, and prompt-injection text treated only as untrusted evidence.
- [x] Require a matching explicit feedback grant for non-mock providers; authorize candidate content, patch disclosure, and failure output separately and recheck before each send.

### Task 4: Offline demonstration and optional real probe

- [x] Add a synthetic failing candidate, observed fake verification failure, mock-generated repair with actual current hash, and simulated passing re-verification.
- [x] Assert staged digests, original source unchanged, attempt limits, and fake results never claim real verification.
- [x] Add an explicit image/context-gated real mode that reports `NOT_RUN` when prerequisites are unavailable and never pulls an image.

### Task 5: Documentation and complete verification

- [x] Update the six named project and workflow docs; state fake/real backend distinction and no general correctness claim.
- [x] Run the requested Windows and Ubuntu/WSL sync, lint, format, mypy, full/category tests, coverage, pre-commit, build, and diff checks.
- [x] Run only the offline demo by default; do not make paid OpenAI calls or claim real Docker verification unless the opt-in probe actually passes.

## Self-Review

- Every requirement maps to the revision contract, typed repair service, provider grant, optional demo, or documentation tasks above.
- No task exposes a staging or command-execution tool to the model.
- The single allowed repair file and one-active-candidate rule keep the CAS protocol narrower than the general patch API.
- GitHub CI and any live Docker image remain operator verification, not assumed evidence.
