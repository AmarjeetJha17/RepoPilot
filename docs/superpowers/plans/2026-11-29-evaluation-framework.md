# RepoPilot Phase 5.5 Evaluation Framework Implementation Plan

> **For agentic workers:** Execute inline task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Add a reproducible, secure ten-case evaluation framework that separates agent execution, public verification, hidden-oracle scoring, evidence, and metrics.

**Architecture:** Use strict versioned JSON manifests and distinct public/private task types. Compose the existing repair loop for active candidates, capture exact staged bytes through manager-owned read access, then use a separate manager and existing fixed-command sandbox for evaluator-only baseline/reference/oracle checks.

**Tech Stack:** Python 3.12, Pydantic v2, stdlib JSON/hashlib/statistics/uuid/datetime, existing RepoPilot providers, workspaces, repair orchestrator and Docker runner.

**Spec:** `docs/superpowers/specs/2026-11-29-evaluation-framework-design.md`

## Global Constraints

- Never expose evaluator-only files or failure output to agent tools, prompts, events, or repair feedback.
- Oracle and candidate code run only through existing restricted Docker sandbox in real mode.
- Fake backend runs never count as independent task success or real verification.
- No model-controlled command, image, workspace root, or capability.
- No live API calls, image pulls, source application, or Phase 5.6.
- No commit, push, or merge.

## Review Focus

- Malformed manifest paths and symlink swaps: fail closed before copying or executing.
- Oracle files accidentally present in the active workspace: reject before agent execution.
- Candidate digest/result/workspace mismatch: do not score; return integrity failure.
- Hidden failure output reaching model context or reports: expose only safe evaluator status.
- Fake, unsupported, or incomplete sandbox evidence: never count as real task success.

## Files and Responsibilities

- Create `src/repopilot/evaluation/models.py`: strict manifest, public agent view, result, evidence, metric, and reproducibility contracts.
- Create `src/repopilot/evaluation/manifest.py`, `fixtures.py`: bounded JSON parsing, path safety, hashes, and fixture integrity.
- Create `src/repopilot/evaluation/oracle.py`: safe candidate snapshot handoff and independent baseline/reference/candidate scoring through separate workspace/runner instances.
- Create `src/repopilot/evaluation/runner.py`: mode handling, repair-loop composition, safe capture, repeated runs, and per-case records.
- Create `src/repopilot/evaluation/metrics.py`, `reporting.py`: exact denominators, aggregate results, stable JSON serialization.
- Create `benchmarks/suites/python-maintenance-v1/manifest.json`, ten public `fixtures/case-NNN/` trees, and consume oracle/reference/scripted artifacts only from an operator-managed external private root.
- Create `scripts/run_evaluation.py`, `docs/evaluation-framework.md`.
- Tests under `tests/unit/test_evaluation_*.py`, `tests/security/test_evaluation_boundaries.py`, and `tests/integration/test_evaluation_*.py`.
- Update `ARCHITECTURE.md`, `SECURITY.md`, and `TESTING.md` with implemented boundaries and validation modes.

## Tasks

### Task 1: Typed contracts, manifest, and fixture integrity

- [x] Write failing tests for strict schema/version, unknown fields, duplicate IDs, traversal/absolute paths, missing/bad hashes, symlink escapes, duplicate/overlapping paths, and bounded timeout/resource values.
- [x] Implement typed models, strict JSON loading, root-contained no-follow file checks, fixture/oracle/reference digests, and distinct public task projection.
- [x] Add ten public synthetic fixtures and verify public fixture hashes/category coverage; keep private oracle/reference/scripted data external.
- [x] Run focused evaluation contract tests.

### Task 2: Independent sandbox oracle and snapshot handoff

- [x] Test that oracle files are absent from the agent fixture, candidate bytes are read only from the active manager handle, and candidate/result/hash mismatch is rejected.
- [x] Test that hidden results are safe booleans/status only and cannot be forwarded into repair feedback/events.
- [x] Implement distinct evaluator source/workspace construction with strict digests and the existing fixed pytest runner; add baseline/reference oracle checks.
- [x] Run focused security and sandbox contract tests; real execution remains opt-in without a pinned image.

### Task 3: Evaluation orchestration and explicit modes

- [x] Test no-agent baseline, deterministic scripted provider, fake backend non-scoring, live-model `LIVE_MODEL_NOT_RUN`, cancellation/unsupported/interrupted records, repetitions/order/IDs, and source integrity.
- [x] Implement mode runner using `RepairLoopOrchestrator`, candidate capture before workspace cleanup, fixed public checks, independent real oracle scoring, and safe per-case evidence.
- [x] Add no-agent, scripted, simulated and real-Docker execution wiring; real path checks readiness and never pulls.
- [x] Run offline mode tests. The real Docker probe remains opt-in and was not run because no approved image was provided.

### Task 4: Metrics, reports, CLI, and documentation

- [x] Test exact numerators/denominators, null empty populations, median time, usage gaps, safe JSON, and report round-trip.
- [x] Implement metrics/reports, safe JSON CLI, and live-mode not-run behavior.
- [x] Update architecture/security/testing docs; keep DB unchanged because no persistence is added.
- [x] Run WSL lint, format, mypy, unit/contract/integration/security tests, focused coverage, build, and diff checks. Windows-native execution was not used for Linux-only workspace execution.

## Self-Review

- The public checkout and active agent workspace never receive private oracle/reference/script files.
- Oracle output remains evaluator-only and is never a repair prompt.
- No-agent and scripted baselines use equal scoring, while the reference is only an oracle validation control.
- Simulated runs may test orchestration but cannot claim task success.
- Real-Docker evaluation requires a reviewed digest-pinned image already available locally.
