# RepoPilot Phase 5.5 Evaluation Framework Design

## Intent

Build a reproducible local benchmark for RepoPilot's Python maintenance workflow. Reports must distinguish proposal/staging, public checks, independent hidden-oracle scoring, sandbox evidence, and aggregate metrics. The initial suite contains ten versioned synthetic tasks.

## Goals and constraints

- Support static contract validation, offline simulation, real rootless Docker synthetic scoring, and a future live-model mode that returns `LIVE_MODEL_NOT_RUN` in this milestone.
- Reuse `RepairLoopOrchestrator`, `WorkspaceManager`, `SandboxRunner`, typed provider results, and the fixed pytest command.
- Keep task-visible fixture roots separate from private oracle and reference roots. The model receives only task text and the active fixture workspace.
- Capture the exact staged candidate from manager-authorized read access before cleanup. Verify its digest against the typed repair result before independent scoring.
- Run hidden oracle code only in a second evaluator-owned `WorkspaceManager` workspace through `SandboxRunner`; never send hidden output to the repair loop or normal events.
- Do not apply changes to source repositories, call paid providers, pull images, claim simulated success, or implement Phase 5.6.
- Manifests are strict JSON, treated as untrusted data, and cannot supply commands or grant capabilities.

## Approaches considered

1. **Separate evaluator workspace and existing sandbox runner (chosen).** Snapshot the verified candidate and oracle files into a distinct evaluator input tree, prepare a separate manager-owned workspace, then run only fixed pytest targets. This adds a bounded handoff but preserves the agent/oracle boundary and existing Docker enforcement.
2. **Inject oracle files into the active agent workspace after its run.** Rejected because it risks agent read-tool, event, and repair-feedback exposure and muddies workspace evidence.
3. **Add a special oracle execution command/backend.** Rejected because it duplicates the already fixed pytest sandbox policy and expands the runtime surface without improving the separate-workspace boundary.

## Data and trust boundaries

- `BenchmarkCase` contains evaluator-only references and digests. A separate `AgentTaskView` contains only task text, modification allowlist, and public checks.
- Suite fixtures contain one editable Python module and trusted public pytest targets. Oracle tests, reference implementations, and scripted responses live outside the fixture tree.
- The trusted loader validates schema version, strict fields, duplicate IDs, root-contained normalized paths, no symlinks, immutable SHA-256 values, and finite resource ceilings.
- The runner requires repair-loop candidate hash, final attempt hash, and actual staged bytes to agree; only the case's single authorized Python path may differ.
- Hidden-oracle output is not copied into `RepairLoopResult`, provider messages, event logs, or user-facing diagnostics. Reports contain safe status and evidence metadata only.
- Real scoring requires the exact Docker CLI backend, a digest-pinned locally available image, and complete sandbox result evidence. No implicit image pull occurs.
- Baseline and reference oracle validation runs through the same sandbox; oracle code never runs on the host. Reference outputs are validation artifacts, never agent successes.

## Evaluation modes and baselines

- **Static:** load and validate suite/fixture/oracle/reference digests and report schemas; no model or sandbox execution.
- **Offline simulated:** run a deterministic scripted provider and fake backend to cover orchestration/reporting. It can never count as real verification or independent oracle success.
- **Real Docker synthetic:** require operator-selected image digest and Docker context; verify baseline fails the designated task oracle, reference passes it, then run no-agent and scripted baselines and independently score each candidate.
- **Live model:** always return `LIVE_MODEL_NOT_RUN` in Phase 5.5. No credentials, billing consent, provider calls, or live claims are accepted here.

The ten initial tasks cover arithmetic, empty input, a boundary, string normalization, off-by-one processing, dictionary aggregation, sorting, exception handling, cross-function behavior in one module, and stateful processing. Each has a deliberately flawed baseline, public tests, independent task oracle, regression oracle, evaluator-only reference, and a distinct scripted provider response.

## Metrics and reproducibility

Metrics are defined from attempt records rather than provider claims: task success uses independent oracle passes over valid attempts; public pass uses public checks over attempts; repair recovery uses independently successful repaired cases over eligible initially failing cases; patch staging uses staged candidates over proposals; regression uses failed previously-passing regression oracles over applicable cases; median wall time uses observed elapsed time for valid attempts. Missing/unsupported data stays null with a denominator and status count, not fabricated as zero-valued evidence. Reports also include provider token usage when available, and safe per-case failures.

Each report records suite/manifest/fixture/oracle digests, RepoPilot revision, Python/evaluator versions, mode, provider/model label, image digest, seed, budgets, UTC timestamp, repetition index, run/task IDs, candidate hash, check evidence, runtime/resource ceilings, and original-source integrity. Run identifiers may be deterministic from trusted run seed, suite digest, case, mode, and repetition; a fixed seed does not claim deterministic model generation.

## Non-goals

No database persistence, dashboard, general command execution, arbitrary dependencies, multi-file patching, model training claim, live API evaluation, source application, or Phase 5.6 work.
