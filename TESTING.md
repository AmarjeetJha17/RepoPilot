# RepoPilot — Testing, Evaluation, and Release Quality

> Status: Proposed v1.0 · Testing strategy: deterministic first; live-model evaluations separately

## 1. Quality philosophy
Code generation does not prove correctness. For every AI action, distinguish **tool executed**, **test passed**, **independent oracle passed**, and **user approved**. Maintain reproducible benchmarks, explicit failure reporting, and strict security gates.

## 2. Test pyramid
| Layer | Goal | Examples | Runs |
|---|---|---|---|
| Unit | Deterministic logic | budgets, state transitions, policy, schemas, redaction | Every commit |
| Contract | Provider/tools agree on I/O | tool arguments, adapter mocked responses | Every PR |
| Integration | Components collaborate | SQLite transactions, scanner, patch application | Every PR |
| Security | Enforce trust boundaries | traversal, symlink escape, dangerous commands, prompt injection | Every PR; release gate |
| Sandbox | Real restricted execution | pytest fixture inside disposable Docker container | Linux CI / release |
| E2E offline | Mock LLM completes staged fix | deterministic fixture, trace, approval, clean workspace | Every PR |
| E2E live | Real provider attempts tasks | held-out benchmark with budget | Scheduled/manual, not required on every PR |
| Regression | Preserve prior fixed defects | minimized fixtures keyed to bug IDs | Every PR |

## 3. Directory layout
```text
tests/
  unit/
  contract/
  integration/
  security/
  e2e/
  fixtures/
benchmarks/
  README.md
  suites/v1/manifest.yaml
  fixtures/<case-id>/
  private_oracles/    # local/CI-protected; NOT exposed to agent
```
Use temporary directories and synthetic repositories; never point tests at user workspaces. Every test that can run code must use a constrained sandbox fixture.

Workspace-manager unit, integration, and security tests use synthetic temporary trees only. The
Linux CI job runs `tests/security/test_workspace_security.py` explicitly so source-symlink rejection
and the no-network/no-subprocess boundary execute on Ubuntu; the full suite also runs cleanup and
integrity tests. Native Windows and macOS workspace preparation is expected to fail closed until
secure no-follow, no-atime descriptor implementations are available.

Repository-intelligence parsing/value tests are portable and live in `tests/unit/`. Its integration
and filesystem-boundary tests use synthetic staged repositories and run only on Linux; CI invokes
`tests/integration/test_repository_intelligence.py` and
`tests/security/test_repository_intelligence.py` explicitly on Ubuntu so Linux security checks are
not silently treated as verified by Windows skips. Tests must assert that source fixtures stay
unchanged, malformed/binary inputs return safe results, and diagnostics disclose neither host
paths nor file contents.

The fixed read-only dispatcher has portable argument/allowlist tests plus Linux-only integration and
security tests under the corresponding directories. CI explicitly runs its integration/security
targets on Ubuntu. Those tests must prove real staged reads on `ALLOW`, no handler invocation on
denial/approval/cancellation, exact workspace ownership, path-scoped policy, bounded result bytes,
and no provider/network/subprocess use. Native Windows skips do not verify workspace execution.

Phase 4.4 patch-staging tests use synthetic repositories. Proposal-model tests are portable under
`tests/unit/`; filesystem replacement integration and security tests live under their matching
directories and are Linux-only. Ubuntu CI runs both patch-staging files explicitly so native
Windows skips cannot count as verification. Tests assert source-tree immutability, exact staged
hashes, policy denial, stale-hash rejection, symlink containment, bounded diff previews, and safe
relative-path output. No replacement content is executed.

Phase 4.5 runner contract/security tests use a deterministic fake backend and synthetic
manager-owned staging workspaces. Ubuntu CI runs these files explicitly so Linux-only workspace
tests cannot silently skip. They verify fixed command construction, policy denial, exact workspace
ownership, output/runtime bounds, cancellation and owned-container cleanup without requiring
Docker. Real Docker isolation remains a separate manually provisioned verification: use a
digest-pinned image already containing Python and pytest and a local rootless Linux daemon, then
verify no network, source/host/credential mounts, resource limits, timeout termination,
and cleanup. A fake backend is not evidence that Docker or kernel isolation works.

Phase 4.6 approval tests use synthetic repositories. Receipt hashing, expiry, replay, concurrency,
and terminal output contracts are unit-tested on all platforms. Approval preflight integration and
security tests run on Linux only and must be invoked explicitly by Ubuntu CI; Windows skips are not
verification. They cover changed source, symlink/hard-link substitutions, policy denial, partial
staging, complete preview requirements, and prove source files remain unchanged. No test enables
live source application; real mutation, crash recovery, and cross-process replay protection remain
unsupported and require a separate reviewed milestone.

### Phase 5.9 source identity, evidence, approval, and writer tests

Source identity tests use temporary Linux repositories and the real descriptor-relative snapshot
code to cover unchanged inputs, same-content inode replacement, parent/root replacement, traversal,
symlink/hard-link, unsafe mode/owner, extended metadata, special files, size limits, and mount
rejection. Verification-evidence contract tests use synthetic in-process fixtures and patched
`DockerCliBackend` methods; they make no Docker calls and are not rootless acceptance. They verify
that injected backends, missing runner execution records, stale candidates/revisions, incomplete
checks, foreign workspaces, image mismatch, and cleanup/source-integrity failures cannot issue the
projection. Approval tests cover versioned manifest binding and cancellation/terminal receipt
revocation. Report tests enforce distinct application, verification, mutation, integrity, and
durability states. Phase 5.9.1 writer tests use only disposable synthetic repositories and injected
filesystem operations. They cover descriptor-relative source and parent binding, safe metadata,
exclusive temporary creation, EINTR and short writes, cancellation, fsync/rename/readback/close
failures, rename reconciliation, identity-checked cleanup, and confinement to one source path.
Successful synthetic writer tests mutate only their temporary source fixture, never the RepoPilot
checkout or a user repository. These tests are not evidence of absolute crash durability or race
freedom against another process running as the same user. No provider, Docker, Git, SQLite, CLI
apply command, or approval issuance is exercised. SQLite schema and persisted records are
unchanged.

Phase 4.7 multi-step orchestration tests use scripted offline providers and manager-owned synthetic
workspaces. Unit tests cover correlated ordered feedback, invalid/duplicate proposals, denial and
approval termination, provider continuation capability, request/tool/deadline/time limits,
cancellation, bounded feedback/conversation/events, and absence of verification evidence. Linux
integration and security tests use the real read-only dispatcher to prove actual staged reads,
sensitive-file exclusion, workspace-identity binding, no source mutation, and no provider request
after a denied call. Ubuntu CI runs both files explicitly; Windows skips are not Linux verification.
No live API, shell, Git mutation, Docker, patch staging, or live application occurs in this workflow.

Phase 4.8's `tests/e2e/test_coding_task_demo.py` runs the offline demonstration on Linux over a
synthetic empty-input bug. It checks two mock decisions, a real bounded dispatcher read and correlated
untrusted feedback, deterministic fixture patch provenance, staging diff and hashes, source
integrity, and explicit separation of fixture checks from sandbox verification. Integration tests
cover provider/budget failures, stale patch hashes, cancellation cleanup, and unavailable Docker
runtime reporting. Security tests cover denied and invalid tool calls, no host command/network
execution, and model text's inability to change fixture patch bytes. Ubuntu CI invokes the E2E file
explicitly; native Windows skips do not count as Linux verification. Docker execution is opt-in and
its fake-backend tests do not verify real container isolation.

Phase 5.3 proposal tests cover strict schema validation, response-batch atomic rejection, bounded
provider output, proposal-only defaults, manager/run/workspace binding, baseline hash checks,
staging outcomes, and OpenAI stored-session tool-schema and one-turn termination. The offline
`tests/integration/test_patch_proposal_demo.py` and `scripts/demo_patch_proposal.py` use a synthetic
repository and deterministic mock response; the Linux run asserts that model-supplied bytes reach
`PatchStager`, staged and proposal hashes match, and the original source hash stays unchanged. No
paid API, Docker, source application, or independent coding-task verification is involved. Linux
workspace behavior must be verified under Ubuntu/WSL; native Windows skips do not count as Linux
security evidence. See [the protocol and limitations](docs/patch-proposals.md).

## 4. Test conventions
- Use **pytest** fixtures, parametrization, and named assertions.
- Test behavior, errors, and state invariants—not implementation-specific prompt wording.
- Control time, random seeds, UUID, provider responses, cost tables and temp paths in unit tests.
- No external model API or network access in regular CI.
- Failing security tests must never be xfailed to release; exceptions require documented ADR and controls.
- Coverage target: >=85% line coverage for core logic; >=95% line coverage of policy and path-validation modules. Coverage alone is not proof of security.
- Keep benchmark gold patches and hidden test outputs out of tool-visible workspace.

### Phase 5.8.1–5.8.5 run-history contracts, SQLite storage, recording, and read-only lookup

Unit and contract tests use synthetic `WorkflowReport` instances and injected in-memory repository
implementations. They verify explicit projection fields, report revalidation, stable reason/status
validation, null/unknown semantics, strict timestamp/path/metadata bounds, immutable records,
insert-once duplicate behavior, deterministic newest-first ordering, bounded listing, and safe
storage outcomes. Privacy tests prove task digests, diffs, grants, raw verifier data, credentials,
provider transcripts, and backend exception text are not accepted by the projection/result
contracts. Separate test-owned temporary databases cover initial Alembic migration, current-schema
reopen, insert/get/list, duplicate rejection across independent sessions, transaction rollback,
simulated disk-full failures, interrupted migration cleanup, future/unknown revisions, altered
schemas, malformed rows including non-Boolean integer values, corruption, read-only filesystem
snapshots, permissions changed before open, symlinks, unsafe ownership, unsupported filesystems,
bounded busy waits, locked readers, and concurrent independent writers. A focused injected `EROFS`
case exercises the write-failure classification; it does not mount or modify a real read-only
filesystem. Filesystem-policy tests that inject a filesystem type are distinguished from the Linux
mount-detection implementation; tests never initialize the default user database or contact
providers/Docker.
The installed-wheel check confirms migration resources are packaged and can initialize a temporary
database outside the source tree. CLI tests prove default preflight does not construct recording,
explicit opt-in inserts one row, storage failures preserve workflow status and use the persistence
exit code 4, JSON/Rich output keeps recording separate from workflow outcome, and interrupted or
invalid preflight does not start recording. Read-only history/show tests cover missing versus empty
storage, bounded newest-first listings and UUID lookup, malformed input before open, typed storage
failures, no migration calls, no sidecars or filesystem mutations, safe handling of malformed rows,
and forbidden provider/Docker/network access. Tests use synthetic records and temporary databases;
they never open the default user database. These tests do not simulate power loss or hostile
same-user races.

## 5. Acceptance testing for requirements
| Requirement | Representative check |
|---|---|
| Repo inspect read-only | compare file hashes and `git status` before/after |
| Allowed path scope | traversal, symlink, case-sensitivity, UNC/device paths where applicable |
| Bounded agent loop | fake model emits infinite tool calls; budget stops |
| Single-decision orchestration | mock text/tool-call responses cover validation, policy outcomes, limits, cancellation and no dispatch |
| Multi-step read-only orchestration | offline mock cycles preserve call IDs/order; dispatcher results are real, bounded, and denied results stop continuation |
| Runtime budget accounting | fake monotonic clocks and synthetic provider usage cover hard count/time limits, unknown usage, and bounded event drops |
| Patch staging | malformed/duplicate/oversized proposals, invalid hash, policy denial, and path escapes fail safely; replacements are atomic per file and the live/source repo remains unchanged |
| Repository workspace | bounded copy, secret/cache exclusion, immutable baseline, staged integrity, owned cleanup, no source mutation |
| Approval binding | changed patch hash invalidates approval |
| Sandbox tests | CPU/memory/PID timeout, no outbound network, no host secrets |
| Audit | every allow/deny/approval creates correlated event |
| Stop/cancel | process tree terminated and status saved |
| SQLite | transactions atomic, migrations up/down where supported, FK constraints |
| Provider adapter | errors, invalid tool args, rate limits, empty result and usage unavailable |
| CLI UX | `--json`, `NO_COLOR`, non-TTY denial of live writes |

## 6. Evaluation task schema
Example YAML **planned** format:
```yaml
suite: python-maintenance-v1
version: 1
cases:
  - id: parser-empty-input
    repo_fixture: benchmarks/fixtures/parser-empty-input
    base_revision: fixture-v1
    task: "Handle empty input without raising IndexError"
    allowed_paths: ["src/**", "tests/**"]
    timeout_seconds: 300
    scoring:
      type: pytest_hidden
      command: ["python", "-m", "pytest", "-q", "/oracle-tests"]
```
The evaluator mounts hidden oracle tests **after** the agent produces a patch and keeps them inaccessible to agent/model. Never run untrusted manifest-provided commands on the host; parse through strict allowlist and sandbox.

## 7. Benchmark design and baselines
- Begin with 10 curated open-source or synthetic Python maintenance cases; expand to at least 30 held-out cases before portfolio release.
- Include easy, medium and hard categories: single-function bug, cross-file bug, regression test writing, configuration fix, type errors, dependency-independent refactor.
- Hold out cases and maintain immutable manifest hashes; exclude test-only tricks and duplicate tasks.
- Compare **no-agent baseline**, an initial agent build, and later improvements under equal model/budget conditions.
- Run representative stochastic configurations >=3 times per case when budget permits; report per-case and aggregate rates with variance/intervals when sample allows.
- Keep human review of semantic correctness; avoid reporting tests alone as complete proof of correctness.

## 8. Required metrics
| Metric | Formula / meaning |
|---|---|
| Task success rate | independently passing cases / valid attempted cases |
| Verification rate | cases with required checks passing / attempted cases |
| Patch application rate | successfully applied reviewable patches / patches proposed |
| Regression rate | cases breaking previously passing independent tests / valid cases |
| Median completion time | median wall-clock duration across attempts |
| Median tokens | median provider-reported input + output tokens where available |
| Cost per successful task | total estimated provider spend / successful tasks |
| Tool error rate | failed/denied tool calls / all tool calls (report separately by reason) |
| User intervention rate | user approvals/corrections per run |
| Sandbox violations | policy breaches or escapes detected; desired zero |

Report evaluation population, missing usage data, provider/model version, concurrency, seeds, fixture digests, sandbox image digest, scorer version and any API failures. Avoid cherry-picking only successful runs.

## 9. CI pipeline (planned)
```text
Checkout → uv sync --frozen → Ruff lint/format → mypy →
unit + contract + integration tests → security tests →
Linux restricted-sandbox smoke test → coverage summary → build
```
Use Linux CI for Docker sandbox tests where supported; run lightweight unit/type checks on Windows as a separate matrix job. Avoid relying on privileged Docker-in-Docker on untrusted PRs. Keep live-model benchmarks manually triggered with protected credentials and cost cap.

### Local validation commands (after project setup)
```bash
uv sync --dev
uv run ruff check .
uv run ruff format --check .
uv run mypy src/repopilot
uv run pytest tests/unit tests/contract tests/integration tests/security -q
uv run pytest --cov=repopilot --cov-report=term-missing
uv run pytest tests/security -q
```

## 10. Release gates
A milestone is releasable only when:
1. Requirements acceptance cases for shipped features pass.
2. Critical/high security findings and sandbox escape failures are resolved or capability disabled.
3. Local working tree remains unchanged during dry-run and on refusal/cancellation.
4. Core CI gates pass; benchmark results include failures as well as successes.
5. Documentation, CLI help and sample traces match actual behavior.
6. All claims in README/resume reference measured results, methodology and date.

## 11. Evidence to publish in portfolio
- Architecture diagram and ADRs.
- Short recording: issue → inspect → patch → test → explanation → review.
- Results table with dataset size, success rate, failures, model and cost.
- Redacted example execution trace and sample patch.
- Reproduction instructions and honest limitations.

See [PRD.md](PRD.md), [SECURITY.md](SECURITY.md), and [DATABASE.md](DATABASE.md).

## Phase 5.2 stored-response tests

Phase 5.2 uses injected SDK clients in the normal suite. Linux integration tests run the
synthetic probe over the real workspace and dispatcher, including sensitive-path denial.
The manual paid probe requires a model snapshot, credentials and explicit consent as
described in the README. CI does not invoke it. Provider authentication, model availability
and server retention behavior require separate live verification.

## Phase 5.1 verification evidence

Portable tests mock Docker diagnostics, reject unsupported daemon/image state,
and preserve inspected command exit codes. Existing fake runner tests continue
to check policy, timeouts and cleanup on Linux. They are not real isolation proof.
The manual [smoke harness](docs/docker-verification.md) checks six synthetic cases
with a pre-provisioned rootless daemon and reviewed image; ordinary PR CI does
not invoke it. The harness defaults to the trusted `default` Docker context and
supports explicit operator selection of `rootless`; it rejects other context
names and remote or environment-overridden endpoints. Real Docker is NOT_RUN on the Windows development host. Native
Windows skips never count as Linux boundary verification.

## Phase 5.4 repair workflow

`tests/integration/test_repair_loop_demo.py` uses a deterministic mock provider
and fake backend over a disposable synthetic repository. It observes an initial
test failure, a repair with the staged candidate's current hash, and simulated
passing checks. The result must remain `staged_not_verified`; this is offline
workflow coverage, not Docker or task-correctness evidence. Revision CAS and
security boundaries have separate Linux tests in
`tests/security/test_patch_staging_revision.py`, while typed evidence rules are
covered in `tests/unit/test_repair_loop.py`. The revision security tests coordinate
a competing workspace write while a revision is paused between replacement and
post-write verification, and repeatedly contend two compare-and-swap revisions.
They require one accepted digest, a stale-hash failure, intact source bytes, and no
cross-process safety claim.

The real probe is opt-in: set `REPOPILOT_REPAIR_IMAGE` to a reviewed local
`repository@sha256:<digest>` and optionally `REPOPILOT_DOCKER_CONTEXT=rootless`,
then run `uv run pytest tests/integration/test_repair_loop_docker_probe.py -q`.
Without an image it is skipped; when readiness is absent it reports the test as
skipped with a safe `NOT_RUN` reason. A passing real probe requires both fixed
checks to have complete Docker evidence. Routine checks make no model API calls
and do not pull an image.

## Phase 5.5 evaluation framework

`tests/unit/test_evaluation_manifest.py` validates strict manifests, artifact
digests, path boundaries, and the ten-case suite. Metric/report tests assert
explicit denominators, null empty populations, and safe serialization.
`tests/unit/test_evaluation_runner.py` covers static validation, explicit
`live_model_not_run`, non-scoring fake-backend simulation, and the distinction
between complete test failures and incomplete infrastructure evidence.
`tests/security/test_evaluation_boundaries.py` covers manager-captured
candidate integrity and rejects forged snapshots before sandbox setup.

The Linux integration/security suites use synthetic workspaces and fixed
commands; no actual Docker daemon, network, paid provider request, or source
repository patch application runs in ordinary tests. A manually provisioned,
digest-pinned local image can be used with
`uv run python scripts/run_evaluation.py --mode real_docker_synthetic`; this
probe is separate from routine suites and must never pull an image. Evaluator
private oracles are supplied from outside the checkout and copied only into
disposable oracle-scoring workspaces. Reports must not retain test output or hidden
assertion details.

## Phase 5.6 live evaluation

`tests/unit/test_live_evaluation_authorization.py` covers exact-run consent,
case/image/model/suite binding, disclosure scopes, expiry, strict limits,
pricing freshness, and worst-case estimated spend. The injected OpenAI contract
tests assert `store=false`, no response-ID continuation, full correlated
conversation replay, workspace/run binding, replay rejection, token bounds,
and missing-usage fail-closed behavior. `EvaluationRunner` without matching
authorization and `--execute-live` remains `NOT_RUN` and does not construct a
provider. These injected tests do not establish live API success. Routine CI
never contacts OpenAI; a real provider acceptance run requires separate human
authorization.


Live provider contract tests use injected SDK responses to cover completed plain-text responses,
incomplete output and usage, invalid calls, and transport failures. They verify a single request
per ambiguous result and ensure absent usage remains unknown.

Gemini contract and security tests use injected `google-genai` response objects. They cover manual
tool declarations, disabled SDK function execution/retries, signed read continuation, tool-phase
scoping, thought-token accounting, unknown-usage fail-closed behavior, exact `model_version`
identity and mismatch rejection, explicit `GEMINI_API_KEY` selection, and rejection of unauthorized
paths. Pricing tests cover zero-cost free-tier inputs without assuming quota availability.
`scripts/demo_gemini_offline.py` is a deterministic no-network provider demonstration. None of
these tests establishes live Gemini API success.
Injected Gemini tests additionally verify that the exact authorized path appears in the system
instruction and both function schemas; the canonical in-scope read passes through the real
dispatcher, while capability denial, out-of-scope paths, unknown/disallowed functions, malformed
arguments, and invalid continuations retain distinct safe failure codes and reported usage.
Continuation tests also assert original signed content ordering and provider function-call ID pairing.
They cover signatures attached to any part, block a read when the full turn has no signature, and
classify provider rejection of an opaque signature without logging its contents.
Second-request failures retain safe request-stage metadata and earlier known usage subtotals while
leaving cumulative totals unknown when that request has no trustworthy usage report.
`tests/contract/test_gemini_http_continuation.py` sends synthetic requests through the installed
SDK and a local `httpx.MockTransport`; it asserts the complete serialized second-request body,
including the signed model turn, paired function response, authorized declarations, and absence of
automatic retries. Synthetic HTTP 400 responses cover redacted reason-code mapping and the generic
fallback. The transport cannot reach the network and its payload contains no real source or
provider credential.
The opt-in `tests/integration/test_gemini_rootless_acceptance.py` requires an operator-supplied
external private-oracle root and external candidate file, plus the approved local image and rootless
Docker daemon. The candidate file is not stored in the repository; its content is used only as a
test-owned staged patch and never sent to a provider. This acceptance is separate from CI and makes
no live-model success claim.

Live-run deadline tests use an injected monotonic clock to exhaust the same absolute allowance
during oracle preflight, between baseline/reference checks, before provider construction, during
provider request budgeting, before and after final oracle scoring, during estimated-cost/result
assembly, and immediately before final live completion. They assert that expiry normalizes all
success fields before metrics aggregation and that inconsistent live records cannot contribute to
the success numerator. Authorization claim tests include independent
process contention and injected claim-file/directory `fsync` failures. They assert that uncertain
claims remain on disk and that no provider workflow is entered when durable claim completion fails.
These tests do not simulate power loss or destructive filesystem crash recovery; the production
guarantee relies on the selected local filesystem honoring exclusive creation and `fsync`.

Phase 5.7.3 consent tests use synthetic repositories and injected clocks/input. They cover immutable
grant contents, exact run/repository/workspace/task/model/path/source-digest/category/budget binding,
source changes both during consent and before consumption, expiry, invalidation, one-use concurrency,
default-no/empty/timeout/interruption/non-TTY decisions,
stdout-only JSON reports, and workspace cleanup after denial or interruption. Provider SDK and Docker
constructors plus external socket connections are forbidden in these tests, including when an API
key is present. Passing consent still returns `execution_unavailable`; it is not evidence of a model
request or generated patch. No test writes authorization state to disk or invokes a provider.


The live-session contract also asserts that proposal and repair requests receive only the approved
tool schemas and that each request's output cap is the remaining run-wide allowance. Injected
reasoning-token usage is counted through the Responses output-token total.

Phase 5.7.4 injected proposal tests use only deterministic mock providers and synthetic repositories.
They assert that the provider factory is entered only after grant consumption; exact model, run,
workspace and selected-source bindings are retained; only the trusted read/proposal declarations are
available; out-of-scope, malformed, stale, duplicate, wrong-model and provider-error cases do not
stage a candidate; incomplete usage stops before tool dispatch; and source bytes plus temporary
workspace cleanup remain intact. A successful staging report must remain unverified with unknown
cost. These tests do not instantiate production SDK clients, contact providers, invoke Docker, or
establish model quality. The public CLI remains blocked after consent.

Phase 5.7.5A verification tests inject readiness and backend dependencies for routine execution.
They check the exact rootless fixed-command sequence, approved-image binding, baseline test-target
membership, per-operation remaining-deadline bounds, no second check after expiry, and source/workspace
integrity. Fake successful backend results must remain `incomplete`; only the concrete Docker backend
with complete evidence can produce `verified=true`. Failure, cancellation, timeout, cleanup failure,
output truncation, and final-decision deadline expiry remain unverified. Reports are checked for raw
container output and host-path leakage. An opt-in Linux acceptance test uses only a synthetic
repository, a mock provider, and an already-present approved image; it never pulls images or contacts
a provider. Set `REPOPILOT_RUN_INJECTED_ROOTLESS_ACCEPTANCE=1` to opt in. If rootless readiness or the
approved image is unavailable, it skips with a safe reason. This check is separate from held-out
benchmark acceptance and does not establish task correctness. Requested verification cannot finish
with top-level `staged` unless complete real-container evidence passes. Check failure is reported as
`verification_failed`, unavailable verification as `blocked`, and incomplete evidence as a non-success
staging outcome. A local readiness cap reports `readiness_timeout`; if the original run deadline has
expired when the timeout is classified, the result is `wall_time_deadline_exceeded`.

Phase 5.7.5B repair tests bind separate feedback consent to the exact run, model, workspace,
selected source and `safe-verification-v1` contract. Deterministic tests assert the exact bounded
provider-visible projection and verify that injection-shaped stdout/stderr, tracebacks and absolute
paths are excluded. They cover stale revisions, missing usage, request/repair ceilings, incomplete
evidence, cancellation, deadline expiry, cleanup, and source integrity. The opt-in rootless
acceptance also exercises failed verification followed by two bounded repairs and a fresh final
verification using only the pinned, already-present image and injected deterministic provider; it
does not contact model APIs or use private benchmark data. The CLI remains blocked from provider
execution.

Phase 5.7.6 report and cancellation regressions exercise the result mapper and actual CLI exit
mapping. They reject verification records whose candidate digest differs from the final staged
revision, normalize incomplete real-container evidence to unverified, and check that budget,
verification, staging, provider, blocked, and cancelled outcomes map to non-success exit codes
(Ctrl-C is 130). JSON is asserted to be one bounded ANSI-free object; Rich is checked with a narrow
no-color console. A `KeyboardInterrupt` injected before grant consumption must invalidate the unused
run grant and leave the source unchanged. These checks supplement the provider, sandbox, repair,
cleanup, and source-integrity cancellation tests above; synchronous filesystem operations and cleanup
remain cooperative rather than hard real-time interruptible.

### Phase 5.9.2 verified application tests

The application-only workflow tests use synthetic temporary source repositories and a test-injected
verification backend. They cover trusted-evidence binding, rootless context and approved image checks,
manifest-v2 consent, cancellation/deadline/replay handling, source and candidate revalidation, writer
readback/durability outcomes, redaction, and absence of CLI/tool/provider/history reachability. The
injected verification fixture is not a real Docker run and does not establish rootless Docker
acceptance or live-model repair success. No test writes a real user's repository, contacts a provider,
or invokes Docker as part of the new application service. Production CLI source application remains
unavailable. Existing rootless acceptance is a separate opt-in verification activity.

Phase 5.9.3 adds deterministic fault injection for rename exceptions before and after their side effect,
readback exceptions, descriptor-close failures, receipt issue/consume/revoke errors, cancellation during
preview and consent, and concurrent duplicate operation IDs. Assertions distinguish an attempted
replacement from an observed one and require unknown outcomes when pinned readback cannot establish
the final file. These tests use disposable repositories and do not establish crash, power-loss, or
cross-process filesystem guarantees.
