# RepoPilot — System Architecture and Technology Stack

> Status: Proposed v1.0 · 2026-11-13 · Reference deployment: local CLI + isolated Docker runner

## 1. Architectural principles
1. **Local-first:** no hosted application or authentication server in v1.
2. **Policy before execution:** the model proposes actions; trusted application code authorizes them.
3. **Separation of responsibilities:** CLI, agent, context, providers, tools, storage, and evaluation are independently testable.
4. **Verification over generation:** report the evidence for each patch, not just code output.
5. **Replayability:** preserve versioned config, model name, tool sequence and artifacts with secrets stripped.
6. **Small core:** build the orchestration loop without a heavyweight agent framework; adopt libraries for plumbing.

## 2. Full technology stack
| Area | Choice | Why | Stage |
|---|---|---|---|
| Runtime | Python >=3.12 | Strong typing ecosystem and developer familiarity | M0 |
| Project/package | `uv`, `pyproject.toml`, `uv.lock` | Fast reproducible installs | M0 |
| CLI / display | Typer, Rich | Typed CLI and readable terminal UX | M0 |
| Contracts | Pydantic v2 | Tool input and config validation | M1 |
| Environment config | pydantic-settings | Validate settings from env/config | M1 |
| Provider interface | Custom `ModelProvider` protocol | Avoid vendor coupling | M2 |
| HTTP client | httpx (only if adapter needs it) | Timeouts/retries and structured networking | M2 |
| Text search | `rg` binary + stdlib fallback | Efficient file/text discovery | M1 |
| Python code index | `ast` | Simple robust Python symbol extraction | M1 |
| General parsing | `tree-sitter`, `tree-sitter-python` | Extensible language symbol context | M4 optional |
| Git | Git CLI via safe argv | Predictable status/diff/patch operations | M1 |
| Isolation | Docker Engine, restricted container | Run untrusted code away from host | M3 |
| Persistence | SQLite, SQLAlchemy 2, Alembic | Local structured history and migrations | M2 |
| Tracing | OpenTelemetry API/SDK | Correlated tool and model spans | M4 |
| Logging | stdlib `logging` with JSON formatter | Machine-readable logs and redaction | M1 |
| Tests | pytest, pytest-cov | Unit/integration/security tests | M0 |
| Lint/format | Ruff | Consistent fast checks | M0 |
| Static types | mypy | Boundary correctness | M0 |
| Git hooks | pre-commit | Local automated checks | M0 |
| CI | GitHub Actions | Test matrix, lint, reports | M0 |

**Dependency rule:** target compatible, tested releases and lock exact resolved versions; do not assert unverified package versions in docs. `tree-sitter` becomes an optional dependency until needed.

## 3. Component diagram
```mermaid
flowchart TD
  U[User] --> CLI[Typer CLI / Rich Renderer]
  CLI --> APP[Application Service]
  CLI --> HISTORY[Read-only History Service]
  HISTORY --> DATA[(SQLite Repository)]
  APP --> RUN[Agent Orchestrator]
  RUN --> CTX[Repository Context Service]
  RUN --> LLM[ModelProvider Adapter]
  RUN --> POLICY[Policy / Approval Gate]
  POLICY --> TOOLS[Typed Tool Registry]
  TOOLS --> FS[Staged File + Git Tools]
  TOOLS --> SB[Restricted Docker Runner]
  APP -. explicit opt-in finalized-run recording .-> DATA
  RUN --> OBS[Structured Logs / Tracing]
  APP --> EVAL[Evaluation Service]
  EVAL --> RUN
  EVAL -. future explicit finalized-run recording .-> DATA
```

## 4. Logical modules and responsibilities
- `cli`: argument parsing, interactive confirmations, user display; no direct filesystem mutation.
- `application`: use-case orchestration; creates run config, owns approval UX contract.
- `agent`: state machine, step budgets, and policy-gated orchestration; never bypasses policy. The
  existing `AgentOrchestrator` supports one model decision per run, validates and authorizes
  proposals, and records outcomes without dispatching tools. The opt-in
  `MultiStepAgentOrchestrator` supports bounded feedback cycles only through the fixed read-only
  dispatcher; it does not stage patches or claim verification.
- `providers`: model I/O normalization and provider error classification; bounded retries belong
  to the agent runtime. OpenAI and Gemini adapters translate typed text/function-call contracts.
  Their live evaluation sessions enforce run-bound tool scope and give the orchestrator a
  single-use continuation handle; Gemini retains its opaque thought-signature-bearing turn only in
  memory while continuing a read.
- `context`: `RepositoryIntelligence` performs read-only bounded discovery, UTF-8 excerpts,
  literal search, Python AST indexing, and deterministic context selection over a manager-issued
  staged-workspace read capability. It does not call providers or grant tool execution.
- `tools`: explicit typed definitions, ordered registry, argument validation, and a separately
  callable allowlisted dispatcher for four read-only repository operations. Registry validation
  does not execute handlers or grant access; the dispatcher obtains a fresh policy decision and
  revalidates workspace/resource scope before execution. Only the opt-in multi-step orchestrator
  calls it; the single-decision orchestrator and CLI remain disconnected from tool execution.
- `security`: deterministic capability decisions, scoped path checks, exact-action approval request
  contracts, redaction, and sandbox restrictions. Policy results are decisions, not executable
  tokens; the future execution layer must revalidate paths and enforce the result.
- `sandbox`: copy-based repository workspace preparation, integrity checks, manager-owned bounded
  baseline snapshots, and descriptor-relative staged text replacement. Patch proposals are validated
  and freshly authorized before writes; individual replacements use same-directory atomic rename,
  while multi-file proposals are preflighted together but are not transactionally atomic. No source
  repository files are changed and no code is executed. Container lifecycle remains future work.
- `persistence`: immutable finalized-run projections and bounded repository outcomes, plus the
  Phase 5.8.2 Linux SQLite backend and packaged Alembic migration. Phase 5.8.3/5.8.4 provide
  explicit recording and read-only report lookup; broad agent-trace persistence remains future work.
- `evaluation`: strict benchmark manifests, task-visible projections,
  manager-captured candidate snapshots, separate private-oracle scoring,
  bounded evaluation modes, reproducibility metadata, and denominator-aware
  aggregations. Private oracle content is not returned in task views or reports.
- `observability`: audit events, logging, trace spans, usage accounting.
- `ui`: Rich console design tokens and components shared by CLI views.

## 5. Repository layout (target)
```text
repopilot/
├── AGENTS.md
├── PRD.md
├── ARCHITECTURE.md
├── DATABASE.md
├── DESIGN-SYSTEM.md
├── SECURITY.md
├── CODE-STYLE.md
├── TESTING.md
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
├── .github/workflows/ci.yml
├── src/repopilot/
│   ├── __init__.py
│   ├── cli/{__init__.py,main.py,commands/}
│   ├── application/{__init__.py,services.py,patch_staging.py}
│   ├── agent/{__init__.py,loop.py,state.py,budget.py}
│   ├── providers/{__init__.py,base.py,mock.py,adapters/}
│   ├── context/{__init__.py,intelligence.py,discovery.py,reader.py,search.py,symbols.py,models.py}
│   ├── tools/{__init__.py,registry.py,read.py,patch.py,git.py,test.py}
│   ├── security/{__init__.py,policy.py,paths.py,redaction.py}
│   ├── sandbox/{__init__.py,execution.py,docker_backend.py,workspace.py,read_access.py,write_access.py,patches.py}
│   ├── persistence/{__init__.py,models.py,db.py,repositories/}
│   ├── evaluation/{__init__.py,runner.py,scoring.py,schemas.py}
│   ├── observability/{__init__.py,tracing.py,logging.py}
│   └── ui/{__init__.py,theme.py,renderers.py}
├── migrations/
├── tests/{unit,integration,security,e2e,fixtures}/
├── benchmarks/{README.md,suites/,fixtures/}
├── docs/{adr/,examples/}
└── scripts/
```
Folder names are intentional target architecture; files will be created incrementally, not left as empty placeholders.

## 6. Lifecycle / state machine
```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> INSPECTING
    CREATED --> CANCELLED: cancelled before work
    INSPECTING --> PLANNING
    INSPECTING --> FAILED: unrecoverable
    INSPECTING --> CANCELLED: user cancels
    PLANNING --> EXECUTING
    PLANNING --> AWAITING_APPROVAL: exact action needs approval
    PLANNING --> PARTIAL: response or authorized proposal awaits later work
    PLANNING --> BLOCKED: invalid or denied proposal
    PLANNING --> FAILED: unrecoverable
    PLANNING --> CANCELLED: user cancels
    EXECUTING --> VERIFYING
    EXECUTING --> PLANNING: read-only observations recorded
    EXECUTING --> BLOCKED: read-only call denied or failed closed
    EXECUTING --> AWAITING_APPROVAL: policy requires approval
    EXECUTING --> PARTIAL: runtime limit reached
    EXECUTING --> FAILED: unrecoverable
    EXECUTING --> CANCELLED: user cancels
    VERIFYING --> EXECUTING: retry within budget
    VERIFYING --> AWAITING_APPROVAL: candidate patch ready
    VERIFYING --> PARTIAL: budget exhausted
    VERIFYING --> FAILED: unrecoverable
    VERIFYING --> CANCELLED: user cancels
    AWAITING_APPROVAL --> COMPLETED: approved and applied
    AWAITING_APPROVAL --> BLOCKED: rejected
    AWAITING_APPROVAL --> FAILED: unrecoverable
    AWAITING_APPROVAL --> CANCELLED: user cancels
    COMPLETED --> [*]
    FAILED --> [*]
    BLOCKED --> [*]
    CANCELLED --> [*]
    PARTIAL --> [*]
```
The result has a distinct `verified` boolean; `COMPLETED` alone is not proof of correctness.
Cancellation is allowed from `CREATED` and every active phase so a requested stop does not
require inventing progress. Unrecoverable processing failures may end any processing or
approval phase; failure to create a run does not produce a run record. These additions preserve
the terminal-state rule and leave verification retries subject to the execution budget.

The existing `AgentOrchestrator` makes at most one provider request. Text responses terminate as
`PARTIAL`; invalid or denied tool proposals terminate as `BLOCKED`; approval-required proposals
remain `AWAITING_APPROVAL`; and policy-allowed proposals terminate as `PARTIAL` because they
still await a future execution layer. An `ALLOW` is not execution, and this cycle creates neither
tool results nor verification evidence. The single-decision OpenAI adapter rejects reasoning items.

Phase 4.7 adds a separate, explicitly invoked `MultiStepAgentOrchestrator`. It starts from a trusted
task, a caller-selected model, and a `ReadOnlyToolDispatcher` already bound to an active staging
workspace and matching run ID. It validates a complete response batch through the exact four-tool
registry before dispatch, then records only the dispatcher's correlated, bounded actual results.
Successful result messages retain call IDs and order and are explicitly marked as untrusted
repository data. Denial, approval requirement, malformed proposals, workspace failures, or
dispatcher errors stop the run; no failed or skipped call is described as executed. The additional
`EXECUTING → PLANNING` lifecycle edge represents another decision after successful read-only
observations. The existing single-decision API is unchanged.

The offline mock supports replay of local history. The opt-in OpenAI stored session passes
an opaque one-use Python object from proposal to follow-up. Only the issuing session maps
it to a real response ID and the ordered outstanding call IDs. The adapter sends
`previous_response_id` and new `function_call_output` items. The provider retains reasoning
items in the chain. The adapter never renders or persists reasoning text. Session exit,
cancellation and ambiguous failures invalidate local continuation. Resumption after restart
is unsupported. The ordinary OpenAI adapter retains its single-decision behavior.

Phase 5.6 adds a separate live-evaluation session. It sends a bounded full
correlated conversation with Responses storage explicitly disabled, uses a
one-use local continuation token, and binds every request to one run, model,
workspace, and approved source file. The initial proposal is terminal; a
repair is a fresh, separately scoped proposal request. OpenAI and Gemini both
use this session contract. Gemini retains the original signed function-call
turn only in session memory to satisfy tool continuation and reconstructs the
correlated conversation for its follow-up. The initial Gemini declarations are
only `repo_read_text` and `propose_patch`; repair exposes only `propose_patch`.
`EvaluationRunner`
validates authorization and current pricing before creating this session,
then reuses the existing staging, verification, and independent scoring
services. Live rows use report schema version 3 and separate task metrics from
no-agent and scripted rows. Default CLI behavior remains provider-free.
Every request, call proposal, run duration, feedback message, total conversation, and in-memory
event stream has a finite trusted ceiling. Runs end as `PARTIAL` for a text answer or a limit,
`BLOCKED` for an invalid/denied call, `AWAITING_APPROVAL` if the dispatcher reports that status,
or `FAILED` for provider/dispatcher failures. Read-only work
does not stage or apply changes, run Docker or shell commands, create independent verification
evidence, or mark a run complete.

Phase 4.8 adds `application.coding_task_demo` as a deterministic composition example, not a new
agent capability. It builds a synthetic repository inside a fresh temporary directory, runs the
existing multi-step orchestrator with two scripted mock responses and the real read-only dispatcher,
then selects a fixed fixture patch only after the expected read result and correlated feedback are
observed. It stages that correction through `PatchStager` under a separate modification capability,
checks the staged diff and source integrity, and reports static/fixture checks separately from
independent verification. Docker tests remain opt-in and require an operator-supplied digest-pinned
image and working rootless Docker environment; the default path does not invoke Docker. No changes
are applied to a live repository.

## 7. Execution sequence
```mermaid
sequenceDiagram
  actor User
  participant CLI
  participant Agent
  participant Model
  participant Policy
  participant Tool
  participant DB
  User->>CLI: repopilot run --repo ... --task ...
  CLI->>Agent: create(run_config)
  Agent->>DB: record run + baseline hash
  loop until done / budget / cancel
    Agent->>Model: bounded context + allowed tool schemas
    Model-->>Agent: proposal/tool call
    Agent->>Policy: validate tool, args, paths, budget
    alt allowed
      Policy->>Tool: execute in staging/sandbox
      Tool-->>Agent: redacted, bounded observation
    else approval needed
      Policy-->>CLI: request explicit approval
      CLI-->>Agent: allow/deny
    else denied
      Policy-->>Agent: structured denial
    end
    Agent->>DB: persist step, event, usage
  end
  Agent-->>CLI: diff, test evidence, status, costs
  CLI-->>User: review/apply or discard
```

## 8. Trust boundaries and workspace design
- **Host process:** CLI, DB, model API connections and policy. It must never execute model-generated shell commands directly on host.
- **Source repo:** considered untrusted, even when supplied by user; inspected read-only.
- **Staging:** a disposable copy/worktree; mutations occur here first.
- **Sandbox container:** executes bounded commands on staging, never receives provider credentials, SSH agent, host home mount, DB, or Docker socket.
- **Model provider:** external data recipient if cloud-hosted; send only relevant snippets and redact secrets where feasible.
- **Approvals:** from terminal user only; text inside repo cannot authorize actions.

The initial workspace manager (Phase 4, Step 4.1) makes a bounded copy into a random, private
temporary directory outside the selected source tree. It copies regular eligible files only,
excludes sensitive paths and generated directories, rejects symlinks and special files, and records
a sorted SHA-256 baseline without absolute paths or contents. Integrity reports compare the staged
tree with that baseline; they are not software correctness evidence. Linux descriptor-relative
operations with `O_NOFOLLOW` and `O_NOATIME` are required, so native Windows and macOS preparation
fail closed; use Linux or WSL2. No files are applied back to the source repository, and no code is
executed.

Phase 4.2 adds a manager-validated read capability over the active staged copy. Discovery is capped
at 20,000 entries, 2,000 returned files, and depth 20 by default. Reads are capped at 1 MB per file,
64 KB returned, and 400 lines. Literal search is capped at 500 files, 4 MB, and 500 matches.
Python indexing is capped at 500 files, 8 MB, and 50,000 AST nodes; selected context is capped at
64 KB. These are service defaults and can be lowered by callers. Every operation uses relative
paths and descriptor-relative no-follow reads; cleaned, forged, and foreign handles fail closed.
Staged content remains untrusted input. Sensitive-name exclusions and the workspace's embedded
secret-pattern scan are best-effort, not a guarantee that no secret reaches a future model. The AST
index is syntactic only and does not resolve imports, evaluate decorators/annotations, or execute
code. Descriptor checks reduce races but do not claim protection against every concurrent same-user
filesystem mutation. The four read-only schemas may be proposed to a provider, but
`AgentOrchestrator` does not dispatch them; the authorization boundary for directory-wide listing is
the fixed staged root; search and symbol indexing take explicit, per-file scopes. The dispatcher
caps outputs at 16 KB by default and does not send results to a provider. Limits are
defaults controlled by trusted application configuration; configured values must remain finite and
bounded. This read-only dispatch does not verify software correctness or transition an agent run to
completion.

Phase 4.4's proposal and result types live in `sandbox/patches.py`; its low-level manager-bound
writer lives in `sandbox/write_access.py`. `application/patch_staging.py` coordinates policy
authorization, preflight, staging, and diff previews without exposing a model-callable write tool.
It accepts complete UTF-8 replacements for existing baseline files only. Policy validation uses a
private schema inaccessible to providers; it does not connect to the agent loop or dispatcher.
Bounded unified diffs are previews against manager-retained baseline bytes, not evidence of applying
changes to a live repository.

Phase 5.3 adds `tools/proposals.py` and `application/patch_proposals.py`. The optional
`propose_patch` schema accepts exactly one complete replacement for an existing eligible file and
is separate from the four read-only dispatcher tools. The multi-step agent validates the complete
response batch and returns a typed `PatchProposal`; it never dispatches the proposal. The
application workflow binds the dispatcher and stager to the same run, manager, handle, and
workspace, checks the manager-retained baseline hash, and asks `PatchStager` to validate it.
Results default to proposal-only. Trusted configuration may explicitly enable one call to the
existing stager, which reauthorizes and preflights before writing to the owned staging copy. Phase
5.3 limits model proposals to one file, so multi-file partial staging is not supported by this
model boundary; existing `PatchStager` semantics remain best-effort for its general API. A staged
result and untrusted bounded diff are not test or correctness evidence. No model-callable staging
tool, source writer, Docker execution, or repair loop is added. See
[the proposal protocol](docs/patch-proposals.md).

Phase 4.6 adds security/approval.py for canonical, exact-action manifests and an instance-local
one-time receipt ledger. application/patch_approval.py validates the manager-owned staged patch,
rechecks source hashes using Linux descriptor-relative no-follow reads, reevaluates the live-write
policy, and requests confirmation through a trusted terminal adapter in ui/approval.py. Receipts
are retained by the application coordinator, are process-local, and are consumed once. Callers
receive the reviewed manifest and outcome, not the receipt. A digest binds manifest data but is not
evidence of consent.
The application service intentionally has no production source-application workflow: applying a
patch consumes the receipt and returns `live_application_disabled`. No CLI, agent, or dispatcher
path can apply a live patch.

Phase 5.9.0 adds a source identity snapshot captured against the manager-owned workspace baseline.
It binds the trusted root, in-root directory chain, exact existing `src/*.py` file identity,
relevant owner/mode metadata, content digest, and workspace identity; it exists only in memory.
Baseline JSON and SQLite do not store those identities. A canonical verification projection is
issued only for the concrete trusted Docker backend after both fixed checks complete for the final
candidate, with exact command paths, candidate/workspace hashes, pinned image, cleanup, and
source-integrity results. A version-two reviewed manifest binds the snapshot digest, candidate
revision, and verification-evidence digest. The approval ledger can revoke unused receipts on
cancellation or terminal close, but remains process-local. `SourceApplicationReport` keeps
approval, verification, mutation, integrity, and durability states separate. Phase 5.9.1 adds an
application-internal `SourceFileWriter` foundation, separate from `PatchApprovalService`: it accepts
only a sealed trusted intent, and performs descriptor-relative, single-file replacement with a
private temporary, revalidation, rename reconciliation, fsync, readback, and bounded physical
outcome reporting. It does not construct intents in production or combine a write with consent and
fresh verification evidence. It is not wired into the CLI, agent, dispatcher, provider, Docker,
Git, or SQLite; production source application remains disabled. Linux descriptor checks reduce
path substitution risk but do not remove all same-user races, make rename compare-and-swap, or
establish absolute crash durability. Uncertain post-rename outcomes are retained and never
automatically rolled back.

Phase 5.9.3 makes the application report an explicit state projection rather than an inferred success
flag. It records writer invocation, replacement attempt and observation separately from mutation,
content integrity, durability, and cleanup. Unknown syscall effects stay unknown unless subsequent
trusted observations resolve them. The application facade converts unexpected boundary exceptions to
bounded reason codes and revokes unused approval where possible. Approval lifecycle reservation and
revocation are process-local; terminal closure prevents further use through that service instance.

Phase 4.5 adds `sandbox/execution.py` and `sandbox/docker_backend.py` for policy-gated execution of
only the fixed Python syntax and pytest command families. `SandboxRunner` requires the exact active
manager-owned staging handle and `SANDBOXED_TEST_EXECUTION` authorization, checks staging integrity
before container creation and again before start, and returns a bounded structured result. The
Docker CLI backend accepts only a digest-pinned configured image, the trusted operator-selected
`default` or `rootless` context after confirming its local same-user Unix socket, same-user
rootless daemon, recursively read-only staging with `rprivate` propagation, no network, a read-only
root filesystem,
dropped capabilities, no-new-privileges, bounded tmpfs/resources, and fixed arguments. It never pulls images, mounts the
source tree, exposes credentials or the Docker socket to the container, or executes arbitrary
model-provided commands. The image must already contain Python and, for pytest, its dependencies.
Container path binding is pathname-based; manager revalidation reduces but cannot eliminate a
same-user replacement race between the final check and Docker Engine resolving the bind mount.
This runner is not exposed through the agent loop or CLI.

Detailed threat model: [SECURITY.md](SECURITY.md).

## 9. Core contracts
```python
from typing import Protocol
from repopilot.providers.base import ModelRequest, ModelResponse

class ModelProvider(Protocol):
    async def next_action(self, request: ModelRequest) -> ModelResponse: ...
```
`ModelResponse` is a tagged union of non-empty text and one-or-more proposed tool calls; a text
response represents zero calls. Provider-neutral contracts carry model identity, finish reason,
and optional usage. Provider failures expose stable retry classification. The mock adapter is
offline, deterministic, and rejects overlapping calls on one instance. A concrete adapter must
honor the request timeout and validate SDK output before constructing these values. A well-formed
tool call remains untrusted and requires a separate policy decision; the provider interface does
not authorize execution.

## 10. Budget and failure handling
`BudgetConfig` defaults to 30 model requests, 3 repair attempts, a 15-minute run, and 8 tool-call
proposals per response. The current orchestrator applies a stricter one-request ceiling. Its
monotonic deadline bounds the provider timeout and prevents a request from starting after expiry.
Proposal and repair counters are measured even when they cross their configured ceiling.

Provider token counts are accounted only after a response, when reported. Optional reported-token
ceilings stop processing that response if the known cumulative count is over the limit; they cannot
prevent one request from exceeding the ceiling. Missing or partial usage remains unknown for the
affected totals. No tokenizer estimate, provider price, or cost is fabricated. Hard pre-request
token/cost enforcement requires a future trusted estimate and provider-side limit. Command runtime
and output caps apply only when sandbox execution is implemented.

Orchestration events remain in memory, contain metadata only, and are bounded by event-count and
encoded-byte limits. A result reports how many events were dropped. The loop does not persist event
traces or send external telemetry. The separate `run --record` application service may persist the
final allowlist projection when explicitly requested.

## 11. Data flow and privacy (target architecture)
- Input: user task + selected repository paths → filtered snippets → external model (unless locally hosted).
- Model output: typed proposal → policy validation → staged files or sandbox tool.
- Output: report + diff + redacted traces. The CLI can persist a minimized finalized-run projection
  only when `run --record` is explicitly requested.
- The current DB stores only that allowlist projection, not task/source content or the full workspace
  snapshot. Broader run history, traces, and artifact persistence remain future work.
- Logs omit raw file contents by default.

## 12. Architecture decisions
| ADR | Decision | Reason | Revisit when |
|---|---|---|---|
| ADR-001 | Single agent before multi-agent | Easier testability and attribution | Measured baseline shows benefit |
| ADR-002 | CLI first | Focus on agent runtime | Core milestones M1-M4 achieved |
| ADR-003 | SQLite first | Local single-user performance | Remote concurrent use required |
| ADR-004 | Sandbox all generated command execution | Host safety | Never relax without review |
| ADR-005 | Provider abstraction | Model portability and offline tests | Adapter complexity demonstrably harmful |
| ADR-006 | No autonomous live patch apply | Human oversight | Explicit opt-in trusted mode added |

## 13. References
- [Typer](https://typer.tiangolo.com/)
- [Rich](https://rich.readthedocs.io/)
- [Tree-sitter](https://tree-sitter.github.io/tree-sitter/)
- [OpenTelemetry Python](https://opentelemetry.io/docs/languages/python/)
- [Docker rootless mode](https://docs.docker.com/engine/security/rootless/)

## Phase 5.1 Docker verification boundary

DockerCliBackend now checks local image digest availability, owns container IDs per
instance, inspects isolation configuration before start, and reads actual container
state for command exits. diagnose_docker returns typed readiness without creating
containers. The operator-only scripts/verify_docker_sandbox.py composes existing
WorkspaceManager and SandboxRunner over fixed synthetic fixtures. Backend and
result metadata default to no real-container evidence for fake implementations.
See [operational workflow](docs/docker-verification.md). Real Docker remains NOT_RUN
in this Windows session; the smoke harness does not verify a coding-task patch.

## Phase 5.4 controlled verification and repair

`RepairLoopOrchestrator` composes the Phase 5.3 proposal/staging flow with the
existing `SandboxRunner`. Trusted configuration supplies the fixed test-file
set and bounded budgets. The model can propose only a single replacement for
the initially authorized path. Repairs use a new provider request rather than
continuing the completed proposal session, and `PatchStager.revise()` compares
the proposed current digest at a descriptor-relative write boundary while
retaining the original baseline for final diff calculation.

Syntax and pytest checks run sequentially against the same staged snapshot. A
fake result is never verification evidence. The verified result requires both
fixed commands to be observed through the concrete Docker backend, with the
expected image digest, workspace snapshot, successful cleanup and complete
untruncated output. This is evidence that those checks passed, not proof that an
arbitrary requested behavior is correct. The offline demonstration uses a
deterministic result synthesizer; the optional real probe requires an operator
supplied digest and local rootless Docker readiness.

## Phase 5.7.3 interactive disclosure consent

`run --execute` requires an explicit OpenAI provider and exact model, performs the existing safe
workspace preflight, and presents a TTY-only default-no disclosure preview. A strict immutable
`DisclosureGrant` binds a fresh run UUID, the canonical repository identity, active workspace UUID,
task digest, exact model, one eligible source path and its baseline digest, disclosure categories,
and bounded request/token/wall/repair budgets. The grant contains no task text, source bytes,
credentials, or absolute paths. `DisclosureGrantAuthority` tracks issue/consume/expiry/invalidation
under a process-local lock, checks the selected source file against the current repository and
staging snapshot before issuance, and repeats those checks immediately before a future provider
request. It is intentionally not the benchmark-only live-evaluation authorization.

The CLI currently stops as `execution_unavailable` even after affirmative consent, invalidates the
grant when preflight cleanup ends its workspace, and sends no provider request. The grant registry
is memory-only and does not provide crash durability or cross-process replay protection. Future
provider execution must retain the authorized workspace and consume the grant through trusted
application orchestration before constructing/sending the model request; CLI flags and API-key
presence are not authorization. Gemini remains unavailable in this general CLI workflow.

## Phase 5.7.4 guarded proposal staging foundation

`WorkflowFacade.execute_injected()` is an application-only seam for deterministic injected-provider
execution. It accepts only explicit OpenAI/model execution requests with zero repairs, requires the
TTY consent decision and consumes its run-bound grant before invoking the required injected session
factory. No production provider factory is registered and the Typer command still returns
`execution_unavailable`. The owned workspace, canonical repository identity, selected source digest,
run UUID, model, and workspace disclosure binding are passed through the trusted orchestration path.

The run exposes the trusted `repo_read_text` and `propose_patch` declarations only. The dispatcher
permits a read only from the selected relative source path; proposal validation/staging permits one
same-path replacement against its original digest. The existing multistep agent and patch
orchestrator enforce request, cumulative reported-token, wall-time, tool-call and patch-size bounds.
Incomplete usage stops before tool dispatch. Staging changes only the disposable manager-owned
workspace. Without optional verification, results remain `verified=false` and
`verification=not_requested`; the bounded optional diff is marked untrusted model output. Estimated
cost remains unknown. This seam does not enable provider execution from the CLI or imply that a
candidate is correct.

### Phase 5.7.5A injected rootless verification

When verification is explicitly requested, `execute_injected()` accepts a bounded tuple of existing
Python test files and an exact digest-pinned image reference matching trusted facade configuration.
It checks readiness without pulling images, then creates a separate sandbox-only authorization for
the same run and owned workspace. It runs the existing fixed syntax check against the selected source
and pytest against only the selected test tuple. There are no user-supplied commands, Docker
arguments, pytest expressions, resource limits, or provider feedback.

Only complete evidence from the concrete rootless Docker backend for both checks can set
`verified=true`: the pinned image and staged workspace digests match, isolation was inspected,
commands passed without truncation, and both owned containers were removed. The source identity and
selected modification scope are checked after each check and before reporting. A fake backend remains
unverified. Checks share the original monotonic run deadline; cleanup and OS scheduling can overrun
the cooperative deadline. Passing developer tests does not establish held-out task success, and the
production CLI still cannot execute provider requests.

### Phase 5.7.5B consent-bound repair

Repair remains application-only and requires an explicit repair-enabled request, verification, a
one-to-two repair limit, a sufficient cumulative request budget, and a separate run-bound grant for
`safe-verification-v1` feedback. Generic execution consent does not authorize test feedback. The
facade reuses `RepairLoopOrchestrator` and the existing `RunDeadline`, workspace-bound
`PatchStager`, and rootless `SandboxRunner`; it does not add a second agent loop. Every candidate
revision is hash-bound, only the selected source file can be revised, and the same deadline and
request/token budgets apply to proposals and repairs.

The repair provider receives the authorized task and current candidate source plus a bounded typed
projection of fixed check IDs, pass/fail status, safe failure category, bounded exit code, approved
relative paths, and candidate digest. Raw verifier output is never forwarded. Each repaired revision
is verified anew; reports use only the final revision's evidence. Verification success means the
selected developer checks passed in real rootless Docker, not that a hidden benchmark oracle passed.
The Typer CLI still cannot enter provider execution, and cleanup/scheduling may cooperatively exceed
the requested deadline.

### Phase 5.7.6 cancellation and report finalization

The injected workflow treats cancellation as terminal. Ctrl-C is surfaced as `cancelled` with CLI
exit code 130; blocked requests exit 3, invalid input exits 2, and provider, staging, verification,
or internal failures exit 1. Cancellation invalidates an issued but unused disclosure grant. A grant
already consumed remains consumed, preserving one-use semantics. No additional provider request,
repair, or verification check is started after cancellation is observed.

Final verification is reportable only when the final staged candidate digest matches both required
check records, both records are complete successful real-container executions against the same
pinned image and workspace revision, cleanup succeeded, and source integrity passed. Staging alone
is never verification. Incomplete or stale evidence is normalized to an unverified failure report.
Synchronous filesystem operations, signal scheduling, and best-effort workspace/container cleanup
are cooperative and may overrun cancellation or deadline observation; the workflow does not claim
hard real-time interruption.

### Phase 5.8.1–5.8.5 run-history boundary

The persistence package provides `RunRecord`, `project_workflow_report`,
`RunHistoryRepository`, and `RunHistoryResult`. Projection revalidates the immutable workflow report,
checks finite stable reason codes, and copies fields one by one; it never serializes the whole report.
The projection preserves workflow status, verification status, source-integrity state, provider
selection, provider contact, and usage completeness as separate values. It excludes task digests,
disclosure grants, consent details, diffs, source content, verifier output, exception text, and
estimated cost evidence. The source path and model identifier are bounded and treated as sensitive
metadata.

The repository protocol describes insert-once, get-by-UUID, and deterministically ordered bounded
listing. Phase 5.8.2 implements it with SQLAlchemy 2 and packaged Alembic revision
`0001_run_history`, containing only the finalized `runs` table and migration metadata. Linux storage
is restricted to owned mode-0700 directories on supported local filesystems and an owned mode-0600
database file; descriptor-bound no-follow opens reject symlinks and path substitutions. Write
initialization is explicit, while read-only open does not create or migrate. Failed first-time
initialization attempts identity-checked cleanup of only resources created by that attempt; cleanup
uncertainty fails closed. Stored Boolean columns are revalidated as exact 0/1 values. The database
uses rollback-journal mode and bounded SQLite lock waits. Storage outcomes remain separate from workflow
outcomes. The `run --record` option explicitly opts into final-report storage; default preflight does
not construct the recording service. `history` and `show` open only an existing database through
the repository's read-only path and return allowlisted record fields; missing storage is never
initialized or migrated. See [DATABASE.md](DATABASE.md) for the full schema and limits.

### Phase 5.9.2 verified source application

`VerifiedSourceApplicationService` is an application-only composition boundary. It accepts trusted
run/workspace/staging/verification objects, requires evidence captured from the rootless Docker runner
with the independently configured approved image digest, requests the existing complete diff and
manifest-v2 human approval, revalidates source/candidate/evidence state, consumes the private receipt
once, and constructs a sealed `SourceWriteIntent` for the manager-bound `SourceFileWriter`. It does
not construct Docker or provider clients and has no CLI, tool, provider, SQLite or history reachability.
Production CLI source application remains unavailable.
Only the final writer facts determine whether the report is confirmed, uncertain, rejected, or unknown;
verification alone never implies source application. Synthetic integration tests exercise the contract
with a test-injected backend and temporary source repository; they do not establish live Docker or
live-model success. Approval remains process-local and source-writing limitations remain those in
SECURITY.md.

Phase 5.9.3 also reserves each operation ID during consent so concurrent calls cannot issue duplicate
receipts, rechecks cancellation after preview and consent, and blocks receipt use after revocation even
if ledger cleanup itself fails. Unexpected writer and readback errors are reported without raw exception
details; when rename may have taken effect but readback cannot establish the final file, the report is
unknown rather than a confirmed integrity failure or success.
