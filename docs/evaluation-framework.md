# Evaluation Framework

The evaluator runs the versioned synthetic `python-maintenance` suite in four
explicit modes:

- `static` validates the manifest and artifacts without executing code.
- `offline_simulated` runs the existing repair loop against a fake backend when
  operator-provided private artifacts are configured. It does not execute
  candidate code and cannot count simulated checks as public verification or
  task success.
- `real_docker_synthetic` runs fixed public checks and independent private
  oracles in disposable manager-owned workspaces using a locally available,
  digest-pinned image. It never pulls an image.
- `live_model` remains `NOT_RUN` unless an unexpired exact-run authorization,
  current operator pricing, explicit `--execute-live`, matching
  `--confirm-live-run`, a pinned local Docker image, the external oracle suite,
  credentials, and real Docker readiness all pass. The CLI never pulls images.

Run a static inventory or the offline, non-scoring simulation from the
repository root:

```bash
uv run python scripts/run_evaluation.py --mode static
uv run python scripts/run_evaluation.py --mode offline_simulated \
  --private-root /secure/evaluation/python-maintenance-v1 --case case-001
```

A real Docker run requires an operator-provisioned image containing Python,
pytest, and the fixture dependencies. Use a local rootless context when
available:

```bash
uv run python scripts/run_evaluation.py \
  --mode real_docker_synthetic \
  --image registry.example/python@sha256:<approved-digest> \
  --private-root /secure/evaluation/python-maintenance-v1 \
  --docker-context rootless
```

The CLI emits a stable JSON report. Add `--case case-NNN` more than once to
select cases, `--repetitions N` to repeat each selected baseline, and
`--seed N --randomize-order` for a reproducible shuffled order. A seed does not
alter scripted model decisions.

The evaluator defaults to the public development suite. A separately versioned
replacement suite can be selected with `--suite-root <public-suite-directory>`;
that directory contains its own `manifest.json` and `fixtures/`. The private
manifest must match that selected suite's ID, version, and complete case set.
Keep public development runs, scripted acceptance runs, and private held-out
evaluation results as separate populations. A scripted candidate passing a
real Docker oracle is not evidence of autonomous model performance. A live
model results are reported in their own population and are never blended with
scripted outcomes. Live acceptance is not run by default.

## Fixture and private-oracle boundaries

Each case has one immutable public fixture below
`benchmarks/suites/python-maintenance-v1/fixtures/`, and a strict public
manifest record. Digest-checked task/regression oracles, reference solutions,
and scripted candidates live in an operator-provided private root outside the
repository. Its `manifest.json` maps case IDs to private artifacts. Neither the
public manifest nor the prompt-facing task projection contains private artifact
paths or digests. Candidate code is captured from the active manager-owned workspace
before it is closed, then copied into a separate evaluator workspace. Private
tests are added only to that separate workspace and run with the existing fixed
pytest command. Only sanitized statuses, exit codes and bounded
execution metadata enter the report; test output and hidden assertion details
are discarded.

`--private-root` is read-only input; the loader rejects roots inside the source
repository and verifies all manifest and artifact digests. Static inventory
works without private data. Simulated and real scored modes report
`private_artifacts_not_configured` until an external root is supplied. The
public manifest selects resource ceilings within the sandbox's trusted hard
bounds. It cannot grant new commands, mounts, network access, host paths,
capabilities, or image pulls. A real run first checks that the baseline fails
the task oracle while passing regression checks, and that the reference
solution passes both oracles. If that preflight is incomplete, candidate
scores remain unavailable.

## Metrics and reproducibility

Reports include task-oracle success, public-check pass rate, repair recovery,
patch staging, regression failure rate, median wall time, and median known
provider-token usage. Each rate carries its numerator and denominator. Empty
populations have a `null` value; unavailable scores are not converted to
failures or successes. A failed regression oracle remains in the applicable
regression denominator.

For the live-model success population, the denominator remains the set of attempted cases with
trusted real-backend and complete oracle evaluation evidence. The numerator additionally requires
a completed case and live attempt, no failure code/category, all required checks passed, and both
task and regression oracles passed. Budget-exhausted, failed, blocked, cancelled, or incomplete
attempts cannot contribute to the numerator; cases without complete oracle evidence remain outside
the denominator.

Live-case finalization rechecks the original run deadline after result assembly. If it has expired,
the report records `budget_exhausted` and `wall_time_deadline_exceeded`, marks the task result and
required checks unsuccessful, and retains safe per-check evidence for diagnosis. Historical oracle
passes therefore cannot make an expired run eligible for success.

Every case record includes its repetition index. Report metadata records the
manifest digest, suite/version, RepoPilot revision, Python and evaluator
versions, mode, provider/model labels, image digest when configured, seed and
trusted run budgets. Reports omit stdout/stderr, oracle failure details,
provider secrets, and source repository content.

The live path reuses the bounded patch/repair workflow, Docker verifier, and
independent oracle scorer. OpenAI and Gemini sessions are run-bound and
ephemeral, accept one read-only file scope, and permit at most one separately
authorized public-failure repair. Gemini preserves the raw signed function-call
turn in memory for tool continuation and disables automatic function execution
and SDK retries. Its initial declarations are only `repo_read_text` and
`propose_patch`; repair declares only `propose_patch`.
For a read continuation it replays the initial user task, the complete original
SDK model `Content`, and a tool-role `FunctionResponse` with the matching provider
call ID and bounded read output. The same authorized declarations and exact model
are included in the next `generate_content` request. Recognized HTTP 400 messages
receive redacted signature, function-response-correlation, or tool-configuration
codes; other 400 responses remain `provider_request_rejected`, and provider text
is not included in reports.
One real Gemini 3.5 Flash-Lite read continuation was rejected by the provider
with HTTP 400. Its historical response body is unavailable, so the cause remains
unresolved. Synthetic SDK serialization and injected-provider success do not
show that the provider will accept the continuation or complete a live task.
Oracle files, outputs, references, and private paths never enter provider
context. Missing usage prevents further provider requests and leaves cost
unknown. The operator-supplied price schedule and token limits estimate spend;
they cannot guarantee the provider's final bill if usage is missing, delayed,
or corrected after the request.

Use `--dry-run-live` to validate authorization, model, case, image digest, and
pricing without contacting the provider. It reports the case count and worst
case estimated token cost. A dry run does not execute Docker or a model call.
An actual run additionally requires `--execute-live` and the exact UUID in
`--confirm-live-run`. A key in the environment alone is not consent. Each
run UUID is atomically consumed once in local private application state; the
same run cannot be replayed with a replaced authorization file.

Example (operator-supplied JSON files remain outside Git):

```bash
uv run python scripts/run_evaluation.py --mode live_model --suite-root /secure/public-v2 \
  --private-root /secure/heldout-v2 --case case-101 --repetitions 1 \
  --image registry.example/python@sha256:<approved-digest> --docker-context rootless \
  --live-authorization /secure/run-approval.json --pricing /secure/model-prices.json \
  --provider gemini --model gemini-3.5-flash-lite --confirm-live-run <authorization-run-uuid> \
  --dry-run-live
```

The corresponding live invocation replaces `--dry-run-live` with `--execute-live` and requires
`GEMINI_API_KEY`. The authorization and pricing files must identify provider `gemini` and model
`gemini-3.5-flash-lite`. The deprecated `gemini-2.5-flash` name is rejected rather than remapped.
Google's response `model_version`, when present, must exactly match the authorized model and is
recorded per case; a mismatch fails closed. If the response omits that optional field, the report
records no resolved identity. The dry-run does not consume the authorization; the first actual run claims its
UUID once. A Gemini run ID previously claimed by OpenAI is rejected by that same local replay
store. Google's standard free-tier input and output token prices for this model are zero; pricing
records may therefore use zero prices and report a zero estimate. The Free tier and displayed
quotas do not guarantee project eligibility or usable quota. Local token-based spend figures are
estimates, not an absolute provider billing cap.

After reviewing the dry-run limits, a separately authorized operator can
replace `--dry-run-live` with `--execute-live`. No paid provider request was
made as part of implementation or ordinary tests. Injected SDK contract tests
are not live-model evidence. The version-1 `task_success_rate` keeps its
Phase 5.5 real-Docker verifier evidence but is explicitly scoped to the
scripted-agent population; version-2 reports also carry named no-agent,
scripted-agent, and live-model task-success populations.


#### Live provider response constraints

Live evaluation uses the configured model and output-token ceiling unchanged. Requests require
one tool call with parallel tool calls disabled, while trusted schema and workspace checks still
decide whether the call is accepted. Plain text, incomplete responses, invalid calls, rejected
scope, and provider errors are recorded with separate safe failure codes. Provider usage is
recorded even when the returned response is incomplete or rejected; if no trustworthy usage is
returned, token counts and cost remain unknown. No automatic retry follows a failed or ambiguous
provider request. The output-token cap includes reasoning tokens, so reasoning can exhaust the
cap before a proposal is produced.

Each authorized live evaluation uses one absolute monotonic wall-time deadline started before
readiness and private-oracle preflight. The remaining time is carried through baseline/reference
scoring, provider session and request work, staging, repair, candidate verification, and final
oracle scoring. Operations receive the smaller of their own timeout and the remaining run time;
once expired, no further provider or oracle operation starts, and incomplete scoring is a timeout,
never success. Docker/container and workspace cleanup is still attempted after expiration and may
overrun while removing owned resources. This is a bounded-work policy, not a hard real-time
guarantee.

The authorization replay claim is created exclusively with mode 0600 and synchronized with new
directory entries, the claim file, and its containing state directory before provider construction.
Only recognized persistent local Linux filesystems are accepted. A failed sync leaves a potentially persistent claim in place, and that
authorization is treated as consumed/uncertain; issue a new authorization rather than retrying it.
Cross-process atomicity and crash durability rely on POSIX exclusive-create and `fsync` behavior
of the selected local filesystem and its storage stack. Tests use process contention and injected
sync failures; they do not simulate destructive power loss.

The Gemini adapter's supported SDK range starts at `google-genai` 1.75.0 and remains below 2.0;
this is the version used for request serialization and continuation contract validation. SDK
upgrades require rerunning the injected serialization contract suite before changing the lock.

The Phase 5.7.5B developer workflow is separate from this benchmark runner. Its consent-bound
repairs may disclose only the selected candidate source and a versioned, sanitized developer-check
projection. Developer Docker verification is not private-oracle scoring, and no result from that
workflow is counted as held-out benchmark evidence. The Typer CLI remains unable to execute
provider requests.
