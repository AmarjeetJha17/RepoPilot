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
- `live_model` is represented as `live_model_not_run`; this phase does not make
  provider requests.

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
model result is `live_model_not_run` unless a provider run was actually made.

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

Every case record includes its repetition index. Report metadata records the
manifest digest, suite/version, RepoPilot revision, Python and evaluator
versions, mode, provider/model labels, image digest when configured, seed and
trusted run budgets. Reports omit stdout/stderr, oracle failure details,
provider secrets, and source repository content.

No database persistence, live-model execution, model-generated shell command,
source-repository patch application, or paid provider request is part of this
phase.
