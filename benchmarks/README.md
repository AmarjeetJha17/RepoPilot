# RepoPilot benchmark data

The public `python-maintenance` v1.0.0 suite has ten deterministic synthetic
Python maintenance tasks. Its versioned manifest records categories, allowed
target paths, public tests, artifact digests and bounded resource ceilings.

Public fixtures are stored under `suites/python-maintenance-v1/fixtures/`.
Held-out task and regression oracles, reference solutions, and deterministic
scripted candidates must be provisioned in an operator-managed directory
outside this checkout. Do not put them in this repository, public fixtures,
model prompts, package builds, or checked-in evaluation reports. Pass that
directory with `--private-root`; the evaluator verifies its private manifest
and artifact digests before use, then scores only in a separate workspace.

See [`../docs/evaluation-framework.md`](../docs/evaluation-framework.md) for
run modes, commands, metric denominators and sandbox constraints.
