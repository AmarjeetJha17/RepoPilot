# RepoPilot benchmark data

The public `python-maintenance` v1.0.0 suite has ten deterministic synthetic
Python development tasks. The separate public
`python-maintenance-heldout-v2` suite contains ten newly designed task fixtures
for external held-out evaluation. Each versioned manifest records categories,
allowed target paths, public checks, fixture digests and bounded resource
ceilings. These suites are selected independently with `--suite-root` and must
be reported as separate populations.

Public fixtures are stored under `suites/`. Held-out task and regression
oracles, reference solutions, and deterministic scripted candidates are
provisioned in a protected operator-managed directory outside this checkout.
Do not put them in this repository, public fixtures, model prompts, package
builds, or checked-in evaluation reports. Pass that directory with
`--private-root`; the evaluator verifies its private manifest and artifact
digests before use, then scores only in a separate workspace. The private
manifest must match every case in the selected suite. Scripted pass rates do
not represent autonomous model performance.

See [`../docs/evaluation-framework.md`](../docs/evaluation-framework.md) for
run modes, commands, metric denominators and sandbox constraints.
