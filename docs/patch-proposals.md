# Model-generated patch proposals (Phase 5.3)

Phase 5.3 lets the model submit a typed replacement proposal. Submission is not permission to
write: the application independently validates the proposal and defaults to returning it without
staging. If trusted application code enables staged writes, RepoPilot uses the existing
`PatchStager` to write only to the manager-owned staging workspace. The source repository has no
application path.

## Protocol

The model calls `propose_patch` with a strict JSON object in this shape:

```json
{
  "schema_version": 1,
  "replacements": [
    {
      "path": "src/add.py",
      "operation": "replace_text",
      "expected_sha256": "<64 lowercase hexadecimal characters>",
      "content": "def add(a: int, b: int) -> int:\n    return a + b\n"
    }
  ]
}
```

The tool requires exactly one replacement. Paths are relative and must name an existing eligible
baseline file. Only `replace_text` is accepted; files cannot be created, deleted, moved, or replaced
with binary content. Extra fields, unknown versions, invalid hashes, duplicate or multiple
replacements, malformed values, and oversized arguments fail closed. The proposal argument is
capped at 16 KiB; the complete provider response is capped at 32 KiB. Existing trusted `PatchLimits`
and `PatchStager` validation additionally enforce file/total bytes, changed lines, strict UTF-8,
NUL rejection, eligibility, and filesystem constraints. Model-supplied values cannot change those
limits or select the workspace.

## Validation and staging

Before provider work, the application confirms the read-only dispatcher and patch stager are bound
to the same run ID, manager, and exact manager-owned workspace handle, and that the staging tree
matches its baseline. After a proposal arrives, its expected digest must match the manager-retained
hash for that eligible file. The existing stager validates it again. A proposal cannot grant
`STAGED_FILE_MODIFICATION`; trusted application configuration must explicitly enable staging, and
`PatchStager.stage()` performs fresh policy authorization and preflight immediately before writing.

Staging defaults off and returns `proposal_only`. When explicitly enabled, this phase permits a
single file, and the outcome reflects the stager's `staged`, `failed`, or `partial` status. The
existing general `PatchStager` supports bounded multi-file proposals but is best-effort, not a
filesystem transaction; earlier individual replacements may remain staged after a later failure.
Phase 5.3 neither retries nor attempts rollback. Cancellation before the staging call writes
nothing; cancellation after that call reports observed staging state and does not invent rollback.

The resulting diff comes only from `PatchStager.generate_diff()`, compares manager-retained baseline
bytes with staged content, contains relative paths, has explicit byte/line truncation metadata, and
is labeled untrusted model-generated content. A staged result or diff does not establish syntax,
test, task correctness, or independent verification. Diff and replacement content are not written
to routine events or sent back to the provider.

## Provider, platform, and lifecycle boundaries

The stored OpenAI read session permits only the exact trusted read-only schemas plus the proposal
schema and sends only `repo_read_text` and `propose_patch`. A proposal terminates that continuation;
the Phase 5.2 stored session does not send the staged file, diff, or failure diagnostic back to
OpenAI. Repository disclosure still requires the trusted Phase 5.2 grant. Phase 5.6 live evaluation
uses a distinct no-storage session under an exact-run disclosure grant. It can send bounded
candidate source and public-verification feedback for one eligible repair; it never sends private
oracle output. The offline demonstrations use injected or deterministic mock responses and make no
paid network request.

Linux descriptor-relative filesystem protections are available only on supported Linux workspaces;
native Windows skips do not verify those guarantees. Phase 5.4 adds an explicitly enabled bounded
repair workflow in `RepairLoopOrchestrator`. It stages one initial proposal and at most two repairs
for that same file. Each repair is a fresh provider request with exactly one typed proposal and must
use the current staged hash; `PatchStager.revise()` retains the original baseline and uses a
descriptor-relative compare-and-swap write. The manager-owned process-local workspace lock covers
revision preflight, replacement, readback, and full integrity verification. The writer uses the same
reentrant lock for its compare-and-swap and readback, and cleanup waits for these synchronized mutations.
Cooperating threads using the same `WorkspaceManager` are serialized; this does not provide
cross-process coordination or protect against direct filesystem writes that bypass the manager.
Stale hashes and any unrelated staged changes stop the loop.

Verification commands and test paths come only from trusted application configuration. The loop
runs fixed Python syntax validation followed by pytest in the existing sandbox. `verified_checks_passed`
requires complete evidence from the concrete Docker backend for both commands, the same candidate
workspace digest, expected pinned image digest, successful cleanup, untruncated output, and no
workspace mutation. Passing fake results are reported as `staged_not_verified`. Fixed check success
does not prove arbitrary task correctness.

Repair feedback is disabled for non-mock providers unless a separate per-run grant binds the run,
workspace identity, authorized candidate path, source and patch disclosure, verifier-output
disclosure, and feedback-byte ceiling. The repair session does not continue the terminated Phase
5.3 proposal continuation or fabricate assistant/tool history. It sends only candidate context and
bounded, untrusted fixed-check output. Provider credentials and host paths are not included. The
source repository remains outside the staging and sandbox write paths.

Run the deterministic fake-backend demo with `uv run python scripts/demo_repair_loop.py`. To opt in
to the real rootless Docker probe, provide a reviewed local image digest with
`--image registry/repository@sha256:<digest>` and optionally `--docker-context rootless`. Preflight
is read-only; when prerequisites are unavailable it reports `docker_probe=NOT_RUN` and does not pull
the image. See [SECURITY.md](../SECURITY.md), [TESTING.md](../TESTING.md), and
[docker-verification.md](docker-verification.md) for evidence limits.
