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
RepoPilot does not send the staged file, diff, or failure diagnostic back to OpenAI. Repository
disclosure still requires the trusted Phase 5.2 grant. The offline demonstration uses deterministic
mock responses and makes no network or Docker calls.

Linux descriptor-relative filesystem protections are available only on supported Linux workspaces;
native Windows skips do not verify those guarantees. No source application, model-generated command
execution, automated repair loop, or independent coding-task verification is part of Phase 5.3.
See [SECURITY.md](../SECURITY.md) and [TESTING.md](../TESTING.md) for threat and evidence details.
