# RepoPilot — Data Architecture and Database Contract

> Status: The broad multi-table design below remains future work. Phase 5.8.2 adds an application-
> caller-only SQLite backend for the single finalized `RunRecord` table on Linux. Phase 5.8.3 adds
> explicit `run --record`; Phase 5.8.4 adds read-only `history` and `show`; Phase 5.8.5 hardens
> storage failure and privacy handling. Retention, artifacts,
> and agent tracing remain future work.

## 1. Purpose and scope
Store run metadata, step execution, user approvals, model usage, artifact references, evaluation outcomes, and audit evidence. **Do not** store API keys, bearer tokens, raw private files, entire prompt histories, or sandbox filesystem contents. SQLite is a local, single-user persistence layer, not an identity service.

Phase 5.8.1 narrows history to a finalized-run record, Phase 5.8.3 adds an explicit `run --record`
opt-in, and Phase 5.8.4 adds read-only `history` and `show` commands over those records. The broader
entities in this document are future requirements, not part of the implemented schema. Read-only
lookup must never create a DB.

## 2. Database location and access
The Linux default is `~/.local/share/repopilot/repopilot.db`. A trusted application caller may
provide a data directory through `StorageConfig`; environment variables and CLI arguments do not
select or expand it. Other platforms are unsupported. The data directory must be owned by the
effective user and mode 0700; the database must be a regular, single-link file owned by that user
and mode 0600. Storage is limited to local ext4, XFS, Btrfs, and F2FS filesystems. Storage inside
the source repository, symlink traversal, unsafe parents, and path substitution are rejected.
The implementation pins directory and database descriptors and opens SQLite through those
descriptors. It revalidates directory and database ownership/modes after opening and before each
repository operation. These checks reduce path-substitution and permission-change windows but cannot
eliminate races with a malicious process running as the same Unix user.

**Access model:** only `persistence` repository classes open DB sessions. CLI calls application services; model providers, tool handlers and sandboxed code have **no DB access**. The sandbox cannot mount the data directory.

## 3. Entity relationship diagram
```mermaid
erDiagram
    RUNS ||--o{ AGENT_STEPS : contains
    RUNS ||--o{ TOOL_EXECUTIONS : contains
    RUNS ||--o{ APPROVALS : requests
    RUNS ||--o{ ARTIFACTS : emits
    RUNS ||--o{ MODEL_USAGE : tracks
    EVAL_SUITES ||--o{ EVAL_CASES : contains
    EVAL_CASES ||--o{ EVAL_ATTEMPTS : executes
    RUNS ||--o{ EVAL_ATTEMPTS : used_by
    RUNS ||--o{ AUDIT_EVENTS : records
```

## 4. Tables and fields

### `runs`
| Column | Type | Notes |
|---|---|---|
| `id` | UUID string PK | Application-generated |
| `created_at`, `updated_at`, `finished_at` | ISO UTC timestamp | finished nullable |
| `status` | enum string | CREATED/INSPECTING/PLANNING/EXECUTING/VERIFYING/AWAITING_APPROVAL/COMPLETED/PARTIAL/BLOCKED/FAILED/CANCELLED |
| `task_summary` | text | User text, length-limited, redacted before persistence |
| `repo_path_hash` | text | Hash of canonical root; do not store absolute path by default |
| `git_base_commit` | text nullable | Git SHA or null |
| `provider_id`, `model_id` | text | No credentials |
| `config_json` | JSON text | Sanitized budgets, policy ID, sandbox image digest |
| `verified` | bool | False unless independent verification passed |
| `error_code`, `error_summary` | text nullable | Redacted |

### `agent_steps`
| Column | Type | Notes |
|---|---|---|
| `id` | UUID PK | |
| `run_id` | FK → runs | indexed |
| `sequence` | integer | unique within run |
| `kind` | enum | plan / model / tool / observation / retry / terminal |
| `started_at`, `finished_at` | UTC timestamp | |
| `status` | enum | started/success/failed/denied |
| `summary` | text | Redacted and bounded |
| `trace_id` | text nullable | Correlation only |

### `tool_executions`
| Column | Type | Notes |
|---|---|---|
| `id` | UUID PK | |
| `run_id`, `step_id` | FK | indexed |
| `tool_name` | text | From registry |
| `arguments_digest` | SHA-256 text | Hash canonicalized arguments; avoid raw args |
| `policy_decision` | enum | allow/deny/approval |
| `exit_code` | int nullable | Shell/test only |
| `duration_ms` | integer | |
| `result_summary` | text nullable | Sanitized, capped |
| `output_truncated` | bool | |

### `approvals`
| Column | Type | Notes |
|---|---|---|
| `id`, `run_id`, `tool_execution_id` | PK/FK | tool_execution_id nullable |
| `action_type` | enum | apply_patch / execute_sensitive_check / other |
| `request_summary` | text | Human-readable requested action |
| `decision` | enum | pending/approved/rejected/expired |
| `requested_at`, `decided_at` | UTC timestamp | |
| `approval_scope_hash` | text | Binds consent to exact proposed action + paths + args |

### `artifacts`
| Column | Type | Notes |
|---|---|---|
| `id`, `run_id` | PK/FK | |
| `kind` | enum | patch/report/test_log/eval_report |
| `relative_path` | text | Under controlled artifacts directory only |
| `sha256`, `size_bytes` | text/int | Integrity and size |
| `created_at` | UTC timestamp | |
| `sensitivity` | enum | public/local_sensitive |

### `model_usage`
| Column | Type | Notes |
|---|---|---|
| `id`, `run_id`, `step_id` | PK/FK | |
| `provider`, `model` | text | |
| `input_tokens`, `output_tokens` | int nullable | Unknown if provider omits |
| `estimated_cost_usd` | decimal nullable | Mark as estimated, pricing snapshot required |
| `latency_ms` | int | |
| `pricing_version` | text nullable | Basis of estimate |

Runtime currently accounts provider-reported token usage in memory only. Missing or partial
provider metadata remains unknown in the corresponding nullable fields. Any future estimated cost
must identify an injected trusted pricing source/version and must remain labeled as an estimate;
the current runtime does not calculate or persist costs.

### `eval_suites`
`id` PK, `name`, `version`, `manifest_hash`, `created_at`, `description`.

### `eval_cases`
`id` PK, `suite_id` FK, `case_key`, `fixture_commit`, `task_hash`, `test_manifest_hash`, `difficulty_tag`. Unique (`suite_id`, `case_key`). No private gold patch in model context.

### `eval_attempts`
`id` PK, `case_id` FK, `run_id` FK, `started_at`, `finished_at`, `passed` bool, `failure_category`, `tests_passed`, `tests_total`, `duration_ms`, `cost_usd_estimate`, `scorer_version`.

### `audit_events`
`id` PK, `run_id` FK nullable, `occurred_at`, `event_type`, `actor_type` (`user`/`system`/`agent`), `decision`, `details_digest`, `trace_id`. Append-only at application level; integrity check on export.

## 5. Cardinality / indexes
- `agent_steps(run_id, sequence)` UNIQUE; `runs(created_at)`, `runs(status)`.
- `tool_executions(run_id, step_id)`, `approvals(run_id, decision)`, `artifacts(run_id, kind)`.
- `eval_cases(suite_id, case_key)` UNIQUE; `eval_attempts(case_id, started_at)`.
- The implemented history database contains only `runs` and Alembic's `alembic_version` metadata.
  It uses SQLite's `DELETE` rollback-journal mode, a bounded busy timeout (maximum 1 second), and
  one transaction per insertion. It does not use WAL or retry loops. Readers and writers use SQLite
  locking; simultaneous access may return a stable locked outcome after the configured wait.

## 6. Writes and permissions
| Component | Run metadata | Tool results | Approvals | Evaluation | Secrets |
|---|---|---|---|---|---|
| CLI | through application only | no | submits decision via application | through application only | reads env/config in memory |
| Application/agent service | via repository classes | via repository classes | via repository classes | via service | never stores |
| Persistence layer | read/write | read/write | read/write | read/write | forbidden |
| Model adapter | no | no | no | no | provider token in memory only |
| Sandbox container | no | no | no | no | no access |
| Evaluator | via repository classes | read | no | via repository classes | no access |

## 7. State and transaction invariants
1. Every tool execution references one run, and step IDs must match its run.
2. Each state transition and audit event commit atomically.
3. An approval applies only to the exact action digest, scope, and run; changed args require reapproval.
4. An evaluation attempt is immutable after final score; reruns create new attempt rows.
5. `verified=true` only if configured independent verification checks have passed.
6. Terminal states have `finished_at` and cannot transition without creating a distinct resumed run.
7. Deleting a run must be explicit; prefer retention policy and cleanup command over implicit cascade deletion.

## 8. Retention, export, migration
- Default retain run metadata 30 days, artifacts 7 days; configurable `retention_days` and `artifact_retention_days`.
- `repopilot cleanup --dry-run` previews deletion; explicit `--apply` removes data.
- Export JSON/CSV with field-level redaction; warn about sensitive task summaries and diffs.
- Use Alembic versioned forward migrations; backup SQLite database before destructive migration; CI tests from blank and prior supported schema.
- Never log SQL bound values that contain repository content.

## 9. Example read queries (conceptual)
```sql
SELECT id, status, verified, created_at FROM runs ORDER BY created_at DESC LIMIT 20;
SELECT tool_name, policy_decision, duration_ms FROM tool_executions WHERE run_id = :run_id;
SELECT case_id, COUNT(*) AS attempts, SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS passes
FROM eval_attempts GROUP BY case_id;
```

See [SECURITY.md](SECURITY.md) for data classification, [TESTING.md](TESTING.md) for migration checks.

## 10. Phase 5.8.2 implemented `runs` schema

The contract is `RunRecord` in `src/repopilot/persistence/run_history.py`. Alembic revision
`0001_run_history` creates the single finalized `WorkflowReport` allowlist table, not agent lifecycle
events. The `runs` table contains exactly the fields below; `alembic_version` is the only additional
table. The report's `staged` status is preserved and never translated to agent `COMPLETED` or
`verified=true`. SQLAlchemy metadata and the checked migration define the same columns, indexes,
and named checks.

| Column | SQLite type | Required | Contract and bound |
|---|---|---:|---|
| `run_id` | `TEXT` | yes | UUID canonical string; primary key; never upsert |
| `recorded_at` | `TEXT` | yes | UTC ISO-8601 timestamp with offset `+00:00` |
| `mode` | `TEXT` | yes | `dry_run` or `execute` |
| `status` | `TEXT` | yes | Existing `WorkflowStatus` value |
| `reason` | `TEXT` | yes | Known stable reason code, at most 64 characters |
| `failure_code` | `TEXT` | no | Known stable code, at most 64 characters |
| `provider` | `TEXT` | no | Exact selected provider (`openai`); selection is not contact evidence |
| `model` | `TEXT` | no | Exact selected model, at most 100 characters |
| `provider_contacted` | `INTEGER` | yes | Boolean 0/1; distinct from selection |
| `provider_request_count` | `INTEGER` | yes | 0–4; must agree with contact flag |
| `source_path` | `TEXT` | yes | Exact eligible relative `src/*.py` path, at most 256 characters; sensitive metadata |
| `repository_identity` | `TEXT` | no | `sha256:` plus 64 lowercase hex characters; no host path |
| `proposal_status` | `TEXT` | yes | Existing report proposal status |
| `staging` | `TEXT` | yes | Existing report staging status |
| `verification` | `TEXT` | yes | Existing verification status |
| `verified` | `INTEGER` | yes | Boolean 0/1; true only for complete report evidence |
| `source_unchanged` | `INTEGER` | no | Nullable boolean 0/1; null means unknown |
| `final_candidate_sha256` | `TEXT` | no | 64 lowercase hex characters |
| `container_cleanup` | `TEXT` | yes | `not_run`, `removed`, or `failed` |
| `usage_status` | `TEXT` | yes | `not_run`, `known`, or `unknown` |
| `input_tokens` | `INTEGER` | no | Nullable nonnegative provider-reported count |
| `output_tokens` | `INTEGER` | no | Nullable nonnegative provider-reported count |
| `estimated_cost_usd` | `REAL` | no | Always null in this contract; no trusted pricing snapshot exists |
| `max_requests` | `INTEGER` | yes | 1–4 |
| `max_input_tokens` | `INTEGER` | yes | 1–32,000 |
| `max_output_tokens` | `INTEGER` | yes | 16–8,000 |
| `repair_enabled` | `INTEGER` | yes | Boolean 0/1 |
| `max_repairs` | `INTEGER` | yes | 0–2 |
| `repair_attempts` | `INTEGER` | yes | 0–2 and no greater than `max_repairs` |
| `max_wall_seconds` | `INTEGER` | yes | 1–300 |

Application validation must enforce the finite workflow/status vocabularies and cross-column
invariants even if future SQL `CHECK` constraints duplicate them. Use a unique primary key on
`run_id`; never overwrite a duplicate. Index `recorded_at DESC, run_id DESC` for stable newest-first
history and `status` for filtering. Lists must be bounded to 100. The tie-break uses the canonical
UUID representation, and equal timestamps are ordered by descending UUID.

The Alembic revision table is the schema version source. `open_for_write` is the explicit
initialization/migration operation; it creates a fresh database and applies only trusted packaged
migrations. Revision `0001_run_history` is the only supported revision today. Unknown revisions,
older unsupported revisions, modified schemas, missing metadata, and corruption fail closed. No
pre-existing database is automatically truncated, recreated, salvaged, or overwritten. If creation
or initialization of a new database fails, the opener attempts to remove only the database inode and
directories created by that invocation, after verifying their descriptor-bound identities. If that
cleanup cannot be confirmed, opening reports `storage_unavailable` and leaves uncertain resources in
place rather than deleting a replacement. Migration failures have a stable `migration_failed`
status; raw SQL and exception text are not returned.
`open_read_only` requires an existing current database and does not create directories, run
migrations, change journal mode, or intentionally write database metadata. Filesystem snapshot tests
assert no database, directory, WAL, SHM, or journal changes for read-only operations. `history`
reports `database_missing` as an empty-history outcome without creating storage; an existing empty
database reports `listed` with an empty array. `show` reports a missing database separately from a
valid database with an unknown UUID. Neither command upgrades or repairs storage.

Only these fields may be projected. Never persist task text or its digest by default, source bytes,
patch diffs, prompts, verifier output, exception messages, credentials, disclosure grants, provider
transcripts, private oracle data, agent steps, approvals, artifacts, or benchmark records. Missing
usage remains null with `usage_status=unknown`; zero is a known measured value, not a substitute for
unknown. Provider choice does not establish contact. Cost remains unknown/null.

`StorageConfig`, `SQLiteRunHistoryRepository`, and the existing bounded repository protocol remain
behind application services. The CLI reaches write initialization only with explicit `run --record`;
`history` and `show` use only `open_read_only`. Default preflight never opens storage. Recording
failure is a separate storage outcome and does not rewrite a workflow report. Providers and sandbox
code receive no database handle. No retention, delete, export, or backup command exists.
SQLite transactions and `synchronous=FULL` are used, and explicit initialization syncs the database
and directory, but this is not a guarantee against power loss, filesystem defects, or hostile
same-user races. Each row is revalidated through the strict record contract; Boolean columns are
selected as integers and accepted only when they contain exactly 0 or 1. Failed insert transactions
roll back, and lock waits remain bounded. The filesystem and kernel must honor SQLite locking and
sync semantics.
