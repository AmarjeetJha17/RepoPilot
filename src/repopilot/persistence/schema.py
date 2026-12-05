"""SQLAlchemy metadata for the single finalized-run history table."""

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    String,
    Table,
)

metadata = MetaData()

runs = Table(
    "runs",
    metadata,
    Column("run_id", String(36), nullable=False),
    Column("recorded_at", String(40), nullable=False),
    Column("mode", String(8), nullable=False),
    Column("status", String(32), nullable=False),
    Column("reason", String(64), nullable=False),
    Column("failure_code", String(64)),
    Column("provider", String(16)),
    Column("model", String(100)),
    Column("provider_contacted", Boolean, nullable=False),
    Column("provider_request_count", Integer, nullable=False),
    Column("source_path", String(256), nullable=False),
    Column("repository_identity", String(71)),
    Column("verification", String(32), nullable=False),
    Column("proposal_status", String(16), nullable=False),
    Column("staging", String(16), nullable=False),
    Column("verified", Boolean, nullable=False),
    Column("source_unchanged", Boolean),
    Column("final_candidate_sha256", String(64)),
    Column("container_cleanup", String(16), nullable=False),
    Column("usage_status", String(8), nullable=False),
    Column("input_tokens", Integer),
    Column("output_tokens", Integer),
    Column("estimated_cost_usd", Float),
    Column("max_requests", Integer, nullable=False),
    Column("max_input_tokens", Integer, nullable=False),
    Column("max_output_tokens", Integer, nullable=False),
    Column("repair_enabled", Boolean, nullable=False),
    Column("max_repairs", Integer, nullable=False),
    Column("repair_attempts", Integer, nullable=False),
    Column("max_wall_seconds", Integer, nullable=False),
    CheckConstraint(
        "length(run_id) = 36 "
        "AND substr(run_id, 9, 1) = '-' AND substr(run_id, 14, 1) = '-' "
        "AND substr(run_id, 19, 1) = '-' AND substr(run_id, 24, 1) = '-' "
        "AND length(replace(run_id, '-', '')) = 32 "
        "AND length(run_id) - length(replace(run_id, '-', '')) = 4 "
        "AND replace(run_id, '-', '') NOT GLOB '*[^0-9a-f]*'",
        name="ck_runs_uuid",
    ),
    CheckConstraint(
        "length(recorded_at) = 32 AND recorded_at GLOB "
        "'[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T"
        "[0-9][0-9]:[0-9][0-9]:[0-9][0-9].[0-9][0-9][0-9][0-9][0-9][0-9]+00:00'",
        name="ck_runs_utc",
    ),
    CheckConstraint("mode IN ('dry_run', 'execute')", name="ck_runs_mode"),
    CheckConstraint(
        "status IN ('dry_run', 'blocked', 'cancelled', 'provider_failed', "
        "'proposal_rejected', 'staging_failed', 'budget_exhausted', 'staged', "
        "'verification_failed')",
        name="ck_runs_status",
    ),
    CheckConstraint(
        "length(reason) BETWEEN 1 AND 64 AND substr(reason, 1, 1) GLOB '[a-z]' "
        "AND reason NOT GLOB '*[^a-z0-9_.-]*'",
        name="ck_runs_reason",
    ),
    CheckConstraint(
        "failure_code IS NULL OR (length(failure_code) BETWEEN 1 AND 64 "
        "AND substr(failure_code, 1, 1) GLOB '[a-z]' "
        "AND failure_code NOT GLOB '*[^a-z0-9_.-]*')",
        name="ck_runs_failure_code",
    ),
    CheckConstraint("provider IS NULL OR provider = 'openai'", name="ck_runs_provider"),
    CheckConstraint(
        "(provider IS NULL AND model IS NULL) OR "
        "(provider = 'openai' AND model IS NOT NULL AND length(model) BETWEEN 2 AND 100 "
        "AND model NOT GLOB '*[^A-Za-z0-9._-]*' "
        "AND (model GLOB 'gpt-[A-Za-z0-9]*' OR model GLOB 'o[1-9][A-Za-z0-9]*'))",
        name="ck_runs_provider_model",
    ),
    CheckConstraint(
        "provider_contacted IN (0, 1) AND provider_contacted = (provider_request_count > 0) "
        "AND provider_request_count BETWEEN 0 AND max_requests AND max_requests BETWEEN 1 AND 4",
        name="ck_runs_provider_contact",
    ),
    CheckConstraint(
        "mode != 'dry_run' OR provider_contacted = 0",
        name="ck_runs_dry_run_no_contact",
    ),
    CheckConstraint(
        "length(source_path) BETWEEN 8 AND 256 AND source_path GLOB 'src/*.py' "
        "AND source_path NOT GLOB '*[^A-Za-z0-9_./-]*' AND instr(source_path, '..') = 0 "
        "AND instr(source_path, '//') = 0 AND instr(source_path, char(92)) = 0 "
        "AND lower(source_path) NOT LIKE '%/private/%' "
        "AND lower(source_path) NOT LIKE '%/private_oracles/%' "
        "AND lower(source_path) NOT LIKE '%/oracle_private/%'",
        name="ck_runs_source_path",
    ),
    CheckConstraint(
        "repository_identity IS NULL OR (substr(repository_identity, 1, 7) = 'sha256:' "
        "AND substr(repository_identity, 8) NOT GLOB '*[^a-f0-9]*' "
        "AND length(repository_identity) = 71)",
        name="ck_runs_repository_identity",
    ),
    CheckConstraint(
        "verification IN ('not_requested', 'not_run', 'sandbox_unavailable', 'passed', "
        "'failed', 'incomplete', 'timed_out', 'cancelled')",
        name="ck_runs_verification",
    ),
    CheckConstraint(
        "proposal_status IN ('not_run', 'proposed', 'rejected')",
        name="ck_runs_proposal_status",
    ),
    CheckConstraint(
        "staging IN ('not_run', 'staged', 'failed', 'partial')", name="ck_runs_staging"
    ),
    CheckConstraint(
        "verified IN (0, 1) AND verified = (verification = 'passed')",
        name="ck_runs_verified",
    ),
    CheckConstraint(
        "source_unchanged IS NULL OR source_unchanged IN (0, 1)",
        name="ck_runs_source_integrity",
    ),
    CheckConstraint(
        "final_candidate_sha256 IS NULL OR (length(final_candidate_sha256) = 64 "
        "AND final_candidate_sha256 NOT GLOB '*[^a-f0-9]*')",
        name="ck_runs_candidate_digest",
    ),
    CheckConstraint(
        "verified = 0 OR (status = 'staged' AND staging = 'staged' "
        "AND source_unchanged = 1 AND final_candidate_sha256 IS NOT NULL "
        "AND container_cleanup = 'removed')",
        name="ck_runs_verified_evidence",
    ),
    CheckConstraint(
        "container_cleanup IN ('not_run', 'removed', 'failed')",
        name="ck_runs_cleanup",
    ),
    CheckConstraint(
        "usage_status IN ('not_run', 'known', 'unknown') AND "
        "((provider_request_count = 0 AND usage_status = 'not_run' "
        "AND input_tokens IS NULL AND output_tokens IS NULL) OR "
        "(provider_request_count > 0 AND usage_status = 'known' "
        "AND input_tokens IS NOT NULL AND output_tokens IS NOT NULL) OR "
        "(provider_request_count > 0 AND usage_status = 'unknown' "
        "AND input_tokens IS NULL AND output_tokens IS NULL))",
        name="ck_runs_usage",
    ),
    CheckConstraint(
        "(input_tokens IS NULL OR input_tokens BETWEEN 0 AND 9223372036854775807) "
        "AND (output_tokens IS NULL OR output_tokens BETWEEN 0 AND 9223372036854775807)",
        name="ck_runs_token_bounds",
    ),
    CheckConstraint("estimated_cost_usd IS NULL", name="ck_runs_cost_unknown"),
    CheckConstraint("max_requests BETWEEN 1 AND 4", name="ck_runs_request_budget"),
    CheckConstraint("max_input_tokens BETWEEN 1 AND 32000", name="ck_runs_input_budget"),
    CheckConstraint("max_output_tokens BETWEEN 16 AND 8000", name="ck_runs_output_budget"),
    CheckConstraint("repair_enabled IN (0, 1)", name="ck_runs_repair_enabled"),
    CheckConstraint(
        "max_repairs BETWEEN 0 AND 2 AND repair_attempts BETWEEN 0 AND max_repairs",
        name="ck_runs_repair_budget",
    ),
    CheckConstraint("max_wall_seconds BETWEEN 1 AND 300", name="ck_runs_wall_budget"),
    PrimaryKeyConstraint("run_id", name="pk_runs"),
)

Index("ix_runs_recorded_at_run_id", runs.c.recorded_at.desc(), runs.c.run_id.desc())
Index("ix_runs_status", runs.c.status)
