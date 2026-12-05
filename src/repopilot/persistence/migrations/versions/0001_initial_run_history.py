"""Create the single finalized workflow run-history table."""

import sqlalchemy as sa
from alembic import op

revision = "0001_run_history"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "runs",
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("recorded_at", sa.String(length=40), nullable=False),
        sa.Column("mode", sa.String(length=8), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("reason", sa.String(length=64), nullable=False),
        sa.Column("failure_code", sa.String(length=64), nullable=True),
        sa.Column("provider", sa.String(length=16), nullable=True),
        sa.Column("model", sa.String(length=100), nullable=True),
        sa.Column("provider_contacted", sa.Boolean(), nullable=False),
        sa.Column("provider_request_count", sa.Integer(), nullable=False),
        sa.Column("source_path", sa.String(length=256), nullable=False),
        sa.Column("repository_identity", sa.String(length=71), nullable=True),
        sa.Column("verification", sa.String(length=32), nullable=False),
        sa.Column("proposal_status", sa.String(length=16), nullable=False),
        sa.Column("staging", sa.String(length=16), nullable=False),
        sa.Column("verified", sa.Boolean(), nullable=False),
        sa.Column("source_unchanged", sa.Boolean(), nullable=True),
        sa.Column("final_candidate_sha256", sa.String(length=64), nullable=True),
        sa.Column("container_cleanup", sa.String(length=16), nullable=False),
        sa.Column("usage_status", sa.String(length=8), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("estimated_cost_usd", sa.Float(), nullable=True),
        sa.Column("max_requests", sa.Integer(), nullable=False),
        sa.Column("max_input_tokens", sa.Integer(), nullable=False),
        sa.Column("max_output_tokens", sa.Integer(), nullable=False),
        sa.Column("repair_enabled", sa.Boolean(), nullable=False),
        sa.Column("max_repairs", sa.Integer(), nullable=False),
        sa.Column("repair_attempts", sa.Integer(), nullable=False),
        sa.Column("max_wall_seconds", sa.Integer(), nullable=False),
        sa.CheckConstraint(
            "length(run_id) = 36 "
            "AND substr(run_id, 9, 1) = '-' AND substr(run_id, 14, 1) = '-' "
            "AND substr(run_id, 19, 1) = '-' AND substr(run_id, 24, 1) = '-' "
            "AND length(replace(run_id, '-', '')) = 32 "
            "AND length(run_id) - length(replace(run_id, '-', '')) = 4 "
            "AND replace(run_id, '-', '') NOT GLOB '*[^0-9a-f]*'",
            name="ck_runs_uuid",
        ),
        sa.CheckConstraint(
            "length(recorded_at) = 32 AND recorded_at GLOB "
            "'[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T"
            "[0-9][0-9]:[0-9][0-9]:[0-9][0-9].[0-9][0-9][0-9][0-9][0-9][0-9]+00:00'",
            name="ck_runs_utc",
        ),
        sa.CheckConstraint("mode IN ('dry_run', 'execute')", name="ck_runs_mode"),
        sa.CheckConstraint(
            "status IN ('dry_run', 'blocked', 'cancelled', 'provider_failed', "
            "'proposal_rejected', 'staging_failed', 'budget_exhausted', 'staged', "
            "'verification_failed')",
            name="ck_runs_status",
        ),
        sa.CheckConstraint(
            "length(reason) BETWEEN 1 AND 64 AND substr(reason, 1, 1) GLOB '[a-z]' "
            "AND reason NOT GLOB '*[^a-z0-9_.-]*'",
            name="ck_runs_reason",
        ),
        sa.CheckConstraint(
            "failure_code IS NULL OR (length(failure_code) BETWEEN 1 AND 64 "
            "AND substr(failure_code, 1, 1) GLOB '[a-z]' "
            "AND failure_code NOT GLOB '*[^a-z0-9_.-]*')",
            name="ck_runs_failure_code",
        ),
        sa.CheckConstraint("provider IS NULL OR provider = 'openai'", name="ck_runs_provider"),
        sa.CheckConstraint(
            "(provider IS NULL AND model IS NULL) OR "
            "(provider = 'openai' AND model IS NOT NULL AND length(model) BETWEEN 2 AND 100 "
            "AND model NOT GLOB '*[^A-Za-z0-9._-]*' "
            "AND (model GLOB 'gpt-[A-Za-z0-9]*' OR model GLOB 'o[1-9][A-Za-z0-9]*'))",
            name="ck_runs_provider_model",
        ),
        sa.CheckConstraint(
            "provider_contacted IN (0, 1) AND provider_contacted = (provider_request_count > 0) "
            "AND provider_request_count BETWEEN 0 AND max_requests "
            "AND max_requests BETWEEN 1 AND 4",
            name="ck_runs_provider_contact",
        ),
        sa.CheckConstraint(
            "mode != 'dry_run' OR provider_contacted = 0",
            name="ck_runs_dry_run_no_contact",
        ),
        sa.CheckConstraint(
            "length(source_path) BETWEEN 8 AND 256 AND source_path GLOB 'src/*.py' "
            "AND source_path NOT GLOB '*[^A-Za-z0-9_./-]*' AND instr(source_path, '..') = 0 "
            "AND instr(source_path, '//') = 0 AND instr(source_path, char(92)) = 0 "
            "AND lower(source_path) NOT LIKE '%/private/%' "
            "AND lower(source_path) NOT LIKE '%/private_oracles/%' "
            "AND lower(source_path) NOT LIKE '%/oracle_private/%'",
            name="ck_runs_source_path",
        ),
        sa.CheckConstraint(
            "repository_identity IS NULL OR (substr(repository_identity, 1, 7) = 'sha256:' "
            "AND substr(repository_identity, 8) NOT GLOB '*[^a-f0-9]*' "
            "AND length(repository_identity) = 71)",
            name="ck_runs_repository_identity",
        ),
        sa.CheckConstraint(
            "verification IN ('not_requested', 'not_run', 'sandbox_unavailable', 'passed', "
            "'failed', 'incomplete', 'timed_out', 'cancelled')",
            name="ck_runs_verification",
        ),
        sa.CheckConstraint(
            "proposal_status IN ('not_run', 'proposed', 'rejected')",
            name="ck_runs_proposal_status",
        ),
        sa.CheckConstraint(
            "staging IN ('not_run', 'staged', 'failed', 'partial')", name="ck_runs_staging"
        ),
        sa.CheckConstraint(
            "verified IN (0, 1) AND verified = (verification = 'passed')",
            name="ck_runs_verified",
        ),
        sa.CheckConstraint(
            "source_unchanged IS NULL OR source_unchanged IN (0, 1)",
            name="ck_runs_source_integrity",
        ),
        sa.CheckConstraint(
            "final_candidate_sha256 IS NULL OR (length(final_candidate_sha256) = 64 "
            "AND final_candidate_sha256 NOT GLOB '*[^a-f0-9]*')",
            name="ck_runs_candidate_digest",
        ),
        sa.CheckConstraint(
            "verified = 0 OR (status = 'staged' AND staging = 'staged' "
            "AND source_unchanged = 1 AND final_candidate_sha256 IS NOT NULL "
            "AND container_cleanup = 'removed')",
            name="ck_runs_verified_evidence",
        ),
        sa.CheckConstraint(
            "container_cleanup IN ('not_run', 'removed', 'failed')",
            name="ck_runs_cleanup",
        ),
        sa.CheckConstraint(
            "usage_status IN ('not_run', 'known', 'unknown') AND "
            "((provider_request_count = 0 AND usage_status = 'not_run' "
            "AND input_tokens IS NULL AND output_tokens IS NULL) OR "
            "(provider_request_count > 0 AND usage_status = 'known' "
            "AND input_tokens IS NOT NULL AND output_tokens IS NOT NULL) OR "
            "(provider_request_count > 0 AND usage_status = 'unknown' "
            "AND input_tokens IS NULL AND output_tokens IS NULL))",
            name="ck_runs_usage",
        ),
        sa.CheckConstraint(
            "(input_tokens IS NULL OR input_tokens BETWEEN 0 AND 9223372036854775807) "
            "AND (output_tokens IS NULL OR output_tokens BETWEEN 0 AND 9223372036854775807)",
            name="ck_runs_token_bounds",
        ),
        sa.CheckConstraint("estimated_cost_usd IS NULL", name="ck_runs_cost_unknown"),
        sa.CheckConstraint("max_requests BETWEEN 1 AND 4", name="ck_runs_request_budget"),
        sa.CheckConstraint("max_input_tokens BETWEEN 1 AND 32000", name="ck_runs_input_budget"),
        sa.CheckConstraint("max_output_tokens BETWEEN 16 AND 8000", name="ck_runs_output_budget"),
        sa.CheckConstraint("repair_enabled IN (0, 1)", name="ck_runs_repair_enabled"),
        sa.CheckConstraint(
            "max_repairs BETWEEN 0 AND 2 AND repair_attempts BETWEEN 0 AND max_repairs",
            name="ck_runs_repair_budget",
        ),
        sa.CheckConstraint("max_wall_seconds BETWEEN 1 AND 300", name="ck_runs_wall_budget"),
        sa.PrimaryKeyConstraint("run_id", name="pk_runs"),
    )
    op.create_index(
        "ix_runs_recorded_at_run_id",
        "runs",
        [sa.text("recorded_at DESC"), sa.text("run_id DESC")],
        unique=False,
    )
    op.create_index("ix_runs_status", "runs", ["status"], unique=False)


def downgrade() -> None:
    raise RuntimeError("destructive_migration_disabled")
