"""Alembic environment accepting only the trusted persistence connection."""

from alembic import context


def run_migrations_offline() -> None:
    raise RuntimeError("offline_migrations_disabled")


def run_migrations_online() -> None:
    connection = context.config.attributes.get("connection")
    if connection is None:
        raise RuntimeError("trusted_storage_connection_required")
    context.configure(connection=connection, target_metadata=None, transactional_ddl=True)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
