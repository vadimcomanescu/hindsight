"""Verify native PostgreSQL search_vector rebuilds when the configured FTS language changes."""

from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text

from hindsight_api.config import clear_config_cache
from hindsight_api.migrations import _ensure_native_search_vector_language


def _column_comment(conn, schema: str) -> str | None:
    return conn.execute(
        text(
            """
            SELECT col_description(c.oid, a.attnum)
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_attribute a ON a.attrelid = c.oid AND a.attname = 'search_vector'
            WHERE n.nspname = :schema AND c.relname = 'memory_units'
            """
        ),
        {"schema": schema},
    ).scalar()


@pytest.mark.asyncio
async def test_ensure_native_search_vector_language_rebuilds_existing_rows_and_is_idempotent(pg0_db_url, monkeypatch):
    schema = f"sv_lang_{uuid4().hex[:8]}"
    engine = create_engine(pg0_db_url)
    try:
        with engine.connect() as conn:
            conn.execute(text(f"CREATE SCHEMA {schema}"))
            conn.execute(
                text(
                    f"""
                    CREATE TABLE {schema}.memory_units (
                        id uuid primary key,
                        fact_type text not null,
                        text text not null,
                        context text,
                        text_signals text,
                        search_vector tsvector
                    )
                    """
                )
            )
            # Row previously indexed with the default 'english' config fails Italian stemming queries.
            conn.execute(
                text(
                    f"""
                    INSERT INTO {schema}.memory_units (id, fact_type, text, context, text_signals, search_vector)
                    VALUES (:id, 'world', 'Le fatture dei fornitori sono pagate', NULL, NULL,
                            to_tsvector('english', 'Le fatture dei fornitori sono pagate'))
                    """
                ),
                {"id": str(uuid4())},
            )
            conn.commit()

            before_match = conn.execute(
                text(f"SELECT search_vector @@ to_tsquery('italian', 'fattura & fornitore') FROM {schema}.memory_units")
            ).scalar()
            assert before_match is False

            monkeypatch.setenv("HINDSIGHT_API_TEXT_SEARCH_EXTENSION", "native")
            monkeypatch.setenv("HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE", "italian")
            clear_config_cache()
            try:
                _ensure_native_search_vector_language(conn, schema)
                assert _column_comment(conn, schema) == "native_language:italian"

                after_match = conn.execute(
                    text(
                        f"SELECT search_vector @@ to_tsquery('italian', 'fattura & fornitore') "
                        f"FROM {schema}.memory_units"
                    )
                ).scalar()
                assert after_match is True

                # Second call with the same language must be a no-op (marker already matches).
                conn.execute(
                    text(
                        f"UPDATE {schema}.memory_units "
                        f"SET search_vector = to_tsvector('simple', 'sentinel_marker_token')"
                    )
                )
                conn.commit()
                _ensure_native_search_vector_language(conn, schema)
                kept_sentinel = conn.execute(
                    text(
                        f"SELECT search_vector @@ to_tsquery('simple', 'sentinel_marker_token') "
                        f"FROM {schema}.memory_units"
                    )
                ).scalar()
                assert kept_sentinel is True
            finally:
                monkeypatch.delenv("HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE", raising=False)
                clear_config_cache()
    finally:
        with engine.connect() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
            conn.commit()
        engine.dispose()
