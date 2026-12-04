"""A side-table write may skip a table that is missing, and nothing else.

``_safe_exec`` and ``_safe_exec_many`` used to swallow every ``OperationalError``. A full
disk is one, and SQLite can answer it by rolling back the whole transaction: the caller
carried on, committed what it wrote afterwards, and reported success for a batch whose
nodes or vectors were gone.

The disk is filled for real, by capping the database at its current size just before the
statement under test.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from code_atlas.backends.instrumentation import TimedConnection
from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.parsing.ast import ParsedEntity
from code_atlas.schema import NodeLabel, Visibility

if TYPE_CHECKING:
    from pathlib import Path

DIM = 768
N = 200


def _entities() -> list[ParsedEntity]:
    return [
        ParsedEntity(
            name=f"fn_{i}",
            qualified_name=f"proj:mod.fn_{i}",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=1,
            line_end=2,
            file_path="mod.py",
            visibility=Visibility.PUBLIC,
            content_hash=f"h{i}",
            docstring=f"word{i} " * 200,
        )
        for i in range(N)
    ]


def _vectors(dim: int = DIM) -> list[tuple[str, list[float], str]]:
    return [(f"proj:mod.fn_{i}", [0.1] * dim, f"hash{i}") for i in range(N)]


class _FullDisk(TimedConnection):
    """Leaves no room for the database to grow once *marker* is about to run."""

    def __init__(self, conn: Any, marker: str) -> None:
        super().__init__(conn)
        self._marker = marker

    async def executemany(self, sql: str, parameters: Any) -> Any:
        if self._marker in sql:
            # SQLite raises a limit below the current size to the current size.
            await self._conn.execute("PRAGMA max_page_count = 1")
        return await super().executemany(sql, parameters)


def _fill_disk_at(client: SqliteGraphClient, marker: str) -> None:
    assert client._conn is not None
    client._timed = _FullDisk(client._conn, marker)


async def test_a_full_disk_fails_the_entity_batch(tmp_path: Path) -> None:
    async with SqliteGraphClient(tmp_path / "g.sqlite3", dimension=DIM) as client:
        await client.ensure_schema()
        _fill_disk_at(client, "INSERT INTO text_callable")

        with pytest.raises(aiosqlite.OperationalError, match="full"):
            await client.upsert_batch_entities("proj", {"mod.py": (_entities(), [])})


async def test_a_full_disk_fails_the_vector_batch(tmp_path: Path) -> None:
    """vec0 hides the cause: its message and its error code are both generic."""
    async with SqliteGraphClient(tmp_path / "g.sqlite3", dimension=DIM) as client:
        await client.ensure_schema()
        await client.upsert_batch_entities("proj", {"mod.py": (_entities(), [])})
        _fill_disk_at(client, "INSERT INTO vec_callable")

        with pytest.raises(aiosqlite.OperationalError, match="sqlite-vec"):
            await client.write_embeddings_and_hashes(_vectors(), model="m")


async def test_a_full_disk_does_not_mark_the_text_index_as_rebuilt(tmp_path: Path) -> None:
    db = tmp_path / "g.sqlite3"
    async with SqliteGraphClient(db, dimension=DIM) as client:
        await client.ensure_schema()
        await client.upsert_batch_entities("proj", {"mod.py": (_entities(), [])})
        conn = await client._get_conn()
        await conn.execute("DELETE FROM meta WHERE key = 'fts_key'")
        await conn.commit()
        _fill_disk_at(client, "INSERT INTO text_callable")

        with pytest.raises(aiosqlite.OperationalError, match="full"):
            await client.ensure_schema()

    async with aiosqlite.connect(db) as other:
        rows = await other.execute_fetchall("SELECT value FROM meta WHERE key = 'fts_key'")
    assert list(rows) == []


async def test_entities_can_still_be_written_before_the_schema_exists(tmp_path: Path) -> None:
    async with SqliteGraphClient(tmp_path / "g.sqlite3", dimension=DIM) as client:
        await client.upsert_batch_entities("proj", {"mod.py": (_entities(), [])})

        assert await client.count_entities("proj") == N


@pytest.mark.parametrize(("old", "new"), [(16, 10), (10, 16)], ids=["bit-to-float", "float-to-bit"])
async def test_a_new_dimension_does_not_stop_the_schema_from_opening(tmp_path: Path, old: int, new: int) -> None:
    """The rebuild meets vectors of the old size before anything has cleared them.

    ``ensure_schema`` runs ahead of the model check, so raising here would also block
    ``atlas index --reset-embeddings``, the command that fixes it.
    """
    db = tmp_path / "g.sqlite3"
    async with SqliteGraphClient(db, dimension=old) as client:
        await client.ensure_schema()
        await client.upsert_batch_entities("proj", {"mod.py": (_entities(), [])})
        await client.write_embeddings_and_hashes(_vectors(old), model="m")

    async with SqliteGraphClient(db, dimension=new) as client:
        await client.ensure_schema()
        assert await client.count_entities("proj") == N
