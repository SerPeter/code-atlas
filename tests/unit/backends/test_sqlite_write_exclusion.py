"""One connection means one transaction, so writers must not overlap.

``SqliteGraphClient`` runs every coroutine over a single connection, and SQLite's commit
belongs to the connection rather than to whoever asked for it. Three things follow, and
each test below holds one of them still long enough to look at:

* a commit fails outright while another coroutine's ``UPDATE ... RETURNING`` has not been
  read to its end ("cannot commit transaction - SQL statements in progress");
* a commit that succeeds makes another coroutine's half-written rows durable;
* a writer that fails leaves its rows behind for the next writer's commit to save.

The interleaving is forced with events at a chosen statement, so none of this depends on
timing or on the size of the corpus.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from code_atlas.backends import sqlite_graph
from code_atlas.backends.instrumentation import TimedConnection
from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.graph.client import SCHEMA_VERSION
from code_atlas.parsing.ast import ParsedEntity, ParsedRelationship
from code_atlas.parsing.detectors import PropertyEnrichment
from code_atlas.schema import NodeLabel, RelType, Visibility

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

DIM = 8
UID = "proj:mod.fn_0"


def _entity(i: int) -> ParsedEntity:
    return ParsedEntity(
        name=f"fn_{i}",
        qualified_name=f"proj:mod.fn_{i}",
        label=NodeLabel.CALLABLE,
        kind="function",
        line_start=1,
        line_end=2,
        file_path="mod.py",
        visibility=Visibility.PUBLIC,
        content_hash=f"h{i}",
    )


class _PausingConnection(TimedConnection):
    """Runs the first statement containing *marker*, then holds its caller there."""

    def __init__(self, conn: Any, marker: str) -> None:
        super().__init__(conn)
        self._marker = marker
        self.reached = asyncio.Event()
        self.resume = asyncio.Event()

    async def _pause(self, sql: str) -> None:
        if self._marker in sql and not self.reached.is_set():
            self.reached.set()
            await self.resume.wait()

    async def execute(self, sql: str, parameters: Any = None) -> Any:
        cur = await super().execute(sql, parameters)
        await self._pause(sql)
        return cur

    async def executemany(self, sql: str, parameters: Any) -> Any:
        cur = await super().executemany(sql, parameters)
        await self._pause(sql)
        return cur


@pytest.fixture
async def client(tmp_path: Path) -> AsyncIterator[SqliteGraphClient]:
    async with SqliteGraphClient(tmp_path / "g.sqlite3", dimension=DIM) as c:
        await c.ensure_schema()
        await c.merge_project_node("proj")
        await c.upsert_file_entities("proj", "mod.py", [_entity(0)], [])
        yield c


def _pause_at(client: SqliteGraphClient, marker: str) -> _PausingConnection:
    assert client._conn is not None
    paused = _PausingConnection(client._conn, marker)
    client._timed = paused
    return paused


def _committed(client: SqliteGraphClient, sql: str) -> list[Any]:
    """What a second connection sees, which is only what has been committed."""
    with contextlib.closing(sqlite3.connect(client._db_path)) as other:
        return other.execute(sql).fetchall()


async def _let_run(task: asyncio.Task[Any]) -> None:
    """Give *task* every chance to finish; it is still pending if it is being held out."""
    await asyncio.wait({task}, timeout=0.2)


def _enrich(client: SqliteGraphClient) -> Any:
    return client.apply_property_enrichments([PropertyEnrichment(UID, {"enriched": True})])


_UNLOCKED_WRITERS: dict[str, Callable[[SqliteGraphClient], Any]] = {
    "apply_property_enrichments": _enrich,
    "set_batch_file_hashes": lambda c: c.set_batch_file_hashes("proj", {"mod.py": "x"}),
    "merge_package_batch": lambda c: c.merge_package_batch("proj", [("pkg", "pkg", "pkg/__init__.py")]),
}


@pytest.mark.parametrize("other", list(_UNLOCKED_WRITERS))
async def test_a_commit_waits_for_another_writers_open_returning(client: SqliteGraphClient, other: str) -> None:
    """The reported failure: an AST batch commits while an embed write is mid-statement."""
    paused = _pause_at(client, "RETURNING")
    embed = asyncio.create_task(client.write_embeddings_and_hashes([(UID, [0.5] * DIM, "h")], model="m"))
    await paused.reached.wait()

    ast_write = asyncio.create_task(_UNLOCKED_WRITERS[other](client))
    await _let_run(ast_write)
    paused.resume.set()

    await asyncio.gather(embed, ast_write)
    assert await client.read_embed_hashes([UID]) == {UID: ("h", True)}


async def test_a_commit_does_not_save_another_writers_half_finished_work(client: SqliteGraphClient) -> None:
    paused = _pause_at(client, "INSERT INTO nodes")
    upsert = asyncio.create_task(client.upsert_file_entities("proj", "mod.py", [_entity(0), _entity(1)], []))
    await paused.reached.wait()

    other = asyncio.create_task(_enrich(client))
    await _let_run(other)
    half_written = _committed(client, "SELECT uid FROM nodes WHERE uid = 'proj:mod.fn_1'")
    paused.resume.set()
    await asyncio.gather(upsert, other)

    assert half_written == []
    assert _committed(client, "SELECT uid FROM nodes WHERE uid = 'proj:mod.fn_1'")


async def _fail(*_args: Any, **_kwargs: Any) -> None:
    raise sqlite3.OperationalError("disk I/O error")


async def test_a_failed_write_leaves_nothing_for_the_next_commit(
    client: SqliteGraphClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kept, the leftovers defeat the retry of a file that was already indexed.

    The batch deletes the file's edges and then fails before writing them back. If the new
    content hashes are saved all the same, the retry finds nothing modified. It reports no
    entity to embed, and with the relationships unchanged too it skips writing the edges.
    """
    rels = [ParsedRelationship(from_qualified_name=UID, rel_type=RelType.DEFINES, to_name="proj:mod.fn_1")]
    await client.upsert_batch_entities("proj", {"mod.py": ([_entity(0), _entity(1)], rels)})
    edges = "SELECT from_uid, to_uid FROM edges WHERE rel_type = 'DEFINES'"
    assert _committed(client, edges) == [(UID, "proj:mod.fn_1")]

    edited = {"mod.py": ([_entity(0), replace(_entity(1), content_hash="edited")], rels)}
    with monkeypatch.context() as patched:
        patched.setattr(client, "_create_relationships", _fail)
        with pytest.raises(sqlite3.OperationalError):
            await client.upsert_batch_entities("proj", edited, rels_unchanged={"mod.py"})
    await _enrich(client)

    retried = await client.upsert_batch_entities("proj", edited, rels_unchanged={"mod.py"})

    assert retried["mod.py"].modified
    assert _committed(client, edges) == [(UID, "proj:mod.fn_1")]


async def test_the_schema_version_survives_a_failed_first_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with SqliteGraphClient(tmp_path / "fresh.sqlite3", dimension=DIM) as fresh:
        await fresh.ensure_schema()
        monkeypatch.setattr(fresh, "_create_relationships", _fail)
        with pytest.raises(sqlite3.OperationalError):
            await fresh.upsert_batch_entities("proj", {"mod.py": ([_entity(0)], [])})

        assert await fresh.get_schema_version() == SCHEMA_VERSION


async def test_a_writer_cancelled_mid_statement_does_not_block_the_next(client: SqliteGraphClient) -> None:
    paused = _pause_at(client, "RETURNING")
    embed = asyncio.create_task(client.write_embeddings_and_hashes([(UID, [0.5] * DIM, "h")], model="m"))
    await paused.reached.wait()
    embed.cancel()
    with pytest.raises(asyncio.CancelledError):
        await embed

    await _enrich(client)

    assert await client.read_embed_hashes([UID]) == {UID: (None, False)}


def test_every_method_that_commits_is_exclusive() -> None:
    """The lock only works if nobody skips it, and the next writer added is the risk."""
    tree = ast.parse(inspect.getsource(sqlite_graph))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SqliteGraphClient")
    committing, unguarded = 0, []
    for method in (n for n in cls.body if isinstance(n, ast.AsyncFunctionDef)):
        source = ast.unparse(method)
        if ".commit()" not in source:
            continue
        committing += 1
        # Opening the connection happens before anyone else can hold it; the schema
        # helpers run only inside `ensure_schema`, which is exclusive as a whole.
        if method.name == "_get_conn" or method.name.startswith(("_migrate_", "_apply_full_schema", "_ensure_")):
            continue
        if "@_exclusive_write" not in source and "self._write_transaction()" not in source:
            unguarded.append(method.name)

    assert committing > 30, "the scan stopped finding the writers"
    assert unguarded == []
