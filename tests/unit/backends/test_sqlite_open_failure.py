"""Opening an embedded database can fail, and the process must still be able to exit.

The first open writes the schema, so it fails when another process holds the write lock for
longer than the busy timeout. Each aiosqlite connection runs a non-daemon thread, which keeps
the interpreter alive until the connection is closed.
"""

from __future__ import annotations

import contextlib
import sqlite3
import threading
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.backends.sqlite_queue import SqliteEventBus
from code_atlas.search.ratelimit import SqliteRateLimiter

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("backend", [SqliteEventBus, SqliteGraphClient])
async def test_a_failed_open_leaves_no_thread_and_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: type[SqliteEventBus | SqliteGraphClient]
) -> None:
    path = tmp_path / "x.sqlite3"
    real_connect = aiosqlite.connect
    monkeypatch.setattr(aiosqlite, "connect", lambda p: real_connect(p, timeout=0.05))
    threads = set(threading.enumerate())
    client = backend(path)

    with contextlib.closing(sqlite3.connect(path)) as other:
        other.execute("PRAGMA journal_mode=WAL")
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(aiosqlite.OperationalError, match="locked"):
            await client.ping()
        # Closing returns just before the thread itself ends.
        for thread in set(threading.enumerate()) - threads:
            thread.join(timeout=5)
        assert set(threading.enumerate()) == threads

    assert await client.ping()
    await client.close()


async def test_a_rate_limiter_that_cannot_open_leaves_no_thread(tmp_path: Path) -> None:
    """It carries on unpaced and tries again later, so each attempt would leave another thread."""
    path = tmp_path / "ratelimit.sqlite3"
    path.write_bytes(b"not a database" * 100)
    threads = set(threading.enumerate())

    with pytest.raises(aiosqlite.DatabaseError):
        await SqliteRateLimiter(path)._get_conn()

    for thread in set(threading.enumerate()) - threads:
        thread.join(timeout=5)
    assert set(threading.enumerate()) == threads
