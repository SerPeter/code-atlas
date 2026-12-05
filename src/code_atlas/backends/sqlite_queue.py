"""SQLite-backed event bus — in-process fallback for the Valkey/Redis event queue.

Matches :class:`code_atlas.events.EventBus`'s public interface (same method
signatures and return shapes) so :mod:`code_atlas.indexing.consumers` and
:mod:`code_atlas.indexing.daemon` need no changes beyond what they're handed
at construction time.

Two tables model a real redelivery/PEL (pending-entries-list) queue, not a
plain FIFO: ``messages`` holds published payloads; ``deliveries`` records,
per ``(topic, group, consumer)``, which messages have been claimed and
whether they've been acked. A third ``groups`` table tracks which consumer
groups have been created, so :meth:`SqliteEventBus.stream_group_info`
matches ``EventBus``'s "unknown group reports zero backlog" behavior.

Message ids are ``b"<rowid>-0"`` — the ``"<int>-<int>"`` byte-string shape
:func:`code_atlas.indexing.consumers._stream_id_key` parses for newest-wins
dedup.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Self

import aiosqlite

from code_atlas.events import ConsumerGroupMissingError, Event, StreamGroupInfo, Topic, encode_event
from code_atlas.telemetry import get_tracer

# Same span names the Valkey ``EventBus`` emits (``events.py``), deliberately: a trace
# should not change shape because a deployment chose the embedded queue.
_tracer = get_tracer(__name__)

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import AsyncIterator
    from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    payload BLOB NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_messages_topic ON messages(topic);

CREATE TABLE IF NOT EXISTS deliveries (
    message_id INTEGER NOT NULL,
    topic TEXT NOT NULL,
    grp TEXT NOT NULL,
    consumer TEXT NOT NULL,
    delivered_at REAL NOT NULL,
    acked_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_deliveries_message_group ON deliveries(message_id, topic, grp);
CREATE INDEX IF NOT EXISTS ix_deliveries_consumer_pending ON deliveries(topic, grp, consumer, acked_at);
CREATE INDEX IF NOT EXISTS ix_deliveries_group_message ON deliveries(topic, grp, message_id);

CREATE TABLE IF NOT EXISTS groups (
    topic TEXT NOT NULL,
    grp TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (topic, grp)
);

-- Single-row-per-project indexer lease, mirroring EventBus. The embedded backend is a
-- fallback, not a toy: two processes can point at the same graph.sqlite3 just as easily
-- as at the same Memgraph, so it needs the same invariant.
CREATE TABLE IF NOT EXISTS leases (
    name TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    expires_at REAL NOT NULL
);
"""

_POLL_INTERVAL_S = 0.1

# What a group has not been handed yet: everything past its newest delivery. Nothing trims
# the queue, so probing each message for a delivery row would cost more with every event
# ever published.
#
# It is only correct while a group's deliveries have no hole behind the newest one, because
# a message in a hole would never be delivered. Three things keep that true:
#   * ids commit in order, also across processes: AUTOINCREMENT draws them under the
#     file's one write lock, which is held to the commit, and never reuses a flushed one;
#   * a claim takes the lowest undelivered ids, as one run, and records all or none;
#   * a delivery row is never deleted on its own. Reclaim and ack update it, and ``flush``
#     removes every message along with it.
# Parameters: topic, topic, group.
_UNDELIVERED = """
    FROM messages m
    WHERE m.topic = ?
      AND m.id > COALESCE((SELECT MAX(d.message_id) FROM deliveries d WHERE d.topic = ? AND d.grp = ?), 0)
"""


def _parse_msg_id(msg_id: bytes) -> int:
    """Extract the integer rowid from a ``b"<rowid>-0"`` message id."""
    rowid, _, _seq = msg_id.partition(b"-")
    return int(rowid)


class SqliteEventBus:
    """Async SQLite-backed event queue — drop-in fallback for :class:`~code_atlas.events.EventBus`.

    Backed by ``aiosqlite`` in WAL mode. One connection is opened lazily on
    first use and reused for the bus's lifetime.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._connect_lock = asyncio.Lock()
        # Held by every writer, through `_write_transaction`.
        self._write_lock = asyncio.Lock()

    async def _get_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            async with self._connect_lock:
                if self._conn is None:
                    self._db_path.parent.mkdir(parents=True, exist_ok=True)
                    conn = await aiosqlite.connect(self._db_path)
                    try:
                        await conn.execute("PRAGMA journal_mode=WAL")
                        await conn.execute("PRAGMA synchronous=NORMAL")
                        await conn.executescript(_SCHEMA)
                        await conn.commit()
                    except BaseException:
                        # Its thread would outlive us, and the process could never exit.
                        await conn.close()
                        raise
                    self._conn = conn
        assert self._conn is not None
        return self._conn

    @asynccontextmanager
    async def _write_transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Give one writer the connection's only transaction: commit at the end, or roll back.

        Exclusive even for a lone statement, because commit and rollback act on the
        connection: another coroutine's commit would save this one's half-written rows, and
        its rollback would discard a row this one is about to report as published. It also
        makes select-then-write sequences atomic, so two claimers cannot take one message.

        The lock covers this process. ``BEGIN IMMEDIATE`` covers the others, by taking the
        file's write lock before the first read rather than at the first write.

        Rolls back on cancellation too, or the next writer's commit would save the leftovers.
        Never wait for anything but the database inside it: publishers queue behind it. The
        lock is not reentrant.
        """
        conn = await self._get_conn()
        async with self._write_lock:
            try:
                await conn.execute("BEGIN IMMEDIATE")
                yield conn
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    async def _read(self, sql: str, parameters: tuple[Any, ...]) -> list[sqlite3.Row]:
        """Run a query to its end in one trip to the connection's thread.

        For every SELECT. Executed and fetched in two trips, it leaves a half-read statement
        on the connection in between, or for longer if its caller is cancelled there, and that
        pins the snapshot it started from. If another process commits meanwhile, the next write
        here fails at once with "database is locked" (``SQLITE_BUSY_SNAPSHOT``), which the busy
        timeout does not wait out.
        """
        conn = await self._get_conn()
        return list(await conn.execute_fetchall(sql, parameters))

    async def ping(self) -> bool:
        """Health check — returns True if the local database is reachable."""
        conn = await self._get_conn()
        await conn.execute("SELECT 1")
        return True

    async def ensure_group(self, topic: Topic, group: str) -> None:
        """Idempotently register a consumer group."""
        async with self._write_transaction() as conn:
            await conn.execute(
                "INSERT OR IGNORE INTO groups (topic, grp, created_at) VALUES (?, ?, ?)",
                (topic.value, group, time.time()),
            )

    async def publish(self, topic: Topic, event: Event) -> bytes:
        """Publish an event. Returns the message ID (``b"<rowid>-0"``)."""
        with _tracer.start_as_current_span("eventbus.publish", attributes={"topic": topic.value}):
            async with self._write_transaction() as conn:
                payload = encode_event(event)[b"data"]
                cur = await conn.execute(
                    "INSERT INTO messages (topic, payload, created_at) VALUES (?, ?, ?)",
                    (topic.value, payload, time.time()),
                )
                rowid = cur.lastrowid
                await cur.close()
                return f"{rowid}-0".encode()

    async def publish_many(self, topic: Topic, events: list[Event]) -> list[bytes]:
        """Publish multiple events in a single transaction."""
        if not events:
            return []
        with _tracer.start_as_current_span(
            "eventbus.publish_many", attributes={"topic": topic.value, "count": len(events)}
        ):
            async with self._write_transaction() as conn:
                now = time.time()
                # One statement, because every other writer waits for the whole batch. A
                # generator, so the encoding happens on the connection's thread.
                await conn.executemany(
                    "INSERT INTO messages (topic, payload, created_at) VALUES (?, ?, ?)",
                    ((topic.value, encode_event(event)[b"data"], now) for event in events),
                )
                # `executemany` reports no ids. They are the last ones in the table, in
                # order, because this transaction has held the write lock since before the first.
                last = (await self._read("SELECT MAX(id) FROM messages", ()))[0][0]
                return [f"{rowid}-0".encode() for rowid in range(last - len(events) + 1, last + 1)]

    async def _claim_new_messages(
        self, topic: Topic, group: str, consumer: str, count: int
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        """Atomically select undelivered messages for (topic, group) and record delivery."""
        # Checked before claiming, not after: without it an unregistered group would be
        # handed every message and recorded as its deliveries, a group no ensure_group made.
        await self._require_group(topic, group)
        # An idle reader gets here ten times a second. Looking first keeps it off the write
        # lock, so it neither holds up a publish nor fails while another process is writing.
        if not await self._read(f"SELECT 1 {_UNDELIVERED} LIMIT 1", (topic.value, topic.value, group)):
            return []
        async with self._write_transaction() as conn:
            rows = await self._read(
                f"SELECT m.id, m.payload {_UNDELIVERED} ORDER BY m.id LIMIT ?",
                (topic.value, topic.value, group, count),
            )
            if not rows:
                return []
            now = time.time()
            await conn.executemany(
                "INSERT INTO deliveries (message_id, topic, grp, consumer, delivered_at, acked_at) "
                "VALUES (?, ?, ?, ?, ?, NULL)",
                [(row[0], topic.value, group, consumer, now) for row in rows],
            )
        return [(f"{row[0]}-0".encode(), {b"data": row[1]}) for row in rows]

    async def read_batch(
        self,
        topic: Topic,
        group: str,
        consumer: str,
        *,
        count: int = 10,
        block_ms: int = 2000,
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        """Claim a batch of undelivered messages, polling until *block_ms* elapses.

        SQLite has no server-side blocking read, so this polls every
        ``_POLL_INTERVAL_S`` up to *block_ms*, returning an empty list if
        nothing arrives in time. Returns the same shape as ``EventBus.read_batch``.
        """
        deadline = time.monotonic() + block_ms / 1000
        # Spans the poll wait as well as the claim, matching the Valkey side where the
        # equivalent span covers a blocking XREADGROUP. Both are deliberate pacing
        # rather than work, and a benchmark accounts for them on that line.
        with _tracer.start_as_current_span(
            "eventbus.read_batch",
            attributes={"topic": topic.value, "group": group, "consumer": consumer},
        ):
            while True:
                rows = await self._claim_new_messages(topic, group, consumer, count)
                if rows:
                    return rows
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                await asyncio.sleep(min(_POLL_INTERVAL_S, remaining))

    async def read_pending(
        self,
        topic: Topic,
        group: str,
        consumer: str,
        *,
        count: int = 10,
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        """Replay this consumer's un-acked deliveries (the PEL) — survives a process restart."""
        with _tracer.start_as_current_span(
            "eventbus.read_pending", attributes={"topic": topic.value, "group": group, "consumer": consumer}
        ):
            rows = await self._read(
                """
                SELECT m.id, m.payload FROM deliveries d
                JOIN messages m ON m.id = d.message_id
                WHERE d.topic = ? AND d.grp = ? AND d.consumer = ? AND d.acked_at IS NULL
                ORDER BY m.id
                LIMIT ?
                """,
                (topic.value, group, consumer, count),
            )
            if not rows:
                await self._require_group(topic, group)
            return [(f"{row[0]}-0".encode(), {b"data": row[1]}) for row in rows]

    async def _require_group(self, topic: Topic, group: str) -> None:
        """Raise :class:`ConsumerGroupMissingError` unless *group* was registered by ``ensure_group``.

        The same answer Valkey gives (``NOGROUP``), because this bus has the same registry:
        the ``groups`` table.
        """
        if not await self._read("SELECT 1 FROM groups WHERE topic = ? AND grp = ?", (topic.value, group)):
            raise ConsumerGroupMissingError(topic, group)

    async def ack(self, topic: Topic, group: str, *msg_ids: bytes) -> int:
        """Acknowledge messages after successful processing. Returns the count acked."""
        if not msg_ids:
            return 0
        async with self._write_transaction() as conn:
            rowids = [_parse_msg_id(mid) for mid in msg_ids]
            placeholders = ",".join("?" * len(rowids))
            cur = await conn.execute(
                f"UPDATE deliveries SET acked_at = ? WHERE topic = ? AND grp = ? "
                f"AND acked_at IS NULL AND message_id IN ({placeholders})",
                (time.time(), topic.value, group, *rowids),
            )
            count = cur.rowcount
            await cur.close()
            return count

    async def reclaim_abandoned(
        self,
        topic: Topic,
        group: str,
        consumer: str,
        *,
        min_idle_ms: int,
        count: int = 10,
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        """Take over deliveries a dead consumer left pending. Mirrors ``EventBus``."""
        with _tracer.start_as_current_span(
            "eventbus.reclaim_abandoned", attributes={"topic": topic.value, "group": group, "consumer": consumer}
        ):
            async with self._write_transaction() as conn:
                cutoff = time.time() - (min_idle_ms / 1000.0)
                rows = await self._read(
                    "SELECT d.message_id, m.payload FROM deliveries d JOIN messages m ON m.id = d.message_id "
                    "WHERE d.topic = ? AND d.grp = ? AND d.acked_at IS NULL AND d.consumer <> ? "
                    "AND d.delivered_at <= ? ORDER BY d.message_id LIMIT ?",
                    (topic.value, group, consumer, cutoff, count),
                )
                if not rows:
                    return []
                ids = [r[0] for r in rows]
                placeholders = ",".join("?" * len(ids))
                await conn.execute(
                    f"UPDATE deliveries SET consumer = ?, delivered_at = ? WHERE topic = ? AND grp = ? "
                    f"AND message_id IN ({placeholders})",
                    (consumer, time.time(), topic.value, group, *ids),
                )
                return [(f"{r[0]}-0".encode(), {b"data": r[1]}) for r in rows]

    # -- Indexer lease ---------------------------------------------------------

    _LEASE_NAME = "indexer"

    async def consumer_registrations(self, topic: Topic, group: str) -> list[tuple[str, int, int]]:
        """``(name, pending, idle_ms)`` per consumer, derived from delivery rows."""
        rows = await self._read(
            "SELECT consumer, SUM(acked_at IS NULL), MAX(delivered_at) FROM deliveries "
            "WHERE topic = ? AND grp = ? GROUP BY consumer",
            (topic.value, group),
        )
        now = time.time()
        return [
            (str(name), int(pending or 0), int(max(0.0, now - (seen or now)) * 1000)) for name, pending, seen in rows
        ]

    async def drop_consumer(self, topic: Topic, group: str, consumer: str) -> int:
        """No-op — this backend has no registration to leak.

        A consumer name here is a column on per-message delivery rows, not a standing
        registration, so it is bounded by the stream and disappears with it. Deleting
        those rows would be actively wrong: ``_claim_new_messages`` starts after the group's
        newest delivery, so pruning acked rows could move that point back and redeliver
        messages the consumer had already finished.
        """
        _ = (topic, group, consumer)
        return 0

    async def acquire_indexer_lease(self, owner: str, ttl_ms: int) -> bool:
        """Take the indexer lease, or return False if a live one is held."""
        async with self._write_transaction() as conn:
            now = time.time()
            await conn.execute("DELETE FROM leases WHERE name = ? AND expires_at <= ?", (self._LEASE_NAME, now))
            try:
                await conn.execute(
                    "INSERT INTO leases(name, owner, expires_at) VALUES (?, ?, ?)",
                    (self._LEASE_NAME, owner, now + ttl_ms / 1000.0),
                )
            except aiosqlite.IntegrityError:
                await conn.rollback()
                return False
            return True

    async def force_acquire_indexer_lease(self, owner: str, ttl_ms: int) -> bool:
        """Take the lease out from under whoever holds it. See EventBus for why."""
        async with self._write_transaction() as conn:
            await conn.execute(
                "INSERT INTO leases(name, owner, expires_at) VALUES (?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET owner = excluded.owner, expires_at = excluded.expires_at",
                (self._LEASE_NAME, owner, time.time() + ttl_ms / 1000.0),
            )
            return True

    async def renew_indexer_lease(self, owner: str, ttl_ms: int) -> bool:
        async with self._write_transaction() as conn:
            cur = await conn.execute(
                "UPDATE leases SET expires_at = ? WHERE name = ? AND owner = ?",
                (time.time() + ttl_ms / 1000.0, self._LEASE_NAME, owner),
            )
            changed = cur.rowcount
            await cur.close()
            return changed > 0

    async def release_indexer_lease(self, owner: str) -> bool:
        async with self._write_transaction() as conn:
            cur = await conn.execute("DELETE FROM leases WHERE name = ? AND owner = ?", (self._LEASE_NAME, owner))
            changed = cur.rowcount
            await cur.close()
            return changed > 0

    async def read_indexer_lease(self) -> str | None:
        rows = await self._read(
            "SELECT owner FROM leases WHERE name = ? AND expires_at > ?", (self._LEASE_NAME, time.time())
        )
        return rows[0][0] if rows else None

    # A yield request is a second row of the same table. See EventBus for what it is for.
    _YIELD_NAME = "indexer-yield"

    async def request_indexer_yield(self, requester: str, ttl_ms: int) -> None:
        async with self._write_transaction() as conn:
            await conn.execute(
                "INSERT INTO leases(name, owner, expires_at) VALUES (?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET owner = excluded.owner, expires_at = excluded.expires_at",
                (self._YIELD_NAME, requester, time.time() + ttl_ms / 1000.0),
            )

    async def clear_indexer_yield(self, requester: str) -> bool:
        async with self._write_transaction() as conn:
            cur = await conn.execute("DELETE FROM leases WHERE name = ? AND owner = ?", (self._YIELD_NAME, requester))
            changed = cur.rowcount
            await cur.close()
            return changed > 0

    async def read_indexer_yield(self) -> str | None:
        rows = await self._read(
            "SELECT owner FROM leases WHERE name = ? AND expires_at > ?", (self._YIELD_NAME, time.time())
        )
        return rows[0][0] if rows else None

    async def stream_group_info(self, topic: Topic, group: str) -> StreamGroupInfo:
        """Return pending + lag counts for a consumer group.

        Returns ``{"pending": 0, "lag": 0}`` if the group was never
        registered via ``ensure_group`` (a missing group genuinely has no
        backlog).
        """
        if not await self._read("SELECT 1 FROM groups WHERE topic = ? AND grp = ?", (topic.value, group)):
            return {"pending": 0, "lag": 0}

        rows = await self._read(
            "SELECT COUNT(*) FROM deliveries WHERE topic = ? AND grp = ? AND acked_at IS NULL",
            (topic.value, group),
        )
        pending = int(rows[0][0])

        rows = await self._read(f"SELECT COUNT(*) {_UNDELIVERED}", (topic.value, topic.value, group))
        lag = int(rows[0][0])
        return {"pending": pending, "lag": lag}

    async def stream_group_info_multi(self, queries: list[tuple[Topic, str]]) -> list[StreamGroupInfo]:
        """Return pending + lag counts for multiple consumer groups."""
        return [await self.stream_group_info(topic, group) for topic, group in queries]

    async def flush(self) -> None:
        """Clear all messages and deliveries for a full reindex. Consumer group registrations survive."""
        async with self._write_transaction() as conn:
            await conn.execute("DELETE FROM deliveries")
            await conn.execute("DELETE FROM messages")

    async def delete_project_queue(self) -> int | None:
        """Leave the queue untouched and return ``None``: this file cannot be split by project.

        The embedded queue is one file per data directory, and its tables have no project
        column. Every project indexed from that checkout shares it -- a monorepo's root and
        all its sub-projects publish into the same streams under the root's lease -- so no
        subset of its rows belongs to one project. And the file of any *other* checkout's
        project is that checkout's ``.atlas/queue.sqlite3``, not this one. Deleting rows
        here would destroy work queued for projects that are not being removed.
        """
        return None

    async def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close on the way out, including on an exception.

        The point is that closing stops being something each caller has to remember at
        every exit path. It was forgotten on four of them at once -- all four infra
        fixtures called `pytest.skip()` between constructing a client and closing it, so
        every skipped run abandoned a live connection and the resulting ResourceWarning
        was blamed on whichever unrelated test the GC happened to interrupt.
        """
        await self.close()

    async def _debug_pending_count(self, topic: Topic, group: str) -> int:
        """Test helper — count un-acked deliveries for (topic, group) across all consumers."""
        rows = await self._read(
            "SELECT COUNT(*) FROM deliveries WHERE topic = ? AND grp = ? AND acked_at IS NULL",
            (topic.value, group),
        )
        return int(rows[0][0])
