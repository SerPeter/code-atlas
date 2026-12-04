"""One connection means one transaction, so the queue's writers must not overlap.

``SqliteEventBus`` runs every coroutine over a single connection, and commit and rollback
act on the connection rather than on whoever asked for them. So without exclusion one
coroutine's commit saves another's half-written rows, and one coroutine's rollback discards
a row another has published and is about to report as stored.

The interleaving is forced with events at a chosen statement, so none of this depends on
timing.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import json
import random
import re
import sqlite3
from typing import TYPE_CHECKING, Any

import pytest

from code_atlas.backends import sqlite_queue
from code_atlas.backends.sqlite_queue import SqliteEventBus
from code_atlas.events import FileChanged, Topic

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

TOPIC = Topic.FILE_CHANGED
GROUP = "ast"


def _event(path: str) -> FileChanged:
    return FileChanged(path=path, change_type="modified")


class _PausingConnection:
    """Runs the first statement containing *marker*, then holds its caller there."""

    def __init__(self, conn: Any, marker: str) -> None:
        self._conn = conn
        self._marker = marker
        self.reached = asyncio.Event()
        self.resume = asyncio.Event()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def _pause(self, sql: str) -> None:
        if self._marker in sql and not self.reached.is_set():
            self.reached.set()
            await self.resume.wait()

    async def execute(self, sql: str, parameters: Any = None) -> Any:
        cur = await self._conn.execute(sql, parameters)
        await self._pause(sql)
        return cur

    async def executemany(self, sql: str, parameters: Any) -> Any:
        cur = await self._conn.executemany(sql, parameters)
        await self._pause(sql)
        return cur

    async def execute_fetchall(self, sql: str, parameters: Any = None) -> Any:
        rows = await self._conn.execute_fetchall(sql, parameters)
        await self._pause(sql)
        return rows


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[SqliteEventBus]:
    """One message already claimed by a consumer that died, one waiting, and a held lease."""
    async with SqliteEventBus(tmp_path / "queue.sqlite3") as opened:
        await opened.ensure_group(TOPIC, GROUP)
        await opened.publish(TOPIC, _event("claimed.py"))
        assert len(await opened.read_batch(TOPIC, GROUP, "dead", count=1, block_ms=0)) == 1
        await opened.publish(TOPIC, _event("waiting.py"))
        assert await opened.acquire_indexer_lease("holder", 60_000)
        yield opened


def _pause_at(bus: SqliteEventBus, marker: str) -> _PausingConnection:
    paused = _PausingConnection(bus._conn, marker)
    bus._conn = paused  # ty: ignore[invalid-assignment]
    return paused


def _committed(bus: SqliteEventBus, sql: str) -> list[Any]:
    """What a second connection sees, which is only what has been committed."""
    with contextlib.closing(sqlite3.connect(bus._db_path)) as other:
        return other.execute(sql).fetchall()


def _published(bus: SqliteEventBus) -> list[int]:
    return [row[0] for row in _committed(bus, "SELECT id FROM messages ORDER BY id")]


async def _let_run(task: asyncio.Task[Any]) -> None:
    """Give *task* every chance to finish; it is still pending if it is being held out."""
    await asyncio.wait({task}, timeout=0.2)


_WRITERS: dict[str, Callable[[SqliteEventBus], Any]] = {
    "ensure_group": lambda b: b.ensure_group(TOPIC, "other"),
    "publish": lambda b: b.publish(Topic.EMBED_DIRTY, _event("x.py")),
    "publish_many": lambda b: b.publish_many(Topic.EMBED_DIRTY, [_event("x.py")]),
    "read_batch": lambda b: b.read_batch(TOPIC, GROUP, "live", count=1, block_ms=0),
    "ack": lambda b: b.ack(TOPIC, GROUP, b"1-0"),
    "reclaim_abandoned": lambda b: b.reclaim_abandoned(TOPIC, GROUP, "live", min_idle_ms=0),
    "force_acquire_indexer_lease": lambda b: b.force_acquire_indexer_lease("me", 60_000),
    "renew_indexer_lease": lambda b: b.renew_indexer_lease("holder", 60_000),
    "release_indexer_lease": lambda b: b.release_indexer_lease("holder"),
    "request_indexer_yield": lambda b: b.request_indexer_yield("me", 60_000),
    "clear_indexer_yield": lambda b: b.clear_indexer_yield("me"),
}


@pytest.mark.parametrize("other", list(_WRITERS))
async def test_a_commit_does_not_save_another_writers_half_finished_publish(bus: SqliteEventBus, other: str) -> None:
    paused = _pause_at(bus, "INSERT INTO messages")
    batch = asyncio.create_task(bus.publish_many(TOPIC, [_event("a.py"), _event("b.py")]))
    await paused.reached.wait()

    writer = asyncio.create_task(_WRITERS[other](bus))
    await _let_run(writer)
    half_written = _published(bus)
    paused.resume.set()
    ids, _ = await asyncio.gather(batch, writer)

    assert half_written == [1, 2], "only the fixture's two messages were committed so far"
    assert {int(i.partition(b"-")[0]) for i in ids} <= set(_published(bus))


async def test_a_refused_lease_does_not_discard_another_coroutines_publish(bus: SqliteEventBus) -> None:
    """The silent loss: ``publish`` returns an id for a row the lease's rollback removed."""
    paused = _pause_at(bus, "INSERT INTO messages")
    publish = asyncio.create_task(bus.publish(TOPIC, _event("a.py")))
    await paused.reached.wait()

    lease = asyncio.create_task(bus.acquire_indexer_lease("rival", 60_000))
    await _let_run(lease)
    paused.resume.set()
    msg_id, acquired = await asyncio.gather(publish, lease)

    assert acquired is False
    assert int(msg_id.partition(b"-")[0]) in _published(bus)


async def test_two_consumers_do_not_reclaim_the_same_delivery(bus: SqliteEventBus) -> None:
    conn = await bus._get_conn()
    await conn.execute("UPDATE deliveries SET delivered_at = delivered_at - 60")
    await conn.commit()

    paused = _pause_at(bus, "SELECT d.message_id")
    first = asyncio.create_task(bus.reclaim_abandoned(TOPIC, GROUP, "one", min_idle_ms=30_000))
    await paused.reached.wait()
    second = asyncio.create_task(bus.reclaim_abandoned(TOPIC, GROUP, "two", min_idle_ms=30_000))
    await _let_run(second)
    paused.resume.set()

    taken = [msg_id for rows in await asyncio.gather(first, second) for msg_id, _ in rows]
    assert taken == [b"1-0"]


async def test_a_publish_cancelled_half_way_leaves_nothing_for_the_next_commit(bus: SqliteEventBus) -> None:
    paused = _pause_at(bus, "INSERT INTO messages")
    batch = asyncio.create_task(bus.publish_many(TOPIC, [_event("a.py"), _event("b.py")]))
    await paused.reached.wait()
    batch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await batch

    await bus.ack(TOPIC, GROUP, b"1-0")

    assert _published(bus) == [1, 2]


async def test_a_publish_that_fails_half_way_leaves_nothing_for_the_next_commit(
    bus: SqliteEventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    encode = sqlite_queue.encode_event

    def _fail_on_b(event: Any) -> Any:
        if event.path == "b.py":
            raise ValueError("unencodable")
        return encode(event)

    monkeypatch.setattr(sqlite_queue, "encode_event", _fail_on_b)
    with pytest.raises(ValueError, match="unencodable"):
        await bus.publish_many(TOPIC, [_event("a.py"), _event("b.py")])

    await bus.ack(TOPIC, GROUP, b"1-0")

    assert _published(bus) == [1, 2]


async def test_a_claim_cancelled_before_its_commit_can_be_claimed_again(bus: SqliteEventBus) -> None:
    """Left behind, the delivery row marks the message as handed to a consumer that never got it."""
    paused = _pause_at(bus, "INSERT INTO deliveries")
    claim = asyncio.create_task(bus.read_batch(TOPIC, GROUP, "one", block_ms=0))
    await paused.reached.wait()
    claim.cancel()
    with pytest.raises(asyncio.CancelledError):
        await claim

    await bus.publish(Topic.EMBED_DIRTY, _event("x.py"))

    assert [msg_id for msg_id, _ in await bus.read_batch(TOPIC, GROUP, "two", block_ms=0)] == [b"2-0"]


async def test_a_reader_waiting_for_work_does_not_hold_up_a_publish(bus: SqliteEventBus) -> None:
    """The reader polls for up to ``block_ms``; only each claim may be exclusive, never the wait."""
    assert len(await bus.read_batch(TOPIC, GROUP, "live", block_ms=0)) == 1

    reader = asyncio.create_task(bus.read_batch(TOPIC, GROUP, "live", block_ms=60_000))
    await _let_run(reader)
    assert not reader.done()
    async with asyncio.timeout(10):
        msg_id = await bus.publish(TOPIC, _event("a.py"))
        assert [got for got, _ in await reader] == [msg_id]


class _CountingConnection:
    """Counts statements, each of which is a round trip to the connection's thread."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self.statements = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def execute(self, *args: Any) -> Any:
        self.statements += 1
        return await self._conn.execute(*args)

    async def executemany(self, *args: Any) -> Any:
        self.statements += 1
        return await self._conn.executemany(*args)


async def test_a_batch_publish_costs_the_same_statements_at_any_size(bus: SqliteEventBus) -> None:
    """Every other writer waits for the whole batch, and a full index publishes one per file."""
    counts = []
    for size in (2, 200):
        counting = _CountingConnection(bus._conn)
        bus._conn = counting  # ty: ignore[invalid-assignment]
        await bus.publish_many(TOPIC, [_event(f"{i}.py") for i in range(size)])
        bus._conn = counting._conn
        counts.append(counting.statements)

    assert counts[0] == counts[1]


async def test_batch_ids_name_their_own_events_while_another_connection_publishes(bus: SqliteEventBus) -> None:
    """The ids are derived from the last row, so nobody else's row may land among them."""

    async def _publish(via: SqliteEventBus, who: str) -> dict[int, str]:
        paths: dict[int, str] = {}
        for batch in range(15):
            names = [f"{who}-{batch}-{i}.py" for i in range(20)]
            ids = await via.publish_many(TOPIC, [_event(name) for name in names])
            paths |= {int(i.partition(b"-")[0]): name for i, name in zip(ids, names, strict=True)}
        return paths

    async with SqliteEventBus(bus._db_path) as rival:
        ours, theirs = await asyncio.gather(_publish(bus, "ours"), _publish(rival, "theirs"))

    stored = {
        row_id: json.loads(payload)["path"]
        for row_id, payload in _committed(bus, "SELECT id, payload FROM messages WHERE id > 2")
    }
    assert len(stored) == 600
    assert ours | theirs == stored


async def _steps(bus: SqliteEventBus, call: Callable[[], Any]) -> int:
    """SQLite VM work done by *call*, in units of 100 instructions: a cost no clock is needed for."""
    conn = await bus._get_conn()
    steps = 0

    def _tick() -> int:
        nonlocal steps
        steps += 1
        return 0

    await conn.set_progress_handler(_tick, 100)
    await call()
    await conn.set_progress_handler(None, 0)  # ty: ignore[invalid-argument-type]
    return steps


@pytest.mark.parametrize("existing_file", [False, True], ids=["new file", "file from before the index"])
async def test_the_cost_of_finding_new_work_does_not_grow_with_history(tmp_path: Path, existing_file: bool) -> None:
    """Nothing trims the queue, so a scan of delivered messages gets slower for good."""
    path = tmp_path / "history.sqlite3"
    async with SqliteEventBus(path) as old:
        await old.ensure_group(TOPIC, GROUP)
        await old.publish_many(TOPIC, [_event(f"{i}.py") for i in range(5000)])
        assert len(await old.read_batch(TOPIC, GROUP, "c", count=5000, block_ms=0)) == 5000
    if existing_file:
        with contextlib.closing(sqlite3.connect(path)) as raw:
            raw.execute("DROP INDEX IF EXISTS ix_deliveries_group_message")

    async with SqliteEventBus(path) as bus:
        idle = await _steps(bus, lambda: bus.read_batch(TOPIC, GROUP, "c", block_ms=0))
        await bus.publish(TOPIC, _event("new.py"))
        claim = await _steps(bus, lambda: bus.read_batch(TOPIC, GROUP, "c", block_ms=0))

    assert max(idle, claim) < 20, "5000 delivered messages cost hundreds of units when each is visited"


async def test_two_processes_do_not_reclaim_the_same_delivery(bus: SqliteEventBus) -> None:
    """Another process has its own lock, so only the database can keep the two apart."""
    conn = await bus._get_conn()
    await conn.execute("UPDATE deliveries SET delivered_at = delivered_at - 60")
    await conn.commit()

    async with SqliteEventBus(bus._db_path) as rival:
        await rival.ping()
        paused = _pause_at(bus, "SELECT d.message_id")
        first = asyncio.create_task(bus.reclaim_abandoned(TOPIC, GROUP, "one", min_idle_ms=30_000))
        await paused.reached.wait()
        second = asyncio.create_task(rival.reclaim_abandoned(TOPIC, GROUP, "two", min_idle_ms=30_000))
        await _let_run(second)
        paused.resume.set()
        taken = [msg_id for rows in await asyncio.gather(first, second) for msg_id, _ in rows]

    assert taken == [b"1-0"]


async def test_two_processes_claiming_at_once_both_succeed(bus: SqliteEventBus) -> None:
    async with SqliteEventBus(bus._db_path) as rival:
        await rival.ping()
        paused = _pause_at(bus, "SELECT m.id, m.payload")
        first = asyncio.create_task(bus.read_batch(TOPIC, GROUP, "one", block_ms=0))
        await paused.reached.wait()
        second = asyncio.create_task(rival.read_batch(TOPIC, GROUP, "two", block_ms=0))
        await _let_run(second)
        paused.resume.set()
        taken = [msg_id for rows in await asyncio.gather(first, second) for msg_id, _ in rows]

    assert taken == [b"2-0"]


async def test_a_reader_mid_query_does_not_make_a_publish_fail(bus: SqliteEventBus) -> None:
    """A half-read SELECT pins a snapshot, and no write may start from one that is out of date."""
    async with SqliteEventBus(bus._db_path) as rival:
        await rival.ping()
        paused = _pause_at(bus, "SELECT owner FROM leases")
        reader = asyncio.create_task(bus.read_indexer_lease())
        await paused.reached.wait()
        await rival.publish(TOPIC, _event("theirs.py"))

        msg_id = await bus.publish(TOPIC, _event("ours.py"))
        paused.resume.set()

        assert await reader == "holder"
    assert msg_id == b"4-0"


async def test_an_idle_reader_does_not_need_the_write_lock(bus: SqliteEventBus) -> None:
    """It polls ten times a second, and must not fail because another process is writing."""
    assert len(await bus.read_batch(TOPIC, GROUP, "live", block_ms=0)) == 1
    with contextlib.closing(sqlite3.connect(bus._db_path)) as other:
        other.execute("BEGIN IMMEDIATE")
        async with asyncio.timeout(3):
            assert await bus.read_batch(TOPIC, GROUP, "live", block_ms=0) == []


async def test_nothing_is_skipped_or_delivered_twice_under_interleaved_work(tmp_path: Path) -> None:
    """A claim looks only past the group's newest delivery, so a hole behind it would be lost.

    Two processes publish and claim at once, with cancellations, refused leases and a flush,
    which is everything that could open one. A group created at the end must see it all too.
    """
    rng = random.Random(7)
    path = tmp_path / "queue.sqlite3"
    claimed: list[bytes] = []
    async with SqliteEventBus(path) as one, SqliteEventBus(path) as two:
        await one.ensure_group(TOPIC, GROUP)
        await one.publish_many(TOPIC, [_event("old.py")] * 5)
        await one.read_batch(TOPIC, GROUP, "c", count=3, block_ms=0)
        await one.flush()
        await one.acquire_indexer_lease("holder", 600_000)

        async def _claim(via: SqliteEventBus) -> None:
            claimed.extend(m for m, _ in await via.read_batch(TOPIC, GROUP, "c", count=3, block_ms=0))

        tasks = []
        for n in range(200):
            via = rng.choice((one, two))
            work = (
                lambda via=via, n=n: via.publish_many(TOPIC, [_event(f"{n}-{i}.py") for i in range(4)]),
                lambda via=via: via.publish(Topic.EMBED_DIRTY, _event("other-topic.py")),
                lambda via=via: _claim(via),
                lambda via=via: _claim(via),
                lambda via=via: via.acquire_indexer_lease("rival", 1000),
            )
            task = asyncio.create_task(rng.choice(work)())
            tasks.append(task)
            if rng.random() < 0.3:
                asyncio.get_running_loop().call_later(rng.uniform(0, 0.02), task.cancel)
            await asyncio.sleep(rng.uniform(0, 0.002))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert [(r, getattr(r, "sqlite_errorname", "")) for r in results if isinstance(r, Exception)] == []

        while rows := await two.read_batch(TOPIC, GROUP, "c", count=50, block_ms=0):
            claimed.extend(m for m, _ in rows)
        await two.ensure_group(TOPIC, "late")
        late: list[bytes] = []
        while rows := await one.read_batch(TOPIC, "late", "c", count=50, block_ms=0):
            late.extend(m for m, _ in rows)

    published = {f"{row[0]}-0".encode() for row in _committed(one, f"SELECT id FROM messages WHERE topic = '{TOPIC}'")}
    delivered = _committed(one, f"SELECT message_id FROM deliveries WHERE grp = '{GROUP}'")
    assert len(published) > 50
    assert {f"{row[0]}-0".encode() for row in delivered} == published
    assert len(claimed) == len(set(claimed)), "a message was handed out twice"
    assert late == sorted(published, key=lambda m: int(m.partition(b"-")[0]))


def test_every_method_that_writes_is_exclusive() -> None:
    """The lock only works if nobody skips it, and the next writer added is the risk."""
    tree = ast.parse(inspect.getsource(sqlite_queue))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SqliteEventBus")
    writes = re.compile(r"INSERT (OR \w+ )?INTO|UPDATE \w+ SET|DELETE FROM|\.executemany\(")
    methods = {m.name: ast.unparse(m) for m in cls.body if isinstance(m, ast.AsyncFunctionDef)}
    writers = {name: source for name, source in methods.items() if writes.search(source)}

    assert len(writers) >= 13, "the scan stopped finding the writers"
    assert [name for name, source in writers.items() if "self._write_transaction()" not in source] == []
