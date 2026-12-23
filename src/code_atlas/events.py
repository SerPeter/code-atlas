"""Event types and Redis Streams event bus for the indexing pipeline."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import random
import socket
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypedDict

import redis.asyncio as aioredis
from loguru import logger

from code_atlas.telemetry import get_tracer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Collection

    from code_atlas.settings import RedisSettings

_tracer = get_tracer(__name__)


# ---------------------------------------------------------------------------
# Event types (frozen dataclasses — lightweight, stdlib-only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileChanged:
    """A file was created, modified, or deleted."""

    path: str
    change_type: str  # "created" | "modified" | "deleted"
    project_name: str = ""  # monorepo sub-project (empty = derive from settings)
    project_root: str = ""  # absolute path to project root (monorepo sub-project roots differ)
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class EntityRef:
    """Reference to a code entity within EmbedDirty."""

    qualified_name: str
    node_type: str
    file_path: str


@dataclass(frozen=True)
class EmbedDirty:
    """A single entity needs re-embedding (published by AST stage, consumed by Embed stage)."""

    entity: EntityRef
    significance: str  # "MODERATE" | "HIGH"


# Type alias for any pipeline event
Event = FileChanged | EmbedDirty


class Significance(StrEnum):
    """How significant a change is for downstream re-embedding."""

    NONE = "NONE"
    TRIVIAL = "TRIVIAL"
    MODERATE = "MODERATE"
    HIGH = "HIGH"


# ---------------------------------------------------------------------------
# Topics
# ---------------------------------------------------------------------------


class Topic(StrEnum):
    """Redis Stream keys for the pipeline."""

    FILE_CHANGED = "file-changed"
    EMBED_DIRTY = "embed-dirty"


# Map topic → event class for deserialization
_TOPIC_EVENT_MAP: dict[Topic, type[Event]] = {
    Topic.FILE_CHANGED: FileChanged,
    Topic.EMBED_DIRTY: EmbedDirty,
}


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def encode_event(event: Event) -> dict[bytes, bytes]:
    """Serialize an event for XADD. Returns ``{b"data": <json_bytes>}``."""
    return {b"data": json.dumps(asdict(event), separators=(",", ":")).encode()}


def decode_event(topic: Topic, data: dict[bytes, bytes]) -> Event:
    """Deserialize a Redis Stream message back into a typed event."""
    raw = json.loads(data[b"data"])
    cls = _TOPIC_EVENT_MAP[topic]

    # Reconstruct nested dataclasses that json.loads flattens to dicts
    if cls is EmbedDirty:
        raw["entity"] = EntityRef(**raw["entity"])

    return cls(**raw)


# ---------------------------------------------------------------------------
# Indexer lease
# ---------------------------------------------------------------------------

# Long enough to survive a slow batch, short enough that a killed indexer does not block
# the next one for a whole session. Renewed at a third of the TTL.
INDEXER_LEASE_TTL_MS = 60_000
_LEASE_RENEW_S = INDEXER_LEASE_TTL_MS / 3000

# How often a waiter re-tries, and by how much that interval is randomised per waiter.
# The jitter is the point, not the interval: several MCP sessions in one worktree start
# within milliseconds of each other (an agent client spawns them together), so without it
# they retry in lockstep forever, and each round the same one tends to win.
_LEASE_POLL_S = 2.0
_LEASE_POLL_JITTER = 0.5


# A dead project's queue keys are swept only once nothing has touched them for this long.
# Generous on purpose: the sweep sees every project on a shared Valkey, including ones
# indexed into a graph this process cannot see, and what it deletes is work nobody has
# delivered. A day of quiet with no lease is far past any index run or session restart,
# and anything still wanted is republished by that project's next catch-up anyway.
QUEUE_SWEEP_QUIET_S = 24 * 3600.0

_PROJECT_KEY_SUFFIXES = frozenset({*(topic.value for topic in Topic), "indexer-lease", "indexer-yield"})


def _glob_escape(text: str) -> str:
    """*text* as a literal inside a ``SCAN MATCH`` pattern."""
    return "".join("\\" + ch if ch in "*?[]\\" else ch for ch in text)


def _field(info: Any, name: str) -> Any:
    """One field of an ``XINFO`` reply, whose keys are bytes or str depending on the parser."""
    return info.get(name.encode(), info.get(name))


class StreamGroupInfo(TypedDict):
    """Backlog for one consumer group.

    A TypedDict rather than ``dict[str, int | None]`` because the two keys do not have
    the same nullability, and saying they do pushed the imprecision into every caller:
    both compute ``pending + lag``, which against the loose type is `None + int`. Only
    ``lag`` is ever None -- Valkey omits it when the group's position predates a trim.
    """

    pending: int
    lag: int | None


class ConsumerGroupMissingError(RuntimeError):
    """A read named a consumer group that does not exist — never created, or deleted since.

    Valkey answers ``NOGROUP``; the SQL buses check their ``groups`` table. All three raise
    this, so a consumer's read fails the same way on every backend: ``TierConsumer.run``
    raises, the daemon's supervisor logs the crash and restarts it, and ``run`` re-creates
    the group with ``ensure_group``. Returning an empty batch instead would leave a consumer
    polling a group nobody will ever publish to, silently, until the process restarts —
    which is what ``atlas project rm`` did to an idle daemon on Postgres.
    """

    def __init__(self, topic: Topic, group: str) -> None:
        super().__init__(f"consumer group {group!r} does not exist on stream {topic.value!r}")
        self.topic = topic
        self.group = group


class IndexerBusyError(RuntimeError):
    """Another process holds the indexer lease for this project."""

    def __init__(self, holder: str) -> None:
        super().__init__(f"another indexer holds the lease for this project: {holder}")
        self.holder = holder


def new_lease_owner() -> str:
    """Identity for a lease holder — host, pid and a nonce.

    The nonce matters on top of the pid: a recycled pid must not be able to renew or
    release a lease that a previous process of the same number took out.
    """
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


async def _await_indexer_lease(bus: Any, owner: str, ttl_ms: int, wait_s: float, *, request_yield: bool) -> bool:
    """Poll for the lease until *wait_s* elapses. ``True`` if it was acquired.

    Retries are spaced by a jittered interval so that several waiters do not converge
    on the same instant. ``wait_s <= 0`` collapses to exactly one attempt, which is the
    original fail-fast behaviour.

    *request_yield* asks the holder to step down while waiting, renewed every poll so a
    killed requester's request expires within one TTL. An MCP session or daemon holds the
    lease for its whole life, so a one-shot ``atlas index`` that only waited would wait
    out its entire budget. A holder that predates yield requests ignores it, and the wait
    is then exactly what it was.
    """
    deadline = time.monotonic() + wait_s
    announced = False
    try:
        while True:
            if await bus.acquire_indexer_lease(owner, ttl_ms):
                if announced:
                    logger.info("Indexer lease acquired after waiting")
                return True

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False

            if request_yield:
                await bus.request_indexer_yield(owner, ttl_ms)
            if not announced:
                announced = True
                holder = await bus.read_indexer_lease()
                logger.info(
                    "Waiting up to {:.0f}s for the indexer lease held by {}{}",
                    wait_s,
                    holder or "another process",
                    " (asked it to yield)" if request_yield else "",
                )

            delay = _LEASE_POLL_S * random.uniform(1 - _LEASE_POLL_JITTER, 1 + _LEASE_POLL_JITTER)
            await asyncio.sleep(min(delay, remaining))
    finally:
        if announced and request_yield:
            with contextlib.suppress(Exception):
                await bus.clear_indexer_yield(owner)


@asynccontextmanager
async def hold_indexer_lease(
    bus: Any,
    *,
    ttl_ms: int = INDEXER_LEASE_TTL_MS,
    wait_s: float = 0.0,
    force: bool = False,
    request_yield: bool = False,
) -> AsyncGenerator[str]:
    """Hold the project's indexer lease for the duration of the block.

    Raises :class:`IndexerBusyError` if someone else holds it, rather than indexing anyway —
    two processes writing the same nodes is how a single index run got split across two
    code versions, and how Memgraph's MVCC conflicts turned into dropped files.

    *wait_s* watches the lease instead of giving up on the first refusal. Skipping on
    contention quietly assumes the holder will do the work, and that assumption breaks
    exactly when it matters: a reconnecting MCP server collided with the lease of a
    process that was then killed, so the holder never finished, the lease expired
    unnoticed, and nothing re-triggered the catch-up. The index simply sat idle. Waiting
    is correct either way — if the holder finishes normally the deferred pass is a cheap
    no-op behind the hash gate, and if it dies the waiter picks the work up.

    *request_yield* asks a session holding the lease to step down instead of only
    waiting for it (see ``_await_indexer_lease``). For foreground commands a human ran.

    *force* takes the lease regardless of who holds it. It exists for the one case the
    TTL handles badly -- a holder that is already gone but whose lease has not expired --
    and it genuinely does allow two indexers to write the same nodes, which is the thing
    this lease exists to prevent. So it is loud, and it is never a default.

    Renewal runs in the background so a long index cannot lose the lease mid-run, and the
    release is a compare-and-delete, so a process that stalled past its TTL cannot free a
    lease that has since passed to someone else.
    """
    owner = new_lease_owner()
    if force:
        displaced = await bus.read_indexer_lease()
        await bus.force_acquire_indexer_lease(owner, ttl_ms)
        if displaced:
            logger.warning(
                "Forced the indexer lease away from {} — if that process is still alive, "
                "two indexers are now writing the same nodes",
                displaced,
            )
    elif not await _await_indexer_lease(bus, owner, ttl_ms, wait_s, request_yield=request_yield):
        holder = await bus.read_indexer_lease()
        raise IndexerBusyError(holder or "unknown")

    async def _renew() -> None:
        while True:
            await asyncio.sleep(_LEASE_RENEW_S)
            if not await bus.renew_indexer_lease(owner, ttl_ms):
                logger.warning("Indexer lease lost while still indexing (owner={})", owner)
                return

    renewer = asyncio.create_task(_renew())
    try:
        yield owner
    finally:
        renewer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await renewer
        await bus.release_indexer_lease(owner)


# ---------------------------------------------------------------------------
# EventBus — thin wrapper over redis.asyncio
# ---------------------------------------------------------------------------


def redis_client(settings: RedisSettings) -> aioredis.Redis:
    """The Valkey client for *settings*. Connects on first command, not here.

    One per process, built by the composition root (``code_atlas.backends``) and shared by
    the event bus and the rate limiter; whoever calls this closes it.
    """
    url = f"redis://{settings.host}:{settings.port}/{settings.db}"
    if settings.password:
        url = f"redis://:{settings.password}@{settings.host}:{settings.port}/{settings.db}"
    # health_check_interval defaults to 0 -- no checking at all. The daemon and each
    # MCP server hold this connection for days, so a Valkey restart or an idle
    # timeout would otherwise surface as a failed publish on next use rather than a
    # transparent reconnect. 30s is well inside any sensible idle timeout and costs
    # one PING per idle connection per interval.
    #
    # This is the layer that owns connection *liveness*; the composition root owns when a
    # connection exists at all. A DI container would give you neither.
    return aioredis.from_url(url, decode_responses=False, health_check_interval=30)


class EventBus:
    """Thin async wrapper over Redis Streams for pipeline events.

    Implements "dumb pipes, smart endpoints": the bus only routes messages,
    consumers implement their own batching and dedup.

    It is handed the process's Valkey client and never closes it (ADR-0038).
    """

    def __init__(self, redis: aioredis.Redis, settings: RedisSettings, *, project_name: str = "") -> None:
        self._redis = redis
        self._prefix = settings.stream_prefix
        self._project = project_name
        self._maxlen: int | None = settings.stream_maxlen if settings.stream_maxlen > 0 else None

    def _stream_key(self, topic: Topic) -> str:
        if self._project:
            return f"{self._prefix}:{self._project}:{topic.value}"
        return f"{self._prefix}:{topic.value}"

    async def ping(self) -> bool:
        """Health check — returns True if Redis is reachable."""
        return await self._redis.ping()  # ty: ignore[invalid-await]  # stub widened to Awaitable[bool] | bool

    async def memory_usage(self) -> tuple[int, int, str]:
        """``(used_memory, maxmemory, maxmemory_policy)`` from ``INFO memory``; maxmemory 0 is unlimited."""
        info = await self._redis.info("memory")
        policy = info.get("maxmemory_policy", "")
        return (
            int(info.get("used_memory", 0)),
            int(info.get("maxmemory", 0)),
            policy.decode() if isinstance(policy, bytes) else str(policy),
        )

    async def ensure_group(self, topic: Topic, group: str) -> None:
        """Idempotently create a consumer group (starts reading new messages)."""
        try:
            await self._redis.xgroup_create(self._stream_key(topic), group, id="0", mkstream=True)
        except aioredis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def publish(self, topic: Topic, event: Event) -> bytes:
        """Publish an event to a stream. Returns the message ID.

        Streams are trimmed to ``RedisSettings.stream_maxlen`` (approximate);
        0 disables trimming. Callers cannot pass their own ceiling.
        """
        with _tracer.start_as_current_span("eventbus.publish", attributes={"topic": topic.value}):
            return await self._redis.xadd(
                self._stream_key(topic),
                encode_event(event),  # ty: ignore[invalid-argument-type]  # dict[bytes,bytes] is invariant-incompatible with the stub's broader byte-like union
                maxlen=self._maxlen,
                approximate=True,
            )

    async def publish_many(self, topic: Topic, events: list[Event]) -> list[bytes]:
        """Publish multiple events in a single pipeline round-trip."""
        if not events:
            return []
        with _tracer.start_as_current_span(
            "eventbus.publish_many", attributes={"topic": topic.value, "count": len(events)}
        ):
            key = self._stream_key(topic)
            async with self._redis.pipeline(transaction=False) as pipe:
                for event in events:
                    pipe.xadd(
                        key,
                        encode_event(event),  # ty: ignore[invalid-argument-type]  # see publish()
                        maxlen=self._maxlen,
                        approximate=True,
                    )
                return await pipe.execute()

    async def read_batch(
        self,
        topic: Topic,
        group: str,
        consumer: str,
        *,
        count: int = 10,
        block_ms: int = 2000,
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        """Pull a batch of messages via XREADGROUP.

        Returns list of ``(message_id, field_dict)`` tuples, or empty list
        if the block timeout expires with no messages.
        """
        with _tracer.start_as_current_span(
            "eventbus.read_batch", attributes={"topic": topic.value, "group": group, "consumer": consumer}
        ):
            result: Any = await self._xreadgroup(topic, group, consumer, ">", count=count, block=block_ms)
            if not result:
                return []
            # result shape: [[stream_key, [(msg_id, fields), ...]]]
            return result[0][1]

    async def read_pending(
        self,
        topic: Topic,
        group: str,
        consumer: str,
        *,
        count: int = 10,
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        """Re-read unacknowledged (pending) messages from the PEL.

        Uses ``XREADGROUP`` with ID ``"0"`` to fetch messages that were
        delivered but never ACKed (e.g. after a failed batch).  Returns
        the same shape as :meth:`read_batch`.  Returns an empty list when
        no pending messages remain.
        """
        with _tracer.start_as_current_span(
            "eventbus.read_pending", attributes={"topic": topic.value, "group": group, "consumer": consumer}
        ):
            result: Any = await self._xreadgroup(topic, group, consumer, "0", count=count)
            if not result:
                return []
            return result[0][1]

    async def _xreadgroup(
        self, topic: Topic, group: str, consumer: str, start: str, *, count: int, block: int | None = None
    ) -> Any:
        """``XREADGROUP``, with ``NOGROUP`` raised as :class:`ConsumerGroupMissingError`."""
        try:
            return await self._redis.xreadgroup(
                group, consumer, {self._stream_key(topic): start}, count=count, block=block
            )
        except aioredis.ResponseError as exc:
            if "NOGROUP" in str(exc):
                raise ConsumerGroupMissingError(topic, group) from exc
            raise

    async def reclaim_abandoned(
        self,
        topic: Topic,
        group: str,
        consumer: str,
        *,
        min_idle_ms: int,
        count: int = 10,
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        """Claim messages left pending by a consumer that is no longer running.

        Consumer names now carry a process identity, so a killed process's PEL entries
        belong to a name nothing will ever use again. ``XREADGROUP ... 0`` only reads the
        caller's own history, so without this they are orphaned permanently.

        *min_idle_ms* is what keeps this from stealing live work: an entry is only taken
        once no one has touched it for that long, which a running consumer's own batch
        never satisfies.
        """
        with _tracer.start_as_current_span(
            "eventbus.reclaim_abandoned", attributes={"topic": topic.value, "group": group, "consumer": consumer}
        ):
            try:
                result: Any = await self._redis.xautoclaim(
                    self._stream_key(topic), group, consumer, min_idle_time=min_idle_ms, count=count
                )
            except aioredis.ResponseError:
                return []  # group or stream does not exist yet
            # XAUTOCLAIM returns [next_cursor, [(msg_id, fields), ...], deleted_ids]
            return list(result[1]) if len(result) > 1 else []

    async def ack(self, topic: Topic, group: str, *msg_ids: bytes) -> int:
        """Acknowledge messages after successful processing, and delete them.

        XACK alone only removes an entry from the group's PEL; the entry itself stays in the
        stream until ``MAXLEN`` trims it, so every stream of every project kept up to
        ``stream_maxlen`` finished events. On a shared Valkey that is the per-stream cap times
        two topics times however many worktrees ever indexed, which filled a 256MB
        ``noeviction`` instance and blocked every write, the indexer lease's included.

        Deleting on ack keeps a stream as large as its outstanding work and no larger. It is
        sound because each stream has exactly one consumer group ("ast" on file-changed,
        "embed" on embed-dirty) and nothing reads stream history: once that group acks an
        entry, nobody will ever ask for it again. A second group on a stream would break this
        -- its unread entries would vanish -- so add one only together with a different
        retention rule. MULTI so a crash cannot leave an entry acked but still occupying memory.

        Group lag stays exact: an entry is only acked after delivery, so every deletion sits at
        or behind the group's last-delivered id, which is the region Valkey can count past.
        """
        key = self._stream_key(topic)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.xack(key, group, *msg_ids)
            pipe.xdel(key, *msg_ids)
            acked, _deleted = await pipe.execute()
        return int(acked)

    async def consumer_registrations(self, topic: Topic, group: str) -> list[tuple[str, int, int]]:
        """``(name, pending, idle_ms)`` for every consumer registered in *group*.

        A registration outlives the process that made it: Redis creates one on first read
        and never removes it. Now that names carry a process identity, every index run
        leaves one behind — so something has to enumerate them to clean up.

        *idle_ms* is time since the consumer last issued any command, not since it last
        got a message, so a live consumer blocking on an empty stream still reads as busy.
        """
        try:
            infos = await self._redis.xinfo_consumers(self._stream_key(topic), group)
        except aioredis.ResponseError:
            return []  # group or stream does not exist yet

        out: list[tuple[str, int, int]] = []
        for info in infos:
            name = info.get(b"name", info.get("name", b""))
            if isinstance(name, bytes):
                name = name.decode()
            pending = info.get(b"pending", info.get("pending", 0))
            idle_ms = info.get(b"idle", info.get("idle", 0))
            out.append((name, int(pending), int(idle_ms)))
        return out

    async def drop_consumer(self, topic: Topic, group: str, consumer: str) -> int:
        """Deregister *consumer*, returning how many pending entries went with it.

        Destroys those entries rather than reassigning them, so callers must confirm the
        PEL is empty first — the return value is a leak detector, not a status code.
        """
        try:
            return int(await self._redis.xgroup_delconsumer(self._stream_key(topic), group, consumer))
        except aioredis.ResponseError:
            return 0  # group or stream does not exist yet

    # -- Indexer lease ---------------------------------------------------------
    #
    # Unique consumer names stop two processes corrupting each other's PEL, but they do
    # not stop two processes indexing the same project into the same graph at once. The
    # lease is that invariant, and it lives in the store both indexers must already reach
    # in order to index at all — unlike a PID file, which cannot see a peer in Docker,
    # across a WSL boundary, or under another user.

    def _lease_key(self) -> str:
        return f"{self._prefix}:{self._project}:indexer-lease" if self._project else f"{self._prefix}:indexer-lease"

    async def acquire_indexer_lease(self, owner: str, ttl_ms: int) -> bool:
        """Take the indexer lease, or return False if someone else holds it."""
        return bool(await self._redis.set(self._lease_key(), owner.encode(), nx=True, px=ttl_ms))

    async def force_acquire_indexer_lease(self, owner: str, ttl_ms: int) -> bool:
        """Take the lease out from under whoever holds it.

        Deliberately not a compare-and-set: this is the escape hatch for a lease left
        behind by a process that is gone but whose TTL has not run out, and the whole
        point is that the current value does not matter. The displaced holder discovers
        it on its next renew, which is a compare-and-set and therefore fails cleanly.
        """
        await self._redis.set(self._lease_key(), owner.encode(), px=ttl_ms)
        return True

    async def renew_indexer_lease(self, owner: str, ttl_ms: int) -> bool:
        """Extend the lease, but only while *owner* still holds it.

        Compare-and-set: a holder that stalled past its TTL and lost the lease must not
        silently take it back from whoever legitimately acquired it.
        """
        script = (
            "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('pexpire', KEYS[1], ARGV[2]) else "
            "return 0 end"
        )
        return bool(
            await self._redis.eval(  # ty: ignore[invalid-await]  # stub widened to Awaitable[str] | str
                script, 1, self._lease_key(), owner.encode(), str(ttl_ms)
            )
        )

    async def release_indexer_lease(self, owner: str) -> bool:
        """Release the lease if *owner* holds it. Compare-and-delete, so a process can
        never free a lease that has already passed to someone else."""
        script = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"
        return bool(
            await self._redis.eval(  # ty: ignore[invalid-await]  # stub widened to Awaitable[str] | str
                script, 1, self._lease_key(), owner.encode()
            )
        )

    async def read_indexer_lease(self) -> str | None:
        """Current lease holder, for diagnostics. ``None`` when the lease is free."""
        raw = await self._redis.get(self._lease_key())
        return raw.decode() if raw else None

    # A one-shot `atlas index` asking the session that holds the lease to step down. A
    # separate key, not a lease write: the holder must stop its own watcher and consumers
    # before it lets go, or the two would write the same nodes in the gap.

    def _yield_key(self) -> str:
        return f"{self._prefix}:{self._project}:indexer-yield" if self._project else f"{self._prefix}:indexer-yield"

    async def request_indexer_yield(self, requester: str, ttl_ms: int) -> None:
        """Ask the lease holder to step down. Expires on its own if the requester dies."""
        await self._redis.set(self._yield_key(), requester.encode(), px=ttl_ms)

    async def clear_indexer_yield(self, requester: str) -> bool:
        """Withdraw *requester*'s request (compare-and-delete, like the lease release)."""
        script = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"
        return bool(
            await self._redis.eval(  # ty: ignore[invalid-await]  # stub widened to Awaitable[str] | str
                script, 1, self._yield_key(), requester.encode()
            )
        )

    async def read_indexer_yield(self) -> str | None:
        """Who is asking the lease holder to step down, or ``None``."""
        raw = await self._redis.get(self._yield_key())
        return raw.decode() if raw else None

    async def stream_group_info(self, topic: Topic, group: str) -> StreamGroupInfo:
        """Return pending + lag counts for a consumer group via XINFO GROUPS.

        Returns ``{"pending": N, "lag": N}``. ``lag`` is ``None`` when Redis
        reports it as unknown (the stream was trimmed past the group's read
        position) — callers must treat that as NOT drained, never as 0.
        Returns ``{"pending": 0, "lag": 0}`` if the group does not exist yet
        (a missing group genuinely has no backlog).
        """
        try:
            groups = await self._redis.xinfo_groups(self._stream_key(topic))
        except aioredis.ResponseError:
            return {"pending": 0, "lag": 0}

        for g in groups:
            # Redis returns dicts with byte or str keys depending on decode_responses
            name = g.get(b"name", g.get("name", b""))
            if isinstance(name, bytes):
                name = name.decode()
            if name == group:
                pending = g.get(b"pending", g.get("pending", 0))
                lag = g.get(b"lag", g.get("lag", 0))
                return {"pending": int(pending), "lag": int(lag) if lag is not None else None}

        return {"pending": 0, "lag": 0}

    async def stream_group_info_multi(self, queries: list[tuple[Topic, str]]) -> list[StreamGroupInfo]:
        """Return pending + lag counts for multiple consumer groups in one pipelined RTT.

        Each entry in *queries* is ``(topic, group_name)``.  Returns a list of
        ``{"pending": N, "lag": N}`` dicts in the same order.  ``lag`` is
        ``None`` when unknown (stream trimmed past the group's read position);
        callers must treat that as NOT drained.
        """
        if not queries:
            return []

        pipe = self._redis.pipeline(transaction=False)
        for topic, _group in queries:
            pipe.xinfo_groups(self._stream_key(topic))
        # raise_on_error=False: a stream nothing has published to yet answers XINFO with
        # "no such key", and by default the pipeline re-raises the first such error for
        # the whole batch. The single query reads that as an empty group; so must this.
        results = await pipe.execute(raise_on_error=False)

        out: list[StreamGroupInfo] = []
        for (_topic, group), raw in zip(queries, results, strict=True):
            if isinstance(raw, aioredis.ResponseError):
                out.append({"pending": 0, "lag": 0})
                continue
            if isinstance(raw, Exception):
                raise raw
            found = False
            for g in raw:
                name = g.get(b"name", g.get("name", b""))
                if isinstance(name, bytes):
                    name = name.decode()
                if name == group:
                    pending = g.get(b"pending", g.get("pending", 0))
                    lag = g.get(b"lag", g.get("lag", 0))
                    out.append({"pending": int(pending), "lag": int(lag) if lag is not None else None})
                    found = True
                    break
            if not found:
                out.append({"pending": 0, "lag": 0})
        return out

    async def flush(self) -> None:
        """Trim all pipeline streams for a full reindex.

        Consumer groups are preserved — live consumers keep running; PEL
        entries whose data was trimmed are ACKed by consumers when redelivered
        with empty fields.
        """
        pipe = self._redis.pipeline(transaction=False)
        for topic in Topic:
            pipe.xtrim(self._stream_key(topic), 0, approximate=False)
        await pipe.execute()

    async def delete_project_queue(self) -> int | None:
        """Delete this project's streams — messages, consumer groups, pending entries. Returns
        how many streams existed.

        The exact keys this bus writes, not a ``{prefix}:{project}:*`` scan: the embedding
        rate limiter's shared keys live under the same prefix as ``{prefix}:rl:{model}:*``,
        so a pattern for a project named ``rl`` would take every model's budget with it.
        The lease key is left alone: whoever removes a project holds it and releases it by
        compare-and-delete, and any other lease expires on its TTL.
        """
        if not self._project:
            msg = "delete_project_queue needs a project: an unnamed bus writes streams every project shares"
            raise ValueError(msg)
        return int(await self._redis.delete(*(self._stream_key(topic) for topic in Topic)))

    async def sweep_orphaned_queues(
        self, live_projects: Collection[str], *, quiet_s: float = QUEUE_SWEEP_QUIET_S
    ) -> dict[str, int]:
        """Delete the queue keys of every project not in *live_projects*, across the whole prefix.

        Nothing else ever removes them: the worktree GC deletes a project's graph data, and
        ``atlas project rm`` is manual, so each abandoned worktree left two streams on the
        shared Valkey for good -- 46k never-delivered events in one, 130 days old in another.

        Only keys that parse as ``{prefix}:{project}:{suffix}`` for a suffix this bus writes,
        and hold the type it writes there, are candidates; the rate limiter's
        ``{prefix}:rl:{model}:*`` and anything foreign never match. A project is skipped while
        anything says it may be alive: a held indexer lease, a pending yield request, a stream
        entry or a consumer touch newer than *quiet_s*. The lease is checked again inside the
        delete, atomically, so an indexer that starts in between keeps its streams.

        Returns ``{project: entries removed}`` for each project whose keys were deleted.
        """
        # A monorepo's streams and lease are its root's, but the root gets a Project node only
        # when it holds files outside every sub-project -- so ``mono`` may own the queue while
        # only ``mono/a`` is in the graph. Every ``/``-prefix of a live name counts as live; a
        # branch's own ``/`` only ever spares more, never less.
        live = set(live_projects)
        for name in live_projects:
            live.update(name[:i] for i, ch in enumerate(name) if ch == "/")
        by_project: dict[str, dict[str, bytes]] = {}
        prefix = self._prefix + ":"
        async for raw in self._redis.scan_iter(match=_glob_escape(prefix) + "*", count=1000):
            key = raw.decode() if isinstance(raw, bytes) else raw
            project, _, suffix = key[len(prefix) :].rpartition(":")
            if project and suffix in _PROJECT_KEY_SUFFIXES and project not in live:
                by_project.setdefault(project, {})[suffix] = raw

        removed: dict[str, int] = {}
        for project, keys in sorted(by_project.items()):
            entries = await self._quiet_project_entries(keys, quiet_s)
            if entries is None:
                continue
            lease = f"{prefix}{project}:indexer-lease"
            script = (
                "if redis.call('exists', KEYS[1]) == 1 then return -1 end return redis.call('del', unpack(KEYS, 2))"
            )
            deleted = await self._redis.eval(  # ty: ignore[invalid-await]  # stub widened to Awaitable[str] | str
                script, 1 + len(keys), lease, *keys.values()
            )
            if int(deleted) < 0:
                continue
            logger.info(
                "Queue sweep: removed '{}' ({} undelivered entries in {} key(s)) — no such project in the graph",
                project,
                entries,
                int(deleted),
            )
            removed[project] = entries
        return removed

    async def _quiet_project_entries(self, keys: dict[str, bytes], quiet_s: float) -> int | None:
        """How many entries a project's streams hold, or None if anything about it is recent
        or not the shape this bus writes."""
        if "indexer-lease" in keys or "indexer-yield" in keys:
            return None  # both carry a TTL: present means someone renewed it within a minute
        seconds, micros = await self._redis.time()
        cutoff_ms = (seconds + micros / 1e6 - quiet_s) * 1000
        entries = 0
        for raw in keys.values():
            if await self._redis.type(raw) not in (b"stream", "stream"):
                return None
            info = await self._redis.xinfo_stream(raw)
            last_id = _field(info, "last-generated-id") or b"0-0"
            last_ms = int((last_id.decode() if isinstance(last_id, bytes) else str(last_id)).partition("-")[0])
            if last_ms > cutoff_ms:
                return None
            for group in await self._redis.xinfo_groups(raw):
                name = _field(group, "name")
                for consumer in await self._redis.xinfo_consumers(raw, name):
                    if int(_field(consumer, "idle") or 0) < quiet_s * 1000:
                        return None
            entries += int(_field(info, "length") or 0)
        return entries
