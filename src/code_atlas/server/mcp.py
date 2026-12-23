"""MCP server for Code Atlas.

Exposes the Memgraph graph database to AI coding agents via MCP tools.
Auto-starts file watcher + pipeline when Valkey is reachable; falls back
to query-only mode otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import re
import time
import urllib.parse
import urllib.request
import warnings
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from loguru import logger
from mcp import MCPDeprecationWarning, MCPError
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import NoBackChannelError
from mcp_types import NotificationParams, ToolAnnotations
from neo4j.graph import Path as GraphPath
from pydantic import Field
from pydantic_core import to_jsonable_python

from code_atlas import __version__
from code_atlas.backends import graph_backend_label, use_backends, use_queue
from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.dream import VaultRoot, build_dream_report, report_to_dict
from code_atlas.graph.client import (
    _VIEW_PRELUDE,
    GraphClient,
    QueryTimeoutError,
    VectorDimensionError,
    _edge_ok,
    _node_ok,
)
from code_atlas.graph.protocol import View
from code_atlas.hooks import embeddings_known_ok, main_checkout, read_session_cwd, remember_embeddings_ok
from code_atlas.indexing.daemon import DaemonManager
from code_atlas.indexing.orchestrator import (
    StalenessChecker,
    StalenessInfo,
    assert_embedding_dimension_matches,
    overlay_behind,
)
from code_atlas.schema import (
    _CODE_LABELS,
    _DOC_LABELS,
    _EMBED_CHUNK_LABELS,
    _EMBEDDABLE_LABELS,
    _EXTERNAL_LABELS,
    _MARKER_LABELS,
    _TEXT_SEARCHABLE_LABELS,
    OVERLAY_PREFIX,
    SCHEMA_VERSION,
    CallableKind,
    NodeLabel,
    RelType,
    TypeDefKind,
    ValueKind,
    Visibility,
)
from code_atlas.search.embeddings import EmbedClient, EmbeddingError, preload_litellm
from code_atlas.search.engine import (
    CompactNode,
    SearchMode,
    SearchType,
    UnknownCheckoutError,
    analysis_path,
    expand_context,
    expand_scope,
    filter_raw_records,
    matches_test_pattern,
    narrow_for_analysis,
    parse_checkout,
    resolve_view,
)
from code_atlas.search.engine import hybrid_search as _hybrid_search
from code_atlas.search.guidance import (
    _RELATIONSHIP_SUMMARY,
    CYPHER_EXAMPLES,
    ValidationIssue,
    find_write_operation,
    get_guide,
    plan_strategy,
    validate_cypher_explain,
    validate_cypher_static,
)
from code_atlas.server.analysis import (
    _DEFAULT_BLAST_EDGE_TYPES,
    _DEFAULT_TRACE_EDGE_TYPES,
    _padded_limit,
    more_available_notice,
    truncation_notice,
)
from code_atlas.server.analysis import analyze_repo as _analyze_repo
from code_atlas.server.analysis import blast_radius as _blast_radius
from code_atlas.server.analysis import generate_diagram as _generate_diagram
from code_atlas.server.analysis import trace_path as _trace_path
from code_atlas.server.health import run_health_checks
from code_atlas.settings import AtlasSettings, SearchSettings, derive_project_name, find_git_root
from code_atlas.telemetry import get_metrics, get_tracer, init_telemetry, mark_span_error, shutdown_telemetry

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from code_atlas.events import EventBus
    from code_atlas.search.ratelimit import Limiter

_tracer = get_tracer(__name__)

# ---------------------------------------------------------------------------
# Application context
# ---------------------------------------------------------------------------

# Set per tool, not in the registration wrapper: a tool that writes must not inherit it.
_READ_ONLY = ToolAnnotations(read_only_hint=True)

_LIMIT_RE = re.compile(r"\bLIMIT\s+\d+", re.IGNORECASE)

_DEFAULT_LIMIT = 20
_MAX_LIMIT = 100
_DOCSTRING_TRUNCATE = 200


def _ready_event() -> asyncio.Event:
    """Default ``first_index_ready`` — already set.

    Ordinary restarts against an already-provisioned backend (the common
    case, and every existing caller that builds an ``AppContext`` without
    passing this explicitly) must never block on it.
    """
    event = asyncio.Event()
    event.set()
    return event


@dataclass
class AppContext:
    graph: GraphClient
    #: Owned by the lifespan, shared with the daemon and the health check. Held here
    #: rather than reached for through `daemon.bus`, which is None whenever indexing is
    #: off and left the health check opening a second connection to answer "are you
    #: reachable".
    bus: EventBus
    settings: AtlasSettings
    embed: EmbedClient | None
    #: The process's embedding rate limiter, from the same `use_backends` scope as `bus`.
    #: Every embed client built here -- the query client, the daemon's, a root switch's
    #: replacement -- paces through it rather than opening a connection of its own.
    limiter: Limiter
    staleness: StalenessChecker | None = None
    daemon: DaemonManager = field(default_factory=DaemonManager)
    resolved_root: Path | None = field(default=None, repr=False)
    roots_checked: bool = field(default=False, repr=False)
    #: The embedding service did not answer last time. `embed` is kept: one server outlives
    #: many sessions over HTTP, so the service must be able to come back.
    embed_down: bool = field(default=False, repr=False)
    embed_probe: asyncio.Task | None = field(default=None, repr=False)
    embed_probe_after: float = field(default=0.0, repr=False)
    #: The startup build of `embed` and its provider probe, run after the handshake rather
    #: than before it. `embed` is None until it finishes; see `_embeddings_settled`.
    embed_setup: asyncio.Task | None = field(default=None, repr=False)
    #: One context serves every client (any transport but stdio), so nothing here may
    #: follow, or remember having told, a single one of them.
    shared: bool = field(default=False, repr=False)
    needs_first_index: bool = field(default=False, repr=False)
    first_index_ready: asyncio.Event = field(default_factory=_ready_event, repr=False)
    #: What the process started on: its checkout's settings, and the bus bound to that
    #: checkout's project. Following the session into a worktree rebinds `settings` and
    #: `bus`; following it back restores these two.
    launch_settings: AtlasSettings | None = field(default=None, repr=False)
    launch_bus: EventBus | None = field(default=None, repr=False)
    #: The project the bus and indexer are bound to. Tracked rather than re-derived: a
    #: worktree's name carries its branch, so a `git switch` inside it renames the project
    #: under an unchanged root, and only the remembered name can notice.
    bound_project: str = field(default="", repr=False)
    launch_project: str = field(default="", repr=False)
    #: The queue scope opened for a worktree's bus, closed when the session leaves it.
    root_queue: AsyncExitStack | None = field(default=None, repr=False)
    #: The background start of the current daemon (a catch-up can take minutes).
    indexing_task: asyncio.Task | None = field(default=None, repr=False)
    catchup: bool = field(default=True, repr=False)
    auto_index: bool = field(default=True, repr=False)
    started_at: float = field(default_factory=time.time, repr=False)
    switch_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    #: The (root, project) whose switch failed, and when it may be tried again.
    failed_move: tuple[Path, str] | None = field(default=None, repr=False)
    retry_move_after: float = field(default=0.0, repr=False)
    #: The (checkpoint, HEAD) whose stale details this session was already shown.
    stale_reported: tuple[str, str | None] | None = field(default=None, repr=False)
    #: The last overlay view per scope, with what it was built from (`resolve_view`'s cache).
    view_cache: dict[Any, tuple[Any, View]] = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# MCP Roots helpers
# ---------------------------------------------------------------------------

_ROOTS_TIMEOUT = 2.0  # seconds — fast fail for broken/missing clients

# Named rather than inlined at the call site so a test can shrink it. As a literal it was
# unpatchable, and the two tests that exercise the timeout branch had no choice but to sit
# through the real five seconds -- a third of that suite's runtime in two tests.
_STALENESS_TIMEOUT_S = 5.0

# How soon after a failed attempt a search may try an unreachable embedding service again.
_EMBED_PROBE_COOLDOWN_S = 30.0

# How many of the files changed since the index checkpoint an answer lists, before "+ N more files".
_CHANGED_FILES_SHOWN = 10


def _file_uri_to_path(uri: str) -> Path:
    """Convert a ``file://`` URI to a local :class:`Path` (cross-platform)."""
    parsed = urllib.parse.urlparse(uri)
    return Path(urllib.request.url2pathname(parsed.path))


async def _try_list_roots(ctx: Context) -> Path | None:
    """Attempt to get the first root from the MCP client, with timeout.

    Returns ``None`` on any failure (timeout, no roots, no session) -- and always on protocol
    2026-07-28, which has no server-to-client requests to ask with. Only clients on an older
    protocol answer this.
    """
    try:
        # The warning fires on the call, not the await, so this never holds the (process-wide)
        # filter across a suspension point.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MCPDeprecationWarning)
            request = ctx.session.list_roots()
        result = await asyncio.wait_for(request, timeout=_ROOTS_TIMEOUT)
        roots = result.roots if hasattr(result, "roots") else result
        if roots:
            uri = str(roots[0].uri)
            if uri.startswith("file://"):
                return _file_uri_to_path(uri)
    except NoBackChannelError:
        logger.debug("Client protocol has no roots/list")
    except Exception as exc:
        logger.debug("roots/list failed: {!r}", exc)
    return None


def _settings_for_root(launch: AtlasSettings, root: Path) -> AtlasSettings:
    """Settings for *root*: its own committed config, on this process's infrastructure.

    A worktree checks out ``atlas.toml`` but never ``atlas.local.toml``, which is gitignored.
    Read on its own, a worktree would lose the ``[backend]`` and ``[embeddings]`` this process
    runs on -- and index under a different embedding model than the graph it writes into. A
    root with a local file of its own keeps it.
    """
    if (root / "atlas.local.toml").is_file():
        return AtlasSettings(project_root=root)
    return AtlasSettings(project_root=root, backend=launch.backend, embeddings=launch.embeddings)


async def _switch_root(app: AppContext, new_root: Path) -> None:
    """Serve and index *new_root* instead: settings, bus, indexer lease, watcher.

    The bus is the part a switch used to keep. Streams, consumer groups and the indexer lease
    are all keyed by project, and a bus is bound to one project when it is built -- so a
    switch that kept the launch bus indexed the worktree through the launch checkout's
    streams, under the launch checkout's lease, and stood down every other session's indexer
    for a checkout this one no longer watched.

    The new settings and bus come first: a config that does not parse or a queue that does not
    answer must leave this server serving and indexing where it was.
    """
    launch = app.launch_settings or app.settings
    new_project = derive_project_name(new_root)
    launch_project = app.launch_project or derive_project_name(launch.project_root)
    new_queue = AsyncExitStack()
    try:
        if new_root == launch.project_root.resolve() and new_project == launch_project:
            settings, bus = launch, app.launch_bus or app.bus
        else:
            settings = _settings_for_root(launch, new_root)
            bus, _limiter = await new_queue.enter_async_context(
                use_queue(settings, limiter=app.limiter, project_name=new_project)
            )
            # A network queue connects on first use, and the new indexer gives up without one.
            if app.auto_index and bus is not None:
                await bus.ping()
        if settings.embeddings.enabled:
            # On the NEW root's settings, which build the EmbedClient below: a root with its own
            # atlas.local.toml may enable what the launch config did not, and then nothing has
            # preloaded. Before any state changes, and before that client touches litellm: on
            # the loop thread a cold import would hold every session for ~4s.
            await preload_litellm()
        if app.indexing_task is not None:
            app.indexing_task.cancel()
            # Not awaited itself: suppressing its cancellation would swallow our own, and the
            # poller would carry on while the shutdown waits for it.
            await asyncio.wait({app.indexing_task})
            app.indexing_task = None
        await app.daemon.stop()
    except BaseException:
        await new_queue.aclose()
        raise
    app.daemon = DaemonManager()
    old_queue, app.root_queue = app.root_queue, new_queue
    app.settings, app.bus = settings, bus  # ty: ignore[invalid-assignment]
    app.resolved_root = new_root
    app.bound_project = new_project
    app.staleness = StalenessChecker(new_root)

    # The backends -- and so the limiter -- stay the process's; only the embed client, which
    # holds no connection, is rebuilt. Its service may be another one, so it starts as up.
    enabled = app.settings.embeddings.enabled
    if app.embed_setup is not None:
        # Still building the old root's client, which would land on top of this one.
        app.embed_setup.cancel()
    app.embed = EmbedClient(app.settings.embeddings, limiter=app.limiter) if enabled else None
    app.embed_down = False

    # In the background, as at startup: a worktree's first index is a full one, and a
    # tool call must not wait minutes for it.
    app.indexing_task = _spawn_indexing(
        app.daemon,
        app.settings,
        app.graph,
        app.bus,
        limiter=app.limiter,
        catchup=app.catchup,
        auto_index=app.auto_index,
        first_index_ready=asyncio.Event(),
    )
    if old_queue is not None:
        await old_queue.aclose()


def _is_project_root(path: Path) -> bool:
    """True when *path* is a plausible Atlas project root — it has its own
    ``atlas.toml`` or is a git root.

    Guards the roots probe from silently hijacking the served project namespace
    with an incidental subdirectory or unrelated folder the MCP client happens
    to advertise (which would orphan the configured/indexed project).
    """
    return (path / "atlas.toml").is_file() or find_git_root(path) == path


# How often the server re-reads where the session works and which branch that is, so indexing
# follows without waiting for a tool call. A poll is a few small file reads.
_FOLLOW_POLL_S = 5.0
# How soon a switch that failed is tried again: the queue may have been down for a moment.
_MOVE_RETRY_S = 60.0
# A cwd record from before this server started is only trusted this far back: older, and it
# may belong to a dead Claude Code process whose pid this one inherited.
_CWD_RECORD_GRACE_S = 300.0


def _serves(app: AppContext, root: Path) -> bool:
    """Whether this server already serves *root* -- the same checkout, still on the same branch."""
    if root != app.settings.project_root.resolve():
        return False
    return derive_project_name(root) == (app.bound_project or derive_project_name(root))


def _same_repository(a: Path, b: Path) -> bool:
    return (main_checkout(a) or a) == (main_checkout(b) or b)


async def _move_to(app: AppContext, root: Path | None) -> None:
    """Switch to *root* (``None``: the served one, under its current name) unless that is served already."""

    def target() -> tuple[Path, str] | None:
        to = root or app.settings.project_root.resolve()
        if _serves(app, to):
            return None
        move = (to, derive_project_name(to))
        return None if move == app.failed_move and time.monotonic() < app.retry_move_after else move

    if target() is None:
        return
    async with app.switch_lock:
        move = target()  # another caller may have moved meanwhile
        if move is None:
            return
        logger.info("Moving to {} — serving and indexing {}", *move)
        try:
            await _switch_root(app, move[0])
        except Exception:
            app.failed_move, app.retry_move_after = move, time.monotonic() + _MOVE_RETRY_S
            logger.exception("Could not switch to {} — staying on {}", move[1], _bound_project(app))
            raise
        app.failed_move = None


async def _follow_session_cwd(app: AppContext) -> bool:
    """Re-root onto the checkout the session is working in, as its hooks recorded it.

    Claude Code never tells an MCP server about a worktree: roots/list keeps naming the
    launch directory, and this process's cwd never moves. The hooks see every move, so they
    write it down (``hooks.record_session_cwd``) and this reads it. The rule is the git root
    of that cwd -- a ``cd`` inside the checkout stays on its root, anything under
    ``.claude/worktrees/X`` is X -- and only within this repository: a server configured for
    one repository does not wander into another because the session looked at it.

    Without a record, and always on a shared server, the checkout stays and only its name is
    followed: a `git switch` in a worktree makes it another project, and the old one is deleted
    by whichever indexer next cleans up (``gc_worktree_projects``).

    Returns whether there is a record at all; when there is, it outranks MCP roots.
    """
    cwd = None if app.shared else read_session_cwd(since=app.started_at - _CWD_RECORD_GRACE_S)
    if cwd is None:
        await _move_to(app, None)
        return False
    root = find_git_root(cwd)
    if root is None:
        return True
    root = root.resolve()
    launch = app.launch_settings or app.settings
    if _same_repository(root, launch.project_root.resolve()):
        await _move_to(app, root)
    return True


async def _follow_session_cwd_forever(app: AppContext) -> None:
    while True:
        await asyncio.sleep(_FOLLOW_POLL_S)
        with contextlib.suppress(Exception):  # logged inside; the next move is retried
            await _follow_session_cwd(app)


def _bound_project(app: AppContext) -> str:
    """The project this server's indexer writes to.

    Not re-derived from the root: a worktree's name carries its branch, so after a `git switch`
    that names a project nobody indexes until the server has moved to it.
    """
    return app.bound_project or derive_project_name(app.settings.project_root)


async def _served_project(app: AppContext) -> str:
    """The project a query defaults to.

    This checkout's -- unless it is a worktree the session just moved into whose first index
    has not finished, which is answered from the launch checkout until it has: a slightly
    stale answer beats an empty one, the same trade the hooks make. A launch checkout that is a
    worktree itself may be gone: a branch switch renames it, and the cleanup deletes the old name.
    """
    name = _bound_project(app)
    launch = app.launch_settings
    if launch is None or app.settings is launch:
        return name
    if await app.graph.get_project_git_hash(name) is not None:
        return name
    fallback = app.launch_project or derive_project_name(launch.project_root)
    return fallback if await app.graph.get_project_git_hash(fallback) is not None else name


async def _maybe_update_root(app: AppContext, ctx: Context) -> None:
    """On first tool call, try MCP roots.  Restart daemon if root changed.

    Short-circuits immediately after first check via ``roots_checked`` flag.
    """
    if app.roots_checked:
        return
    app.roots_checked = True

    root = await _try_list_roots(ctx)
    if root is None:
        logger.debug("MCP roots unavailable — keeping current root: {}", app.settings.project_root)
        return

    root = root.resolve()
    current = app.settings.project_root.resolve()
    if root == current:
        logger.debug("MCP root matches current root: {}", current)
        return

    if not _is_project_root(root):
        logger.warning(
            "MCP client root {} is not an Atlas project (no atlas.toml, not a git root) — "
            "keeping the configured project {}; queries stay scoped to the indexed project.",
            root,
            current,
        )
        return

    logger.info("MCP root differs from current root ({} → {}), switching…", current, root)
    async with app.switch_lock:
        await _switch_root(app, root)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_app_ctx(ctx: Context) -> AppContext:
    """Extract AppContext from the MCP request context."""
    return cast("AppContext", ctx.request_context.lifespan_context)


_INDEX_READY_TIMEOUT_S = 600.0  # bounded wait for first-index catch-up before failing loudly


class IndexNotReadyError(Exception):
    """Raised by :func:`_ensure_root` when a genuinely fresh backend's first-index
    catch-up doesn't complete within the bounded wait — see ``INDEX_REQUIRED``."""


async def _ensure_root(ctx: Context, *, require_index: bool = True) -> AppContext:
    """Extract AppContext, ensure MCP roots have been checked, and gate on first-index readiness.

    On a genuinely fresh backend (``needs_first_index``), tool calls block until the
    daemon's startup catch-up index completes (``first_index_ready``), bounded by
    ``_INDEX_READY_TIMEOUT_S`` so an unreachable queue fails fast instead of hanging
    forever. *require_index=False* (health_check, index_status) skips the wait so a
    caller can still see why other tools are blocked.

    A shared server never leaves its checkout: following one client's session or roots would
    change the project under the others.
    """
    app = _get_app_ctx(ctx)
    try:
        followed = await _follow_session_cwd(app)
    except Exception:
        followed = True  # logged; answer from where this server already is
    if not followed and not app.shared:
        await _maybe_update_root(app, ctx)
    if require_index and app.needs_first_index and not app.first_index_ready.is_set():
        try:
            await asyncio.wait_for(app.first_index_ready.wait(), timeout=_INDEX_READY_TIMEOUT_S)
        except TimeoutError as exc:
            msg = (
                "Backend has never been indexed and the first-index catch-up did not "
                "complete in time. Check health_check/index_status for pipeline state."
            )
            raise IndexNotReadyError(msg) from exc
    return app


def _serialize_value(value: Any) -> Any:  # noqa: PLR0911
    """Recursively convert neo4j graph objects to plain JSON-serializable values.

    Handles Node, Relationship and Path objects, including when nested inside lists
    (e.g. ``collect(n)`` results) — not just top-level record values — and the driver's
    own date/time types, which no JSON encoder knows.
    """
    if isinstance(value, list):
        return [_serialize_value(v) for v in value]
    if hasattr(value, "items") and hasattr(value, "labels"):
        # neo4j Node object
        node_dict = dict(value.items())
        node_dict["_labels"] = sorted(value.labels)
        return {k: _serialize_value(v) for k, v in node_dict.items()}
    if hasattr(value, "items") and hasattr(value, "type") and hasattr(value, "nodes"):
        # neo4j Relationship object
        rel_dict = dict(value.items())
        rel_dict["_type"] = value.type
        return {k: _serialize_value(v) for k, v in rel_dict.items()}
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    if isinstance(value, GraphPath):
        return {
            "nodes": [_serialize_value(n) for n in value.nodes],
            "relationships": [_serialize_value(r) for r in value.relationships],
        }
    if hasattr(value, "iso_format"):  # neo4j.time.*
        return value.iso_format()
    return value


def _serialize_node(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a neo4j record containing Node/Relationship objects (including
    those nested inside lists from aggregations) to plain JSON-serializable dicts."""
    return {key: _serialize_value(value) for key, value in record.items()}


_CYPHER_VIEW_NOTE = (
    "cypher_query reads the physical graph, every checkout's copy included (ADR-0057). Returned nodes "
    "and relationships this session's checkout does not see carry _atlas_hidden: 'shadowed' (a main "
    "node whose file this worktree changed: its own copy replaces it) or 'out_of_view' (another "
    "worktree's node, or an OVL_ edge of another worktree). Aggregates and scalar columns are physical "
    "and carry no mark: count() and collect() count every copy. To answer for this checkout only, "
    "filter with the idiom in schema_info's `overlay` section."
)

# The WHERE idiom cannot be a function (find_write_operation refuses any dotted call it does
# not know), so schema_info teaches the text itself -- rendered from the same helpers every
# overlay-view read uses, in the WITH-bound form only (plan C23).
_OVERLAY_IDIOM = (
    f"{_VIEW_PRELUDE} MATCH (a)-[r:CALLS|OVL_CALLS]->(b) WHERE {_node_ok('a')} AND {_node_ok('b')} AND {_edge_ok('r')}"
)
_OVERLAY_SCHEMA: dict[str, Any] = {
    "summary": (
        "A linked worktree may be indexed as an overlay on its main checkout (ADR-0057): its project "
        "holds only the files it changed, and every other file is read from main's nodes. An edge the "
        "overlay adds onto main's nodes keeps its type under the OVL_ prefix (OVL_CALLS, OVL_IMPORTS, "
        "...; never listed in relationship_types) and carries `view`, the overlay's project name."
    ),
    "mixed_uids": (
        "An overlay session's answers mix '{worktree}:...' uids (files it changed) with '{main}:...' "
        "uids (files it left alone); both are valid inputs everywhere."
    ),
    "physical_reads": (
        "cypher_query answers from the physical graph: every checkout's copy, marked _atlas_hidden "
        "('shadowed' or 'out_of_view') where this checkout does not see it. Aggregates are physical."
    ),
    "parameters": {
        "$atlas_shadow_map": "'<main project>|<file_path>' -> true for every main file this checkout replaced",
        "$atlas_hidden_map": "project -> true for every worktree project this checkout does not see",
        "$atlas_view": "overlay project -> true for every overlay whose OVL_ edges this checkout admits",
        "$atlas_projects": "this checkout's search scope",
    },
    "where_idiom": _OVERLAY_IDIOM,
    "example": (
        f"{_VIEW_PRELUDE} MATCH (caller)-[r:CALLS|OVL_CALLS]->(f:Callable {{name: 'my_function'}}) "
        f"WHERE {_node_ok('caller')} AND {_node_ok('f')} AND {_edge_ok('r')} RETURN caller.uid, f.uid"
    ),
    "notes": (
        "Bind the parameters with the leading WITH, as shown, before the first MATCH: read inside a "
        "filter lambda a $parameter is re-evaluated per expanded edge. Carry m, h and v through every "
        "later WITH. Every name is bound in every session; in one with no worktree indexed the maps are "
        "empty and the idiom filters nothing."
    ),
}


def _mark_hidden(value: Any, view: View) -> None:
    """Mark, in place, every serialized node and relationship in *value* that *view* does not
    show: ``_atlas_hidden: "shadowed" | "out_of_view"`` (plan PR5). cypher_query answers from the
    physical graph and never drops a row (plan C12), so this is how an agent tells."""
    if isinstance(value, list):
        for item in value:
            _mark_hidden(item, view)
        return
    if not isinstance(value, dict):
        return
    if "_labels" in value and isinstance(project := value.get("project_name"), str):
        if project in view.hidden:
            value["_atlas_hidden"] = "out_of_view"
        elif not view.visible(project, value.get("file_path"), value["_labels"]):
            value["_atlas_hidden"] = "shadowed"
    elif (
        isinstance(rel := value.get("_type"), str)
        and rel.startswith(OVERLAY_PREFIX)
        and value.get("view") not in view.views
    ):
        value["_atlas_hidden"] = "out_of_view"
    for item in list(value.values()):
        _mark_hidden(item, view)


def _compact_node(record: dict[str, Any], *, detail: str = "summary") -> dict[str, Any]:
    """Extract compact metadata from a node record.

    *detail* controls output verbosity:
    - ``"summary"`` (default): truncated docstring, no source code.
    - ``"full"``: full docstring, includes source code.
    """
    node = record.get("node") or record.get("n")
    if node is None:
        return _serialize_node(record)

    props = dict(node.items()) if hasattr(node, "items") else (node if isinstance(node, dict) else {})

    compact: dict[str, Any] = {}
    for key in (
        "uid",
        "name",
        "qualified_name",
        "kind",
        "file_path",
        "line_start",
        "line_end",
        "signature",
        "visibility",
    ):
        if key in props:
            compact[key] = props[key]

    docstring = props.get("docstring")
    if docstring:
        if detail == "full":
            compact["docstring"] = docstring
        else:
            compact["docstring"] = docstring[:_DOCSTRING_TRUNCATE] + (
                "..." if len(docstring) > _DOCSTRING_TRUNCATE else ""
            )

    if detail == "full":
        source = props.get("source")
        if source:
            compact["source"] = source

    if hasattr(node, "labels"):
        compact["_labels"] = sorted(node.labels)

    # Preserve score/similarity from search results
    for score_key in ("score", "similarity"):
        if score_key in record:
            compact[score_key] = record[score_key]

    return compact


def _compact_node_to_dict(node: CompactNode, *, include_source: bool = True) -> dict[str, Any]:
    """Serialize a CompactNode dataclass to a plain dict for JSON output.

    *include_source*: when ``False``, omits the ``source`` field (used for
    neighborhood nodes in ``get_context`` to reduce payload).
    """
    out: dict[str, Any] = {
        "uid": node.uid,
        "name": node.name,
        "qualified_name": node.qualified_name,
        "kind": node.kind,
        "file_path": node.file_path,
    }
    if node.line_start is not None:
        out["line_start"] = node.line_start
    if node.line_end is not None:
        out["line_end"] = node.line_end
    if node.signature:
        out["signature"] = node.signature
    if node.docstring:
        out["docstring"] = node.docstring[:_DOCSTRING_TRUNCATE] + (
            "..." if len(node.docstring) > _DOCSTRING_TRUNCATE else ""
        )
    if include_source and node.source:
        out["source"] = node.source
    if node.labels:
        out["_labels"] = node.labels
    if node.stale is not None:
        out["stale"] = node.stale
    if node.anchor_hash is not None:
        out["anchor_hash"] = node.anchor_hash
    return out


def _backend_note(graph: Any) -> dict[str, Any]:
    """Announce the embedded backend, and stay silent about the supported one.

    An undeclared graph backend falls back to SQLite whenever Memgraph is unreachable, so on
    a machine without Docker running this is the default outcome rather than an exotic
    one — and ADR-0015 calls SQLite explicitly not a parity replacement. Until now the
    identity appeared only in log lines an MCP stdio client never sees, so an agent had
    no way to know which engine answered it.

    Emitted only in the degraded case: adding a field to every healthy result would cost
    tokens on every call to say nothing.
    """
    from code_atlas.backends.sqlite_graph import SqliteGraphClient  # noqa: PLC0415

    if not isinstance(graph, SqliteGraphClient):
        return {}
    return {
        "backend": "sqlite-embedded",
        "backend_warning": (
            "Answered by the embedded SQLite fallback, not Memgraph. Community detection is "
            "unavailable and some analyses differ. Run health_check for detail."
        ),
    }


def _result(
    records: list[dict[str, Any]],
    *,
    limit: int,
    query_ms: float,
    total: int | None = None,
    has_more: bool = False,
    remedy: str = "raise `limit` (max 100), or narrow the query",
) -> dict[str, Any]:
    """Consistent result envelope.

    Three states, and the third exists because conflating it with the first is how
    the truncation contract came to lie (ATL-111):

    * *total* known, nothing cut — ``truncated: False``.
    * *total* known, rows cut — ``{shown, total, cut, remedy}``.
    * *total* unknown but rows were cut — pass ``has_more=True`` and get
      ``{shown, total: None, cut: None, has_more: True, remedy}``. A caller reading
      ``cut`` sees "unknown" rather than a number that cannot be right.

    Leaving both ``total`` and ``has_more`` unset still yields ``False``, which is
    correct only where the caller genuinely knows nothing was withheld — a user-written
    Cypher LIMIT, or a list built from a bounded set. It is not a default to reach for.
    """
    if total is not None:
        truncated: Any = truncation_notice(min(limit, total), total, remedy)
    elif has_more:
        truncated = more_available_notice(len(records), remedy)
    else:
        truncated = False
    return {
        "results": records,
        "count": len(records),
        "truncated": truncated,
        "query_ms": round(query_ms, 1),
    }


def _error(message: str, *, code: str) -> dict[str, Any]:
    """Error envelope."""
    return {"error": message, "code": code}


def _clamp_limit(limit: int | None) -> int:
    """Clamp limit to [1, 100], default 20."""
    if limit is None:
        return _DEFAULT_LIMIT
    return max(1, min(limit, _MAX_LIMIT))


def _resolve_test_patterns(search_settings: SearchSettings, exclude_tests: bool | None) -> tuple[str, ...]:
    """Resolve an analyze_repo-family tool's test_patterns tuple.

    Mirrors hybrid_search's exclude_tests resolution: an explicit True/False
    overrides the settings default; None defers to search.test_filter.
    """
    do_tests = search_settings.test_filter if exclude_tests is None else exclude_tests
    return tuple(search_settings.test_patterns) if do_tests else ()


_MAX_TRAVERSAL_DEPTH = 10


def _clamp_depth(depth: int) -> int:
    """Clamp a trace_path/blast_radius traversal depth to [1, 10]."""
    return max(1, min(depth, _MAX_TRAVERSAL_DEPTH))


def _parse_rel_types(rel_types: str, default: tuple[str, ...]) -> tuple[tuple[str, ...], dict[str, Any] | None]:
    """Parse the comma-separated ``edge_types`` param against RelType. Empty = *default*."""
    if not rel_types:
        return default, None
    parsed = tuple(t.strip() for t in rel_types.split(",") if t.strip())
    invalid = [t for t in parsed if t not in RelType]
    if invalid:
        valid = ", ".join(sorted(r.value for r in RelType))
        return default, _error(f"Invalid edge_types: {invalid}. Valid: {valid}", code="INVALID_EDGE_TYPES")
    return parsed, None


def _unverified_staleness(result: dict[str, Any], stale_mode: str) -> dict[str, Any]:
    """What to answer when freshness could not be established within the timeout.

    ``lock`` fails CLOSED. That mode exists precisely to refuse answers from a stale
    index, so serving one because the check timed out defeats the setting the user
    chose — the one place where carrying on is the wrong default (ATL-111).

    ``warn`` still answers, but says the check did not run. Returning the envelope
    untouched was the bug: an absent ``stale`` key is indistinguishable from a verified
    fresh one to anything looking for it.
    """
    if stale_mode == "lock":
        return _error(
            "Could not verify index freshness within 5s, and stale_mode is 'lock'. "
            "Re-run, or set [index] stale_mode = 'warn' to accept unverified results.",
            code="STALE_UNKNOWN",
        )
    return {**result, "stale": None, "stale_check": "timed_out"}


def _describe_staleness(app: AppContext, result: dict[str, Any], info: StalenessInfo) -> None:
    """Add the stale details to *result* once per checkpoint/HEAD pair, then a one-line note.

    A shared server gives the details every time: it cannot tell which client has seen them.
    """
    if not info.stale:
        app.stale_reported = None
        return
    pair = (info.last_indexed_commit, info.current_commit)
    if info.last_indexed_commit is not None and app.stale_reported == pair and not app.shared:
        # Already detailed once for this pair: repeating it on every answer is noise.
        result["stale_note"] = (
            f"index behind HEAD since {info.last_indexed_commit[:8]}, "
            f"{len(info.changed_files)} files changed (listed in an earlier reply)"
        )
        return
    result["stale_since"] = info.last_indexed_commit
    if info.changed_files:
        # Capped: the diff since the checkpoint rode along on every answer, and a
        # checkpoint days behind made each one ~165 kB -- truncated by the client.
        shown = info.changed_files[:_CHANGED_FILES_SHOWN]
        hidden = len(info.changed_files) - len(shown)
        result["changed_files"] = [*shown, f"+ {hidden} more files"] if hidden else shown
    if info.last_indexed_commit is not None:
        app.stale_reported = (info.last_indexed_commit, info.current_commit)


async def _base_staleness(app: AppContext, view: View) -> list[dict[str, Any]]:
    """Every overlay of *view* that has not caught up with its base: ``{checkout, base, seen,
    current}``, the base's content epoch it last reconciled against and the base's epoch now
    (ADR-0057, plan D11/D18). A reset base counts too: its ``base_generation`` changed. Empty
    outside an overlay view, and when the read cannot be made within the staleness budget --
    this is a warning, never a reason to refuse an answer (D18: not stale under ``lock``)."""
    out: list[dict[str, Any]] = []
    for name in view.views:
        try:
            inputs = await asyncio.wait_for(app.graph.get_view_inputs(name), timeout=_STALENESS_TIMEOUT_S)
        except Exception as exc:  # a warning that cannot be computed is left out
            logger.debug("Could not read the base epochs of {}: {}", name, exc)
            continue
        if overlay_behind(inputs):
            assert inputs is not None
            out.append(
                {
                    "checkout": name,
                    "base": inputs["base_project"],
                    "seen": inputs.get("base_epoch_seen"),
                    "current": inputs.get("base_content_epoch"),
                }
            )
    return out


async def _with_staleness(
    app: AppContext, result: dict[str, Any], *, scope: str = "", view: View | None = None
) -> dict[str, Any]:
    """Annotate a query result envelope with staleness info.

    - ``stale_mode == "ignore"``: return result unchanged.
    - ``stale_mode == "lock"`` and stale: return an error envelope.
    - ``stale_mode == "warn"``: add ``stale``, ``stale_since``, ``changed_files`` keys
      (the first 10 files, then ``"+ N more files"``). That detail is given once per
      checkpoint/HEAD pair; later answers carry ``stale`` plus a one-line ``stale_note``.

    When staleness is indeterminate (project never indexed or index in progress),
    ``stale`` is set to ``None`` rather than ``True``.

    Also adds ``indexing_pending`` (``{"file-changed": N, "embed-dirty": M}``) when the
    daemon is running and has a non-trivial backlog — lets a caller tell a stale index
    that's actively catching up (e.g. right after MCP startup) apart from one where
    nothing is happening.

    An answer read in an overlay *view* also carries ``base_stale`` when the overlay has not
    caught up with its base (``_base_staleness``) -- whatever the scope says, since an
    explicit project is exactly the query the checkout's own staleness check skips.
    """
    stale_mode = app.settings.index.stale_mode
    if stale_mode == "ignore":
        return result
    if view is not None and view.is_overlay and "error" not in result and (behind := await _base_staleness(app, view)):
        result["base_stale"] = behind
    if app.staleness is None:
        return result

    checker = app.staleness
    # Only check matching project — scope may be comma-separated
    if scope:
        scope_names = {s.strip() for s in scope.split(",") if s.strip()}
        if checker.project_name not in scope_names:
            return result

    try:
        info = await asyncio.wait_for(
            checker.check(app.graph, include_changed=(stale_mode == "warn")),
            timeout=_STALENESS_TIMEOUT_S,
        )
    except TimeoutError, QueryTimeoutError:
        logger.warning("Staleness check timed out")
        return _unverified_staleness(result, stale_mode)

    if stale_mode == "lock" and info.stale:
        msg = "Index is stale"
        if info.last_indexed_commit:
            msg += f" (last indexed: {info.last_indexed_commit[:8]})"
        msg += ". Re-index before querying."
        return _error(msg, code="STALE_INDEX")

    # warn mode (default)
    # Indeterminate: stale=True but never indexed (no stored commit)
    if info.stale and info.last_indexed_commit is None:
        result["stale"] = None  # indeterminate — never indexed or index in progress
    else:
        result["stale"] = info.stale
    _describe_staleness(app, result, info)

    # Surface live catchup/watch backlog when non-trivial — lets a caller tell
    # "stale, but actively catching up" apart from "stale, nothing is happening".
    # Guarded by the same short timeout as the staleness check above so a slow
    # backlog read can never hold up a query response.
    try:
        pending = await asyncio.wait_for(app.daemon.pending_event_counts(), timeout=5.0)
    except Exception:
        pending = None
    if pending and any(v > 0 for v in pending.values()):
        result["indexing_pending"] = pending

    return result


# Visibility ranking: lower = more relevant (public entities preferred)
_VISIBILITY_RANK: dict[str, int] = {"public": 0, "protected": 1, "internal": 2, "private": 3}


def _rank_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank disambiguation results by relevance.

    Sorting criteria (applied in order):
    0. Internal over external — ExternalSymbol/ExternalPackage stubs last
    1. Source over test — entities whose file_path does NOT contain "test" first
    2. Visibility — public > protected > internal > private
    3. Shorter qualified_name — more canonical entities first
    """

    def _sort_key(node: dict[str, Any]) -> tuple[int, int, int, int]:
        labels = node.get("_labels") or []
        is_external = 1 if any(lbl in ("ExternalSymbol", "ExternalPackage") for lbl in labels) else 0
        fp = (node.get("file_path") or "").lower()
        is_test = 1 if ("test" in fp) else 0
        vis = _VISIBILITY_RANK.get(node.get("visibility", "public"), 0)
        qn_len = len(node.get("qualified_name", ""))
        return (is_external, is_test, vis, qn_len)

    return sorted(results, key=_sort_key)


async def _enrich_with_calls(graph: GraphClient, results: list[dict[str, Any]], *, detail: str, view: View) -> None:
    """Inject caller/callee stats into *results* dicts in-place.

    In ``"full"`` mode, adds ``caller_count``, ``callee_count``, ``callers``
    (top-5 names), and ``callees`` (top-5 names).  In ``"summary"`` mode this
    is a no-op.
    """
    if detail != "full" or not results:
        return
    uids = [r["uid"] for r in results if "uid" in r]
    if not uids:
        return
    stats = await graph.batch_call_stats(uids, view=view)
    for r in results:
        uid = r.get("uid", "")
        st = stats.get(uid)
        if st:
            r["caller_count"] = st.caller_count
            r["callee_count"] = st.callee_count
            r["callers"] = st.caller_names
            r["callees"] = st.callee_names


async def _stored_model_mismatch(graph: GraphClient, settings: AtlasSettings, project: str) -> str | None:
    """The model *project* was embedded under, when that is not the configured one.

    Read per search, not remembered: `atlas index --reset-embeddings` runs in another process.
    Per project, not database-wide: the database default is whoever indexed last (ATL-135).
    """
    stored = await graph.get_project_embedding_model(project)
    return stored if stored is not None and stored != settings.embeddings.model else None


async def _embed_query(app: AppContext, text: str) -> list[float]:
    embed = app.embed
    assert embed is not None  # callers check
    try:
        return await embed.embed_one(text)
    except EmbeddingError:
        # Each failure takes seconds of retries. The next hybrid search probes at once, so a
        # single bad call costs one search its vectors. A root switch may have replaced the client.
        if app.embed is embed and not app.embed_down:
            app.embed_down, app.embed_probe_after = True, 0.0
        raise


@dataclass(frozen=True)
class _QueryEmbedder:
    """What hybrid search embeds its query with. It swallows a failure, so this records it."""

    app: AppContext

    async def embed_one(self, text: str) -> list[float]:
        return await _embed_query(self.app, text)


async def _probe_embedding_service(app: AppContext, embed: EmbedClient) -> None:
    if await embed.health_check() and app.embed is embed:  # a root switch may have replaced it
        app.embed_down = False
        logger.info("Embedding service is back — searching with vectors again")


async def _set_up_embeddings(app: AppContext, settings: AtlasSettings) -> None:
    """Build the query embedder and prove the provider answers -- after the handshake.

    Both ran in the lifespan, so ``initialize`` waited for them: ~4s importing litellm, then a
    billed provider call, and with the provider down its whole retry ladder (40s+ against a
    stopped TEI). A success within the day is taken from the session-start hook's cache rather
    than bought again, and a new one is recorded there; a failure never is.

    The outcome is the one the lifespan reached: unreachable means searching without vectors,
    with the same warning, until a later search's probe finds it back.
    """
    probed = False
    try:
        await preload_litellm()
        embed = EmbedClient(settings.embeddings, limiter=app.limiter)
        up = embeddings_known_ok(settings)
        if not up:
            with contextlib.suppress(Exception):
                up = probed = await embed.health_check()
    except Exception:
        logger.exception("Embedding client failed to start — searching without vectors")
        return
    if not up:
        logger.warning("Embedding service unreachable — searching without vectors until it answers.")
    app.embed, app.embed_down = embed, not up
    app.embed_probe_after = time.monotonic() + _EMBED_PROBE_COOLDOWN_S
    if probed:
        # After the client is installed, and never fatal: the cache only saves the next start a
        # billed call. On Windows the replace fails while the session-start hook or another
        # session has the file open, which is most likely exactly now, when they all start.
        try:
            remember_embeddings_ok(settings)
        except OSError as exc:
            logger.debug("Could not record the embedding check: {}", exc)


async def _embeddings_settled(app: AppContext, timeout_s: float) -> bool:
    """Wait up to *timeout_s* for the startup embedding setup. ``False`` while it is still running.

    Without the wait, a search in a session's first seconds finds no client and answers
    without vectors, which reads exactly like a provider that is down. The bound is the
    caller's: the setup itself can run far longer -- against a provider that hangs, the
    probe's retry ladder is four call timeouts plus its backoff, two minutes by default.
    """
    task = app.embed_setup
    if task is None or task.done():
        return True
    done, _ = await asyncio.wait({task}, timeout=timeout_s)
    return bool(done)


async def _hybrid_embedder(app: AppContext) -> _QueryEmbedder | None:
    """The embedder for hybrid search's vector channel, or ``None`` to search without it.

    While the service is down this answers ``None`` at once and probes in the background:
    a probe retries for seconds, and the other channels should not wait for it. The one wait
    is for the startup setup, whose answer nothing has yet -- and it is short, one health
    check's worth: the search answers without vectors rather than block on a provider that
    may be hanging. Vectors a mismatched model would drop are never waited for.
    """
    if not app.settings.embeddings.enabled:
        return None
    if await _stored_model_mismatch(app.graph, app.settings, _bound_project(app)):
        return None
    if not await _embeddings_settled(app, app.settings.health.check_timeout_s) or app.embed is None:
        return None
    if not app.embed_down:
        return _QueryEmbedder(app)
    probing = app.embed_probe is not None and not app.embed_probe.done()
    if not probing and time.monotonic() >= app.embed_probe_after:
        app.embed_probe_after = time.monotonic() + _EMBED_PROBE_COOLDOWN_S
        app.embed_probe = asyncio.get_running_loop().create_task(_probe_embedding_service(app, app.embed))
    return None


async def _resolve_view(app: AppContext, project: str = "") -> View:
    """The view a query reads in: an explicit *project* alone, else the served project's
    default scope -- itself, its monorepo sub-projects and ``knowledge.extra_vaults``
    (matching ``_resolve_hybrid_scope``'s explicit-scope branch).
    """
    if project:
        return await resolve_view(app.graph, project, include_subs=False, cache=app.view_cache)
    vaults = [v.project_name for v in app.settings.knowledge.extra_vaults]
    return await resolve_view(app.graph, await _served_project(app), vaults=vaults, cache=app.view_cache)


# The `checkout` override every query tool takes (plan C26). A union rather than a plain list
# so a caller may pass either an array or the string forms.
_CheckoutArg = Annotated[
    str | list[str],
    Field(
        "",
        description=(
            "Which checkout to answer for. Empty = this session's current checkout (in a worktree: "
            "its own changes, falling back to main for files it left alone). 'all' = every checkout "
            "of this repository combined, alone (not beside other names). Copies are not merged: every "
            "entity of a file a worktree changed appears once per version, and a full worktree's whole copy "
            "appears beside main's, so lists and counts include each. Or a list (JSON array or "
            "comma-separated) of checkout names, branch names or 'main', for their union. The "
            "answer's `checkout` names what it answered for."
        ),
    ),
]

# The tail of every analysis tool's description: whose code it reads, and which part of it.
_ANALYSIS_SCOPE = (
    " Answers for this session's checkout; pass checkout ('all', or names) to choose others. "
    "The answer's `checkout` names what it answered for. Under checkout='all' each checkout's copy is counted. "
    "It covers the project's directory narrowed by `path` (relative to it), monorepo sub-projects inside "
    "included, and shows file paths relative to that directory; on SQLite, the project's own files only."
)


async def _checkout_view(
    app: AppContext, checkout: str | list[str], project: str = ""
) -> tuple[View | None, dict[str, Any] | None]:
    """The view a query tool reads in, honouring its ``checkout`` override: ``(view, None)``, or
    ``(None, error)``. *project* is the tool's own project/scope argument: with no override it
    resolves as before; beside one it may only name projects the selected checkouts answer
    for, because otherwise the two disagree about what was asked."""
    try:
        names = parse_checkout(checkout)
    except ValueError as exc:
        return None, _error(str(exc), code="INVALID_ARGUMENT")
    if names is None:
        return None, None
    vaults = [v.project_name for v in app.settings.knowledge.extra_vaults]
    try:
        view = await resolve_view(
            app.graph, await _served_project(app), vaults=vaults, checkout=names, cache=app.view_cache
        )
    except UnknownCheckoutError as exc:
        return None, _error(str(exc), code="UNKNOWN_CHECKOUT")
    if outside := [p for p in (s.strip() for s in project.split(",")) if p and p not in view.projects]:
        return None, _error(
            f"checkout {names!r} and project/scope {outside!r} name different code. Pass only one of them: "
            "checkout selects checkouts of this repository, project/scope selects projects.",
            code="INVALID_ARGUMENT",
        )
    return view, None


async def _query_view(app: AppContext, checkout: str | list[str], project: str = "") -> View | dict[str, Any]:
    """``_checkout_view``, falling back to ``_resolve_view``: the view, or an error envelope."""
    override, error = await _checkout_view(app, checkout, project)
    return error or override or await _resolve_view(app, project)


async def _analysis_view(
    app: AppContext, checkout: str | list[str], project: str, path: str
) -> tuple[str, View, str] | dict[str, Any]:
    """The project an analysis tool reports on, the view it reads in and its ``path``, or an
    error envelope.

    An analysis covers a directory of a checkout (``narrow_for_analysis``): *project*'s
    directory -- else the view's first code project's, the session's own checkout or the first
    one ``checkout`` selected -- narrowed by *path*, sub-projects inside it included. A named
    project resolves its whole checkout, so a monorepo root covers its sub-projects and a
    sub-project its twin in an overlay."""
    override, error = await _checkout_view(app, checkout, project)
    if error is not None:
        return error
    if override is not None:
        view = override
    elif project:
        view = await resolve_view(app.graph, project, include_subs=True, cache=app.view_cache)
    else:
        view = await _resolve_view(app)
    label = project or (view.code_projects[0] if view.code_projects else await _served_project(app))
    path = analysis_path(path)
    narrowed = narrow_for_analysis(view, label, path)
    if narrowed is None:
        names = ", ".join(view.checkouts) or label
        return _error(f"{label!r} is not code of checkout {names}", code="INVALID_ARGUMENT")
    return label, narrowed, path


def _label_error(label: str) -> dict[str, Any] | None:
    """The error for an unknown *label*, or None."""
    if label and label not in NodeLabel:
        valid = ", ".join(sorted(lbl.value for lbl in NodeLabel))
        return {"error": f"Invalid label: {label!r}. Valid labels: {valid}"}
    return None


def _with_checkout(result: dict[str, Any], view: View) -> dict[str, Any]:
    """Name the checkout(s) an answer was given for, so a caller can tell when the automatic
    choice was the wrong one (plan C26). Error envelopes are left alone."""
    if "error" not in result:
        result["checkout"] = list(view.checkouts or view.projects[:1])
    return result


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------


def create_mcp_server(  # noqa: PLR0915
    settings: AtlasSettings,
    *,
    strict: bool = False,
    catchup: bool = True,
    auto_index: bool = True,
    shared: bool = False,
) -> MCPServer:
    """Create and configure the Code Atlas MCP server.

    *catchup* (default True) runs one blocking delta index pass at startup so
    edits made while the daemon was down are indexed before live consumption.
    Set False to skip it (faster startup at the cost of missing offline edits).

    *auto_index* False is the stronger form: no watcher, no consumers, no catch-up
    — the server only reads, and never takes over. Several sessions on one checkout
    do not need it: only the holder of the indexer lease indexes, and the others
    stand by (see ``DaemonManager.start``).

    *shared* is for every transport but stdio: one process, and so one ``AppContext``,
    serves all clients. It stays on the checkout it was started in.
    """

    @asynccontextmanager
    async def app_lifespan(server: MCPServer) -> AsyncGenerator[AppContext]:  # noqa: PLR0912, PLR0915
        init_telemetry(settings.observability, role="mcp", project=derive_project_name(settings.project_root))
        # First, so the ~4s litellm import overlaps everything below and the handshake. In a
        # thread: imported on the loop it would hold the handshake as the top-level import did.
        enabled = settings.embeddings.enabled
        preload = asyncio.get_running_loop().create_task(preload_litellm()) if enabled else None

        # Declared type stays GraphClient (the network backend) — SqliteGraphClient
        # is a structurally-compatible fallback, but full retyping of every
        # downstream signature to the union is an explicitly deferred, mechanical
        # follow-up (see backends/__init__.py factory docstring).
        stack = AsyncExitStack()
        backends = await stack.enter_async_context(use_backends(settings))
        graph: GraphClient = backends.graph  # ty: ignore[invalid-assignment]
        bus: EventBus = backends.bus  # ty: ignore[invalid-assignment]
        try:
            await graph.ping()
        except Exception as exc:
            logger.error("Cannot reach {} — {}", graph_backend_label(graph, settings), exc)
            await stack.aclose()
            raise

        logger.info("MCP connected to {}", graph_backend_label(graph, settings))

        # "Never bootstrapped" must be read BEFORE ensure_schema() — ensure_schema()
        # sets the version as part of applying a fresh schema, so checking after
        # would always see a version and needs_first_index would never be True.
        schema_version = await graph.get_schema_version()
        needs_first_index = schema_version is None
        # ATL-150 — ensure_schema rebuilds every vector index at the CONFIGURED dimension,
        # so an MCP server started from a checkout whose config disagrees with the graph
        # would orphan every stored vector just by connecting. Refuse instead: this process
        # only reads, and it has no business rewriting indices it cannot repair.
        await assert_embedding_dimension_matches(graph, settings)
        # A graph already at this version only needs reconciling, and on Memgraph that is a
        # write sweep across every entity label (~0.7s on a large graph) that nothing here
        # waits on -- so it runs after the handshake. A fresh or older graph is set up first:
        # every query depends on that. SQLite keeps it inline: its reconcile is local DDL that
        # also carries the side tables' shape changes, which its queries need before they run.
        defer_reconcile = schema_version == SCHEMA_VERSION and not isinstance(graph, SqliteGraphClient)
        if not defer_reconcile:
            await graph.ensure_schema()
        first_index_ready = asyncio.Event()
        if not needs_first_index:
            first_index_ready.set()

        # find_communities is Memgraph-only — the clustering itself is pure Python now (no
        # MAGE), but the two reads it clusters (module inventory + module-pair CALLS
        # aggregation) are still raw Cypher with no GraphBackend method, so on the embedded
        # backend it's not just non-functional, it's unreachable. Drop it from tools/list
        # entirely rather than leaving it listed with a guaranteed-error response. Adding
        # those two portable backend methods removes this branch and the analysis.py guard.
        # Safe to remove here: MCPServer's lifespan setup fully completes (Server.run enters the
        # lifespan context before creating the ServerSession) before any client request —
        # including tools/list — is processed, so there's no race with a caller listing tools
        # mid-startup.
        if isinstance(graph, SqliteGraphClient):
            server.remove_tool("find_communities")

        # Embedding setup — skipped entirely in lightweight mode. Only the stored-model check
        # runs here: it is one graph read, and it is what strict mode refuses on. The client
        # and the provider probe are `_set_up_embeddings`, after the handshake.
        if not enabled:
            logger.info("Lightweight mode: embeddings disabled, vector search unavailable")
        else:
            stored_model = await _stored_model_mismatch(graph, settings, derive_project_name(settings.project_root))
            if stored_model is not None:
                if strict:
                    await graph.close()
                    msg = (
                        f"Embedding model mismatch: stored='{stored_model}', "
                        f"configured='{settings.embeddings.model}'. "
                        "Refusing to start in strict mode. Run 'atlas index --reset-embeddings' to re-embed."
                    )
                    raise RuntimeError(msg)
                logger.warning(
                    "Embedding model mismatch (stored='{}', current='{}'). Searching without vectors until it is gone.",
                    stored_model,
                    settings.embeddings.model,
                )
        reconcile = (
            asyncio.get_running_loop().create_task(_reconcile_schema_in_background(graph)) if defer_reconcile else None
        )
        staleness = StalenessChecker(settings.project_root)
        daemon = DaemonManager()
        # Decided here and fixed for the life of the process, so every tool can share
        # one dict rather than re-deriving it per call.
        global _BACKEND_NOTE  # noqa: PLW0603 — process-wide, set once at startup
        _BACKEND_NOTE = _backend_note(graph)
        app_ctx = AppContext(
            graph=graph,
            bus=bus,
            settings=settings,
            embed=None,
            staleness=staleness,
            limiter=backends.limiter,
            daemon=daemon,
            resolved_root=settings.project_root,
            shared=shared,
            needs_first_index=needs_first_index,
            first_index_ready=first_index_ready,
            launch_settings=settings,
            launch_bus=bus,
            bound_project=derive_project_name(settings.project_root),
            launch_project=derive_project_name(settings.project_root),
            catchup=catchup,
            auto_index=auto_index,
        )

        # Re-probe roots on the next tool call when a client says they changed (protocol
        # 2025-11-25 and older; the notification is gone from 2026-07-28). `_lowlevel_server` is
        # private, and the only way to register a notification handler on an MCPServer. Not
        # guarded: an SDK that moves it must fail loudly, not quietly stop following roots.
        async def _on_roots_changed(_ctx: object, _params: NotificationParams) -> None:
            app_ctx.roots_checked = False
            logger.debug("Received roots/list_changed — will re-probe on next tool call")

        server._lowlevel_server.add_notification_handler(  # noqa: SLF001
            "notifications/roots/list_changed", NotificationParams, _on_roots_changed
        )

        # Auto-start watcher + pipeline if Valkey is reachable. catchup runs one
        # blocking delta index pass before consumers start — on a repo that's
        # drifted this can take well over a minute (real embedding calls per
        # changed entity), which would hold the MCP stdio handshake past most
        # clients' connect timeout. Run daemon startup in the background instead
        # so tools are reachable immediately; health_check reports pipeline state
        # and result staleness already surfaces an index that's still catching up.
        app_ctx.indexing_task = _spawn_indexing(
            daemon,
            settings,
            graph,
            bus,
            limiter=backends.limiter,
            catchup=catchup,
            auto_index=auto_index,
            first_index_ready=first_index_ready,
        )

        if enabled:
            # Implicit degradation: hybrid search skips the vector channel until it answers.
            app_ctx.embed_setup = asyncio.get_running_loop().create_task(_set_up_embeddings(app_ctx, settings))

        follower = asyncio.get_running_loop().create_task(_follow_session_cwd_forever(app_ctx))

        try:
            yield app_ctx
        finally:
            # Indexing is cancelled first, before anything is awaited: a daemon start still
            # in flight that gets one more turn of the loop can open a SQLite connection the
            # teardown below never sees.
            background = [
                t for t in (follower, app_ctx.embed_probe, app_ctx.embed_setup, reconcile, preload) if t is not None
            ]
            for task in background:
                task.cancel()
            if app_ctx.indexing_task is not None:
                app_ctx.indexing_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await app_ctx.indexing_task
            await app_ctx.daemon.stop()
            await asyncio.gather(*background, return_exceptions=True)
            if app_ctx.root_queue is not None:
                await app_ctx.root_queue.aclose()
            await stack.aclose()
            shutdown_telemetry()
            logger.info("MCP server shut down")

    mcp = MCPServer(
        name="code-atlas",
        instructions=(
            "Code Atlas — graph-powered code intelligence. "
            "Start with get_usage_guide for workflow guidance. "
            "Use hybrid_search as the primary search tool. "
            "Use get_node to find entities by name, get_context to expand neighborhoods. "
            "Use schema_info for Cypher examples, validate_cypher to check queries before running them. "
            "Call get_usage_guide('guidelines') for tips on structuring code for better search results. "
            "A result's `truncated` is false when nothing was withheld, otherwise an object carrying "
            "{shown, total, cut, remedy} — read `cut` before concluding a short list is a complete one. "
            "The search tools cannot count matches they did not fetch, so there `total` and `cut` are "
            "null with `has_more: true`: more exist, quantity unknown. Treat null as unknown, not zero."
        ),
        version=__version__,
        lifespan=app_lifespan,
    )

    _install_tool_tracing(mcp)
    _install_backend_stamp(mcp)
    _register_query_tools(mcp)
    _register_search_tools(mcp)
    _register_hybrid_tool(mcp)
    _register_info_tools(mcp)
    _register_knowledge_tools(mcp)
    _register_subagent_tools(mcp)
    _register_analysis_tools(mcp)
    _register_traversal_tools(mcp)
    return mcp


# ---------------------------------------------------------------------------
# Tool registration — split to stay under statement limits
# ---------------------------------------------------------------------------


def _keep_node_row(row: dict[str, Any], patterns: list[str]) -> bool:
    """Whether a get_node partial-match row survives test filtering."""
    node = row.get("n") or {}
    return not matches_test_pattern(node.get("file_path") or "", node.get("name") or "", patterns)


async def _with_twins(
    graph: GraphClient, name: str, label: str, peek: int, exact: list[dict[str, Any]], *, view: View
) -> tuple[list[dict[str, Any]], str | None]:
    """Stage A's rows with *name*'s overlay twins, and what was translated.

    A base uid this worktree shadows answers as its twin (R5); ``translated_from`` is then
    *name*, or ``""`` when the uid was shadowed and no twin exists (deleted in the worktree:
    the rows come back empty). The physical check -- a plain ``View()`` on purpose -- tells
    "shadowed" from "no such uid", which then falls through to partial matching. A union of
    several overlays (plan C26) answers with every listed overlay's twin, beside main's own
    row where the union still shows it. ``None`` means nothing was translated.
    """
    twins = view.twin_uids(name) if view.is_overlay else []
    base_found = any(r["n"]["uid"] == name for r in exact)
    # Outside a union an unshadowed base row has no twin: an overlay only has nodes for the
    # files it replaced. A union may show main's row *and* a listed overlay's version of it.
    if not twins or (base_found and len(view.checkouts) < 2):
        return exact, None
    if not base_found and not await graph.node_exists(name, view=View()):
        return exact, None
    twin_rows = [
        r
        for twin in twins
        for r in await graph.get_node_exact_matches(twin, label, peek, view=view)
        if r["n"]["uid"] == twin
    ]
    # With no twin row, a same-named match is not a translation.
    translated = None if base_found else (name if twin_rows else "")
    return twin_rows + exact, translated


def _register_node_tools(mcp: MCPServer) -> None:
    """Register the get_node tool (separated for statement-count limits)."""

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Find code entities by name. "
            "Cascade: exact (uid + name) → partial (suffix > prefix > contains), filling any "
            "remaining slots in the result budget rather than stopping at the first match. "
            "Results ranked by relevance. Use get_context to expand a result. "
            "Returns: {results: [{uid, name, qualified_name, kind, file_path, "
            "line_start, line_end, signature, docstring}], count, truncated, query_ms}. "
            "Pass detail='full' to include source code, full docstrings, and caller/callee info. "
            "Use offset to page beyond the first `limit` results."
            " Answers for this session's checkout; pass checkout ('all', or names) to choose others. "
            "The answer's `checkout` names what it answered for. In a worktree overlay, uids mix the "
            "worktree's (files it changed) and main's (the rest); both are valid inputs."
        ),
    )
    async def get_node(  # noqa: PLR0912 -- one branch per cascade stage, plus the twin
        name: Annotated[str, Field(description="Entity name, qualified name, or uid to look up.")],
        label: Annotated[
            str,
            Field(
                "",
                description=(
                    "Restrict to a node label: Callable, Module, TypeDef, Value, Package, "
                    "DocFile, DocSection, Note, ExternalSymbol. Empty = all."
                ),
            ),
        ] = "",
        limit: Annotated[int, Field(20, description="Max results to return.", ge=1, le=100)] = 20,
        offset: Annotated[int, Field(0, description="Skip this many results (for paging beyond limit).", ge=0)] = 0,
        detail: Annotated[
            str,
            Field(
                "summary",
                description="'summary' (default) or 'full' (add source, full docstrings, call stats).",
            ),
        ] = "summary",
        exclude_tests: Annotated[
            bool | None,
            Field(
                None,
                description=(
                    "Exclude test entities from PARTIAL matches. Exact uid/name matches are never "
                    "filtered — you asked for that name. Default true — override to include."
                ),
            ),
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        view = await _query_view(app, checkout)
        if isinstance(view, dict):
            return view
        clamped = _clamp_limit(limit)
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        patterns = list(test_patterns)

        if label and label not in NodeLabel:
            valid = ", ".join(sorted(lbl.value for lbl in NodeLabel))
            return {"error": f"Invalid label: {label!r}. Valid labels: {valid}"}
        t0 = time.monotonic()
        found: list[dict[str, Any]] | None = None
        total: int | None = None
        page_end = offset + clamped
        # One extra row to detect truncation past this page, padded when filtering is on
        # so discarded rows backfill from real candidates instead of under-delivering.
        peek = _padded_limit(page_end, test_patterns) + 1
        try:
            # Stage A: Exact matches (uid + exact name) — 1 RTT
            exact = await app.graph.get_node_exact_matches(name, label, peek, view=view)
            exact, translated_from = await _with_twins(app.graph, name, label, peek, exact, view=view)
            if not exact and translated_from is not None:
                return _error(
                    f"{name} was deleted or renamed in this worktree ({', '.join(view.views)})",
                    code="DELETED_IN_WORKTREE",
                )
            seen: dict[str, dict[str, Any]] = {}
            ordered_uids: list[str] = []
            for r in exact:
                uid = r["n"]["uid"]
                if uid not in seen:
                    seen[uid] = r
                    ordered_uids.append(uid)

            # Stage A results are never test-filtered: an exact name match is what the
            # caller asked for by name. Filtering them would make 51.8% of this repo's
            # distinct entity names unresolvable, including production symbols that only
            # look test-shaped (test_filter, test_patterns, from_test). Exempting Stage A
            # also means the gate below can keep counting raw rows — the "a page of test
            # exact matches suppresses Stage B" hazard only exists if Stage A is filtered.
            #
            # Stage B: Partial matches (suffix > prefix > contains) — 1 RTT. Runs
            # whenever Stage A didn't fill the requested budget, not only when it
            # found nothing — otherwise a single exact hit silently hides
            # same-named siblings (e.g. "_catchup" hiding "_catchup_vault").
            if len(seen) < page_end:
                partial = await app.graph.get_node_partial_matches(name, label, peek, view=view)
                # Deduplicate by uid (keeping highest _match_score), skipping anything Stage A already has
                partial_best: dict[str, dict[str, Any]] = {}
                for r in partial:
                    uid = r["n"]["uid"]
                    if uid in seen or (patterns and not _keep_node_row(r, patterns)):
                        continue
                    if r.get("_match_score", 0) > partial_best.get(uid, {}).get("_match_score", -1):
                        partial_best[uid] = r
                for uid in sorted(partial_best, key=lambda u: partial_best[u].get("_match_score", 0), reverse=True):
                    seen[uid] = partial_best[uid]
                    ordered_uids.append(uid)

            total = len(seen)
            found = [seen[uid] for uid in ordered_uids[offset:page_end]]
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

        elapsed = (time.monotonic() - t0) * 1000
        ranked = _rank_results([_compact_node(r, detail=detail) for r in found])
        await _enrich_with_calls(app.graph, ranked, detail=detail, view=view)
        result = _result(ranked, limit=page_end, query_ms=elapsed, total=total)
        if translated_from:
            result["translated_from"] = translated_from
        return await _with_staleness(app, _with_checkout(result, view), view=view)


# The degraded-backend note, computed once at startup and merged into every tool's
# answer. Module-level rather than threaded through 23 signatures because the backend
# is chosen once in `app_lifespan` and cannot change while the process runs -- there is
# no per-call state to carry.
_BACKEND_NOTE: dict[str, Any] = {}


async def _reconcile_schema_in_background(graph: GraphClient) -> None:
    """``GraphClient.reconcile_schema``, logged rather than raised: nothing awaits it."""
    try:
        await graph.reconcile_schema()
    except Exception as exc:
        logger.warning("Schema reconcile failed; the next start tries again: {}", exc)


def _spawn_indexing(
    daemon: DaemonManager,
    settings: AtlasSettings,
    graph: GraphClient,
    bus: EventBus,
    *,
    limiter: Limiter,
    catchup: bool,
    auto_index: bool,
    first_index_ready: asyncio.Event,
) -> asyncio.Task | None:
    """Start the watcher + pipeline in the background, or explain why we did not.

    Returns the startup task, or ``None`` when indexing is off for this process.
    """
    if not auto_index:
        # Nothing will ever set this, and every tool call that needs an index would
        # otherwise block on it for the full readiness timeout before answering.
        first_index_ready.set()
        daemon.disabled_reason = "indexing disabled (--no-index)"
        logger.info(
            "Query-only mode (--no-index): no watcher, no pipeline, no catch-up. Another process must index {}",
            settings.project_root,
        )
        return None

    async def start() -> bool:
        if settings.embeddings.enabled:
            # The daemon builds an EmbedClient on this loop, and the catch-up embeds; either
            # would import litellm cold on the loop thread and hold every tool call, the
            # handshake included, for ~4s. The lifespan's preload is usually done by now.
            await preload_litellm()
        return await daemon.start(
            settings, graph, bus, limiter=limiter, catchup=catchup, first_index_ready=first_index_ready
        )

    task = asyncio.get_running_loop().create_task(start())

    def _on_daemon_started(finished: asyncio.Task) -> None:
        if finished.cancelled():
            return
        exc = finished.exception()
        if exc is not None:
            # opt(exception=), not exception(exc_info=): loguru ignores exc_info and reads
            # sys.exc_info(), which is empty in a done-callback, so every startup failure was
            # logged as "NoneType: None" with the actual error dropped.
            logger.opt(exception=exc).error("Daemon startup failed")
        elif finished.result() and daemon.standby:
            logger.info("Standing by for the indexer lease ({})", daemon.disabled_reason)
        elif finished.result():
            logger.info("Auto-indexing active (watching {})", settings.project_root)
        else:
            logger.info("Query-only mode (no Valkey)")

    task.add_done_callback(_on_daemon_started)
    return task


def _install_tool_tracing(mcp: MCPServer) -> None:
    """Wrap tool registration so every MCP call opens a span and records a metric.

    `_tracer` has existed in this module since telemetry was added and was never
    used: every trace the system produced started somewhere in the middle of the
    stack (`graph.execute`, `hybrid_search`, `embed.embed_one`) with no parent
    naming the tool an agent actually called. Traces answered "what did the graph
    do" but never "which request asked for it", which is the whole point of having
    them on an agent-facing server.

    Installed through the same `mcp.tool` seam as `_install_backend_stamp` -- one
    interception rather than 23 decorated functions -- and composes with it: this
    runs first, so the span encloses the envelope stamping as well as the tool body.

    Errors are recorded two ways because they arrive two ways. A raised exception
    gets `record_exception` + ERROR status; a returned `{"error": ...}` payload (how
    most tools here report failure) would otherwise look like a clean span, so the
    status is set from the payload too.

    A raised exception leaves here as a `ToolError`: the SDK sends only that type's text to
    the client and reduces anything else to "Error executing tool X", which tells an agent
    nothing about, say, an unreachable graph. The traceback is logged here in its place.
    """
    register = mcp.tool

    def tracing_tool(*d_args: Any, **d_kwargs: Any) -> Any:
        decorate = register(*d_args, **d_kwargs)

        def wrap(fn: Any) -> Any:
            tool_name = fn.__name__

            @functools.wraps(fn)
            async def traced(*args: Any, **kwargs: Any) -> Any:
                started = time.perf_counter()
                status = "ok"
                with _tracer.start_as_current_span(f"mcp.tool.{tool_name}", attributes={"mcp.tool": tool_name}) as span:
                    try:
                        # Made JSON-safe here rather than by the SDK, which masks a value it
                        # cannot convert as a bare "Error executing tool X", outside this span.
                        result = to_jsonable_python(await fn(*args, **kwargs))
                    except Exception as exc:
                        status = "exception"
                        mark_span_error(span, exc)
                        if isinstance(exc, (ToolError, MCPError)):
                            raise
                        logger.exception("Tool {} raised", tool_name)
                        raise ToolError(str(exc) or type(exc).__name__) from exc
                    else:
                        if isinstance(result, dict):
                            _annotate_tool_span(span, result)
                            if result.get("error"):
                                status = "error"
                                mark_span_error(span, description=str(result["error"])[:200])
                        return result
                    finally:
                        elapsed = time.perf_counter() - started
                        span.set_attribute("mcp.status", status)
                        attrs = {"tool": tool_name, "status": status}
                        get_metrics().tool_calls.add(1, attrs)
                        get_metrics().tool_latency.record(elapsed, {"tool": tool_name})

            # functools.wraps sets __wrapped__, which inspect.signature follows, so
            # MCPServer still builds the schema from the real parameters.
            return decorate(traced)

        return wrap

    mcp.tool = tracing_tool  # ty: ignore[invalid-assignment]


def _annotate_tool_span(span: Any, result: dict[str, Any]) -> None:
    """Copy the few result fields worth filtering traces on.

    Deliberately a fixed allowlist of scalars, not the payload: spans travel over the
    wire on every call, and tool results here carry source code and docstrings.
    """
    for key in ("count", "truncated", "query_ms", "code"):
        value = result.get(key)
        if isinstance(value, (int, float, bool, str)):
            span.set_attribute(f"mcp.{key}", value)


def _install_backend_stamp(mcp: MCPServer) -> None:
    """Wrap tool registration so every dict answer carries the backend note.

    One interception instead of 23 edits. `_backend_note` had a single caller, and only
    8 of the 23 tools route through the `_result` envelope, so there is no shared
    payload seam to extend -- the registration decorator is the only place all of them
    pass through.

    Must be called **before** the `_register_*` functions, since it works by replacing
    the decorator they use.
    """
    register = mcp.tool

    def stamping_tool(*d_args: Any, **d_kwargs: Any) -> Any:
        decorate = register(*d_args, **d_kwargs)

        def wrap(fn: Any) -> Any:
            @functools.wraps(fn)
            async def stamped(*args: Any, **kwargs: Any) -> Any:
                result = await fn(*args, **kwargs)
                # Only dict answers, and never clobber a tool that already said it
                # (index_status names the backend in its own payload shape).
                if not _BACKEND_NOTE or not isinstance(result, dict) or "backend" in result:
                    return result
                return {**result, **_BACKEND_NOTE}

            # functools.wraps sets __wrapped__, which inspect.signature follows, so
            # MCPServer still builds the schema from the real parameters.
            return decorate(stamped)

        return wrap

    mcp.tool = stamping_tool  # ty: ignore[invalid-assignment]


def _register_query_tools(mcp: MCPServer) -> None:
    """Register cypher_query and get_context tools."""

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Execute read-only Cypher against the graph. "
            "LIMIT auto-applied; write operations rejected. "
            "Call schema_info first for available labels and relationships. "
            "Reads the physical graph: with worktrees indexed, nodes and OVL_ edges this checkout does not "
            "see come back marked _atlas_hidden, and aggregates count every checkout's copy (filter with "
            "schema_info's `overlay` idiom; $atlas_* parameters are always bound). "
            "Returns: {results: [record, ...], count, truncated, query_ms}."
        ),
    )
    async def cypher_query(
        query: Annotated[str, Field(description="Read-only Cypher query. LIMIT is auto-appended if missing.")],
        limit: Annotated[int, Field(20, description="Max results (auto-appended as LIMIT clause).", ge=1, le=100)] = 20,
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        clamped = _clamp_limit(limit)

        if reason := find_write_operation(query):
            return _error(reason, code="WRITE_REJECTED")

        # Deliberate exception (see graph/protocol.py, ADR-0015): arbitrary agent-authored
        # Cypher has no SQL translation, so this is the one place that still calls
        # graph.execute() directly. Guard explicitly instead of letting SqliteGraphClient's
        # NotImplementedError surface as a generic QUERY_ERROR.
        if isinstance(app.graph, SqliteGraphClient):
            return _error(
                "cypher_query requires the Memgraph backend — the sqlite backend has no Cypher translation layer.",
                code="UNSUPPORTED_BACKEND",
            )

        # Auto-append LIMIT if missing, requesting one extra row to detect truncation.
        # If the caller supplied their own LIMIT, honor it as-is (truncation unknown).
        auto_limited = not _LIMIT_RE.search(query)
        if auto_limited:
            query = query.rstrip().rstrip(";") + f" LIMIT {clamped + 1}"

        # The physical graph, always (plan C12): the session's view only supplies the
        # $atlas_* parameters the schema_info idiom filters with, and marks the rows it hides.
        try:
            view = await _resolve_view(app)
            t0 = time.monotonic()
            records = await app.graph.execute(query, view.params())
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")
        except Exception as exc:
            return _error(str(exc), code="QUERY_ERROR")
        elapsed = (time.monotonic() - t0) * 1000

        total = len(records) if auto_limited else None
        if auto_limited:
            records = records[:clamped]

        serialized = [_serialize_node(r) for r in records]
        result = _result(serialized, limit=clamped, query_ms=elapsed, total=total)
        if not view.is_plain:
            _mark_hidden(serialized, view)
            result["view_note"] = _CYPHER_VIEW_NOTE
            _with_checkout(result, view)
        return await _with_staleness(app, result, view=view)

    _register_node_tools(mcp)

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Expand a node into its neighborhood: parent, siblings, callers, callees, docs. "
            "Pass a uid from get_node or hybrid_search results. docs includes both DocSection "
            "and Note entries; a Note linked via an explicit anchors: frontmatter entry carries "
            "stale (bool — content changed since the anchor was recorded) and anchor_hash. "
            "Returns: {node, parent, siblings, callers, callees, docs, package_context, query_ms}."
            " Answers for this session's checkout; pass checkout ('all', or names) to choose others. "
            "The answer's `checkout` names what it answered for."
        ),
    )
    async def get_context(
        uid: Annotated[str, Field(description="Unique identifier of the node to expand (from search results).")],
        include_hierarchy: Annotated[bool, Field(True, description="Include parent and sibling entities.")] = True,
        include_calls: Annotated[bool, Field(True, description="Include callers and callees.")] = True,
        call_depth: Annotated[
            int, Field(1, description="CALLS traversal hops (1 = direct callers/callees only).", ge=1, le=3)
        ] = 1,
        include_docs: Annotated[bool, Field(True, description="Include linked documentation sections.")] = True,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        t0 = time.monotonic()

        try:
            view = await _query_view(app, checkout)
            if isinstance(view, dict):
                return view
            expanded = await expand_context(
                app.graph,
                uid,
                view=view,
                include_hierarchy=include_hierarchy,
                include_calls=include_calls,
                call_depth=call_depth,
                include_docs=include_docs,
                max_siblings=app.settings.search.max_siblings,
                max_callers=app.settings.search.max_callers,
            )
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

        if expanded is None:
            return _error(f"Node not found: {uid}", code="NOT_FOUND")

        elapsed = (time.monotonic() - t0) * 1000

        result = {
            "node": _compact_node_to_dict(expanded.target),
            "parent": _compact_node_to_dict(expanded.parent, include_source=False) if expanded.parent else None,
            "siblings": [_compact_node_to_dict(s, include_source=False) for s in expanded.siblings],
            "callers": [_compact_node_to_dict(c, include_source=False) for c in expanded.callers],
            "callees": [_compact_node_to_dict(c, include_source=False) for c in expanded.callees],
            "docs": [_compact_node_to_dict(d, include_source=False) for d in expanded.docs],
            "package_context": expanded.package_context,
            "query_ms": round(elapsed, 1),
        }
        return await _with_staleness(app, _with_checkout(result, view), view=view)


def _register_search_tools(mcp: MCPServer) -> None:
    """Register text_search and vector_search tools."""

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "BM25 keyword search across code entities. Supports quoted phrases, "
            "field-specific queries (name:X, docstring:Y), wildcards (get*User), "
            "and boolean operators (AND, OR). "
            "Returns: {results: [{uid, name, qualified_name, kind, file_path, "
            "line_start, line_end, signature, docstring, score}], count, truncated, query_ms}. "
            "Pass detail='full' to include source code, full docstrings, and caller/callee info. "
            "Use offset to page beyond the first `limit` results."
            " Answers for this session's checkout; pass checkout ('all', or names) to choose others. "
            "The answer's `checkout` names what it answered for."
        ),
    )
    async def text_search(
        query: Annotated[str, Field(description="BM25 query — supports phrases, wildcards, field:value, AND/OR.")],
        label: Annotated[
            str,
            Field("", description="Restrict to one label: Callable, Module, TypeDef, Value, DocSection. Empty = all."),
        ] = "",
        limit: Annotated[int, Field(20, description="Max results to return.", ge=1, le=100)] = 20,
        offset: Annotated[int, Field(0, description="Skip this many results (for paging beyond limit).", ge=0)] = 0,
        project: Annotated[
            str, Field("", description="Filter by project name. Empty = auto-detect from workspace.")
        ] = "",
        checkout: _CheckoutArg = "",
        detail: Annotated[
            str,
            Field(
                "summary",
                description="'summary' (default) or 'full' (add source, full docstrings, call stats).",
            ),
        ] = "summary",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        if label_error := _label_error(label):
            return label_error
        clamped = _clamp_limit(limit)
        page_end = offset + clamped
        view = await _query_view(app, checkout, project)
        if isinstance(view, dict):
            return view
        resolved_scope = ",".join(view.projects)

        t0 = time.monotonic()
        try:
            all_results = await app.graph.text_search(
                query, label=label, limit=page_end * 3 + 1, projects=list(view.projects), view=view
            )
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")
        all_results = filter_raw_records(all_results, app.settings.search)
        elapsed = (time.monotonic() - t0) * 1000

        # Fetched `page_end * 3 + 1` to survive post-filtering, so a full page means
        # "at least one more", never a total (ATL-111).
        has_more = len(all_results) > page_end
        all_results = all_results[offset:page_end]
        compacted = [_compact_node(r, detail=detail) for r in all_results]
        await _enrich_with_calls(app.graph, compacted, detail=detail, view=view)
        return await _with_staleness(
            app,
            _with_checkout(_result(compacted, limit=page_end, query_ms=elapsed, has_more=has_more), view),
            scope=resolved_scope,
            view=view,
        )

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Semantic similarity search using vector embeddings. "
            "Finds code by meaning, not just name. "
            "Returns: {results: [{uid, name, qualified_name, kind, file_path, "
            "line_start, line_end, signature, docstring, similarity}], count, truncated, query_ms}. "
            "Pass detail='full' to include source code, full docstrings, and caller/callee info. "
            "Use offset to page beyond the first `limit` results. "
            "This channel only sees entities that carry a vector: [embeddings] exclude/exclude_kinds "
            "can withhold one deliberately (unstructured config data does by default), and those "
            "entities are still findable by hybrid_search, text_search and the graph."
            " Answers for this session's checkout; pass checkout ('all', or names) to choose others. "
            "The answer's `checkout` names what it answered for."
        ),
    )
    async def vector_search(  # noqa: PLR0911
        query: Annotated[str, Field(description="Natural language query — describes what the code does.")],
        label: Annotated[
            str,
            Field("", description="Restrict to one label: Callable, Module, TypeDef, Value, DocSection. Empty = all."),
        ] = "",
        limit: Annotated[int, Field(20, description="Max results to return.", ge=1, le=100)] = 20,
        offset: Annotated[int, Field(0, description="Skip this many results (for paging beyond limit).", ge=0)] = 0,
        project: Annotated[
            str, Field("", description="Filter by project name. Empty = auto-detect from workspace.")
        ] = "",
        threshold: Annotated[
            float, Field(0.0, description="Minimum cosine similarity to include a result.", ge=0.0, le=1.0)
        ] = 0.0,
        checkout: _CheckoutArg = "",
        detail: Annotated[
            str,
            Field(
                "summary",
                description="'summary' (default) or 'full' (add source, full docstrings, call stats).",
            ),
        ] = "summary",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        if label_error := _label_error(label):
            return label_error
        # The full call timeout, not hybrid's short wait: this tool has nothing but vectors.
        if app.settings.embeddings.enabled and not await _embeddings_settled(app, app.settings.embeddings.timeout_s):
            return _error(
                "Vector search is not ready yet — the embedding service is still being checked. Retry shortly.",
                code="EMBEDDINGS_STARTING",
            )
        if app.embed is None:
            return _error("Vector search unavailable — embeddings are disabled.", code="EMBEDDINGS_DISABLED")
        try:
            stored_model = await _stored_model_mismatch(app.graph, app.settings, _bound_project(app))
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")
        if stored_model is not None:
            return _error(
                f"Vector search disabled: this project was embedded with '{stored_model}', but this server "
                f"runs with '{app.settings.embeddings.model}'. If the configured model was changed after the "
                "server started, restart the server. Otherwise run 'atlas index --reset-embeddings' to re-embed.",
                code="MODEL_MISMATCH",
            )
        clamped = _clamp_limit(limit)
        page_end = offset + clamped
        view = await _query_view(app, checkout, project)
        if isinstance(view, dict):
            return view
        resolved_scope = ",".join(view.projects)

        # Embed the query
        try:
            vector = await _embed_query(app, query)
        except EmbeddingError as exc:
            return _error(f"Embedding service unavailable: {exc}", code="EMBED_ERROR")

        t0 = time.monotonic()
        try:
            all_results = await app.graph.vector_search(
                vector,
                label=label,
                limit=page_end * 3 + 1,
                projects=list(view.projects),
                threshold=threshold,
                view=view,
            )
        except (QueryTimeoutError, VectorDimensionError) as exc:
            return _error(
                str(exc), code="QUERY_TIMEOUT" if isinstance(exc, QueryTimeoutError) else "DIMENSION_MISMATCH"
            )
        all_results = filter_raw_records(all_results, app.settings.search)
        elapsed = (time.monotonic() - t0) * 1000

        # Fetched `page_end * 3 + 1` to survive post-filtering, so a full page means
        # "at least one more", never a total (ATL-111).
        has_more = len(all_results) > page_end
        all_results = all_results[offset:page_end]
        compacted = [_compact_node(r, detail=detail) for r in all_results]
        await _enrich_with_calls(app.graph, compacted, detail=detail, view=view)
        return await _with_staleness(
            app,
            _with_checkout(_result(compacted, limit=page_end, query_ms=elapsed, has_more=has_more), view),
            scope=resolved_scope,
            view=view,
        )


def _parse_search_types(search_types: str) -> tuple[list[SearchType] | None, dict[str, Any] | None]:
    """Parse the comma-separated ``search_types`` param. Returns ``(types, error)``."""
    if not search_types:
        return None, None
    try:
        return [SearchType(s.strip()) for s in search_types.split(",") if s.strip()], None
    except ValueError as exc:
        valid = ", ".join(st.value for st in SearchType)
        return None, _error(f"Invalid search_types: {exc}. Valid channels: {valid}", code="INVALID_SEARCH_TYPES")


def _parse_weights(weights: str) -> tuple[dict[str, float] | None, dict[str, Any] | None]:
    """Parse the ``weights`` JSON param. Returns ``(weights, error)``."""
    if not weights:
        return None, None
    try:
        parsed = json.loads(weights)
    except json.JSONDecodeError, RecursionError:
        return None, _error("Invalid weights JSON", code="INVALID_WEIGHTS")
    if not isinstance(parsed, dict):
        return None, _error('weights must be a JSON object, e.g. {"graph": 2.0}', code="INVALID_WEIGHTS")
    return parsed, None


async def _resolve_hybrid_scope(app: AppContext, scope: str) -> View | None:
    """Resolve hybrid_search's project scope into the view it searches in.

    Default (empty scope) expands to include monorepo sub-projects (stored as
    '{root}/{sub}'); explicit glob/comma scope expands against indexed project names.

    Returns ``None`` when a non-empty scope (glob/comma list) matches zero
    projects — callers MUST treat that as an explicit "match nothing"
    restriction (skip searching, return no results), not as "" which
    hybrid_search treats as "no filter at all".
    """
    if not scope:
        return await _resolve_view(app)
    if "*" not in scope and "," not in scope:
        return await _resolve_view(app, scope)

    project_rows = await app.graph.get_project_status()
    all_project_names = []
    for row in project_rows:
        node = row.get("n")
        if node:
            props = dict(node.items()) if hasattr(node, "items") else node
            all_project_names.append(props.get("name", ""))
    # Extra vaults (global overspanning vault, harness memory dir) stay in scope
    # even when the caller explicitly narrows to one project — a cross-project
    # tooling gotcha is relevant regardless of what code you're scoped to.
    always_include = [
        *app.settings.monorepo.always_include,
        *(v.project_name for v in app.settings.knowledge.extra_vaults),
    ]
    served = await _resolve_view(app)
    expanded = expand_scope(scope, all_project_names, always_include, hidden=served.hidden)
    if not expanded:
        return None
    if served.is_overlay and served.view in expanded:
        # The glob takes in this worktree: answer in its view, so the bases it reads
        # through come with their shadow applied (R14). A project the scope names outright
        # is kept (a glob never yields a hidden one), so it must not stay hidden either.
        return replace(
            served,
            projects=tuple(dict.fromkeys([*expanded, *served.bases])),
            hidden={p: True for p in served.hidden if p not in expanded},
        )
    return View.base(expanded, checkouts=served.checkouts)


def _register_hybrid_tool(mcp: MCPServer) -> None:
    """Register the hybrid_search tool."""

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Primary search tool — fuses graph name-matching, BM25 keyword, and vector semantic "
            "search via Reciprocal Rank Fusion (RRF). Auto-adjusts weights by query shape. "
            "By default excludes test entities, .pyi stubs, and generated code. "
            "Code entities (Callable, TypeDef, Module, Value) are boosted over documentation by default "
            "(mode='blended'); pass mode='knowledge' for why/decision/gotcha-shaped questions to invert that. "
            "Set code_only=true (or mode='code') to exclude DocSection/DocFile/Note entirely. "
            "Returns: {results: [{uid, name, qualified_name, kind, file_path, line_start, "
            "line_end, signature, docstring, visibility, _labels, score, rrf_score, sources}], "
            "count, truncated, query_ms}. "
            "Ordered by `score` — rrf_score after the visibility/label boosts. Re-sorting on "
            "`rrf_score` yields a different order than the one returned. "
            "Pass detail='full' to include source code, full docstrings, and caller/callee info. "
            "Use offset to page beyond the first `limit` results."
            " Answers for this session's checkout; pass checkout ('all', or names) to choose others. "
            "The answer's `checkout` names what it answered for."
        ),
    )
    async def hybrid_search(  # noqa: PLR0911, PLR0912 -- one early return per argument check
        query: Annotated[str, Field(description="Search query — identifier names, natural language, or mixed.")],
        limit: Annotated[int, Field(20, description="Max results to return.", ge=1, le=100)] = 20,
        offset: Annotated[int, Field(0, description="Skip this many results (for paging beyond limit).", ge=0)] = 0,
        search_types: Annotated[
            str, Field("", description="Comma-separated channels to use: graph,vector,bm25. Empty = all.")
        ] = "",
        scope: Annotated[
            str,
            Field(
                "",
                description="Project name filter. Comma-separated names or globs for monorepos. "
                "Empty = auto-detect from workspace.",
            ),
        ] = "",
        weights: Annotated[
            str,
            Field(
                "",
                description='Channel weight overrides as JSON, e.g. {"graph": 2.0, "vector": 0.5}. Empty = auto.',
            ),
        ] = "",
        exclude_tests: Annotated[
            bool | None, Field(None, description="Exclude test files/entities. Default true for non-test queries.")
        ] = None,
        exclude_stubs: Annotated[bool | None, Field(None, description="Exclude .pyi stub files. Default true.")] = None,
        exclude_generated: Annotated[
            bool | None, Field(None, description="Exclude generated code. Default true.")
        ] = None,
        code_only: Annotated[
            bool,
            Field(False, description="Exclude documentation entities (DocSection, DocFile, Note). Return only code."),
        ] = False,
        mode: Annotated[
            str,
            Field(
                "blended",
                description="Knowledge-participation mode: 'blended' (default — knowledge ranked slightly "
                "below code), 'knowledge' (notes/docs outrank code — for why/decision/gotcha questions), "
                "or 'code' (equivalent to code_only=true).",
            ),
        ] = "blended",
        detail: Annotated[
            str,
            Field(
                "summary",
                description="'summary' (default) or 'full' (add source, full docstrings, call stats).",
            ),
        ] = "summary",
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        clamped = _clamp_limit(limit)
        page_end = offset + clamped

        types, type_error = _parse_search_types(search_types)
        if type_error:
            return type_error

        weight_dict, weight_error = _parse_weights(weights)
        if weight_error:
            return weight_error

        try:
            search_mode = SearchMode(mode) if mode else SearchMode.BLENDED
        except ValueError:
            valid = ", ".join(m.value for m in SearchMode)
            return _error(f"Invalid mode: {mode!r}. Valid modes: {valid}", code="INVALID_MODE")

        override, checkout_error = await _checkout_view(app, checkout, scope)
        if checkout_error:
            return checkout_error
        view = override or await _resolve_hybrid_scope(app, scope)
        if view is None:
            # scope explicitly matched zero indexed projects — return no
            # results rather than silently searching every project.
            return await _with_staleness(app, _result([], limit=page_end, query_ms=0.0, total=0), scope=scope)

        t0 = time.monotonic()
        try:
            results = await _hybrid_search(
                graph=app.graph,
                embed=await _hybrid_embedder(app),
                settings=app.settings.search,
                query=query,
                search_types=types,
                limit=page_end + 1,
                view=view,
                scope=",".join(view.projects),
                weights=weight_dict,
                exclude_tests=exclude_tests,
                exclude_stubs=exclude_stubs,
                exclude_generated=exclude_generated,
                code_only=code_only,
                mode=search_mode,
                secondary_projects=frozenset(v.project_name for v in app.settings.knowledge.extra_vaults),
            )
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")
        elapsed = (time.monotonic() - t0) * 1000

        # `limit=page_end + 1` above buys exactly one fact: whether a further row
        # exists. It is not a count, and reporting it as one made `cut` incapable of
        # exceeding 1 on a repo with thousands of matches (ATL-111).
        has_more = len(results) > page_end
        results = results[offset:page_end]

        serialized = []
        for r in results:
            entry: dict[str, Any] = {
                "uid": r.uid,
                "name": r.name,
                "qualified_name": r.qualified_name,
                "kind": r.kind,
                "file_path": r.file_path,
                "line_start": r.line_start,
                "line_end": r.line_end,
                "signature": r.signature,
                "visibility": r.visibility,
                "_labels": r.labels,
                # The value the list is ordered by. `rrf_score` is the raw fusion score
                # before the visibility/label/project multipliers, so sorting on it gives
                # a different order than the one returned.
                "score": round(r.ranked_score, 6),
                "rrf_score": round(r.rrf_score, 6),
                "sources": r.sources,
            }
            # Emitted only when set, so an ordinary hit costs no tokens to say
            # nothing. A demoted result with no stated reason reads as a broken
            # ranker; a disputed one that looks settled is worse.
            if r.superseded_by:
                entry["superseded_by"] = r.superseded_by
                entry["caveat"] = f"Superseded by {r.superseded_by} — this is the note its author replaced."
            if r.contradicts_with:
                entry["contradicts_with"] = list(r.contradicts_with)
                entry["caveat"] = (
                    "Unresolved contradiction with " + ", ".join(r.contradicts_with) + " — neither is settled."
                )
            if detail == "full":
                entry["docstring"] = r.docstring or ""
                if r.source:
                    entry["source"] = r.source
            else:
                entry["docstring"] = (
                    r.docstring[:_DOCSTRING_TRUNCATE] + ("..." if len(r.docstring) > _DOCSTRING_TRUNCATE else "")
                    if r.docstring
                    else ""
                )
            serialized.append(entry)

        await _enrich_with_calls(app.graph, serialized, detail=detail, view=view)
        return await _with_staleness(
            app,
            _with_checkout(_result(serialized, limit=page_end, query_ms=elapsed, has_more=has_more), view),
            scope=scope,
            view=view,
        )


def _register_info_tools(mcp: MCPServer) -> None:
    """Register index_status and schema_info tools."""

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Show indexed projects, entity counts, and schema version. "
            "Use this to understand what data is available before querying. "
            "Returns: {projects: [{name, file_count, entity_count, last_indexed_at, git_hash}], "
            "label_counts, vector_indices, text_indices, schema_version, query_ms}."
        ),
    )
    async def index_status(ctx: Context = None) -> dict[str, Any]:  # ty: ignore[invalid-parameter-default]
        # Exempted from the first-index gate — must stay reachable so a blocked
        # caller can see the pipeline state that's blocking the other tools.
        app = await _ensure_root(ctx, require_index=False)
        t0 = time.monotonic()

        try:
            projects_raw = await app.graph.get_project_status()
            projects = []
            for row in projects_raw:
                node = row.get("n")
                if node is None:
                    continue
                props = dict(node.items()) if hasattr(node, "items") else node
                name = props.get("name", "?")
                entity_count = await app.graph.count_entities(name)
                projects.append(
                    {
                        "name": name,
                        "file_count": props.get("file_count"),
                        "entity_count": entity_count,
                        "last_indexed_at": props.get("last_indexed_at"),
                        "git_hash": props.get("git_hash"),
                    }
                )

            # Per-label counts
            label_counts = await app.graph.get_label_counts()

            # Vector and text index info
            vec_index_info = await app.graph.get_vector_index_info()
            text_index_info = await app.graph.get_text_index_info()
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

        elapsed = (time.monotonic() - t0) * 1000

        return {
            "projects": projects,
            "label_counts": label_counts,
            "vector_indices": vec_index_info,
            "text_indices": text_index_info,
            "schema_version": SCHEMA_VERSION,
            **_backend_note(app.graph),
            "query_ms": round(elapsed, 1),
        }

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "List all indexed projects with dependency relationships. "
            "Returns: {results: [{name, file_count, entity_count, last_indexed_at, "
            "git_hash, depends_on, depended_by}], count, truncated, query_ms}."
        ),
    )
    async def list_projects(ctx: Context = None) -> dict[str, Any]:  # ty: ignore[invalid-parameter-default]
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        t0 = time.monotonic()

        try:
            projects_raw = await app.graph.get_project_status()
            if not projects_raw:
                return _result([], limit=0, query_ms=0)

            # Collect DEPENDS_ON relationships
            depends_records = await app.graph.get_project_dependency_edges()
            depends_on_map: dict[str, list[str]] = {}
            depended_by_map: dict[str, list[str]] = {}
            for r in depends_records:
                depends_on_map.setdefault(r["from_proj"], []).append(r["to_proj"])
                depended_by_map.setdefault(r["to_proj"], []).append(r["from_proj"])

            result_list = []
            for row in projects_raw:
                node = row.get("n")
                if node is None:
                    continue
                props = dict(node.items()) if hasattr(node, "items") else node
                name = props.get("name", "?")
                entity_count = await app.graph.count_entities(name)
                result_list.append(
                    {
                        "name": name,
                        "file_count": props.get("file_count"),
                        "entity_count": entity_count,
                        "last_indexed_at": props.get("last_indexed_at"),
                        "git_hash": props.get("git_hash"),
                        "depends_on": sorted(depends_on_map.get(name, [])),
                        "depended_by": sorted(depended_by_map.get(name, [])),
                    }
                )
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

        elapsed = (time.monotonic() - t0) * 1000
        return _result(result_list, limit=len(result_list), query_ms=elapsed)

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Graph schema reference: node labels, relationship types, kind discriminators, "
            "properties, and Cypher examples. "
            "Returns: {node_labels, relationship_types, relationship_summary, "
            "kind_discriminators, common_properties, text_searchable_labels, "
            "vector_searchable_labels, cypher_examples, uid_format, overlay, schema_version}. "
            "`overlay` explains worktree overlays: OVL_ edge types, mixed uids, and the WHERE idiom "
            "that answers a Cypher query for this checkout only."
        ),
    )
    async def schema_info() -> dict[str, Any]:
        return {
            "node_labels": {
                "code": sorted(lbl.value for lbl in _CODE_LABELS),
                "documentation": sorted(lbl.value for lbl in _DOC_LABELS),
                "external": sorted(lbl.value for lbl in _EXTERNAL_LABELS),
                "marker": sorted(lbl.value for lbl in _MARKER_LABELS),
                # Named so the listing stays complete, grouped apart so an agent reads
                # it as plumbing: an EmbedChunk holds a vector for a node whose text did
                # not fit the model's input cap, and never appears in a result.
                "internal": sorted(lbl.value for lbl in _EMBED_CHUNK_LABELS),
                "meta": [NodeLabel.SCHEMA_VERSION.value],
            },
            "relationship_types": sorted(r.value for r in RelType),
            "relationship_summary": dict(_RELATIONSHIP_SUMMARY),
            "kind_discriminators": {
                "TypeDefKind": sorted(k.value for k in TypeDefKind),
                "CallableKind": sorted(k.value for k in CallableKind),
                "ValueKind": sorted(k.value for k in ValueKind),
                "Visibility": sorted(v.value for v in Visibility),
            },
            "common_properties": [
                "uid",
                "name",
                "qualified_name",
                "kind",
                "file_path",
                "line_start",
                "line_end",
                "signature",
                "docstring",
                "visibility",
                "tags",
                "project_name",
            ],
            "text_searchable_labels": sorted(lbl.value for lbl in _TEXT_SEARCHABLE_LABELS),
            # EmbedChunk is excluded on purpose: it is an implementation detail of long
            # nodes, never returned as a result, and naming it here would invite a query
            # that asks for it directly.
            "vector_searchable_labels": sorted(
                lbl.value for lbl in _EMBEDDABLE_LABELS if lbl is not NodeLabel.EMBED_CHUNK
            ),
            "cypher_examples": list(CYPHER_EXAMPLES),
            "uid_format": "{project_name}:{qualified_name}",
            "overlay": _OVERLAY_SCHEMA,
            "schema_version": SCHEMA_VERSION,
        }

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Check infrastructure health: Memgraph, TEI, Valkey, schema, config, index, pipeline. "
            "Returns: {ok: bool, degraded: bool, checks: [{name, status, message, detail, suggestion}], "
            "elapsed_ms}. degraded is true when any check is WARN/FAIL (e.g. Valkey down = auto-indexing off)."
        ),
    )
    async def health_check(ctx: Context = None) -> dict[str, Any]:  # ty: ignore[invalid-parameter-default]
        # Exempted from the first-index gate — must stay reachable so a blocked
        # caller can see the pipeline state that's blocking the other tools.
        app = await _ensure_root(ctx, require_index=False)
        pending = app.embed_setup is not None and not app.embed_setup.done()
        report = await run_health_checks(
            app.settings, graph=app.graph, bus=app.bus, embed=app.embed, embed_pending=pending, daemon=app.daemon
        )
        return {
            "ok": report.ok,
            "degraded": report.degraded,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status.value,
                    "message": c.message,
                    "detail": c.detail,
                    "suggestion": c.suggestion,
                }
                for c in report.checks
            ],
            "elapsed_ms": round(report.elapsed_ms, 1),
        }


def _register_knowledge_tools(mcp: MCPServer) -> None:
    """Register knowledge_health (dream-mode deterministic lint report)."""

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Deterministic dream-mode lint report for the knowledge vault: inbox digest, "
            "orphan notes (no LINKS_TO edges), dangling LINKS_TO/DERIVED_FROM/SUPERSEDES "
            "references, duplicate-id conflicts across vault files, high-similarity note pairs, "
            "and cross-project promotion candidates. Spans this project's vault plus any "
            "configured [knowledge] extra_vaults. Deterministic only — disposition "
            "(KEEP/MERGE/PROMOTE/DROP) is a separate, agent-side judgment call. "
            "Returns: {inbox_count, inbox_paths, orphan_notes, duplicate_ids, dangling_links, "
            "similar_pairs, promotion_candidates, memory_index_issues, broken_anchors, query_ms}."
        ),
    )
    async def knowledge_health(ctx: Context = None) -> dict[str, Any]:  # ty: ignore[invalid-parameter-default]
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        t0 = time.monotonic()

        # The served project, as every other query tool: it is the one the session's view and
        # the vault's note uids are named after, also while a fresh worktree is answered from
        # the launch checkout.
        view = await _resolve_view(app)
        project_name = await _served_project(app)
        vault_roots = [
            VaultRoot(path=app.settings.project_root / app.settings.knowledge.vault_path, project_name=project_name)
        ]
        vault_roots.extend(
            VaultRoot(path=Path(v.path).expanduser().resolve(), project_name=v.project_name)
            for v in app.settings.knowledge.extra_vaults
        )

        try:
            report = await build_dream_report(app.graph, vault_roots, view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

        elapsed = (time.monotonic() - t0) * 1000
        return _with_checkout({**report_to_dict(report), "query_ms": round(elapsed, 1)}, view)


def _register_subagent_tools(mcp: MCPServer) -> None:
    """Register subagent guidance tools: validate_cypher, get_usage_guide, plan_search_strategy."""

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Check Cypher for errors before running it. "
            "Catches write ops, invalid labels/rels, missing RETURN/LIMIT, unbalanced syntax. "
            "Returns: {valid: bool, issues: [{level, message}]}."
        ),
    )
    async def validate_cypher(
        query: Annotated[str, Field(description="Cypher query to validate (not executed).")],
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        issues = validate_cypher_static(query)

        # Try EXPLAIN against live DB if available
        try:
            app = await _ensure_root(ctx)
            if isinstance(app.graph, SqliteGraphClient):
                # Deliberate exception (see graph/protocol.py, ADR-0015): no SQL translation
                # for arbitrary Cypher — say so explicitly rather than routing through
                # validate_cypher_explain's generic "EXPLAIN failed: ..." exception message.
                issues.append(
                    ValidationIssue(
                        "info",
                        "Live EXPLAIN check skipped — the active backend (sqlite) has no Cypher "
                        "engine; only static checks ran.",
                    )
                )
            else:
                # The parameters cypher_query binds, so the schema_info overlay idiom plans.
                view = await _resolve_view(app)
                explain_issue = await validate_cypher_explain(app.graph, query, view.params())
                if explain_issue is not None:
                    issues.append(explain_issue)
        except Exception:
            pass  # No DB context — static checks only

        has_errors = any(i.level == "error" for i in issues)
        return {
            "valid": not has_errors,
            "issues": [{"level": i.level, "message": i.message} for i in issues],
        }

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "How to use Code Atlas tools effectively. Returns: {topic, guide (markdown text), related_topics}."
        ),
    )
    async def get_usage_guide(
        topic: Annotated[
            str,
            Field(
                "",
                description=(
                    "Guide topic: 'searching', 'cypher', 'navigation', 'patterns', 'guidelines'. Empty = quick-start."
                ),
            ),
        ] = "",
    ) -> dict[str, Any]:
        return get_guide(topic)

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Analyze a question and recommend which search tool + parameters to use. "
            "Returns: {question, recommended_tool, params, reasoning}."
        ),
    )
    async def plan_search_strategy(
        question: Annotated[str, Field(description="The question or task you want to search for.")],
    ) -> dict[str, Any]:
        return plan_strategy(question)


def _register_analysis_tools(mcp: MCPServer) -> None:  # noqa: PLR0915
    """Register repository analysis and diagram generation tools."""

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Which indexed projects depend on an external package, and at which version. "
            "Omit `package` to list every package, or set `min_projects=2` for only those "
            "shared across projects. `version` is what the project's manifest pins and is "
            "null for anything undeclared (the standard library, and every Go/Java/PHP "
            "coordinate); `stdlib` marks a name that ships with Python, which on a real "
            "corpus is most of the shared ones — pass `exclude_stdlib` to drop them. "
            "`import_sites` counts what actually imports it, including "
            "`from pkg import thing`. Scope is every project in the graph: on the shared "
            "Memgraph backend that spans every indexed repo, on the embedded SQLite "
            "backend only the current checkout's projects. "
            "Returns: {results: [{package, project_count, projects: [{project, version, "
            "import_sites}]}], count, truncated, query_ms}."
        ),
    )
    async def cross_repo_dependencies(
        package: Annotated[
            str, Field("", description="Exact package name, e.g. 'numpy'. Omit to list every package.")
        ] = "",
        min_projects: Annotated[
            int, Field(1, description="Only packages used by at least this many projects. 2 = shared only.", ge=1)
        ] = 1,
        exclude_stdlib: Annotated[
            bool, Field(False, description="Drop names that ship with Python — usually most of the result.")
        ] = False,
        limit: Annotated[int, Field(50, description="Max packages to return.", ge=1, le=100)] = 50,
        offset: Annotated[int, Field(0, description="Skip this many packages (for paging beyond limit).", ge=0)] = 0,
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        t0 = time.monotonic()
        clamped = _clamp_limit(limit)

        try:
            # offset+limit+1: the backend has no offset of its own, and the +1 buys
            # exactly one fact -- whether a further page exists. Announcing `has_more`
            # with no `offset` to act on it was the defect; the two ship together.
            rows = await app.graph.get_package_dependents(
                package,
                min_projects=min_projects,
                exclude_stdlib=exclude_stdlib,
                limit=offset + clamped + 1,
            )
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

        page = rows[offset : offset + clamped]
        return _result(
            page,
            limit=clamped,
            query_ms=(time.monotonic() - t0) * 1000,
            has_more=len(rows) > offset + clamped,
            remedy="raise `limit` (max 100), page with `offset`, or name a `package`",
        )

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Analyze repository structure, centrality, dependencies, patterns, quality, dead code, "
            "complexity hotspots, communities, git-derived signals, or a whole-module skeleton. "
            "Returns: {analysis, project, ...analysis-specific keys, query_ms}." + _ANALYSIS_SCOPE
        ),
    )
    async def analyze_repo(
        analysis: Annotated[
            Literal[
                "structure",
                "centrality",
                "dependencies",
                "patterns",
                "quality",
                "dead_code",
                "complexity",
                "communities",
                "git_signals",
                "module_summary",
            ],
            Field(
                description=(
                    "Sub-analysis: structure (entity counts, packages, largest modules), "
                    "centrality (hub entities/modules, leaves), "
                    "dependencies (imports, cross-package coupling, circular deps), "
                    "patterns (inheritance, enums, visibility, docstring coverage), "
                    "quality (health score, god modules, circular deps, tangled modules, coupling, instability), "
                    "dead_code (Callables/TypeDefs with zero incoming CALLS edges), "
                    "complexity (top Callables by LOC-span proxy, not true cyclomatic complexity), "
                    "communities (which subsystems the repo has — clusters MODULES over the "
                    "call/import graph aggregated to module level; Memgraph backend only), "
                    "git_signals (commit-count hotspots, bus-factor risks, co-change pairs — requires "
                    "'atlas mine-git-history' to have been run; empty lists otherwise), "
                    "module_summary (dense text skeleton of everything under 'path' — signatures, first "
                    "docstring lines, internal edges, fan-in/fan-out; requires path — see summarize_module)."
                ),
            ),
        ],
        project: Annotated[str, Field("", description="Project name. Empty = auto-detect from workspace.")] = "",
        path: Annotated[
            str, Field("", description="Scope analysis to a file or package path prefix. Empty = entire project.")
        ] = "",
        limit: Annotated[
            int,
            Field(
                20,
                description="Max items per sub-section (module_summary scales it x10 for its entity budget).",
                ge=1,
                le=100,
            ),
        ] = 20,
        exclude_tests: Annotated[
            bool | None,
            Field(
                None,
                description="Exclude test files/entities from ranked/listed results (hub entities, largest "
                "modules, hotspots, community members, etc.). Default true — override to include tests.",
            ),
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        clamped = _clamp_limit(limit)
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        try:
            resolved = await _analysis_view(app, checkout, project, path)
            if isinstance(resolved, dict):
                return resolved
            project_name, view, path = resolved
            result = await _analyze_repo(
                app.graph,
                analysis,
                project_name,
                path=path,
                limit=clamped,
                test_patterns=test_patterns,
                view=view,
            )
            return await _with_staleness(app, _with_checkout(result, view), scope=project, view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Diagram the codebase. Returns {type, format, node_count, query_ms} plus either "
            "`mermaid` (format='mermaid', small graphs — renders as a picture) or `outline` "
            "(format='outline', larger import graphs — community-grouped adjacency, ~5x cheaper "
            "in tokens than Mermaid and far easier to follow at scale). Check `format` before reading."
            + _ANALYSIS_SCOPE
        ),
    )
    async def generate_diagram(
        type: Annotated[  # noqa: A002
            Literal["packages", "imports", "inheritance", "module_detail"],
            Field(
                description=(
                    "Diagram type: packages (containment tree), imports (module dependencies), "
                    "inheritance (class hierarchy), module_detail (single module's classes + methods — requires path)."
                ),
            ),
        ],
        project: Annotated[str, Field("", description="Project name. Empty = auto-detect from workspace.")] = "",
        path: Annotated[
            str,
            Field("", description="Scope to a file/package path. Required for module_detail, optional otherwise."),
        ] = "",
        max_nodes: Annotated[int, Field(30, description="Maximum nodes in the diagram.", ge=1, le=100)] = 30,
        exclude_tests: Annotated[
            bool | None,
            Field(None, description="Exclude test modules from the imports graph. Default true."),
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        max_nodes = max(1, min(max_nodes, _MAX_LIMIT))
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        try:
            resolved = await _analysis_view(app, checkout, project, path)
            if isinstance(resolved, dict):
                return resolved
            project_name, view, path = resolved
            result = await _generate_diagram(
                app.graph,
                type,
                project_name,
                path=path,
                max_nodes=max_nodes,
                test_patterns=test_patterns,
                view=view,
            )
            return await _with_staleness(app, _with_checkout(result, view), scope=project, view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

    # Shortcut tools (ADR-0013): thin top-level wrappers delegating to
    # analyze_repo with the analysis pre-set — no duplicated query logic.

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Shortcut for analyze_repo(analysis='dead_code'). Callables/TypeDefs with no incoming "
            "CALLS/USES_TYPE/IMPORTS/INHERITS/IMPLEMENTS/OVERRIDES edge and no call into their members, "
            "excluding dunder methods and test files. "
            "TREAT AS A LEAD, NOT A VERDICT — verify each hit against source before deleting anything. "
            "Known false positives: a caller defined INSIDE another function is not indexed, so its "
            "callees look dead (this hides every nested handler, e.g. decorator-registered tools); "
            "entities referenced only through a dispatch table or by reflection have no static edge; "
            "and dynamic dispatch is invisible generally. "
            "Returns: {analysis, project, dead_code_count, dead_code: [{name, qualified_name, label, "
            "kind, file_path, line_start}], truncated, query_ms}." + _ANALYSIS_SCOPE
        ),
    )
    async def find_dead_code(
        project: Annotated[str, Field("", description="Project name. Empty = auto-detect from workspace.")] = "",
        path: Annotated[
            str, Field("", description="Scope analysis to a file or package path prefix. Empty = entire project.")
        ] = "",
        limit: Annotated[int, Field(20, description="Max items to return.", ge=1, le=100)] = 20,
        exclude_tests: Annotated[
            bool | None, Field(None, description="Exclude test files/entities. Default true — override to include.")
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        clamped = _clamp_limit(limit)
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        try:
            resolved = await _analysis_view(app, checkout, project, path)
            if isinstance(resolved, dict):
                return resolved
            project_name, view, path = resolved
            result = await _analyze_repo(
                app.graph,
                "dead_code",
                project_name,
                path=path,
                limit=clamped,
                test_patterns=test_patterns,
                view=view,
            )
            return await _with_staleness(app, _with_checkout(result, view), scope=project, view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Shortcut for analyze_repo(analysis='complexity'). Top Callables by LOC-span "
            "(line_end - line_start) — a crude proxy, not true cyclomatic complexity. "
            "Returns: {analysis, project, hotspots: [{name, qualified_name, kind, file_path, "
            "line_start, line_end, loc_span}], query_ms}." + _ANALYSIS_SCOPE
        ),
    )
    async def find_complexity_hotspots(
        project: Annotated[str, Field("", description="Project name. Empty = auto-detect from workspace.")] = "",
        path: Annotated[
            str, Field("", description="Scope analysis to a file or package path prefix. Empty = entire project.")
        ] = "",
        limit: Annotated[int, Field(20, description="Max items to return.", ge=1, le=100)] = 20,
        exclude_tests: Annotated[
            bool | None, Field(None, description="Exclude test files/entities. Default true — override to include.")
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        clamped = _clamp_limit(limit)
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        try:
            resolved = await _analysis_view(app, checkout, project, path)
            if isinstance(resolved, dict):
                return resolved
            project_name, view, path = resolved
            result = await _analyze_repo(
                app.graph,
                "complexity",
                project_name,
                path=path,
                limit=clamped,
                test_patterns=test_patterns,
                view=view,
            )
            return await _with_staleness(app, _with_checkout(result, view), scope=project, view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Shortcut for analyze_repo(analysis='communities'). Answers 'what subsystems does this "
            "codebase have?' — clusters MODULES, not individual callables: the callable-level CALLS "
            "graph is aggregated up to the modules owning each endpoint (weights summed) and merged "
            "with module-to-module IMPORTS, then partitioned by deterministic greedy modularity "
            "(same input always gives the same answer). Memgraph backend only. Communities of size "
            "< 2 (isolated modules) are dropped as noise; returned largest first. "
            "Returns: {analysis, project, granularity: 'module', module_count, edge_count, "
            "modularity, community_count, communities: [{community_id, size, members: [{uid, name, "
            "qualified_name, label, file_path}]}], noise_threshold, query_ms}." + _ANALYSIS_SCOPE
        ),
    )
    async def find_communities(
        project: Annotated[str, Field("", description="Project name. Empty = auto-detect from workspace.")] = "",
        path: Annotated[
            str, Field("", description="Scope analysis to a file or package path prefix. Empty = entire project.")
        ] = "",
        limit: Annotated[
            int,
            Field(20, description="Max communities to return (also caps members shown per community).", ge=1, le=100),
        ] = 20,
        exclude_tests: Annotated[
            bool | None,
            Field(
                None,
                description="Exclude test modules from the clustered graph. Default true — override to include. "
                "Test modules are dropped before the graph is built, so test connectivity cannot bridge two "
                "production subsystems; including them typically pairs each module with its own test modules.",
            ),
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        clamped = _clamp_limit(limit)
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        try:
            resolved = await _analysis_view(app, checkout, project, path)
            if isinstance(resolved, dict):
                return resolved
            project_name, view, path = resolved
            result = await _analyze_repo(
                app.graph,
                "communities",
                project_name,
                path=path,
                limit=clamped,
                test_patterns=test_patterns,
                view=view,
            )
            return await _with_staleness(app, _with_checkout(result, view), scope=project, view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Shortcut for analyze_repo(analysis='git_signals'). Commit-count hotspots, bus-factor risks "
            "(files with <=1 distinct author), and top co-change pairs (files frequently committed together) "
            "mined from git history. Requires 'atlas mine-git-history' to have been run first — otherwise "
            "returns empty lists with mined=false, not an error. "
            "Returns: {analysis, project, mined, hotspots: [{name, qualified_name, file_path, commit_count, "
            "author_count, days_since_last_commit}], bus_factor_risks: [{name, qualified_name, file_path, "
            "commit_count, author_count}], co_change_pairs: [{a, a_file_path, b, b_file_path, count}], query_ms}."
            + _ANALYSIS_SCOPE
        ),
    )
    async def find_hotspots(
        project: Annotated[str, Field("", description="Project name. Empty = auto-detect from workspace.")] = "",
        path: Annotated[
            str, Field("", description="Scope analysis to a file or package path prefix. Empty = entire project.")
        ] = "",
        limit: Annotated[int, Field(20, description="Max items per list to return.", ge=1, le=100)] = 20,
        exclude_tests: Annotated[
            bool | None, Field(None, description="Exclude test files/entities. Default true — override to include.")
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        clamped = _clamp_limit(limit)
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        try:
            resolved = await _analysis_view(app, checkout, project, path)
            if isinstance(resolved, dict):
                return resolved
            project_name, view, path = resolved
            result = await _analyze_repo(
                app.graph,
                "git_signals",
                project_name,
                path=path,
                limit=clamped,
                test_patterns=test_patterns,
                view=view,
            )
            return await _with_staleness(app, _with_checkout(result, view), scope=project, view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Shortcut for analyze_repo(analysis='module_summary'). Dense text skeleton of an entire "
            "module or package in one call — read this instead of opening the files. For every entity "
            "under 'path': signature, visibility, line span and the FIRST docstring line only (no "
            "bodies, no full docstrings). Plus the intra-scope CALLS/INHERITS/IMPLEMENTS/USES_TYPE "
            "adjacency, the scope boundary (FAN-IN: who outside calls in — the thing get_context cannot "
            "tell you; FAN-OUT: what this scope depends on, external packages marked *), and linked "
            "notes/docs. Edge annotations like [confidence=ambiguous] mark non-default CALLS edge "
            "properties. The outline is self-describing (SCOPE/NAMES/LEGEND header). "
            "Returns: {analysis, project, path, modules, entity_count, internal_edge_count, "
            "fan_in_count, fan_out_count, truncated, outline, query_ms}, or {error, code} with "
            "'PATH_REQUIRED' when path is empty / 'NOT_FOUND' when nothing is indexed under it." + _ANALYSIS_SCOPE
        ),
    )
    async def summarize_module(
        path: Annotated[
            str,
            Field(description="File or package path prefix to summarize, e.g. 'src/code_atlas/graph' — required."),
        ],
        project: Annotated[str, Field("", description="Project name. Empty = auto-detect from workspace.")] = "",
        limit: Annotated[
            int,
            Field(20, description="Budget knob: entities are capped at limit x 10, edges at limit x 30.", ge=1, le=100),
        ] = 20,
        exclude_tests: Annotated[
            bool | None,
            Field(
                None,
                description="Exclude test callers/dependencies from the fan-in/fan-out lists. Default true — "
                "override to include. Entities inside 'path' are never filtered: you asked for that path.",
            ),
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        clamped = _clamp_limit(limit)
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        try:
            resolved = await _analysis_view(app, checkout, project, path)
            if isinstance(resolved, dict):
                return resolved
            project_name, view, path = resolved
            result = await _analyze_repo(
                app.graph,
                "module_summary",
                project_name,
                path=path,
                limit=clamped,
                test_patterns=test_patterns,
                view=view,
            )
            return await _with_staleness(app, _with_checkout(result, view), scope=project, view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")


def _register_traversal_tools(mcp: MCPServer) -> None:
    """Register trace_path and blast_radius — information-retrieval family (ADR-0013).

    Unlike analyze_repo/generate_diagram's project+path+limit signature, these
    are anchored at specific entity uid(s), matching get_node/get_context.
    """

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Find the shortest path between two entities, bounded by max_depth hops. "
            "Traverses CALLS|IMPORTS|USES_TYPE edges by default (override with edge_types). "
            "Each hop reports its edge type and endpoints; CALLS hops also carry "
            "confidence ('resolved'/'ambiguous') and strategy (see ADR-0014). "
            "Returns: {found, from_uid, to_uid, hop_count, hops: [{from, to, edge_type, "
            "confidence, strategy}], query_ms}, or {found: false, message} if no path "
            "exists within max_depth."
            " Answers for this session's checkout; pass checkout ('all', or names) to choose others. "
            "The answer's `checkout` names what it answered for."
        ),
    )
    async def trace_path(
        from_uid: Annotated[str, Field(description="uid of the starting entity (from get_node/hybrid_search).")],
        to_uid: Annotated[str, Field(description="uid of the target entity.")],
        max_depth: Annotated[int, Field(6, description="Maximum hops to search.", ge=1, le=10)] = 6,
        edge_types: Annotated[
            str,
            Field("", description="Comma-separated relationship types to traverse. Empty = CALLS,IMPORTS,USES_TYPE."),
        ] = "",
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        types, type_error = _parse_rel_types(edge_types, _DEFAULT_TRACE_EDGE_TYPES)
        if type_error:
            return type_error
        depth = _clamp_depth(max_depth)
        try:
            view = await _query_view(app, checkout)
            if isinstance(view, dict):
                return view
            result = await _trace_path(app.graph, from_uid, to_uid, max_depth=depth, edge_types=types, view=view)
            return await _with_staleness(app, _with_checkout(result, view), view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Depth-limited transitive closure of callers/callees/both from an entity — "
            "'what would be affected if I change this'. Traverses the dependency edges by "
            "default — CALLS, USES_TYPE, IMPLEMENTS, OVERRIDES, INHERITS, REFERENCES, "
            "REGISTERED_BY, IMPORTS (override with edge_types). Each hit carries `via`, the "
            "edge types by which it reaches the entity, so a dependent found through "
            "USES_TYPE is not read as a caller. Containment (DEFINES/CONTAINS) is excluded: "
            "it would make changing one method 'affect' everything its class touches. "
            "Flags entities reachable only via an ambiguous edge as ambiguous_only=true — a "
            "heuristic, not a guarantee (see ADR-0014): no path made entirely of "
            "confidence:'resolved' edges reaches it within max_depth. "
            "Returns: {uid, direction, max_depth, affected_count, affected: [{uid, name, "
            "qualified_name, label, file_path, min_depth, direction, via, ambiguous_only}], "
            "truncated, query_ms}."
            " Answers for this session's checkout; pass checkout ('all', or names) to choose others. "
            "The answer's `checkout` names what it answered for."
        ),
    )
    async def blast_radius(
        uid: Annotated[str, Field(description="uid of the entity to analyze (from get_node/hybrid_search).")],
        direction: Annotated[
            Literal["callers", "callees", "both"],
            Field(
                "callers",
                description="callers (who transitively depends on this), callees (what this depends on), or both.",
            ),
        ] = "callers",
        max_depth: Annotated[int, Field(3, description="Maximum hops to traverse.", ge=1, le=10)] = 3,
        edge_types: Annotated[
            str, Field("", description="Comma-separated relationship types to traverse. Empty = CALLS.")
        ] = "",
        limit: Annotated[int, Field(20, description="Max affected entities to return.", ge=1, le=100)] = 20,
        exclude_tests: Annotated[
            bool | None,
            Field(
                None,
                description=(
                    "Exclude test entities from the affected list and affected_count. Default true — "
                    "override to include. Distinct from the per-entity test_only flag, which reports "
                    "whether a test-free call path reaches the entity, not where the entity lives."
                ),
            ),
        ] = None,
        checkout: _CheckoutArg = "",
        ctx: Context = None,  # ty: ignore[invalid-parameter-default]
    ) -> dict[str, Any]:
        try:
            app = await _ensure_root(ctx)
        except IndexNotReadyError as exc:
            return _error(str(exc), code="INDEX_REQUIRED")
        types, type_error = _parse_rel_types(edge_types, _DEFAULT_BLAST_EDGE_TYPES)
        if type_error:
            return type_error
        depth = _clamp_depth(max_depth)
        clamped_limit = _clamp_limit(limit)
        test_patterns = _resolve_test_patterns(app.settings.search, exclude_tests)
        try:
            view = await _query_view(app, checkout)
            if isinstance(view, dict):
                return view
            result = await _blast_radius(
                app.graph,
                uid,
                view=view,
                direction=direction,
                max_depth=depth,
                edge_types=types,
                limit=clamped_limit,
                test_patterns=test_patterns,
            )
            return await _with_staleness(app, _with_checkout(result, view), view=view)
        except QueryTimeoutError as exc:
            return _error(str(exc), code="QUERY_TIMEOUT")
