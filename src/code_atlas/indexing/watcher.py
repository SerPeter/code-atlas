"""Filesystem watcher with hybrid debounce for real-time indexing.

Watches the project directory for file changes and publishes
:class:`~code_atlas.events.FileChanged` events to Valkey Streams.
Uses a hybrid debounce strategy: each change resets a short timer,
and the first change in a batch starts a max-wait ceiling.
Whichever fires first triggers a flush.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from watchfiles import Change, awatch

from code_atlas.events import EventBus, FileChanged, Topic
from code_atlas.indexing.orchestrator import classify_file_project
from code_atlas.telemetry import get_metrics, get_tracer, mark_span_error

if TYPE_CHECKING:
    from code_atlas.indexing.orchestrator import DetectedProject, FileScope
    from code_atlas.settings import WatcherSettings

_tracer = get_tracer(__name__)

# Map watchfiles Change enum → FileChanged.change_type strings
_CHANGE_TYPE_MAP: dict[Change, str] = {
    Change.added: "created",
    Change.modified: "modified",
    Change.deleted: "deleted",
}

# The tree watch's Rust side yields an empty batch after this long without changes. That
# first yield is the only outside proof the watch is armed -- ``awatch`` builds its
# ``RustNotify`` inside the generator -- so this bounds how long a re-arm keeps the old
# watch running alongside the new one.
_TREE_RUST_TIMEOUT_MS = 1000
# A top-level directory can vanish between listing it and arming a watch on it, which
# raises FileNotFoundError; each attempt re-lists.
_ARM_ATTEMPTS = 3

# What notify's walk reports when one path under a watch cannot be visited: a symlink that
# points at itself (ELOOP) or a symlink to an ancestor. Only the polling backend reports these
# -- watchfiles turns polling on by itself under WSL -- and it rescans on every poll, so the
# error is not transient: watchfiles raises it as fatal, and retrying the same paths fails
# the same way every time.
_UNWATCHABLE_RE = re.compile(r"IO error for operation on (.+?): |File system loop found: (.+?) points to an ancestor")


def _unwatchable_path(exc: BaseException | None) -> Path | None:
    """The path a failed watch names as the one it could not walk, if it names one.

    awatch raises from inside an anyio task group, so the watchfiles error is usually
    wrapped in an ExceptionGroup whose own message does not carry it.
    """
    pending = [exc] if exc is not None else []
    while pending:
        current = pending.pop()
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        elif (match := _UNWATCHABLE_RE.search(str(current))) is not None:
            return Path(match.group(1) or match.group(2))
    return None


def _paths_around(directory: Path, bad: set[Path]) -> list[Path]:
    """What to watch under *directory* so that no path in *bad* is ever walked.

    A directory on the way to a bad path cannot be watched itself, recursively or not: the
    polling walk visits its entries, the bad one included. So it is descended into instead,
    and its files are watched one by one -- edits to them still arrive, and only an entry
    created there later goes unseen.
    """
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return []
    paths: list[Path] = []
    for entry in entries:
        path = Path(entry.path)
        if path in bad:
            continue
        below = {b for b in bad if b.is_relative_to(path)}
        if below and entry.is_dir(follow_symlinks=False):
            paths.extend(_paths_around(path, below))
        else:
            paths.append(path)
    return paths


class FileWatcher:
    """Async filesystem watcher that produces FileChanged events.

    Uses ``watchfiles.awatch`` (Rust-backed) for efficient cross-platform
    filesystem monitoring, with a hybrid debounce strategy to coalesce
    rapid changes (e.g. branch switch, rebase, bulk save).

    Two OS watches, because neither watchfiles nor the OS can exclude a subtree from a
    recursive one: a non-recursive watch on the root (top-level files, and top-level
    directories appearing or going away) and one recursive watch over the top-level
    directories the scope can include anything from (``FileScope.is_watch_root``). A write
    under ``.venv/`` or ``.claude/`` therefore never becomes an event at all, where one
    recursive root watch delivered every such file to Python to be rejected -- 5,000 files
    written under ``.claude/`` cost 5,105 events and half a second of event loop. Excludes
    deeper than the top level still arrive and are filtered by :meth:`_on_change`.

    Parameters
    ----------
    project_root:
        Absolute path to the project directory to watch.
    bus:
        EventBus for publishing FileChanged events.
    scope:
        FileScope filter — only changes passing ``is_included()`` are published.
    settings:
        WatcherSettings controlling debounce and max-wait timers.
    known_files:
        Watch-root-relative POSIX paths already known to be in scope (e.g.
        from an initial ``FileScope.scan()``). Seeds directory rename/delete
        detection — a bare directory path never matches the include spec, so
        without a known-files snapshot every file it contained would be
        silently orphaned instead of getting its own deletion event.
    """

    def __init__(
        self,
        project_root: str | Path,
        bus: EventBus,
        scope: FileScope,
        settings: WatcherSettings,
        *,
        sub_projects: list[DetectedProject] | None = None,
        root_name: str = "",
        known_files: list[str] | None = None,
    ) -> None:
        self._root = Path(project_root).resolve()
        self._bus = bus
        self._scope = scope
        self._debounce_s = settings.debounce_s
        self._max_wait_s = settings.max_wait_s
        self._sub_projects = sub_projects or []
        self._root_name = root_name
        self._known_files: set[str] = set(known_files or [])

        # Pending changes keyed by watch-root-relative POSIX path (latest event wins)
        self._pending: dict[str, FileChanged] = {}
        self._flush_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()

        # Timer tasks
        self._debounce_task: asyncio.Task[None] | None = None
        self._max_wait_task: asyncio.Task[None] | None = None

        # The recursive tree watch: which top-level directories it covers, and its task
        self._tree_dirs: list[str] = []
        self._tree_stop: asyncio.Event | None = None
        self._tree_task: asyncio.Task[None] | None = None
        self._rearm_lock = asyncio.Lock()
        self._tree_failure: BaseException | None = None
        # Paths a watch could not walk. Kept for the watcher's lifetime so a re-arm does not
        # rediscover each of them one failed attempt at a time.
        self._unwatchable: set[Path] = set()
        self._rerouting: asyncio.Task[None] | None = None

    async def run(self) -> None:
        """Watch for filesystem changes until :meth:`stop` is called."""
        logger.info("Watching {} (debounce={}s, max_wait={}s)", self._root, self._debounce_s, self._max_wait_s)

        root_task = asyncio.get_running_loop().create_task(self._watch_root())
        try:
            await self._rearm_tree()
            await root_task
        finally:
            if not root_task.done():
                root_task.cancel()
                await asyncio.gather(root_task, return_exceptions=True)
            if self._rerouting is not None:
                # Before the final stop, so a watch it arms is the one that gets stopped.
                await asyncio.gather(self._rerouting, return_exceptions=True)
            async with self._rearm_lock:
                await self._stop_tree()

        if self._tree_failure is not None:
            raise self._tree_failure

        # Drain any remaining pending changes on shutdown
        if self._pending:
            await self._flush()

        logger.info("Watcher stopped")

    async def _watch_root(self) -> None:
        """Non-recursive watch on the root: top-level files, and the tree watch's topology."""
        async for changes in awatch(
            self._root,
            debounce=200,
            step=100,
            stop_event=self._stop_event,
            watch_filter=None,
            recursive=False,
        ):
            if self._stop_event.is_set():
                break
            # Re-arm BEFORE _on_change expands a new directory: the walk then finds what
            # was already inside it, and the new watch everything written after.
            if any(change in (Change.added, Change.deleted) for change, _ in changes):
                await self._rearm_tree()
            await self._on_change(changes)

    async def _watch_tree(self, paths: list[Path], stop: asyncio.Event, armed: asyncio.Event) -> None:
        """Recursive watch over *paths*; sets *armed* once the OS watch exists."""
        try:
            async for changes in awatch(
                *paths,
                debounce=200,
                step=100,
                stop_event=stop,
                watch_filter=None,
                yield_on_timeout=True,
                rust_timeout=_TREE_RUST_TIMEOUT_MS,
            ):
                armed.set()
                if stop.is_set() or self._stop_event.is_set():
                    break
                if changes:
                    await self._on_change(changes)
        except Exception as exc:
            if not armed.is_set():
                raise  # the arming loop in _rearm_tree retries
            if self._note_unwatchable(exc):
                # A path that became unwalkable after arming -- a job creating a looping
                # symlink under a watched tree -- is routed around like one found at arming.
                # From a task of its own, because _rearm_tree waits for this one to end.
                self._rerouting = asyncio.get_running_loop().create_task(self._rearm_tree(force=True))
                return
            # A watch that dies after arming would leave every included directory unwatched
            # while the watcher looked alive -- stop it, and let run() raise, as an awatch
            # failure did when there was only one watch.
            logger.exception("Tree watch on {} failed", [p.name for p in paths])
            self._tree_failure = exc
            self.stop()

    def _list_top_level_dirs(self) -> tuple[list[str], list[str]]:
        """Return (watched, skipped) top-level directory names, each sorted."""
        try:
            names = sorted(e.name for e in os.scandir(self._root) if e.is_dir(follow_symlinks=False))
        except OSError:
            return [], []
        watched = [n for n in names if self._scope.is_watch_root(n)]
        return watched, [n for n in names if n not in watched]

    def _tree_paths(self, dirs: list[str]) -> list[Path]:
        """The paths to watch recursively for *dirs*, routed around every unwatchable path."""
        paths: list[Path] = []
        for d in dirs:
            top = self._root / d
            if top in self._unwatchable:
                continue
            bad = {u for u in self._unwatchable if u.is_relative_to(top)}
            paths.extend(_paths_around(top, bad) if bad else [top])
        return paths

    def _note_unwatchable(self, exc: BaseException | None) -> bool:
        """Record the path *exc* says a watch cannot walk; False if it names nothing new under the root."""
        bad = _unwatchable_path(exc)
        if bad is None or bad in self._unwatchable or not bad.is_relative_to(self._root) or bad == self._root:
            return False
        self._unwatchable.add(bad)
        logger.warning(
            "Not watching {} ({!r}): it cannot be walked, and one such path fails a whole recursive watch. "
            "Everything else stays watched except entries created later in the directories leading to it "
            "({} and above); the next catch-up index picks those up",
            bad,
            exc,
            bad.parent,
        )
        return True

    async def _rearm_tree(self, *, force: bool = False) -> None:
        """Point the tree watch at the current set of top-level directories, if it changed (or *force*).

        The new watch is armed before the old one stops, so a re-arm can deliver a change
        twice (``_pending`` and the hash gate absorb that) but never miss one.

        A watch that names a path it cannot walk is re-armed around that path rather than
        retried as it was: every retry walks the same path and fails the same way, which is
        how one looping symlink under ``training/`` used to leave the whole tree unwatched.
        Routing around a path does not count as a failed attempt, because each one strictly
        shrinks what is left to fail.
        """
        loop = asyncio.get_running_loop()
        async with self._rearm_lock:
            attempts = 0
            exc: BaseException | None = None
            while attempts < _ARM_ATTEMPTS:
                if self._stop_event.is_set():
                    return
                dirs, skipped = self._list_top_level_dirs()
                if dirs == self._tree_dirs and not force:
                    return

                stop = asyncio.Event()
                task: asyncio.Task[None] | None = None
                paths = self._tree_paths(dirs)
                if paths:
                    armed = asyncio.Event()
                    task = loop.create_task(self._watch_tree(paths, stop, armed))
                    armed_wait = loop.create_task(armed.wait())
                    try:
                        await asyncio.wait({task, armed_wait}, return_when=asyncio.FIRST_COMPLETED)
                    except BaseException:
                        stop.set()
                        raise
                    finally:
                        armed_wait.cancel()
                    if not armed.is_set():
                        exc = None if task.cancelled() else task.exception()
                        if self._note_unwatchable(exc):
                            continue
                        attempts += 1
                        logger.warning("Tree watch on {} did not start ({!r}) -- re-listing", dirs, exc)
                        continue

                await self._stop_tree()
                self._tree_dirs, self._tree_stop, self._tree_task = dirs, stop, task
                logger.debug("Tree watch on {} top-level dir(s) {}; skipped {}", len(dirs), dirs, skipped)
                return
            if force:
                # A forced re-arm replaces a watch that has already died, so there is nothing
                # to keep: _tree_dirs would name dirs no task watches, and every later re-arm
                # would see them unchanged and return. Fail as a watch dying after arming does.
                logger.error("Tree watch could not be re-armed after {} attempts ({!r})", _ARM_ATTEMPTS, exc)
                self._tree_failure = exc or RuntimeError("tree watch could not be re-armed")
                self.stop()
                return
            logger.error("Tree watch could not start after {} attempts; keeping {}", _ARM_ATTEMPTS, self._tree_dirs)

    async def _stop_tree(self) -> None:
        """Stop the current tree watch and wait for its thread to exit."""
        if self._tree_stop is not None:
            self._tree_stop.set()
        if self._tree_task is not None:
            await asyncio.gather(self._tree_task, return_exceptions=True)
        self._tree_dirs, self._tree_stop, self._tree_task = [], None, None

    def stop(self) -> None:
        """Signal the watcher to stop and cancel pending timers."""
        self._stop_event.set()
        if self._tree_stop is not None:
            self._tree_stop.set()
        if self._debounce_task is not None:
            self._debounce_task.cancel()
            self._debounce_task = None
        if self._max_wait_task is not None:
            self._max_wait_task.cancel()
            self._max_wait_task = None

    @property
    def stopped(self) -> bool:
        """True once :meth:`stop` has been called."""
        return self._stop_event.is_set()

    async def _on_change(self, changes: set[tuple[Change, str]]) -> None:
        """Filter and accumulate changes, then reset debounce timer."""
        accepted = 0
        for change, abs_path in changes:
            try:
                rel_path = Path(abs_path).relative_to(self._root).as_posix()
            except ValueError:
                continue

            if not self._scope.is_included(rel_path):
                # A directory rename/delete has no extension of its own, so the
                # include spec always rejects the bare directory path — expand
                # it against known/on-disk files instead of dropping it, or every
                # entity it contained is silently orphaned in the graph.
                accepted += await self._accept_uncovered_path(change, abs_path, rel_path)
                continue

            change_type = _CHANGE_TYPE_MAP.get(change)
            if change_type is None:
                continue

            if change_type == "deleted":
                self._known_files.discard(rel_path)
            else:
                self._known_files.add(rel_path)

            self._queue_change(rel_path, change_type)
            accepted += 1

        if accepted == 0:
            return

        logger.debug("{} change(s) accepted, {} pending total", accepted, len(self._pending))

        # Start max-wait ceiling on first change in this batch
        if self._max_wait_task is None:
            self._start_max_wait()

        # Reset debounce timer
        self._reset_debounce()

    async def _accept_uncovered_path(self, change: Change, abs_path: str, rel_path: str) -> int:
        """Expand a directory that appeared or went away and the include spec rejected.

        Only ``added`` and ``deleted`` expand. A directory also reports ``modified``
        every time an entry is created or removed inside it, and expanding THAT walks
        the whole subtree and re-publishes every file under it as modified. On the repo
        root that is the entire project, on a loop, for as long as anything keeps
        touching a top-level path: measured at 4,412 events every 60-110s and
        20,331,409 in total, which outran the AST stage five to one and pushed the
        stream past its MAXLEN so unprocessed events were trimmed away.

        Nothing is lost by skipping it. inotify already reports the individual files
        that changed inside a directory; the expansion exists only for the case where
        the directory itself is the whole event, so the files under it never get one.

        An ``added`` directory the scope excludes is not walked at all. Every directory
        created under one -- a worktree in ``.claude/``, each ``site-packages/<pkg>`` a
        ``uv sync`` writes -- reports its own ``added``, so walking them walks the same
        ~200k-file ``.venv`` over and over: three watchers sat at 99% CPU for days doing it.

        Returns the number of individual file changes queued.
        """
        if change == Change.deleted:
            affected = self._expand_directory_delete(rel_path)
            change_type = "deleted"
        elif change == Change.added and not self._scope.is_dir_excluded(rel_path) and Path(abs_path).is_dir():
            affected = await self._expand_directory_add(Path(abs_path))
            change_type = "created"
        else:
            logger.trace("SKIP {}: excluded by scope", rel_path)
            return 0

        if not affected:
            logger.trace("SKIP {}: excluded by scope", rel_path)
            return 0

        for f_rel in affected:
            self._queue_change(f_rel, change_type)
        return len(affected)

    def _expand_directory_delete(self, rel_path: str) -> list[str]:
        """Return (and forget) previously known files under a deleted/renamed-away directory."""
        prefix = rel_path + "/"
        affected = [f for f in self._known_files if f == rel_path or f.startswith(prefix)]
        for f in affected:
            self._known_files.discard(f)
        return affected

    async def _expand_directory_add(self, abs_dir: Path) -> list[str]:
        """Discover in-scope files under a newly appeared/renamed-in directory.

        Runs the ``os.walk`` scan in a worker thread (like ``FileScope.scan`` in
        daemon.py) so a large directory add doesn't block the event loop and stall
        the watcher's debounce/flush timers and event delivery for other files.
        """
        discovered = await asyncio.to_thread(self._walk_dir_for_included_files, abs_dir)
        self._known_files.update(discovered)
        return discovered

    def _walk_dir_for_included_files(self, abs_dir: Path) -> list[str]:
        """Blocking os.walk scan -- must only be called via ``asyncio.to_thread``.

        Prunes excluded and symlinked directories the same way ``FileScope.scan`` does.
        """
        discovered: list[str] = []
        for dirpath, dirnames, filenames in os.walk(abs_dir):
            cur_rel = Path(dirpath).relative_to(self._root).as_posix()
            dirnames[:] = [
                d
                for d in dirnames
                if not self._scope.is_dir_excluded(f"{cur_rel}/{d}" if cur_rel else d)
                and not Path(dirpath, d).is_symlink()
            ]
            for fname in filenames:
                f_rel = f"{cur_rel}/{fname}" if cur_rel else fname
                if self._scope.is_included(f_rel):
                    discovered.append(f_rel)
        return discovered

    def _queue_change(self, rel_path: str, change_type: str) -> None:
        """Resolve the owning project and enqueue a FileChanged for *rel_path*."""
        # Resolve the owning project: monorepo sub-project or the watch root itself
        sub = classify_file_project(rel_path, self._sub_projects) if self._sub_projects else None
        if sub is not None:
            project_name = f"{self._root_name}/{sub.name}" if self._root_name else sub.name
            event_path = rel_path[len(sub.path) + 1 :]  # re-relativize to the sub-project root
            project_root = str(sub.root)
        else:
            project_name = self._root_name
            event_path = rel_path
            project_root = str(self._root)

        self._pending[rel_path] = FileChanged(
            path=event_path,
            change_type=change_type,
            project_name=project_name,
            project_root=project_root,
        )

    def _reset_debounce(self) -> None:
        """Cancel and restart the debounce timer."""
        if self._debounce_task is not None:
            self._debounce_task.cancel()
        self._debounce_task = asyncio.get_running_loop().create_task(self._debounce_wait())

    async def _debounce_wait(self) -> None:
        """Wait for the debounce period, then flush."""
        await asyncio.sleep(self._debounce_s)
        await self._flush()

    def _start_max_wait(self) -> None:
        """Start the max-wait ceiling timer (once per batch)."""
        self._max_wait_task = asyncio.get_running_loop().create_task(self._max_wait_wait())

    async def _max_wait_wait(self) -> None:
        """Wait for the max-wait period, then flush."""
        await asyncio.sleep(self._max_wait_s)
        await self._flush()

    async def _flush(self) -> None:
        """Drain pending changes and publish FileChanged events.

        Uses a lock to prevent concurrent flushes. Changes arriving
        during flush are accumulated for the next batch.
        """
        async with self._flush_lock:
            # Cancel the timer that didn't trigger this flush — never the task
            # currently executing it (a self-cancel would abort the publish
            # loop at its first await, after _pending was already cleared).
            # Null both refs so a change arriving mid-publish starts fresh timers.
            current = asyncio.current_task()
            if self._debounce_task is not None:
                if self._debounce_task is not current:
                    self._debounce_task.cancel()
                self._debounce_task = None
            if self._max_wait_task is not None:
                if self._max_wait_task is not current:
                    self._max_wait_task.cancel()
                self._max_wait_task = None

            if not self._pending:
                return

            # Snapshot and clear
            batch = dict(self._pending)
            self._pending.clear()

        # Publish outside the lock so new changes can accumulate
        logger.info("Flushing {} file change(s)", len(batch))
        items = list(batch.items())
        # The front of the pipeline, and until now the only stage with no signal at all.
        # A trace that begins at ast.process_batch cannot show that a change was seen,
        # debounced and published -- only that something was eventually consumed, which
        # is no help at all when the question is why nothing was.
        with _tracer.start_as_current_span(
            "watcher.flush", attributes={"files": len(items), "root": self._root_name}
        ) as span:
            for i, (_, event) in enumerate(items):
                try:
                    await self._bus.publish(Topic.FILE_CHANGED, event)
                except Exception as exc:
                    # Never drop the snapshotted batch: re-queue the unpublished
                    # remainder so the next flush retries it (S7 durability spirit).
                    remainder = items[i:]
                    logger.exception("Publish failed — re-queueing {} unpublished change(s) for retry", len(remainder))
                    for key, ev in remainder:
                        # A newer event that arrived mid-publish wins over the requeued one
                        self._pending.setdefault(key, ev)
                    span.set_attribute("published", i)
                    span.set_attribute("requeued", len(remainder))
                    mark_span_error(span, exc)
                    if not self._stop_event.is_set():
                        self._reset_debounce()  # schedule the retry flush
                    return
                get_metrics().watcher_events.add(1, {"change_type": event.change_type})
            span.set_attribute("published", len(items))
