"""Unit tests for the file watcher with hybrid debounce."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING

from watchfiles import Change

from code_atlas.events import FileChanged
from code_atlas.indexing.orchestrator import DetectedProject, FileScope
from code_atlas.indexing.watcher import FileWatcher
from code_atlas.settings import AtlasSettings, WatcherSettings

if TYPE_CHECKING:
    from code_atlas.events import Topic


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class StubScope:
    """Minimal FileScope substitute that accepts/rejects based on a set."""

    def __init__(self, *, excluded: set[str] | None = None) -> None:
        self._excluded = excluded or set()

    def is_included(self, rel_path: str) -> bool:
        for pat in self._excluded:
            if pat.endswith("/") and rel_path.startswith(pat):
                return False
            if rel_path == pat:
                return False
        return True

    def is_dir_excluded(self, rel_dir: str) -> bool:
        return any(pat.endswith("/") and f"{rel_dir}/".startswith(pat) for pat in self._excluded)


class ExtensionStubScope:
    """FileScope substitute that mimics the real include-spec: only files
    with a recognized extension pass. A bare directory path (no extension)
    is rejected — exactly like the real ``FileScope.is_included()``.
    """

    def __init__(self, *, ext: str = ".py") -> None:
        self._ext = ext

    def is_included(self, rel_path: str) -> bool:
        return rel_path.endswith(self._ext)

    def is_dir_excluded(self, rel_dir: str) -> bool:
        return False


class RecordingBus:
    """Fake EventBus that records published events.

    ``publish`` yields control before recording — the real bus suspends on
    network I/O, which is exactly where a pending cancellation of the
    flushing timer task would be delivered. A non-yielding fake masks the
    _flush self-cancel bug entirely.
    """

    def __init__(self) -> None:
        self.published: list[tuple[Topic, FileChanged]] = []

    async def publish(self, topic: Topic, event: FileChanged) -> bytes:
        await asyncio.sleep(0)
        self.published.append((topic, event))
        return b"fake-id"


class FlakyBus(RecordingBus):
    """Bus whose publish raises a configurable number of times, then succeeds."""

    def __init__(self, failures: int = 1) -> None:
        super().__init__()
        self._failures = failures

    async def publish(self, topic: Topic, event: FileChanged) -> bytes:
        await asyncio.sleep(0)
        if self._failures > 0:
            self._failures -= 1
            raise ConnectionError("bus down")
        return await super().publish(topic, event)


def _make_watcher(
    tmp_path: Path,
    bus: RecordingBus,
    *,
    debounce_s: float = 0.1,
    max_wait_s: float = 0.5,
    excluded: set[str] | None = None,
) -> FileWatcher:
    """Create a FileWatcher with fast timers for testing."""
    scope = StubScope(excluded=excluded)
    settings = WatcherSettings(debounce_s=debounce_s, max_wait_s=max_wait_s)
    return FileWatcher(tmp_path, bus, scope, settings)  # ty: ignore[invalid-argument-type]


def _make_monorepo_watcher(
    tmp_path: Path,
    bus: RecordingBus,
    subs: list[DetectedProject],
    *,
    root_name: str = "mono",
) -> FileWatcher:
    """Create a monorepo FileWatcher with detected sub-projects."""
    return FileWatcher(
        tmp_path,
        bus,  # ty: ignore[invalid-argument-type]
        StubScope(),  # ty: ignore[invalid-argument-type]
        WatcherSettings(debounce_s=0.05, max_wait_s=0.5),
        sub_projects=subs,
        root_name=root_name,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestChangeTypeMapping:
    """Verify watchfiles Change enum maps to correct change_type strings."""

    async def test_added_maps_to_created(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus)
        await watcher._on_change({(Change.added, str(tmp_path / "new.py"))})
        ev = watcher._pending["new.py"]
        assert ev.change_type == "created"

    async def test_modified_maps_to_modified(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus)
        await watcher._on_change({(Change.modified, str(tmp_path / "edit.py"))})
        ev = watcher._pending["edit.py"]
        assert ev.change_type == "modified"

    async def test_deleted_maps_to_deleted(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus)
        await watcher._on_change({(Change.deleted, str(tmp_path / "gone.py"))})
        ev = watcher._pending["gone.py"]
        assert ev.change_type == "deleted"


class TestExclusionFiltering:
    """Changes to excluded paths are ignored."""

    async def test_git_dir_excluded(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, excluded={".git/"})
        await watcher._on_change({(Change.modified, str(tmp_path / ".git" / "index"))})
        assert watcher._pending == {}

    async def test_atlas_dir_excluded(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, excluded={".atlas/"})
        await watcher._on_change({(Change.modified, str(tmp_path / ".atlas" / "state.json"))})
        assert watcher._pending == {}

    async def test_included_file_accepted(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, excluded={".git/"})
        await watcher._on_change({(Change.modified, str(tmp_path / "src" / "main.py"))})
        assert "src/main.py" in watcher._pending

    async def test_path_outside_root_skipped(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus)
        await watcher._on_change({(Change.modified, "/some/other/path/file.py")})
        assert watcher._pending == {}


class TestTimerFiredFlush:
    """Timer-fired flushes must publish every pending event.

    Regression for the _flush self-cancel bug: _flush() cancelled the timer
    task currently executing it, so CancelledError fired at the first await
    inside bus.publish — after _pending was already cleared — and every
    timer-fired batch was silently dropped.
    """

    async def test_debounce_flush_publishes_all_events(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, debounce_s=0.05, max_wait_s=5.0)

        await watcher._on_change(
            {
                (Change.modified, str(tmp_path / "a.py")),
                (Change.modified, str(tmp_path / "b.py")),
                (Change.modified, str(tmp_path / "c.py")),
            }
        )
        await asyncio.sleep(0.3)

        assert {ev.path for _, ev in bus.published} == {"a.py", "b.py", "c.py"}
        assert watcher._pending == {}

    async def test_max_wait_flush_publishes_all_events(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, debounce_s=5.0, max_wait_s=0.1)

        await watcher._on_change({(Change.modified, str(tmp_path / "a.py"))})
        await watcher._on_change({(Change.modified, str(tmp_path / "b.py"))})
        await asyncio.sleep(0.4)

        assert {ev.path for _, ev in bus.published} == {"a.py", "b.py"}


class TestDebounceReset:
    """Rapid changes within the debounce window produce a single flush."""

    async def test_rapid_changes_single_flush(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, debounce_s=0.15, max_wait_s=5.0)

        # Simulate rapid changes — each resets the debounce timer
        await watcher._on_change({(Change.modified, str(tmp_path / "a.py"))})
        await asyncio.sleep(0.05)
        await watcher._on_change({(Change.modified, str(tmp_path / "b.py"))})
        await asyncio.sleep(0.05)
        await watcher._on_change({(Change.modified, str(tmp_path / "c.py"))})

        # Wait for debounce to fire (0.15s after last change)
        await asyncio.sleep(0.25)

        # All three files should be flushed in a single batch
        assert len(bus.published) == 3
        paths = {ev.path for _, ev in bus.published}
        assert paths == {"a.py", "b.py", "c.py"}

    async def test_latest_change_type_wins(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, debounce_s=0.1, max_wait_s=5.0)

        # Same file: created -> modified -> latest type wins
        await watcher._on_change({(Change.added, str(tmp_path / "x.py"))})
        await watcher._on_change({(Change.modified, str(tmp_path / "x.py"))})

        await asyncio.sleep(0.2)

        assert len(bus.published) == 1
        assert bus.published[0][1].change_type == "modified"


class TestMaxWaitCeiling:
    """Continuous changes beyond max-wait trigger a forced flush."""

    async def test_max_wait_forces_flush(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, debounce_s=0.3, max_wait_s=0.2)

        # First change starts the max-wait timer
        await watcher._on_change({(Change.modified, str(tmp_path / "a.py"))})

        # Keep resetting debounce before it fires
        await asyncio.sleep(0.1)
        await watcher._on_change({(Change.modified, str(tmp_path / "b.py"))})

        # Max-wait (0.2s) should fire before debounce (0.3s)
        await asyncio.sleep(0.2)

        assert len(bus.published) >= 1
        paths = {ev.path for _, ev in bus.published}
        assert "a.py" in paths


class TestFlushSerialization:
    """Changes arriving during flush are queued for the next batch."""

    async def test_changes_during_flush_queued(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, debounce_s=0.1, max_wait_s=5.0)

        # Add initial changes and trigger flush
        await watcher._on_change({(Change.modified, str(tmp_path / "first.py"))})
        await asyncio.sleep(0.15)

        # First flush should have completed
        assert len(bus.published) == 1
        assert bus.published[0][1].path == "first.py"

        # Now add more changes — should start a new batch
        await watcher._on_change({(Change.modified, str(tmp_path / "second.py"))})
        await asyncio.sleep(0.15)

        assert len(bus.published) == 2
        assert bus.published[1][1].path == "second.py"


class TestGracefulShutdown:
    """stop() cancels pending timers and allows clean exit."""

    async def test_stop_cancels_timers(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, debounce_s=10.0, max_wait_s=30.0)

        # Add a change (starts timers) but stop before they fire
        await watcher._on_change({(Change.modified, str(tmp_path / "a.py"))})
        assert watcher._debounce_task is not None

        watcher.stop()
        assert watcher.stopped
        assert watcher._debounce_task is None
        assert watcher._max_wait_task is None

    async def test_stop_drains_pending(self, tmp_path: Path) -> None:
        """Calling stop during run() should drain remaining pending changes."""
        bus = RecordingBus()
        watcher = _make_watcher(tmp_path, bus, debounce_s=10.0, max_wait_s=30.0)

        # Manually add pending changes (simulating what _on_change does)
        watcher._pending["drain_me.py"] = FileChanged(path="drain_me.py", change_type="modified")

        # Flush should publish the pending change
        await watcher._flush()
        assert len(bus.published) == 1
        assert bus.published[0][1].path == "drain_me.py"


class TestFlushPublishFailure:
    """A publish failure must not drop the snapshotted batch.

    Regression for the silent-loss path: _flush cleared _pending before
    publishing, so a raised publish lost the whole batch and the exception
    died in the unobserved timer task.
    """

    async def test_failed_publish_requeues_remainder_and_retries(self, tmp_path: Path) -> None:
        bus = FlakyBus(failures=1)
        watcher = _make_watcher(tmp_path, bus, debounce_s=0.05, max_wait_s=5.0)
        await watcher._on_change(
            {
                (Change.modified, str(tmp_path / "a.py")),
                (Change.modified, str(tmp_path / "b.py")),
            }
        )

        # First flush: publish raises on the first event — the whole batch is re-queued
        await watcher._flush()
        assert bus.published == []
        assert set(watcher._pending) == {"a.py", "b.py"}
        assert watcher._debounce_task is not None  # retry flush is scheduled

        # Retry succeeds and drains the re-queued batch
        await watcher._flush()
        assert {ev.path for _, ev in bus.published} == {"a.py", "b.py"}
        assert watcher._pending == {}


class TestMonorepoPathIdentity:
    """Watcher seals the S4 path-identity contract into published events.

    FileChanged.path must be relative to the OWNING project's root (the
    sub-project root for monorepo sub-project files), project_name must be
    the graph identity ("{root}/{sub}"), and project_root must be the
    owning project root — matching what the full indexer stores on nodes.
    """

    async def test_sub_project_event_identity(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        subs = [
            DetectedProject(
                name="core",
                path="packages/core",
                root=tmp_path / "packages" / "core",
                marker="pyproject.toml",
            )
        ]
        watcher = _make_monorepo_watcher(tmp_path, bus, subs)

        await watcher._on_change({(Change.modified, str(tmp_path / "packages" / "core" / "src" / "foo.py"))})
        await watcher._flush()

        assert len(bus.published) == 1
        ev = bus.published[0][1]
        assert ev.path == "src/foo.py"
        assert ev.project_name == "mono/core"
        assert ev.project_root == str(tmp_path / "packages" / "core")

    async def test_root_file_event_identity(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        subs = [
            DetectedProject(
                name="core",
                path="packages/core",
                root=tmp_path / "packages" / "core",
                marker="pyproject.toml",
            )
        ]
        watcher = _make_monorepo_watcher(tmp_path, bus, subs)

        await watcher._on_change({(Change.modified, str(tmp_path / "tools" / "run.py"))})
        await watcher._flush()

        assert len(bus.published) == 1
        ev = bus.published[0][1]
        assert ev.path == "tools/run.py"
        assert ev.project_name == "mono"
        assert ev.project_root == str(tmp_path.resolve())

    async def test_colliding_sub_relative_paths_both_published(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        subs = [
            DetectedProject(name="a", path="packages/a", root=tmp_path / "packages" / "a", marker="pyproject.toml"),
            DetectedProject(name="b", path="packages/b", root=tmp_path / "packages" / "b", marker="pyproject.toml"),
        ]
        watcher = _make_monorepo_watcher(tmp_path, bus, subs)

        await watcher._on_change(
            {
                (Change.modified, str(tmp_path / "packages" / "a" / "src" / "main.py")),
                (Change.modified, str(tmp_path / "packages" / "b" / "src" / "main.py")),
            }
        )
        await watcher._flush()

        assert len(bus.published) == 2
        events = [ev for _, ev in bus.published]
        assert {ev.path for ev in events} == {"src/main.py"}
        assert {ev.project_name for ev in events} == {"mono/a", "mono/b"}


class TestDirectoryRenameExpansion:
    """A directory rename/delete has no extension of its own, so the
    include spec always rejects the bare directory path — without
    expanding it against known/on-disk files, every entity it contained
    is silently orphaned in the graph.
    """

    async def test_directory_delete_expands_to_known_files(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        settings = WatcherSettings(debounce_s=0.05, max_wait_s=5.0)
        watcher = FileWatcher(tmp_path, bus, ExtensionStubScope(), settings)  # ty: ignore[invalid-argument-type]
        watcher._known_files = {"pkg/mod_a.py", "pkg/mod_b.py", "other.py"}

        await watcher._on_change({(Change.deleted, str(tmp_path / "pkg"))})
        await watcher._flush()

        assert {ev.path for _, ev in bus.published} == {"pkg/mod_a.py", "pkg/mod_b.py"}
        assert all(ev.change_type == "deleted" for _, ev in bus.published)
        assert watcher._known_files == {"other.py"}

    async def test_directory_delete_without_known_children_is_ignored(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        settings = WatcherSettings(debounce_s=0.05, max_wait_s=5.0)
        watcher = FileWatcher(tmp_path, bus, ExtensionStubScope(), settings)  # ty: ignore[invalid-argument-type]

        await watcher._on_change({(Change.deleted, str(tmp_path / "empty_dir"))})
        assert watcher._pending == {}

    async def test_directory_modified_does_not_expand_to_contained_files(self, tmp_path: Path) -> None:
        """A directory reports `modified` whenever an entry is created or removed inside
        it. Expanding that walks the whole subtree and republishes every file under it,
        which on the repo root is the entire project — the runaway that produced
        20,331,409 events, outran the AST stage 5:1 and trimmed unprocessed work off the
        capped stream. inotify already reports the files that actually changed.
        """
        bus = RecordingBus()
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "mod_a.py").write_text("a = 1\n")
        (pkg / "mod_b.py").write_text("b = 1\n")

        settings = WatcherSettings(debounce_s=0.05, max_wait_s=5.0)
        watcher = FileWatcher(tmp_path, bus, ExtensionStubScope(), settings)  # ty: ignore[invalid-argument-type]

        await watcher._on_change({(Change.modified, str(pkg))})

        assert watcher._pending == {}
        assert bus.published == []

    async def test_directory_add_expands_to_contained_files(self, tmp_path: Path) -> None:
        bus = RecordingBus()
        new_dir = tmp_path / "pkg"
        new_dir.mkdir()
        (new_dir / "mod_a.py").write_text("a = 1\n")
        (new_dir / "mod_b.py").write_text("b = 1\n")
        (new_dir / "readme.txt").write_text("not code\n")

        settings = WatcherSettings(debounce_s=0.05, max_wait_s=5.0)
        watcher = FileWatcher(tmp_path, bus, ExtensionStubScope(), settings)  # ty: ignore[invalid-argument-type]

        await watcher._on_change({(Change.added, str(new_dir))})
        await watcher._flush()

        assert {ev.path for _, ev in bus.published} == {"pkg/mod_a.py", "pkg/mod_b.py"}
        assert all(ev.change_type == "created" for _, ev in bus.published)
        assert watcher._known_files == {"pkg/mod_a.py", "pkg/mod_b.py"}

    async def test_directory_add_scan_does_not_block_event_loop(self, tmp_path: Path, monkeypatch) -> None:
        """The os.walk expansion must run off the event loop (asyncio.to_thread), like
        FileScope.scan in daemon.py -- otherwise a large directory add stalls the
        watcher's timers and event delivery for the duration of the walk."""
        import time

        import code_atlas.indexing.watcher as watcher_module

        new_dir = tmp_path / "big"
        new_dir.mkdir()
        (new_dir / "a.py").write_text("a = 1\n")

        real_walk = os.walk

        def slow_walk(path):
            time.sleep(0.3)  # simulate a large/slow directory scan
            yield from real_walk(path)

        monkeypatch.setattr(watcher_module.os, "walk", slow_walk)

        bus = RecordingBus()
        settings = WatcherSettings(debounce_s=0.05, max_wait_s=5.0)
        watcher = FileWatcher(tmp_path, bus, ExtensionStubScope(), settings)  # ty: ignore[invalid-argument-type]

        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        ticker_task = asyncio.create_task(ticker())
        try:
            await watcher._expand_directory_add(new_dir)
        finally:
            ticker_task.cancel()

        # If the walk ran directly on the event loop thread, the ticker would be
        # starved for the whole 0.3s sleep and accumulate close to 0 ticks.
        assert ticks >= 10, f"event loop appears blocked during os.walk (only {ticks} ticks)"

    async def test_normal_file_delete_still_untracks_known_files(self, tmp_path: Path) -> None:
        """Regression guard: ordinary per-file changes keep updating _known_files."""
        bus = RecordingBus()
        settings = WatcherSettings(debounce_s=0.05, max_wait_s=5.0)
        watcher = FileWatcher(tmp_path, bus, ExtensionStubScope(), settings)  # ty: ignore[invalid-argument-type]
        watcher._known_files = {"solo.py"}

        await watcher._on_change({(Change.deleted, str(tmp_path / "solo.py"))})
        await watcher._flush()

        assert {ev.path for _, ev in bus.published} == {"solo.py"}
        assert watcher._known_files == set()


class TestExcludedDirectoryAdd:
    """A directory the scope excludes must never be walked. ``uv sync`` into an excluded
    ``.venv`` creates thousands of directories, each reporting its own ``added``; walking
    each one re-walked the same ~200k files per watcher and pinned three processes at 99%
    CPU for days. These assert on what was *walked*, not what was published: the per-file
    filter already dropped those files, so the published set was right all along.
    """

    @staticmethod
    def _walk_recorder(monkeypatch) -> list[str]:
        import code_atlas.indexing.watcher as watcher_module

        visited: list[str] = []
        real_walk = os.walk

        def recording_walk(path):
            for entry in real_walk(path):
                visited.append(Path(entry[0]).as_posix())
                yield entry

        monkeypatch.setattr(watcher_module.os, "walk", recording_walk)
        return visited

    @staticmethod
    def _real_scope_watcher(root: Path, bus: RecordingBus) -> FileWatcher:
        scope = FileScope(root, AtlasSettings(project_root=root))
        settings = WatcherSettings(debounce_s=0.05, max_wait_s=5.0)
        return FileWatcher(root, bus, scope, settings)  # ty: ignore[invalid-argument-type]

    async def test_added_dir_under_excluded_parent_is_not_walked(self, tmp_path: Path, monkeypatch) -> None:
        pkg = tmp_path / ".venv" / "lib" / "site-packages" / "pkg"
        pkg.mkdir(parents=True)
        (pkg / "mod.py").write_text("a = 1\n")
        visited = self._walk_recorder(monkeypatch)
        bus = RecordingBus()
        watcher = self._real_scope_watcher(tmp_path, bus)

        await watcher._on_change({(Change.added, str(tmp_path / ".venv")), (Change.added, str(pkg))})

        assert visited == []
        assert watcher._pending == {}

    async def test_walk_prunes_excluded_child_of_included_dir(self, tmp_path: Path, monkeypatch) -> None:
        app = tmp_path / "app"
        (app / "node_modules" / "dep").mkdir(parents=True)
        (app / "node_modules" / "dep" / "index.js").write_text("x = 1\n")
        (app / "main.py").write_text("a = 1\n")
        visited = self._walk_recorder(monkeypatch)
        bus = RecordingBus()
        watcher = self._real_scope_watcher(tmp_path, bus)

        await watcher._on_change({(Change.added, str(app))})
        await watcher._flush()

        assert visited == [app.as_posix()]
        assert {ev.path for _, ev in bus.published} == {"app/main.py"}


class TestUnwatchablePath:
    """One path the watch cannot walk must cost its own subtree, never every root.

    Under polling -- which watchfiles turns on by itself under WSL -- notify walks every
    watched tree on each poll, and a symlink that loops makes the walk report an error that
    watchfiles raises as fatal. Retrying the same paths failed identically three times and
    left the session watching nothing at all.
    """

    class _WatchAll(StubScope):
        def is_watch_root(self, name: str) -> bool:
            return True

    @staticmethod
    def _loop_error(path: Path) -> BaseException:
        """What awatch raises on Linux polling for a self-referencing symlink (captured verbatim)."""
        from watchfiles._rust_notify import WatchfilesRustInternalError

        message = (
            f"error in underlying watcher: IO error for operation on {path}: "
            f'Too many levels of symbolic links (os error 40) about ["{path}"]'
        )
        return ExceptionGroup("unhandled errors in a TaskGroup", [WatchfilesRustInternalError(message)])

    def _fake_awatch(self, monkeypatch, bad: set[Path], *, after_arming: bool = False) -> list[tuple[Path, ...]]:
        """An awatch whose walk fails on any watched path that is, or leads to, a path in *bad*.

        A directory *leading to* one fails even watched alone, as the polling walk does:
        listing it visits the bad entry.
        """
        import code_atlas.indexing.watcher as watcher_module

        armed: list[tuple[Path, ...]] = []

        async def fake_awatch(*paths: Path, stop_event: asyncio.Event, recursive: bool = True, **_kw):
            if not recursive:  # the root's own non-recursive watch: not under test
                await stop_event.wait()
                return
            hit = next((b for b in sorted(bad) for p in paths if b == p or b.is_relative_to(p)), None)
            if hit is not None and not after_arming:
                raise self._loop_error(hit)
            armed.append(paths)
            yield set()
            if hit is not None:
                raise self._loop_error(hit)
            await stop_event.wait()

        monkeypatch.setattr(watcher_module, "awatch", fake_awatch)
        return armed

    def _tree(self, tmp_path: Path) -> Path:
        for d in ("src/pkg", "training/experiments/x/cache/rung", "training/experiments/y", "docs"):
            (tmp_path / d).mkdir(parents=True)
        (tmp_path / "training" / "train.py").write_text("x = 1\n")
        (tmp_path / "training" / "experiments" / "x" / "run.py").write_text("x = 1\n")
        return tmp_path / "training" / "experiments" / "x" / "cache"

    def _watcher(self, tmp_path: Path) -> FileWatcher:
        settings = WatcherSettings(debounce_s=0.05, max_wait_s=0.5)
        return FileWatcher(tmp_path, RecordingBus(), self._WatchAll(), settings)  # ty: ignore[invalid-argument-type]

    def _expected(self, tmp_path: Path) -> set[Path]:
        """Everything but the bad path and the directories leading to it -- whose files are watched one by one."""
        root = tmp_path.resolve()
        training = root / "training"
        return {
            root / "docs",
            root / "src",
            training / "train.py",
            training / "experiments" / "y",
            training / "experiments" / "x" / "run.py",
        }

    async def test_a_looping_path_costs_only_its_own_subtree(self, tmp_path: Path, monkeypatch) -> None:
        bad = self._tree(tmp_path).resolve()
        armed = self._fake_awatch(monkeypatch, {bad})
        watcher = self._watcher(tmp_path)
        try:
            await watcher._rearm_tree()
            assert watcher._tree_task is not None, "nothing is watched: one bad path took every root down"
            assert set(armed[-1]) == self._expected(tmp_path)
            assert watcher._unwatchable == {bad}
        finally:
            watcher.stop()
            await watcher._stop_tree()

    async def test_a_path_that_turns_bad_after_arming_is_routed_around(self, tmp_path: Path, monkeypatch) -> None:
        """A training job creating the loop later killed the watcher for good: a watch that
        dies after arming stops the watcher, and the supervisor does not restart a stopped one."""
        bad = self._tree(tmp_path).resolve()
        armed = self._fake_awatch(monkeypatch, {bad}, after_arming=True)
        watcher = self._watcher(tmp_path)
        try:
            await watcher._rearm_tree()
            for _ in range(100):
                if watcher._unwatchable and watcher._tree_task is not None and not watcher._tree_task.done():
                    break
                await asyncio.sleep(0.02)
            if watcher._rerouting is not None:
                await watcher._rerouting
            assert not watcher.stopped
            assert set(armed[-1]) == self._expected(tmp_path)
            assert watcher._tree_failure is None
        finally:
            watcher.stop()
            await watcher._stop_tree()

    async def test_a_reroute_that_cannot_rearm_stops_the_watcher(self, tmp_path: Path, monkeypatch) -> None:
        """The watch being replaced is already dead, so a reroute that cannot arm must fail
        loudly: "keeping" it left a watcher that looked alive and watched no subtree."""
        import code_atlas.indexing.watcher as watcher_module

        bad = self._tree(tmp_path).resolve()
        calls = 0

        async def fake_awatch(*paths: Path, stop_event: asyncio.Event, recursive: bool = True, **_kw):
            nonlocal calls
            if not recursive:
                await stop_event.wait()
                return
            calls += 1
            if calls > 1:
                raise OSError(24, "Too many open files")  # unrelated to any path: no reroute
            yield set()
            raise self._loop_error(bad)

        monkeypatch.setattr(watcher_module, "awatch", fake_awatch)
        watcher = self._watcher(tmp_path)
        try:
            await watcher._rearm_tree()
            for _ in range(100):
                if watcher._rerouting is not None:
                    break
                await asyncio.sleep(0.02)
            assert watcher._rerouting is not None
            await watcher._rerouting
            assert watcher.stopped, "a dead watch was kept: the watcher looks alive and watches nothing"
            assert isinstance(watcher._tree_failure, OSError)
        finally:
            watcher.stop()
            await watcher._stop_tree()

    async def test_a_real_symlink_loop_under_polling(self, tmp_path: Path, monkeypatch) -> None:
        """The real thing, where the platform can make a symlink: notify's polling walk, a
        self-referencing link, and the watch still covering its siblings."""
        import pytest

        bad = self._tree(tmp_path)
        (bad / "rung").rmdir()
        bad.rmdir()
        try:
            bad.symlink_to(bad, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create a symlink here: {exc}")
        monkeypatch.setenv("WATCHFILES_FORCE_POLLING", "1")
        watcher = self._watcher(tmp_path)
        try:
            await watcher._rearm_tree()
            assert watcher._tree_task is not None
            assert watcher._unwatchable == {tmp_path.resolve() / "training" / "experiments" / "x" / "cache"}
            assert any(p.name == "y" for p in watcher._tree_paths(watcher._tree_dirs)), "siblings lost their watch"
        finally:
            watcher.stop()
            await watcher._stop_tree()
