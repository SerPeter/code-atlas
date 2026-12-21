"""Unit tests for DaemonManager supervision, startup catch-up, and shutdown ordering."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

import pytest
import typer

from code_atlas.indexing import daemon as daemon_module
from code_atlas.indexing.daemon import DaemonManager
from code_atlas.indexing.orchestrator import WorktreeBudgetError
from code_atlas.search.ratelimit import unpaced
from code_atlas.settings import AtlasSettings, ExtraVaultSettings, GraphBackendSettings, MemgraphSettings

if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeConsumer:
    """TierConsumer stand-in: crashes *crashes* times, then runs until stop()."""

    def __init__(self, name: str = "fake-0", crashes: int = 0) -> None:
        self.consumer_name = name
        self.runs = 0
        self._crashes = crashes
        self._stop = False
        self.running = asyncio.Event()

    @property
    def stopped(self) -> bool:
        return self._stop

    def stop(self) -> None:
        self._stop = True

    async def run(self) -> None:
        self.runs += 1
        if self.runs <= self._crashes:
            raise RuntimeError(f"boom {self.runs}")
        self.running.set()
        while not self._stop:
            await asyncio.sleep(0.01)


class FakeWatcher:
    """FileWatcher stand-in: crashes *crashes* times, drains only on clean exit."""

    def __init__(self, crashes: int = 0) -> None:
        self.runs = 0
        self._crashes = crashes
        self._stop_event = asyncio.Event()
        self.running = asyncio.Event()
        self.drained = False

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def stop(self) -> None:
        self._stop_event.set()

    async def run(self) -> None:
        self.runs += 1
        if self.runs <= self._crashes:
            raise RuntimeError("watch boom")
        self.running.set()
        await self._stop_event.wait()
        # Shutdown drain — only reached when stop() lets run() finish
        await asyncio.sleep(0)
        self.drained = True


class FakeBus:
    """EventBus stand-in that always pings OK, with an in-memory indexer lease."""

    def __init__(self, settings: object, *, project_name: str = "") -> None:
        self.project_name = project_name
        self.group_info: dict[str, dict[str, int | None]] = {}
        self._lease_holder: str | None = None

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def stream_group_info_multi(self, queries: list[tuple[Any, str]]) -> list[dict[str, int | None]]:
        return [self.group_info.get(group, {"pending": 0, "lag": 0}) for _topic, group in queries]

    async def acquire_indexer_lease(self, owner: str, ttl_ms: int) -> bool:
        if self._lease_holder is not None:
            return False
        self._lease_holder = owner
        return True

    async def renew_indexer_lease(self, owner: str, ttl_ms: int) -> bool:
        return self._lease_holder == owner

    async def release_indexer_lease(self, owner: str) -> bool:
        if self._lease_holder != owner:
            return False
        self._lease_holder = None
        return True

    async def read_indexer_lease(self) -> str | None:
        return self._lease_holder

    yield_requester: str | None = None

    async def request_indexer_yield(self, requester: str, ttl_ms: int) -> None:
        self.yield_requester = requester

    async def clear_indexer_yield(self, requester: str) -> bool:
        if self.yield_requester != requester:
            return False
        self.yield_requester = None
        return True

    async def read_indexer_yield(self) -> str | None:
        return self.yield_requester


# ---------------------------------------------------------------------------
# Supervision
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fast_restart_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the supervised-restart pause so the crash tests do not sit through it.

    All three supervised loops wait `_RESTART_BACKOFF_S` (1s) before restarting a crashed
    watcher or consumer, and each of the three crash-restart tests paid it in full --
    measured at 1.03s, 1.02s and 1.01s. What they assert is that a crash is counted and
    the loop comes back, never how long it pauses first, so a smaller pause cannot make
    them vacuous. Autouse at module scope because every restart path in this file wants it.
    """
    monkeypatch.setattr("code_atlas.indexing.daemon._RESTART_BACKOFF_S", 0.01)


class TestConsumerSupervision:
    """Consumer tasks are supervised: crash → recorded + backoff restart."""

    async def test_consumer_restarts_after_crash(self) -> None:
        manager = DaemonManager()
        consumer = FakeConsumer(crashes=1)

        task = asyncio.create_task(manager._run_consumer(consumer))  # ty: ignore[invalid-argument-type]
        # First run crashes; supervision restarts after ~1s backoff
        await asyncio.wait_for(consumer.running.wait(), timeout=5.0)

        assert consumer.runs == 2
        status = manager.status()
        assert status["crash_counts"] == {"fake-0": 1}
        assert "boom 1" in status["last_crash"]["fake-0"]

        consumer.stop()
        await asyncio.wait_for(task, timeout=5.0)

    async def test_consumer_clean_exit_not_recorded_as_crash(self) -> None:
        manager = DaemonManager()
        consumer = FakeConsumer()

        task = asyncio.create_task(manager._run_consumer(consumer))  # ty: ignore[invalid-argument-type]
        await asyncio.wait_for(consumer.running.wait(), timeout=2.0)
        consumer.stop()
        await asyncio.wait_for(task, timeout=2.0)

        assert consumer.runs == 1
        assert manager.status()["crash_counts"] == {}


class TestWatcherSupervision:
    """The watcher task is supervised with the same restart loop."""

    async def test_watcher_restarts_after_crash(self) -> None:
        manager = DaemonManager()
        watcher = FakeWatcher(crashes=1)
        manager._watcher = watcher  # ty: ignore[invalid-assignment]

        task = asyncio.create_task(manager._run_watcher())
        await asyncio.wait_for(watcher.running.wait(), timeout=5.0)

        assert watcher.runs == 2
        status = manager.status()
        assert status["crash_counts"] == {"watcher": 1}
        assert "watch boom" in status["last_crash"]["watcher"]

        watcher.stop()
        await asyncio.wait_for(task, timeout=2.0)
        assert watcher.drained


class TestStatus:
    """DaemonManager.status() exposes task liveness and crash state."""

    async def test_status_counts_running_tasks(self) -> None:
        manager = DaemonManager()
        consumer = FakeConsumer()
        task = asyncio.create_task(manager._run_consumer(consumer))  # ty: ignore[invalid-argument-type]
        manager._tasks.append(task)
        await asyncio.wait_for(consumer.running.wait(), timeout=2.0)

        status = manager.status()
        assert status["tasks_running"] == 1
        assert status["tasks_total"] == 1

        consumer.stop()
        await asyncio.wait_for(task, timeout=2.0)
        assert manager.status()["tasks_running"] == 0


class TestPendingEventCounts:
    """pending_event_counts() surfaces backlog size, or None when not running."""

    async def test_returns_none_when_bus_not_set(self) -> None:
        manager = DaemonManager()
        assert await manager.pending_event_counts() is None

    async def test_returns_counts_from_bus(self) -> None:
        manager = DaemonManager()
        bus = FakeBus(object())
        bus.group_info = {"ast": {"pending": 2, "lag": 3}, "embed": {"pending": 1, "lag": 0}}
        manager._bus = bus  # ty: ignore[invalid-assignment]
        manager._embed = object()  # ty: ignore[invalid-assignment]  # non-None signals embed consumer active

        counts = await manager.pending_event_counts()
        assert counts == {"file-changed": 5, "embed-dirty": 1}

    async def test_unknown_lag_falls_back_to_pending_only(self) -> None:
        manager = DaemonManager()
        bus = FakeBus(object())
        bus.group_info = {"ast": {"pending": 4, "lag": None}}
        manager._bus = bus  # ty: ignore[invalid-assignment]

        counts = await manager.pending_event_counts()
        assert counts == {"file-changed": 4}


# ---------------------------------------------------------------------------
# Shutdown ordering
# ---------------------------------------------------------------------------


class TestStopOrdering:
    """stop() lets tasks observe stop flags (watcher drain) before cancelling."""

    async def test_stop_lets_watcher_drain_pending(self) -> None:
        manager = DaemonManager()
        watcher = FakeWatcher()
        manager._watcher = watcher  # ty: ignore[invalid-assignment]
        manager._tasks.append(asyncio.get_running_loop().create_task(manager._run_watcher()))
        await asyncio.wait_for(watcher.running.wait(), timeout=2.0)

        await manager.stop()

        assert watcher.drained


# ---------------------------------------------------------------------------
# Startup catch-up
# ---------------------------------------------------------------------------


def _make_settings(tmp_path: Path) -> AtlasSettings:
    settings = AtlasSettings(project_root=tmp_path)
    settings.embeddings.enabled = False
    return settings


class TestStartupCatchup:
    """start(catchup=True) runs one delta index pass before consumers start."""

    @pytest.fixture
    def patched_daemon(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        """Patch DaemonManager collaborators; record call order in ``order``."""
        state: dict[str, Any] = {"order": [], "monorepo": False, "fail_catchup": False}

        class OrderedConsumer(FakeConsumer):
            async def run(self) -> None:
                state["order"].append("consumer-run")
                await super().run()

        async def fake_index_project(settings: object, graph: object, bus: object, **kwargs: Any) -> None:
            state["drain_timeout_s"] = kwargs.get("drain_timeout_s")
            if state["fail_catchup"]:
                raise RuntimeError("catch-up exploded")
            state["order"].append("catchup-project")

        async def fake_index_monorepo(settings: object, graph: object, bus: object, **kwargs: Any) -> None:
            state["drain_timeout_s"] = kwargs.get("drain_timeout_s")
            state["order"].append("catchup-monorepo")

        monkeypatch.setattr("code_atlas.backends.EventBus", FakeBus)
        monkeypatch.setattr(
            daemon_module, "ASTConsumer", lambda bus, graph, settings, **kw: OrderedConsumer(name="ast-0")
        )
        monkeypatch.setattr(daemon_module, "index_project", fake_index_project)
        monkeypatch.setattr(daemon_module, "index_monorepo", fake_index_monorepo)
        monkeypatch.setattr(
            daemon_module, "detect_sub_projects", lambda root, mono: ["sub"] if state["monorepo"] else []
        )
        return state

    async def test_catchup_runs_before_consumers(self, tmp_path: Path, patched_daemon: dict[str, Any]) -> None:
        manager = DaemonManager()
        started = await manager.start(
            _make_settings(tmp_path),
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(_make_settings(tmp_path)),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            limiter=unpaced(),
        )
        assert started is True
        await asyncio.sleep(0.05)

        order = patched_daemon["order"]
        assert order[0] == "catchup-project"
        assert "consumer-run" in order

        await manager.stop()

    async def test_catchup_threads_configured_drain_timeout(
        self, tmp_path: Path, patched_daemon: dict[str, Any]
    ) -> None:
        """settings.index.drain_timeout_s must reach index_project/index_monorepo, not the
        hardcoded 600s default -- a workload too large to drain in the default window can
        never advance its git_hash checkpoint, so every retry republishes everything."""
        settings = _make_settings(tmp_path)
        settings.index.drain_timeout_s = 3600.0

        manager = DaemonManager()
        started = await manager.start(
            settings,
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(settings),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            limiter=unpaced(),
        )
        assert started is True
        await asyncio.sleep(0.05)

        assert patched_daemon["drain_timeout_s"] == 3600.0

        await manager.stop()

    async def test_catchup_false_skips_index(self, tmp_path: Path, patched_daemon: dict[str, Any]) -> None:
        manager = DaemonManager()
        started = await manager.start(
            _make_settings(tmp_path),
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(_make_settings(tmp_path)),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            catchup=False,
            limiter=unpaced(),
        )
        assert started is True
        await asyncio.sleep(0.05)

        assert patched_daemon["order"] == ["consumer-run"]

        await manager.stop()

    async def test_catchup_routes_monorepo(self, tmp_path: Path, patched_daemon: dict[str, Any]) -> None:
        patched_daemon["monorepo"] = True
        manager = DaemonManager()
        started = await manager.start(
            _make_settings(tmp_path),
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(_make_settings(tmp_path)),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            limiter=unpaced(),
        )
        assert started is True

        assert patched_daemon["order"][0] == "catchup-monorepo"

        await manager.stop()

    async def test_catchup_failure_is_non_fatal(self, tmp_path: Path, patched_daemon: dict[str, Any]) -> None:
        patched_daemon["fail_catchup"] = True
        manager = DaemonManager()
        started = await manager.start(
            _make_settings(tmp_path),
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(_make_settings(tmp_path)),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            limiter=unpaced(),
        )
        assert started is True
        await asyncio.sleep(0.05)

        # Consumers still started despite the catch-up failure
        assert "consumer-run" in patched_daemon["order"]

        await manager.stop()

    async def test_the_holder_repeats_the_gc_and_survives_a_failed_one(
        self, tmp_path: Path, patched_daemon: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A session lives for days: GC at activation alone left abandoned worktrees in the graph
        for as long as the main checkout's session stayed open."""
        monkeypatch.setattr(daemon_module, "_GC_INTERVAL_S", 0.01)
        runs: list[float] = []

        async def gc(graph: object, open_bus: object, *, idle_days: float) -> list[str]:
            runs.append(idle_days)
            if len(runs) == 2:
                raise RuntimeError("graph went away")
            return []

        monkeypatch.setattr(daemon_module, "gc_worktree_projects", gc)
        manager = DaemonManager()
        await manager.start(
            _make_settings(tmp_path),
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(_make_settings(tmp_path)),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            limiter=unpaced(),
        )
        for _ in range(200):
            if len(runs) >= 4:
                break
            await asyncio.sleep(0.01)

        assert len(runs) >= 4, "the GC ran at activation and kept running after a failure"
        assert runs[0] == 7.0, "[worktrees] idle_days defaults to a week"
        collector = manager._collector
        assert collector is not None
        assert not collector.done()

        await manager.stop()
        assert manager._collector is None
        assert collector.cancelled()

    async def test_a_refused_worktree_starts_nothing(
        self, tmp_path: Path, patched_daemon: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unlike a failed catch-up: live consumers would build the refused project file by file."""

        async def refuse(settings: object, graph: object) -> None:
            raise WorktreeBudgetError("Not indexing 'wt@b': at the cap\n  atlas project rm old@o")

        monkeypatch.setattr(daemon_module, "check_worktree_budget", refuse)
        manager = DaemonManager()
        ready = asyncio.Event()
        await manager.start(
            _make_settings(tmp_path),
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(_make_settings(tmp_path)),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            limiter=unpaced(),
            first_index_ready=ready,
        )
        await asyncio.wait_for(ready.wait(), 1)
        await asyncio.sleep(0.05)

        assert patched_daemon["order"] == [], "no catch-up and no consumers"
        assert manager.disabled_reason == "Not indexing 'wt@b': at the cap"

        await manager.stop()

    async def test_catchup_runs_under_the_session_lease(self, tmp_path: Path, patched_daemon: dict[str, Any]) -> None:
        """The winner keeps the lease after catch-up -- it indexes for its whole life -- and
        releases it on stop() so a standby session takes over at once, not a TTL later."""
        manager = DaemonManager()
        bus = FakeBus(_make_settings(tmp_path))
        started = await manager.start(
            _make_settings(tmp_path),
            object(),  # ty: ignore[invalid-argument-type]
            bus,  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            limiter=unpaced(),
        )
        assert started is True
        await asyncio.sleep(0.05)

        assert "catchup-project" in patched_daemon["order"]
        assert bus._lease_holder is not None
        assert manager.standby is False

        await manager.stop()
        assert bus._lease_holder is None


async def _until(predicate: Any, timeout: float = 5.0) -> None:
    """Poll *predicate* until true; fail loudly rather than sit out the suite timeout."""
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


class TestLeaseElection:
    """One process per checkout indexes it: whoever holds the indexer lease.

    Every MCP session starts with indexing on, so without this each one ran its own
    watcher and startup scan over the same tree -- three of them sat at 99% CPU for days.
    """

    @pytest.fixture
    def state(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        state: dict[str, Any] = {"order": [], "consumers": [], "fail_build": False}

        def make_consumer(bus: object, graph: object, settings: object, **kw: Any) -> FakeConsumer:
            if state["fail_build"]:
                raise RuntimeError("cannot build consumer")
            consumer = FakeConsumer(name="ast-0")
            state["consumers"].append(consumer)
            return consumer

        async def fake_index_project(*_args: object, **_kwargs: object) -> None:
            state["order"].append("catchup")

        monkeypatch.setattr(daemon_module, "ASTConsumer", make_consumer)
        monkeypatch.setattr(daemon_module, "index_project", fake_index_project)
        monkeypatch.setattr(daemon_module, "detect_sub_projects", lambda root, mono: [])
        monkeypatch.setattr(daemon_module, "_STANDBY_POLL_S", 0.01)
        monkeypatch.setattr(daemon_module, "_HOLDER_TICK_S", 0.01)
        return state

    @staticmethod
    async def _start(tmp_path: Path, bus: FakeBus, **kw: Any) -> DaemonManager:
        manager = DaemonManager()
        started = await asyncio.wait_for(
            manager.start(
                _make_settings(tmp_path),
                object(),  # ty: ignore[invalid-argument-type]
                bus,  # ty: ignore[invalid-argument-type]
                include_watcher=False,
                limiter=unpaced(),
                **kw,
            ),
            timeout=5.0,
        )
        assert started is True
        return manager

    async def test_a_held_lease_means_standby_and_nothing_runs(self, tmp_path: Path, state: dict[str, Any]) -> None:
        bus = FakeBus(object())
        bus._lease_holder = "peer-host:999:deadbeef"
        ready = asyncio.Event()

        manager = await self._start(tmp_path, bus, first_index_ready=ready)
        await asyncio.sleep(0.05)

        assert manager.standby is True
        assert state["order"] == []
        assert state["consumers"] == []
        assert ready.is_set(), "tool calls must not wait for an index this process will not run"
        assert "peer-host:999:deadbeef" in manager.status()["disabled_reason"]
        await manager.stop()
        assert bus._lease_holder == "peer-host:999:deadbeef", "a standby must never release someone else's lease"

    async def test_standby_takes_over_when_the_holder_goes(self, tmp_path: Path, state: dict[str, Any]) -> None:
        bus = FakeBus(object())
        bus._lease_holder = "peer-host:999:deadbeef"
        manager = await self._start(tmp_path, bus)

        bus._lease_holder = None  # the holder exited, or its TTL ran out
        await _until(lambda: state["consumers"] and state["consumers"][0].running.is_set())

        assert manager.standby is False
        assert state["order"] == ["catchup"], "a takeover catches up on what nobody indexed meanwhile"
        assert bus._lease_holder == manager._owner
        await manager.stop()

    async def test_holder_yields_to_a_one_shot_index(self, tmp_path: Path, state: dict[str, Any]) -> None:
        bus = FakeBus(object())
        manager = await self._start(tmp_path, bus)
        await _until(lambda: state["consumers"] and state["consumers"][0].running.is_set())

        bus.yield_requester = "cli-host:1:cafe"
        await _until(lambda: manager.standby and bus._lease_holder is None)

        assert state["consumers"][0].stopped, "the stack stops before the lease is let go"
        await asyncio.sleep(0.05)
        assert bus._lease_holder is None, "nobody may retake the lease while the yield request stands"

        bus.yield_requester = None  # the one-shot index finished and withdrew it
        await _until(lambda: not manager.standby and len(state["consumers"]) == 2)
        await manager.stop()

    async def test_holder_steps_down_when_the_lease_passes_to_another(
        self, tmp_path: Path, state: dict[str, Any]
    ) -> None:
        bus = FakeBus(object())
        manager = await self._start(tmp_path, bus)
        await _until(lambda: state["consumers"] and state["consumers"][0].running.is_set())

        bus._lease_holder = "forcer:2:beef"  # `atlas index --force`, or a stall past the TTL
        await _until(lambda: manager.standby)

        assert state["consumers"][0].stopped
        assert bus._lease_holder == "forcer:2:beef", "stepping down must not free the new holder's lease"
        await manager.stop()

    async def test_a_vanished_lease_is_reacquired_not_abandoned(self, tmp_path: Path, state: dict[str, Any]) -> None:
        bus = FakeBus(object())
        manager = await self._start(tmp_path, bus)
        owner = manager._owner

        bus._lease_holder = None  # a queue backend restart lost the key
        await _until(lambda: bus._lease_holder == owner)

        assert manager.standby is False
        assert not state["consumers"][0].stopped
        await manager.stop()

    async def test_a_failed_takeover_releases_the_lease(self, tmp_path: Path, state: dict[str, Any]) -> None:
        bus = FakeBus(object())
        bus._lease_holder = "peer-host:999:deadbeef"
        manager = await self._start(tmp_path, bus)

        state["fail_build"] = True
        bus._lease_holder = None
        await _until(lambda: manager._activation is not None)
        await _until(lambda: manager.standby)

        # Held by a process indexing nothing, the lease would starve every other session.
        assert bus._lease_holder in (None, manager._owner)
        state["fail_build"] = False
        await _until(lambda: state["consumers"] and state["consumers"][0].running.is_set())
        await manager.stop()

    async def test_a_lease_the_caller_holds_is_neither_elected_nor_released(
        self, tmp_path: Path, state: dict[str, Any]
    ) -> None:
        """`atlas index --watch` takes the lease itself and renews it for the session."""
        bus = FakeBus(object())
        bus._lease_holder = "watch-host:3:f00d"
        manager = await self._start(tmp_path, bus, lease_owner="watch-host:3:f00d", catchup=False)
        await _until(lambda: state["consumers"] and state["consumers"][0].running.is_set())

        assert manager.standby is False
        bus.yield_requester = "cli-host:1:cafe"
        await asyncio.sleep(0.05)
        assert not state["consumers"][0].stopped

        await manager.stop()
        assert bus._lease_holder == "watch-host:3:f00d"


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


class TestWatcherScopeScan:
    """The watcher's FileScope must be scan()ned before it starts filtering.

    FileScope only discovers nested .gitignore files as a side effect of
    scan() (they're recorded while walking). Building it and handing it
    straight to the watcher without scanning means nested-.gitignore'd
    files are never excluded from live watching, even though a full/delta
    ``atlas index`` run (which does call scan()) excludes them correctly.
    """

    async def test_scope_scanned_and_known_files_passed_to_watcher(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state: dict[str, Any] = {"scanned": False}

        class FakeScope:
            def __init__(self, root: object, settings: object) -> None:
                pass

            def scan(self) -> list[str]:
                state["scanned"] = True
                return ["a.py", "b.py"]

            def is_included(self, rel_path: str) -> bool:
                return True

        captured: dict[str, Any] = {}

        class FakeWatcher:
            def __init__(
                self,
                root: object,
                bus: object,
                scope: object,
                settings: object,
                *,
                sub_projects: object = None,
                root_name: str = "",
                known_files: list[str] | None = None,
            ) -> None:
                captured["known_files"] = known_files
                self._stop = False

            @property
            def stopped(self) -> bool:
                return self._stop

            def stop(self) -> None:
                self._stop = True

            async def run(self) -> None:
                return  # clean exit — no crash, nothing to supervise

        monkeypatch.setattr("code_atlas.backends.EventBus", FakeBus)
        monkeypatch.setattr(daemon_module, "FileScope", FakeScope)
        monkeypatch.setattr(daemon_module, "FileWatcher", FakeWatcher)
        monkeypatch.setattr(daemon_module, "detect_sub_projects", lambda root, mono: [])
        monkeypatch.setattr(daemon_module, "ASTConsumer", lambda bus, graph, settings, **kw: FakeConsumer(name="ast-0"))

        manager = DaemonManager()
        started = await manager.start(
            _make_settings(tmp_path),
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(_make_settings(tmp_path)),  # ty: ignore[invalid-argument-type]
            include_watcher=True,
            catchup=False,
            limiter=unpaced(),
        )
        assert started is True
        await asyncio.sleep(0.05)

        assert state["scanned"] is True
        assert captured["known_files"] == ["a.py", "b.py"]

        await manager.stop()


class TestVaultCatchupAndWatching:
    """Extra vaults (global vault, harness memory dir) get a one-time catch-up
    scan plus their own live FileWatcher instance (multi-root watching, Phase 5)."""

    async def test_catchup_vault_swallows_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        manager = DaemonManager()
        manager._bus = FakeBus(object())  # ty: ignore[invalid-assignment]

        async def boom(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("boom")

        monkeypatch.setattr(daemon_module, "publish_project_changes", boom)

        # Must not raise — a failed vault catch-up shouldn't take down startup.
        await manager._catchup_vault("test-vault", tmp_path, [], _make_settings(tmp_path), object())  # ty: ignore[invalid-argument-type]

    async def test_vault_watcher_restarts_after_crash(self) -> None:
        manager = DaemonManager()
        watcher = FakeWatcher(crashes=1)

        task = asyncio.create_task(manager._run_vault_watcher("test-vault", watcher))  # ty: ignore[invalid-argument-type]
        await asyncio.wait_for(watcher.running.wait(), timeout=5.0)

        assert watcher.runs == 2
        status = manager.status()
        assert status["crash_counts"] == {"vault:test-vault": 1}
        assert "watch boom" in status["last_crash"]["vault:test-vault"]

        watcher.stop()
        await asyncio.wait_for(task, timeout=2.0)
        assert watcher.drained


class TestVaultTaskSpawning:
    """start() spawns a catch-up pass + a live watcher task per configured extra vault."""

    async def test_start_spawns_watcher_per_extra_vault(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        catchup_calls: list[str] = []

        async def fake_catchup_vault(
            self: DaemonManager,
            project_name: str,
            vault_root: Path,
            files: list[str],
            settings: object,
            graph: object,
        ) -> None:
            catchup_calls.append(project_name)

        monkeypatch.setattr("code_atlas.backends.EventBus", FakeBus)
        monkeypatch.setattr(daemon_module, "ASTConsumer", lambda bus, graph, settings, **kw: FakeConsumer(name="ast-0"))
        monkeypatch.setattr(DaemonManager, "_catchup_vault", fake_catchup_vault)

        vault_dir = tmp_path / "vault"
        vault_dir.mkdir()
        settings = _make_settings(tmp_path)
        settings.knowledge.extra_vaults = [ExtraVaultSettings(path=str(vault_dir), project_name="test-vault")]

        manager = DaemonManager()
        started = await manager.start(
            settings,
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(settings),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            catchup=True,
            limiter=unpaced(),
        )
        assert started is True
        await asyncio.sleep(0.05)

        assert catchup_calls == ["test-vault"]
        assert len(manager._vault_watchers) == 1
        assert manager._vault_watchers[0]._root_name == "test-vault"
        await manager.stop()

    async def test_missing_vault_path_is_skipped(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("code_atlas.backends.EventBus", FakeBus)
        monkeypatch.setattr(daemon_module, "ASTConsumer", lambda bus, graph, settings, **kw: FakeConsumer(name="ast-0"))

        settings = _make_settings(tmp_path)
        settings.knowledge.extra_vaults = [
            ExtraVaultSettings(path=str(tmp_path / "does-not-exist"), project_name="ghost-vault")
        ]

        manager = DaemonManager()
        started = await manager.start(
            settings,
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(settings),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            catchup=True,
            limiter=unpaced(),
        )
        assert started is True
        assert manager._vault_watchers == []
        await manager.stop()


class TestVaultStartupIsolation:
    """A failing vault must not abort startup or the remaining vaults (Bug A regression).

    Mirrors the GC sweep's ``try/except Exception: logger.exception(...)`` pattern
    already used elsewhere in start() — a bad vault (malformed pathspec, permission
    error, bad path) should be logged and skipped, not propagate out of start().
    """

    async def test_one_bad_vault_does_not_abort_others(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bad_dir = tmp_path / "bad-vault"
        bad_dir.mkdir()
        good_dir = tmp_path / "good-vault"
        good_dir.mkdir()
        bad_resolved = bad_dir.resolve()

        class FakeScope:
            def __init__(self, root: Path, settings: object) -> None:
                self._root = root

            def scan(self) -> list[str]:
                if self._root == bad_resolved:
                    raise RuntimeError("malformed pathspec")
                return []

            def is_included(self, rel_path: str) -> bool:
                return True

        monkeypatch.setattr("code_atlas.backends.EventBus", FakeBus)
        monkeypatch.setattr(daemon_module, "ASTConsumer", lambda bus, graph, settings, **kw: FakeConsumer(name="ast-0"))
        monkeypatch.setattr(daemon_module, "FileScope", FakeScope)

        settings = _make_settings(tmp_path)
        settings.knowledge.extra_vaults = [
            ExtraVaultSettings(path=str(bad_dir), project_name="bad-vault"),
            ExtraVaultSettings(path=str(good_dir), project_name="good-vault"),
        ]

        manager = DaemonManager()
        started = await manager.start(
            settings,
            object(),  # ty: ignore[invalid-argument-type]
            FakeBus(settings),  # ty: ignore[invalid-argument-type]
            include_watcher=False,
            catchup=True,
            limiter=unpaced(),
        )
        assert started is True

        # The bad vault must not have produced a watcher; the good vault still gets one.
        assert len(manager._vault_watchers) == 1
        assert manager._vault_watchers[0]._root_name == "good-vault"

        await manager.stop()


class TestDaemonCliWiring:
    """`atlas daemon start` must start the file watcher (the pipeline's producer)."""

    async def test_daemon_start_includes_watcher(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from code_atlas import cli

        captured: dict[str, object] = {}

        class FakeGraph:
            async def ping(self) -> bool:
                return True

            async def ensure_schema(self, *, force_drop_embeddings: bool = False) -> None:
                return None

            async def close(self) -> None:
                return None

            # use_backends puts the graph on an AsyncExitStack. Without these the stack
            # raises before the daemon is ever started, and the test's own assertion
            # never runs.
            async def __aenter__(self) -> FakeGraph:
                return self

            async def __aexit__(self, *exc: object) -> None:
                return None

        class FakeDaemon:
            async def start(self, settings: object, graph: object, bus: object, **kwargs: object) -> bool:
                captured.update(kwargs)
                return False  # short-circuit _run_daemon after capturing

        # code_atlas.backends, not code_atlas.graph.client: create_graph_client resolves
        # GraphClient through its own module-level binding, so patching the definition
        # site leaves the real client in place — and this test's settings come from the
        # repo's .env, which points at the *production* Memgraph on 7687. The unit
        # conftest allowlists loopback (asyncio needs a socketpair on Windows), so
        # nothing stopped it connecting there and running a schema migration.
        monkeypatch.setattr("code_atlas.backends.GraphClient", lambda settings: FakeGraph())
        monkeypatch.setattr("code_atlas.indexing.daemon.DaemonManager", FakeDaemon)
        settings = _make_settings(tmp_path)
        # Declare memgraph rather than leaving it undeclared: an undeclared backend is
        # "auto", which probes and falls back to a real SqliteGraphClient, which
        # graph_backend_label then isinstance-checks.
        settings.backend.graph = GraphBackendSettings(memgraph=MemgraphSettings())
        monkeypatch.setattr(cli, "_load_settings", lambda: settings)

        with pytest.raises(typer.Exit):
            await cli._run_daemon(no_embed=True)

        assert captured.get("include_watcher") is True


# ---------------------------------------------------------------------------
# Index checkpoint follows HEAD
# ---------------------------------------------------------------------------


class TestCheckpointFollowsHead:
    """The holder re-runs its catch-up when HEAD moves past the stored git_hash.

    Live events kept the content current but nothing but an index pass writes git_hash, so a
    session that indexed for days reported every commit since startup as unindexed -- and a
    startup catch-up that failed was never retried.
    """

    @pytest.fixture
    async def holder(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        import os

        monkeypatch.setattr(daemon_module, "_CHECKPOINT_POLL_S", 0.01)
        monkeypatch.setattr(daemon_module, "ASTConsumer", lambda bus, graph, settings, **kw: FakeConsumer("ast-0"))
        git = tmp_path / ".git"
        git.mkdir()
        state: dict[str, Any] = {"stored": "a" * 40, "catchups": [], "head": git / "HEAD"}

        def set_head(sha: str) -> None:
            state["head"].write_text(sha + "\n", encoding="utf-8")
            later = time.time() + len(state["catchups"]) + 1  # a fresh mtime defeats the HEAD cache
            os.utime(state["head"], (later, later))

        set_head("a" * 40)
        state["set_head"] = set_head

        class Graph:
            async def get_project_git_hash(self, _name: str) -> str | None:
                return state["stored"]

        manager = DaemonManager()
        manager._settings, manager._graph = _make_settings(tmp_path), Graph()  # ty: ignore[invalid-assignment]
        manager._bus, manager._limiter = FakeBus(object()), unpaced()  # ty: ignore[invalid-assignment]
        manager._consumers = manager._build_consumers()
        manager._start_consumers()
        state["first"] = list(manager._consumers)

        async def catchup(*_args: Any, **_kw: Any) -> None:
            state["catchups"].append({"paused": all(c.stopped for c in state["first"])})
            state["stored"] = state["head"].read_text(encoding="utf-8").strip()  # a drained pass stamps HEAD

        manager._catchup = catchup  # ty: ignore[invalid-assignment]
        state["manager"] = manager
        return state

    async def test_a_commit_is_caught_up_with_the_consumers_paused(self, holder: dict[str, Any]) -> None:
        manager: DaemonManager = holder["manager"]
        holder["set_head"]("b" * 40)
        task = asyncio.create_task(manager._run_checkpointer())
        try:
            for _ in range(200):
                if holder["catchups"]:
                    break
                await asyncio.sleep(0.01)
            assert holder["catchups"] == [{"paused": True}], "the inline pipeline never shares consumer names"
            assert holder["stored"] == "b" * 40
            await asyncio.sleep(0.05)
            assert len(holder["catchups"]) == 1, "an advanced checkpoint is not chased again"
            assert manager._consumers
            assert manager._consumers[0] is not holder["first"][0]
            assert all(not t.done() for t in manager._consumer_tasks), "the consumers came back"
            assert set(manager._consumer_tasks) <= set(manager._tasks)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await manager._stop_stack()

    async def test_nothing_runs_while_head_is_at_the_checkpoint(self, holder: dict[str, Any]) -> None:
        manager: DaemonManager = holder["manager"]
        manager._checkpointer = asyncio.create_task(manager._run_checkpointer())
        await asyncio.sleep(0.1)

        assert holder["catchups"] == []
        await manager._stop_stack()
        assert manager._checkpointer is None, "stopping the stack stops the poll"

    async def test_a_live_session_stamps_its_project_as_used(
        self, holder: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Edits go through the consumers, never an index pass, so only this keeps a busy
        worktree from looking idle to the worktree GC."""
        monkeypatch.setattr(daemon_module, "_LAST_USED_STAMP_S", 0.0)
        manager: DaemonManager = holder["manager"]
        stamps: list[dict[str, Any]] = []

        async def update_project_metadata(name: str, **metadata: Any) -> None:
            stamps.append({"name": name, **metadata})

        manager._graph.update_project_metadata = update_project_metadata  # ty: ignore[invalid-assignment]
        manager._checkpointer = asyncio.create_task(manager._run_checkpointer())
        await asyncio.sleep(0.1)
        await manager._stop_stack()

        assert stamps, "no last_used_at stamp while the session indexed"
        assert {s["name"] for s in stamps} == {holder["manager"]._settings.project_root.resolve().name}
        assert all(s["last_used_at"] > 0 for s in stamps)


# ---------------------------------------------------------------------------
# The overlay base poll's hysteresis (ADR-0057, plan D17/D18)
# ---------------------------------------------------------------------------


def _inputs(current: int | None, seen: int | None, generation: str = "g") -> dict[str, Any]:
    return {
        "base_project": "b",
        "base_content_epoch": current,
        "base_generation": generation,
        "base_epoch_seen": seen,
        "base_generation_seen": "g",
    }


def test_base_poll_reconciles_once_the_base_holds_still() -> None:
    state = daemon_module._BaseState(last_reconcile_at=0.0)
    poll = daemon_module._base_poll

    assert poll(state, _inputs(3, 3), base_present=True, now=1.0) == "idle"
    assert poll(state, _inputs(4, 3), base_present=True, now=31.0) == "wait"
    assert poll(state, _inputs(4, 3), base_present=True, now=61.0) == "reconcile"
    # Still behind at the state it just reconciled against (the catch-up could not settle it):
    # retried on the interval, not on every poll.
    assert poll(state, _inputs(4, 3), base_present=True, now=91.0) == "wait"
    assert poll(state, _inputs(4, 3), base_present=True, now=61.0 + 300.0) == "reconcile"


def test_base_poll_still_reconciles_a_base_that_never_holds_still() -> None:
    state = daemon_module._BaseState(last_reconcile_at=0.0)
    poll = daemon_module._base_poll
    verdicts = [poll(state, _inputs(10 + i, 3), base_present=True, now=30.0 * (i + 1)) for i in range(10)]

    assert verdicts[:9] == ["wait"] * 9  # up to 270 s
    assert verdicts[9] == "reconcile"  # 300 s since the last catch-up


def test_base_poll_reads_a_new_generation_as_a_move_and_a_missing_base_as_gone() -> None:
    state = daemon_module._BaseState(last_reconcile_at=0.0)
    poll = daemon_module._base_poll

    assert poll(state, _inputs(3, 3), base_present=False, now=1.0) == "gone"
    assert poll(state, _inputs(3, 3, generation="h"), base_present=True, now=31.0) == "wait"
    assert poll(state, _inputs(3, 3, generation="h"), base_present=True, now=61.0) == "reconcile"
    assert poll(state, None, base_present=True, now=91.0) == "idle"
