"""Shared helpers for the ADR-0057 overlay tests.

``overlay_enabled`` turns ``[worktrees] overlay`` on for one test, through the environment, so
it reaches every ``AtlasSettings`` built after it, the ones Atlas builds itself included. A
module-scoped world cannot take a function-scoped fixture: apply the same ``setenv``
inside its own ``pytest.MonkeyPatch.context()``, together with :func:`apply_test_patches`.

Import the fixture into the test module that uses it: ``from tests.support.overlay_world
import overlay_enabled``.

The git helpers build real repositories and linked worktrees with git's configuration
isolated (plan PR7, tests gaps 15/16): no global or system config is read, and
``core.autocrlf`` is off, so a checkout's bytes are exactly the bytes committed. On a
Windows machine with ``core.autocrlf=true`` every checked-out file would otherwise differ
from its base in line endings alone, and every "unchanged" assertion would test nothing.
"""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


@pytest.fixture
def overlay_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLAS_WORKTREES__OVERLAY", "true")


def apply_test_patches(mp: pytest.MonkeyPatch, hook_state: Path) -> None:
    """The autouse function fixtures a module-scoped world does not get (tests gap 16): the
    integration pacing (``tests/integration/conftest.py``) and the detach from a live Claude
    Code session (``tests/conftest.py``), re-applied on *mp*, with *hook_state* as the hooks'
    state directory. Keep in step with those two fixtures."""
    from code_atlas import hooks

    mp.setattr("code_atlas.indexing.orchestrator._DRAIN_SETTLE_S", 0.1)
    mp.setattr("code_atlas.indexing.orchestrator._DRAIN_POLL_S", 0.05)
    mp.setattr("code_atlas.indexing.orchestrator._DRAIN_POLL_MAX_S", 0.1)
    mp.setattr("code_atlas.indexing.consumers._AST_WINDOW_S", 0.1)
    mp.setattr("code_atlas.indexing.daemon._RESTART_BACKOFF_S", 0.01)
    for var in ("CLAUDE_PID", "CLAUDE_CODE_SESSION_ID"):
        mp.delenv(var, raising=False)
    mp.setattr(hooks, "_state_dir", lambda: hook_state)


_GIT_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
_GIT_CONFIG = ("-c", "core.autocrlf=false", "-c", "user.name=Test", "-c", "user.email=test@test.com")


def git(cwd: Path, *args: str) -> str:
    """Run git in *cwd* with the isolated configuration; returns stdout."""
    result = subprocess.run(
        ["git", *_GIT_CONFIG, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **_GIT_ENV},
    )
    return result.stdout


def write_files(root: Path, files: Mapping[str, str | bytes | None]) -> None:
    """Write *files* (path -> text or bytes, ``None`` deletes) under *root*, bytes as given."""
    for rel, content in files.items():
        path = root / rel
        if content is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)


def make_repo(root: Path, files: Mapping[str, str | bytes]) -> Path:
    """A repository at *root* holding *files*, committed once on ``main``."""
    root.mkdir(parents=True)
    git(root, "init", "-b", "main")
    write_files(root, files)
    git(root, "add", "-A")
    git(root, "commit", "-m", "init")
    return root


def add_worktree(repo: Path, path: Path, branch: str) -> Path:
    """A linked worktree of *repo* at *path*, on a new *branch* from its HEAD."""
    git(repo, "worktree", "add", str(path), "-b", branch)
    return path


def commit(root: Path, message: str, files: Mapping[str, str | bytes | None] | None = None) -> None:
    """Apply *files* (see :func:`write_files`) in the checkout at *root*, then commit everything."""
    if files:
        write_files(root, files)
    git(root, "add", "-A")
    git(root, "commit", "-m", message)


async def assert_isolated(graph_client: Any, *projects: str) -> None:
    """T3, physical half, for each overlay project in *projects* (a monorepo passes its root
    and sub-projects): no plain-typed edge joins one of them to another project (its base, a
    sibling's base or ``_global``), and every ``OVL_`` edge touching one carries that
    project's own view. A plain edge between two of *projects* -- an overlay sub-project's
    import of a sibling overlay -- is not a crossing."""
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE (a.project_name IN $ws OR c.project_name IN $ws OR r.view IN $ws "
        "OR a.name IN $ws OR c.name IN $ws) "
        "WITH a, r, c, coalesce(a.project_name, a.name) AS pa, coalesce(c.project_name, c.name) AS pc "
        "WHERE (NOT type(r) STARTS WITH 'OVL_' AND pa <> pc AND NOT (pa IN $ws AND pc IN $ws)) "
        "OR (type(r) STARTS WITH 'OVL_' AND NOT r.view IN [pa, pc]) "
        "OR (type(r) STARTS WITH 'OVL_' AND NOT r.view IN $ws) "
        "RETURN coalesce(a.uid, a.name) AS a, type(r) AS t, coalesce(c.uid, c.name) AS c, r.view AS view",
        {"ws": list(projects)},
    )
    assert rows == [], rows


async def assert_no_overlay_edge_into_shadow(graph_client: Any, w: str) -> None:
    """Plan PR9 (C28): no ``OVL_`` edge of *w*'s view has a base endpoint whose file *w*'s shadow
    set hides -- its view would show an edge into nothing. Retarget edges included (R1): by
    construction a retarget's base endpoint is a visible one, so exempting them would only hide
    a stale one. EnvVar and ResourceFile are exempt: their ``file_path`` names the referenced
    file, not one that holds them (D4)."""
    inputs = await graph_client.get_view_inputs(w)
    assert inputs is not None
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE type(r) STARTS WITH 'OVL_' AND r.view = $w "
        "UNWIND [a, c] AS n WITH a, r, c, n "
        "WHERE n.project_name = $b AND n.file_path IN $shadow AND NOT n:EnvVar AND NOT n:ResourceFile "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, r.retarget AS retarget",
        {"w": w, "b": inputs["base_project"], "shadow": list(inputs["shadow_paths"] or ())},
    )
    assert rows == [], rows
