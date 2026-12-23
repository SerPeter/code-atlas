"""ADR-0057 plan PR9, part B: an overlay catching up when its base moves.

- **C32**: the base's content epoch moves only when a reader could see a change, so a no-op
  re-index of main does not mark every worktree behind.
- **Catch-up** (§7): an ordinary run of the overlay re-classifies every file by content, takes
  its own copy of a file main changed under it, and re-resolves the files it holds when the base
  moved -- a reset base included, without a rebuild.
- **Eligibility** (§7.2, R9, D17): an overlay that turns ineligible for a configuration reason
  is rebuilt in full; one whose base is gone or not re-indexed yet waits instead, and a live
  consumer drops its changes rather than growing a full copy.
- **The daemon's base poll** (D18): catches the checkout's overlays up once the base holds still.

Every test uses real linked worktrees of really indexed main checkouts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from code_atlas.events import FileChanged
from code_atlas.indexing import daemon as daemon_mod
from code_atlas.indexing.consumers import ASTConsumer
from code_atlas.indexing.daemon import DaemonManager
from code_atlas.indexing.orchestrator import index_project, overlay_behind
from code_atlas.search.engine import resolve_view
from code_atlas.search.ratelimit import unpaced
from code_atlas.settings import AtlasSettings, derive_project_name
from tests.conftest import NO_EMBED, TEST_DRAIN_TIMEOUT_S
from tests.support.overlay_world import (
    add_worktree,
    assert_isolated,
    assert_no_overlay_edge_into_shadow,
    commit,
    git,
    make_repo,
    overlay_enabled,  # noqa: F401 -- a fixture, used by name
    write_files,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("overlay_enabled")]


async def _index(settings: AtlasSettings, graph_client, event_bus, **kwargs):
    return await index_project(
        settings, graph_client, event_bus, drain_timeout_s=TEST_DRAIN_TIMEOUT_S, limiter=unpaced(), **kwargs
    )


async def _edges(graph_client, w: str) -> set[tuple[str, str, str]]:
    """Every edge touching W or of W's view: (from, type, to)."""
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE a.project_name = $w OR c.project_name = $w OR r.view = $w "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c",
        {"w": w},
    )
    return {(r["a"], r["t"], r["c"]) for r in rows}


async def _check(graph_client, w: str) -> None:
    await assert_isolated(graph_client, w)
    await assert_no_overlay_edge_into_shadow(graph_client, w)


async def _epoch(graph_client, project: str) -> Any:
    rows = await graph_client.execute("MATCH (n:Project {uid: $p}) RETURN n.content_epoch AS e", {"p": project})
    return rows[0]["e"]


async def _mode(graph_client, project: str) -> str | None:
    rows = await graph_client.get_project_status(project)
    return rows[0]["n"].get("mode") if rows else None


async def _world(tmp_path: Path, graph_client, event_bus, base: dict, lane: dict, **lane_settings) -> dict[str, Any]:
    """*base* indexed in full, and a linked worktree carrying *lane* indexed as its overlay."""
    repo = make_repo(tmp_path / "proj", base)
    lane_root = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane_root, "lane edits", lane)
    await graph_client.ensure_schema()
    world = {
        "repo": repo,
        "lane": lane_root,
        "base": repo.name,
        "own": derive_project_name(lane_root),
        "base_settings": AtlasSettings(project_root=repo, embeddings=NO_EMBED),
        "settings": AtlasSettings(project_root=lane_root, embeddings=NO_EMBED, **lane_settings),
    }
    await _index(world["base_settings"], graph_client, event_bus)
    await _index(world["settings"], graph_client, event_bus)
    assert await _mode(graph_client, world["own"]) == "overlay"
    return world


_BASE: dict[str, str | bytes] = {
    "lib/__init__.py": "",
    "lib/a.py": "def helper():\n    return 1\n",
    "app.py": "from lib.a import helper\n\n\ndef run():\n    return helper()\n",
    "misc.py": "def misc():\n    return 0\n",
}
_LANE: dict[str, str | bytes | None] = {
    "app.py": "# edited in W\nfrom lib.a import helper\n\n\ndef run():\n    return helper()\n",
}


_NOTE_PATH = "wiki/inbox/n.md"


def _note(link: str, *, supersedes: str = "none") -> str:
    """A vault note linking to *link*. *supersedes* is a frontmatter-only relationship, on a line of
    its own whatever it names, so changing it moves no line of the note."""
    return f"---\nid: n\nkind: draft\nsupersedes: [{supersedes}]\n---\n\n# N\n\nSee [[{link}]].\n"


@pytest.fixture
async def world(tmp_path: Path, graph_client, event_bus) -> dict[str, Any]:
    return await _world(tmp_path, graph_client, event_bus, _BASE, _LANE)


# ---------------------------------------------------------------------------
# C32: the epoch moves on what a reader can see
# ---------------------------------------------------------------------------


class TestContentEpoch:
    async def test_a_no_op_base_reindex_moves_no_epoch(self, world, graph_client, event_bus):
        """C32: a --full re-check of an unchanged main re-parses every file and changes nothing;
        the overlay is not left behind by it."""
        b, w = world["base"], world["own"]
        before = await _epoch(graph_client, b)
        assert not overlay_behind(await graph_client.get_view_inputs(w)), "the control: caught up"

        await _index(world["base_settings"], graph_client, event_bus, full_reindex=True)

        assert await _epoch(graph_client, b) == before
        assert not overlay_behind(await graph_client.get_view_inputs(w))

    async def test_a_no_op_base_reindex_with_detector_edges_moves_no_epoch(self, tmp_path, graph_client, event_bus):
        """C32 on a base with tests and overrides: a file whose written relationships include
        detector edges never matches its pre-detector fingerprint, so comparing on that moved the
        epoch on every no-op --full of any such project. Compared on what was written, it does not."""
        base = {
            **_BASE,
            "lib/shapes.py": (
                "class Shape:\n    def area(self):\n        return 0\n\n\n"
                "class Square(Shape):\n    def area(self):\n        return 1\n"
            ),
            "tests/__init__.py": "",
            "tests/test_a.py": "from lib.a import helper\n\n\ndef test_helper():\n    assert helper() == 1\n",
        }
        world = await _world(tmp_path, graph_client, event_bus, base, _LANE)
        b, w = world["base"], world["own"]
        rows = await graph_client.execute(
            "MATCH (a {project_name: $b})-[r:OVERRIDES|TESTS]->() RETURN DISTINCT type(r) AS t", {"b": b}
        )
        assert {r["t"] for r in rows} == {"OVERRIDES", "TESTS"}, "the control: detector edges exist"
        before = await _epoch(graph_client, b)

        await _index(world["base_settings"], graph_client, event_bus, full_reindex=True)

        assert await _epoch(graph_client, b) == before
        assert not overlay_behind(await graph_client.get_view_inputs(w))

    async def test_a_no_op_base_reindex_with_a_vault_note_moves_no_epoch(self, tmp_path, graph_client, event_bus):
        """C32 on a base with a vault note: a Note has no FILE_HASH_LABELS node, so no stored
        rels_hash, and comparing against that None read every re-parse of it as a rels change."""
        world = await _world(tmp_path, graph_client, event_bus, {**_BASE, _NOTE_PATH: _note("x")}, _LANE)
        b, w = world["base"], world["own"]
        rows = await graph_client.execute("MATCH (n:Note {project_name: $b}) RETURN count(n) AS c", {"b": b})
        assert rows[0]["c"] == 1, "the control: the note is indexed"
        before = await _epoch(graph_client, b)

        await _index(world["base_settings"], graph_client, event_bus, full_reindex=True)

        assert await _epoch(graph_client, b) == before
        assert not overlay_behind(await graph_client.get_view_inputs(w))

    async def test_a_note_s_relationship_only_edit_moves_the_epoch(self, tmp_path, graph_client, event_bus):
        """The other side of the note comparison: ``supersedes`` is consumed into an edge and not
        into the Note's content, so this edit changes the relationships alone -- and is seen."""
        old = "---\nid: old\nkind: draft\n---\n\n# Old\n"
        base = {**_BASE, _NOTE_PATH: _note("x"), "wiki/inbox/old.md": old}
        world = await _world(tmp_path, graph_client, event_bus, base, _LANE)
        b = world["base"]
        before = await _epoch(graph_client, b)
        commit(world["repo"], "note supersedes another", {_NOTE_PATH: _note("x", supersedes="old")})

        await _index(world["base_settings"], graph_client, event_bus)

        rows = await graph_client.execute(
            "MATCH (:Note {project_name: $b})-[r:SUPERSEDES]->(:Note) RETURN count(r) AS c", {"b": b}
        )
        assert rows[0]["c"] == 1, "the control: the edit wrote an edge"
        assert await _epoch(graph_client, b) != before

    async def test_an_overlay_holding_a_changed_note_does_not_move_its_epoch_on_a_no_op_run(
        self, tmp_path, graph_client, event_bus
    ):
        """An overlay re-parses a note it holds a copy of on every run (no gate covers a note), and
        each of those runs moved its own epoch."""
        world = await _world(
            tmp_path, graph_client, event_bus, {**_BASE, _NOTE_PATH: _note("x")}, {**_LANE, _NOTE_PATH: _note("y")}
        )
        w = world["own"]
        rows = await graph_client.execute("MATCH (n:Note {project_name: $w}) RETURN count(n) AS c", {"w": w})
        assert rows[0]["c"] == 1, "the control: the overlay holds its own copy of the note"
        before = await _epoch(graph_client, w)

        await _index(world["settings"], graph_client, event_bus, full_reindex=True)

        assert await _epoch(graph_client, w) == before

    async def test_a_line_shift_alone_moves_the_epoch(self, world, graph_client, event_bus):
        """R7: an edit that only moves an entity is still one a reader of the file sees."""
        b, w = world["base"], world["own"]
        before = await _epoch(graph_client, b)
        commit(world["repo"], "shift", {"misc.py": "\n\n" + str(_BASE["misc.py"])})

        await _index(world["base_settings"], graph_client, event_bus)

        assert await _epoch(graph_client, b) != before
        assert overlay_behind(await graph_client.get_view_inputs(w))


# ---------------------------------------------------------------------------
# Catch-up (§7)
# ---------------------------------------------------------------------------


class TestCatchUp:
    async def test_main_changing_a_file_w_did_not_touch_makes_w_hold_its_own_copy(self, world, graph_client, event_bus):
        """T7, restated (design §13.2): W's view must show W's bytes of misc.py. Until W catches
        up it shows main's new ones -- the consistency window -- and says it is behind."""
        b, w = world["base"], world["own"]
        commit(world["repo"], "main edits misc", {"misc.py": "def misc():\n    return 99\n"})
        await _index(world["base_settings"], graph_client, event_bus)
        assert overlay_behind(await graph_client.get_view_inputs(w))

        await _index(world["settings"], graph_client, event_bus)

        inputs = await graph_client.get_view_inputs(w)
        assert not overlay_behind(inputs)
        assert "misc.py" in inputs["shadow_paths"]
        rows = await graph_client.execute("MATCH (n:Callable {uid: $u}) RETURN n.source AS s", {"u": f"{w}:misc.misc"})
        assert [r["s"] for r in rows] == ["def misc():\n    return 0"], rows
        await _check(graph_client, w)
        assert b != w

    async def test_a_base_moving_re_resolves_w_s_held_files(self, tmp_path, graph_client, event_bus):
        """§7.3: main renames the helper only W's held app.py calls (main's own app.py does not,
        so main's delete is outright, never a zombie kept for a caller). The delete takes W's edge
        along; W takes its own copy of lib/a.py, and only re-parsing app.py -- which the hash gate
        would skip, its bytes being unchanged -- links the call to W's helper again."""
        base = {**_BASE, "app.py": "def run():\n    return 0\n"}
        world = await _world(tmp_path, graph_client, event_bus, base, {"app.py": _BASE["app.py"]})
        b, w = world["base"], world["own"]
        assert (f"{w}:app.run", "OVL_CALLS", f"{b}:lib.a.helper") in await _edges(graph_client, w), "control"
        commit(world["repo"], "main renames helper", {"lib/a.py": "def helper2():\n    return 1\n"})
        await _index(world["base_settings"], graph_client, event_bus)
        assert (f"{w}:app.run", "OVL_CALLS", f"{b}:lib.a.helper") not in await _edges(graph_client, w)

        await _index(world["settings"], graph_client, event_bus)

        edges = await _edges(graph_client, w)
        assert (f"{w}:app.run", "CALLS", f"{w}:lib.a.helper") in edges, sorted(edges)
        await _check(graph_client, w)

    async def test_a_reset_base_is_re_resolved_without_a_rebuild(self, world, graph_client, event_bus):
        """§7.1 (S2): a --reset of main DETACHes every overlay edge into it and mints a new
        generation. W's next run re-resolves what it holds -- every edge of W's view is back --
        and keeps its own nodes (no rebuild, so no vector bought again)."""
        w = world["own"]
        before = await _edges(graph_client, w)
        own_nodes = await graph_client.execute("MATCH (n {project_name: $w}) RETURN count(n) AS n", {"w": w})
        await _index(world["base_settings"], graph_client, event_bus, reset=True)
        assert await _edges(graph_client, w) != before, "the control: the reset took W's edges into main"
        assert overlay_behind(await graph_client.get_view_inputs(w))

        await _index(world["settings"], graph_client, event_bus)

        assert await _edges(graph_client, w) == before
        assert (await graph_client.execute("MATCH (n {project_name: $w}) RETURN count(n) AS n", {"w": w})) == own_nodes
        assert not overlay_behind(await graph_client.get_view_inputs(w))
        await _check(graph_client, w)

    async def test_w_taking_main_s_change_reads_it_from_the_base(self, world, graph_client, event_bus):
        """T7, the plan's wording: once W's checkout has main's new bytes of a file it did not
        touch (W merges main), W holds no copy of it, its view reads main's new content, and it
        is caught up."""
        b, w = world["base"], world["own"]
        commit(world["repo"], "main edits misc", {"misc.py": "def misc():\n    return 99\n"})
        await _index(world["base_settings"], graph_client, event_bus)
        git(world["lane"], "merge", "--no-edit", "main")

        await _index(world["settings"], graph_client, event_bus)

        inputs = await graph_client.get_view_inputs(w)
        assert not overlay_behind(inputs)
        assert "misc.py" not in inputs["shadow_paths"]
        assert "misc.py" not in await graph_client.get_project_file_paths(w)
        view = await resolve_view(graph_client, w)
        node = await graph_client.get_entity_by_uid(f"{b}:misc.misc", view=view)
        assert node is not None
        assert "return 99" in str(node), node
        await _check(graph_client, w)

    async def test_main_removing_a_call_drops_the_stale_retarget_and_restoring_it_brings_it_back(
        self, tmp_path, graph_client, event_bus
    ):
        """C18 (T7 restated, design test 13). W edited lib/core.py, so main's app.run reaches W's
        compute by a retarget. Main dropping the call re-parses app.py, which by D6 deletes no
        overlay edge: the retarget is stale -- and W behind -- until W, having merged main (so
        it holds no copy of app.py), catches up and its sweep removes it. Main restoring the
        call brings it back at the next catch-up; main deleting run outright takes it at once
        (DETACH), and re-creating run restores it again."""
        world = await _world(tmp_path, graph_client, event_bus, _RT_BASE, _RT_LANE)
        b, w = world["base"], world["own"]
        retarget = (f"{b}:app.run", "OVL_CALLS", f"{w}:lib.core.compute")
        assert retarget in await _edges(graph_client, w), "the control"

        async def main_moves(message: str, app: str) -> None:
            commit(world["repo"], message, {"app.py": app})
            await _index(world["base_settings"], graph_client, event_bus)
            git(world["lane"], "merge", "--no-edit", "main")

        await main_moves("main drops the call", "def run():\n    return 0\n")
        assert retarget in await _edges(graph_client, w), "D6: the base's re-parse deletes no overlay edge"
        assert overlay_behind(await graph_client.get_view_inputs(w))

        await _index(world["settings"], graph_client, event_bus)
        edges = await _edges(graph_client, w)
        assert not [e for e in edges if e[0] in (f"{b}:app", f"{b}:app.run")], sorted(edges)
        assert "app.py" not in await graph_client.get_project_file_paths(w), "W reads main's app.py"
        assert not overlay_behind(await graph_client.get_view_inputs(w))
        await _check(graph_client, w)

        await main_moves("main restores the call", str(_RT_BASE["app.py"]))
        await _index(world["settings"], graph_client, event_bus)
        assert retarget in await _edges(graph_client, w)
        await _check(graph_client, w)

        await main_moves("main deletes run", "from lib.core import compute\n")
        assert retarget not in await _edges(graph_client, w), "DETACH took it with the node"
        await _index(world["settings"], graph_client, event_bus)
        await main_moves("main re-creates run", str(_RT_BASE["app.py"]))
        await _index(world["settings"], graph_client, event_bus)
        assert retarget in await _edges(graph_client, w)
        assert "app.py" not in await graph_client.get_project_file_paths(w)
        await _check(graph_client, w)

        before = await _edge_props(graph_client, w)
        await _index(world["settings"], graph_client, event_bus, full_reindex=True)
        assert await _edge_props(graph_client, w) == before

    async def test_a_base_reset_makes_w_wait_until_it_drains_then_w_catches_up(
        self, world, graph_client, event_bus, monkeypatch
    ):
        """Plan PR9 (D12, §7.1): W indexed while main's --reset is under way -- its data deleted,
        not rebuilt yet -- waits and writes nothing, rather than growing into a full copy. Once
        main's reset has drained, W's run re-resolves into the new generation and is caught up."""
        b, w = world["base"], world["own"]
        before = await _edges(graph_client, w)
        files_before = await graph_client.get_project_file_paths(w)
        real_delete = graph_client.delete_project_data
        during: list[Any] = []

        async def delete_then_index_w(name: str) -> None:
            await real_delete(name)
            if name == b and not during:
                during.append(await _index(world["settings"], graph_client, event_bus))
                during.append(await _mode(graph_client, w))
                during.append(await graph_client.get_project_file_paths(w))

        monkeypatch.setattr(graph_client, "delete_project_data", delete_then_index_w)
        await _index(world["base_settings"], graph_client, event_bus, reset=True)
        monkeypatch.setattr(graph_client, "delete_project_data", real_delete)

        result, mode, files = during
        assert (result.mode, result.files_published) == ("wait", 0)
        assert mode == "overlay"
        assert files == files_before
        assert overlay_behind(await graph_client.get_view_inputs(w)), "main's new generation"

        await _index(world["settings"], graph_client, event_bus)

        assert await _edges(graph_client, w) == before
        assert not overlay_behind(await graph_client.get_view_inputs(w))
        await _check(graph_client, w)


# ---------------------------------------------------------------------------
# T8: a base flush interleaved with the overlay's sweep (design §10)
# ---------------------------------------------------------------------------


_RT_BASE: dict[str, str | bytes] = {
    "lib/__init__.py": "",
    "lib/core.py": "def compute():\n    return 1\n",
    "lib/util.py": "def helper():\n    return 5\n",
    "app.py": "from lib.core import compute\n\n\ndef run():\n    return compute()\n",
    "app2.py": "from lib.core import compute\n\n\ndef go():\n    return compute()\n",
}
_RT_LANE: dict[str, str | bytes | None] = {
    "lib/core.py": "# edited in W\nfrom lib.util import helper\n\n\ndef compute():\n    return helper()\n",
}


async def _edge_props(graph_client, w: str) -> list[tuple[str, str, str, list]]:
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE a.project_name = $w OR c.project_name = $w OR r.view = $w "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, properties(r) AS props",
        {"w": w},
    )
    return sorted((r["a"], r["t"], r["c"], sorted(r["props"].items())) for r in rows)


async def _overlay_edges(graph_client, w: str) -> set[tuple[str, str, str, str]]:
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE type(r) STARTS WITH 'OVL_' AND r.view = $w "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, coalesce(r.link_type, '') AS lt",
        {"w": w},
    )
    return {(r["a"], r["t"], r["c"], r["lt"]) for r in rows}


class TestInterleaving:
    async def test_a_base_flush_interleaved_with_the_sweep_loses_and_duplicates_nothing(
        self, tmp_path, graph_client, event_bus, monkeypatch
    ):
        """T8 (design §10): main indexes a change between the reads and the writes of W's
        end-of-run sweep. Main rewrites app.py (keeping its call) and lib/util.py (keeping the
        helper W calls), drops app2.go, and adds a caller in app3.py.

        - The base never writes W: of W's overlay edges, only those on a node main deleted go.
        - W stays behind -- its seen epoch predates main's flush -- and has no duplicate edge.
        - W merges main and catches up: then its edges are exactly a from-scratch rebuild's
          (main's new caller's retarget included), with nothing into what W hides."""
        world = await _world(tmp_path, graph_client, event_bus, _RT_BASE, _RT_LANE)
        b, w = world["base"], world["own"]
        twin = f"{w}:lib.core.compute"
        real_plan = graph_client._retarget_plan
        seen: dict[str, set[tuple[str, str, str, str]]] = {}

        async def plan_then_base_flush(project, overlay, paths):
            plan = await real_plan(project, overlay, paths)
            if project == w and paths is None and not seen:
                seen["before"] = await _overlay_edges(graph_client, w)
                commit(
                    world["repo"],
                    "main moves",
                    {
                        "app.py": "from lib.core import compute\n\n\ndef run():\n    return compute() + 0\n",
                        "app2.py": "def stop():\n    return 0\n",
                        "app3.py": "from lib.core import compute\n\n\ndef three():\n    return compute()\n",
                        "lib/util.py": "# main edit\ndef helper():\n    return 5\n",
                    },
                )
                await _index(world["base_settings"], graph_client, event_bus)
                seen["after"] = await _overlay_edges(graph_client, w)
            return plan

        assert (f"{b}:app2.go", "OVL_CALLS", twin, "") in await _overlay_edges(graph_client, w), "the control"
        monkeypatch.setattr(graph_client, "_retarget_plan", plan_then_base_flush)
        await _index(world["settings"], graph_client, event_bus)
        monkeypatch.setattr(graph_client, "_retarget_plan", real_plan)

        before, after = seen["before"], seen["after"]
        for a, t, c, lt in before - after:
            ends = await graph_client.execute(
                "UNWIND [$a, $c] AS u OPTIONAL MATCH (n {uid: u}) RETURN u, n IS NOT NULL AS present",
                {"a": a, "c": c},
            )
            assert not all(r["present"] for r in ends), ("removed by a rewrite, not a DETACH", a, t, c, lt)
        assert (f"{b}:app.run", "OVL_CALLS", twin, "") in after, "main's rewrite of app.py kept it"
        assert (twin, "OVL_CALLS", f"{b}:lib.util.helper", "") in after, "main's rewrite of lib/util.py kept it"
        assert not [e for e in after if e[0].startswith(f"{b}:app2.go")]
        assert overlay_behind(await graph_client.get_view_inputs(w)), "the sweep's plan predates main's flush"
        dupes = await graph_client.execute(
            "MATCH (a)-[r]->(c) WHERE type(r) STARTS WITH 'OVL_' AND r.view = $w "
            "WITH a.uid AS a, type(r) AS t, c.uid AS c, coalesce(r.link_type, '') AS lt, count(r) AS n "
            "WHERE n > 1 RETURN a, t, c, lt, n",
            {"w": w},
        )
        assert dupes == []

        # W takes main's change into its checkout, then catches up.
        git(world["lane"], "merge", "--no-edit", "main")
        await _index(world["settings"], graph_client, event_bus)
        assert not overlay_behind(await graph_client.get_view_inputs(w))
        caught_up = await _edge_props(graph_client, w)
        assert (f"{b}:app3.three", "OVL_CALLS", twin) in {e[:3] for e in caught_up}
        await _check(graph_client, w)
        await graph_client.delete_project_data(w)
        await _index(world["settings"], graph_client, event_bus)
        assert await _edge_props(graph_client, w) == caught_up


# ---------------------------------------------------------------------------
# What a reader is told (plan D11/D18)
# ---------------------------------------------------------------------------


class TestBaseStaleness:
    async def test_an_answer_in_w_s_view_says_it_is_behind_until_w_catches_up(self, world, graph_client, event_bus):
        """The MCP envelope's base_stale, end to end over real runs: silent after a no-op
        --full of main (C32), naming both epochs once main really changes, silent again after
        W's catch-up."""
        from types import SimpleNamespace

        from code_atlas.server.mcp import _base_staleness

        b, w = world["base"], world["own"]
        app = SimpleNamespace(graph=graph_client)
        view = await resolve_view(graph_client, w)
        assert await _base_staleness(app, view) == []  # ty: ignore[invalid-argument-type]

        await _index(world["base_settings"], graph_client, event_bus, full_reindex=True)
        assert await _base_staleness(app, view) == []  # ty: ignore[invalid-argument-type]

        seen = await _epoch(graph_client, b)
        commit(world["repo"], "main edits misc", {"misc.py": "def misc():\n    return 3\n"})
        await _index(world["base_settings"], graph_client, event_bus)
        current = await _epoch(graph_client, b)
        assert current != seen
        assert await _base_staleness(app, view) == [  # ty: ignore[invalid-argument-type]
            {"checkout": w, "base": b, "seen": seen, "current": current}
        ]

        await _index(world["settings"], graph_client, event_bus)
        assert await _base_staleness(app, view) == []  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# Eligibility after the fact (§7.2, R9, D17)
# ---------------------------------------------------------------------------


class TestEligibility:
    async def test_an_overlay_that_turns_ineligible_is_rebuilt_in_full(self, world, graph_client, event_bus):
        """§7.2: a configuration difference (here search.test_patterns) ends W as an overlay. A
        delta run over what it held would leave a 'full' project of two files with the overlay's
        edges; it is rebuilt with every file instead."""
        w = world["own"]
        settings = AtlasSettings(
            project_root=world["lane"], embeddings=NO_EMBED, search={"test_patterns": ["spec_*.py"]}
        )

        result = await _index(settings, graph_client, event_bus)

        assert result.mode == "full"
        assert await _mode(graph_client, w) == "full"
        inputs = await graph_client.get_view_inputs(w)
        assert inputs is not None
        assert inputs["shadow_paths"] == []
        assert not [e for e in await _edges(graph_client, w) if e[1].startswith("OVL_")]
        files = await graph_client.get_project_file_paths(w)
        assert {"app.py", "misc.py", "lib/a.py"} <= files, files

    async def test_an_overlay_whose_base_is_gone_waits_and_a_new_worktree_indexes_in_full(
        self, world, tmp_path, graph_client, event_bus
    ):
        """R9 / D17: with main's project gone W indexes nothing and stays an overlay, rather than
        growing into a full copy; a worktree that never was an overlay indexes in full as before."""
        b, w = world["base"], world["own"]
        await graph_client.delete_project_data(b)
        files_before = await graph_client.get_project_file_paths(w)

        result = await _index(world["settings"], graph_client, event_bus)

        assert result.mode == "wait"
        assert await _mode(graph_client, w) == "overlay"
        assert await graph_client.get_project_file_paths(w) == files_before

        other = add_worktree(world["repo"], tmp_path / "other", "other")
        fresh = await _index(AtlasSettings(project_root=other, embeddings=NO_EMBED), graph_client, event_bus)
        assert fresh.mode == "full"

    async def test_a_consumer_drops_an_overlay_s_changes_while_its_base_is_gone(self, world, graph_client, event_bus):
        """D17's live half: a watcher's event for W while main's project is gone writes nothing --
        with no base to diff against, every file would read as differing."""
        b, w = world["base"], world["own"]
        await graph_client.delete_project_data(b)
        files_before = await graph_client.get_project_file_paths(w)
        write_files(world["lane"], {"misc.py": "def misc():\n    return 5\n"})
        graph_client.set_overlay(w, None)
        consumer = ASTConsumer(event_bus, graph_client, world["settings"], project_root=world["lane"])

        await consumer.process_batch(
            [FileChanged(path="misc.py", change_type="modified", project_name=w, project_root=str(world["lane"]))],
            "watch",
        )

        assert await graph_client.get_project_file_paths(w) == files_before
        assert "misc.py" not in files_before


# ---------------------------------------------------------------------------
# The daemon's base poll (D17, D18)
# ---------------------------------------------------------------------------


class TestDaemonBasePoll:
    @staticmethod
    def _manager(world: dict[str, Any], graph_client, calls: list[str]) -> DaemonManager:
        manager = DaemonManager()
        manager._settings = world["settings"]
        manager._graph = graph_client

        async def refresh() -> None:
            calls.append("refresh")
            manager._overlay_pairs = None

        manager._refresh_checkpoint = refresh  # ty: ignore[invalid-assignment]
        return manager

    async def test_an_overlay_daemon_catches_up_once_its_base_holds_still(self, world, graph_client, event_bus):
        calls: list[str] = []
        manager = self._manager(world, graph_client, calls)
        assert not await manager._poll_bases(graph_client), "caught up: nothing to do"

        commit(world["repo"], "main edits misc", {"misc.py": "def misc():\n    return 7\n"})
        await _index(world["base_settings"], graph_client, event_bus)

        assert not await manager._poll_bases(graph_client), "first sight of the move: wait one poll"
        assert await manager._poll_bases(graph_client), "held still: catch up"
        assert calls == ["refresh"]

    async def test_a_gone_base_disables_the_overlay_until_it_is_back(self, world, graph_client, event_bus):
        calls: list[str] = []
        manager = self._manager(world, graph_client, calls)
        await graph_client.delete_project_data(world["base"])

        await manager._poll_bases(graph_client)

        assert world["base"] in manager.disabled_reason
        assert calls == []

        await _index(world["base_settings"], graph_client, event_bus)
        await manager._poll_bases(graph_client)
        assert manager.disabled_reason == ""
        assert await manager._poll_bases(graph_client), "the base is back, and moved: catch up"

    async def test_a_main_checkout_daemon_polls_nothing(self, world, graph_client, monkeypatch):
        calls: list[str] = []
        manager = self._manager({**world, "settings": world["base_settings"]}, graph_client, calls)
        sent: list[str] = []
        monkeypatch.setattr(graph_client, "get_view_inputs", sent.append)

        assert not await manager._poll_bases(graph_client)
        assert sent == []
        assert manager._overlay_pairs == {}
        assert daemon_mod._BASE_POLL_MIN_INTERVAL_S == 300.0

    async def test_a_base_that_never_holds_still_is_caught_up_with_at_the_interval(
        self, world, graph_client, event_bus
    ):
        """D18 over real base runs, on a travelling clock: a base that moves between every two
        polls is not chased; once _BASE_POLL_MIN_INTERVAL_S has passed it is caught up with
        anyway. A catch-up that leaves W behind at the state it reconciled against (the
        refresh is a stub here) is not repeated on every poll -- only at the next interval."""
        import datetime as dt

        import time_machine

        calls: list[str] = []
        manager = self._manager(world, graph_client, calls)

        async def main_moves(n: int) -> None:
            commit(world["repo"], f"main moves {n}", {"misc.py": f"def misc():\n    return {100 + n}\n"})
            await _index(world["base_settings"], graph_client, event_bus)

        with time_machine.travel(dt.datetime.now(dt.UTC), tick=True) as clock:
            assert not await manager._poll_bases(graph_client), "caught up"
            for n in range(3):
                await main_moves(n)
                assert not await manager._poll_bases(graph_client), f"still moving ({n}): wait"

            clock.shift(daemon_mod._BASE_POLL_MIN_INTERVAL_S + 1)
            await main_moves(3)
            assert await manager._poll_bases(graph_client), "the interval passed: catch up anyway"
            assert calls == ["refresh"]

            assert overlay_behind(await graph_client.get_view_inputs(world["own"])), "the stub caught nothing up"
            assert not await manager._poll_bases(graph_client), "already reconciled against this state"
            assert not await manager._poll_bases(graph_client)
            assert calls == ["refresh"]

            clock.shift(daemon_mod._BASE_POLL_MIN_INTERVAL_S + 1)
            assert await manager._poll_bases(graph_client), "retried at the interval"
            assert calls == ["refresh", "refresh"]
