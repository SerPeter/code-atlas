"""ADR-0057 plan PR9, part A: an overlay's edges where its view needs them.

- **Retargets** (§1): a base edge owned by a file the overlay left unchanged, into a file it
  changed, is copied onto the overlay's twin as ``OVL_<T> {view, retarget: true}`` -- and the
  overlay's own citations of a document it changed are re-resolved by key (C31).
- **Re-pointing** (C28 i): a path entering the shadow set takes the overlay's own edges on the
  base copy along to its twin; a reverted path hands them back.
- **Deferral** (C28 ii): a first index spanning several flushes does not link to a base copy the
  same run is about to hide.
- **Phase 2 pins**: what a full copy resolves and an overlay cannot yet, held as strict xfails,
  each beside a passing control proving the full copy really has it.

Every test uses real linked worktrees of really indexed main checkouts.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pytest

from code_atlas.events import FileChanged
from code_atlas.indexing import orchestrator
from code_atlas.indexing.consumers import ASTConsumer, BatchPolicy
from code_atlas.indexing.orchestrator import index_project, scan_files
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


async def _edges(graph_client, w: str) -> set[tuple[str, str, str, str | None, bool | None]]:
    """Every edge touching W or of W's view: (from, type, to, view, retarget)."""
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE a.project_name = $w OR c.project_name = $w OR r.view = $w "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, r.view AS view, r.retarget AS rt",
        {"w": w},
    )
    return {(r["a"], r["t"], r["c"], r["view"], r["rt"]) for r in rows}


async def _edge_props(graph_client, w: str) -> list[tuple[str, str, str, list]]:
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE a.project_name = $w OR c.project_name = $w OR r.view = $w "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, properties(r) AS props",
        {"w": w},
    )
    return sorted((r["a"], r["t"], r["c"], sorted(r["props"].items())) for r in rows)


async def _check(graph_client, w: str) -> None:
    await assert_isolated(graph_client, w)
    await assert_no_overlay_edge_into_shadow(graph_client, w)


async def _shadow(graph_client, w: str) -> set[str]:
    inputs = await graph_client.get_view_inputs(w)
    assert inputs is not None
    return set(inputs["shadow_paths"])


async def _world(tmp_path: Path, graph_client, event_bus, base: dict, lane: dict) -> dict[str, Any]:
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
        "settings": AtlasSettings(project_root=lane_root, embeddings=NO_EMBED),
    }
    await _index(world["base_settings"], graph_client, event_bus)
    await _index(world["settings"], graph_client, event_bus)
    (row,) = await graph_client.get_project_status(world["own"])
    assert row["n"]["mode"] == "overlay"
    return world


def _consumer(world: dict[str, Any], graph_client, event_bus) -> ASTConsumer:
    """A watcher's consumer for W: nothing the orchestrator registered survives (plan C5)."""
    graph_client.set_overlay(world["own"], None)
    return ASTConsumer(event_bus, graph_client, world["settings"], project_root=world["lane"])


def _events(world: dict[str, Any], *paths: str) -> list:
    return [
        FileChanged(path=p, change_type="modified", project_name=world["own"], project_root=str(world["lane"]))
        for p in paths
    ]


# ---------------------------------------------------------------------------
# Retargets (§1)
# ---------------------------------------------------------------------------

_RT_BASE: dict[str, str | bytes] = {
    "lib/__init__.py": "",
    "lib/core.py": "def compute():\n    return 1\n\n\ndef other():\n    return 2\n",
    "app.py": "from lib.core import compute\n\n\ndef run():\n    return compute()\n",
    "tests/test_core.py": "def test_compute():\n    assert True\n",
    "docs/guide.md": "# Guide\n\n## Usage\n\nCall `compute` to compute.\n",
    "wiki/n.md": "---\nid: n\nkind: note\nanchors: [lib/core.py]\n---\n\nAbout core.\n",
    "misc.py": "def misc():\n    return 0\n",
}
_RT_LANE: dict[str, str | bytes | None] = {
    "lib/core.py": "# edited in W\ndef compute():\n    return 10\n\n\ndef other():\n    return 2\n",
}


@pytest.fixture
async def rt(tmp_path: Path, graph_client, event_bus) -> dict[str, Any]:
    return await _world(tmp_path, graph_client, event_bus, _RT_BASE, _RT_LANE)


class TestRetarget:
    async def test_an_unchanged_base_caller_reaches_w_s_edited_function(self, rt, graph_client):
        """Every in-class base edge into lib/core.py, owned by a file W left unchanged, lands on
        W's twin -- the call, the import, the test, the doc mention, the note's anchor."""
        b, w = rt["base"], rt["own"]
        edges = await _edges(graph_client, w)
        twin = f"{w}:lib.core.compute"

        for a, t in (
            (f"{b}:app.run", "OVL_CALLS"),
            (f"{b}:app", "OVL_IMPORTS"),
            (f"{b}:tests.test_core.test_compute", "OVL_TESTS"),
        ):
            assert (a, t, twin, w, True) in edges, (a, t)
        mention = [e for e in edges if e[1] == "OVL_DOCUMENTS" and e[2] == twin and e[0].startswith(f"{b}:docs/")]
        assert mention, edges
        rows = await graph_client.execute(
            "MATCH (n {uid: $n})-[r:OVL_DOCUMENTS {link_type: 'anchor'}]->(m {uid: $m}) "
            "RETURN r.view AS v, r.retarget AS rt, r.stale AS stale, r.anchor_hash <> m.content_hash AS drift",
            {"n": f"{b}:note:n", "m": f"{w}:lib.core"},
        )
        # A comment line leaves the module's content_hash alone: not stale (the drift case is
        # test_a_retargeted_anchor_is_stale_when_w_s_twin_drifted).
        assert rows == [{"v": w, "rt": True, "stale": False, "drift": False}]
        # Nothing copied out of the shadowed file, and the base's own edges are untouched.
        assert not [e for e in edges if e[0].startswith(f"{b}:lib.core")], edges
        assert (
            await graph_client.execute(
                "MATCH (:Callable {uid: $a})-[r:CALLS]->(:Callable {uid: $c}) RETURN count(r) AS n",
                {"a": f"{b}:app.run", "c": f"{b}:lib.core.compute"},
            )
        ) == [{"n": 1}]
        await _check(graph_client, w)

    async def test_a_retargeted_anchor_is_stale_when_w_s_twin_drifted(self, tmp_path, graph_client, event_bus):
        """A base note anchored to a module W changed: the retarget carries the note's
        anchor_hash, so it is stale against W's twin -- the note was not written about W's code."""
        lane = {"lib/core.py": '"""Edited in W."""\n\n' + str(_RT_BASE["lib/core.py"])}
        world = await _world(tmp_path, graph_client, event_bus, _RT_BASE, lane)
        b, w = world["base"], world["own"]
        rows = await graph_client.execute(
            "MATCH (n {uid: $n})-[r:OVL_DOCUMENTS {link_type: 'anchor'}]->(m {uid: $m}) "
            "RETURN r.retarget AS rt, r.stale AS stale, r.anchor_hash <> m.content_hash AS drift",
            {"n": f"{b}:note:n", "m": f"{w}:lib.core"},
        )
        assert rows == [{"rt": True, "stale": True, "drift": True}]
        await _check(graph_client, w)

    async def test_the_view_reads_through_a_retarget_and_the_base_view_does_not(self, rt, graph_client):
        from code_atlas.server.analysis import blast_radius

        b, w = rt["base"], rt["own"]
        twin, hidden, run = f"{w}:lib.core.compute", f"{b}:lib.core.compute", f"{b}:app.run"
        view = await resolve_view(graph_client, w)
        callers = await blast_radius(graph_client, twin, direction="callers", max_depth=1, view=view)
        assert run in {a["uid"] for a in callers["affected"]}
        callees = await blast_radius(graph_client, run, direction="callees", max_depth=1, view=view)
        assert {a["uid"] for a in callees["affected"]} & {twin, hidden} == {twin}

        base_view = await resolve_view(graph_client, b)
        base_callees = await blast_radius(graph_client, run, direction="callees", max_depth=1, view=base_view)
        assert {a["uid"] for a in base_callees["affected"]} & {twin, hidden} == {hidden}

    async def test_a_second_run_leaves_the_retargets_as_they_were(self, rt, graph_client, event_bus):
        w = rt["own"]
        before = await _edge_props(graph_client, w)

        await _index(rt["settings"], graph_client, event_bus, full_reindex=True)

        assert await _edge_props(graph_client, w) == before
        await _check(graph_client, w)

    async def test_a_reverted_file_takes_its_retargets_with_it(self, rt, graph_client, event_bus):
        w = rt["own"]
        commit(rt["lane"], "revert core", {"lib/core.py": _RT_BASE["lib/core.py"]})

        await _index(rt["settings"], graph_client, event_bus)

        assert [e for e in await _edges(graph_client, w) if e[4]] == []
        await _check(graph_client, w)

    async def test_a_watch_mode_edit_retargets_without_a_final_flush(self, tmp_path, graph_client, event_bus):
        """C6, the incremental sweep: W first changes only misc.py; a watcher then sees an edit
        of lib/core.py. One consumer flush, no orchestrator run, and the base's caller reaches
        W's new copy."""
        world = await _world(tmp_path, graph_client, event_bus, _RT_BASE, {"misc.py": "def misc():\n    return 1\n"})
        b, w = world["base"], world["own"]
        assert not [e for e in await _edges(graph_client, w) if e[4]], "the control: no retarget yet"
        write_files(world["lane"], _RT_LANE)
        consumer = _consumer(world, graph_client, event_bus)

        await consumer.process_batch(_events(world, "lib/core.py"), "watch")

        assert (f"{b}:app.run", "OVL_CALLS", f"{w}:lib.core.compute", w, True) in await _edges(graph_client, w)
        await _check(graph_client, w)

    async def test_a_caller_file_w_reverts_gets_its_retarget_incrementally(self, tmp_path, graph_client, event_bus):
        """C6, the x side: W changes both the caller's file and the callee's. Reverting the
        caller's file makes the base's caller visible again, and its call into W's edited
        callee is retargeted in the same flush -- no orchestrator sweep."""
        lane = {**_RT_LANE, "app.py": "from lib.core import compute\n\n\ndef run():\n    return compute() + 1\n"}
        world = await _world(tmp_path, graph_client, event_bus, _RT_BASE, lane)
        b, w = world["base"], world["own"]
        assert (f"{w}:app.run", "CALLS", f"{w}:lib.core.compute", None, None) in await _edges(graph_client, w)
        write_files(world["lane"], {"app.py": _RT_BASE["app.py"]})
        consumer = _consumer(world, graph_client, event_bus)

        await consumer.process_batch(_events(world, "app.py"), "watch")

        edges = await _edges(graph_client, w)
        assert (f"{b}:app.run", "OVL_CALLS", f"{w}:lib.core.compute", w, True) in edges
        assert not [e for e in edges if e[0] == f"{w}:app.run"]
        await _check(graph_client, w)

    async def test_a_caller_file_w_starts_changing_drops_its_retarget(self, rt, graph_client, event_bus):
        """R1: the base caller's own file enters the shadow set in a watch flush; the retarget
        out of it would now leave a hidden node, and the same flush removes it."""
        b, w = rt["base"], rt["own"]
        write_files(rt["lane"], {"app.py": "from lib.core import compute\n\n\ndef run():\n    return compute() + 1\n"})
        consumer = _consumer(rt, graph_client, event_bus)

        await consumer.process_batch(_events(rt, "app.py"), "watch")

        edges = await _edges(graph_client, w)
        assert not [e for e in edges if e[0] == f"{b}:app.run"], edges
        assert (f"{w}:app.run", "CALLS", f"{w}:lib.core.compute", None, None) in edges
        await _check(graph_client, w)

    async def test_search_get_context_and_trace_path_read_through_a_retarget(self, rt, graph_client):
        """The retarget is what W's view reads, end to end: search finds W's twin and not the
        base copy it hides, get_context lists the base's unchanged caller among the twin's
        callers, and trace_path walks from that caller to the twin over the retarget. The base's
        view keeps its own edge to its own copy and never reaches W's."""
        from code_atlas.search.engine import SearchType, expand_context, hybrid_search
        from code_atlas.server.analysis import trace_path

        b, w = rt["base"], rt["own"]
        twin, hidden, run = f"{w}:lib.core.compute", f"{b}:lib.core.compute", f"{b}:app.run"
        view = await resolve_view(graph_client, w)

        found = await hybrid_search(
            graph_client,
            None,
            rt["settings"].search,
            "compute",
            view=view,
            search_types=[SearchType.GRAPH, SearchType.BM25],
            limit=20,
        )
        uids = {r.uid for r in found}
        assert twin in uids, uids
        assert hidden not in uids, uids
        ctx = await expand_context(graph_client, twin, view=view)
        assert ctx is not None
        assert run in {c.uid for c in ctx.callers}
        trace = await trace_path(graph_client, run, twin, max_depth=3, view=view)
        assert trace["found"], trace
        assert [(h["from"]["uid"], h["to"]["uid"], h.get("overlay", False)) for h in trace["hops"]] == [
            (run, twin, True)
        ]

        base_view = await resolve_view(graph_client, b)
        base_ctx = await expand_context(graph_client, hidden, view=base_view)
        assert base_ctx is not None
        assert run in {c.uid for c in base_ctx.callers}
        assert not (await trace_path(graph_client, run, twin, max_depth=3, view=base_view)).get("found")


# ---------------------------------------------------------------------------
# Citations, C31
# ---------------------------------------------------------------------------

_CITE_BASE: dict[str, str | bytes] = {
    "app.py": "# WHY: see ADR-0014\ndef run():\n    return 1\n",
    "wiki/adr/0014-cache.md": "# ADR-0014: Cache\n\nBody.\n",
    "wiki/notes/caching.md": "---\nid: caching\nkind: note\n---\n# ADR-0021: Caching\n\nBody.\n",
    "other.py": "# WHY: see ADR-0021\ndef other():\n    return 2\n",
}


class TestNestedCheckout:
    async def test_a_worktree_nested_in_w_s_directory_is_not_w_s_sibling(self, tmp_path, graph_client, event_bus):
        """C28 i moves a checkout's sibling overlays' edges along (a monorepo's sub-projects). A
        linked worktree created *inside* W's directory (``.claude/worktrees/x`` of a session
        running in W) is another checkout, not a sub-project: W starting to hold lib/core.py
        must leave X's call into the base's compute() alone -- X does not hold that file."""
        base = {**_RT_BASE, ".gitignore": "nested/\n"}
        world = await _world(tmp_path, graph_client, event_bus, base, {"misc.py": "def misc():\n    return 5\n"})
        b, w = world["base"], world["own"]
        x_root = add_worktree(world["repo"], world["lane"] / "nested" / "x", "x")
        commit(x_root, "x edits app", {"app.py": "# edited in X\n" + str(_RT_BASE["app.py"])})
        x = derive_project_name(x_root)
        await _index(AtlasSettings(project_root=x_root, embeddings=NO_EMBED), graph_client, event_bus)
        (row,) = await graph_client.get_project_status(x)
        assert row["n"]["mode"] == "overlay", "the control: X is an overlay of the same base"
        x_call = (f"{x}:app.run", "OVL_CALLS", f"{b}:lib.core.compute", x, None)
        assert x_call in await _edges(graph_client, x), "the control: X calls the base's compute()"

        commit(world["lane"], "W edits core", _RT_LANE)
        await _index(world["settings"], graph_client, event_bus)

        assert "lib/core.py" in await _shadow(graph_client, w)
        assert x_call in await _edges(graph_client, x)
        assert not [e for e in await _edges(graph_client, x) if w in (e[0].split(":")[0], e[2].split(":")[0])]
        await _check(graph_client, w)
        await _check(graph_client, x)


class TestCitations:
    async def test_a_base_citation_follows_w_s_edit_of_the_cited_adr(self, tmp_path, graph_client, event_bus):
        lane = {"wiki/adr/0014-cache.md": "# ADR-0014: Cache\n\nBody, revised in W.\n"}
        world = await _world(tmp_path, graph_client, event_bus, _CITE_BASE, lane)
        b, w = world["base"], world["own"]

        rows = await graph_client.execute(
            "MATCH (d)-[r:OVL_DOCUMENTS {link_type: 'citation'}]->(e {uid: $e}) "
            "RETURN d.uid AS d, r.view AS v, r.retarget AS rt, r.citation AS c",
            {"e": f"{b}:app.run"},
        )
        assert rows == [{"d": f"{w}:wiki/adr/0014-cache.md", "v": w, "rt": True, "c": "ADR-14"}]
        await _check(graph_client, w)

    async def test_a_retitled_document_takes_no_citation_it_no_longer_answers_to(
        self, tmp_path, graph_client, event_bus
    ):
        """Option (b) over (a): W renumbers the note wiki/notes/caching.md in place, so its path
        and uid (its slug) are the same while the key it answers to is not. other.py still cites
        ADR-0021, which nothing in W's checkout is any more."""
        lane = {"wiki/notes/caching.md": "---\nid: caching\nkind: note\n---\n# ADR-0022: Caching\n\nBody.\n"}
        world = await _world(tmp_path, graph_client, event_bus, _CITE_BASE, lane)
        b, w = world["base"], world["own"]
        base_rows = await graph_client.execute(
            "MATCH (d)-[r:DOCUMENTS {link_type: 'citation'}]->(e {uid: $e}) RETURN d.uid AS d",
            {"e": f"{b}:other.other"},
        )
        # The control: the base cites it, from a document whose twin exists in W -- so a
        # copy (option a) would have somewhere to land, and only re-resolving by key refuses.
        assert base_rows == [{"d": f"{b}:note:caching"}], base_rows
        assert await graph_client.execute("MATCH (d {uid: $d}) RETURN d.uid AS d", {"d": f"{w}:note:caching"}), (
            "the twin exists"
        )

        rows = await graph_client.execute(
            "MATCH (d)-[r:OVL_DOCUMENTS {link_type: 'citation'}]->(e {uid: $e}) WHERE r.view = $w RETURN d.uid AS d",
            {"e": f"{b}:other.other", "w": w},
        )
        assert rows == []
        await _check(graph_client, w)


# ---------------------------------------------------------------------------
# Re-pointing (C28 i) and packages (R3)
# ---------------------------------------------------------------------------

_PKG_BASE: dict[str, str | bytes] = {
    "pkg/__init__.py": "",
    "pkg/sub/__init__.py": "",
    "pkg/sub/mod.py": "def f():\n    return 1\n",
}


class TestPackages:
    async def test_a_watch_mode_edit_of_a_parent_init_keeps_hook_b_s_bridge(self, tmp_path, graph_client, event_bus):
        """R3: W edited pkg/sub/__init__.py and has no Package twin of pkg, so its pkg.sub hangs
        off the base's pkg by Hook B's bridge. A watch-mode edit of pkg/__init__.py puts that
        package's file in the shadow set; the bridge is CONTAINS, which is Hook B's and is never
        re-pointed -- it stays."""
        lane = {"pkg/sub/__init__.py": "X = 1\n"}
        world = await _world(tmp_path, graph_client, event_bus, _PKG_BASE, lane)
        b, w = world["base"], world["own"]
        bridge = (f"{b}:pkg", "OVL_CONTAINS", f"{w}:pkg.sub", w, None)
        assert bridge in await _edges(graph_client, w), "the control"
        write_files(world["lane"], {"pkg/__init__.py": "Y = 1\n"})
        consumer = _consumer(world, graph_client, event_bus)

        await consumer.process_batch(_events(world, "pkg/__init__.py"), "watch")

        assert "pkg/__init__.py" in await _shadow(graph_client, w)
        assert bridge in await _edges(graph_client, w)

    async def test_a_w_edit_of_a_parent_init_keeps_its_unchanged_children_in_w_s_view(
        self, tmp_path, graph_client, event_bus
    ):
        """C1, the one out-edge case: W edits pkg/__init__.py, so its pkg is a Package twin and
        the base's pkg is hidden. The twin reaches the sub-package W left alone by OVL_CONTAINS,
        W's package diagram shows it under W's pkg, and a second run leaves it as it was."""
        from code_atlas.server.analysis import generate_diagram

        world = await _world(tmp_path, graph_client, event_bus, _PKG_BASE, {"pkg/__init__.py": "Y = 1\n"})
        b, w = world["base"], world["own"]

        assert (f"{w}:pkg", "OVL_CONTAINS", f"{b}:pkg.sub", w, None) in await _edges(graph_client, w)
        view = await resolve_view(graph_client, w)
        diagram = await generate_diagram(graph_client, "packages", w, view=view)
        assert "error" not in diagram, diagram
        assert diagram["node_count"] == 2, diagram
        assert "--> pkg_sub_" in diagram["mermaid"], diagram
        await _check(graph_client, w)

        before = await _edge_props(graph_client, w)
        await _index(world["settings"], graph_client, event_bus, full_reindex=True)
        assert await _edge_props(graph_client, w) == before

    async def test_a_package_twin_bridges_a_sub_package_main_added_later(self, tmp_path, graph_client, event_bus):
        """Design test 18: main adds pkg/extra/ after W's first index, and W merges main. W's
        catch-up holds no copy of the new package (its bytes equal main's), and W's pkg twin
        reaches it like any other child it left alone."""
        world = await _world(tmp_path, graph_client, event_bus, _PKG_BASE, {"pkg/__init__.py": "Y = 1\n"})
        b, w = world["base"], world["own"]
        commit(world["repo"], "add extra", {"pkg/extra/__init__.py": "", "pkg/extra/e.py": "def e():\n    return 3\n"})
        await _index(world["base_settings"], graph_client, event_bus)
        git(world["lane"], "merge", "--no-edit", "main")

        await _index(world["settings"], graph_client, event_bus)

        assert not {"pkg/extra/__init__.py", "pkg/extra/e.py"} & await _shadow(graph_client, w)
        edges = await _edges(graph_client, w)
        assert (f"{w}:pkg", "OVL_CONTAINS", f"{b}:pkg.extra", w, None) in edges, sorted(edges)
        assert (f"{w}:pkg", "OVL_CONTAINS", f"{b}:pkg.sub", w, None) in edges
        await _check(graph_client, w)


# ---------------------------------------------------------------------------
# A first index over several flushes (C28 ii)
# ---------------------------------------------------------------------------


class TestMultiFlushFirstIndex:
    async def test_an_import_of_a_name_w_removed_is_not_linked_to_the_hidden_base_copy(
        self, tmp_path, graph_client, event_bus
    ):
        """app.py resolves in an earlier flush than lib/old.py, which W changed to drop
        helper(). Linked then, its import would land on the base's helper -- which the next
        flush hides, and which has no twin to move onto. Deferred, it resolves once W's own
        lib/old.py exists, as a full copy does: to the module, by the prefix fallback."""
        repo = make_repo(tmp_path / "proj", {"lib/__init__.py": "", "lib/old.py": "def helper():\n    return 1\n"})
        lane = add_worktree(repo, tmp_path / "lane", "lane")
        commit(
            lane,
            "move helper",
            {
                "lib/old.py": "def other():\n    return 1\n",
                "app.py": "from lib.old import helper\n\n\ndef run():\n    return helper()\n",
            },
        )
        await graph_client.ensure_schema()
        b, w = repo.name, derive_project_name(lane)
        settings = AtlasSettings(project_root=lane, embeddings=NO_EMBED)
        await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
        files = scan_files(lane, settings, None)
        await orchestrator._prepare_overlay(settings, graph_client, w, lane, files, base=b, reason="test")
        assert graph_client.overlay_context(w).pending == {"lib/old.py", "app.py"}
        consumer = ASTConsumer(event_bus, graph_client, settings, project_root=lane)
        world = {"own": w, "lane": lane}

        await consumer.process_batch(_events(world, "app.py"), "first")  # flushes: one batch is due
        await consumer.process_batch(_events(world, "lib/old.py"), "second")
        await consumer._flush_deferred_resolution(final=True)

        edges = await _edges(graph_client, w)
        assert (f"{w}:app", "IMPORTS", f"{w}:lib.old", None, None) in edges, edges
        assert not [e for e in edges if e[2] == f"{b}:lib.old.helper"], edges
        await _check(graph_client, w)

    async def test_a_function_w_moves_to_a_later_file_keeps_its_callers(self, tmp_path, graph_client, event_bus):
        """Design test 3: W moves helper() from lib/old.py to a new lib/new.py. app.py resolves
        first, while the only helper in sight is the base's copy in lib/old.py -- which the next
        flush hides, with no twin to move onto. Deferred, the call waits for W's lib/new.py
        and lands there, as in a full copy."""
        repo = make_repo(tmp_path / "proj", {"lib/__init__.py": "", "lib/old.py": "def helper():\n    return 1\n"})
        lane = add_worktree(repo, tmp_path / "lane", "lane")
        commit(
            lane,
            "move helper",
            {
                "lib/old.py": "def other():\n    return 1\n",
                "lib/new.py": "def helper():\n    return 1\n",
                "app.py": "from lib.new import helper\n\n\ndef run():\n    return helper()\n",
            },
        )
        await graph_client.ensure_schema()
        b, w = repo.name, derive_project_name(lane)
        settings = AtlasSettings(project_root=lane, embeddings=NO_EMBED)
        await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
        files = scan_files(lane, settings, None)
        await orchestrator._prepare_overlay(settings, graph_client, w, lane, files, base=b, reason="test")
        consumer = ASTConsumer(event_bus, graph_client, settings, project_root=lane)
        world = {"own": w, "lane": lane}

        await consumer.process_batch(_events(world, "app.py"), "first")
        await consumer.process_batch(_events(world, "lib/new.py", "lib/old.py"), "second")
        await consumer._flush_deferred_resolution(final=True)

        edges = await _edges(graph_client, w)
        assert (f"{w}:app.run", "CALLS", f"{w}:lib.new.helper", None, None) in edges, sorted(edges)
        assert not [e for e in edges if e[2] == f"{b}:lib.old.helper"], edges
        await _check(graph_client, w)

    async def test_a_first_index_over_many_flushes_links_nothing_into_what_it_hides(
        self, tmp_path, graph_client, event_bus, monkeypatch
    ):
        """C28 ii at scale (the real-worktree run found 461 of 4076 overlay edges pointing at
        nodes the overlay itself hid). W edits every module and adds a caller of each, and its
        first index runs a file per batch, so every caller resolves before the module it calls is
        parsed. None of W's edges points into a base copy it hides; each call lands on W's own
        function, or -- where W removed it -- on nothing."""
        n, half = 12, 6
        base: dict[str, str | bytes] = {"lib/__init__.py": ""}
        base |= {f"lib/m{i}.py": f"def f{i}():\n    return {i}\n" for i in range(n)}
        lane: dict[str, str | bytes | None] = {
            f"lib/m{i}.py": (
                f"# edited in W\ndef f{i}():\n    return {i}\n" if i < half else f"def g{i}():\n    return 0\n"
            )
            for i in range(n)
        }
        lane |= {f"c{i}.py": f"from lib.m{i} import f{i}\n\n\ndef call{i}():\n    return f{i}()\n" for i in range(n)}
        repo = make_repo(tmp_path / "proj", base)
        lane_root = add_worktree(repo, tmp_path / "lane", "lane")
        commit(lane_root, "lane edits", lane)
        await graph_client.ensure_schema()
        b, w = repo.name, derive_project_name(lane_root)
        settings = AtlasSettings(project_root=lane_root, embeddings=NO_EMBED)
        await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
        batches = _one_file_batches(monkeypatch)

        await _index(settings, graph_client, event_bus)

        assert len(batches) >= 2 * n, "the control: one file per batch"
        edges = await _edges(graph_client, w)
        for i in range(half):
            assert (f"{w}:c{i}.call{i}", "CALLS", f"{w}:lib.m{i}.f{i}", None, None) in edges, (i, sorted(edges))
        for i in range(half, n):
            assert not [e for e in edges if e[2] == f"{b}:lib.m{i}.f{i}"], (i, sorted(edges))
        await _check(graph_client, w)

        before = await _edge_props(graph_client, w)
        await _index(settings, graph_client, event_bus, full_reindex=True)
        assert await _edge_props(graph_client, w) == before

    async def test_a_first_index_replays_a_project_wide_call_once_w_adds_a_second_candidate(
        self, tmp_path, graph_client, event_bus, monkeypatch
    ):
        """Design test 4 (T4, §3.3): W's new caller.py resolves ``c.read()`` project-wide in an
        earlier flush than engine.py, where W adds a second ``read``. A full index replays such
        answers at its final flush; an overlay's first index -- a delta run building its whole
        content from nothing -- must too, or the call reaches only the base's ``read``."""
        lane = {**_AMBIG_CALL_LANE, "caller.py": "def main2(c):\n    return c.read()\n"}
        repo = make_repo(tmp_path / "proj", _AMBIG_CALL_BASE)
        lane_root = add_worktree(repo, tmp_path / "lane", "lane")
        commit(lane_root, "lane edits", lane)
        await graph_client.ensure_schema()
        b, w = repo.name, derive_project_name(lane_root)
        await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
        batches = _one_file_batches(monkeypatch)
        real_publish = orchestrator._publish_events

        async def caller_first(bus, mode, files, decision, **kwargs):
            # The decision's paths are sets, so the stream order is otherwise arbitrary.
            def order(paths):
                return sorted(paths, key=lambda p: (p != "caller.py", p))

            decision = dataclasses.replace(
                decision, files_added=order(decision.files_added), files_modified=order(decision.files_modified)
            )
            return await real_publish(bus, mode, files, decision, **kwargs)

        monkeypatch.setattr(orchestrator, "_publish_events", caller_first)

        await _index(AtlasSettings(project_root=lane_root, embeddings=NO_EMBED), graph_client, event_bus)

        assert [p for batch in batches for p in batch] == ["caller.py", "engine.py"], "the control: caller first"
        assert await _calls_from(graph_client, f"{w}:caller.main2") == {
            f"{b}:lib.a.Reader.read",
            f"{w}:engine._Checkouts.read",
        }
        await _check(graph_client, w)

    async def test_the_detectors_see_the_batch_s_own_files_hidden(self, tmp_path, graph_client, event_bus, monkeypatch):
        """C29, on its own: the shadow set is written right after a batch's upsert, so the
        graph-querying detectors that follow already read W's copy of every file the batch
        parsed. (Written later, the flush's re-point repairs the edges a detector wrote onto a
        base copy -- which is why only this intermediate state pins the position.)"""
        from code_atlas.indexing import consumers as consumers_mod

        repo = make_repo(
            tmp_path / "proj",
            {"lib/__init__.py": "", "lib/shape.py": "class Shape:\n    def area(self):\n        return 0\n"},
        )
        lane = add_worktree(repo, tmp_path / "lane", "lane")
        commit(
            lane,
            "drop Shape.area, subclass it",
            {
                "lib/shape.py": "class Shape:\n    pass\n",
                "lib/square.py": (
                    "from lib.shape import Shape\n\n\nclass Square(Shape):\n    def area(self):\n        return 1\n"
                ),
            },
        )
        await graph_client.ensure_schema()
        w = derive_project_name(lane)
        await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
        seen: list[tuple[str, set[str]]] = []
        real = consumers_mod.run_detectors

        async def spy(detectors, parsed_file, project_name, graph):
            if project_name == w:
                inputs = await graph.get_view_inputs(w)
                seen.append((parsed_file.file_path, set((inputs or {}).get("shadow_paths") or ())))
            return await real(detectors, parsed_file, project_name, graph)

        monkeypatch.setattr(consumers_mod, "run_detectors", spy)

        await _index(AtlasSettings(project_root=lane, embeddings=NO_EMBED), graph_client, event_bus)

        assert {fp for fp, _ in seen} == {"lib/shape.py", "lib/square.py"}, seen
        for fp, shadow in seen:
            assert {"lib/shape.py", "lib/square.py"} <= shadow, (fp, shadow)
        await _check(graph_client, w)

    async def test_a_pending_path_never_parsed_holds_its_callers_back_only_until_the_final_flush(
        self, tmp_path, graph_client, event_bus
    ):
        """R11: a path the run meant to parse and never did (unreadable, redelivered, timed out)
        defers the calls into its base copy while it is pending; the final flush resolves them
        with nothing pending -- against the base copy, which W never came to hide -- rather than
        leave them unresolved behind a file hash the gate will never let through again."""
        repo = make_repo(tmp_path / "proj", {"lib/__init__.py": "", "lib/old.py": "def helper():\n    return 1\n"})
        lane = add_worktree(repo, tmp_path / "lane", "lane")
        commit(
            lane,
            "edit",
            {
                "lib/old.py": "# edited in W\ndef helper():\n    return 1\n",
                "app.py": "from lib.old import helper\n\n\ndef run():\n    return helper()\n",
            },
        )
        await graph_client.ensure_schema()
        b, w = repo.name, derive_project_name(lane)
        settings = AtlasSettings(project_root=lane, embeddings=NO_EMBED)
        await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
        files = scan_files(lane, settings, None)
        await orchestrator._prepare_overlay(settings, graph_client, w, lane, files, base=b, reason="test")
        consumer = ASTConsumer(event_bus, graph_client, settings, project_root=lane)
        world = {"own": w, "lane": lane}

        await consumer.process_batch(_events(world, "app.py"), "first")
        assert graph_client.overlay_context(w).pending == {"lib/old.py"}
        assert not [e for e in await _edges(graph_client, w) if e[0] == f"{w}:app.run"], "deferred while pending"

        await consumer._flush_deferred_resolution(final=True)

        assert "lib/old.py" not in await _shadow(graph_client, w)
        assert (f"{w}:app.run", "OVL_CALLS", f"{b}:lib.old.helper", w, None) in await _edges(graph_client, w)
        await _check(graph_client, w)


def _one_file_batches(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """From here on, every AST consumer an index run builds takes one file per batch, so an
    overlay's first index spans a flush per file; returns the batches, as they are processed."""
    batches: list[list[str]] = []

    class _OneFile(ASTConsumer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["policy"] = BatchPolicy(time_window_s=0.05, max_batch_size=1)
            super().__init__(*args, **kwargs)

        async def process_batch(self, events: list, batch_id: str) -> set[str]:
            batches.append([e.path for e in events if isinstance(e, FileChanged)])
            return await super().process_batch(events, batch_id)

    monkeypatch.setattr(orchestrator, "ASTConsumer", _OneFile)
    return batches


# ---------------------------------------------------------------------------
# Phase 2 pins: what a full copy resolves and an overlay does not yet
# ---------------------------------------------------------------------------


async def _pair(tmp_path: Path, graph_client, event_bus, base: dict, lane: dict) -> dict[str, Any]:
    """*base* in full, its overlay worktree carrying *lane*, and a second worktree carrying the
    same edits indexed in full (its own extraction settings): the control a pin is held to."""
    repo = make_repo(tmp_path / "proj", base)
    lane_root = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane_root, "lane edits", lane)
    full_root = add_worktree(repo, tmp_path / "full", "full")
    commit(full_root, "lane edits", lane)
    write_files(full_root, {"atlas.toml": "[index]\nmax_source_chars = 123456\n"})
    await graph_client.ensure_schema()
    await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
    await _index(AtlasSettings(project_root=lane_root, embeddings=NO_EMBED), graph_client, event_bus)
    await _index(AtlasSettings(project_root=full_root, embeddings=NO_EMBED), graph_client, event_bus)
    w, f = derive_project_name(lane_root), derive_project_name(full_root)
    modes = {p: (await graph_client.get_project_status(p))[0]["n"]["mode"] for p in (w, f)}
    assert modes == {w: "overlay", f: "full"}
    return {"base": repo.name, "own": w, "full": f}


_AMBIG_CALL_BASE: dict[str, str | bytes] = {
    "hooks.py": "def main(c):\n    return c.read()\n",
    "lib/__init__.py": "",
    "lib/a.py": "class Reader:\n    def read(self):\n        return 1\n",
    "engine.py": "def run():\n    return 0\n",
}
_AMBIG_CALL_LANE: dict[str, str | bytes | None] = {
    "engine.py": "class _Checkouts:\n    def read(self):\n        return 2\n\n\ndef run():\n    return 0\n",
}
_AMBIG_DOC_BASE: dict[str, str | bytes] = {
    "lib/__init__.py": "",
    "lib/io.py": "def load():\n    return 1\n",
    "docs/guide.md": "# Guide\n\n## Usage\n\nCall `load` to read.\n",
}
_AMBIG_DOC_LANE: dict[str, str | bytes | None] = {"lib/other.py": "def load():\n    return 2\n"}
_CITE_NEW_BASE: dict[str, str | bytes] = {"app.py": "# WHY: see ADR-0099\ndef run():\n    return 1\n"}
_CITE_NEW_LANE: dict[str, str | bytes | None] = {"wiki/adr/0099-x.md": "# ADR-0099: X\n\nBody.\n"}
_CONFORM_BASE: dict[str, str | bytes] = {
    "lib/__init__.py": "",
    "lib/proto.py": (
        "from typing import Protocol\n\n\n"
        "class Sink(Protocol):\n    def write(self) -> None: ...\n\n    def flush(self) -> None: ...\n"
    ),
    "lib/writer.py": "class FileWriter:\n    def write(self) -> None:\n        pass\n",
}
_CONFORM_LANE: dict[str, str | bytes | None] = {
    "lib/proto.py": "from typing import Protocol\n\n\nclass Sink(Protocol):\n    def write(self) -> None: ...\n",
}


async def _calls_from(graph_client, src: str) -> set[str]:
    rows = await graph_client.execute("MATCH (a {uid: $a})-[r:CALLS|OVL_CALLS]->(c) RETURN c.uid AS c", {"a": src})
    return {r["c"] for r in rows}


async def _cites_of(graph_client, entity: str) -> set[str]:
    rows = await graph_client.execute(
        "MATCH (d)-[r:DOCUMENTS|OVL_DOCUMENTS {link_type: 'citation'}]->(e {uid: $e}) RETURN d.uid AS d",
        {"e": entity},
    )
    return {r["d"] for r in rows}


async def _guide_links(graph_client, project: str, view_of: str) -> set[str]:
    """What docs/guide.md's sections link to, read through *view_of*'s view."""
    from code_atlas.search.engine import expand_context

    view = await resolve_view(graph_client, view_of)
    rows = await graph_client.execute(
        "MATCH (n:Callable {project_name: $p, name: 'load'}) RETURN n.uid AS u", {"p": project}
    )
    out: set[str] = set()
    for r in rows:
        ctx = await expand_context(graph_client, r["u"], view=view)
        if ctx is not None and any("guide.md" in d.uid for d in ctx.docs):
            out.add(r["u"])
    return out


async def _implements(graph_client, src: str) -> set[str]:
    rows = await graph_client.execute(
        "MATCH (a {uid: $a})-[r:IMPLEMENTS|OVL_IMPLEMENTS]->(p) RETURN p.uid AS p", {"a": src}
    )
    return {r["p"] for r in rows}


class TestPhase2Controls:
    """The full-copy half of each Phase 2 pin below: the edge the pin asks the overlay for
    really exists in a full copy of the same checkout."""

    async def test_a_full_copy_calls_both_reads(self, tmp_path, graph_client, event_bus):
        p = await _pair(tmp_path, graph_client, event_bus, _AMBIG_CALL_BASE, _AMBIG_CALL_LANE)
        f = p["full"]
        assert await _calls_from(graph_client, f"{f}:hooks.main") >= {
            f"{f}:lib.a.Reader.read",
            f"{f}:engine._Checkouts.read",
        }

    async def test_a_full_copy_refuses_the_ambiguous_mention(self, tmp_path, graph_client, event_bus):
        p = await _pair(tmp_path, graph_client, event_bus, _AMBIG_DOC_BASE, _AMBIG_DOC_LANE)
        b, f = p["base"], p["full"]
        assert await _guide_links(graph_client, b, b) == {f"{b}:lib.io.load"}, "the base links its unique load"
        assert await _guide_links(graph_client, f, f) == set()

    async def test_a_full_copy_links_the_new_adr(self, tmp_path, graph_client, event_bus):
        p = await _pair(tmp_path, graph_client, event_bus, _CITE_NEW_BASE, _CITE_NEW_LANE)
        f = p["full"]
        assert await _cites_of(graph_client, f"{f}:app.run") == {f"{f}:wiki/adr/0099-x.md"}

    async def test_a_full_copy_finds_the_base_class_conforming_to_the_narrowed_protocol(
        self, tmp_path, graph_client, event_bus
    ):
        p = await _pair(tmp_path, graph_client, event_bus, _CONFORM_BASE, _CONFORM_LANE)
        b, f = p["base"], p["full"]
        assert await _implements(graph_client, f"{b}:lib.writer.FileWriter") == set(), "not in the base"
        assert await _implements(graph_client, f"{f}:lib.writer.FileWriter") == {f"{f}:lib.proto.Sink"}


class TestPhase2Pins:
    @pytest.mark.xfail(
        strict=True,
        reason="Phase 2: a base call an overlay makes ambiguous -- W adds a second `read` -- keeps only "
        "its base edge; the overlay resolves no base caller (plan PR9 item 10)",
    )
    async def test_phase2_a_base_call_w_makes_ambiguous_reaches_both_candidates(
        self, tmp_path, graph_client, event_bus
    ):
        p = await _pair(tmp_path, graph_client, event_bus, _AMBIG_CALL_BASE, _AMBIG_CALL_LANE)
        b, w = p["base"], p["own"]
        assert f"{w}:engine._Checkouts.read" in await _calls_from(graph_client, f"{b}:hooks.main")

    @pytest.mark.xfail(
        strict=True,
        reason="Phase 2: a base doc mention an overlay makes ambiguous -- W adds a second `load` -- is "
        "still linked in W's view; a full copy refuses it (plan PR9 item 10)",
    )
    async def test_phase2_a_base_doc_mention_w_makes_ambiguous_is_refused(self, tmp_path, graph_client, event_bus):
        p = await _pair(tmp_path, graph_client, event_bus, _AMBIG_DOC_BASE, _AMBIG_DOC_LANE)
        b, w = p["base"], p["own"]
        assert await _guide_links(graph_client, b, w) == set()

    @pytest.mark.xfail(
        strict=True,
        reason="Phase 2: an unresolved base citation that a new ADR in the overlay satisfies stays "
        "unresolved in W's view; only a base citation EDGE is ever retargeted (plan PR9 item 10)",
    )
    async def test_phase2_a_new_adr_in_w_satisfies_a_base_citation(self, tmp_path, graph_client, event_bus):
        p = await _pair(tmp_path, graph_client, event_bus, _CITE_NEW_BASE, _CITE_NEW_LANE)
        b, w = p["base"], p["own"]
        assert await _cites_of(graph_client, f"{b}:app.run") == {f"{w}:wiki/adr/0099-x.md"}

    @pytest.mark.xfail(
        strict=True,
        reason="Phase 2 (R6): an unchanged base class's conformance to a Protocol the overlay changed is "
        "not computed -- overlay conformance covers W's own classes only (_resolve_overlay_conformance)",
    )
    async def test_phase2_a_base_class_conforming_to_a_protocol_w_narrowed(self, tmp_path, graph_client, event_bus):
        p = await _pair(tmp_path, graph_client, event_bus, _CONFORM_BASE, _CONFORM_LANE)
        b, w = p["base"], p["own"]
        assert await _implements(graph_client, f"{b}:lib.writer.FileWriter") == {f"{w}:lib.proto.Sink"}
