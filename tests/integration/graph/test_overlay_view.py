"""Search, get_node and context reads in an overlay view, on a seeded graph (ADR-0057, plan PR2).

No indexing: the overlay shape is written by hand, so each test states exactly which rows a
view must show. The repository ``tb`` has two worktree overlays on it:

- ``tb@br`` changed ``mod.py`` (its own ``target_fn``), so ``tb|mod.py`` is shadowed in its view;
- ``tb@other`` changed ``caller.py`` and calls ``target_fn`` over an ``OVL_CALLS`` edge of its own;
- ``tb@full``, a full-mode worktree of the same repository, and ``lib``, another repository.

``tb@br`` also shadows ``pkg/__init__.py``, so the base Package hides behind its twin. ``util.py``
is unshadowed everywhere: ``top`` calls through an EnvVar on ``mod.py`` (D4), through the shadowed
``helper`` and through ``nofile`` (no ``file_path``, T13) to one leaf each. A CALLS edge into an
EnvVar is not one the indexer writes; it puts the label test on a traversal path (plan C23).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from code_atlas.graph.protocol import View
from code_atlas.search.engine import expand_context, resolve_view

if TYPE_CHECKING:
    from code_atlas.graph.client import GraphClient

pytestmark = [pytest.mark.integration]

B, W, W2, FULL = "tb", "tb@br", "tb@other", "tb@full"

_PROJECTS = [
    {"uid": B, "mode": "full", "root_path": "/r/tb", "content_epoch": 3, "base_generation": 2},
    {
        "uid": W,
        "mode": "overlay",
        "base_project": B,
        "shadow_paths": ["mod.py", "pkg/__init__.py"],
        "main_root": "/r/tb",
        "overlay_generation": 1,
        "base_epoch_seen": 3,
        "base_generation_seen": 2,
    },
    {"uid": W2, "mode": "overlay", "base_project": B, "shadow_paths": ["caller.py"], "main_root": "/r/tb"},
    {"uid": FULL, "mode": "full", "main_root": "/r/tb"},
    {"uid": "lib", "mode": "full", "root_path": "/r/lib"},
]

# Each node: its label, uid, project, file_path, name and docstring.
_NODES = [
    ("Module", "tb:mod", B, "mod.py", "mod", "base module"),
    ("Callable", "tb:mod.target_fn", B, "mod.py", "target_fn", ""),
    ("Callable", "tb:mod.helper", B, "mod.py", "helper", ""),
    ("Module", "tb:caller", B, "caller.py", "caller", ""),
    ("Callable", "tb:caller.run", B, "caller.py", "run", ""),
    ("Callable", "tb:nofile", B, None, "nofile", ""),
    ("ResourceFile", "tb:res:mod.py", B, "mod.py", "settings_res", ""),
    ("Note", "tb:note:why", B, "wiki/why.md", "why", "why target_fn"),
    ("Module", "tb@br:mod", W, "mod.py", "mod", "worktree module"),
    ("Callable", "tb@br:mod.target_fn", W, "mod.py", "target_fn", ""),
    ("Callable", "tb@br:mod.helper", W, "mod.py", "helper", ""),
    ("Module", "tb@other:caller", W2, "caller.py", "caller", ""),
    ("Callable", "tb@other:caller.run2", W2, "caller.py", "run2", ""),
    ("Callable", "tb@full:mod.target_fn", FULL, "mod.py", "target_fn", ""),
    ("Package", "tb:pkg", B, "pkg/__init__.py", "pkg", "base package"),
    ("Package", "tb@br:pkg", W, "pkg/__init__.py", "pkg", "worktree package"),
    ("EnvVar", "tb:env:SECRET", B, "mod.py", "SECRET", ""),
    ("Callable", "tb:util.top", B, "util.py", "top", ""),
    ("Callable", "tb:util.leaf1", B, "util.py", "leaf1", ""),
    ("Callable", "tb:util.leaf2", B, "util.py", "leaf2", ""),
    ("Callable", "tb:util.leaf3", B, "util.py", "leaf3", ""),
    ("Callable", "tb:util.other", B, "util.py", "other", ""),
]

# Each edge: its type, both endpoint uids, and the view of an OVL_ edge.
_EDGES = [
    ("DEFINES", "tb:mod", "tb:mod.target_fn", None),
    ("DEFINES", "tb:mod", "tb:mod.helper", None),
    ("DEFINES", "tb:caller", "tb:caller.run", None),
    ("CALLS", "tb:caller.run", "tb:mod.target_fn", None),
    ("DOCUMENTS", "tb:note:why", "tb:mod.target_fn", None),
    ("DEFINES", "tb@br:mod", "tb@br:mod.target_fn", None),
    ("DEFINES", "tb@br:mod", "tb@br:mod.helper", None),
    # The unchanged base caller, retargeted into W's twin, and W's own citation of it.
    ("OVL_CALLS", "tb:caller.run", "tb@br:mod.target_fn", W),
    ("OVL_DOCUMENTS", "tb:note:why", "tb@br:mod.target_fn", W),
    ("DEFINES", "tb@other:caller", "tb@other:caller.run2", None),
    ("OVL_CALLS", "tb@other:caller.run2", "tb:mod.target_fn", W2),
    ("CALLS", "tb:util.top", "tb:env:SECRET", None),
    ("CALLS", "tb:env:SECRET", "tb:util.leaf1", None),
    ("CALLS", "tb:util.top", "tb:mod.helper", None),
    ("CALLS", "tb:mod.helper", "tb:util.leaf2", None),
    ("CALLS", "tb:util.top", "tb:nofile", None),
    ("CALLS", "tb:nofile", "tb:util.leaf3", None),
    # W's retarget of the shadowed helper; W2's own call between two base nodes.
    ("OVL_CALLS", "tb:util.top", "tb@br:mod.helper", W),
    ("OVL_CALLS", "tb:util.top", "tb:util.other", W2),
]


async def _seed(graph: GraphClient) -> None:
    await graph.execute_write(
        "UNWIND $rows AS row CREATE (p:Project:Entity) SET p = row, p.name = row.uid, p.project_name = row.uid",
        {"rows": _PROJECTS},
    )
    for label, uid, project, file_path, name, doc in _NODES:
        await graph.execute_write(
            f"CREATE (n:{label}:Entity {{uid: $uid, project_name: $p, file_path: $f, name: $name, "
            "qualified_name: $qn, docstring: $doc})",
            {"uid": uid, "p": project, "f": file_path, "name": name, "qn": uid.split(":", 1)[1], "doc": doc},
        )
    for rel, a, b, view in _EDGES:
        props = "{view: $view, retarget: true}" if view else ""
        await graph.execute_write(
            f"MATCH (a {{uid: $a}}), (b {{uid: $b}}) CREATE (a)-[:{rel} {props}]->(b)", {"a": a, "b": b, "view": view}
        )


@pytest.fixture
async def world(graph_client: GraphClient) -> GraphClient:
    await graph_client.ensure_schema()
    await _seed(graph_client)
    return graph_client


def _uids(rows: list[dict]) -> list[str]:
    return sorted((r.get("node") or r["n"])["uid"] for r in rows)


class TestResolveView:
    async def test_an_overlay_project_reads_through_its_base(self, world):
        view = await resolve_view(world, W)
        assert view.view == W
        assert view.projects == (W, B)
        assert view.code_projects == (W, B)
        assert dict(view.shadow) == {"tb|mod.py": True, "tb|pkg/__init__.py": True}
        assert dict(view.twins) == {B: W}
        # Every other worktree of the repository, full or overlay (plan C4); not other repositories.
        assert set(view.hidden) == {W2, FULL}

    async def test_the_base_hides_overlays_and_nothing_else(self, world):
        view = await resolve_view(world, B)
        assert not view.is_overlay
        assert view.projects == (B,)
        assert set(view.hidden) == {W, W2}

    async def test_a_cached_overlay_view_is_reused_until_the_overlay_changes(self, world):
        cache: dict = {}
        first = await resolve_view(world, W, cache=cache)
        assert await resolve_view(world, W, cache=cache) is first
        await world.set_overlay_state(W, mode="overlay", mode_reason="", base_project=B, shadow_paths=["caller.py"])
        moved = await resolve_view(world, W, cache=cache)
        assert dict(moved.shadow) == {"tb|caller.py": True}

    async def test_a_new_worktree_of_the_repository_invalidates_the_cached_view(self, world):
        """C4: the cache key carries the repository's worktree set, not only W's own state."""
        cache: dict = {}
        first = await resolve_view(world, W, cache=cache)
        await world.execute_write(
            "CREATE (:Project:Entity {uid: 'tb@new', name: 'tb@new', project_name: 'tb@new', main_root: '/r/tb'})"
        )
        moved = await resolve_view(world, W, cache=cache)
        assert moved is not first
        assert "tb@new" in moved.hidden

    async def test_status_never_carries_the_shadow_set_and_view_inputs_do(self, world):
        (row,) = await world.get_project_status(W)
        assert "shadow_paths" not in row["n"]
        assert row["n"]["mode"] == "overlay"
        inputs = await world.get_view_inputs(W)
        assert inputs is not None
        assert inputs["shadow_paths"] == ["mod.py", "pkg/__init__.py"]
        assert inputs["base_project"] == B
        assert inputs["overlay_generation"] == 1
        assert (inputs["base_epoch_seen"], inputs["base_generation_seen"]) == (3, 2)
        assert (inputs["base_content_epoch"], inputs["base_generation"]) == (3, 2)
        base = await world.get_view_inputs(B)
        assert base is not None
        assert base["mode"] == "full"
        assert base["shadow_paths"] == []
        assert base["base_content_epoch"] is None
        assert await world.get_view_inputs("nope") is None


class TestGetNode:
    async def test_each_view_sees_one_target_fn(self, world):
        """T4: a sibling's rows never show; T3: main sees only its own, though overlays exist."""
        cases = (
            (W, ["tb@br:mod.target_fn"]),
            (W2, ["tb:mod.target_fn"]),
            # Main's base view: its own and the full worktree's (as today), never an overlay's.
            (B, ["tb:mod.target_fn", "tb@full:mod.target_fn"]),
        )
        for project, expected in cases:
            view = await resolve_view(world, project)
            rows = await world.get_node_exact_matches("target_fn", "", 10, view=view)
            assert _uids(rows) == expected, project

    async def test_partial_matches_drop_shadowed_rows(self, world):
        view = await resolve_view(world, W)
        rows = await world.get_node_partial_matches("helper", "", 10, view=view)
        # Each branch answers on its own (suffix and contains both match); the handler dedupes.
        assert set(_uids(rows)) == {"tb@br:mod.helper"}

    async def test_a_shadowed_uid_is_not_found_by_uid(self, world):
        view = await resolve_view(world, W)
        assert await world.get_node_exact_matches("tb:mod.target_fn", "", 10, view=view) == []
        assert not await world.node_exists("tb:mod.target_fn", view=view)
        assert await world.node_exists("tb:mod.target_fn", view=View())

    async def test_null_file_path_and_reference_nodes_stay_visible(self, world):
        """T13 (seeded) and D4: no file_path is never shadowed; a ResourceFile whose
        file_path names the shadowed file is not hidden by it."""
        view = await resolve_view(world, W)
        assert await world.get_entity_by_uid("tb:nofile", view=view) is not None
        assert _uids(await world.get_node_exact_matches("settings_res", "", 10, view=view)) == ["tb:res:mod.py"]
        assert _uids(await world.get_node_exact_matches("SECRET", "", 10, view=view)) == ["tb:env:SECRET"]

    async def test_a_shadowed_package_hides_behind_its_twin(self, world):
        """T13: a shadowed ``__init__.py`` hides the base Package; the base view still has it."""
        view = await resolve_view(world, W)
        assert _uids(await world.get_node_exact_matches("pkg", "", 10, view=view)) == ["tb@br:pkg"]
        assert await world.get_entity_by_uid("tb:pkg", view=view) is None
        base = await resolve_view(world, B)
        assert _uids(await world.get_node_exact_matches("pkg", "", 10, view=base)) == ["tb:pkg"]


class TestTraversal:
    """The node and edge predicates inside a BFS filter lambda, on real Memgraph (plan C23)."""

    async def test_callees_pass_reference_and_unfiled_nodes_but_not_shadowed_ones(self, world):
        view = await resolve_view(world, W)
        rows = await world.get_callees("tb:util.top", "", 2, 20, view=view)
        # leaf1 only through the EnvVar on mod.py (a label test in the lambda), leaf3 only through
        # nofile (a null map key in the lambda); helper and leaf2 only through mod.py's shadow.
        assert sorted(r["uid"] for r in rows) == [
            "tb:nofile",
            "tb:util.leaf1",
            "tb:util.leaf3",
            "tb@br:mod.helper",
        ]

    async def test_the_base_view_walks_the_base_edges(self, world):
        rows = await world.get_callees("tb:util.top", "", 2, 20, view=await resolve_view(world, B))
        assert sorted(r["uid"] for r in rows) == [
            "tb:mod.helper",
            "tb:nofile",
            "tb:util.leaf1",
            "tb:util.leaf2",
            "tb:util.leaf3",
        ]

    async def test_an_overlay_edge_answers_only_in_its_own_view(self, world):
        """``top -> other`` is W2's OVL_CALLS between two nodes every view shows."""
        stats = {}
        for project in (B, W, W2):
            view = await resolve_view(world, project)
            rows = await world.get_callees("tb:util.top", "", 1, 20, view=view)
            calls = await world.batch_call_stats(["tb:util.top"], view=view)
            stats[project] = ("tb:util.other" in {r["uid"] for r in rows}, calls["tb:util.top"].callee_count)
        # Callees count every label; the EnvVar is one of them. W's helper is its twin.
        assert stats == {B: (False, 3), W: (False, 3), W2: (True, 4)}


class TestContext:
    async def test_a_shadowed_uid_expands_as_its_twin(self, world):
        view = await resolve_view(world, W)
        ctx = await expand_context(world, "tb:mod.target_fn", view=view)
        assert ctx is not None
        assert ctx.target.uid == "tb@br:mod.target_fn"
        assert ctx.parent is not None
        assert ctx.parent.uid == "tb@br:mod"
        assert [s.uid for s in ctx.siblings] == ["tb@br:mod.helper"]
        assert ctx.package_context == "worktree module"
        # The base caller reaches the twin over W's own OVL_CALLS; the note over OVL_DOCUMENTS.
        assert [c.uid for c in ctx.callers] == ["tb:caller.run"]
        assert [d.uid for d in ctx.docs] == ["tb:note:why"]

    async def test_a_sibling_overlay_answers_from_its_own_edges(self, world):
        """T4 for callers: W2 shadows the base caller and calls through its own edge."""
        view = await resolve_view(world, W2)
        callers = await world.get_callers("tb:mod.target_fn", "", 1, 10, view=view)
        assert _uids([{"n": c} for c in callers]) == ["tb@other:caller.run2"]
        stats = await world.batch_call_stats(["tb:mod.target_fn"], view=view)
        assert stats["tb:mod.target_fn"].caller_names == ["run2"]

    async def test_the_base_view_answers_as_if_no_overlay_existed(self, world):
        """T3 (seeded): main's context, call stats, get_node and search are the same with the
        overlays deleted."""
        vec = [1.0] + [0.0] * (world._dimension - 1)
        await world.write_embeddings(
            [
                (uid, vec)
                for uid in ("tb:mod.target_fn", "tb@br:mod.target_fn", "tb@full:mod.target_fn", "tb:caller.run")
            ]
        )

        async def search(view: View) -> tuple:
            scope = list(view.projects)
            graph = await world.graph_search("target_fn", limit=10, projects=scope, view=view)
            text = await world.text_search("target_fn", limit=10, projects=scope, view=view)
            vector = await world.vector_search(vec, label="Callable", limit=10, projects=scope, view=view)
            return _uids(graph), _uids(text), _uids(vector)

        async def answers(view: View) -> tuple:
            ctx = await expand_context(world, "tb:mod.target_fn", view=view)
            assert ctx is not None
            stats = await world.batch_call_stats(["tb:mod.target_fn", "tb:caller.run"], view=view)
            nodes = await world.get_node_exact_matches("target_fn", "", 10, view=view)
            return (
                [c.uid for c in ctx.callers],
                [c.uid for c in ctx.callees],
                [d.uid for d in ctx.docs],
                ctx.parent.uid if ctx.parent else None,
                {u: (s.caller_count, s.callee_count) for u, s in stats.items()},
                _uids(nodes),
                sorted(r["uid"] for r in await world.get_callees("tb:util.top", "", 2, 20, view=view)),
                await search(view),
            )

        with_overlays = await answers(await resolve_view(world, B))
        graph, text, vector = with_overlays[-1]
        assert "tb:mod.target_fn" in graph
        assert "tb:mod.target_fn" in text
        assert "tb:mod.target_fn" in vector  # the control: each channel answers at all
        await world.execute_write("MATCH ()-[r]->() WHERE type(r) STARTS WITH 'OVL_' DELETE r")
        await world.execute_write("MATCH (n) WHERE n.project_name IN [$w, $w2] DETACH DELETE n", {"w": W, "w2": W2})
        await world.execute_write("MATCH (p:Project) WHERE p.uid IN [$w, $w2] DELETE p", {"w": W, "w2": W2})
        plain = await resolve_view(world, B)
        assert plain.is_plain
        assert await answers(plain) == with_overlays


class TestSearchMeetsItsLimit:
    """T12: thirty high-scoring shadowed base rows must not crowd out the visible ones."""

    CROWD = 30
    VISIBLE = 5

    @pytest.fixture
    async def crowd(self, world: GraphClient) -> GraphClient:
        dim = world._dimension
        best = [1.0] + [0.0] * (dim - 1)
        near = [0.9, 0.1] + [0.0] * (dim - 2)
        rows = [(f"tb:a{i:02}.crowd", "mod.py", "crowd crowd crowd crowd crowd", best) for i in range(self.CROWD)] + [
            (f"tb:z{i}.crowd", "other.py", "crowd", near) for i in range(self.VISIBLE)
        ]
        for uid, file_path, doc, _vec in rows:
            await world.execute_write(
                "CREATE (:Callable:Entity {uid: $uid, project_name: 'tb', file_path: $f, name: 'crowd', "
                "qualified_name: $qn, docstring: $doc})",
                {"uid": uid, "f": file_path, "qn": uid.split(":", 1)[1], "doc": doc},
            )
        await world.write_embeddings([(uid, vec) for uid, _f, _d, vec in rows])
        return world

    @staticmethod
    def _assert_visible(rows: list[dict], limit: int) -> None:
        assert len(rows) == limit
        assert all((r["node"]["uid"]).startswith("tb:z") for r in rows), _uids(rows)

    async def test_graph_search(self, crowd):
        view = await resolve_view(crowd, W)
        rows = await crowd.graph_search("crowd", limit=self.VISIBLE, projects=list(view.projects), view=view)
        self._assert_visible(rows, self.VISIBLE)

    async def test_bm25(self, crowd):
        view = await resolve_view(crowd, W)
        rows = await crowd.text_search("crowd", label="Callable", limit=self.VISIBLE, view=view)
        self._assert_visible(rows, self.VISIBLE)

    async def test_vector(self, crowd):
        view = await resolve_view(crowd, W)
        best = [1.0] + [0.0] * (crowd._dimension - 1)
        rows = await crowd.vector_search(best, label="Callable", limit=self.VISIBLE, view=view)
        self._assert_visible(rows, self.VISIBLE)


async def test_vector_search_keeps_global_rows(world):
    """R15/C16: a project-scoped vector search returns ``_global`` rows, as text and graph search do."""
    vec = [1.0] + [0.0] * (world._dimension - 1)
    await world.execute_write(
        "CREATE (:Callable:Entity {uid: '_global:shared', project_name: '_global', name: 'shared', "
        "qualified_name: 'shared'})"
    )
    await world.write_embeddings([("_global:shared", vec), ("tb:caller.run", vec)])
    for project in (B, W):
        view = await resolve_view(world, project)
        rows = await world.vector_search(vec, label="Callable", limit=10, projects=list(view.projects), view=view)
        assert "_global:shared" in _uids(rows), project


async def test_the_overlay_prelude_keeps_the_name_index(world):
    """The WITH-bound prelude must not turn the per-branch name lookup into a label scan."""
    from code_atlas.graph.client import _build_graph_search_query

    plans = {}
    for name, view in (("plain", View()), ("overlay", await resolve_view(world, W))):
        query = _build_graph_search_query("Callable", "", 15, view)
        rows = await world.execute(f"EXPLAIN {query}", {"query": "x", "suffix": ".x", **view.params()})
        plans[name] = " ".join(str(next(iter(r.values()))) for r in rows)
    scans = {name: re.findall(r"ScanAll\w*(?: \([^)]*\))?", plan) for name, plan in plans.items()}
    assert any("{name}" in s for s in scans["plain"]), plans  # the control: today's plan uses it
    assert scans["overlay"] == scans["plain"], plans


@pytest.fixture
def make_session(world, event_bus, settings, monkeypatch):
    """An MCP session serving *project*, wherever its checkout is (root-following is not under test)."""
    from code_atlas.search.embeddings import EmbedClient
    from code_atlas.search.ratelimit import unpaced
    from code_atlas.server import mcp

    def make(project: str) -> mcp.AppContext:
        async def served(_app):
            return project

        monkeypatch.setattr(mcp, "_served_project", served)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        return mcp.AppContext(graph=world, bus=event_bus, settings=settings, embed=embed, limiter=unpaced())

    return make


class TestGlobScope:
    """R14: a glob names repositories, so it never takes in another worktree's partial copy."""

    async def test_an_overlay_session_globs_into_its_own_view(self, make_session):
        from code_atlas.server.mcp import _resolve_hybrid_scope

        view = await _resolve_hybrid_scope(make_session(W), "tb*")
        assert view is not None
        assert view.is_overlay
        assert {W, B} <= set(view.projects)
        assert not {W2, FULL} & set(view.projects)
        assert "tb|mod.py" in view.shadow

    async def test_the_base_session_globs_past_the_overlays(self, make_session):
        from code_atlas.server.mcp import _resolve_hybrid_scope

        view = await _resolve_hybrid_scope(make_session(B), "tb*")
        assert view is not None
        assert {B, FULL} <= set(view.projects)
        assert not {W, W2} & set(view.projects)

    async def test_a_name_given_outright_is_kept(self, make_session):
        from code_atlas.server.mcp import _resolve_hybrid_scope

        view = await _resolve_hybrid_scope(make_session(B), "tb@other,tb")
        assert view is not None
        assert {W2, B} <= set(view.projects)

    async def test_a_name_given_outright_is_not_hidden_in_an_overlay_session(self, make_session):
        from code_atlas.server.mcp import _resolve_hybrid_scope

        view = await _resolve_hybrid_scope(make_session(W), f"{W},{W2}")
        assert view is not None
        assert view.is_overlay
        assert W2 in view.projects
        assert view.visible(W2, "caller.py")
        assert FULL in view.hidden


class TestGetNodeTool:
    """The get_node tool in a worktree session: a shadowed base uid answers as its twin."""

    @pytest.fixture
    def session(self, make_session):
        return make_session(W)

    async def test_a_shadowed_uid_is_translated(self, session):
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(session, "get_node", name="tb:mod.target_fn")
        assert result["translated_from"] == "tb:mod.target_fn"
        assert [r["uid"] for r in result["results"]] == ["tb@br:mod.target_fn"]

    async def test_a_shadowed_uid_without_a_twin_was_deleted_here(self, session):
        from tests.unit.server.test_mcp import _invoke_tool

        await session.graph.execute_write("MATCH (n {uid: 'tb@br:mod.helper'}) DETACH DELETE n")
        result = await _invoke_tool(session, "get_node", name="tb:mod.helper")
        assert result["code"] == "DELETED_IN_WORKTREE"

    async def test_a_sibling_overlays_uid_is_not_found(self, session):
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(session, "get_node", name="tb@other:caller.run2")
        assert result["results"] == []

    async def test_get_context_follows_the_twin(self, session):
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(session, "get_context", uid="tb:mod.target_fn")
        assert result["node"]["uid"] == "tb@br:mod.target_fn"
