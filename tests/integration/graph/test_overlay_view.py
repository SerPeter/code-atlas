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


class TestTracePath:
    """trace_path in an overlay view (plan PR3): the predicates sit inside the BFS lambda and
    inside the WSHORTEST filter lambda, after its cost lambda."""

    @staticmethod
    async def _trace(world, project: str, a: str, b: str, depth: int = 4) -> dict:
        from code_atlas.server.analysis import trace_path

        return await trace_path(world, a, b, max_depth=depth, view=await resolve_view(world, project))

    @staticmethod
    def _path(result: dict) -> list[tuple[str, str, bool]]:
        return [(h["from"]["uid"], h["to"]["uid"], h.get("overlay", False)) for h in result["hops"]]

    async def test_a_base_caller_reaches_the_twin_over_its_retarget(self, world):
        result = await self._trace(world, W, "tb:caller.run", "tb:mod.target_fn")
        assert result["found"]
        assert result["to_uid"] == "tb@br:mod.target_fn"
        assert result["translated_from"] == {"to_uid": "tb:mod.target_fn"}
        assert self._path(result) == [("tb:caller.run", "tb@br:mod.target_fn", True)]
        # An overlay edge reports its base type.
        assert [h["edge_type"] for h in result["hops"]] == ["CALLS"]

    async def test_the_base_view_takes_the_base_edge(self, world):
        result = await self._trace(world, B, "tb:caller.run", "tb:mod.target_fn")
        assert "translated_from" not in result
        assert self._path(result) == [("tb:caller.run", "tb:mod.target_fn", False)]

    async def test_a_sibling_overlays_edge_is_not_walked(self, world):
        """``top -> other`` exists only as W2's OVL_CALLS."""
        found = {p: (await self._trace(world, p, "tb:util.top", "tb:util.other"))["found"] for p in (B, W, W2)}
        assert found == {B: False, W: False, W2: True}

    async def test_a_shadowed_base_node_is_not_traversed(self, world):
        """leaf2 is reachable only through the base helper on the shadowed mod.py."""
        assert not (await self._trace(world, W, "tb:util.top", "tb:util.leaf2"))["found"]
        assert (await self._trace(world, B, "tb:util.top", "tb:util.leaf2"))["hop_count"] == 2

    async def test_unfiled_and_reference_nodes_are_traversed(self, world):
        """T13 and D4 on a path: through nofile (no file_path) and the EnvVar on mod.py."""
        via_nofile = await self._trace(world, W, "tb:util.top", "tb:util.leaf3")
        assert self._path(via_nofile) == [("tb:util.top", "tb:nofile", False), ("tb:nofile", "tb:util.leaf3", False)]
        via_env = await self._trace(world, W, "tb:util.top", "tb:util.leaf1")
        assert via_env["hop_count"] == 2

    async def test_a_cycle_through_the_twin(self, world):
        """The cycle branch: back from W's helper twin to top over an OVL_ edge of W's own."""
        await world.execute_write(
            "MATCH (a {uid: 'tb@br:mod.helper'}), (b {uid: 'tb:util.top'}) "
            "CREATE (a)-[:OVL_CALLS {view: $w, retarget: true}]->(b)",
            {"w": W},
        )
        result = await self._trace(world, W, "tb:util.top", "tb:util.top")
        assert self._path(result) == [
            ("tb:util.top", "tb@br:mod.helper", True),
            ("tb@br:mod.helper", "tb:util.top", True),
        ]
        assert not (await self._trace(world, W2, "tb:util.top", "tb:util.top"))["found"]

    async def test_a_sibling_overlays_node_is_not_found(self, world):
        result = await self._trace(world, W, "tb@other:caller.run2", "tb:mod.target_fn")
        assert result["code"] == "NOT_FOUND"


class TestBlastRadius:
    """blast_radius in an overlay view (plan PR3): every sub-pattern of the one query applies it,
    and the per-type `via` rows are found over OVL_ edges (the confirmed silent drop)."""

    @staticmethod
    async def _blast(world, project: str, uid: str, direction: str = "callers", depth: int = 3) -> dict:
        from code_atlas.server.analysis import blast_radius

        view = await resolve_view(world, project)
        return await blast_radius(world, uid, direction=direction, max_depth=depth, view=view)

    @staticmethod
    def _via(result: dict) -> dict[str, list[str]]:
        return {a["uid"]: a["via"] for a in result["affected"]}

    async def test_each_view_has_its_own_callers(self, world):
        """T4: W's twin keeps the base caller over W's retarget; W2's own caller replaces it."""
        results = {p: await self._blast(world, p, "tb:mod.target_fn") for p in (B, W, W2)}
        assert self._via(results[B]) == {"tb:caller.run": ["CALLS"]}
        assert self._via(results[W]) == {"tb:caller.run": ["CALLS"]}
        assert results[W]["uid"] == "tb@br:mod.target_fn"
        assert results[W]["translated_from"] == "tb:mod.target_fn"
        assert self._via(results[W2]) == {"tb@other:caller.run2": ["CALLS"]}
        assert "translated_from" not in results[W2]

    async def test_callees_cross_reference_and_unfiled_nodes_but_not_shadowed_ones(self, world):
        result = await self._blast(world, W, "tb:util.top", direction="callees", depth=2)
        by_uid = {a["uid"]: a for a in result["affected"]}
        assert sorted(by_uid) == [
            "tb:env:SECRET",
            "tb:nofile",
            "tb:util.leaf1",
            "tb:util.leaf3",
            "tb@br:mod.helper",
        ]
        twin = by_uid["tb@br:mod.helper"]
        # Reached over OVL_CALLS: still a CALLS dependent, a direct one, with a WSHORTEST score.
        assert (twin["via"], twin["min_depth"], twin["confidence_score"]) == (["CALLS"], 1, 1.0)
        assert not twin["ambiguous_only"]
        assert not twin["test_only"]

    async def test_every_flag_query_walks_the_overlay_edge(self, world):
        """`resolved` and `production` are separate BFS lambdas; an OVL_ edge that fails either
        flag shows it, so neither may lose the overlay edge or its predicate."""
        await world.execute_write(
            "MATCH (:Callable {uid: 'tb:caller.run'})-[r:OVL_CALLS]->() "
            "SET r.confidence = 'ambiguous', r.from_test = true, r.weight = 0.5"
        )
        (hit,) = (await self._blast(world, W, "tb:mod.target_fn"))["affected"]
        assert (hit["uid"], hit["ambiguous_only"], hit["test_only"]) == ("tb:caller.run", True, True)
        assert hit["confidence_score"] == pytest.approx(0.5)

    async def test_a_return_over_an_overlay_edge_reports_its_base_type(self, world):
        """The `returns` and `direct` rows carry type(e); an OVL_ one reads as its base type."""
        await world.execute_write(
            "MATCH (a {uid: 'tb@br:mod.helper'}), (b {uid: 'tb:util.top'}) "
            "CREATE (a)-[:OVL_CALLS {view: $w, retarget: true}]->(b)",
            {"w": W},
        )
        result = await self._blast(world, W, "tb:util.top", direction="callees", depth=3)
        assert {t for via in self._via(result).values() for t in via} == {"CALLS"}
        assert "tb@br:mod.helper" in self._via(result)

    async def test_the_base_view_answers_as_if_no_overlay_existed(self, world):
        """T3 (seeded) for the traversals: main's answers with the overlays deleted."""

        async def answers(project: str) -> tuple:
            blast = await self._blast(world, project, "tb:util.top", direction="callees", depth=3)
            callers = await self._blast(world, project, "tb:mod.target_fn")
            trace = await TestTracePath._trace(world, project, "tb:util.top", "tb:util.leaf2")
            strip = ("query_ms",)
            return (
                {k: v for k, v in blast.items() if k not in strip},
                {k: v for k, v in callers.items() if k not in strip},
                {k: v for k, v in trace.items() if k not in strip},
            )

        with_overlays = await answers(B)
        await world.execute_write("MATCH ()-[r]->() WHERE type(r) STARTS WITH 'OVL_' DELETE r")
        await world.execute_write("MATCH (n) WHERE n.project_name IN [$w, $w2] DETACH DELETE n", {"w": W, "w2": W2})
        await world.execute_write("MATCH (p:Project) WHERE p.uid IN [$w, $w2] DELETE p", {"w": W, "w2": W2})
        assert (await resolve_view(world, B)).is_plain
        assert await answers(B) == with_overlays


class TestTraversalTools:
    """The trace_path and blast_radius tools answer in the session's view."""

    @pytest.fixture
    def session(self, make_session):
        return make_session(W)

    async def test_blast_radius_translates_a_shadowed_uid(self, session):
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(session, "blast_radius", uid="tb:mod.target_fn")
        assert result["translated_from"] == "tb:mod.target_fn"
        assert [a["uid"] for a in result["affected"]] == ["tb:caller.run"]

    async def test_trace_path_walks_the_retarget(self, session):
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(session, "trace_path", from_uid="tb:caller.run", to_uid="tb:mod.target_fn")
        assert result["translated_from"] == {"to_uid": "tb:mod.target_fn"}
        assert [h["overlay"] for h in result["hops"]] == [True]


# -- PR3: rerouting, weights and T3 on a richer seed -----------------------------------
#
# Added on top of the base seed, so the PR2 tests above keep their exact answers:
#
# - W's twin helper calls leaf2 over W's own OVL_CALLS, so ``top -> leaf2`` exists in every
#   view but runs through a different middle node in W (the base helper is shadowed there).
# - ``src -> {wa, wb, wc} -> ... -> sink`` carries weights: in the base view the 2-hop route
#   through wa (0.5) beats the one through wb (0.4); W re-weights ``src -> wb`` to 0.9 over its
#   own OVL_CALLS, and W2 re-weights ``src -> wa`` to 1.0 over its own. W also has a 3-hop
#   route of weight 1.0 (``src -> wc -> wd -> sink``) that the hop bound must keep out.
_RICH_NODES = [("tb:util.src", "src"), ("tb:util.wa", "wa"), ("tb:util.wb", "wb"), ("tb:util.wc", "wc")]
_RICH_NODES += [("tb:util.wd", "wd"), ("tb:util.sink", "sink")]
_RICH_EDGES = [
    ("OVL_CALLS", "tb@br:mod.helper", "tb:util.leaf2", W, None),
    ("CALLS", "tb:util.src", "tb:util.wa", None, 0.5),
    ("CALLS", "tb:util.wa", "tb:util.sink", None, None),
    ("CALLS", "tb:util.src", "tb:util.wb", None, 0.4),
    ("CALLS", "tb:util.wb", "tb:util.sink", None, None),
    ("OVL_CALLS", "tb:util.src", "tb:util.wb", W, 0.9),
    ("OVL_CALLS", "tb:util.src", "tb:util.wa", W2, 1.0),
    ("OVL_CALLS", "tb:util.src", "tb:util.wc", W, 1.0),
    ("CALLS", "tb:util.wc", "tb:util.wd", None, None),
    ("CALLS", "tb:util.wd", "tb:util.sink", None, None),
]


@pytest.fixture
async def rich(world: GraphClient) -> GraphClient:
    for uid, name in _RICH_NODES:
        await world.execute_write(
            "CREATE (:Callable:Entity {uid: $uid, project_name: 'tb', file_path: 'util.py', name: $name, "
            "qualified_name: $qn})",
            {"uid": uid, "name": name, "qn": uid.split(":", 1)[1]},
        )
    for rel, a, b, view, weight in _RICH_EDGES:
        props = {k: v for k, v in (("view", view), ("weight", weight)) if v is not None}
        if view:
            props["retarget"] = True
        await world.execute_write(
            f"MATCH (a {{uid: $a}}), (b {{uid: $b}}) CREATE (a)-[r:{rel}]->(b) SET r = $props",
            {"a": a, "b": b, "props": props},
        )
    return world


def _strip_ms(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "query_ms"}


class TestReroutedTraversals:
    """A path through a shadowed base node goes through the twin in W, and nowhere else."""

    async def test_a_path_through_a_shadowed_node_is_rerouted_through_the_twin(self, rich):
        paths = {}
        for project in (B, W, W2):
            result = await TestTracePath._trace(rich, project, "tb:util.top", "tb:util.leaf2")
            paths[project] = TestTracePath._path(result)
        assert paths[W] == [("tb:util.top", "tb@br:mod.helper", True), ("tb@br:mod.helper", "tb:util.leaf2", True)]
        base = [("tb:util.top", "tb:mod.helper", False), ("tb:mod.helper", "tb:util.leaf2", False)]
        assert paths[B] == base
        assert paths[W2] == base  # W2 does not shadow mod.py, and W's edges are not its own

    async def test_blast_callers_follow_the_reroute_and_drop_the_shadowed_node(self, rich):
        results = {p: await TestBlastRadius._blast(rich, p, "tb:util.leaf2") for p in (B, W, W2)}
        depths = {p: {a["uid"]: a["min_depth"] for a in r["affected"]} for p, r in results.items()}
        assert depths[W] == {"tb@br:mod.helper": 1, "tb:util.top": 2}
        assert depths[B] == depths[W2] == {"tb:mod.helper": 1, "tb:util.top": 2}
        assert {p: r["affected_count"] for p, r in results.items()} == {B: 2, W: 2, W2: 2}
        # Every one of W's rows came in over an OVL_CALLS edge, reported as its base type.
        assert {a["uid"]: a["via"] for a in results[W]["affected"]} == {
            "tb@br:mod.helper": ["CALLS"],
            "tb:util.top": ["CALLS"],
        }

    async def test_the_flags_do_not_route_around_the_reroute(self, rich):
        """`resolved` and `production` are BFS lambdas of their own. In W the only way to leaf2 is
        W's ambiguous test edge from the twin; the clean base route through the shadowed helper
        must not clear either flag there, as it does in the views that see it."""
        await rich.execute_write(
            "MATCH ({uid: 'tb@br:mod.helper'})-[r:OVL_CALLS]->({uid: 'tb:util.leaf2'}) "
            "SET r.confidence = 'ambiguous', r.from_test = true"
        )
        flags = {}
        for project in (B, W, W2):
            result = await TestBlastRadius._blast(rich, project, "tb:util.top", "callees", depth=2)
            (leaf2,) = [a for a in result["affected"] if a["uid"] == "tb:util.leaf2"]
            flags[project] = (leaf2["ambiguous_only"], leaf2["test_only"])
        assert flags == {B: (False, False), W: (True, True), W2: (False, False)}

    async def test_a_path_only_through_a_siblings_edge_is_absent(self, rich):
        """``src -> wa`` at weight 1.0 is W2's alone; ``src -> wc`` is W's alone."""
        found = {}
        for project in (B, W, W2):
            trace = await TestTracePath._trace(rich, project, "tb:util.src", "tb:util.wc")
            blast = await TestBlastRadius._blast(rich, project, "tb:util.src", "callees")
            found[project] = (trace["found"], "tb:util.wc" in {a["uid"] for a in blast["affected"]})
        assert found == {B: (False, False), W: (True, True), W2: (False, False)}


class TestWeights:
    """WSHORTEST still ranks by weight in an overlay view, over OVL_ edges too, and only over
    the view's own; the BFS hop bound still comes first."""

    async def test_trace_takes_the_heaviest_shortest_route_of_each_view(self, rich):
        routes = {}
        for project in (B, W, W2):
            result = await TestTracePath._trace(rich, project, "tb:util.src", "tb:util.sink")
            routes[project] = (result["hops"][0]["to"]["uid"], result["hop_count"], result["path_weight"])
        assert routes == {
            B: ("tb:util.wa", 2, pytest.approx(0.5)),
            # 0.9 over W's own edge; W's 3-hop route of weight 1.0 is longer, so it never competes.
            W: ("tb:util.wb", 2, pytest.approx(0.9)),
            W2: ("tb:util.wa", 2, pytest.approx(1.0)),
        }

    async def test_blast_scores_use_each_views_weights(self, rich):
        scores = {}
        for project in (B, W, W2):
            result = await TestBlastRadius._blast(rich, project, "tb:util.src", "callees", depth=2)
            scores[project] = {a["uid"]: round(a["confidence_score"], 6) for a in result["affected"]}
        assert scores == {
            B: {"tb:util.wa": 0.5, "tb:util.wb": 0.4, "tb:util.sink": 0.5},
            W: {"tb:util.wa": 0.5, "tb:util.wb": 0.9, "tb:util.wc": 1.0, "tb:util.wd": 1.0, "tb:util.sink": 0.9},
            W2: {"tb:util.wa": 1.0, "tb:util.wb": 0.4, "tb:util.sink": 1.0},
        }

    async def test_the_cycle_branch_ranks_by_weight_in_an_overlay(self, rich):
        """``src -> ... -> src``: the first hop and the WSHORTEST tail of the cycle branch, each
        under the view's filter. The way back is a base edge at 0.5, or W2's own at 1.0."""
        await rich.execute_write(
            "MATCH (a {uid: 'tb:util.sink'}), (b {uid: 'tb:util.src'}) "
            "CREATE (a)-[:CALLS {weight: 0.5}]->(b), (a)-[:OVL_CALLS {view: $w2, retarget: true, weight: 1.0}]->(b)",
            {"w2": W2},
        )
        weights = {}
        for project in (B, W, W2):
            result = await TestTracePath._trace(rich, project, "tb:util.src", "tb:util.src")
            weights[project] = (result["hops"][0]["to"]["uid"], result["hop_count"], result["path_weight"])
        assert weights == {
            B: ("tb:util.wa", 3, pytest.approx(0.25)),
            W: ("tb:util.wb", 3, pytest.approx(0.45)),
            W2: ("tb:util.wa", 3, pytest.approx(1.0)),
        }


async def test_the_base_view_traverses_as_if_no_overlay_existed(rich):
    """T3 (seeded) on the richer seed: main's trace and blast answers, counts included, are
    unchanged when every overlay row is deleted."""
    cases = [
        ("trace", "tb:util.top", "tb:util.leaf2"),
        ("trace", "tb:util.src", "tb:util.sink"),
        ("trace", "tb:caller.run", "tb:mod.target_fn"),
        ("trace", "tb:util.src", "tb:util.wc"),
        ("blast", "tb:util.leaf2", "callers"),
        ("blast", "tb:util.src", "callees"),
        ("blast", "tb:util.top", "both"),
        ("blast", "tb:mod.target_fn", "callers"),
    ]

    async def answers() -> list[dict]:
        out = []
        for kind, a, b in cases:
            if kind == "trace":
                out.append(_strip_ms(await TestTracePath._trace(rich, B, a, b)))
            else:
                out.append(_strip_ms(await TestBlastRadius._blast(rich, B, a, b)))
        return out

    with_overlays = await answers()
    assert [r.get("affected_count", r.get("hop_count")) for r in with_overlays] == [2, 2, 1, None, 2, 3, 6, 1]
    await rich.execute_write("MATCH ()-[r]->() WHERE type(r) STARTS WITH 'OVL_' DELETE r")
    await rich.execute_write("MATCH (n) WHERE n.project_name IN [$w, $w2] DETACH DELETE n", {"w": W, "w2": W2})
    await rich.execute_write("MATCH (p:Project) WHERE p.uid IN [$w, $w2] DELETE p", {"w": W, "w2": W2})
    assert (await resolve_view(rich, B)).is_plain
    assert await answers() == with_overlays


class TestTraversalToolTranslation:
    """Twin translation of the start and end uids by the MCP tools."""

    async def test_trace_path_translates_a_shadowed_start(self, rich, make_session):
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(make_session(W), "trace_path", from_uid="tb:mod.helper", to_uid="tb:util.leaf2")
        assert result["translated_from"] == {"from_uid": "tb:mod.helper"}
        assert result["from_uid"] == "tb@br:mod.helper"
        assert [(h["from"]["uid"], h["to"]["uid"]) for h in result["hops"]] == [("tb@br:mod.helper", "tb:util.leaf2")]

    async def test_trace_path_translates_both_ends_even_without_a_path(self, make_session):
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(make_session(W), "trace_path", from_uid="tb:mod.helper", to_uid="tb:mod.target_fn")
        assert result["found"] is False
        assert result["translated_from"] == {"from_uid": "tb:mod.helper", "to_uid": "tb:mod.target_fn"}

    async def test_the_base_session_never_translates(self, make_session):
        from tests.unit.server.test_mcp import _invoke_tool

        session = make_session(B)
        trace = await _invoke_tool(session, "trace_path", from_uid="tb:caller.run", to_uid="tb:mod.target_fn")
        assert "translated_from" not in trace
        assert [(h["to"]["uid"], h.get("overlay", False)) for h in trace["hops"]] == [("tb:mod.target_fn", False)]
        blast = await _invoke_tool(session, "blast_radius", uid="tb:mod.target_fn")
        assert "translated_from" not in blast
        assert blast["uid"] == "tb:mod.target_fn"

    async def test_a_siblings_uid_is_not_found_by_either_tool(self, make_session):
        from tests.unit.server.test_mcp import _invoke_tool

        session = make_session(W)
        blast = await _invoke_tool(session, "blast_radius", uid="tb@other:caller.run2")
        assert blast["code"] == "NOT_FOUND"
        trace = await _invoke_tool(session, "trace_path", from_uid="tb:caller.run", to_uid="tb@other:caller.run2")
        assert trace["code"] == "NOT_FOUND"

    async def test_a_shadowed_uid_without_a_twin_is_not_found(self, make_session):
        from tests.unit.server.test_mcp import _invoke_tool

        session = make_session(W)
        await session.graph.execute_write("MATCH (n {uid: 'tb@br:mod.helper'}) DETACH DELETE n")
        blast = await _invoke_tool(session, "blast_radius", uid="tb:mod.helper")
        assert blast["code"] == "NOT_FOUND"
        trace = await _invoke_tool(session, "trace_path", from_uid="tb:mod.helper", to_uid="tb:util.leaf2")
        assert trace["code"] == "NOT_FOUND"
