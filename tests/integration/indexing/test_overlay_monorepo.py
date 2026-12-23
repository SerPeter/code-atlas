"""ADR-0057 for a monorepo worktree (plan PR8b): the cross-project passes of an overlay.

A worktree's root and sub-projects are each an overlay, a sub paired with its base's sub by
``root_path``. A sibling whose files the worktree left unchanged holds nothing of its own, so
an import of it, the dependency that import makes, and a warehouse model feeding one of the
worktree's tables all reach into the base -- as ``OVL_<T> {view: <the importing project>}``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from code_atlas.indexing.orchestrator import index_monorepo
from code_atlas.search.ratelimit import unpaced
from code_atlas.settings import AtlasSettings, derive_project_name
from tests.conftest import NO_EMBED, TEST_DRAIN_TIMEOUT_S
from tests.support.overlay_world import (
    add_worktree,
    assert_isolated,
    commit,
    make_repo,
    overlay_enabled,  # noqa: F401 -- a fixture, used by name
    write_files,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

_MONO: dict[str, str | bytes] = {
    "tool.py": "def tool():\n    return 0\n",
    "services/auth/pyproject.toml": '[project]\nname = "auth"\n',
    "services/auth/auth/__init__.py": "",
    "services/auth/auth/service.py": "def login():\n    return 1\n",
    "services/api/pyproject.toml": '[project]\nname = "api"\n',
    "services/api/api/__init__.py": "",
    # `missing` is a name auth never defines: its stub outlives every rewire.
    "services/api/api/util.py": "from auth.service import login, missing\n\n\ndef u():\n    return login(), missing\n",
    "services/api/api/handler.py": "def handle():\n    return 0\n",
}
_HANDLER = "from auth.service import login, missing\n\n\ndef handle():\n    return login(), missing\n"


async def _index(root: Path, graph_client, event_bus, **kwargs: Any) -> None:
    await index_monorepo(
        AtlasSettings(project_root=root, embeddings=NO_EMBED),
        graph_client,
        event_bus,
        drain_timeout_s=TEST_DRAIN_TIMEOUT_S,
        limiter=unpaced(),
        **kwargs,
    )


async def _edges(graph_client, projects: list[str]) -> set[tuple[str, str, str, str | None]]:
    """Every edge touching *projects* or of their views, Project nodes by name."""
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE a.project_name IN $ps OR c.project_name IN $ps OR r.view IN $ps "
        "OR a.name IN $ps OR c.name IN $ps "
        "RETURN coalesce(a.uid, a.name) AS a, type(r) AS t, coalesce(c.uid, c.name) AS c, r.view AS view",
        {"ps": projects},
    )
    return {(r["a"], r["t"], r["c"], r["view"]) for r in rows}


async def _edge_list(graph_client, projects: list[str]) -> list[tuple[str, str, str, list]]:
    """The edges of :func:`_edges` with their properties, one row per edge, sorted."""
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE a.project_name IN $ps OR c.project_name IN $ps OR r.view IN $ps "
        "OR a.name IN $ps OR c.name IN $ps "
        "RETURN coalesce(a.uid, a.name) AS a, type(r) AS t, coalesce(c.uid, c.name) AS c, properties(r) AS props",
        {"ps": projects},
    )
    return sorted((r["a"], r["t"], r["c"], sorted(r["props"].items())) for r in rows)


async def _project_edges(graph_client) -> set[tuple[str, str, str, str | None]]:
    rows = await graph_client.execute(
        "MATCH (a:Project)-[r]->(c:Project) RETURN a.name AS a, type(r) AS t, c.name AS c, r.view AS view"
    )
    return {(r["a"], r["t"], r["c"], r["view"]) for r in rows}


@pytest.fixture
async def mono(tmp_path: Path, graph_client, event_bus) -> dict[str, Any]:
    """_MONO indexed in full; a worktree that changed only api's handler, indexed as its overlay."""
    repo = make_repo(tmp_path / "mono", _MONO)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "handler", {"services/api/api/handler.py": _HANDLER})
    await graph_client.ensure_schema()
    await _index(repo, graph_client, event_bus)
    base_deps = await _project_edges(graph_client)
    await _index(lane, graph_client, event_bus)
    b, w = repo.name, derive_project_name(lane)
    return {"repo": repo, "lane": lane, "b": b, "w": w, "ws": [w, f"{w}/auth", f"{w}/api"], "base_deps": base_deps}


@pytest.mark.usefixtures("overlay_enabled")
class TestMonorepoOverlay:
    async def test_each_sub_project_overlays_its_base_sub(self, mono, graph_client):
        b, w = mono["b"], mono["w"]
        for own, base, shadow in (
            (w, b, []),
            (f"{w}/auth", f"{b}/auth", []),
            (f"{w}/api", f"{b}/api", ["api/handler.py"]),
        ):
            inputs = await graph_client.get_view_inputs(own)
            assert inputs is not None
            assert (inputs["mode"], inputs["base_project"], inputs["shadow_paths"]) == ("overlay", base, shadow), own

    async def test_turning_the_setting_off_rebuilds_every_sub_project_in_full(
        self, mono, graph_client, event_bus, monkeypatch
    ):
        monkeypatch.setenv("ATLAS_WORKTREES__OVERLAY", "false")

        await _index(mono["lane"], graph_client, event_bus)

        for own in mono["ws"]:
            inputs = await graph_client.get_view_inputs(own)
            assert inputs is not None
            assert (inputs["mode"], inputs["base_project"]) == ("full", None), own
            base = mono["b"] + own.removeprefix(mono["w"])
            assert await graph_client.get_project_file_paths(own) == await graph_client.get_project_file_paths(base)

    async def test_an_import_of_an_unchanged_sibling_is_an_overlay_import_and_dependency(self, mono, graph_client):
        b, w = mono["b"], mono["w"]
        api = f"{w}/api"
        edges = await _edges(graph_client, mono["ws"])

        assert (f"{api}:api.handler", "OVL_IMPORTS", f"{b}/auth:auth.service.login", api) in edges
        # The name auth never defines stays on the base's stub, reused, never minted again.
        assert (f"{api}:api.handler", "OVL_IMPORTS", f"{b}/api:ext/pypi/auth.service.missing", api) in edges
        assert not [e for e in edges if e[2].startswith(f"{api}:ext/")], edges
        deps = await _project_edges(graph_client)
        assert {e for e in deps if e[0] in mono["ws"]} == {(api, "OVL_DEPENDS_ON", f"{b}/auth", api)}
        # The base's own dependency, written by the base, is untouched.
        assert {e for e in deps if e[0].startswith(f"{b}/")} == {
            e for e in mono["base_deps"] if e[0].startswith(f"{b}/")
        }
        assert (f"{b}/api", "DEPENDS_ON", f"{b}/auth", None) in deps
        await assert_isolated(graph_client, *mono["ws"])

    async def test_a_base_stub_the_overlay_imports_survives_the_base_dropping_its_own_import(
        self, mono, graph_client, event_bus
    ):
        """C14: the base's cross-project sweep deletes a sibling-package stub nothing imports.
        W's OVL_IMPORTS is an import too, so the stub stays rather than W silently losing it."""
        b, w = mono["b"], mono["w"]
        stub = f"{b}/api:ext/pypi/auth.service.missing"
        edge = (f"{w}/api:api.handler", "OVL_IMPORTS", stub, f"{w}/api")
        assert edge in await _edges(graph_client, mono["ws"])
        commit(
            mono["repo"],
            "drop missing",
            {"services/api/api/util.py": "from auth.service import login\n\n\ndef u():\n    return login()\n"},
        )

        await _index(mono["repo"], graph_client, event_bus)

        assert not [e for e in await _edges(graph_client, [f"{b}/api"]) if e[2] == stub and e[1] == "IMPORTS"], (
            "the control: the base no longer imports it"
        )
        assert edge in await _edges(graph_client, mono["ws"])
        await assert_isolated(graph_client, *mono["ws"])

    async def test_a_second_run_leaves_the_edges_as_they_were(self, mono, graph_client, event_bus):
        """Counted, not a set: a re-run that adds a parallel edge must show."""
        before = await _edge_list(graph_client, mono["ws"])

        await _index(mono["lane"], graph_client, event_bus, full_reindex=True)

        assert await _edge_list(graph_client, mono["ws"]) == before
        await assert_isolated(graph_client, *mono["ws"])


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_sibling_the_overlay_changed_is_imported_plainly(tmp_path, graph_client, event_bus):
    """The target sub's own entity wins over its base's: W changed auth's service too, so
    api's import is a plain IMPORTS of W's twin and the dependency a plain DEPENDS_ON."""
    repo = make_repo(tmp_path / "mono", _MONO)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(
        lane,
        "handler and auth",
        {"services/api/api/handler.py": _HANDLER, "services/auth/auth/service.py": "def login():\n    return 2\n"},
    )
    await graph_client.ensure_schema()
    await _index(repo, graph_client, event_bus)
    await _index(lane, graph_client, event_bus)
    b, w = repo.name, derive_project_name(lane)
    ws, api, auth = [w, f"{w}/auth", f"{w}/api"], f"{w}/api", f"{w}/auth"

    edges = await _edges(graph_client, ws)
    assert (f"{api}:api.handler", "IMPORTS", f"{auth}:auth.service.login", None) in edges
    assert not [e for e in edges if e[2] == f"{b}/auth:auth.service.login"], edges
    deps = {e for e in await _project_edges(graph_client) if e[0] in ws}
    assert deps == {(api, "DEPENDS_ON", auth, None)}
    await assert_isolated(graph_client, *ws)


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_sibling_name_the_overlay_removed_never_reaches_the_base_s_hidden_copy(
    tmp_path, graph_client, event_bus
):
    """W renamed auth's ``login``, so only the base's copy of a file W shadows still defines
    it: api's import of it stays unresolved, as in a full copy of W's checkout, and makes no
    dependency on the base's auth."""
    repo = make_repo(tmp_path / "mono", _MONO)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(
        lane,
        "handler, and auth renames login",
        {"services/api/api/handler.py": _HANDLER, "services/auth/auth/service.py": "def signin():\n    return 2\n"},
    )
    await graph_client.ensure_schema()
    await _index(repo, graph_client, event_bus)
    await _index(lane, graph_client, event_bus)
    b, w = repo.name, derive_project_name(lane)
    ws, api = [w, f"{w}/auth", f"{w}/api"], f"{w}/api"

    edges = await _edges(graph_client, ws)
    assert [e for e in edges if e[0] == f"{api}:api.handler" and e[1].endswith("IMPORTS")], "the control"
    assert not [e for e in edges if e[2] == f"{b}/auth:auth.service.login"], edges
    deps = {e for e in await _project_edges(graph_client) if e[0] in ws}
    assert not [d for d in deps if d[2] == f"{b}/auth"], deps
    await assert_isolated(graph_client, *ws)


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_full_monorepo_worktree_writes_no_overlay_edges(tmp_path, graph_client, event_bus):
    repo = make_repo(tmp_path / "mono", _MONO)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "handler", {"services/api/api/handler.py": _HANDLER})
    write_files(lane, {"atlas.toml": "[index]\nmax_source_chars = 1234\n"})
    await graph_client.ensure_schema()
    await _index(repo, graph_client, event_bus)
    await _index(lane, graph_client, event_bus)
    b, w = repo.name, derive_project_name(lane)
    ws = [w, f"{w}/auth", f"{w}/api"]

    assert {(await graph_client.get_view_inputs(p) or {}).get("mode") for p in ws} == {"full"}
    edges = await _edges(graph_client, ws)
    assert (f"{w}/api:api.handler", "IMPORTS", f"{w}/auth:auth.service.login", None) in edges, "the control"
    assert (f"{w}/api", "DEPENDS_ON", f"{w}/auth", None) in edges
    assert [e for e in edges if e[1].startswith("OVL_") or e[3] is not None] == []
    assert not [e for e in edges if e[0].startswith(f"{b}") or e[2].startswith(f"{b}")]


# ---------------------------------------------------------------------------
# Warehouse objects: a BI table loading what a dbt model produces
# ---------------------------------------------------------------------------

_TABLES = "services/bi/Sales.SemanticModel/definition/tables"


def _table(name: str, warehouse_object: str) -> str:
    return (
        f"table {name}\n"
        f"\tpartition {name} = m\n"
        "\t\tmode: import\n"
        "\t\tsource =\n"
        "\t\t\tlet\n"
        f'\t\t\t\tSource = Schema{{[Name="{warehouse_object}",Kind="Table"]}}[Data]\n'
        "\t\t\tin\n"
        "\t\t\t\tSource\n"
    )


_WAREHOUSE: dict[str, str | bytes] = {
    "tool.py": "def tool():\n    return 0\n",
    "services/bi/pyproject.toml": '[project]\nname = "bi"\n',
    f"{_TABLES}/Orders.tmdl": _table("Orders", "FCT_ORDERS"),
    # Nothing produces HAND_BUILT or KEEP_ME: their stubs stay, imported. KEEP_ME keeps the
    # base's warehouse pass from finding no stub at all and returning before its sweep.
    f"{_TABLES}/Manual.tmdl": _table("Manual", "HAND_BUILT"),
    f"{_TABLES}/Keep.tmdl": _table("Keep", "KEEP_ME"),
    "services/transform/pyproject.toml": '[project]\nname = "transform"\n',
    "services/transform/models/fct_orders.sql": "{{ config(materialized='table') }}\nselect 1 as id\n",
}


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_table_the_overlay_changed_is_fed_by_an_unchanged_base_model(tmp_path, graph_client, event_bus):
    """W changes the BI side only. Its Orders table is fed by the base's dbt model (OVL_FEEDS
    of W's bi view, the table's import of the stub consumed), and its new Extra table reads
    the base's unresolved HAND_BUILT stub by OVL_IMPORTS -- which keeps that stub alive when
    the base stops reading it itself (C14, the warehouse sweep)."""
    repo = make_repo(tmp_path / "wh", _WAREHOUSE)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(
        lane,
        "bi",
        {
            f"{_TABLES}/Orders.tmdl": _table("Orders", "FCT_ORDERS") + "\n",
            f"{_TABLES}/Extra.tmdl": _table("Extra", "HAND_BUILT"),
        },
    )
    await graph_client.ensure_schema()
    await _index(repo, graph_client, event_bus)
    await _index(lane, graph_client, event_bus)
    b, w = repo.name, derive_project_name(lane)
    ws, bi = [w, f"{w}/bi", f"{w}/transform"], f"{w}/bi"
    model, stub = f"{b}/transform:dbt.model.fct_orders", f"{b}/bi:ext/warehouse/warehouse.hand_built"

    edges = await _edges(graph_client, ws)
    assert (model, "OVL_FEEDS", f"{bi}:pbi.model.Sales.table.Orders", bi) in edges
    assert not [e for e in edges if e[0] == f"{bi}:pbi.model.Sales.table.Orders" and e[1].endswith("IMPORTS")], edges
    extra = (f"{bi}:pbi.model.Sales.table.Extra", "OVL_IMPORTS", stub, bi)
    assert extra in edges
    stubs = await graph_client.execute(
        "MATCH (es:ExternalSymbol) WHERE es.project_name IN $ws RETURN es.uid AS u", {"ws": ws}
    )
    assert stubs == []
    await assert_isolated(graph_client, *ws)

    # The base stops reading HAND_BUILT, and its own warehouse pass runs. Driven at the graph:
    # a re-parse of an edited or deleted .tmdl file never drops the table's old IMPORTS (a
    # separate, pre-existing full-mode defect of the grammar-less TMDL path), so no real
    # base edit can produce this state today.
    await graph_client.execute_write(
        "MATCH ({uid: $t})-[r:IMPORTS]->({uid: $s}) DELETE r", {"t": f"{b}/bi:pbi.model.Sales.table.Manual", "s": stub}
    )
    await graph_client.resolve_warehouse_objects([b, f"{b}/bi", f"{b}/transform"])

    assert not [e for e in await _edges(graph_client, [f"{b}/bi"]) if e[2] == stub and e[1] == "IMPORTS"], (
        "the control: the base no longer imports it"
    )
    assert extra in await _edges(graph_client, ws)
    await assert_isolated(graph_client, *ws)

    before = await _edge_list(graph_client, ws)
    await _index(lane, graph_client, event_bus)
    assert await _edge_list(graph_client, ws) == before


# ---------------------------------------------------------------------------
# Plan PR9: catching a monorepo overlay up with its base's sub-projects
# ---------------------------------------------------------------------------


async def _epoch(graph_client, project: str) -> Any:
    rows = await graph_client.execute("MATCH (n:Project {uid: $p}) RETURN n.content_epoch AS e", {"p": project})
    return rows[0]["e"]


_AUTH_EDIT = "# edited in W\ndef login():\n    return 1\n"


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_change_confined_to_a_base_sub_moves_its_epoch_alone_and_the_poll_catches_it_up(
    mono, graph_client, event_bus
):
    """A change to main's auth alone moves only auth's content epoch, so only W/auth is behind.
    The daemon's base poll covers every overlay of the checkout -- the sub-projects included --
    and catches the checkout up once main holds still. W then holds its own copy of the file
    main changed (W never merged it), and W/api's import of login lands on that copy."""
    from code_atlas.indexing.daemon import DaemonManager
    from code_atlas.indexing.orchestrator import overlay_behind

    b, w, lane = mono["b"], mono["w"], mono["lane"]
    subs = (b, f"{b}/auth", f"{b}/api")
    epochs = {p: await _epoch(graph_client, p) for p in subs}
    commit(mono["repo"], "auth edit", {"services/auth/auth/service.py": "def login():\n    return 2\n"})
    await _index(mono["repo"], graph_client, event_bus)

    assert {p for p in subs if await _epoch(graph_client, p) != epochs[p]} == {f"{b}/auth"}
    behind = {p for p in mono["ws"] if overlay_behind(await graph_client.get_view_inputs(p))}
    assert behind == {f"{w}/auth"}

    manager = DaemonManager()
    manager._settings = AtlasSettings(project_root=lane, embeddings=NO_EMBED)
    manager._graph = graph_client
    caught_up: list[str] = []

    async def refresh() -> None:
        await _index(lane, graph_client, event_bus)
        caught_up.append("refresh")
        manager._overlay_pairs = None

    manager._refresh_checkpoint = refresh  # ty: ignore[invalid-assignment]
    assert not await manager._poll_bases(graph_client), "first sight of the move: wait"
    assert set(manager._overlay_pairs or {}) == set(mono["ws"])
    assert await manager._poll_bases(graph_client), "held still: catch up"

    assert caught_up == ["refresh"]
    assert not {p for p in mono["ws"] if overlay_behind(await graph_client.get_view_inputs(p))}
    inputs = await graph_client.get_view_inputs(f"{w}/auth")
    assert inputs is not None
    assert inputs["shadow_paths"] == ["auth/service.py"]
    edges = await _edges(graph_client, mono["ws"])
    assert (f"{w}/api:api.handler", "IMPORTS", f"{w}/auth:auth.service.login", None) in edges, sorted(
        e for e in edges if "login" in e[2]
    )
    assert not [e for e in edges if e[2] == f"{b}/auth:auth.service.login"], sorted(edges)
    await assert_isolated(graph_client, *mono["ws"])


@pytest.mark.usefixtures("overlay_enabled")
@pytest.mark.xfail(
    strict=True,
    reason="Plan PR9 §1.7 (A7, skipped): the retarget sweep reads base edges within the sub-project's own "
    "base only (`x.project_name = $b`), so an unchanged base sibling's call into a sub W changed keeps "
    "pointing at the base copy W hides",
)
async def test_an_unchanged_base_sibling_s_call_reaches_a_sub_project_twin(tmp_path, graph_client, event_bus):
    repo = make_repo(tmp_path / "mono", _MONO)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "auth edit", {"services/auth/auth/service.py": _AUTH_EDIT})
    await graph_client.ensure_schema()
    await _index(repo, graph_client, event_bus)
    await _index(lane, graph_client, event_bus)
    b, w = repo.name, derive_project_name(lane)
    ws = [w, f"{w}/auth", f"{w}/api"]
    assert (f"{b}/api:api.util.u", "CALLS", f"{b}/auth:auth.service.login", None) in await _edges(
        graph_client, [f"{b}/api"]
    ), "the control: the base's own call"

    calls = {(a, t, c) for a, t, c, _ in await _edges(graph_client, ws) if t == "OVL_CALLS"}
    assert (f"{b}/api:api.util.u", "OVL_CALLS", f"{w}/auth:auth.service.login") in calls


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_sub_w_starts_changing_later_takes_its_sibling_s_imports_along(mono, graph_client, event_bus):
    """C28 i across sub-projects: W/api's handler imports the base's login (W left auth alone).
    W then edits auth/service.py, keeping login: in W's checkout the import reaches W/auth's
    copy, as a full copy's does -- never the base copy W/auth now hides. W reverting the file
    hands the import back to the base's copy."""
    b, w, lane = mono["b"], mono["w"], mono["lane"]
    assert (f"{w}/api:api.handler", "OVL_IMPORTS", f"{b}/auth:auth.service.login", f"{w}/api") in await _edges(
        graph_client, mono["ws"]
    ), "the control"
    commit(lane, "auth edit", {"services/auth/auth/service.py": _AUTH_EDIT})

    await _index(lane, graph_client, event_bus)

    edges = await _edges(graph_client, mono["ws"])
    assert (f"{w}/api:api.handler", "IMPORTS", f"{w}/auth:auth.service.login", None) in edges, sorted(
        e for e in edges if "login" in e[2]
    )
    assert not [e for e in edges if e[2] == f"{b}/auth:auth.service.login"]
    await assert_isolated(graph_client, *mono["ws"])

    # Reverted, W/auth's copy goes outright, and the sibling's import is handed back to the base.
    commit(lane, "auth revert", {"services/auth/auth/service.py": _MONO["services/auth/auth/service.py"]})
    await _index(lane, graph_client, event_bus)

    edges = await _edges(graph_client, mono["ws"])
    assert (f"{w}/api:api.handler", "OVL_IMPORTS", f"{b}/auth:auth.service.login", f"{w}/api") in edges, sorted(
        e for e in edges if "login" in e[2]
    )
    assert not [e for e in edges if e[2] == f"{w}/auth:auth.service.login"]
    await assert_isolated(graph_client, *mono["ws"])


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_watched_edit_of_a_sub_takes_its_sibling_s_imports_along_in_the_same_flush(
    mono, graph_client, event_bus
):
    """The consumer's half of the cross-sub re-point: a daemon's or watcher's flush, with no
    orchestrator run (and so no end-of-run sweep) after it. The consumer finds the checkout's
    other overlays by their Project rows' root_path under its own root."""
    from code_atlas.events import FileChanged
    from code_atlas.indexing.consumers import ASTConsumer

    b, w, lane = mono["b"], mono["w"], mono["lane"]
    write_files(lane, {"services/auth/auth/service.py": _AUTH_EDIT})
    for project in mono["ws"]:
        graph_client.set_overlay(project, None)  # nothing the orchestrator registered survives (plan C5)
    consumer = ASTConsumer(
        event_bus, graph_client, AtlasSettings(project_root=lane, embeddings=NO_EMBED), project_root=lane
    )

    await consumer.process_batch(
        [
            FileChanged(
                path="auth/service.py",
                change_type="modified",
                project_name=f"{w}/auth",
                project_root=str(lane / "services" / "auth"),
            )
        ],
        "watch",
    )

    edges = await _edges(graph_client, mono["ws"])
    assert (f"{w}/api:api.handler", "IMPORTS", f"{w}/auth:auth.service.login", None) in edges, sorted(
        e for e in edges if "login" in e[2]
    )
    assert not [e for e in edges if e[2] == f"{b}/auth:auth.service.login"]
    await assert_isolated(graph_client, *mono["ws"])
