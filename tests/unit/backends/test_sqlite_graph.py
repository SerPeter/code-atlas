"""Unit tests for SqliteGraphClient — the in-process fallback graph engine (no infrastructure needed)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import aiosqlite
import pytest

from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.graph.protocol import View
from code_atlas.parsing.ast import ParsedEntity, ParsedRelationship
from code_atlas.parsing.detectors import PropertyEnrichment
from code_atlas.schema import (
    ECOSYSTEM_PYPI,
    GLOBAL_PROJECT,
    IMPORT_ECOSYSTEM,
    SCHEMA_VERSION,
    NodeLabel,
    RelType,
    Visibility,
)
from code_atlas.server.analysis import _analyze_communities

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path


@pytest.fixture
async def client(tmp_path: Path) -> AsyncGenerator[SqliteGraphClient]:
    """An open client per test, closed even when the test fails.

    Seventy-five tests built this identically and closed it on their last line, which
    meant any failing assertion skipped the close. Teardown does not skip.
    """
    async with SqliteGraphClient(tmp_path / "graph.sqlite3") as open_client:
        yield open_client


def _entity(
    name: str,
    qualified_name: str,
    *,
    project: str = "proj",
    label: NodeLabel = NodeLabel.CALLABLE,
    kind: str | None = None,
    file_path: str = "mod.py",
    docstring: str | None = None,
    signature: str | None = None,
    visibility: str = Visibility.PUBLIC,
    content_hash: str = "h1",
) -> ParsedEntity:
    return ParsedEntity(
        name=name,
        qualified_name=f"{project}:{qualified_name}",
        label=label,
        kind=kind if kind is not None else ("function" if label == NodeLabel.CALLABLE else "class"),
        line_start=1,
        line_end=5,
        file_path=file_path,
        docstring=docstring,
        signature=signature,
        visibility=visibility,
        content_hash=content_hash,
    )


async def _insert_edge(
    client: SqliteGraphClient, from_uid: str, to_uid: str, rel_type: str, props: dict[str, Any] | None = None
) -> None:
    """Directly insert an edge row — used for CALLS/IMPORTS/CO_CHANGES_WITH edges,
    which ``upsert_file_entities`` doesn't create (those are wired by dedicated
    resolvers/CLI commands in production, not by parsing).
    """
    conn = await client._get_conn()
    await conn.execute(
        "INSERT INTO edges(from_uid, to_uid, rel_type, props_json) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(from_uid, to_uid, rel_type) DO UPDATE SET props_json = excluded.props_json",
        (from_uid, to_uid, rel_type, json.dumps(props or {})),
    )
    await conn.commit()


# ---------------------------------------------------------------------------
# Schema bootstrap
# ---------------------------------------------------------------------------


class TestSchemaBootstrap:
    async def test_ensure_schema_fresh_db(self, client: SqliteGraphClient) -> None:

        assert await client.get_schema_version() is None
        await client.ensure_schema()

        assert await client.get_schema_version() == SCHEMA_VERSION

    async def test_ensure_schema_idempotent(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.ensure_schema()

        assert await client.get_schema_version() == SCHEMA_VERSION

    async def test_ping(self, client: SqliteGraphClient) -> None:
        assert await client.ping() is True


# ---------------------------------------------------------------------------
# Upsert + get round-trip
# ---------------------------------------------------------------------------


class TestUpsertRoundTrip:
    async def test_upsert_then_graph_search_round_trip(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()

        entity = _entity("my_func", "mod.my_func", docstring="A test function.", signature="my_func()")
        result = await client.upsert_file_entities("proj", "mod.py", [entity], [])

        assert result.added == ["mod.my_func"]
        assert await client.count_entities("proj") == 1

        found = await client.graph_search("my_func", project="proj", view=View.base(["proj"]))
        assert len(found) == 1
        assert found[0]["node"]["uid"] == "proj:mod.my_func"
        assert found[0]["node"]["docstring"] == "A test function."
        assert found[0]["node"]["_labels"] == ["Callable"]

    async def test_reupsert_unchanged_entity_reports_no_changes(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        entity = _entity("my_func", "mod.my_func")

        await client.upsert_file_entities("proj", "mod.py", [entity], [])
        result = await client.upsert_file_entities("proj", "mod.py", [entity], [])

        assert result.added == []
        assert result.modified == []
        assert result.unchanged == ["mod.my_func"]

    async def test_delete_file_entities_removes_node(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        entity = _entity("my_func", "mod.my_func")
        await client.upsert_file_entities("proj", "mod.py", [entity], [])

        deleted = await client.delete_file_entities("proj", "mod.py")

        assert deleted == ["mod.my_func"]
        assert await client.count_entities("proj") == 0

    async def test_upsert_creates_uid_routed_relationship(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()

        parent = _entity("MyClass", "mod.MyClass", label=NodeLabel.TYPE_DEF)
        child = _entity("method", "mod.MyClass.method")
        rel = ParsedRelationship(
            from_qualified_name="proj:mod.MyClass",
            rel_type=RelType.DEFINES,
            to_name="proj:mod.MyClass.method",
        )

        await client.upsert_file_entities("proj", "mod.py", [parent, child], [rel])

        lookup, _typedefs = await client.build_resolution_lookup("proj")
        assert lookup.caller_to_parent.get("proj:mod.MyClass.method") == "proj:mod.MyClass"


# ---------------------------------------------------------------------------
# Vector search
# ---------------------------------------------------------------------------


class TestVectorSearch:
    async def test_vector_search_returns_nearest_neighbor_first(self, tmp_path: Path) -> None:
        dim = 4
        async with SqliteGraphClient(tmp_path / "graph.sqlite3", dimension=dim) as client:
            await client.ensure_schema()

            close = _entity("close_func", "mod.close_func")
            far = _entity("far_func", "mod.far_func")
            await client.upsert_file_entities("proj", "mod.py", [close, far], [])

            await client.write_embeddings(
                [
                    ("proj:mod.close_func", [1.0, 0.0, 0.0, 0.0]),
                    ("proj:mod.far_func", [0.0, 0.0, 0.0, 1.0]),
                ]
            )

            results = await client.vector_search(
                [0.9, 0.1, 0.0, 0.0], project="proj", limit=5, view=View.base(["proj"])
            )

            assert len(results) == 2
            assert results[0]["node"]["uid"] == "proj:mod.close_func"
            assert results[0]["similarity"] > results[1]["similarity"]

    async def test_read_embed_hashes_reflects_written_embedding(self, tmp_path: Path) -> None:
        dim = 4
        async with SqliteGraphClient(tmp_path / "graph.sqlite3", dimension=dim) as client:
            await client.ensure_schema()
            entity = _entity("my_func", "mod.my_func")
            await client.upsert_file_entities("proj", "mod.py", [entity], [])

            await client.write_embeddings_and_hashes([("proj:mod.my_func", [1.0, 0.0, 0.0, 0.0], "embedhash1")])

            hashes = await client.read_embed_hashes(["proj:mod.my_func"])
            assert hashes["proj:mod.my_func"] == ("embedhash1", True)


# ---------------------------------------------------------------------------
# Text (BM25) search
# ---------------------------------------------------------------------------


class TestTextSearch:
    async def test_text_search_ranks_exact_match_above_unrelated(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()

        target = _entity("frobnicate", "mod.frobnicate", docstring="Frobnicate the given widget.")
        unrelated = _entity("compute_stats", "mod.compute_stats", docstring="Compute aggregate statistics.")
        await client.upsert_file_entities("proj", "mod.py", [target, unrelated], [])

        results = await client.text_search("frobnicate", project="proj", limit=5, view=View.base(["proj"]))

        assert len(results) >= 1
        assert results[0]["node"]["uid"] == "proj:mod.frobnicate"

    async def test_text_search_no_match_returns_empty(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        entity = _entity("my_func", "mod.my_func", docstring="Nothing special.")
        await client.upsert_file_entities("proj", "mod.py", [entity], [])

        results = await client.text_search("zzz_nonexistent_term", project="proj", view=View.base(["proj"]))

        assert results == []


# ---------------------------------------------------------------------------
# Communities guard
# ---------------------------------------------------------------------------


class TestCommunitiesGuard:
    async def test_communities_analysis_returns_unsupported_error(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()

        result = await _analyze_communities(client, "proj", "", 10, view=View.base(["proj"]))

        # Assert the contract, not the prose: the exact wording explains WHY the
        # backend cannot run it, and that reason has already changed once (it was
        # MAGE/Leiden; it is now the two raw Cypher reads the clustering feeds on).
        # Pinning the full string made a correct explanation update look like a
        # regression.
        assert result["analysis"] == "communities"
        assert "unsupported on the sqlite backend" in result["error"]


# ---------------------------------------------------------------------------
# Constructor injection (dependency injection)
# ---------------------------------------------------------------------------


class TestConstructorInjection:
    async def test_injected_fake_connection_is_used_directly(self, tmp_path: Path) -> None:
        """A fake/mock connection passed at construction is returned as-is by
        ``_get_conn`` — no ``aiosqlite.connect``/PRAGMA/schema bootstrap runs on it.
        """
        fake_conn = AsyncMock()
        client = SqliteGraphClient(tmp_path / "unused.sqlite3", conn=fake_conn)

        conn = await client._get_conn()

        assert conn is fake_conn
        fake_conn.execute.assert_not_called()

    async def test_injected_real_connection_is_used_instead_of_opening_new_one(self, tmp_path: Path) -> None:
        """A real, already-open connection passed at construction is used as-is —
        settings-based construction (opening ``db_path`` itself) never runs.
        """
        conn = await aiosqlite.connect(tmp_path / "real.sqlite3")
        async with SqliteGraphClient(tmp_path / "never-opened.sqlite3", conn=conn) as client:
            with patch("code_atlas.backends.sqlite_graph.aiosqlite.connect") as mock_connect:
                assert await client.ping() is True
                mock_connect.assert_not_called()

        # Asserted after the block, because the point is that closing never created it.
        assert not (tmp_path / "never-opened.sqlite3").exists()

    async def test_no_injected_connection_falls_back_to_settings_based_construction(self, tmp_path: Path) -> None:
        """Default (no *conn* passed) behavior is unchanged — the client opens its own
        connection at *db_path* lazily on first use.
        """
        db_path = tmp_path / "graph.sqlite3"
        async with SqliteGraphClient(db_path) as client:
            assert await client.ping() is True
            assert db_path.exists()


# ---------------------------------------------------------------------------
# Analysis / diagram queries (server/analysis.py, via graph/protocol.py's
# GraphBackend) — SQL ports of GraphClient's analysis methods.
# ---------------------------------------------------------------------------


class TestNodeExists:
    async def test_true_for_existing_uid_false_otherwise(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])

        assert await client.node_exists("proj:mod.f", view=View()) is True
        assert await client.node_exists("proj:mod.missing", view=View()) is False


class TestTracePathBetween:
    async def test_found_path_reports_hops_with_confidence(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        a, b, c = _entity("a", "mod.a"), _entity("b", "mod.b"), _entity("c", "mod.c")
        await client.upsert_file_entities("proj", "mod.py", [a, b, c], [])
        await _insert_edge(
            client, "proj:mod.a", "proj:mod.b", "CALLS", {"confidence": "resolved", "strategy": "import"}
        )
        await _insert_edge(
            client, "proj:mod.b", "proj:mod.c", "CALLS", {"confidence": "resolved", "strategy": "import"}
        )

        result = await client.trace_path_between("proj:mod.a", "proj:mod.c", 6, ("CALLS",), view=View())

        assert result["from_exists"] is True
        assert result["to_exists"] is True
        assert result["found"] is True
        assert result["hop_count"] == 2
        assert result["hops"][0]["edge_type"] == "CALLS"
        assert result["hops"][0]["confidence"] == "resolved"
        assert result["hops"][1]["to"]["uid"] == "proj:mod.c"

    async def test_missing_node_reports_exists_false(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("a", "mod.a")], [])

        result = await client.trace_path_between("proj:mod.a", "proj:mod.missing", 6, ("CALLS",), view=View())

        assert result["from_exists"] is True
        assert result["to_exists"] is False
        assert result["found"] is False

    async def test_no_path_within_max_depth(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        a, b, c = _entity("a", "mod.a"), _entity("b", "mod.b"), _entity("c", "mod.c")
        await client.upsert_file_entities("proj", "mod.py", [a, b, c], [])
        await _insert_edge(client, "proj:mod.a", "proj:mod.b", "CALLS")
        await _insert_edge(client, "proj:mod.b", "proj:mod.c", "CALLS")

        result = await client.trace_path_between("proj:mod.a", "proj:mod.c", 1, ("CALLS",), view=View())

        assert result["found"] is False


class TestComputeBlastRadius:
    async def test_callers_direction_flags_ambiguous_entries(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        target = _entity("target", "mod.target")
        resolved_caller = _entity("resolved_caller", "mod.resolved_caller")
        ambiguous_caller = _entity("ambiguous_caller", "mod.ambiguous_caller")
        await client.upsert_file_entities("proj", "mod.py", [target, resolved_caller, ambiguous_caller], [])
        await _insert_edge(client, "proj:mod.resolved_caller", "proj:mod.target", "CALLS", {"confidence": "resolved"})
        await _insert_edge(client, "proj:mod.ambiguous_caller", "proj:mod.target", "CALLS", {"confidence": "ambiguous"})

        # direction_kind "in" == callers (incoming edges, matching blast_radius's _BLAST_DIRECTIONS)
        results = await client.compute_blast_radius("proj:mod.target", "in", ("CALLS",), 3, view=View())

        by_uid = {r["uid"]: r for r in results}
        assert by_uid["proj:mod.resolved_caller"]["ambiguous_only"] is False
        assert by_uid["proj:mod.ambiguous_caller"]["ambiguous_only"] is True
        assert all(r["min_depth"] == 1 for r in results)

    async def test_no_reachable_nodes_returns_empty(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("solo", "mod.solo")], [])

        results = await client.compute_blast_radius("proj:mod.solo", "out", ("CALLS",), 3, view=View())

        assert results == []


class TestGetStructureOverview:
    async def test_counts_packages_largest_modules_and_external_deps(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        module = _entity("mod", "pkg.mod", label=NodeLabel.MODULE, file_path="pkg/mod.py")
        f1 = _entity("f1", "pkg.mod.f1", file_path="pkg/mod.py")
        f2 = _entity("f2", "pkg.mod.f2", file_path="pkg/mod.py")
        defines = [
            ParsedRelationship(from_qualified_name="proj:pkg.mod", rel_type=RelType.DEFINES, to_name="proj:pkg.mod.f1"),
            ParsedRelationship(from_qualified_name="proj:pkg.mod", rel_type=RelType.DEFINES, to_name="proj:pkg.mod.f2"),
        ]
        await client.upsert_file_entities("proj", "pkg/mod.py", [module, f1, f2], defines)
        await client.merge_package_node("proj", "pkg", "pkg", "pkg/")
        await client.create_contains_edge("proj:pkg", "proj:pkg.mod")
        await client.resolve_imports(
            "proj",
            [ParsedRelationship(from_qualified_name="proj:pkg.mod", rel_type=RelType.IMPORTS, to_name="requests")],
        )

        data = await client.get_structure_overview("proj", "", 20, view=View.base(["proj"]))

        label_counts = {r["label"] for r in data["counts"]}
        assert {"Module", "Callable", "Package", "ExternalPackage"} <= label_counts
        assert data["packages"] == [{"package": "pkg", "qn": "pkg", "modules": 1}]
        assert data["largest_modules"][0]["module"] == "mod"
        assert data["largest_modules"][0]["entities"] == 2
        assert data["external_deps"][0]["package"] == "requests"
        assert data["external_deps"][0]["imported_by"] == 1

    async def test_path_scope_filters_to_matching_files(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        in_scope = _entity("a", "pkg.in_scope.a", file_path="pkg/in_scope/a.py")
        out_scope = _entity("b", "pkg.out_scope.b", file_path="pkg/out_scope/b.py")
        await client.upsert_file_entities("proj", "pkg/in_scope/a.py", [in_scope], [])
        await client.upsert_file_entities("proj", "pkg/out_scope/b.py", [out_scope], [])

        data = await client.get_structure_overview("proj", "pkg/in_scope", 20, view=View.base(["proj"]))

        assert sum(r["cnt"] for r in data["counts"]) == 1


class TestGetCentralityData:
    async def test_hub_entity_and_leaf_entity(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        hub, caller, leaf = _entity("hub", "mod.hub"), _entity("caller", "mod.caller"), _entity("leaf", "mod.leaf")
        await client.upsert_file_entities("proj", "mod.py", [hub, caller, leaf], [])
        await _insert_edge(client, "proj:mod.caller", "proj:mod.hub", "CALLS")

        data = await client.get_centrality_data("proj", "", 20, view=View.base(["proj"]))

        assert "mod.hub" in {r["qn"] for r in data["hubs"]}
        leaf_qns = {r["qn"] for r in data["leaves"]}
        assert "mod.leaf" in leaf_qns
        assert "mod.hub" not in leaf_qns


class TestGetModuleImportEdges:
    async def test_direct_module_edge(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        mod_a = _entity("a", "pkg.a", label=NodeLabel.MODULE, file_path="pkg/a.py")
        mod_b = _entity("b", "pkg.b", label=NodeLabel.MODULE, file_path="pkg/b.py")
        await client.upsert_file_entities("proj", "pkg/a.py", [mod_a], [])
        await client.upsert_file_entities("proj", "pkg/b.py", [mod_b], [])
        await _insert_edge(client, "proj:pkg.a", "proj:pkg.b", "IMPORTS")

        data = await client.get_module_import_edges("proj", "", view=View.base(["proj"]))

        assert ("pkg.a", "pkg.b") in [(r["from_mod"], r["to_mod"]) for r in data["direct"]]
        # file_path rides along so generate_diagram can locate the module on disk
        assert all("from_path" in r and "to_path" in r for r in data["direct"])

    async def test_indirect_edge_via_entity_import(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        mod_a = _entity("a", "pkg.a", label=NodeLabel.MODULE, file_path="pkg/a.py")
        mod_b = _entity("b", "pkg.b", label=NodeLabel.MODULE, file_path="pkg/b.py")
        helper = _entity("helper", "pkg.b.helper", file_path="pkg/b.py")
        defines = [
            ParsedRelationship(from_qualified_name="proj:pkg.b", rel_type=RelType.DEFINES, to_name="proj:pkg.b.helper")
        ]
        await client.upsert_file_entities("proj", "pkg/a.py", [mod_a], [])
        await client.upsert_file_entities("proj", "pkg/b.py", [mod_b, helper], defines)
        await _insert_edge(client, "proj:pkg.a", "proj:pkg.b.helper", "IMPORTS")

        data = await client.get_module_import_edges("proj", "", view=View.base(["proj"]))

        assert ("pkg.a", "pkg.b") in [(r["from_mod"], r["to_mod"]) for r in data["indirect"]]
        # file_path rides along so generate_diagram can locate the module on disk
        assert all("from_path" in r and "to_path" in r for r in data["indirect"])


class TestGetDependencyExternalCounts:
    async def test_counts_grouped_by_package(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        mod = _entity("a", "pkg.a", label=NodeLabel.MODULE, file_path="pkg/a.py")
        await client.upsert_file_entities("proj", "pkg/a.py", [mod], [])
        await client.resolve_imports(
            "proj",
            [
                ParsedRelationship(from_qualified_name="proj:pkg.a", rel_type=RelType.IMPORTS, to_name="requests"),
                ParsedRelationship(
                    from_qualified_name="proj:pkg.a", rel_type=RelType.IMPORTS, to_name="requests.Session"
                ),
            ],
        )

        data = await client.get_dependency_external_counts("proj", "", view=View.base(["proj"]))

        pkg_counts = {r["package"]: r["cnt"] for r in data["ext_packages"]}
        sym_counts = {r["package"]: r["cnt"] for r in data["ext_symbols"]}
        assert pkg_counts.get("requests") == 1
        assert sym_counts.get("requests") == 1


class TestGetQualityData:
    async def test_entities_and_either_side_path_scope(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        mod_a = _entity("a", "pkg.a", label=NodeLabel.MODULE, file_path="pkg/a.py")
        mod_b = _entity("b", "pkg.b", label=NodeLabel.MODULE, file_path="pkg/b.py")
        fn = _entity("fn", "pkg.a.fn", file_path="pkg/a.py")
        defines = [
            ParsedRelationship(from_qualified_name="proj:pkg.a", rel_type=RelType.DEFINES, to_name="proj:pkg.a.fn")
        ]
        await client.upsert_file_entities("proj", "pkg/a.py", [mod_a, fn], defines)
        await client.upsert_file_entities("proj", "pkg/b.py", [mod_b], [])
        await _insert_edge(client, "proj:pkg.b", "proj:pkg.a", "IMPORTS")

        # Scoped to pkg/a only — must still see the inbound edge from out-of-scope pkg.b
        # (either-side match), matching GraphClient.get_quality_data's fan-in requirement.
        data = await client.get_quality_data("proj", "pkg/a", view=View.base(["proj"]))

        assert data["entities"] == [{"module": "pkg.a", "file_path": "pkg/a.py", "entity_count": 1}]
        assert ("pkg.b", "pkg.a") in [(r["from_mod"], r["to_mod"]) for r in data["direct"]]
        # file_path rides along so generate_diagram can locate the module on disk
        assert all("from_path" in r and "to_path" in r for r in data["direct"])


class TestGetPatternsData:
    async def test_inheritance_and_enum_members(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        base = _entity("Base", "mod.Base", label=NodeLabel.TYPE_DEF)
        child = _entity("Child", "mod.Child", label=NodeLabel.TYPE_DEF)
        color = _entity("Color", "mod.Color", label=NodeLabel.TYPE_DEF, kind="enum")
        red = _entity("RED", "mod.Color.RED", label=NodeLabel.VALUE)
        rels = [
            ParsedRelationship(from_qualified_name="proj:mod.Child", rel_type=RelType.INHERITS, to_name="Base"),
            ParsedRelationship(
                from_qualified_name="proj:mod.Color", rel_type=RelType.DEFINES, to_name="proj:mod.Color.RED"
            ),
        ]
        await client.upsert_file_entities("proj", "mod.py", [base, child, color, red], rels)
        # INHERITS resolves post-batch now (the base is usually external and its
        # ExternalSymbol does not exist until imports resolve), same as IMPORTS above.
        await client.resolve_inherits("proj", [r for r in rels if r.rel_type == RelType.INHERITS])

        data = await client.get_patterns_data("proj", "", 20, view=View.base(["proj"]))

        assert data["inheritance"] == [
            {"child": "Child", "child_qn": "mod.Child", "parent": "Base", "parent_qn": "mod.Base"}
        ]
        assert data["enums"] == [{"name": "Color", "qn": "mod.Color", "file_path": "mod.py", "members": 1}]

    async def test_visibility_distribution_and_docstring_coverage(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        documented = _entity("documented_fn", "mod.documented_fn", docstring="Has docs.")
        undocumented = _entity("bare_fn", "mod.bare_fn", visibility=Visibility.PRIVATE)
        await client.upsert_file_entities("proj", "mod.py", [documented, undocumented], [])

        data = await client.get_patterns_data("proj", "", 20, view=View.base(["proj"]))

        vis_counts = {r["visibility"]: r["cnt"] for r in data["visibility"]}
        assert vis_counts == {"public": 1, "private": 1}
        assert data["docstring"] == [{"total": 2, "documented": 1}]

    async def test_detected_patterns(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        handler = _entity("handle_x", "mod.handle_x")
        target = _entity("Target", "mod.Target", label=NodeLabel.TYPE_DEF)
        rel = ParsedRelationship(
            from_qualified_name="proj:mod.handle_x", rel_type=RelType.HANDLES_ROUTE, to_name="proj:mod.Target"
        )
        await client.upsert_file_entities("proj", "mod.py", [handler, target], [rel])

        data = await client.get_patterns_data("proj", "", 20, view=View.base(["proj"]))

        assert data["detected_patterns"] == [
            {"pattern_type": "HANDLES_ROUTE", "name": "handle_x", "qn": "mod.handle_x", "target_name": "Target"}
        ]


class TestGetDeadCodeCandidates:
    async def test_excludes_called_and_dunder_entities(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        dead = _entity("dead_fn", "mod.dead_fn")
        called = _entity("called_fn", "mod.called_fn")
        caller = _entity("caller_fn", "mod.caller_fn")
        dunder = _entity("__init__", "mod.Widget.__init__")
        await client.upsert_file_entities("proj", "mod.py", [dead, called, caller, dunder], [])
        await _insert_edge(client, "proj:mod.caller_fn", "proj:mod.called_fn", "CALLS")

        candidates = await client.get_dead_code_candidates("proj", "", view=View.base(["proj"]))

        names = {c["name"] for c in candidates}
        assert "dead_fn" in names
        assert "called_fn" not in names
        assert "__init__" not in names


class TestGetComplexityHotspots:
    async def test_sorted_by_loc_span_descending(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        small = ParsedEntity(
            name="small",
            qualified_name="proj:mod.small",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=1,
            line_end=5,
            file_path="mod.py",
        )
        big = ParsedEntity(
            name="big",
            qualified_name="proj:mod.big",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=1,
            line_end=105,
            file_path="mod.py",
        )
        await client.upsert_file_entities("proj", "mod.py", [small, big], [])

        hotspots = await client.get_complexity_hotspots("proj", "", 20, view=View.base(["proj"]))

        assert [h["name"] for h in hotspots] == ["big", "small"]
        assert hotspots[0]["loc_span"] == 104


class TestGetGitSignalsData:
    async def test_hotspots_bus_factor_and_co_change(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        mod_a = _entity("a", "pkg.a", label=NodeLabel.MODULE, file_path="pkg/a.py")
        mod_b = _entity("b", "pkg.b", label=NodeLabel.MODULE, file_path="pkg/b.py")
        await client.upsert_file_entities("proj", "pkg/a.py", [mod_a], [])
        await client.upsert_file_entities("proj", "pkg/b.py", [mod_b], [])
        await client.apply_property_enrichments(
            [
                PropertyEnrichment(
                    qualified_name="proj:pkg.a",
                    properties={"git_commit_count": 10, "git_author_count": 1, "git_days_since_last_commit": 2.0},
                ),
                PropertyEnrichment(
                    qualified_name="proj:pkg.b",
                    properties={"git_commit_count": 5, "git_author_count": 3, "git_days_since_last_commit": 1.0},
                ),
            ]
        )
        await _insert_edge(client, "proj:pkg.a", "proj:pkg.b", "CO_CHANGES_WITH", {"count": 4})

        data = await client.get_git_signals_data("proj", "", 20, 1, view=View.base(["proj"]))

        hotspot_counts = {r["qn"]: r["commit_count"] for r in data["hotspots"]}
        assert hotspot_counts == {"pkg.a": 10, "pkg.b": 5}
        assert {r["qn"] for r in data["bus_factor"]} == {"pkg.a"}
        assert data["co_change"][0]["a_qn"] == "pkg.a"
        assert data["co_change"][0]["count"] == 4


class TestWriteGitFileSignals:
    async def test_writes_signal_properties_and_returns_matched_count(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        mod_a = _entity("a", "pkg.a", label=NodeLabel.MODULE, file_path="pkg/a.py")
        mod_b = _entity("b", "pkg.b", label=NodeLabel.MODULE, file_path="pkg/b.py")
        await client.upsert_file_entities("proj", "pkg/a.py", [mod_a], [])
        await client.upsert_file_entities("proj", "pkg/b.py", [mod_b], [])

        matched = await client.write_git_file_signals(
            "proj",
            "Module",
            [
                {"fp": "pkg/a.py", "cc": 10, "ac": 2, "days": 1.5},
                {"fp": "pkg/b.py", "cc": 3, "ac": 1, "days": 4.0},
                {"fp": "pkg/deleted.py", "cc": 1, "ac": 1, "days": 9.0},  # no matching node
            ],
        )

        assert matched == 2
        data = await client.get_git_signals_data("proj", "", 20, 5, view=View.base(["proj"]))
        by_qn = {r["qn"]: r for r in data["hotspots"]}
        assert by_qn["pkg.a"]["commit_count"] == 10
        assert by_qn["pkg.a"]["author_count"] == 2
        assert by_qn["pkg.b"]["commit_count"] == 3

    async def test_empty_items_returns_zero_without_touching_db(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()

        assert await client.write_git_file_signals("proj", "Module", []) == 0


class TestWriteCoChangeEdges:
    async def test_creates_edge_between_matched_files_and_returns_count(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        mod_a = _entity("a", "pkg.a", label=NodeLabel.MODULE, file_path="pkg/a.py")
        mod_b = _entity("b", "pkg.b", label=NodeLabel.MODULE, file_path="pkg/b.py")
        await client.upsert_file_entities("proj", "pkg/a.py", [mod_a], [])
        await client.upsert_file_entities("proj", "pkg/b.py", [mod_b], [])

        created = await client.write_co_change_edges(
            "proj",
            [
                {"a": "pkg/a.py", "b": "pkg/b.py", "cnt": 4},
                {"a": "pkg/a.py", "b": "pkg/deleted.py", "cnt": 3},  # one side unmatched — skipped
            ],
        )

        assert created == 1
        data = await client.get_git_signals_data("proj", "", 20, 5, view=View.base(["proj"]))
        assert data["co_change"] == [
            {"a_qn": "pkg.a", "a_path": "pkg/a.py", "b_qn": "pkg.b", "b_path": "pkg/b.py", "count": 4}
        ]

    async def test_rewriting_a_pair_updates_count_not_a_duplicate_edge(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        mod_a = _entity("a", "pkg.a", label=NodeLabel.MODULE, file_path="pkg/a.py")
        mod_b = _entity("b", "pkg.b", label=NodeLabel.MODULE, file_path="pkg/b.py")
        await client.upsert_file_entities("proj", "pkg/a.py", [mod_a], [])
        await client.upsert_file_entities("proj", "pkg/b.py", [mod_b], [])

        await client.write_co_change_edges("proj", [{"a": "pkg/a.py", "b": "pkg/b.py", "cnt": 4}])
        created_again = await client.write_co_change_edges("proj", [{"a": "pkg/a.py", "b": "pkg/b.py", "cnt": 9}])

        assert created_again == 1
        data = await client.get_git_signals_data("proj", "", 20, 5, view=View.base(["proj"]))
        assert len(data["co_change"]) == 1
        assert data["co_change"][0]["count"] == 9

    async def test_empty_pairs_returns_zero_without_touching_db(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()

        assert await client.write_co_change_edges("proj", []) == 0


class TestGetDiagramPackages:
    async def test_package_to_module_edge(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        module = _entity("mod", "pkg.mod", label=NodeLabel.MODULE, file_path="pkg/mod.py")
        await client.upsert_file_entities("proj", "pkg/mod.py", [module], [])
        await client.merge_package_node("proj", "pkg", "pkg", "pkg/")
        await client.create_contains_edge("proj:pkg", "proj:pkg.mod")

        records = await client.get_diagram_packages("proj", "", 30, view=View.base(["proj"]))

        assert records == [
            {
                "parent_qn": "pkg",
                "parent_name": "pkg",
                "child_label": "Module",
                "child_qn": "pkg.mod",
                "child_name": "mod",
            }
        ]


class TestGetDiagramInheritance:
    async def test_child_parent_edge(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        base = _entity("Base", "mod.Base", label=NodeLabel.TYPE_DEF)
        child = _entity("Child", "mod.Child", label=NodeLabel.TYPE_DEF, kind="class")
        rel = ParsedRelationship(from_qualified_name="proj:mod.Child", rel_type=RelType.INHERITS, to_name="Base")
        await client.upsert_file_entities("proj", "mod.py", [base, child], [rel])
        # INHERITS resolves post-batch now (the base is usually external and its
        # ExternalSymbol does not exist until imports resolve), same as IMPORTS above.
        await client.resolve_inherits("proj", [rel])

        records = await client.get_diagram_inheritance("proj", "", 30, view=View.base(["proj"]))

        assert records == [
            {
                "child_name": "Child",
                "child_qn": "mod.Child",
                "child_kind": "class",
                "parent_name": "Base",
                "parent_qn": "mod.Base",
            }
        ]


class TestGetDiagramModuleDetail:
    async def test_module_entities_methods_and_inheritance(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        module = _entity("mod", "pkg.mod", label=NodeLabel.MODULE, file_path="pkg/mod.py")
        base = _entity("Base", "pkg.mod.Base", label=NodeLabel.TYPE_DEF)
        widget = _entity("Widget", "pkg.mod.Widget", label=NodeLabel.TYPE_DEF)
        method = _entity("run", "pkg.mod.Widget.run")
        rels = [
            ParsedRelationship(
                from_qualified_name="proj:pkg.mod", rel_type=RelType.DEFINES, to_name="proj:pkg.mod.Base"
            ),
            ParsedRelationship(
                from_qualified_name="proj:pkg.mod", rel_type=RelType.DEFINES, to_name="proj:pkg.mod.Widget"
            ),
            ParsedRelationship(
                from_qualified_name="proj:pkg.mod.Widget",
                rel_type=RelType.DEFINES,
                to_name="proj:pkg.mod.Widget.run",
            ),
            ParsedRelationship(from_qualified_name="proj:pkg.mod.Widget", rel_type=RelType.INHERITS, to_name="Base"),
        ]
        await client.upsert_file_entities("proj", "pkg/mod.py", [module, base, widget, method], rels)
        # INHERITS resolves post-batch now (the base is usually external and its
        # ExternalSymbol does not exist until imports resolve), same as IMPORTS above.
        await client.resolve_inherits("proj", [r for r in rels if r.rel_type == RelType.INHERITS])

        detail = await client.get_diagram_module_detail("proj", "pkg/mod", 30, view=View.base(["proj"]))

        assert detail is not None
        assert detail["module"]["qn"] == "pkg.mod"
        assert {e["qn"] for e in detail["entities"]} == {"pkg.mod.Base", "pkg.mod.Widget"}
        assert detail["methods"] == [
            {"class_qn": "pkg.mod.Widget", "class_name": "Widget", "name": "run", "vis": "public", "kind": "function"}
        ]
        assert detail["inherits"] == [
            {"child_qn": "pkg.mod.Widget", "child_name": "Widget", "parent_qn": "pkg.mod.Base", "parent_name": "Base"}
        ]

    async def test_no_matching_module_returns_none(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()

        detail = await client.get_diagram_module_detail("proj", "nonexistent/path", 30, view=View.base(["proj"]))

        assert detail is None


# ---------------------------------------------------------------------------
# Context expansion / navigation (search/engine.py's expand_context) —
# SQL ports of GraphClient's expand_context methods.
# ---------------------------------------------------------------------------


class TestGetEntityByUid:
    async def test_returns_node_or_none(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])

        node = await client.get_entity_by_uid("proj:mod.f", view=View())
        assert node is not None
        assert node["uid"] == "proj:mod.f"
        assert await client.get_entity_by_uid("proj:mod.missing", view=View()) is None

    async def test_label_mismatch_returns_none(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])

        assert await client.get_entity_by_uid("proj:mod.f", label="TypeDef", view=View()) is None
        assert await client.get_entity_by_uid("proj:mod.f", label="Callable", view=View()) is not None


class TestGetDefiningParentAndSiblings:
    async def test_parent_and_siblings(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        parent = _entity("MyClass", "mod.MyClass", label=NodeLabel.TYPE_DEF)
        m1 = _entity("m1", "mod.MyClass.m1")
        m2 = _entity("m2", "mod.MyClass.m2")
        rels = [
            ParsedRelationship(
                from_qualified_name="proj:mod.MyClass", rel_type=RelType.DEFINES, to_name="proj:mod.MyClass.m1"
            ),
            ParsedRelationship(
                from_qualified_name="proj:mod.MyClass", rel_type=RelType.DEFINES, to_name="proj:mod.MyClass.m2"
            ),
        ]
        await client.upsert_file_entities("proj", "mod.py", [parent, m1, m2], rels)

        p = await client.get_defining_parent("proj:mod.MyClass.m1", view=View())
        assert p is not None
        assert p["uid"] == "proj:mod.MyClass"

        siblings = await client.get_sibling_entities("proj:mod.MyClass.m1", 10, view=View())
        assert {s["uid"] for s in siblings} == {"proj:mod.MyClass.m2"}

        assert await client.get_defining_parent("proj:mod.MyClass", view=View()) is None


class TestGetPackageDocstring:
    async def test_walks_up_to_nearest_module(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        module = _entity("mod", "pkg.mod", label=NodeLabel.MODULE, docstring="Module docs.")
        cls = _entity("MyClass", "pkg.mod.MyClass", label=NodeLabel.TYPE_DEF)
        method = _entity("method", "pkg.mod.MyClass.method")
        rels = [
            ParsedRelationship(
                from_qualified_name="proj:pkg.mod", rel_type=RelType.DEFINES, to_name="proj:pkg.mod.MyClass"
            ),
            ParsedRelationship(
                from_qualified_name="proj:pkg.mod.MyClass",
                rel_type=RelType.DEFINES,
                to_name="proj:pkg.mod.MyClass.method",
            ),
        ]
        await client.upsert_file_entities("proj", "pkg/mod.py", [module, cls, method], rels)

        assert await client.get_package_docstring("proj:pkg.mod.MyClass.method", view=View()) == "Module docs."

    async def test_no_enclosing_module_returns_none(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])

        assert await client.get_package_docstring("proj:mod.f", view=View()) is None


class TestGetCallersAndCallees:
    async def test_multi_hop_traversal_filters_by_callable_label(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        a, b, c = _entity("a", "mod.a"), _entity("b", "mod.b"), _entity("c", "mod.c")
        await client.upsert_file_entities("proj", "mod.py", [a, b, c], [])
        await _insert_edge(client, "proj:mod.a", "proj:mod.b", "CALLS")
        await _insert_edge(client, "proj:mod.b", "proj:mod.c", "CALLS")

        callers = await client.get_callers("proj:mod.c", "", 2, 10, view=View())
        assert {r["uid"] for r in callers} == {"proj:mod.a", "proj:mod.b"}

        callees = await client.get_callees("proj:mod.a", "", 2, 10, view=View())
        assert {r["uid"] for r in callees} == {"proj:mod.b", "proj:mod.c"}

    async def test_label_mismatch_on_target_returns_empty(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        a, b = _entity("a", "mod.a"), _entity("b", "mod.b")
        await client.upsert_file_entities("proj", "mod.py", [a, b], [])
        await _insert_edge(client, "proj:mod.a", "proj:mod.b", "CALLS")

        assert await client.get_callers("proj:mod.b", "TypeDef", 1, 10, view=View()) == []


class TestGetLinkedDocs:
    async def test_returns_docs_with_anchor_metadata(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        target = _entity("f", "mod.f")
        doc = _entity("doc", "note:doc", label=NodeLabel.NOTE, kind="note", file_path="doc.md")
        await client.upsert_file_entities("proj", "mod.py", [target], [])
        await client.upsert_file_entities("proj", "doc.md", [doc], [])
        await _insert_edge(
            client,
            "proj:note:doc",
            "proj:mod.f",
            "DOCUMENTS",
            {"link_type": "anchor", "stale": False, "anchor_hash": "h1"},
        )

        docs = await client.get_linked_docs("proj:mod.f", "", 10, view=View())

        assert len(docs) == 1
        assert docs[0]["node"]["uid"] == "proj:note:doc"
        assert docs[0]["link_type"] == "anchor"
        assert docs[0]["stale"] is False
        assert docs[0]["anchor_hash"] == "h1"


class TestGetNodeExactMatches:
    async def test_matches_by_uid_and_name(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("my_func", "mod.my_func")], [])

        by_uid = await client.get_node_exact_matches("proj:mod.my_func", "", 5, view=View())
        assert any(r["n"]["uid"] == "proj:mod.my_func" for r in by_uid)

        by_name = await client.get_node_exact_matches("my_func", "", 5, view=View())
        assert any(r["n"]["uid"] == "proj:mod.my_func" for r in by_name)


class TestGetNodePartialMatches:
    async def test_suffix_scores_highest(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("target_fn", "pkg.mod.target_fn")], [])

        results = await client.get_node_partial_matches("target_fn", "", 5, view=View())

        # The uid can legitimately appear in more than one branch (here: both the
        # suffix and contains branches) — callers (mcp.py's get_node) dedupe by
        # picking the max score per uid, so check that, not a single collapsed entry.
        best_score = max(r["_match_score"] for r in results if r["n"]["uid"] == "proj:pkg.mod.target_fn")
        assert best_score == 3  # suffix (.target_fn) is the highest-scored branch


class TestGetLabelCounts:
    async def test_counts_grouped_by_label(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities(
            "proj",
            "mod.py",
            [_entity("f", "mod.f"), _entity("g", "mod.g"), _entity("C", "mod.C", label=NodeLabel.TYPE_DEF)],
            [],
        )

        counts = await client.get_label_counts()

        assert counts["Callable"] == 2
        assert counts["TypeDef"] == 1


class TestGetProjectDependencyEdges:
    async def test_project_to_project_edges(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.merge_project_node("app")
        await client.merge_project_node("lib")
        await _insert_edge(client, "app", "lib", "DEPENDS_ON")

        edges = await client.get_project_dependency_edges()

        assert edges == [{"from_proj": "app", "to_proj": "lib"}]


class TestGetExistingUids:
    async def test_returns_only_existing(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])

        existing = await client.get_existing_uids(["proj:mod.f", "proj:mod.missing"], view=View())

        assert existing == {"proj:mod.f"}

    async def test_empty_input_returns_empty_set(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        assert await client.get_existing_uids([], view=View()) == set()

    async def test_a_base_view_drops_hidden_projects_and_an_overlay_is_refused(self, client: SqliteGraphClient) -> None:
        """Plan C10: the dream-mode reads take a view, and this backend answers base views only."""
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])
        await client.upsert_file_entities("proj@wt", "mod.py", [_entity("f", "mod.f", project="proj@wt")], [])
        wanted = ["proj:mod.f", "proj@wt:mod.f"]

        assert await client.get_existing_uids(wanted, view=View()) == set(wanted)
        assert await client.get_existing_uids(wanted, view=View.base(["proj"], hidden=["proj@wt"])) == {"proj:mod.f"}
        with pytest.raises(ValueError, match="answers only a base view"):
            await client.get_orphan_notes(view=View(view="proj@wt"))


class TestGetOrphanNotes:
    async def test_note_without_links_to_is_orphan(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        orphan = _entity("orphan", "note:orphan", label=NodeLabel.NOTE, kind="note", file_path="orphan.md")
        linked_a = _entity("a", "note:a", label=NodeLabel.NOTE, kind="note", file_path="a.md")
        linked_b = _entity("b", "note:b", label=NodeLabel.NOTE, kind="note", file_path="b.md")
        await client.upsert_file_entities("proj", "orphan.md", [orphan], [])
        await client.upsert_file_entities("proj", "a.md", [linked_a], [])
        await client.upsert_file_entities("proj", "b.md", [linked_b], [])
        await _insert_edge(client, "proj:note:a", "proj:note:b", "LINKS_TO")

        orphans = await client.get_orphan_notes(view=View())

        assert {n["uid"] for n in orphans} == {"proj:note:orphan"}


class TestGetBrokenAnchorNotes:
    async def test_unresolved_anchors_flagged(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        note = _entity("n", "note:n", label=NodeLabel.NOTE, kind="note", file_path="n.md")
        clean = _entity("clean", "note:clean", label=NodeLabel.NOTE, kind="note", file_path="clean.md")
        await client.upsert_file_entities("proj", "n.md", [note], [])
        await client.upsert_file_entities("proj", "clean.md", [clean], [])
        await client.apply_property_enrichments(
            [PropertyEnrichment(qualified_name="proj:note:n", properties={"unresolved_anchors": ["missing-target"]})]
        )

        broken = await client.get_broken_anchor_notes(view=View())

        assert len(broken) == 1
        assert broken[0]["uid"] == "proj:note:n"
        assert broken[0]["unresolved_anchors"] == ["missing-target"]


class TestGetInboxNotePaths:
    async def test_draft_kind_and_inbox_path_included(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        draft = _entity("d", "note:d", label=NodeLabel.NOTE, kind="draft", file_path="d.md")
        inbox = _entity("i", "note:i", label=NodeLabel.NOTE, kind="note", file_path="wiki/inbox/i.md")
        settled = _entity("s", "note:s", label=NodeLabel.NOTE, kind="note", file_path="wiki/notes/s.md")
        await client.upsert_file_entities("proj", "d.md", [draft], [])
        await client.upsert_file_entities("proj", "wiki/inbox/i.md", [inbox], [])
        await client.upsert_file_entities("proj", "wiki/notes/s.md", [settled], [])

        paths = await client.get_inbox_note_paths(view=View())

        assert set(paths) == {"d.md", "wiki/inbox/i.md"}


class TestGetNotesForDedup:
    async def test_returns_every_note_with_a_nullable_vector(self, tmp_path: Path) -> None:
        """Unembedded notes must come back too.

        They were filtered out when this only served the cosine scan, which meant a note
        without a vector was invisible to duplicate detection entirely — and dropped
        embeds make that common. Title blocking needs them (ATL-130).
        """
        dim = 3
        async with SqliteGraphClient(tmp_path / "graph.sqlite3", dimension=dim) as client:
            await client.ensure_schema()
            with_emb = _entity("a", "note:a", label=NodeLabel.NOTE, kind="note", file_path="a.md")
            without_emb = _entity("b", "note:b", label=NodeLabel.NOTE, kind="note", file_path="b.md")
            await client.upsert_file_entities("proj", "a.md", [with_emb], [])
            await client.upsert_file_entities("proj", "b.md", [without_emb], [])
            await client.write_embeddings([("proj:note:a", [1.0, 2.0, 3.0])])

            rows = {r["uid"]: r for r in await client.get_notes_for_dedup(view=View())}

            assert set(rows) == {"proj:note:a", "proj:note:b"}
            assert rows["proj:note:a"]["embedding"] == [1.0, 2.0, 3.0]
            assert rows["proj:note:b"]["embedding"] is None
            assert rows["proj:note:a"]["name"] == "a"


# ---------------------------------------------------------------------------
# Config references (EnvVar / ResourceFile) + reference-counted GC
# ---------------------------------------------------------------------------


def _env_ref(from_uid: str, name: str, **props: Any) -> ParsedRelationship:
    return ParsedRelationship(
        from_qualified_name=from_uid, rel_type=RelType.READS_ENV, to_name=name, properties=dict(props)
    )


def _file_ref(from_uid: str, path: str, **props: Any) -> ParsedRelationship:
    return ParsedRelationship(
        from_qualified_name=from_uid, rel_type=RelType.REFERENCES_FILE, to_name=path, properties=dict(props)
    )


async def _node_row(client: SqliteGraphClient, uid: str) -> Any:
    conn = await client._get_conn()
    cur = await conn.execute(
        "SELECT labels, project_name, name, qualified_name, props_json FROM nodes WHERE uid = ?", (uid,)
    )
    row = await cur.fetchone()
    await cur.close()
    return row


async def _scalar(client: SqliteGraphClient, sql: str, params: tuple[Any, ...] = ()) -> Any:
    conn = await client._get_conn()
    cur = await conn.execute(sql, params)
    row = await cur.fetchone()
    await cur.close()
    return row[0] if row else None


class TestResolveConfigRefs:
    async def test_creates_global_env_var_and_scoped_resource_file(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])

        await client.resolve_config_refs(
            "proj", [_env_ref("proj:mod.f", "DATABASE_URL"), _file_ref("proj:mod.f", "./data/fixtures.json")]
        )

        env = await _node_row(client, "env/DATABASE_URL")
        assert env[:4] == ("EnvVar", GLOBAL_PROJECT, "DATABASE_URL", "env/DATABASE_URL")
        res = await _node_row(client, "proj:res/data/fixtures.json")
        assert res[:4] == ("ResourceFile", "proj", "fixtures.json", "res/data/fixtures.json")

    async def test_stores_names_not_values(self, client: SqliteGraphClient) -> None:
        """A default argument is a live-secret channel — nothing from the
        reference's properties may be persisted on the node, the edge, or the
        BM25 document.
        """
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])
        secret = "sk-live-abc123"

        await client.resolve_config_refs("proj", [_env_ref("proj:mod.f", "API_KEY", default=secret, value=secret)])

        assert await _scalar(client, "SELECT props_json FROM nodes WHERE uid = 'env/API_KEY'") == "{}"
        assert await _scalar(client, "SELECT props_json FROM edges WHERE rel_type = 'READS_ENV'") == "{}"
        fts_text = await _scalar(client, "SELECT text FROM text_envvar WHERE uid = 'env/API_KEY'")
        assert secret not in fts_text

    async def test_env_var_is_text_searchable_from_a_scoped_search(self, client: SqliteGraphClient) -> None:
        """A project-scoped search must still surface the global node — the
        whole point of making these labels text-searchable.
        """
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])
        await client.resolve_config_refs("proj", [_env_ref("proj:mod.f", "DATABASE_URL")])

        hits = await client.text_search("DATABASE_URL", project="proj", view=View.base(["proj"]))

        assert [h["node"]["uid"] for h in hits] == ["env/DATABASE_URL"]

    async def test_reresolve_is_idempotent(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])
        rels = [_env_ref("proj:mod.f", "X")]

        await client.resolve_config_refs("proj", rels)
        await client.resolve_config_refs("proj", rels)

        assert await _scalar(client, "SELECT COUNT(*) FROM edges WHERE rel_type = 'READS_ENV'") == 1


class TestGcOrphanedReferenceNodes:
    async def test_keeps_referenced_nodes(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])
        await client.resolve_config_refs(
            "proj", [_env_ref("proj:mod.f", "KEEP"), _file_ref("proj:mod.f", "data/keep.json")]
        )

        assert await client.gc_orphaned_reference_nodes() == 0

        assert await _node_row(client, "env/KEEP") is not None
        assert await _node_row(client, "proj:res/data/keep.json") is not None

    async def test_sweeps_node_after_its_last_reference_disappears(self, client: SqliteGraphClient) -> None:
        """The end-to-end reference-counting contract: re-upserting the file
        without the reference drops the edge (relationship recreation), and the
        sweep then reclaims the now-unreferenced node.
        """
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])
        await client.resolve_config_refs("proj", [_env_ref("proj:mod.f", "GONE")])
        assert await _node_row(client, "env/GONE") is not None

        # Reparse the same file with changed content and no config refs at all.
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f", content_hash="h2")], [])

        assert await client.gc_orphaned_reference_nodes() == 1
        assert await _node_row(client, "env/GONE") is None

    async def test_sweep_also_clears_the_fts_row(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])
        await client.resolve_config_refs("proj", [_env_ref("proj:mod.f", "GONE")])
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f", content_hash="h2")], [])

        await client.gc_orphaned_reference_nodes()

        assert await client.text_search("GONE", view=View()) == []

    async def test_survives_while_one_of_two_referrers_remains(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "a.py", [_entity("f", "a.f", file_path="a.py")], [])
        await client.upsert_file_entities("proj", "b.py", [_entity("g", "b.g", file_path="b.py")], [])
        await client.resolve_config_refs("proj", [_env_ref("proj:a.f", "SHARED"), _env_ref("proj:b.g", "SHARED")])

        await client.upsert_file_entities(
            "proj", "a.py", [_entity("f", "a.f", file_path="a.py", content_hash="h2")], []
        )

        assert await client.gc_orphaned_reference_nodes() == 0
        assert await _node_row(client, "env/SHARED") is not None

    async def test_project_deletion_orphans_the_global_env_var(self, client: SqliteGraphClient) -> None:
        """``delete_project_data`` cannot reach a ``_global`` node — the sweep is
        what stops deleted projects from leaking env vars forever.
        """
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f")], [])
        await client.resolve_config_refs("proj", [_env_ref("proj:mod.f", "ORPHANED")])

        await client.delete_project_data("proj")
        assert await _node_row(client, "env/ORPHANED") is not None  # survived the project wipe

        assert await client.gc_orphaned_reference_nodes() == 1
        assert await _node_row(client, "env/ORPHANED") is None


# ---------------------------------------------------------------------------
# LIKE wildcard containment (ATL-112)
# ---------------------------------------------------------------------------


class TestLikeMetacharacters:
    """User text reaches SQL ``LIKE``, where ``_`` and ``%`` are wildcards.

    Both are ordinary characters in the identifiers this backend searches, so an
    unescaped query silently returns the wrong rows rather than failing.
    """

    async def test_underscore_does_not_match_an_arbitrary_character(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities(
            "proj",
            "mod.py",
            [_entity("get_node", "mod.get_node"), _entity("getXnode", "mod.getXnode")],
            [],
        )

        found = await client.graph_search("get_node", project="proj", view=View.base(["proj"]))

        assert {r["node"]["name"] for r in found} == {"get_node"}, "`_` matched any character"

    async def test_a_percent_query_does_not_match_everything(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities(
            "proj",
            "mod.py",
            [_entity("alpha", "mod.alpha"), _entity("beta", "mod.beta")],
            [],
        )

        found = await client.graph_search("%", project="proj", view=View.base(["proj"]))

        assert found == [], "a bare `%` matched every node in the project"

    async def test_get_node_by_name_escapes_too(self, client: SqliteGraphClient) -> None:
        """The same trap in the second cascade — fixing one site is not fixing the bug."""
        await client.ensure_schema()
        await client.upsert_file_entities(
            "proj",
            "mod.py",
            [_entity("do_thing", "mod.do_thing"), _entity("doXthing", "mod.doXthing")],
            [],
        )

        found = await client.get_node_partial_matches("do_thing", "", 20, view=View())

        assert {r["n"]["name"] for r in found} == {"do_thing"}

    async def test_an_escaped_query_still_finds_its_literal_match(self, client: SqliteGraphClient) -> None:
        """Escaping must not break the ordinary case it exists to protect."""
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("get_node", "mod.get_node")], [])

        assert len(await client.graph_search("get_node", project="proj", view=View.base(["proj"]))) == 1
        assert len(await client.graph_search("t_no", project="proj", view=View.base(["proj"]))) == 1, (
            "substring search still works"
        )


# ---------------------------------------------------------------------------
# Structural edges under resolved_only (ATL-112, ADR-0028)
# ---------------------------------------------------------------------------


class TestStructuralEdgesAreResolved:
    """An absent ``confidence`` means structural, which means resolved.

    Memgraph reads ``coalesce(r.confidence, 'resolved')``. SQLite compared
    ``json_extract`` directly, which yields NULL for an edge that never carried the
    property — so ``resolved_only`` dropped every DEFINES, IMPORTS and INHERITS edge
    while keeping the ambiguous CALLS that do carry it. It hid the best evidence in the
    graph and kept the worst.
    """

    @staticmethod
    async def _seed(client: SqliteGraphClient) -> None:
        await client.upsert_file_entities(
            "proj",
            "mod.py",
            [
                _entity("target", "mod.target"),
                _entity("structural_caller", "mod.structural_caller"),
                _entity("resolved_caller", "mod.resolved_caller"),
                _entity("guessing_caller", "mod.guessing_caller"),
            ],
            [],
        )
        # No confidence property at all — a structural edge.
        await _insert_edge(client, "proj:mod.structural_caller", "proj:mod.target", "USES_TYPE", {})
        await _insert_edge(client, "proj:mod.resolved_caller", "proj:mod.target", "CALLS", {"confidence": "resolved"})
        await _insert_edge(client, "proj:mod.guessing_caller", "proj:mod.target", "CALLS", {"confidence": "ambiguous"})

    async def test_a_structural_dependent_is_not_flagged_as_a_guess(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await self._seed(client)

        entries = await client.compute_blast_radius("proj:mod.target", "in", ("CALLS", "USES_TYPE"), 3, view=View())
        by_uid = {e["uid"]: e for e in entries}

        assert by_uid["proj:mod.structural_caller"]["ambiguous_only"] is False
        assert by_uid["proj:mod.resolved_caller"]["ambiguous_only"] is False

    async def test_an_ambiguous_dependent_is_still_flagged(self, client: SqliteGraphClient) -> None:
        """The fix must not make everything look resolved."""
        await client.ensure_schema()
        await self._seed(client)

        entries = await client.compute_blast_radius("proj:mod.target", "in", ("CALLS", "USES_TYPE"), 3, view=View())
        by_uid = {e["uid"]: e for e in entries}

        assert by_uid["proj:mod.guessing_caller"]["ambiguous_only"] is True


# ---------------------------------------------------------------------------
# Dead-code exclusions (ATL-112)
# ---------------------------------------------------------------------------


class TestDeadCodeExclusions:
    """The one finding a user might act on by deleting code.

    Each exclusion below was measured as 100% false-positive on the Memgraph side before
    it was added there. SQLite carried the same predicate minus four of them, so it
    reported live code as dead — a miss costs nothing, a false positive costs working
    code.
    """

    @staticmethod
    async def _seed(client: SqliteGraphClient, entities: list[Any]) -> None:
        await client.upsert_file_entities("proj", "mod.py", entities, [])

    async def _dead(self, client: SqliteGraphClient) -> set[str]:
        return {r["name"] for r in await client.get_dead_code_candidates("proj", "", view=View.base(["proj"]))}

    async def test_a_referenced_callable_is_alive(self, client: SqliteGraphClient) -> None:
        """REFERENCES is proof of life: handed to a registry, the framework calls it."""
        await client.ensure_schema()
        await self._seed(client, [_entity("handler", "mod.handler"), _entity("register", "mod.register")])
        await _insert_edge(client, "proj:mod.register", "proj:mod.handler", "REFERENCES", {})

        assert "handler" not in await self._dead(client)

    async def test_a_permission_grant_is_not_proof_of_life(self, client: SqliteGraphClient) -> None:
        """Being *visible to* a profile is not being *used by* anything.

        A permission set gives every Apex class it grants an inbound IMPORTS, so from
        the moment permission sets were indexed the plain `NOT ()-[...]->(n)` test was
        false for every granted class — and in a real org most Apex is granted
        somewhere. The analysis returned zero dead Apex: a green answer over a
        denominator the grants had driven to zero, which is the worst shape a
        regression can take here.
        """
        await client.ensure_schema()
        await self._seed(
            client,
            [
                _entity("UnusedService", "apex.UnusedService", label=NodeLabel.TYPE_DEF, kind="class"),
                _entity("Admin", "permset.Admin", label=NodeLabel.VALUE, kind="permission_set"),
            ],
        )
        await _insert_edge(client, "proj:permset.Admin", "proj:apex.UnusedService", "IMPORTS", {})

        assert "UnusedService" in await self._dead(client)

    async def test_a_real_reference_still_proves_life(self, client: SqliteGraphClient) -> None:
        """The ablation for the test above: the exclusion is on the SOURCE's kind, not
        on IMPORTS itself, so an ordinary IMPORTS from real code still counts."""
        await client.ensure_schema()
        await self._seed(
            client,
            [
                _entity("UsedService", "apex.UsedService", label=NodeLabel.TYPE_DEF, kind="class"),
                _entity("Caller", "apex.Caller", label=NodeLabel.TYPE_DEF, kind="class"),
            ],
        )
        await _insert_edge(client, "proj:apex.Caller", "proj:apex.UsedService", "IMPORTS", {})

        assert "UsedService" not in await self._dead(client)

    async def test_an_override_is_reached_through_its_base(self, client: SqliteGraphClient) -> None:
        """Liveness is an OUTBOUND test here — the override runs when the base is called."""
        await client.ensure_schema()
        await self._seed(client, [_entity("_pre_run", "mod._pre_run"), _entity("base_pre_run", "mod.base_pre_run")])
        await _insert_edge(client, "proj:mod._pre_run", "proj:mod.base_pre_run", "OVERRIDES", {})

        assert "_pre_run" not in await self._dead(client)

    async def test_a_decorated_callable_is_registered_not_dead(self, client: SqliteGraphClient) -> None:
        """`@app.command()` IS the inbound edge, but no relationship records it."""
        await client.ensure_schema()
        decorated = _entity("mine_git_history", "mod.mine_git_history")
        decorated.extra_properties["decorator_name"] = "app.command"
        await self._seed(client, [decorated])

        assert "mine_git_history" not in await self._dead(client)

    async def test_a_property_is_read_not_called(self, client: SqliteGraphClient) -> None:
        """Zero inbound edges is the expected state for a property, not evidence."""
        await client.ensure_schema()
        await self._seed(client, [_entity("ok", "mod.ok", kind="property")])

        assert "ok" not in await self._dead(client)

    async def test_a_genuinely_unreferenced_function_is_still_reported(self, client: SqliteGraphClient) -> None:
        """The exclusions must not empty the result — then the tool would be useless."""
        await client.ensure_schema()
        await self._seed(client, [_entity("orphan", "mod.orphan")])

        assert "orphan" in await self._dead(client)


class TestFrontmatterIsReplacedNotMerged:
    """`json_patch` recurses into nested objects; Cypher's `SET n +=` does not."""

    @staticmethod
    def _note(frontmatter: dict[str, Any] | None, *, content_hash: str) -> ParsedEntity:
        return ParsedEntity(
            name="A note",
            qualified_name="proj:note:n",
            label=NodeLabel.NOTE,
            kind="note",
            line_start=1,
            line_end=3,
            file_path="wiki/n.md",
            content_hash=content_hash,
            extra_properties={"frontmatter": frontmatter},
        )

    async def test_a_deleted_frontmatter_key_disappears(self, client: SqliteGraphClient) -> None:
        await client.upsert_file_entities("proj", "wiki/n.md", [self._note({"a": 1, "b": 2}, content_hash="h1")], [])
        await client.upsert_file_entities("proj", "wiki/n.md", [self._note({"a": 1}, content_hash="h2")], [])

        props = json.loads((await _node_row(client, "proj:note:n"))[4])
        assert props["frontmatter"] == {"a": 1}, "RFC 7396 merged the old map instead of replacing it"

    async def test_removing_the_block_entirely_clears_the_property(self, client: SqliteGraphClient) -> None:
        await client.upsert_file_entities("proj", "wiki/n.md", [self._note({"a": 1}, content_hash="h1")], [])
        await client.upsert_file_entities("proj", "wiki/n.md", [self._note(None, content_hash="h2")], [])

        props = json.loads((await _node_row(client, "proj:note:n"))[4])
        assert "frontmatter" not in props

    async def test_other_properties_survive_the_replacement(self, client: SqliteGraphClient) -> None:
        """json_remove targets one path — the rest of props_json must be untouched."""
        await client.upsert_file_entities("proj", "wiki/n.md", [self._note({"a": 1}, content_hash="h1")], [])
        await client.upsert_file_entities("proj", "wiki/n.md", [self._note({"b": 2}, content_hash="h2")], [])

        props = json.loads((await _node_row(client, "proj:note:n"))[4])
        assert props["frontmatter"] == {"b": 2}
        assert props["line_start"] == 1
        assert props["visibility"] == "public"


# ---------------------------------------------------------------------------
# ATL-146 — a manifest version is one project's statement about a package
# ---------------------------------------------------------------------------


async def _dependency_versions(client: SqliteGraphClient, project: str) -> dict[str, str | None]:
    """What ``Project -[DEPENDS_ON]-> ExternalPackage`` records for *project*.

    Reads the edge rows straight out of SQL rather than through
    ``get_structure_overview``, so a reader-side bug cannot mask a writer-side one — the
    whole point of moving the version was that the writer stops colliding, and a report
    that happens to return the right string proves nothing about where it lives.
    """
    conn = await client._get_conn()
    cur = await conn.execute(
        "SELECT ep.name, json_extract(d.props_json, '$.version') FROM edges d "
        "JOIN nodes ep ON ep.uid = d.to_uid "
        "WHERE d.rel_type = 'DEPENDS_ON' AND d.from_uid = ? AND ep.labels = 'ExternalPackage'",
        (project,),
    )
    rows = await cur.fetchall()
    await cur.close()
    return {str(name): version for name, version in rows}


async def _seed_importer(client: SqliteGraphClient, project: str, *packages: str) -> None:
    """A module in *project* importing *packages* — what actually mints ExternalPackages.

    ``update_external_package_versions`` MATCHes and never MERGEs, so seeding the import
    is not decoration: without it there is no node for the edge to land on. The Project
    node matters for the same reason on the other endpoint.
    """
    module = _entity("app", "app", project=project, label=NodeLabel.MODULE, kind="module", file_path="app.py")
    await client.upsert_file_entities(project, "app.py", [module], [])
    await client.merge_project_node(project)
    await client.resolve_imports(
        project,
        [
            # `parse_file` stamps the ecosystem on real output (ATL-194); a rel without it
            # mints `ext/unknown/<pkg>` and every uid below would address nothing.
            ParsedRelationship(
                from_qualified_name=f"{project}:app",
                rel_type=RelType.IMPORTS,
                to_name=pkg,
                properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
            )
            for pkg in packages
        ],
    )


class TestExternalPackageVersionsLiveOnTheDependencyEdge:
    """ATL-146: the version belongs to the dependency, not to the package."""

    async def test_two_projects_keep_their_own_versions_of_one_package(self, client: SqliteGraphClient) -> None:
        """The bug this story exists to fix, and the only reason the edge was worth adding.

        As a node property the version was stored on ``{project}:ext/{name}``, so it was
        survivable only while that uid stayed project-scoped. The moment two projects
        share one ExternalPackage node — which is what ATL-088 does — the second index
        overwrites the first last-writer-wins, silently and with no error. Asserting both
        values here is what makes globalization safe to attempt.
        """
        await client.ensure_schema()
        await _seed_importer(client, "app", "requests")
        await _seed_importer(client, "lib", "requests")

        await client.update_external_package_versions("app", {"pypi/requests": "2.31.0"})
        await client.update_external_package_versions("lib", {"pypi/requests": "2.28.0"})

        assert await _dependency_versions(client, "app") == {"requests": "2.31.0"}
        assert await _dependency_versions(client, "lib") == {"requests": "2.28.0"}

    async def test_the_version_is_not_left_on_the_package_node(self, client: SqliteGraphClient) -> None:
        """A leftover ``ep.version`` is worse than no version: it is the stale one.

        Two homes for one value means whichever reader was not updated keeps serving the
        first project to index, forever, and nothing in the graph marks it as stale.
        """
        await client.ensure_schema()
        await _seed_importer(client, "app", "requests")

        await client.update_external_package_versions("app", {"pypi/requests": "2.31.0"})

        props = json.loads((await _node_row(client, "app:ext/pypi/requests"))[4])
        assert "version" not in props

    async def test_a_package_dropped_from_the_manifest_loses_its_edge(self, client: SqliteGraphClient) -> None:
        """A stale node property was inert; a stale edge is a false assertion.

        ``requests`` no longer being in the manifest means the project no longer depends
        on it, and unlike a leftover property the edge is visible to every traversal and
        to the SBOM-shaped reads this edge exists to support.
        """
        await client.ensure_schema()
        await _seed_importer(client, "app", "requests", "loguru")

        await client.update_external_package_versions("app", {"pypi/requests": "2.31.0", "pypi/loguru": "0.7.2"})
        await client.update_external_package_versions("app", {"pypi/loguru": "0.7.2"})

        assert await _dependency_versions(client, "app") == {"loguru": "0.7.2"}

    async def test_a_version_write_leaves_project_to_project_edges_intact(self, client: SqliteGraphClient) -> None:
        """Two producers now share DEPENDS_ON, and only the target label keeps them apart.

        ``create_depends_on_edges`` writes Project -> Project; this writes
        Project -> ExternalPackage. The replace-not-accumulate delete here is scoped by a
        subselect on ``labels = 'ExternalPackage'``; drop that and every monorepo index
        erases the cross-project dependency graph on its way to writing a version.
        """
        await client.ensure_schema()
        await _seed_importer(client, "app", "requests")
        await client.merge_project_node("lib")
        await _insert_edge(client, "app", "lib", "DEPENDS_ON")

        await client.update_external_package_versions("app", {"pypi/requests": "2.31.0"})

        assert await client.get_project_dependency_edges() == [{"from_proj": "app", "to_proj": "lib"}]

    async def test_a_manifest_coordinate_nothing_imports_writes_no_edge(self, client: SqliteGraphClient) -> None:
        """The ``INSERT ... SELECT`` is the MATCH guard, and it has to be load-bearing.

        go.mod, pom.xml, build.gradle and composer.json name distribution coordinates
        that map to no import root, so most manifest keys match no node at all. The edges
        table has no foreign keys, so a plain ``INSERT ... VALUES`` would write one
        dangling Project -> nonexistent-uid row per declared coordinate in every
        Go/Java/PHP project — invisible until something joined through it.
        """
        await client.ensure_schema()
        await _seed_importer(client, "app", "requests")

        await client.update_external_package_versions(
            "app", {"pypi/requests": "2.31.0", "pypi/never-imported": "9.9.9"}
        )

        assert await _dependency_versions(client, "app") == {"requests": "2.31.0"}
        assert await _scalar(client, "SELECT COUNT(*) FROM edges WHERE rel_type = 'DEPENDS_ON'") == 1

    async def test_the_dependency_report_reads_the_version_off_the_edge(self, client: SqliteGraphClient) -> None:
        """``analyze_repo(analysis="structure")`` must be unchanged in output shape.

        Its ``external_dependencies`` rows are built straight from these keys, so a read
        that quietly returns ``None`` for every version would pass every existing
        assertion about the report — none of them look at the value.
        """
        await client.ensure_schema()
        await _seed_importer(client, "app", "requests", "loguru")
        await client.update_external_package_versions("app", {"pypi/requests": "2.31.0"})

        rows = (await client.get_structure_overview("app", "", 20, view=View.base(["app"])))["external_deps"]

        by_name = {r["package"]: r for r in rows}
        assert by_name["requests"] == {
            "package": "requests",
            "ecosystem": ECOSYSTEM_PYPI,
            "version": "2.31.0",
            "imported_by": 1,
        }
        # An imported-but-undeclared package still appears, unversioned — a plain join
        # would shrink the report to only the packages someone happened to pin, which is
        # most of them on any Go/Java/PHP project.
        assert by_name["loguru"] == {
            "package": "loguru",
            "ecosystem": ECOSYSTEM_PYPI,
            "version": None,
            "imported_by": 1,
        }

    async def test_another_projects_pin_does_not_leak_into_this_ones_report(self, client: SqliteGraphClient) -> None:
        """The report's join must be pinned to the reading project's own edge.

        Two DEPENDS_ON edges into one ExternalPackage is the shape ATL-088 creates and
        the reason the ``from_uid`` predicate exists, so the second edge is seeded by
        hand: while the node is still ``{project}:ext/{name}`` the two projects address
        different nodes and no join can collide, which makes the natural version of this
        test pass against a query missing the predicate. Written that way first, and it
        did.

        Both halves of the damage are asserted. Without the predicate the LEFT JOIN stops
        being 1:1 per package, so the sibling's pin is reported as this project's *and*
        the duplicate row inflates the ``imported_by`` count that ranks the whole list.
        """
        await client.ensure_schema()
        await _seed_importer(client, "app", "requests")
        await client.merge_project_node("lib")
        await client.update_external_package_versions("app", {"pypi/requests": "2.31.0"})
        await _insert_edge(client, "lib", "app:ext/pypi/requests", "DEPENDS_ON", {"version": "2.28.0"})

        rows = (await client.get_structure_overview("app", "", 20, view=View.base(["app"])))["external_deps"]

        assert rows == [{"package": "requests", "ecosystem": ECOSYSTEM_PYPI, "version": "2.31.0", "imported_by": 1}]

    async def test_a_rewired_cross_project_stub_leaves_no_dangling_version_edge(
        self, client: SqliteGraphClient
    ) -> None:
        """The inbound DEPENDS_ON must not keep a dead stub alive, nor outlive it.

        ``resolve_cross_project_imports`` deletes an ExternalPackage stub once nothing
        points at it. Before v18 nothing ever did, so a bare ``COUNT(*)`` over inbound
        edges was correct and dropping the node row alone left nothing behind. The
        version edge breaks both halves at once: it makes the count nonzero — so the stub
        would survive here while Memgraph's DETACH DELETE removed it, a silent backend
        divergence — and it outlives the node as a dangling row no sweep looks for.
        """
        await client.ensure_schema()
        await _seed_importer(client, "app", "shared")
        # The sibling project's real Package is what makes the stub resolvable — the
        # cross-project pass matches ExternalPackage.name against Package nodes.
        await client.merge_package_node("lib", "shared", "shared", "shared/")
        await client.update_external_package_versions("app", {"pypi/shared": "1.0.0"})

        assert await client.resolve_cross_project_imports(["app", "lib"]) == 1

        assert await _node_row(client, "app:ext/pypi/shared") is None, "the rewired stub survived its own version edge"
        assert await _scalar(client, "SELECT COUNT(*) FROM edges WHERE to_uid = ?", ("app:ext/pypi/shared",)) == 0


class TestV18VersionsMigrateOntoTheDependencyEdge:
    """A graph indexed before v18 keeps every version it had.

    These drive ``_migrate_v18_versions_moved_to_dependency_edge`` **directly** rather than
    through ``ensure_schema``, which they used to. Since ATL-194 a v17 graph runs v18 and
    then v20, and v20 deletes every external node so they can be re-minted under their
    ecosystem — so the edges v18 had just written were gone before the assertions ran, and
    the tests failed while both migrations were behaving exactly as designed.

    Calling v18 directly keeps its own guarantee pinned: a version cannot be re-derived
    from source text, so the move has to be a move. The composed v17 → v20 outcome is a
    different claim and is asserted by ``test_v20_drops_the_external_nodes_for_re_minting``
    below.
    """

    @staticmethod
    async def _seed_v17(client: SqliteGraphClient, project: str, package: str, version: str) -> None:
        """The pre-v18 shape: the version as a property of the ExternalPackage node."""
        await _seed_importer(client, project, package)
        conn = await client._get_conn()
        await conn.execute(
            "UPDATE nodes SET props_json = json_patch(props_json, ?) WHERE uid = ?",
            (json.dumps({"version": version}), f"{project}:ext/pypi/{package}"),
        )
        await client._set_schema_version(conn, 17)
        await conn.commit()

    async def test_the_migration_moves_the_version_rather_than_dropping_it(self, client: SqliteGraphClient) -> None:
        """A version cannot be re-derived from source text, so clear-and-reparse loses it.

        Every earlier migration on this backend hands the work back to the parser, which
        the file-hash gate makes cheap and certain. A version comes from a manifest read
        only during ``atlas index``, and nothing guarantees an index happens before
        someone calls ``analyze_repo(analysis="structure")`` — so dropping the property
        would report every dependency as unversioned for an unbounded window, with no
        error to explain it.
        """
        await client.ensure_schema()
        await self._seed_v17(client, "app", "requests", "2.31.0")

        await client._migrate_v18_versions_moved_to_dependency_edge(await client._get_conn())

        assert await _dependency_versions(client, "app") == {"requests": "2.31.0"}
        assert "version" not in json.loads((await _node_row(client, "app:ext/pypi/requests"))[4]), (
            "the stale node property is the one a not-yet-updated reader would pick"
        )

    async def test_a_package_whose_project_node_is_gone_keeps_its_version(self, client: SqliteGraphClient) -> None:
        """An orphan gets no edge, so removing its property turns "moved" into "dropped".

        The edge's ``from_uid`` is the Project node's uid; a package left behind by a
        deleted project has nowhere to move to. Gating the REMOVE on the value having
        actually landed is what keeps that value recoverable — and these are exactly the
        rows nobody would think to check, since the reader returns null for them either
        way.
        """
        await client.ensure_schema()
        await self._seed_v17(client, "app", "requests", "2.31.0")
        conn = await client._get_conn()
        await conn.execute("DELETE FROM nodes WHERE uid = ? AND labels = 'Project'", ("app",))
        await conn.commit()

        await client._migrate_v18_versions_moved_to_dependency_edge(conn)

        assert await _dependency_versions(client, "app") == {}
        props = json.loads((await _node_row(client, "app:ext/pypi/requests"))[4])
        assert props["version"] == "2.31.0"

    async def test_a_half_applied_migration_converges_on_the_second_pass(self, client: SqliteGraphClient) -> None:
        """``ensure_schema`` runs on every startup, so the move must survive being resumed.

        The state seeded here is the one with no reader: an edge already exists (a prior
        pass got as far as the INSERT) while the node still carries the property (the
        UPDATE did not land). The node property is the pre-v18 source of truth, so the
        second pass has to overwrite the edge rather than leave whatever is there —
        ``INSERT OR IGNORE`` would converge on the stale value and look identical in the
        row count. Seeding a *different* stale version is what tells the two apart.
        """
        await client.ensure_schema()
        await self._seed_v17(client, "app", "requests", "2.31.0")
        await _insert_edge(client, "app", "app:ext/pypi/requests", "DEPENDS_ON", {"version": "0.0.1-interrupted"})

        await client._migrate_v18_versions_moved_to_dependency_edge(await client._get_conn())

        assert await _dependency_versions(client, "app") == {"requests": "2.31.0"}
        assert await _scalar(client, "SELECT COUNT(*) FROM edges WHERE rel_type = 'DEPENDS_ON'") == 1

    async def test_v20_drops_the_external_nodes_for_re_minting(self, client: SqliteGraphClient) -> None:
        """The composed outcome a real v17 graph gets: v18 moves the versions, then v20
        deletes the external nodes entirely so they can be re-minted under their ecosystem.

        v18's work being discarded is not waste worth avoiding — it is one cheap UPDATE on
        rows that are about to go, and keeping the ladder's steps independent is worth more
        than skipping it. What matters is that nothing is left dangling: this backend has no
        foreign keys, so an untouched `edges` row would keep pointing at a deleted uid and
        `get_package_dependents` would join straight through it.
        """
        await client.ensure_schema()
        await self._seed_v17(client, "app", "requests", "2.31.0")

        await client.ensure_schema()

        assert await _node_row(client, "app:ext/pypi/requests") is None, "the external node survived v20"
        assert await _scalar(client, "SELECT COUNT(*) FROM edges WHERE rel_type = 'DEPENDS_ON'") == 0, (
            "a DEPENDS_ON edge outlived the node it pointed at"
        )
        assert await client.get_schema_version() == SCHEMA_VERSION


class TestSharedDatabaseAcrossCheckouts:
    """Several checkouts sharing one ``sqlite_data_dir`` (ADR-0057): a base view that hides the
    other checkouts is answered, not refused, and only an overlay view is."""

    _VIEW = View.base(["proj"], hidden=["proj@wt"])

    async def _seed(self, client: SqliteGraphClient) -> None:
        await client.ensure_schema()
        await client.upsert_file_entities("proj", "mod.py", [_entity("f", "mod.f", project="proj")], [])
        await client.upsert_file_entities("proj@wt", "mod.py", [_entity("f", "mod.f", project="proj@wt")], [])

    async def test_project_scoped_reads_answer_for_the_asking_project(self, client: SqliteGraphClient) -> None:
        await self._seed(client)

        candidates = await client.get_dead_code_candidates("proj", "", view=self._VIEW)
        found = await client.graph_search("f", projects=["proj"], view=self._VIEW)

        assert [c["name"] for c in candidates] == ["f"], "one copy: the asking project's, not the worktree's"
        assert {r["node"]["uid"] for r in found} == {"proj:mod.f"}

    async def test_get_node_lookups_exclude_hidden_checkouts(self, client: SqliteGraphClient) -> None:
        await self._seed(client)

        exact = await client.get_node_exact_matches("f", "", 10, view=self._VIEW)
        by_uid = await client.get_node_exact_matches("proj@wt:mod.f", "", 10, view=self._VIEW)
        partial = await client.get_node_partial_matches("mod.f", "", 10, view=self._VIEW)

        assert {r["n"]["uid"] for r in exact} == {"proj:mod.f"}
        assert by_uid == []
        assert {r["n"]["uid"] for r in partial} == {"proj:mod.f"}

    async def test_a_read_by_uid_still_reaches_a_hidden_checkout(self, client: SqliteGraphClient) -> None:
        """The documented gap: hidden is not applied to a read addressed by uid."""
        await self._seed(client)

        node = await client.get_entity_by_uid("proj@wt:mod.f", view=self._VIEW)

        assert node is not None

    async def test_an_overlay_view_is_refused(self, client: SqliteGraphClient) -> None:
        await self._seed(client)
        overlay = View.overlay(own=["proj@wt"], twins={"proj": "proj@wt"}, shadow_paths={"proj": ["mod.py"]})

        with pytest.raises(ValueError, match="holds no overlay and answers only a base view"):
            await client.get_dead_code_candidates("proj@wt", "", view=overlay)
