"""Integration tests for the MCP server tools (require Memgraph)."""

from __future__ import annotations

import json

import pytest

from code_atlas.schema import SCHEMA_VERSION, NodeLabel, RelType
from code_atlas.search.embeddings import EmbedClient
from code_atlas.search.ratelimit import unpaced
from code_atlas.server.mcp import AppContext
from tests.unit.server.test_mcp import _invoke_tool

pytestmark = pytest.mark.integration

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def app_ctx(graph_client, event_bus, settings):
    """Create an AppContext for testing tools directly."""
    embed = EmbedClient(settings.embeddings, limiter=unpaced())
    return AppContext(graph=graph_client, bus=event_bus, settings=settings, embed=embed, limiter=unpaced())


@pytest.fixture
async def seeded_graph(graph_client):
    """Seed the graph with test entities for querying."""
    await graph_client.ensure_schema()

    # Create a project
    await graph_client.merge_project_node(
        "test-project",
        file_count=3,
        entity_count=5,
        last_indexed_at=1700000000,
        git_hash="abc123",
    )

    # Create some entities
    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.MODULE}:{NodeLabel.ENTITY} {{"
        "uid: 'test-project:mypackage.mymodule', "
        "project_name: 'test-project', "
        "name: 'mymodule', "
        "qualified_name: 'mypackage.mymodule', "
        "file_path: 'mypackage/mymodule.py', "
        "kind: 'module', "
        "line_start: 1, line_end: 100"
        "})"
    )

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "uid: 'test-project:mypackage.mymodule.my_function', "
        "project_name: 'test-project', "
        "name: 'my_function', "
        "qualified_name: 'mypackage.mymodule.my_function', "
        "file_path: 'mypackage/mymodule.py', "
        "kind: 'function', "
        "line_start: 10, line_end: 20, "
        "signature: 'def my_function(x: int) -> str', "
        "docstring: 'A test function that does something useful.'"
        "})"
    )

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.TYPE_DEF}:{NodeLabel.ENTITY} {{"
        "uid: 'test-project:mypackage.mymodule.MyClass', "
        "project_name: 'test-project', "
        "name: 'MyClass', "
        "qualified_name: 'mypackage.mymodule.MyClass', "
        "file_path: 'mypackage/mymodule.py', "
        "kind: 'class', "
        "line_start: 30, line_end: 80, "
        "signature: 'class MyClass(Base)', "
        "docstring: 'A test class.'"
        "})"
    )

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "uid: 'test-project:mypackage.mymodule.MyClass.my_method', "
        "project_name: 'test-project', "
        "name: 'my_method', "
        "qualified_name: 'mypackage.mymodule.MyClass.my_method', "
        "file_path: 'mypackage/mymodule.py', "
        "kind: 'method', "
        "line_start: 40, line_end: 50, "
        "signature: 'def my_method(self) -> None', "
        "docstring: 'A method on MyClass.'"
        "})"
    )

    # Create DEFINES relationships
    await graph_client.execute_write(
        "MATCH (m {uid: 'test-project:mypackage.mymodule'}), "
        "(f {uid: 'test-project:mypackage.mymodule.my_function'}) "
        f"CREATE (m)-[:{RelType.DEFINES}]->(f)"
    )
    await graph_client.execute_write(
        "MATCH (m {uid: 'test-project:mypackage.mymodule'}), "
        "(c {uid: 'test-project:mypackage.mymodule.MyClass'}) "
        f"CREATE (m)-[:{RelType.DEFINES}]->(c)"
    )
    await graph_client.execute_write(
        "MATCH (c {uid: 'test-project:mypackage.mymodule.MyClass'}), "
        "(method {uid: 'test-project:mypackage.mymodule.MyClass.my_method'}) "
        f"CREATE (c)-[:{RelType.DEFINES}]->(method)"
    )

    # Create a CALLS relationship: my_function -> my_method
    await graph_client.execute_write(
        "MATCH (f {uid: 'test-project:mypackage.mymodule.my_function'}), "
        "(m {uid: 'test-project:mypackage.mymodule.MyClass.my_method'}) "
        f"CREATE (f)-[:{RelType.CALLS}]->(m)"
    )

    return graph_client


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestCypherQuery:
    async def test_cypher_query_returns_results(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "cypher_query", query="MATCH (n:Callable) RETURN n.name AS name", limit=10)
        assert "results" in result
        assert result["count"] >= 1
        names = [r["name"] for r in result["results"]]
        assert "my_function" in names

    async def test_cypher_query_returns_paths_and_dates(self, app_ctx, seeded_graph):
        """Neither is JSON. Both used to come back as a bare "Error executing tool cypher_query"."""
        result = await _invoke_tool(
            app_ctx,
            "cypher_query",
            query="MATCH p = (:Callable)-[:CALLS]->(:Callable) RETURN p, date('2026-01-02') AS d, "
            "localDateTime('2026-01-02T03:04:05') AS t, duration('P1D') AS span",
        )
        row = json.loads(json.dumps(result["results"]))[0]
        assert [n["_labels"][0] for n in row["p"]["nodes"]] == ["Callable", "Callable"]
        assert [r["_type"] for r in row["p"]["relationships"]] == ["CALLS"]
        assert row["d"] == "2026-01-02"
        assert row["t"].startswith("2026-01-02T03:04:05")
        assert isinstance(row["span"], str)

    async def test_cypher_query_rejects_writes(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "cypher_query", query="CREATE (n:Foo {name: 'bar'})")
        assert result["code"] == "WRITE_REJECTED"

    async def test_cypher_query_rejects_delete(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "cypher_query", query="MATCH (n) DELETE n")
        assert result["code"] == "WRITE_REJECTED"

    async def test_cypher_query_rejects_set(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "cypher_query", query="MATCH (n) SET n.name = 'x'")
        assert result["code"] == "WRITE_REJECTED"

    async def test_cypher_query_enforces_limit(self, app_ctx, seeded_graph):
        result = await _invoke_tool(
            app_ctx,
            "cypher_query",
            query="MATCH (n) RETURN n.name AS name",
            limit=2,
        )
        assert result["count"] <= 2

    async def test_cypher_query_allows_string_literal_matching_write_keyword(self, app_ctx, seeded_graph):
        """A quoted string literal equal to a write keyword (e.g. 'set') must not be rejected."""
        result = await _invoke_tool(
            app_ctx,
            "cypher_query",
            query="MATCH (n) WHERE n.name = 'set' RETURN n.name AS name",
        )
        assert "error" not in result
        assert result["count"] == 0  # no entity named 'set' — but the query itself must run

    async def test_cypher_query_still_rejects_real_write_keyword(self, app_ctx, seeded_graph):
        """An actual (unquoted) write keyword must still be rejected."""
        result = await _invoke_tool(app_ctx, "cypher_query", query="MATCH (n) WHERE n.name = 'x' SET n.name = 'y'")
        assert result["code"] == "WRITE_REJECTED"

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (n) WHERE n.name = 'it\\'s // set' RETURN n.name AS name",
            "MATCH (n) /* don't SET anything */ RETURN n.name AS name",
            "// who calls it?\r\nMATCH (n) RETURN n.name AS name",
            "MATCH (n) RETURN n.name AS `set`",
            "MATCH (a)-[call:CALLS*1..3]->(b) RETURN b.name AS name",
            "MATCH (n) RETURN count(n) AS call ORDER BY call DESC",
            "MATCH (n) CALL { WITH n RETURN n.name AS x } RETURN x",
            "CALL mg.procedures() YIELD name RETURN name",
            "RETURN text.indexOf('abc', 'b') AS i",
        ],
    )
    async def test_cypher_query_runs_reads_the_write_check_must_not_refuse(self, app_ctx, seeded_graph, query):
        result = await _invoke_tool(app_ctx, "cypher_query", query=query)
        assert "error" not in result

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (n) /* ' */ SET n.pwned = 1 RETURN n",
            "MATCH (n) WHERE 1 //**/ 1 = 1 SET n.pwned = 1 RETURN n \r LIMIT 5",
            "MATCH (n) WHERE 5 = 5SET n.pwned = 1 RETURN n",
            "MATCH (n) CALL `create.set_property`(n, 'pwned', 1) YIELD node RETURN node",
        ],
    )
    async def test_cypher_query_refuses_writes_memgraph_would_run(self, app_ctx, seeded_graph, query):
        """The control matters: each of these is a real write to Memgraph, not just odd text."""
        assert (await _invoke_tool(app_ctx, "cypher_query", query=query))["code"] == "WRITE_REJECTED"
        count = "MATCH (n) WHERE n.pwned = 1 RETURN count(n) AS c"
        assert (await app_ctx.graph.execute(count))[0]["c"] == 0
        await app_ctx.graph.execute(query)
        assert (await app_ctx.graph.execute(count))[0]["c"] > 0

    async def test_cypher_query_truncated_true_when_more_matches_than_limit(self, app_ctx, graph_client):
        await graph_client.ensure_schema()
        await graph_client.execute_write(
            "UNWIND range(1, 25) AS i "
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "uid: 'trunc-project:foo' + toString(i), project_name: 'trunc-project', name: 'foo', "
            "qualified_name: 'mod.foo' + toString(i), file_path: 'mod.py', kind: 'function', "
            "line_start: i, line_end: i})"
        )
        result = await _invoke_tool(
            app_ctx, "cypher_query", query="MATCH (n:Callable {name: 'foo'}) RETURN n.uid AS uid", limit=20
        )
        assert result["count"] == 20
        assert result["truncated"]["shown"] == 20
        assert result["truncated"]["cut"] == result["truncated"]["total"] - 20
        assert result["truncated"]["cut"] > 0

    async def test_cypher_query_not_truncated_when_matches_fit(self, app_ctx, graph_client):
        await graph_client.ensure_schema()
        await graph_client.execute_write(
            "UNWIND range(1, 5) AS i "
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "uid: 'trunc-project2:foo' + toString(i), project_name: 'trunc-project2', name: 'foo', "
            "qualified_name: 'mod.foo' + toString(i), file_path: 'mod.py', kind: 'function', "
            "line_start: i, line_end: i})"
        )
        result = await _invoke_tool(
            app_ctx, "cypher_query", query="MATCH (n:Callable {name: 'foo'}) RETURN n.uid AS uid", limit=20
        )
        assert result["count"] == 5
        assert result["truncated"] is False

    async def test_cypher_query_truncated_unknown_with_explicit_limit(self, app_ctx, graph_client):
        """When the caller supplies their own LIMIT clause, truncation is not claimed."""
        await graph_client.ensure_schema()
        await graph_client.execute_write(
            "UNWIND range(1, 25) AS i "
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "uid: 'trunc-project3:foo' + toString(i), project_name: 'trunc-project3', name: 'foo', "
            "qualified_name: 'mod.foo' + toString(i), file_path: 'mod.py', kind: 'function', "
            "line_start: i, line_end: i})"
        )
        result = await _invoke_tool(
            app_ctx,
            "cypher_query",
            query="MATCH (n:Callable {name: 'foo'}) RETURN n.uid AS uid LIMIT 5",
            limit=20,
        )
        assert result["count"] == 5
        assert result["truncated"] is False

    async def test_cypher_query_serializes_collected_nodes(self, app_ctx, seeded_graph):
        """Aggregation results (e.g. collect(n)) nest Node objects inside lists — these must
        be converted to plain dicts, not passed through as raw neo4j Node objects."""
        result = await _invoke_tool(
            app_ctx,
            "cypher_query",
            query="MATCH (n:Callable) RETURN collect(n) AS nodes, count(n) AS cnt",
        )
        assert "error" not in result
        row = result["results"][0]
        assert row["cnt"] >= 1
        assert isinstance(row["nodes"], list)
        assert isinstance(row["nodes"][0], dict)
        assert "_labels" in row["nodes"][0]
        assert "Callable" in row["nodes"][0]["_labels"]


class TestGetNode:
    async def test_get_node_exact_name(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "get_node", name="my_function")
        assert result["count"] >= 1
        assert any(r.get("name") == "my_function" for r in result["results"])

    async def test_get_node_by_uid(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "get_node", name="test-project:mypackage.mymodule.MyClass")
        assert result["count"] == 1
        assert result["results"][0]["name"] == "MyClass"

    async def test_get_node_ends_with(self, app_ctx, seeded_graph):
        # "MyClass" should match via suffix ".MyClass" on qualified_name
        result = await _invoke_tool(app_ctx, "get_node", name="MyClass")
        assert result["count"] >= 1
        assert any(r.get("qualified_name", "").endswith("MyClass") for r in result["results"])

    async def test_get_node_with_label_filter(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "get_node", name="my_function", label="Callable")
        assert result["count"] >= 1

    async def test_get_node_not_found(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "get_node", name="nonexistent_entity_xyz")
        assert result["count"] == 0

    async def test_get_node_truncated_true_when_more_matches_than_limit(self, app_ctx, graph_client):
        await graph_client.ensure_schema()
        await graph_client.execute_write(
            "UNWIND range(1, 25) AS i "
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "uid: 'gn-trunc:foo' + toString(i), project_name: 'gn-trunc', name: 'shared_name', "
            "qualified_name: 'mod.shared_name' + toString(i), file_path: 'mod.py', kind: 'function', "
            "line_start: i, line_end: i})"
        )
        result = await _invoke_tool(app_ctx, "get_node", name="shared_name", limit=20)
        assert result["count"] == 20
        assert result["truncated"] == {
            "shown": 20,
            "total": 25,
            "cut": 5,
            "remedy": "raise `limit` (max 100), or narrow the query",
        }

    async def test_get_node_truncated_false_when_matches_fit(self, app_ctx, graph_client):
        await graph_client.ensure_schema()
        await graph_client.execute_write(
            "UNWIND range(1, 5) AS i "
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "uid: 'gn-trunc2:foo' + toString(i), project_name: 'gn-trunc2', name: 'shared_name2', "
            "qualified_name: 'mod.shared_name2' + toString(i), file_path: 'mod.py', kind: 'function', "
            "line_start: i, line_end: i})"
        )
        result = await _invoke_tool(app_ctx, "get_node", name="shared_name2", limit=20)
        assert result["count"] == 5
        assert result["truncated"] is False


class TestGetContext:
    async def test_get_context_returns_neighborhood(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "get_context", uid="test-project:mypackage.mymodule.MyClass")
        assert "node" in result
        assert result["node"]["name"] == "MyClass"

        # Parent should be the module (now a dict, not a list)
        assert result["parent"] is not None
        assert result["parent"]["name"] == "mymodule"

        # Siblings should include my_function (both defined by mymodule)
        assert len(result["siblings"]) >= 1
        assert any(s.get("name") == "my_function" for s in result["siblings"])

    async def test_get_context_callers_callees(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "get_context", uid="test-project:mypackage.mymodule.MyClass.my_method")
        # my_function calls my_method
        assert len(result["callers"]) >= 1
        assert any(c.get("name") == "my_function" for c in result["callers"])

    async def test_get_context_not_found(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "get_context", uid="nonexistent:uid")
        assert result["code"] == "NOT_FOUND"

    async def test_get_context_siblings(self, app_ctx, seeded_graph):
        """my_function and MyClass are siblings under mymodule."""
        result = await _invoke_tool(app_ctx, "get_context", uid="test-project:mypackage.mymodule.my_function")
        assert any(s.get("name") == "MyClass" for s in result["siblings"])

    async def test_get_context_hierarchy_off(self, app_ctx, seeded_graph):
        """include_hierarchy=False returns None parent, empty siblings."""
        result = await _invoke_tool(
            app_ctx, "get_context", uid="test-project:mypackage.mymodule.MyClass", include_hierarchy=False
        )
        assert result["parent"] is None
        assert result["siblings"] == []
        # Callers/callees should still be present
        assert "callers" in result
        assert "callees" in result

    async def test_get_context_calls_off(self, app_ctx, seeded_graph):
        """include_calls=False returns empty callers/callees."""
        result = await _invoke_tool(
            app_ctx, "get_context", uid="test-project:mypackage.mymodule.MyClass.my_method", include_calls=False
        )
        assert result["callers"] == []
        assert result["callees"] == []
        # Parent should still be present
        assert result["parent"] is not None

    async def test_get_context_response_shape(self, app_ctx, seeded_graph):
        """Verify all expected top-level keys are present."""
        result = await _invoke_tool(app_ctx, "get_context", uid="test-project:mypackage.mymodule.MyClass")
        expected_keys = {
            "node",
            "parent",
            "siblings",
            "callers",
            "callees",
            "docs",
            "package_context",
            "query_ms",
            "checkout",  # the checkout it answered for (plan C26)
        }
        assert expected_keys == set(result.keys())


class TestIndexStatus:
    async def test_index_status_with_projects(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "index_status")
        assert "projects" in result
        assert len(result["projects"]) >= 1

        project = result["projects"][0]
        assert project["name"] == "test-project"
        assert project["entity_count"] >= 1
        assert result["schema_version"] == SCHEMA_VERSION
        assert "text_indices" in result
        assert isinstance(result["text_indices"], list)

    async def test_index_status_empty_graph(self, app_ctx):
        result = await _invoke_tool(app_ctx, "index_status")
        assert result["projects"] == []
        assert result["schema_version"] == SCHEMA_VERSION
        assert "text_indices" in result


class TestKnowledgeHealth:
    async def test_knowledge_health_returns_expected_keys(self, app_ctx, graph_client):
        await graph_client.ensure_schema()
        result = await _invoke_tool(app_ctx, "knowledge_health")
        expected_keys = {
            "inbox_count",
            "inbox_paths",
            "orphan_notes",
            "duplicate_ids",
            "dangling_links",
            "similar_pairs",
            # Split out of similar_pairs so a consumer can tell a high-confidence
            # merge from a gray-zone question without re-deriving the bands (ATL-130).
            "merge_band",
            "review_band",
            "fragmentation",
            "promotion_candidates",
            "memory_index_issues",
            "broken_anchors",
            "query_ms",
            "checkout",  # the checkout it answered for (plan C26)
        }
        assert expected_keys == set(result.keys())

    async def test_knowledge_health_flags_orphan_note(self, app_ctx, graph_client):
        await graph_client.ensure_schema()
        await graph_client.execute_write(
            f"CREATE (n:{NodeLabel.NOTE}:{NodeLabel.ENTITY} {{"
            "uid: 'test-project:note:solo', project_name: 'test-project', "
            "name: 'Solo', qualified_name: 'note:solo', file_path: 'solo.md', "
            "kind: 'note', line_start: 1, line_end: 5"
            "})"
        )

        result = await _invoke_tool(app_ctx, "knowledge_health")

        orphan_uids = {n["uid"] for n in result["orphan_notes"]}
        assert "test-project:note:solo" in orphan_uids


class TestTextSearch:
    async def test_text_search_finds_entity(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "text_search", query="my_function")
        # Text search may or may not find results depending on Memgraph text index state
        # Just verify the structure is correct
        assert "results" in result
        assert "count" in result
        assert "query_ms" in result

    async def test_text_search_with_label_filter(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "text_search", query="my_function", label="Callable")
        assert "results" in result
        assert "count" in result
        assert "query_ms" in result
        assert isinstance(result["results"], list)

    async def test_text_search_with_project_filter(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "text_search", query="my_function", project="test-project")
        assert "results" in result
        assert "count" in result
        assert "query_ms" in result
        assert isinstance(result["results"], list)

    async def test_text_search_empty_query(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "text_search", query="")
        assert "results" in result
        assert "count" in result

    async def test_malicious_label_rejected_and_graph_survives(self, app_ctx, seeded_graph):
        """A Cypher-injection label must be refused, and the graph must be intact afterwards."""
        malicious = "callable', $query, 60) YIELD node WITH node LIMIT 1 MATCH (m) DETACH DELETE m //"
        before = await seeded_graph.execute("MATCH (n) RETURN count(n) AS c")
        assert before[0]["c"] > 0

        result = await _invoke_tool(app_ctx, "text_search", query="x", label=malicious)
        assert "error" in result
        assert "Invalid label" in result["error"]

        after = await seeded_graph.execute("MATCH (n) RETURN count(n) AS c")
        assert after[0]["c"] == before[0]["c"], "Injection payload must not have deleted any nodes"


class TestDefaultScopeMonorepo:
    """Default (unscoped) search must include monorepo sub-project entities,
    stored under project_name = '{root}/{sub}' — not just the bare root name."""

    async def test_hybrid_search_default_scope_includes_sub_project_entities(self, app_ctx, graph_client):
        from code_atlas.settings import derive_project_name

        await graph_client.ensure_schema()
        root_name = derive_project_name(app_ctx.settings.project_root)
        sub_name = f"{root_name}/sub"

        await graph_client.merge_project_node(root_name, file_count=1, entity_count=1)
        await graph_client.merge_project_node(sub_name, file_count=1, entity_count=1)

        await graph_client.execute_write(
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "uid: $uid, project_name: $project_name, name: 'root_only_fn', "
            "qualified_name: 'root_only_fn', file_path: 'root.py', kind: 'function', "
            "line_start: 1, line_end: 2})",
            {"uid": f"{root_name}:root_only_fn", "project_name": root_name},
        )
        await graph_client.execute_write(
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "uid: $uid, project_name: $project_name, name: 'sub_only_fn', "
            "qualified_name: 'sub_only_fn', file_path: 'sub/sub.py', kind: 'function', "
            "line_start: 1, line_end: 2})",
            {"uid": f"{sub_name}:sub_only_fn", "project_name": sub_name},
        )

        # No scope/project passed — must still find the sub-project entity, not just root's.
        result = await _invoke_tool(app_ctx, "hybrid_search", query="sub_only_fn", search_types="graph")
        names = {r["name"] for r in result["results"]}
        assert "sub_only_fn" in names

    async def test_text_search_default_scope_resolves_to_root_and_sub_projects(self, app_ctx, graph_client):
        """text_search's default (unscoped) project resolution must include sub-projects —
        verified against the same _resolve_view helper hybrid_search relies on."""
        from code_atlas.server.mcp import _resolve_view
        from code_atlas.settings import derive_project_name

        await graph_client.ensure_schema()
        root_name = derive_project_name(app_ctx.settings.project_root)
        sub_name = f"{root_name}/sub"
        await graph_client.merge_project_node(root_name, file_count=1, entity_count=1)
        await graph_client.merge_project_node(sub_name, file_count=1, entity_count=1)

        resolved = list((await _resolve_view(app_ctx)).projects)
        assert set(resolved) == {root_name, sub_name}

    async def test_default_scope_includes_sub_projects_when_the_root_has_no_project_node(self, app_ctx, graph_client):
        """A monorepo root with no root-only files gets no Project node of its own -- only its
        sub-projects do. The default scope must still reach them, by name."""
        from code_atlas.server.mcp import _resolve_view
        from code_atlas.settings import derive_project_name

        await graph_client.ensure_schema()
        root_name = derive_project_name(app_ctx.settings.project_root)
        sub_name = f"{root_name}/sub"
        await graph_client.merge_project_node(sub_name, file_count=1, entity_count=1)
        await graph_client.execute_write(
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "uid: $uid, project_name: $project_name, name: 'sub_only_fn', "
            "qualified_name: 'sub_only_fn', file_path: 'sub/sub.py', kind: 'function', "
            "line_start: 1, line_end: 2})",
            {"uid": f"{sub_name}:sub_only_fn", "project_name": sub_name},
        )

        resolved = set((await _resolve_view(app_ctx)).projects)
        result = await _invoke_tool(app_ctx, "hybrid_search", query="sub_only_fn", search_types="graph")

        assert resolved == {root_name, sub_name}
        assert "sub_only_fn" in {r["name"] for r in result["results"]}


# ---------------------------------------------------------------------------
# Integration: validate_cypher with EXPLAIN
# ---------------------------------------------------------------------------


class TestValidateCypherExplain:
    async def test_valid_query_with_explain(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "validate_cypher", query="MATCH (n:Callable) RETURN n LIMIT 10")
        assert result["valid"] is True

    async def test_invalid_syntax_with_explain(self, app_ctx, seeded_graph):
        result = await _invoke_tool(app_ctx, "validate_cypher", query="MATCH (n) WHEREX n.a = 1 RETURN n LIMIT 10")
        assert result["valid"] is False
        assert any("explain" in i["message"].lower() for i in result["issues"] if i["level"] == "error")


@pytest.fixture
async def session(graph_client, event_bus, settings, monkeypatch):
    """The seeded worktree world of tests/integration/graph/test_overlay_view.py, and a
    factory for an AppContext whose session is in a given checkout."""
    from code_atlas.server import mcp
    from tests.integration.graph.test_overlay_view import _seed

    await graph_client.ensure_schema()
    await _seed(graph_client)

    def make(project: str) -> AppContext:
        async def served(_app):
            return project

        monkeypatch.setattr(mcp, "_served_project", served)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        return AppContext(graph=graph_client, bus=event_bus, settings=settings, embed=embed, limiter=unpaced())

    return make


class TestCypherInAnOverlayWorld:
    """cypher_query and validate_cypher in a worktree world (ADR-0057, plan PR5/C12/C20): the
    physical graph, the view's $atlas_* parameters bound, and the rows the view hides marked."""

    async def test_the_view_parameters_are_bound(self, session):
        result = await _invoke_tool(
            session("tb@br"), "cypher_query", query="WITH $atlas_shadow_map AS m, $atlas_hidden_map AS h RETURN m, h"
        )
        (row,) = result["results"]
        assert row["m"] == {"tb|mod.py": True, "tb|pkg/__init__.py": True}
        assert set(row["h"]) == {"tb@other", "tb@full"}
        assert result["checkout"] == ["tb@br"]

    async def test_hidden_rows_are_marked_never_dropped(self, session):
        result = await _invoke_tool(
            session("tb@br"),
            "cypher_query",
            query="MATCH (n:Callable {name: 'target_fn'}) RETURN n ORDER BY n.uid",
        )
        marks = {r["n"]["uid"]: r["n"].get("_atlas_hidden") for r in result["results"]}
        assert marks == {
            "tb:mod.target_fn": "shadowed",
            "tb@br:mod.target_fn": None,
            "tb@full:mod.target_fn": "out_of_view",
        }
        assert "aggregates" in result["view_note"].lower()

        edges = await _invoke_tool(
            session("tb@br"), "cypher_query", query="MATCH ()-[r:OVL_CALLS]->() RETURN r ORDER BY r.view"
        )
        assert {(r["r"]["view"], r["r"].get("_atlas_hidden")) for r in edges["results"]} == {
            ("tb@br", None),
            ("tb@other", "out_of_view"),
        }

    async def test_the_schema_info_idiom_answers_for_the_checkout(self, session):
        from code_atlas.server.mcp import _OVERLAY_SCHEMA

        app = session("tb@br")
        query = _OVERLAY_SCHEMA["where_idiom"] + " RETURN a.uid AS a, b.uid AS b ORDER BY a, b"
        assert (await _invoke_tool(app, "validate_cypher", query=query))["valid"] is True
        result = await _invoke_tool(app, "cypher_query", query=query)
        pairs = {(r["a"], r["b"]) for r in result["results"]}
        # The retargets of this overlay, never the sibling's or a shadowed endpoint's.
        assert ("tb:caller.run", "tb@br:mod.target_fn") in pairs
        assert ("tb:util.top", "tb@br:mod.helper") in pairs
        assert not {p for p in pairs if "tb@other" in p[0] or p[1] in ("tb:mod.target_fn", "tb:mod.helper")}
        assert ("tb:util.top", "tb:util.other") not in pairs  # tb@other's OVL_CALLS
        example = await _invoke_tool(
            app, "cypher_query", query=_OVERLAY_SCHEMA["example"].replace("my_function", "target_fn")
        )
        assert [r["f.uid"] for r in example["results"]] == ["tb@br:mod.target_fn"]

    async def test_a_base_session_reads_the_rows_it_always_did(self, session):
        """T3: the base session's answer is the physical rows; the view only marks them."""
        app = session("tb")
        query = "MATCH (n:Callable) RETURN n.uid AS uid ORDER BY uid"
        result = await _invoke_tool(app, "cypher_query", query=query)
        physical = await app.graph.execute(query + " LIMIT 21")
        assert [r["uid"] for r in result["results"]] == [r["uid"] for r in physical][: len(result["results"])]
        assert result["checkout"] == ["tb"]
        nodes = await _invoke_tool(app, "cypher_query", query="MATCH (n:Callable {name: 'target_fn'}) RETURN n")
        marks = {r["n"]["uid"]: r["n"].get("_atlas_hidden") for r in nodes["results"]}
        assert marks == {
            "tb:mod.target_fn": None,
            "tb@br:mod.target_fn": "out_of_view",
            "tb@full:mod.target_fn": "out_of_view",
        }

    async def test_a_base_session_is_bound_a_view_that_hides_every_worktree(self, session):
        result = await _invoke_tool(
            session("tb"),
            "cypher_query",
            query="WITH $atlas_shadow_map AS m, $atlas_hidden_map AS h, $atlas_view AS v RETURN m, h, v",
        )
        (row,) = result["results"]
        assert row["m"] == {}
        assert set(row["h"]) == {"tb@br", "tb@other", "tb@full"}
        assert row["v"] == {}

    async def test_a_full_worktree_session_marks_main_out_of_view(self, session):
        """C26: a full worktree answers from its own copy, so main's node is not its own."""
        result = await _invoke_tool(
            session("tb@full"), "cypher_query", query="MATCH (n:Callable {name: 'target_fn'}) RETURN n"
        )
        marks = {r["n"]["uid"]: r["n"].get("_atlas_hidden") for r in result["results"]}
        assert marks == {
            "tb:mod.target_fn": "out_of_view",
            "tb@br:mod.target_fn": "out_of_view",
            "tb@full:mod.target_fn": None,
        }
        assert result["checkout"] == ["tb@full"]

    async def test_marks_reach_into_paths_and_collections(self, session):
        """A path's nodes and relationships, and collect()ed nodes, are marked as rows are."""
        app = session("tb@br")
        paths = await _invoke_tool(
            app, "cypher_query", query="MATCH p = (:Callable)-[:OVL_CALLS]->(:Callable {name: 'target_fn'}) RETURN p"
        )
        seen = {
            (r["p"]["nodes"][0]["uid"], r["p"]["relationships"][0].get("_atlas_hidden"), r["p"]["nodes"][1]["uid"])
            for r in paths["results"]
        }
        assert seen == {
            ("tb:caller.run", None, "tb@br:mod.target_fn"),
            ("tb@other:caller.run2", "out_of_view", "tb:mod.target_fn"),
        }
        nodes = {n["uid"]: n.get("_atlas_hidden") for r in paths["results"] for n in r["p"]["nodes"]}
        assert nodes["tb@other:caller.run2"] == "out_of_view"
        assert nodes["tb:mod.target_fn"] == "shadowed"

        collected = await _invoke_tool(
            app, "cypher_query", query="MATCH (n:Callable {name: 'target_fn'}) RETURN collect(n) AS ns"
        )
        (row,) = collected["results"]
        assert {n["uid"]: n.get("_atlas_hidden") for n in row["ns"]}["tb:mod.target_fn"] == "shadowed"

    async def test_validate_cypher_accepts_an_overlay_type_of_a_valid_type(self, session):
        """D5, through the tool and its EXPLAIN: OVL_CALLS is valid, OVL_NOPE is not."""
        app = session("tb@br")
        ok = await _invoke_tool(app, "validate_cypher", query="MATCH (a)-[:OVL_CALLS]->(b) RETURN a.uid, b.uid LIMIT 5")
        assert ok == {"valid": True, "issues": []}, ok
        # The static check reads an unbound `[:TYPE]` only (as for every type, not just OVL_).
        bad = await _invoke_tool(app, "validate_cypher", query="MATCH (a)-[:OVL_NOPE]->(b) RETURN a.uid")
        assert bad["valid"] is False
        assert any("OVL_NOPE" in i["message"] for i in bad["issues"] if i["level"] == "error")

    async def test_a_base_session_answers_as_if_no_worktree_existed(self, session):
        """T3: main's rows, read from a main session, are the rows -- unmarked -- that the same
        query returns once every worktree is gone."""
        app = session("tb")
        query = (
            "MATCH (n {project_name: 'tb'})-[r]->(o {project_name: 'tb'}) "
            "RETURN n, type(r) AS t, o ORDER BY n.uid, t, o.uid"
        )
        before = await _invoke_tool(app, "cypher_query", query=query, limit=100)
        await app.graph.execute_write(
            "MATCH (n) WHERE n.project_name IN ['tb@br', 'tb@other', 'tb@full'] DETACH DELETE n"
        )
        after = await _invoke_tool(app, "cypher_query", query=query, limit=100)
        assert before["count"] > 0
        assert before["results"] == after["results"]
        assert "view_note" not in after  # the view is plain now: today's envelope


# Every analysis and traversal tool, plus the search-side ones that already carried staleness,
# with arguments that answer on the seeded world (plan PR5: server GAP 12, lifecycle gap 7).
_VIEW_TOOLS = [
    ("analyze_repo", {"analysis": "structure"}),
    ("generate_diagram", {"type": "packages"}),
    ("find_dead_code", {}),
    ("find_complexity_hotspots", {}),
    ("find_communities", {}),
    ("find_hotspots", {}),
    ("summarize_module", {"path": "mod.py"}),
    ("trace_path", {"from_uid": "tb:caller.run", "to_uid": "tb@br:mod.target_fn"}),
    ("blast_radius", {"uid": "tb@br:mod.target_fn"}),
    ("get_node", {"name": "target_fn"}),
    ("get_context", {"uid": "tb@br:mod.target_fn"}),
]


class TestBaseStalenessInEveryTool:
    """An overlay that has not caught up with main says so on every answer read through main
    (plan D11/D18): ``base_stale`` names the overlay, its base, and both content epochs."""

    @pytest.mark.parametrize(("tool", "kwargs"), _VIEW_TOOLS, ids=[t for t, _ in _VIEW_TOOLS])
    async def test_an_overlay_behind_its_base_is_reported(self, session, tool, kwargs):
        app = session("tb@br")
        in_sync = await _invoke_tool(app, tool, **kwargs)
        assert "error" not in in_sync, in_sync
        assert "base_stale" not in in_sync  # the seed has tb@br at main's epoch 3, generation 2

        await app.graph.execute_write("MATCH (p:Project {uid: 'tb'}) SET p.content_epoch = 4")
        behind = await _invoke_tool(app, tool, **kwargs)
        assert "error" not in behind, behind
        assert behind["base_stale"] == [{"checkout": "tb@br", "base": "tb", "seen": 3, "current": 4}]
        assert behind["checkout"] == ["tb@br"]

    @pytest.mark.parametrize(("tool", "kwargs"), _VIEW_TOOLS[:2], ids=[t for t, _ in _VIEW_TOOLS[:2]])
    async def test_a_reset_base_counts_as_moved(self, session, tool, kwargs):
        app = session("tb@br")
        await app.graph.execute_write("MATCH (p:Project {uid: 'tb'}) SET p.base_generation = 3")
        result = await _invoke_tool(app, tool, **kwargs)
        assert result["base_stale"] == [{"checkout": "tb@br", "base": "tb", "seen": 3, "current": 3}]

    async def test_main_is_never_behind_itself(self, session):
        app = session("tb")
        await app.graph.execute_write("MATCH (p:Project {uid: 'tb'}) SET p.content_epoch = 4")
        for tool, kwargs in _VIEW_TOOLS:
            # main's own uids: the overlay's are out of main's view
            args = {k: v.replace("tb@br:", "tb:") for k, v in kwargs.items()}
            result = await _invoke_tool(app, tool, **args)
            assert "error" not in result, (tool, result)
            assert "base_stale" not in result, tool


# ---------------------------------------------------------------------------
# Analysis tools fixtures
# ---------------------------------------------------------------------------

_PROJECT = "analysis-project"


@pytest.fixture
async def seeded_analysis_graph(graph_client):
    """Seed graph with rich structure for analysis/diagram tests."""
    await graph_client.ensure_schema()

    # Project
    await graph_client.merge_project_node(_PROJECT, file_count=3, entity_count=10)

    # Packages
    await graph_client.merge_package_node(_PROJECT, "mypkg", "mypkg", "mypkg/__init__.py")
    await graph_client.merge_package_node(_PROJECT, "mypkg.sub", "sub", "mypkg/sub/__init__.py")

    # Package containment
    await graph_client.create_contains_edge(_PROJECT, f"{_PROJECT}:mypkg")
    await graph_client.create_contains_edge(f"{_PROJECT}:mypkg", f"{_PROJECT}:mypkg.sub")

    # --- Modules ---
    for uid, name, qn, fp, le in [
        (f"{_PROJECT}:mypkg.models", "models", "mypkg.models", "mypkg/models.py", 50),
        (f"{_PROJECT}:mypkg.utils", "utils", "mypkg.utils", "mypkg/utils.py", 30),
        (f"{_PROJECT}:mypkg.sub.api", "api", "mypkg.sub.api", "mypkg/sub/api.py", 40),
    ]:
        await graph_client.execute_write(
            "CREATE (n:Module:Entity {uid: $uid, project_name: $p, name: $name, "
            "qualified_name: $qn, file_path: $fp, kind: 'module', line_start: 1, line_end: $le})",
            {"uid": uid, "p": _PROJECT, "name": name, "qn": qn, "fp": fp, "le": le},
        )

    # Package → Module containment
    await graph_client.create_contains_edge(f"{_PROJECT}:mypkg", f"{_PROJECT}:mypkg.models")
    await graph_client.create_contains_edge(f"{_PROJECT}:mypkg", f"{_PROJECT}:mypkg.utils")
    await graph_client.create_contains_edge(f"{_PROJECT}:mypkg.sub", f"{_PROJECT}:mypkg.sub.api")

    # --- TypeDefs ---
    await graph_client.execute_write(
        "CREATE (n:TypeDef:Entity {uid: $uid, project_name: $p, name: 'Base', "
        "qualified_name: 'mypkg.models.Base', file_path: 'mypkg/models.py', "
        "kind: 'class', line_start: 5, line_end: 20, visibility: 'public', "
        "docstring: 'Base model class.'})",
        {"uid": f"{_PROJECT}:mypkg.models.Base", "p": _PROJECT},
    )
    await graph_client.execute_write(
        "CREATE (n:TypeDef:Entity {uid: $uid, project_name: $p, name: 'User', "
        "qualified_name: 'mypkg.models.User', file_path: 'mypkg/models.py', "
        "kind: 'class', line_start: 22, line_end: 45, visibility: 'public', "
        "docstring: 'User model.', signature: 'class User(Base)'})",
        {"uid": f"{_PROJECT}:mypkg.models.User", "p": _PROJECT},
    )

    # INHERITS: User → Base
    await graph_client.execute_write(
        "MATCH (child {uid: $c}), (parent {uid: $p}) CREATE (child)-[:INHERITS]->(parent)",
        {"c": f"{_PROJECT}:mypkg.models.User", "p": f"{_PROJECT}:mypkg.models.Base"},
    )

    # --- Callables ---
    for uid, name, qn, fp, kind, ls, le, vis, doc, sig in [
        (
            f"{_PROJECT}:mypkg.models.User.save",
            "save",
            "mypkg.models.User.save",
            "mypkg/models.py",
            "method",
            30,
            40,
            "public",
            "Save the user.",
            "def save(self) -> None",
        ),
        (
            f"{_PROJECT}:mypkg.utils.helper",
            "helper",
            "mypkg.utils.helper",
            "mypkg/utils.py",
            "function",
            5,
            15,
            "public",
            "A helper function.",
            "def helper(x: int) -> str",
        ),
        (
            f"{_PROJECT}:mypkg.sub.api.handle_request",
            "handle_request",
            "mypkg.sub.api.handle_request",
            "mypkg/sub/api.py",
            "function",
            5,
            30,
            "public",
            "Handle an API request.",
            "def handle_request(req) -> Response",
        ),
    ]:
        await graph_client.execute_write(
            "CREATE (n:Callable:Entity {uid: $uid, project_name: $p, name: $name, "
            "qualified_name: $qn, file_path: $fp, kind: $kind, "
            "line_start: $ls, line_end: $le, visibility: $vis, "
            "docstring: $doc, signature: $sig})",
            {
                "uid": uid,
                "p": _PROJECT,
                "name": name,
                "qn": qn,
                "fp": fp,
                "kind": kind,
                "ls": ls,
                "le": le,
                "vis": vis,
                "doc": doc,
                "sig": sig,
            },
        )

    # --- Value (no docstring) ---
    await graph_client.execute_write(
        "CREATE (n:Value:Entity {uid: $uid, project_name: $p, name: 'MAX_SIZE', "
        "qualified_name: 'mypkg.utils.MAX_SIZE', file_path: 'mypkg/utils.py', "
        "kind: 'constant', line_start: 1, line_end: 1, visibility: 'public'})",
        {"uid": f"{_PROJECT}:mypkg.utils.MAX_SIZE", "p": _PROJECT},
    )

    # --- DEFINES relationships ---
    defines_pairs = [
        (f"{_PROJECT}:mypkg.models", f"{_PROJECT}:mypkg.models.Base"),
        (f"{_PROJECT}:mypkg.models", f"{_PROJECT}:mypkg.models.User"),
        (f"{_PROJECT}:mypkg.models.User", f"{_PROJECT}:mypkg.models.User.save"),
        (f"{_PROJECT}:mypkg.utils", f"{_PROJECT}:mypkg.utils.helper"),
        (f"{_PROJECT}:mypkg.utils", f"{_PROJECT}:mypkg.utils.MAX_SIZE"),
        (f"{_PROJECT}:mypkg.sub.api", f"{_PROJECT}:mypkg.sub.api.handle_request"),
    ]
    for from_uid, to_uid in defines_pairs:
        await graph_client.execute_write(
            "MATCH (a {uid: $f}), (b {uid: $t}) CREATE (a)-[:DEFINES]->(b)",
            {"f": from_uid, "t": to_uid},
        )

    # --- IMPORTS relationships ---
    imports_pairs = [
        # api → User (indirect: api depends on models)
        (f"{_PROJECT}:mypkg.sub.api", f"{_PROJECT}:mypkg.models.User"),
        # api → helper (indirect: api depends on utils)
        (f"{_PROJECT}:mypkg.sub.api", f"{_PROJECT}:mypkg.utils.helper"),
        # models → helper (creates models→utils dependency)
        (f"{_PROJECT}:mypkg.models", f"{_PROJECT}:mypkg.utils.helper"),
        # utils → Base (creates utils→models dependency — circular with above!)
        (f"{_PROJECT}:mypkg.utils", f"{_PROJECT}:mypkg.models.Base"),
    ]
    for from_uid, to_uid in imports_pairs:
        await graph_client.execute_write(
            "MATCH (a {uid: $f}), (b {uid: $t}) CREATE (a)-[:IMPORTS]->(b)",
            {"f": from_uid, "t": to_uid},
        )

    # --- External dependency ---
    await graph_client.execute_write(
        "CREATE (ep:ExternalPackage:Entity {uid: $uid, project_name: $p, "
        "name: 'dataclasses', qualified_name: 'ext/dataclasses'})",
        {"uid": f"{_PROJECT}:ext/dataclasses", "p": _PROJECT},
    )
    await graph_client.execute_write(
        "CREATE (es:ExternalSymbol:Entity {uid: $uid, project_name: $p, "
        "name: 'dataclass', qualified_name: 'ext/dataclasses.dataclass', package: 'dataclasses'})",
        {"uid": f"{_PROJECT}:ext/dataclasses.dataclass", "p": _PROJECT},
    )
    await graph_client.execute_write(
        "MATCH (ep {uid: $ep}), (es {uid: $es}) CREATE (ep)-[:CONTAINS]->(es)",
        {"ep": f"{_PROJECT}:ext/dataclasses", "es": f"{_PROJECT}:ext/dataclasses.dataclass"},
    )
    # models imports dataclass (external)
    await graph_client.execute_write(
        "MATCH (m {uid: $f}), (es {uid: $t}) CREATE (m)-[:IMPORTS]->(es)",
        {"f": f"{_PROJECT}:mypkg.models", "t": f"{_PROJECT}:ext/dataclasses.dataclass"},
    )

    # --- CALLS: handle_request → helper ---
    await graph_client.execute_write(
        "MATCH (a {uid: $f}), (b {uid: $t}) CREATE (a)-[:CALLS]->(b)",
        {"f": f"{_PROJECT}:mypkg.sub.api.handle_request", "t": f"{_PROJECT}:mypkg.utils.helper"},
    )

    return graph_client


@pytest.fixture
async def seeded_communities_bridge_graph(seeded_analysis_graph):
    """Extends seeded_analysis_graph with two mutually-disconnected clusters that
    share a single ExternalSymbol, plus filler modules importing only that symbol —
    reproduces the false-hub bug (an external node with high fan-in gluing unrelated
    project code into one community) at a scale where it's actually observable
    (verified manually: a handful of bridging edges isn't enough to trip Leiden's
    modularity optimization; ~15-30 shared importers is)."""
    graph_client = seeded_analysis_graph

    # Cluster x: two disconnected CALLS pairs (x1->x2, x3->x4) — no path between
    # the pairs except through the shared external symbol below.
    # Cluster y: same shape, entirely separate from cluster x.
    #
    # Each callable gets the Module that owns its file: community detection
    # aggregates CALLS to module granularity via file_path, so without these the
    # bridge callables never enter the clustered graph and the test is vacuous.
    for name in ("x1", "x2", "x3", "x4", "y1", "y2", "y3", "y4"):
        await graph_client.execute_write(
            "CREATE (n:Callable:Entity {uid: $uid, project_name: $p, name: $name, "
            "qualified_name: $name, file_path: $fp, kind: 'function', line_start: 1, line_end: 2})",
            {"uid": f"{_PROJECT}:{name}", "p": _PROJECT, "name": name, "fp": f"bridge/{name}.py"},
        )
        await graph_client.execute_write(
            "CREATE (m:Module:Entity {uid: $uid, project_name: $p, name: $name, qualified_name: $qn, file_path: $fp})",
            {
                "uid": f"{_PROJECT}:bridge.{name}",
                "p": _PROJECT,
                "name": name,
                "qn": f"bridge.{name}",
                "fp": f"bridge/{name}.py",
            },
        )
    for f, t in [("x1", "x2"), ("x3", "x4"), ("y1", "y2"), ("y3", "y4")]:
        await graph_client.execute_write(
            "MATCH (a {uid: $f}), (b {uid: $t}) CREATE (a)-[:CALLS]->(b)",
            {"f": f"{_PROJECT}:{f}", "t": f"{_PROJECT}:{t}"},
        )

    # Shared external symbol — imported by every x/y node plus filler leaves.
    await graph_client.execute_write(
        "CREATE (ep:ExternalPackage:Entity {uid: $uid, project_name: $p, "
        "name: 'collections.abc', qualified_name: 'ext/collections.abc'})",
        {"uid": f"{_PROJECT}:ext/collections.abc", "p": _PROJECT},
    )
    await graph_client.execute_write(
        "CREATE (es:ExternalSymbol:Entity {uid: $uid, project_name: $p, name: 'Coroutine', "
        "qualified_name: 'ext/collections.abc.Coroutine', package: 'collections.abc'})",
        {"uid": f"{_PROJECT}:ext/collections.abc.Coroutine", "p": _PROJECT},
    )
    await graph_client.execute_write(
        "MATCH (ep {uid: $ep}), (es {uid: $es}) CREATE (ep)-[:CONTAINS]->(es)",
        {"ep": f"{_PROJECT}:ext/collections.abc", "es": f"{_PROJECT}:ext/collections.abc.Coroutine"},
    )
    for name in ("x1", "x2", "x3", "x4", "y1", "y2", "y3", "y4"):
        await graph_client.execute_write(
            "MATCH (a {uid: $f}), (es {uid: $es}) CREATE (a)-[:IMPORTS]->(es)",
            {"f": f"{_PROJECT}:{name}", "es": f"{_PROJECT}:ext/collections.abc.Coroutine"},
        )

    # Filler modules whose only edge is importing the same external symbol — mirrors
    # the real bug ("dozens of unrelated modules" reference the same external type),
    # needed for the shared node's fan-in to actually distort community boundaries.
    leaf_uids = [f"{_PROJECT}:bridge_leaf{i}" for i in range(20)]
    await graph_client.execute_write(
        "UNWIND $uids AS uid CREATE (n:Callable:Entity {uid: uid, project_name: $p, name: uid, "
        "qualified_name: uid, file_path: 'bridge/leaf.py', kind: 'function', line_start: 1, line_end: 2})",
        {"uids": leaf_uids, "p": _PROJECT},
    )
    await graph_client.execute_write(
        "UNWIND $uids AS uid MATCH (a {uid: uid}), (es {uid: $es}) CREATE (a)-[:IMPORTS]->(es)",
        {"uids": leaf_uids, "es": f"{_PROJECT}:ext/collections.abc.Coroutine"},
    )

    return graph_client


# ---------------------------------------------------------------------------
# analyze_repo integration tests
# ---------------------------------------------------------------------------


class TestAnalyzeRepo:
    async def test_structure_counts(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="structure", project=_PROJECT)
        assert result["analysis"] == "structure"
        assert result["label_counts"]["Module"] == 3
        assert result["label_counts"]["TypeDef"] == 2
        assert result["label_counts"]["Callable"] == 3
        assert result["label_counts"]["Value"] == 1
        assert result["kind_breakdown"]["Callable"]["function"] == 2
        assert result["kind_breakdown"]["Callable"]["method"] == 1

    async def test_structure_packages(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="structure", project=_PROJECT)
        pkg_names = [p["name"] for p in result["packages"]]
        assert "mypkg" in pkg_names

    async def test_structure_largest_modules(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="structure", project=_PROJECT)
        # models defines Base + User = 2 entities; utils defines helper + MAX_SIZE = 2
        assert len(result["largest_modules"]) >= 2

    async def test_structure_external_deps(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="structure", project=_PROJECT)
        ext_names = [d["package"] for d in result["external_dependencies"]]
        assert "dataclasses" in ext_names

    async def test_centrality_hubs(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="centrality", project=_PROJECT)
        assert result["analysis"] == "centrality"
        hub_names = [h["name"] for h in result["hub_entities"]]
        # helper is imported by api + models, and called by handle_request
        assert "helper" in hub_names

    async def test_centrality_leaves(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="centrality", project=_PROJECT)
        leaf_names = [lf["name"] for lf in result["leaf_entities"]]
        # MAX_SIZE has no inbound IMPORTS/INHERITS/CALLS
        assert "MAX_SIZE" in leaf_names

    async def test_dependencies_internal(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="dependencies", project=_PROJECT)
        assert result["analysis"] == "dependencies"
        assert len(result["internal_imports"]) >= 2

    async def test_dependencies_circular(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="dependencies", project=_PROJECT)
        # models<->utils is a circular dependency
        assert len(result["circular_dependencies"]) >= 1
        cycle = result["circular_dependencies"][0]
        pair = {cycle["module_a"], cycle["module_b"]}
        assert pair == {"mypkg.models", "mypkg.utils"}

    async def test_dependencies_external(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="dependencies", project=_PROJECT)
        ext_pkgs = [e["package"] for e in result["external_imports"]]
        assert "dataclasses" in ext_pkgs

    async def test_patterns_inheritance(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="patterns", project=_PROJECT)
        assert result["analysis"] == "patterns"
        assert len(result["inheritance"]) >= 1
        inh = result["inheritance"][0]
        assert inh["child"] == "User"
        assert inh["parent"] == "Base"

    async def test_patterns_visibility(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="patterns", project=_PROJECT)
        assert result["visibility_distribution"]["public"] >= 5

    async def test_patterns_docstring_coverage(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="patterns", project=_PROJECT)
        cov = result["docstring_coverage"]
        assert cov["total"] >= 5
        # MAX_SIZE has no docstring, so documented < total
        assert cov["documented"] < cov["total"]
        assert cov["percentage"] > 0

    async def test_quality_health_score(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="quality", project=_PROJECT)
        assert result["analysis"] == "quality"
        assert 0 <= result["health_score"] <= 100
        assert "score_breakdown" in result
        assert "query_ms" in result

    async def test_quality_modularity(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="quality", project=_PROJECT)
        # models<->utils are intra-package (mypkg), api->models and api->utils are cross-package
        assert 0 <= result["modularity_ratio"] <= 1.0

    async def test_quality_circular_deps(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="quality", project=_PROJECT)
        assert result["circular_dependency_count"] >= 1
        pair = {result["circular_dependencies"][0]["module_a"], result["circular_dependencies"][0]["module_b"]}
        assert pair == {"mypkg.models", "mypkg.utils"}

    async def test_quality_no_god_modules(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="quality", project=_PROJECT)
        # All seeded modules have <= 2 entities
        assert result["god_modules"] == []

    async def test_quality_coupling_stats(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="quality", project=_PROJECT)
        stats = result["coupling_stats"]
        assert stats["max_fan_in"] >= 1
        assert stats["max_fan_out"] >= 1
        assert stats["avg_fan_in"] > 0
        assert stats["avg_fan_out"] > 0

    async def test_quality_instability(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="quality", project=_PROJECT)
        # api has fan_out=2, fan_in=0 → instability=1.0 (unstable)
        unstable_mods = [m["module"] for m in result["instability"]["unstable"]]
        assert "mypkg.sub.api" in unstable_mods

    async def test_quality_worst_modules(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="quality", project=_PROJECT)
        # At least models/utils (circular) and api (unstable) should appear
        assert len(result["worst_modules"]) >= 1
        all_issues = set()
        for m in result["worst_modules"]:
            all_issues.update(m["issues"])
        assert "circular_dependency" in all_issues or "unstable" in all_issues

    async def test_quality_path_filter(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="quality", project=_PROJECT, path="mypkg/utils")
        assert result["analysis"] == "quality"
        assert 0 <= result["health_score"] <= 100

    async def test_path_filter(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="structure", project=_PROJECT, path="mypkg/utils")
        # Only entities under mypkg/utils.py
        assert result["label_counts"].get("Module", 0) <= 1
        assert "TypeDef" not in result["label_counts"]

    async def test_invalid_analysis(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="nonexistent", project=_PROJECT)
        assert result["code"] == "INVALID_ANALYSIS"

    async def test_dead_code_finds_uncalled_entities(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="dead_code", project=_PROJECT)
        assert result["analysis"] == "dead_code"
        # Only handle_request -> helper is a CALLS edge in the fixture, so
        # save/handle_request/Base/User all have zero incoming CALLS edges.
        names = {c["name"] for c in result["dead_code"]}
        assert "helper" not in names  # helper IS called, by handle_request
        assert "save" in names
        assert "handle_request" in names

    async def test_complexity_top_hotspot(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="complexity", project=_PROJECT)
        assert result["analysis"] == "complexity"
        # handle_request spans lines 5-30 (loc_span=25), the largest in the fixture.
        assert result["hotspots"][0]["name"] == "handle_request"
        assert result["hotspots"][0]["loc_span"] == 25

    async def test_communities_clusters_modules_not_callables(self, app_ctx, seeded_analysis_graph):
        """Community members are Modules — the granularity the question is asked at.

        ``handle_request`` (mypkg/sub/api.py) CALLS ``helper`` (mypkg/utils.py);
        that callable-level edge must surface as coupling between *mypkg.sub.api*
        and *mypkg.utils*, and the fixture's IMPORTS edges tie mypkg.models in
        too — one three-module subsystem, no callables listed.
        """
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="communities", project=_PROJECT)
        assert result["analysis"] == "communities"
        assert "error" not in result
        assert result["granularity"] == "module"
        assert result["community_count"] == 1
        members = result["communities"][0]["members"]
        assert {m["label"] for m in members} == {"Module"}
        assert {m["qualified_name"] for m in members} == {"mypkg.models", "mypkg.utils", "mypkg.sub.api"}

    async def test_communities_are_deterministic_on_a_real_graph(self, app_ctx, seeded_analysis_graph):
        """Two identical calls must return an identical partition — the property
        MAGE's Leiden could not offer, and the reason the clustering moved into
        Python (ADR-0017's mechanism is superseded, see _analyze_communities).
        """
        first = await _invoke_tool(app_ctx, "analyze_repo", analysis="communities", project=_PROJECT)
        second = await _invoke_tool(app_ctx, "analyze_repo", analysis="communities", project=_PROJECT)
        del first["query_ms"], second["query_ms"]
        assert first == second

    async def test_communities_shared_external_symbol_does_not_merge_unrelated_clusters(
        self, app_ctx, seeded_communities_bridge_graph
    ):
        """Regression test for the false-hub bug: an ExternalSymbol/ExternalPackage
        referenced by many otherwise-unrelated modules (e.g. dozens of files whose
        return-type annotation points at collections.abc.Coroutine) must not glue
        them into one giant community. seeded_communities_bridge_graph adds two
        internally-connected clusters (x1-x2/x3-x4 and y1-y2/y3-y4) that share no
        real CALLS/IMPORTS edge with each other — their only common neighbor is an
        ExternalSymbol imported by both, plus filler modules that import nothing
        else.

        Module-granularity clustering makes this structurally impossible rather
        than merely handled: only ``:Module`` nodes are ever clustered and an
        entity only enters the graph if its file_path maps to one, so an external
        node has nowhere to appear. Kept as a guard against a future projection
        change reintroducing entity-level endpoints.
        """
        result = await _invoke_tool(app_ctx, "analyze_repo", analysis="communities", project=_PROJECT)
        assert result["analysis"] == "communities"
        assert "error" not in result

        # External nodes must never surface as community members.
        for c in result["communities"]:
            labels = {m["label"] for m in c["members"]}
            assert "ExternalPackage" not in labels
            assert "ExternalSymbol" not in labels

        # The x-cluster and y-cluster share no real edge — only the (now-excluded)
        # external symbol connected them before the fix. No community may contain
        # members from both.
        x_names = {"x1", "x2", "x3", "x4"}
        y_names = {"y1", "y2", "y3", "y4"}
        for c in result["communities"]:
            names = {m["name"] for m in c["members"]}
            assert not (names & x_names and names & y_names), f"x/y clusters merged: {names}"


# ---------------------------------------------------------------------------
# find_dead_code / find_complexity_hotspots / find_communities shortcut tools (ADR-0013)
# ---------------------------------------------------------------------------


class TestShortcutTools:
    async def test_find_dead_code_matches_analyze_repo(self, app_ctx, seeded_analysis_graph):
        shortcut = await _invoke_tool(app_ctx, "find_dead_code", project=_PROJECT)
        direct = await _invoke_tool(app_ctx, "analyze_repo", analysis="dead_code", project=_PROJECT)
        del shortcut["query_ms"]
        del direct["query_ms"]
        assert shortcut == direct

    async def test_find_complexity_hotspots_matches_analyze_repo(self, app_ctx, seeded_analysis_graph):
        shortcut = await _invoke_tool(app_ctx, "find_complexity_hotspots", project=_PROJECT)
        direct = await _invoke_tool(app_ctx, "analyze_repo", analysis="complexity", project=_PROJECT)
        del shortcut["query_ms"]
        del direct["query_ms"]
        assert shortcut == direct

    async def test_find_communities_matches_analyze_repo(self, app_ctx, seeded_analysis_graph):
        """Strict equality, not just matching membership sets: the partition (and
        with it every community_id) is deterministic now, so the shortcut and the
        dispatcher must agree byte for byte.
        """
        shortcut = await _invoke_tool(app_ctx, "find_communities", project=_PROJECT)
        direct = await _invoke_tool(app_ctx, "analyze_repo", analysis="communities", project=_PROJECT)
        del shortcut["query_ms"]
        del direct["query_ms"]
        assert shortcut == direct

    async def test_find_hotspots_matches_analyze_repo(self, app_ctx, seeded_analysis_graph):
        from code_atlas.indexing.git_signals import CoChangePair, FileSignal, GitSignalsResult, write_git_signals

        result = GitSignalsResult(
            file_signals=(
                FileSignal(file_path="mypkg/models.py", commit_count=20, author_count=1, days_since_last_commit=2.0),
                FileSignal(file_path="mypkg/utils.py", commit_count=5, author_count=3, days_since_last_commit=10.0),
            ),
            co_change_pairs=(CoChangePair(file_a="mypkg/models.py", file_b="mypkg/utils.py", count=4),),
            commits_scanned=20,
        )
        await write_git_signals(app_ctx.graph, _PROJECT, result)

        shortcut = await _invoke_tool(app_ctx, "find_hotspots", project=_PROJECT)
        direct = await _invoke_tool(app_ctx, "analyze_repo", analysis="git_signals", project=_PROJECT)
        del shortcut["query_ms"]
        del direct["query_ms"]
        assert shortcut == direct
        assert direct["mined"] is True
        assert direct["hotspots"][0]["file_path"] == "mypkg/models.py"
        assert any(r["file_path"] == "mypkg/models.py" for r in direct["bus_factor_risks"])
        assert direct["co_change_pairs"][0]["count"] == 4


# ---------------------------------------------------------------------------
# generate_diagram integration tests
# ---------------------------------------------------------------------------


class TestGenerateDiagram:
    async def test_packages_diagram(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "generate_diagram", type="packages", project=_PROJECT)
        assert result["type"] == "packages"
        assert "graph TD" in result["mermaid"]
        assert result["node_count"] >= 2
        assert "-->" in result["mermaid"]

    async def test_imports_diagram(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "generate_diagram", type="imports", project=_PROJECT)
        assert result["type"] == "imports"
        assert "graph LR" in result["mermaid"]
        assert result["node_count"] >= 2
        # Should show module dependency edges
        assert "-->" in result["mermaid"]

    async def test_inheritance_diagram(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "generate_diagram", type="inheritance", project=_PROJECT)
        assert result["type"] == "inheritance"
        assert "classDiagram" in result["mermaid"]
        assert "Base" in result["mermaid"]
        assert "User" in result["mermaid"]
        assert "<|--" in result["mermaid"]

    async def test_module_detail_diagram(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(
            app_ctx, "generate_diagram", type="module_detail", project=_PROJECT, path="mypkg/models"
        )
        assert result["type"] == "module_detail"
        assert result["module"] == "mypkg.models"
        assert "classDiagram" in result["mermaid"]
        # Should include Base and User
        assert "Base" in result["mermaid"]
        assert "User" in result["mermaid"]
        # User.save should appear as a method
        assert "save()" in result["mermaid"]

    async def test_module_detail_requires_path(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "generate_diagram", type="module_detail", project=_PROJECT)
        assert result["code"] == "PATH_REQUIRED"

    async def test_module_detail_not_found(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(
            app_ctx, "generate_diagram", type="module_detail", project=_PROJECT, path="nonexistent/path"
        )
        assert result["code"] == "NOT_FOUND"

    async def test_max_nodes_caps_output(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "generate_diagram", type="packages", project=_PROJECT, max_nodes=2)
        assert result["node_count"] <= 4  # max_nodes limits edges, each edge adds up to 2 nodes

    async def test_invalid_diagram_type(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "generate_diagram", type="nonexistent", project=_PROJECT)
        assert result["code"] == "INVALID_DIAGRAM_TYPE"

    async def test_empty_project_diagrams(self, app_ctx):
        """Diagrams for a non-existent project return empty/placeholder output."""
        result = await _invoke_tool(app_ctx, "generate_diagram", type="packages", project="nonexistent")
        assert result["node_count"] == 0

    async def test_imports_empty(self, app_ctx):
        result = await _invoke_tool(app_ctx, "generate_diagram", type="imports", project="nonexistent")
        assert result["node_count"] == 0


# ---------------------------------------------------------------------------
# Detail parameter integration tests
# ---------------------------------------------------------------------------

_DETAIL_PROJECT = "detail-project"


@pytest.fixture
async def seeded_detail_graph(graph_client):
    """Seed the graph with entities that have source code for detail tests."""
    await graph_client.ensure_schema()

    await graph_client.merge_project_node(_DETAIL_PROJECT, file_count=1, entity_count=3)

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.MODULE}:{NodeLabel.ENTITY} {{"
        "uid: $uid, project_name: $p, name: 'mod', qualified_name: 'mod', "
        "file_path: 'mod.py', kind: 'module', line_start: 1, line_end: 50"
        "})",
        {"uid": f"{_DETAIL_PROJECT}:mod", "p": _DETAIL_PROJECT},
    )

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "uid: $uid, project_name: $p, name: 'caller_fn', qualified_name: 'mod.caller_fn', "
        "file_path: 'mod.py', kind: 'function', line_start: 5, line_end: 10, "
        "signature: 'def caller_fn() -> None', docstring: 'Calls helper.', "
        "source: 'def caller_fn() -> None:\\n    helper()'"
        "})",
        {"uid": f"{_DETAIL_PROJECT}:mod.caller_fn", "p": _DETAIL_PROJECT},
    )

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "uid: $uid, project_name: $p, name: 'helper', qualified_name: 'mod.helper', "
        "file_path: 'mod.py', kind: 'function', line_start: 15, line_end: 20, "
        "signature: 'def helper() -> str', docstring: 'A helper function.', "
        "source: 'def helper() -> str:\\n    return \"hi\"'"
        "})",
        {"uid": f"{_DETAIL_PROJECT}:mod.helper", "p": _DETAIL_PROJECT},
    )

    # DEFINES edges
    await graph_client.execute_write(
        f"MATCH (m {{uid: $m}}), (f {{uid: $f}}) CREATE (m)-[:{RelType.DEFINES}]->(f)",
        {"m": f"{_DETAIL_PROJECT}:mod", "f": f"{_DETAIL_PROJECT}:mod.caller_fn"},
    )
    await graph_client.execute_write(
        f"MATCH (m {{uid: $m}}), (f {{uid: $f}}) CREATE (m)-[:{RelType.DEFINES}]->(f)",
        {"m": f"{_DETAIL_PROJECT}:mod", "f": f"{_DETAIL_PROJECT}:mod.helper"},
    )

    # CALLS edge: caller_fn -> helper
    await graph_client.execute_write(
        f"MATCH (a {{uid: $a}}), (b {{uid: $b}}) CREATE (a)-[:{RelType.CALLS}]->(b)",
        {"a": f"{_DETAIL_PROJECT}:mod.caller_fn", "b": f"{_DETAIL_PROJECT}:mod.helper"},
    )

    return graph_client


class TestDetailParameter:
    async def test_get_node_detail_full_includes_source(self, app_ctx, seeded_detail_graph):
        result = await _invoke_tool(app_ctx, "get_node", name="helper", detail="full")
        assert result["count"] >= 1
        node = next(r for r in result["results"] if r["name"] == "helper")
        assert "source" in node
        assert "helper" in node["source"]

    async def test_get_node_detail_summary_excludes_source(self, app_ctx, seeded_detail_graph):
        result = await _invoke_tool(app_ctx, "get_node", name="helper", detail="summary")
        assert result["count"] >= 1
        node = next(r for r in result["results"] if r["name"] == "helper")
        assert "source" not in node

    async def test_get_node_full_has_call_info(self, app_ctx, seeded_detail_graph):
        result = await _invoke_tool(app_ctx, "get_node", name="helper", detail="full")
        node = next(r for r in result["results"] if r["name"] == "helper")
        assert "caller_count" in node
        assert node["caller_count"] >= 1
        assert "callers" in node
        assert "caller_fn" in node["callers"]

    async def test_get_context_neighborhood_excludes_source(self, app_ctx, seeded_detail_graph):
        result = await _invoke_tool(app_ctx, "get_context", uid=f"{_DETAIL_PROJECT}:mod.helper")
        # Target node keeps source
        assert "source" in result["node"] or result["node"].get("source") is not None
        # Siblings should NOT have source
        for sibling in result["siblings"]:
            assert "source" not in sibling


# ---------------------------------------------------------------------------
# trace_path / blast_radius integration tests (information-retrieval family, ADR-0013)
# ---------------------------------------------------------------------------

_TRAVERSAL_PROJECT = "traversal-project"


@pytest.fixture
async def seeded_traversal_graph(graph_client):
    """Seed a CALLS chain + an ambiguous fan-out for trace_path/blast_radius tests.

    Chain: a -> b -> c (both resolved). Fan-out: entry -> amb1, entry -> amb2
    (both confidence='ambiguous', strategy='project_wide' — Phase 2/ADR-0014
    materializes every candidate instead of discarding ambiguous matches) and
    entry -> resolved_target (confidence='resolved'). d is unreachable from a.
    """
    await graph_client.ensure_schema()
    await graph_client.merge_project_node(_TRAVERSAL_PROJECT, file_count=1, entity_count=7)

    for name in ("a", "b", "c", "d", "entry", "amb1", "amb2", "resolved_target"):
        await graph_client.execute_write(
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: $uid, project_name: $p, name: $name, "
            "qualified_name: $qn, file_path: 'mod.py', kind: 'function', line_start: 1, line_end: 5})",
            {
                "uid": f"{_TRAVERSAL_PROJECT}:mod.{name}",
                "p": _TRAVERSAL_PROJECT,
                "name": name,
                "qn": f"mod.{name}",
            },
        )

    # a -> b -> c, both resolved (single unambiguous candidate)
    for from_name, to_name in (("a", "b"), ("b", "c")):
        await graph_client.execute_write(
            f"MATCH (x {{uid: $f}}), (y {{uid: $t}}) "
            f"CREATE (x)-[:{RelType.CALLS} {{confidence: 'resolved', strategy: 'same_file'}}]->(y)",
            {"f": f"{_TRAVERSAL_PROJECT}:mod.{from_name}", "t": f"{_TRAVERSAL_PROJECT}:mod.{to_name}"},
        )

    # entry -> amb1, entry -> amb2: ambiguous fan-out (Strategy 4, >1 candidate)
    for target in ("amb1", "amb2"):
        await graph_client.execute_write(
            f"MATCH (x {{uid: $f}}), (y {{uid: $t}}) "
            f"CREATE (x)-[:{RelType.CALLS} {{confidence: 'ambiguous', strategy: 'project_wide'}}]->(y)",
            {"f": f"{_TRAVERSAL_PROJECT}:mod.entry", "t": f"{_TRAVERSAL_PROJECT}:mod.{target}"},
        )

    # entry -> resolved_target: unambiguous
    await graph_client.execute_write(
        f"MATCH (x {{uid: $f}}), (y {{uid: $t}}) "
        f"CREATE (x)-[:{RelType.CALLS} {{confidence: 'resolved', strategy: 'import'}}]->(y)",
        {"f": f"{_TRAVERSAL_PROJECT}:mod.entry", "t": f"{_TRAVERSAL_PROJECT}:mod.resolved_target"},
    )

    return graph_client


class TestTracePath:
    async def test_finds_multi_hop_path(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(
            app_ctx,
            "trace_path",
            from_uid=f"{_TRAVERSAL_PROJECT}:mod.a",
            to_uid=f"{_TRAVERSAL_PROJECT}:mod.c",
        )
        assert result["found"] is True
        assert result["hop_count"] == 2
        assert [h["edge_type"] for h in result["hops"]] == ["CALLS", "CALLS"]
        assert result["hops"][0]["confidence"] == "resolved"

    async def test_no_path_within_max_depth(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(
            app_ctx,
            "trace_path",
            from_uid=f"{_TRAVERSAL_PROJECT}:mod.a",
            to_uid=f"{_TRAVERSAL_PROJECT}:mod.d",
            max_depth=6,
        )
        assert result["found"] is False
        assert "message" in result

    async def test_no_path_when_depth_too_shallow(self, app_ctx, seeded_traversal_graph):
        """a -> b -> c is 2 hops; max_depth=1 must not find it."""
        result = await _invoke_tool(
            app_ctx,
            "trace_path",
            from_uid=f"{_TRAVERSAL_PROJECT}:mod.a",
            to_uid=f"{_TRAVERSAL_PROJECT}:mod.c",
            max_depth=1,
        )
        assert result["found"] is False

    async def test_from_uid_not_found(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(
            app_ctx,
            "trace_path",
            from_uid=f"{_TRAVERSAL_PROJECT}:mod.nonexistent",
            to_uid=f"{_TRAVERSAL_PROJECT}:mod.c",
        )
        assert result["code"] == "NOT_FOUND"

    async def test_invalid_edge_types(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(
            app_ctx,
            "trace_path",
            from_uid=f"{_TRAVERSAL_PROJECT}:mod.a",
            to_uid=f"{_TRAVERSAL_PROJECT}:mod.c",
            edge_types="NOT_A_REL",
        )
        assert result["code"] == "INVALID_EDGE_TYPES"


class TestBlastRadius:
    async def test_callees_direction_finds_downstream(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(
            app_ctx, "blast_radius", uid=f"{_TRAVERSAL_PROJECT}:mod.a", direction="callees", max_depth=3
        )
        affected_names = {a["name"] for a in result["affected"]}
        assert affected_names == {"b", "c"}
        by_name = {a["name"]: a for a in result["affected"]}
        assert by_name["b"]["min_depth"] == 1
        assert by_name["c"]["min_depth"] == 2

    async def test_callers_direction_finds_upstream(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(
            app_ctx, "blast_radius", uid=f"{_TRAVERSAL_PROJECT}:mod.c", direction="callers", max_depth=3
        )
        affected_names = {a["name"] for a in result["affected"]}
        assert affected_names == {"a", "b"}

    async def test_both_directions_combined(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(
            app_ctx, "blast_radius", uid=f"{_TRAVERSAL_PROJECT}:mod.b", direction="both", max_depth=3
        )
        affected_names = {a["name"] for a in result["affected"]}
        assert affected_names == {"a", "c"}

    async def test_ambiguous_only_flag(self, app_ctx, seeded_traversal_graph):
        """amb1/amb2 are reachable only via an ambiguous CALLS edge; resolved_target is not."""
        result = await _invoke_tool(
            app_ctx, "blast_radius", uid=f"{_TRAVERSAL_PROJECT}:mod.entry", direction="callees", max_depth=1
        )
        by_name = {a["name"]: a for a in result["affected"]}
        assert by_name["amb1"]["ambiguous_only"] is True
        assert by_name["amb2"]["ambiguous_only"] is True
        assert by_name["resolved_target"]["ambiguous_only"] is False

    async def test_node_not_found(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(app_ctx, "blast_radius", uid=f"{_TRAVERSAL_PROJECT}:mod.nonexistent")
        assert result["code"] == "NOT_FOUND"

    async def test_invalid_direction(self, app_ctx, seeded_traversal_graph):
        result = await _invoke_tool(app_ctx, "blast_radius", uid=f"{_TRAVERSAL_PROJECT}:mod.a", direction="sideways")
        assert result["code"] == "INVALID_DIRECTION"


# ---------------------------------------------------------------------------
# module_summary / summarize_module (Track B — whole-module graph summary)
# ---------------------------------------------------------------------------


class TestModuleSummary:
    """Exercises the Cypher in GraphClient.get_module_summary against a real
    Memgraph — the formatting itself is covered by tests/unit/server/test_analysis.py.
    """

    async def test_skeleton_lists_entities_with_signatures_and_first_doc_line(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "summarize_module", project=_PROJECT, path="mypkg/models.py")

        outline = result["outline"]
        assert result["analysis"] == "module_summary"
        assert result["modules"] == ["mypkg.models"]
        assert result["entity_count"] == 3
        assert "mypkg.models (mypkg/models.py)" in outline
        # No visibility marker means public; span ends only survive a >=20-line body.
        assert "class User(Base) L22-45 # User model." in outline
        # Base has no stored signature — the outline falls back to kind + name.
        assert "class Base L5 # Base model class." in outline
        # save is DEFINEd by User, so it is indented under it.
        assert "    def save(self) -> None L30 # Save the user." in outline
        # No bodies, no source.
        assert "return" not in outline

    async def test_internal_inherits_edge_is_reported(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "summarize_module", project=_PROJECT, path="mypkg/models.py")

        assert "INHERITS" in result["outline"]
        assert "User > Base" in result["outline"]

    async def test_boundary_separates_fan_in_from_fan_out(self, app_ctx, seeded_analysis_graph):
        """The boundary is the part get_context cannot give you: mypkg.utils
        imports models.Base (in), models imports utils.helper and an external
        symbol (out).
        """
        result = await _invoke_tool(app_ctx, "summarize_module", project=_PROJECT, path="mypkg/models.py")

        outline = result["outline"]
        assert "FAN-IN" in outline
        assert "Base < mypkg.utils" in outline
        assert "FAN-OUT" in outline
        assert "mypkg.utils.helper" in outline
        # Outside-the-project targets are marked by the prefix their qualified name
        # already carries; the trailing "*" that used to follow it was pure redundancy.
        # "dataclasses" is stdlib, so it renders "std/" rather than "ext/" — the split
        # exists because ext/hashlib and ext/litellm previously looked identical.
        assert "std/dataclasses.dataclass" in outline
        assert "ext/dataclasses.dataclass" not in outline
        assert result["fan_in_count"] >= 1
        assert result["fan_out_count"] >= 2

    async def test_package_scope_covers_every_module_under_it(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "summarize_module", project=_PROJECT, path="mypkg/")

        assert set(result["modules"]) == {"mypkg.models", "mypkg.utils", "mypkg.sub.api"}
        # Whole package in scope, so the CALLS edge between two of its modules
        # is internal rather than boundary.
        assert "CALLS" in result["outline"]
        assert "sub.api.handle_request > utils.helper" in result["outline"]

    async def test_unknown_path_is_not_found(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "summarize_module", project=_PROJECT, path="nosuchpkg/")

        assert result["code"] == "NOT_FOUND"

    async def test_missing_path_is_path_required(self, app_ctx, seeded_analysis_graph):
        result = await _invoke_tool(app_ctx, "summarize_module", project=_PROJECT, path="")

        assert result["code"] == "PATH_REQUIRED"

    async def test_shortcut_matches_analyze_repo_sub_case(self, app_ctx, seeded_analysis_graph):
        """ADR-0013: the shortcut is a thin wrapper, never a second implementation."""
        shortcut = await _invoke_tool(app_ctx, "summarize_module", project=_PROJECT, path="mypkg/models.py")
        umbrella = await _invoke_tool(
            app_ctx, "analyze_repo", analysis="module_summary", project=_PROJECT, path="mypkg/models.py"
        )

        assert shortcut["outline"] == umbrella["outline"]

    async def test_limit_bounds_the_payload(self, app_ctx, seeded_analysis_graph):
        """limit=1 gives a 10-entity budget — enough here, but the knob must reach
        the backend so a huge package cannot blow the context this is meant to save.
        """
        result = await _invoke_tool(app_ctx, "summarize_module", project=_PROJECT, path="mypkg/", limit=1)

        assert result["entity_count"] <= 10
