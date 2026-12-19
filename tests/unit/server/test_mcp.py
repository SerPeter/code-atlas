"""Unit tests for the MCP server tools (no infrastructure required)."""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.graph.client import GraphClient, QueryTimeoutError
from code_atlas.graph.protocol import View
from code_atlas.schema import (
    _CODE_LABELS,
    _DOC_LABELS,
    _EMBED_CHUNK_LABELS,
    _EMBEDDABLE_LABELS,
    _EXTERNAL_LABELS,
    _TEXT_SEARCHABLE_LABELS,
    SCHEMA_VERSION,
    CallableKind,
    NodeLabel,
    RelType,
    TypeDefKind,
    ValueKind,
    Visibility,
)
from code_atlas.search.embeddings import EmbedClient, EmbeddingError
from code_atlas.search.guidance import find_write_operation, validate_cypher_static
from code_atlas.search.ratelimit import unpaced
from code_atlas.server.mcp import (
    _OVERLAY_SCHEMA,
    AppContext,
    IndexNotReadyError,
    _clamp_depth,
    _compact_node,
    _ensure_root,
    _file_uri_to_path,
    _mark_hidden,
    _maybe_update_root,
    _parse_rel_types,
    _rank_results,
    _register_analysis_tools,
    _register_hybrid_tool,
    _register_info_tools,
    _register_knowledge_tools,
    _register_node_tools,
    _register_query_tools,
    _register_search_tools,
    _register_subagent_tools,
    _register_traversal_tools,
    _resolve_hybrid_scope,
    _resolve_test_patterns,
    _resolve_view,
    _with_staleness,
)
from code_atlas.settings import AtlasSettings, IndexSettings, SearchSettings, derive_project_name, find_git_root

# ---------------------------------------------------------------------------
# Fake context for direct tool invocation
# ---------------------------------------------------------------------------


class _FakeRequestContext:
    request = None  # stdio: no HTTP request behind the call

    def __init__(self, app_ctx: AppContext) -> None:
        self.lifespan_context = app_ctx


class _FakeCtx:
    """Minimal stand-in for mcp.server.mcpserver.Context."""

    def __init__(self, app_ctx: AppContext) -> None:
        self.request_context = _FakeRequestContext(app_ctx)


_NO_CTX_TOOLS = frozenset({"schema_info", "get_usage_guide", "plan_search_strategy"})


async def _invoke_tool(app_ctx: AppContext, tool_name: str, **kwargs: Any) -> dict[str, Any]:
    """Invoke an MCP tool function directly, bypassing the MCP transport layer."""
    server = MCPServer(name="test")
    _register_node_tools(server)
    _register_query_tools(server)
    _register_search_tools(server)
    _register_hybrid_tool(server)
    _register_info_tools(server)
    _register_knowledge_tools(server)
    _register_subagent_tools(server)
    _register_analysis_tools(server)
    _register_traversal_tools(server)

    tool_map = {tool.name: tool for tool in server._tool_manager._tools.values()}
    if tool_name not in tool_map:
        msg = f"Unknown tool: {tool_name}. Available: {sorted(tool_map)}"
        raise ValueError(msg)

    tool = tool_map[tool_name]
    if tool_name not in _NO_CTX_TOOLS:
        kwargs["ctx"] = _FakeCtx(app_ctx)

    return await tool.fn(**kwargs)


# ---------------------------------------------------------------------------
# _rank_results (no DB needed)
# ---------------------------------------------------------------------------


class TestResolveTestPatterns:
    """_resolve_test_patterns backs analyze_repo/find_dead_code/find_complexity_hotspots/
    find_communities/find_hotspots's exclude_tests param — same override semantics as
    hybrid_search's own exclude_tests."""

    def test_none_defers_to_settings_default_true(self):
        settings = SearchSettings(test_filter=True)
        assert _resolve_test_patterns(settings, None) == tuple(settings.test_patterns)

    def test_none_defers_to_settings_default_false(self):
        settings = SearchSettings(test_filter=False)
        assert _resolve_test_patterns(settings, None) == ()

    def test_explicit_true_overrides_settings_default_false(self):
        settings = SearchSettings(test_filter=False)
        assert _resolve_test_patterns(settings, True) == tuple(settings.test_patterns)

    def test_explicit_false_overrides_settings_default_true(self):
        settings = SearchSettings(test_filter=True)
        assert _resolve_test_patterns(settings, False) == ()


class TestRankResults:
    def test_source_before_test(self):
        results = [
            {"name": "Foo", "qualified_name": "tests.test_foo.Foo", "file_path": "tests/test_foo.py"},
            {"name": "Foo", "qualified_name": "mypackage.foo.Foo", "file_path": "mypackage/foo.py"},
        ]
        ranked = _rank_results(results)
        assert ranked[0]["file_path"] == "mypackage/foo.py"
        assert ranked[1]["file_path"] == "tests/test_foo.py"

    def test_public_before_private(self):
        results = [
            {"name": "foo", "qualified_name": "mod._foo", "visibility": "private"},
            {"name": "foo", "qualified_name": "mod.foo", "visibility": "public"},
        ]
        ranked = _rank_results(results)
        assert ranked[0]["visibility"] == "public"
        assert ranked[1]["visibility"] == "private"

    def test_shorter_qn_preferred(self):
        results = [
            {"name": "Svc", "qualified_name": "a.b.c.d.Svc"},
            {"name": "Svc", "qualified_name": "a.Svc"},
        ]
        ranked = _rank_results(results)
        assert ranked[0]["qualified_name"] == "a.Svc"
        assert ranked[1]["qualified_name"] == "a.b.c.d.Svc"

    def test_combined_ranking(self):
        """Source + public beats test + public, which beats test + private."""
        results = [
            {"name": "X", "qualified_name": "tests.X", "file_path": "tests/test.py", "visibility": "private"},
            {"name": "X", "qualified_name": "pkg.X", "file_path": "pkg/mod.py", "visibility": "public"},
            {"name": "X", "qualified_name": "tests.X", "file_path": "tests/test.py", "visibility": "public"},
        ]
        ranked = _rank_results(results)
        assert ranked[0]["file_path"] == "pkg/mod.py"
        assert ranked[1]["visibility"] == "public"
        assert ranked[1]["file_path"] == "tests/test.py"
        assert ranked[2]["visibility"] == "private"

    def test_empty_list(self):
        assert _rank_results([]) == []

    def test_missing_fields_uses_defaults(self):
        """Nodes without visibility or file_path should not crash."""
        results = [
            {"name": "A", "qualified_name": "long.path.A"},
            {"name": "B", "qualified_name": "B"},
        ]
        ranked = _rank_results(results)
        assert ranked[0]["qualified_name"] == "B"
        assert ranked[1]["qualified_name"] == "long.path.A"

    def test_internal_before_external(self):
        """Internal entities rank above ExternalSymbol stubs."""
        results = [
            {
                "name": "Logger",
                "qualified_name": "ext/logging.Logger",
                "_labels": ["ExternalSymbol"],
                "file_path": "",
            },
            {
                "name": "Logger",
                "qualified_name": "mypackage.logging.Logger",
                "_labels": ["TypeDef"],
                "file_path": "mypackage/logging.py",
                "visibility": "public",
            },
        ]
        ranked = _rank_results(results)
        assert ranked[0]["qualified_name"] == "mypackage.logging.Logger"
        assert ranked[1]["qualified_name"] == "ext/logging.Logger"

    def test_external_package_ranked_last(self):
        """ExternalPackage stubs rank below internal entities."""
        results = [
            {
                "name": "os",
                "qualified_name": "ext/os",
                "_labels": ["ExternalPackage"],
                "file_path": "",
            },
            {
                "name": "os",
                "qualified_name": "mypackage.os",
                "_labels": ["Module"],
                "file_path": "mypackage/os.py",
                "visibility": "public",
            },
        ]
        ranked = _rank_results(results)
        assert ranked[0]["qualified_name"] == "mypackage.os"
        assert ranked[1]["qualified_name"] == "ext/os"


# ---------------------------------------------------------------------------
# schema_info (no DB needed)
# ---------------------------------------------------------------------------


class TestSchemaInfo:
    async def test_schema_info_returns_complete_schema(self, settings):
        result = await _invoke_tool(None, "schema_info")  # ty: ignore[invalid-argument-type]

        assert result["schema_version"] == SCHEMA_VERSION
        assert result["uid_format"] == "{project_name}:{qualified_name}"

        # All labels present
        all_labels = (
            set(result["node_labels"]["code"])
            | set(result["node_labels"]["documentation"])
            | set(result["node_labels"]["external"])
            | set(result["node_labels"]["marker"])
            | set(result["node_labels"]["internal"])
            | set(result["node_labels"]["meta"])
        )
        assert all_labels == {lbl.value for lbl in NodeLabel}

        # All relationship types present
        assert set(result["relationship_types"]) == {r.value for r in RelType}

        # Kind discriminators
        assert set(result["kind_discriminators"]["TypeDefKind"]) == {k.value for k in TypeDefKind}
        assert set(result["kind_discriminators"]["CallableKind"]) == {k.value for k in CallableKind}
        assert set(result["kind_discriminators"]["ValueKind"]) == {k.value for k in ValueKind}
        assert set(result["kind_discriminators"]["Visibility"]) == {v.value for v in Visibility}

        # Text/vector searchable labels
        assert set(result["text_searchable_labels"]) == {lbl.value for lbl in _TEXT_SEARCHABLE_LABELS}
        # EmbedChunk is embeddable but not a result: it holds a vector for a node whose
        # text did not fit, and naming it here would invite a query that asks for it.
        assert set(result["vector_searchable_labels"]) == {
            lbl.value for lbl in _EMBEDDABLE_LABELS - _EMBED_CHUNK_LABELS
        }

    async def test_schema_info_label_groups_correct(self, settings):
        result = await _invoke_tool(None, "schema_info")  # ty: ignore[invalid-argument-type]
        assert sorted(result["node_labels"]["code"]) == sorted(lbl.value for lbl in _CODE_LABELS)
        assert sorted(result["node_labels"]["documentation"]) == sorted(lbl.value for lbl in _DOC_LABELS)
        assert sorted(result["node_labels"]["external"]) == sorted(lbl.value for lbl in _EXTERNAL_LABELS)


# ---------------------------------------------------------------------------
# TestVectorSearchMock (no DB needed)
# ---------------------------------------------------------------------------


def _vector_app(settings, graph=None):
    """An app over a mocked graph: a unit test must never open a real GraphClient (see conftest)."""
    if graph is None:
        graph = AsyncMock(spec=GraphClient)
        graph.vector_search = AsyncMock(return_value=[])
    graph.get_project_embedding_model = AsyncMock(return_value=None)
    embed = EmbedClient(settings.embeddings, limiter=unpaced())
    return AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced()), embed


class TestVectorSearchMock:
    async def test_vector_search_embed_error(self, settings):
        """Vector search returns EMBED_ERROR when TEI is unavailable."""
        app_ctx, _ = _vector_app(settings)
        patch_target = "code_atlas.search.embeddings.litellm.aembedding"
        with patch(patch_target, new_callable=AsyncMock, side_effect=Exception("down")):
            result = await _invoke_tool(app_ctx, "vector_search", query="test query")
        assert result["code"] == "EMBED_ERROR"

    async def test_vector_search_mock_tei(self, settings):
        """Vector search with mocked embedding client."""
        mock_vector = [0.1] * (settings.embeddings.dimension or 768)
        app_ctx, embed = _vector_app(settings)
        with patch.object(embed, "embed_one", new_callable=AsyncMock, return_value=mock_vector) as mock_embed:
            result = await _invoke_tool(app_ctx, "vector_search", query="test query")
        assert "results" in result
        mock_embed.assert_called_once_with("test query")
        assert app_ctx.graph.vector_search.await_args.args[0] == mock_vector

    async def test_a_vector_of_the_wrong_size_is_refused_by_name(self, settings):
        """The graph's refusal reaches the caller as DIMENSION_MISMATCH, not as a dead server."""
        graph = GraphClient(settings, driver=MagicMock())
        graph.get_vector_index_info = AsyncMock(
            return_value=[
                {"index_name": "vec_callable", "dimension": 1536},
                {"index_name": "vec_embedchunk", "dimension": 1536},
            ]
        )
        graph.execute = AsyncMock(side_effect=AssertionError("the vector must never be sent"))
        app_ctx, embed = _vector_app(settings, graph)
        with patch.object(embed, "embed_one", new_callable=AsyncMock, return_value=[0.1] * 768):
            result = await _invoke_tool(app_ctx, "vector_search", query="q", label="Callable", project="p")
        assert result["code"] == "DIMENSION_MISMATCH"
        assert "768" in result["error"]
        assert "1536" in result["error"]


# ---------------------------------------------------------------------------
# Label validation on search tools — Cypher injection guard (no DB needed)
# ---------------------------------------------------------------------------

_MALICIOUS_LABEL = "callable', $query, 60) YIELD node WITH node LIMIT 1 MATCH (m) DETACH DELETE m //"


class TestSearchLabelValidation:
    async def test_text_search_rejects_malicious_label(self, settings):
        """An unwhitelisted label must be refused before any graph call (injection guard)."""
        graph = AsyncMock(spec=GraphClient)
        graph.text_search = AsyncMock()
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "text_search", query="x", label=_MALICIOUS_LABEL)
        assert "error" in result
        assert "Invalid label" in result["error"]
        graph.text_search.assert_not_awaited()

    async def test_vector_search_rejects_malicious_label(self, settings):
        graph = AsyncMock(spec=GraphClient)
        graph.vector_search = AsyncMock()
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "vector_search", query="x", label=_MALICIOUS_LABEL)
        assert "error" in result
        assert "Invalid label" in result["error"]
        graph.vector_search.assert_not_awaited()

    async def test_text_search_accepts_valid_label(self, settings):
        graph = AsyncMock(spec=GraphClient)
        graph.text_search = AsyncMock(return_value=[])
        graph.batch_call_stats = AsyncMock(return_value={})
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "text_search", query="x", label="Callable")
        assert "error" not in result
        graph.text_search.assert_awaited_once()


# ---------------------------------------------------------------------------
# _resolve_view — default monorepo scope resolution (no DB needed)
# ---------------------------------------------------------------------------


class TestDefaultScopeProjects:
    async def test_falls_back_to_root_when_get_project_status_fails(self, settings):
        """DB unreachable/erroring must gracefully degrade to the root project name,
        not propagate and break search tools that call this helper."""
        from code_atlas.settings import derive_project_name

        graph = AsyncMock(spec=GraphClient)
        graph.get_project_status = AsyncMock(side_effect=RuntimeError("db down"))
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        root_name = derive_project_name(settings.project_root)
        result = list((await _resolve_view(app)).projects)
        assert result == [root_name]

    async def test_includes_sub_projects_and_excludes_unrelated(self, settings):
        """Sub-projects stored as '{root}/{sub}' are included; an unrelated project whose
        name merely shares the root as a substring (no '/' separator) must not match."""
        from code_atlas.settings import derive_project_name

        root_name = derive_project_name(settings.project_root)
        rows = [
            {"n": {"name": root_name}},
            {"n": {"name": f"{root_name}/sub"}},
            {"n": {"name": f"{root_name}-unrelated"}},
        ]
        graph = AsyncMock(spec=GraphClient)
        graph.get_project_status = AsyncMock(return_value=rows)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = list((await _resolve_view(app)).projects)
        assert set(result) == {root_name, f"{root_name}/sub"}

    async def test_no_sub_projects_returns_root_only(self, settings):
        from code_atlas.settings import derive_project_name

        root_name = derive_project_name(settings.project_root)
        graph = AsyncMock(spec=GraphClient)
        graph.get_project_status = AsyncMock(return_value=[{"n": {"name": root_name}}])
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = list((await _resolve_view(app)).projects)
        assert result == [root_name]

    async def test_includes_extra_vaults_deduped(self, settings, tmp_path):
        """Configured extra_vaults (global vault, harness memory dir) must be appended to the
        default scope — otherwise a user's configured vaults are invisible to no-scope searches.
        A vault name that coincides with an existing root/sibling name must not be duplicated."""
        from code_atlas.settings import ExtraVaultSettings, derive_project_name

        root_name = derive_project_name(settings.project_root)
        settings.knowledge.extra_vaults = [
            ExtraVaultSettings(path=str(tmp_path / "vault"), project_name="global-vault"),
            ExtraVaultSettings(path=str(tmp_path / "vault2"), project_name=root_name),
        ]
        rows = [
            {"n": {"name": root_name}},
            {"n": {"name": f"{root_name}/sub"}},
        ]
        graph = AsyncMock(spec=GraphClient)
        graph.get_project_status = AsyncMock(return_value=rows)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = list((await _resolve_view(app)).projects)
        assert result == [root_name, f"{root_name}/sub", "global-vault"]

    async def test_falls_back_to_root_and_extra_vaults_when_get_project_status_fails(self, settings, tmp_path):
        """The DB-unreachable fallback must also include extra_vaults, for consistency with the
        successful-lookup path."""
        from code_atlas.settings import ExtraVaultSettings, derive_project_name

        root_name = derive_project_name(settings.project_root)
        settings.knowledge.extra_vaults = [
            ExtraVaultSettings(path=str(tmp_path / "vault"), project_name="global-vault")
        ]
        graph = AsyncMock(spec=GraphClient)
        graph.get_project_status = AsyncMock(side_effect=RuntimeError("db down"))
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = list((await _resolve_view(app)).projects)
        assert result == [root_name, "global-vault"]


# ---------------------------------------------------------------------------
# hybrid_search input validation (no DB needed)
# ---------------------------------------------------------------------------


class TestHybridSearchValidation:
    async def test_invalid_search_types_returns_error(self, settings):
        """An unknown channel name must return a clean error envelope, not raise ValueError."""
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "hybrid_search", query="foo", search_types="bogus_channel")
        assert "error" in result
        assert result["code"] == "INVALID_SEARCH_TYPES"

    async def test_non_object_weights_returns_error(self, settings):
        """Valid JSON that isn't an object (e.g. a list) must be rejected cleanly."""
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "hybrid_search", query="foo", weights="[1, 2, 3]")
        assert "error" in result
        assert result["code"] == "INVALID_WEIGHTS"


# ---------------------------------------------------------------------------
# _resolve_hybrid_scope / hybrid_search — a scope matching zero projects must
# be treated as "search nothing", not silently collapse into "no filter"
# ---------------------------------------------------------------------------


class TestResolveHybridScopeZeroMatch:
    async def test_zero_match_glob_returns_none_not_empty_string(self, settings):
        """expand_scope's explicit "match nothing" ([]) must not collapse to
        "" — hybrid_search treats "" exactly like an unset scope (no filter)."""
        graph = AsyncMock(spec=GraphClient)
        graph.get_project_status = AsyncMock(return_value=[{"n": {"name": "libs-shared"}}])
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        resolved = await _resolve_hybrid_scope(app, "totally-nonexistent-*")
        assert resolved is None

    async def test_matching_glob_resolves_normally(self, settings):
        graph = AsyncMock(spec=GraphClient)
        graph.get_project_status = AsyncMock(
            return_value=[{"n": {"name": "libs-shared"}}, {"n": {"name": "libs-other"}}]
        )
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        resolved = await _resolve_hybrid_scope(app, "libs-*")
        assert resolved is not None
        assert ",".join(resolved.projects) == "libs-shared,libs-other"


class TestHybridSearchZeroMatchScope:
    async def test_zero_match_scope_returns_empty_without_unfiltered_search(self, settings):
        """A scope glob matching zero indexed projects must return zero results
        and must NOT fall through to an unrestricted, unfiltered search."""
        graph = AsyncMock(spec=GraphClient)
        graph.get_project_status = AsyncMock(return_value=[{"n": {"name": "libs-shared"}}])
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        with patch("code_atlas.server.mcp._hybrid_search", new_callable=AsyncMock) as fake_search:
            result = await _invoke_tool(app, "hybrid_search", query="foo", scope="totally-nonexistent-*")

        fake_search.assert_not_awaited()
        assert result["results"] == []
        assert result["count"] == 0


# ---------------------------------------------------------------------------
# `truncated` field correctness (no DB needed) — was always False before ATL-104,
# and reported a fabricated total between then and ATL-111
# ---------------------------------------------------------------------------


class TestTruncatedField:
    """The contract: `truncated` is False only when nothing was withheld.

    These assertions used to read ``shown + cut == total``, which the fabricated
    numbers satisfied — a search fetching ``limit + 1`` reported ``total = 21`` for
    ``limit = 20``, so 20 + 1 == 21 held while the repo had 5,000 matches. The test
    checked arithmetic consistency, not truth, and passed throughout (ATL-111).

    A search cannot afford a real count, so it now says so: ``total`` and ``cut`` are
    ``None`` and ``has_more`` is True. "Unknown" is a fact; 1 was not.
    """

    async def test_text_search_truncated_true_when_more_results_than_limit(self, settings):
        available = [{"node": {"uid": f"p:e{i}", "name": "e"}, "score": 1.0} for i in range(30)]

        async def _fake_text_search(query, label="", limit=20, project="", projects=None, *, view):
            return available[:limit]

        graph = AsyncMock(spec=GraphClient)
        graph.text_search = AsyncMock(side_effect=_fake_text_search)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "text_search", query="e", limit=20)
        assert result["count"] == 20
        assert result["truncated"]["has_more"] is True
        assert result["truncated"]["shown"] == 20
        # The load-bearing pair: a count that was never computed must read as unknown,
        # not as a number bounded by the fetch size.
        assert result["truncated"]["total"] is None
        assert result["truncated"]["cut"] is None

    async def test_text_search_truncated_false_when_results_fit(self, settings):
        available = [{"node": {"uid": f"p:e{i}", "name": "e"}, "score": 1.0} for i in range(5)]

        async def _fake_text_search(query, label="", limit=20, project="", projects=None, *, view):
            return available[:limit]

        graph = AsyncMock(spec=GraphClient)
        graph.text_search = AsyncMock(side_effect=_fake_text_search)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "text_search", query="e", limit=20)
        assert result["count"] == 5
        assert result["truncated"] is False

    async def test_vector_search_truncated_true_when_more_results_than_limit(self, settings):
        available = [{"node": {"uid": f"p:e{i}", "name": "e"}, "similarity": 0.9} for i in range(30)]

        async def _fake_vector_search(vector, label="", limit=20, project="", threshold=0.0, projects=None, *, view):
            return available[:limit]

        graph = AsyncMock(spec=GraphClient)
        graph.get_project_embedding_model = AsyncMock(return_value=None)
        graph.vector_search = AsyncMock(side_effect=_fake_vector_search)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        with patch.object(embed, "embed_one", new_callable=AsyncMock, return_value=[0.1] * 768):
            result = await _invoke_tool(app, "vector_search", query="e", limit=20)
        assert result["count"] == 20
        assert result["truncated"]["has_more"] is True
        assert result["truncated"]["shown"] == 20
        # The load-bearing pair: a count that was never computed must read as unknown,
        # not as a number bounded by the fetch size.
        assert result["truncated"]["total"] is None
        assert result["truncated"]["cut"] is None

    async def test_hybrid_search_truncated_true_when_more_results_than_limit(self, settings):
        from code_atlas.search.engine import SearchResult

        available = [
            SearchResult(
                uid=f"p:e{i}",
                name="e",
                qualified_name=f"mod.e{i}",
                kind="function",
                file_path="mod.py",
                line_start=1,
                line_end=2,
                signature="",
                docstring="",
                labels=["Callable"],
                rrf_score=1.0,
            )
            for i in range(30)
        ]

        async def _fake_hybrid_search(*, limit, **_kwargs):
            return available[:limit]

        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        with patch("code_atlas.server.mcp._hybrid_search", side_effect=_fake_hybrid_search):
            result = await _invoke_tool(app, "hybrid_search", query="e", limit=20)
        assert result["count"] == 20
        assert result["truncated"]["has_more"] is True
        assert result["truncated"]["shown"] == 20
        # The load-bearing pair: a count that was never computed must read as unknown,
        # not as a number bounded by the fetch size.
        assert result["truncated"]["total"] is None
        assert result["truncated"]["cut"] is None

    async def test_hybrid_search_not_truncated_when_results_fit(self, settings):
        from code_atlas.search.engine import SearchResult

        available = [
            SearchResult(
                uid=f"p:e{i}",
                name="e",
                qualified_name=f"mod.e{i}",
                kind="function",
                file_path="mod.py",
                line_start=1,
                line_end=2,
                signature="",
                docstring="",
                labels=["Callable"],
                rrf_score=1.0,
            )
            for i in range(5)
        ]

        async def _fake_hybrid_search(*, limit, **_kwargs):
            return available[:limit]

        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        with patch("code_atlas.server.mcp._hybrid_search", side_effect=_fake_hybrid_search):
            result = await _invoke_tool(app, "hybrid_search", query="e", limit=20)
        assert result["count"] == 5
        assert result["truncated"] is False

    async def test_cut_is_never_a_number_bounded_by_the_fetch_size(self, settings):
        """The regression this exists to catch, stated as a negative.

        With 5,000 matches and limit 20 the old code answered
        ``{"shown": 20, "total": 21, "cut": 1}`` — while the MCP server instruction
        told agents to "read `cut` before concluding a short list is a complete one".
        Any small integer here is a lie; only None is honest.
        """
        available = [{"node": {"uid": f"p:e{i}", "name": "e"}, "score": 1.0} for i in range(5000)]

        async def _fake_text_search(query, label="", limit=20, project="", projects=None, *, view):
            return available[:limit]

        graph = AsyncMock(spec=GraphClient)
        graph.text_search = AsyncMock(side_effect=_fake_text_search)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "text_search", query="e", limit=20)
        assert result["truncated"]["cut"] is None, "a fetch-bounded count must not be reported as `cut`"
        assert result["truncated"]["total"] is None

    async def test_a_result_that_knows_nothing_was_withheld_still_reports_false(self, settings):
        """`truncated: False` must keep meaning "complete" — agents depend on it."""
        from code_atlas.server.mcp import _result

        envelope = _result([{"a": 1}], limit=20, query_ms=1.0)
        assert envelope["truncated"] is False


# ---------------------------------------------------------------------------
# Enhanced schema_info (no DB needed)
# ---------------------------------------------------------------------------


class TestSchemaInfoEnhanced:
    async def test_schema_info_has_cypher_examples(self, settings):
        result = await _invoke_tool(None, "schema_info")  # ty: ignore[invalid-argument-type]
        assert "cypher_examples" in result
        assert isinstance(result["cypher_examples"], list)
        assert len(result["cypher_examples"]) >= 5
        for ex in result["cypher_examples"]:
            assert "description" in ex
            assert "query" in ex

    async def test_schema_info_has_relationship_summary(self, settings):
        result = await _invoke_tool(None, "schema_info")  # ty: ignore[invalid-argument-type]
        assert "relationship_summary" in result
        summary = result["relationship_summary"]
        assert isinstance(summary, dict)
        # Every RelType should be described
        for r in RelType:
            assert r.value in summary, f"Missing relationship summary for {r.value}"


# ---------------------------------------------------------------------------
# Subagent tools (no DB needed for most)
# ---------------------------------------------------------------------------


class TestValidateCypher:
    async def test_valid_query(self, settings):
        result = await _invoke_tool(None, "validate_cypher", query="MATCH (n:Callable) RETURN n LIMIT 10")  # ty: ignore[invalid-argument-type]
        assert result["valid"] is True
        errors = [i for i in result["issues"] if i["level"] == "error"]
        assert errors == []

    async def test_invalid_write_query(self, settings):
        result = await _invoke_tool(None, "validate_cypher", query="CREATE (n:Foo {name: 'bar'})")  # ty: ignore[invalid-argument-type]
        assert result["valid"] is False
        assert any("write" in i["message"].lower() for i in result["issues"])

    async def test_invalid_label(self, settings):
        result = await _invoke_tool(None, "validate_cypher", query="MATCH (n:Function) RETURN n LIMIT 10")  # ty: ignore[invalid-argument-type]
        assert result["valid"] is False
        assert any("unknown label" in i["message"].lower() for i in result["issues"])

    async def test_missing_return(self, settings):
        result = await _invoke_tool(None, "validate_cypher", query="MATCH (n:Callable)")  # ty: ignore[invalid-argument-type]
        warnings = [i for i in result["issues"] if i["level"] == "warning"]
        assert any("return" in i["message"].lower() for i in warnings)


# ---------------------------------------------------------------------------
# cypher_query write-keyword guard vs string literals (no DB needed)
# ---------------------------------------------------------------------------


class TestCypherOverlayView:
    """cypher_query stays physical (plan C12) and marks what the session's view hides."""

    VIEW = View(
        view="p@br",
        projects=("p@br", "p"),
        bases=("p",),
        shadow={"p|mod.py": True},
        hidden={"p@other": True},
    )

    def test_hidden_nodes_and_foreign_overlay_edges_are_marked(self):
        rows: list[dict[str, Any]] = [
            {
                "n": {"_labels": ["Callable"], "project_name": "p", "file_path": "mod.py"},
                "w": {"_labels": ["Callable"], "project_name": "p@other", "file_path": "x.py"},
                "env": {"_labels": ["EnvVar"], "project_name": "p", "file_path": "mod.py"},
                "ok": [{"_labels": ["Callable"], "project_name": "p", "file_path": "util.py"}],
                "mine": {"_type": "OVL_CALLS", "view": "p@br"},
                "theirs": {"_type": "OVL_CALLS", "view": "p@other"},
                "base": {"_type": "CALLS"},
                "count": 3,
            }
        ]
        _mark_hidden(rows, self.VIEW)
        (row,) = rows
        assert row["n"]["_atlas_hidden"] == "shadowed"
        assert row["w"]["_atlas_hidden"] == "out_of_view"
        assert row["theirs"]["_atlas_hidden"] == "out_of_view"
        for key in ("env", "mine", "base"):
            assert "_atlas_hidden" not in row[key], key
        assert "_atlas_hidden" not in row["ok"][0]
        assert row["count"] == 3

    def test_the_schema_info_idiom_is_a_query_both_tools_accept(self):
        for text in (_OVERLAY_SCHEMA["example"], _OVERLAY_SCHEMA["where_idiom"] + " RETURN a LIMIT 1"):
            assert find_write_operation(text) is None, text
            assert [i for i in validate_cypher_static(text) if i.level == "error"] == [], text

    async def test_the_view_parameters_are_bound_and_a_plain_answer_is_unchanged(self, settings):
        graph = AsyncMock(spec=GraphClient)
        graph.execute = AsyncMock(return_value=[{"x": 1}])
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "cypher_query", query="MATCH (n) RETURN 1 AS x")
        assert graph.execute.await_args is not None
        (_query, params), _ = graph.execute.await_args
        assert set(params) == {"atlas_projects", "atlas_bases", "atlas_shadow_map", "atlas_hidden_map", "atlas_view"}
        assert set(result) == {"results", "count", "truncated", "query_ms"}


class TestCypherQueryWriteKeywordGuard:
    async def test_allows_string_literal_matching_write_keyword(self, settings):
        """A literal value equal to a write keyword (e.g. 'set') must not trigger rejection."""
        graph = AsyncMock(spec=GraphClient)
        graph.execute = AsyncMock(return_value=[{"name": "set"}])
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "cypher_query", query="MATCH (n) WHERE n.name = 'set' RETURN n.name AS name")
        assert "error" not in result
        graph.execute.assert_awaited_once()

    async def test_still_rejects_unquoted_write_keyword(self, settings):
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "cypher_query", query="MATCH (n) WHERE n.name = 'x' SET n.name = 'y'")
        assert result["code"] == "WRITE_REJECTED"
        graph.execute.assert_not_awaited()

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (n) /* ' */ SET n.x = 1 RETURN n",
            "MATCH (n) // it's\n SET n.x = 1 RETURN n",
            "MATCH (n) WITH n AS `it's` SET `it's`.x = 1 RETURN 1",
            "MATCH (n) WHERE n.x = 5SET n.y = 1 RETURN n",
            "MATCH (n) RETURN n /* ' SET n.x = 1",
            "CALL mg.create_module_file('a.py', 'x') YIELD path RETURN path",
            "CALL `mg`.`create_module_file`('a.py', 'x') YIELD path RETURN path",
            "CALL/**/mg.create_module_file('a.py', 'x') YIELD path RETURN path",
            "MATCH (n) CALL { CALL mg.load_all() RETURN 1 AS x } RETURN x",
            "LOAD CSV FROM 'http://example.test/x.csv' NO HEADER AS row RETURN row",
            "MATCH (n) LOAD CSV FROM '/etc/passwd' NO HEADER AS row RETURN row",
            "STORAGE MODE IN_MEMORY_ANALYTICAL // LIMIT 1",
            "TERMINATE TRANSACTIONS '1' // LIMIT 1",
            # To Memgraph this "//" is a division and an empty comment, because of the bare CR.
            "MATCH (n) WHERE 1 //**/ 1 = 1 SET n.x = 1 RETURN n \r LIMIT 5",
            "RETURN 1 AS o //x\r",
            "WITH 1 AS c LOAD\u180eCSV FROM '/etc/passwd' NO HEADER AS row RETURN row",
            "RETURN xml_module.parse('', false, '/tmp/x.xml') AS r",
            "RETURN llm . complete ('hi', {api_base: 'http://example.test'}) AS r",
            "CALL mg.`create_module``_file`('a.py', 'x') YIELD path RETURN path",
            "CALL `mg.create_module_file`('a.py', 'x') YIELD path RETURN path",
            "MATCH (n) CALL/**/`create.set_property`(n, 'x', 1) YIELD node RETURN node",
        ],
    )
    async def test_neither_tool_accepts_a_disguised_write(self, settings, query):
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        result = await _invoke_tool(app, "cypher_query", query=query)
        assert result.get("code") == "WRITE_REJECTED"
        assert (await _invoke_tool(app, "validate_cypher", query=query))["valid"] is False
        graph.execute.assert_not_awaited()  # not even as EXPLAIN

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (n) WHERE n.name = 'set' RETURN n",
            "MATCH (n) WHERE n.name = 'it\\'s // set' RETURN n",
            "MATCH (n) /* don't SET anything */ RETURN n",
            "// who calls it?\nMATCH (n) RETURN n",
            "MATCH (n) RETURN n.x AS `set`",
            "MATCH (a)-[:CALLS*1..3]->(b) RETURN b",
            "MATCH (n) CALL { WITH n RETURN n.name AS x } RETURN x",
            "CALL vector_search.show_index_info() YIELD * RETURN *",
            "MATCH (a)-[call:CALLS]->(b) RETURN a.name, call",
            "MATCH (n) RETURN count(n) AS call ORDER BY call DESC",
            "MATCH (n) WHERE n.name IN ['größe'] // größe\r\nRETURN n",
            "RETURN text.indexOf('abc', 'b') AS i",
            "MATCH (n) CALL (n) { RETURN n.name AS x } RETURN x",
            "USING INDEX :`Callable`(name) MATCH (n:Callable) WHERE n.name = 'a' RETURN n",
        ],
    )
    async def test_both_tools_accept_a_read(self, settings, query):
        graph = AsyncMock(spec=GraphClient)
        graph.execute = AsyncMock(return_value=[])
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())

        assert "error" not in await _invoke_tool(app, "cypher_query", query=query)
        assert (await _invoke_tool(app, "validate_cypher", query=query))["valid"] is True


# ---------------------------------------------------------------------------
# cypher_query/validate_cypher on the sqlite backend — deliberate exception
# (see graph/protocol.py, ADR-0015): arbitrary agent-authored Cypher has no
# SQL translation, so these must return a clean structured error, not crash.
# ---------------------------------------------------------------------------


class TestCypherToolsSqliteBackendGuard:
    async def test_cypher_query_returns_unsupported_backend_error(self, settings, tmp_path):
        async with SqliteGraphClient(tmp_path / "graph.sqlite3") as graph:
            embed = EmbedClient(settings.embeddings, limiter=unpaced())
            app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())  # ty: ignore[invalid-argument-type]

            result = await _invoke_tool(app, "cypher_query", query="MATCH (n:Callable) RETURN n LIMIT 10")

            assert result["code"] == "UNSUPPORTED_BACKEND"
            assert "error" in result

    async def test_validate_cypher_skips_explain_with_info_issue_not_crash(self, settings, tmp_path):
        async with SqliteGraphClient(tmp_path / "graph.sqlite3") as graph:
            embed = EmbedClient(settings.embeddings, limiter=unpaced())
            app = AppContext(bus=AsyncMock(), graph=graph, settings=settings, embed=embed, limiter=unpaced())  # ty: ignore[invalid-argument-type]

            result = await _invoke_tool(app, "validate_cypher", query="MATCH (n:Callable) RETURN n LIMIT 10")

            assert result["valid"] is True  # static checks alone still pass
            assert any("sqlite" in i["message"].lower() for i in result["issues"])


class TestGetUsageGuide:
    async def test_default_guide(self, settings):
        result = await _invoke_tool(None, "get_usage_guide")  # ty: ignore[invalid-argument-type]
        assert result["topic"] == "quickstart"
        assert len(result["guide"]) > 50

    async def test_specific_topic(self, settings):
        result = await _invoke_tool(None, "get_usage_guide", topic="cypher")  # ty: ignore[invalid-argument-type]
        assert result["topic"] == "cypher"
        assert "cypher" in result["guide"].lower()

    async def test_unknown_topic(self, settings):
        result = await _invoke_tool(None, "get_usage_guide", topic="nonexistent")  # ty: ignore[invalid-argument-type]
        assert "unknown topic" in result["guide"].lower()

    async def test_available_topics(self, settings):
        result = await _invoke_tool(None, "get_usage_guide")  # ty: ignore[invalid-argument-type]
        assert "available_topics" in result
        assert "searching" in result["available_topics"]


class TestPlanSearchStrategy:
    async def test_identifier_query(self, settings):
        result = await _invoke_tool(None, "plan_search_strategy", question="MyClass")  # ty: ignore[invalid-argument-type]
        assert result["recommended_tool"] == "get_node"
        assert "alternatives" in result

    async def test_natural_language_query(self, settings):
        result = await _invoke_tool(None, "plan_search_strategy", question="how does authentication handle tokens")  # ty: ignore[invalid-argument-type]
        assert result["recommended_tool"] in ("hybrid_search", "cypher_query")
        assert "explanation" in result

    async def test_structural_query(self, settings):
        result = await _invoke_tool(None, "plan_search_strategy", question="what calls the process function")  # ty: ignore[invalid-argument-type]
        assert result["recommended_tool"] == "cypher_query"


# ---------------------------------------------------------------------------
# Staleness flag tests (no DB needed)
# ---------------------------------------------------------------------------


class TestWithStaleness:
    @pytest.fixture(autouse=True)
    def _fast_staleness_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Shrink the staleness budget so the timeout tests do not sit through it.

        Two tests here drive the timeout branch by making the check block, and with the
        real 5s budget each cost 5.01s -- measured, a third of this suite's runtime for
        two tests. What is under test is what the code *does* when the check does not
        finish in time, never how long "in time" is, so a smaller budget cannot make them
        vacuous. It was an inline literal until now, which left them no way to shrink it.
        """
        monkeypatch.setattr("code_atlas.server.mcp._STALENESS_TIMEOUT_S", 0.05)

    async def test_scope_matching_comma_separated(self, settings):
        """Comma-separated scope with matching project triggers staleness check."""
        from code_atlas.indexing.orchestrator import StalenessChecker, StalenessInfo

        checker = StalenessChecker(settings.project_root, project_name="myproject")
        # Mock the check method to return not stale
        mock_graph = AsyncMock()
        mock_graph.get_project_git_hash = AsyncMock(return_value="abc123")

        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(
            bus=AsyncMock(), graph=mock_graph, settings=settings, embed=embed, staleness=checker, limiter=unpaced()
        )

        # Patch checker.check to return a known StalenessInfo
        with patch.object(
            checker, "check", new_callable=AsyncMock, return_value=StalenessInfo(stale=False, current_commit="abc123")
        ):
            result = {"results": []}
            annotated = await _with_staleness(app, result, scope="myproject,other")
            assert annotated["stale"] is False

    async def test_scope_mismatch_skips_check(self, settings):
        """Scope that doesn't include checker's project returns result unchanged."""
        from code_atlas.indexing.orchestrator import StalenessChecker

        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(), graph=mock_graph, settings=settings, embed=embed, staleness=checker, limiter=unpaced()
        )

        result = {"results": []}
        annotated = await _with_staleness(app, result, scope="other_project")
        # Should skip check entirely — no "stale" key added
        assert "stale" not in annotated

    async def test_an_overlay_behind_its_base_says_so_whatever_the_scope(self, settings):
        """Lifecycle gap 7: an explicit project skips the checkout's own check, but an overlay
        that has not caught up with its base is still reported -- before the early return."""
        from code_atlas.indexing.orchestrator import StalenessChecker

        checker = StalenessChecker(settings.project_root, project_name="myproject")
        inputs = {"base_project": "b", "base_epoch_seen": 3, "base_generation_seen": "g", "base_generation": "g"}
        graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(),
            graph=graph,
            settings=settings,
            embed=EmbedClient(settings.embeddings, limiter=unpaced()),
            staleness=checker,
            limiter=unpaced(),
        )
        overlay = View(view="b@br", bases=("b",))

        graph.get_view_inputs = AsyncMock(return_value={**inputs, "base_content_epoch": 5})
        annotated = await _with_staleness(app, {"results": []}, scope="other_project", view=overlay)
        assert annotated["base_stale"] == [{"checkout": "b@br", "base": "b", "seen": 3, "current": 5}]
        assert "stale" not in annotated

        graph.get_view_inputs = AsyncMock(return_value={**inputs, "base_content_epoch": 3})
        assert "base_stale" not in await _with_staleness(app, {"results": []}, scope="other_project", view=overlay)
        # A base view reads nothing extra.
        graph.get_view_inputs.reset_mock()
        await _with_staleness(app, {"results": []}, scope="other_project", view=View.base(["b"], hidden=["b@br"]))
        graph.get_view_inputs.assert_not_awaited()

    async def test_indeterminate_state_returns_none(self, settings):
        """Never-indexed project returns stale=None (indeterminate)."""
        from code_atlas.indexing.orchestrator import StalenessChecker, StalenessInfo

        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(), graph=mock_graph, settings=settings, embed=embed, staleness=checker, limiter=unpaced()
        )

        # Simulate never-indexed: stale=True but no last_indexed_commit
        with patch.object(
            checker,
            "check",
            new_callable=AsyncMock,
            return_value=StalenessInfo(stale=True, current_commit="abc123", last_indexed_commit=None),
        ):
            result = {"results": []}
            annotated = await _with_staleness(app, result, scope="myproject")
            assert annotated["stale"] is None

    async def test_changed_files_capped_at_ten(self, settings):
        """A large diff must not swamp the reply: 10 files, then a '+ N more files' marker."""
        from code_atlas.indexing.orchestrator import StalenessChecker, StalenessInfo

        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(
            bus=AsyncMock(), graph=AsyncMock(), settings=settings, embed=embed, staleness=checker, limiter=unpaced()
        )
        files = [f"src/f{i}.py" for i in range(2500)]

        with patch.object(
            checker,
            "check",
            new_callable=AsyncMock,
            return_value=StalenessInfo(
                stale=True, last_indexed_commit="abc123", current_commit="def456", changed_files=files
            ),
        ):
            annotated = await _with_staleness(app, {"results": []}, scope="myproject")
            assert annotated["changed_files"] == [*files[:10], "+ 2490 more files"]

        app.stale_reported = None
        with patch.object(
            checker,
            "check",
            new_callable=AsyncMock,
            return_value=StalenessInfo(
                stale=True, last_indexed_commit="abc123", current_commit="def456", changed_files=files[:10]
            ),
        ):
            annotated = await _with_staleness(app, {"results": []}, scope="myproject")
            assert annotated["changed_files"] == files[:10]

    async def test_a_shared_server_gives_every_client_the_details(self, settings):
        """One AppContext serves them all: "listed in an earlier reply" may be another client's reply."""
        from code_atlas.indexing.orchestrator import StalenessInfo
        from code_atlas.server.mcp import _describe_staleness

        app = AppContext(
            bus=AsyncMock(), graph=AsyncMock(), settings=settings, embed=None, limiter=unpaced(), shared=True
        )
        info = StalenessInfo(stale=True, last_indexed_commit="abc", current_commit="def", changed_files=["a.py"])
        for _client in range(2):
            result: dict = {}
            _describe_staleness(app, result, info)
            assert result == {"stale_since": "abc", "changed_files": ["a.py"]}

    async def test_stale_details_shown_once_then_one_line(self, settings):
        """Details once per checkpoint/HEAD pair; repeats get a one-line note; a new pair or freshness resets."""
        from code_atlas.indexing.orchestrator import StalenessChecker, StalenessInfo

        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(
            bus=AsyncMock(), graph=AsyncMock(), settings=settings, embed=embed, staleness=checker, limiter=unpaced()
        )
        stale = StalenessInfo(
            stale=True, last_indexed_commit="abc12345ff", current_commit="def456", changed_files=["a.py", "b.py"]
        )
        moved = StalenessInfo(
            stale=True, last_indexed_commit="abc12345ff", current_commit="789aaa", changed_files=["a.py"]
        )
        fresh = StalenessInfo(stale=False, current_commit="789aaa")

        async def annotate(info: StalenessInfo) -> dict:
            with patch.object(checker, "check", new_callable=AsyncMock, return_value=info):
                return await _with_staleness(app, {"results": []}, scope="myproject")

        first = await annotate(stale)
        assert first["changed_files"] == ["a.py", "b.py"]
        assert "stale_note" not in first

        second = await annotate(stale)
        assert second["stale"] is True
        assert "changed_files" not in second
        assert "stale_since" not in second
        assert second["stale_note"] == "index behind HEAD since abc12345, 2 files changed (listed in an earlier reply)"

        assert (await annotate(moved))["changed_files"] == ["a.py"]  # HEAD moved: detail again
        assert (await annotate(fresh))["stale"] is False
        assert (await annotate(moved))["changed_files"] == ["a.py"]  # stale again after fresh: detail again

    async def test_lock_mode_stale_returns_error(self, settings):
        """Lock mode with stale index returns STALE_INDEX error."""
        from code_atlas.indexing.orchestrator import StalenessChecker, StalenessInfo

        lock_settings = AtlasSettings(project_root=settings.project_root, index=IndexSettings(stale_mode="lock"))
        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(), graph=mock_graph, settings=lock_settings, embed=embed, staleness=checker, limiter=unpaced()
        )

        with patch.object(
            checker,
            "check",
            new_callable=AsyncMock,
            return_value=StalenessInfo(stale=True, last_indexed_commit="abc123", current_commit="def456"),
        ):
            result = {"results": []}
            annotated = await _with_staleness(app, result, scope="myproject")
            assert annotated["code"] == "STALE_INDEX"
            assert "error" in annotated

    async def test_lock_mode_not_stale_passes_through(self, settings):
        """Lock mode with fresh index passes result through unchanged."""
        from code_atlas.indexing.orchestrator import StalenessChecker, StalenessInfo

        lock_settings = AtlasSettings(project_root=settings.project_root, index=IndexSettings(stale_mode="lock"))
        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(), graph=mock_graph, settings=lock_settings, embed=embed, staleness=checker, limiter=unpaced()
        )

        with patch.object(
            checker,
            "check",
            new_callable=AsyncMock,
            return_value=StalenessInfo(stale=False, current_commit="abc123"),
        ):
            result = {"results": []}
            annotated = await _with_staleness(app, result, scope="myproject")
            assert "error" not in annotated
            assert annotated["stale"] is False

    async def test_lock_mode_refuses_when_freshness_cannot_be_verified(self, settings):
        """`lock` must fail CLOSED (ATL-111).

        Its whole purpose is refusing answers from a stale index. Serving one because the
        check timed out defeats the setting the user deliberately chose — the one place
        where carrying on is the wrong default.
        """
        import asyncio

        from code_atlas.indexing.orchestrator import StalenessChecker

        lock_settings = AtlasSettings(project_root=settings.project_root, index=IndexSettings(stale_mode="lock"))
        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(
            bus=AsyncMock(),
            graph=AsyncMock(),
            settings=lock_settings,
            embed=embed,
            staleness=checker,
            limiter=unpaced(),
        )

        async def _slow_check(*_args, **_kwargs):
            await asyncio.sleep(60)

        with patch.object(checker, "check", side_effect=_slow_check):
            annotated = await _with_staleness(app, {"results": [{"uid": "t:f"}]}, scope="myproject")

        assert annotated["code"] == "STALE_UNKNOWN"
        assert "results" not in annotated, "a locked query must not return rows it could not vouch for"

    async def test_stale_mode_rejects_an_unknown_value(self):
        """A typo used to fall through to warn, silently disabling `lock`."""
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            # Deliberately invalid. The Literal makes ty reject it statically too,
            # which is the fix working rather than a problem with the test.
            IndexSettings(stale_mode="lcok")  # ty: ignore[invalid-argument-type]

    async def test_ignore_mode_skips_check(self, settings):
        """Ignore mode skips staleness check entirely — result unchanged, check not called."""
        from code_atlas.indexing.orchestrator import StalenessChecker

        ignore_settings = AtlasSettings(project_root=settings.project_root, index=IndexSettings(stale_mode="ignore"))
        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(),
            graph=mock_graph,
            settings=ignore_settings,
            embed=embed,
            staleness=checker,
            limiter=unpaced(),
        )

        with patch.object(checker, "check", new_callable=AsyncMock) as mock_check:
            result = {"results": []}
            annotated = await _with_staleness(app, result, scope="myproject")
            # `ignore` returns before the check runs at all, so the envelope is
            # genuinely untouched — unlike the timeout path, which must say so.
            assert annotated == result
            assert "stale" not in annotated
            mock_check.assert_not_called()

    async def test_staleness_timeout_says_the_check_did_not_run(self, settings):
        """A check that could not run must not read as "verified fresh" (ATL-111).

        This previously asserted the envelope came back untouched. An absent `stale` key
        is indistinguishable from a confirmed-fresh one, so "unmodified" was the bug.
        """
        import asyncio

        from code_atlas.indexing.orchestrator import StalenessChecker

        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(), graph=mock_graph, settings=settings, embed=embed, staleness=checker, limiter=unpaced()
        )

        async def _slow_check(*_args, **_kwargs):
            await asyncio.sleep(60)

        with patch.object(checker, "check", side_effect=_slow_check):
            result = {"results": [{"uid": "test:foo"}]}
            annotated = await _with_staleness(app, result, scope="myproject")
            # Timeout fires (5s) — original result returned without stale keys
            # Explicitly "unknown", not absent — absent is what read as fresh.
            assert annotated["stale"] is None
            assert annotated["stale_check"] == "timed_out"
            assert annotated["results"] == [{"uid": "test:foo"}]

    async def test_staleness_query_timeout_says_the_check_did_not_run(self, settings):
        """QueryTimeoutError (raised by checker.check -> graph.execute on a slow DB query)
        must be caught alongside plain TimeoutError — not propagate and discard results."""
        from code_atlas.indexing.orchestrator import StalenessChecker

        checker = StalenessChecker(settings.project_root, project_name="myproject")
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(), graph=mock_graph, settings=settings, embed=embed, staleness=checker, limiter=unpaced()
        )

        with patch.object(checker, "check", side_effect=QueryTimeoutError(5.0, "get_project_git_hash")):
            result = {"results": [{"uid": "test:foo"}]}
            annotated = await _with_staleness(app, result, scope="myproject")
            # Explicitly "unknown", not absent — absent is what read as fresh.
            assert annotated["stale"] is None
            assert annotated["stale_check"] == "timed_out"
            assert annotated["results"] == [{"uid": "test:foo"}]


# ---------------------------------------------------------------------------
# find_git_root (no DB needed)
# ---------------------------------------------------------------------------


class TestFindGitRoot:
    def test_found(self, tmp_path):
        """Subdirectory resolves to parent containing .git/."""
        (tmp_path / ".git").mkdir()
        sub = tmp_path / "a" / "b"
        sub.mkdir(parents=True)
        assert find_git_root(sub) == tmp_path

    def test_not_found(self, tmp_path):
        """No .git in tree → returns None."""
        sub = tmp_path / "a" / "b"
        sub.mkdir(parents=True)
        assert find_git_root(sub) is None


# ---------------------------------------------------------------------------
# _file_uri_to_path (no DB needed)
# ---------------------------------------------------------------------------


class TestFileUriToPath:
    def test_posix_uri(self):
        p = _file_uri_to_path("file:///home/user/project")
        assert str(p).replace("\\", "/").endswith("/home/user/project")

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific path handling")
    def test_windows_uri(self):
        p = _file_uri_to_path("file:///D:/dev/project")
        assert p == Path("D:/dev/project")


# ---------------------------------------------------------------------------
# _maybe_update_root (no DB needed)
# ---------------------------------------------------------------------------


class TestMaybeUpdateRoot:
    async def test_skips_when_checked(self, settings):
        """roots_checked=True → no-op, no session access."""
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(
            bus=AsyncMock(), graph=mock_graph, settings=settings, embed=embed, roots_checked=True, limiter=unpaced()
        )
        ctx = MagicMock()
        await _maybe_update_root(app, ctx)
        # Should not have touched session at all
        ctx.session.list_roots.assert_not_called() if hasattr(ctx.session, "list_roots") else None
        assert app.roots_checked is True

    async def test_handles_timeout(self, settings):
        """list_roots() times out → keeps current root."""
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        app = AppContext(bus=AsyncMock(), graph=mock_graph, settings=settings, embed=embed, limiter=unpaced())
        ctx = MagicMock()
        # Simulate a timeout on list_roots
        ctx.session.list_roots = AsyncMock(side_effect=TimeoutError)
        await _maybe_update_root(app, ctx)
        assert app.roots_checked is True
        assert app.settings.project_root == settings.project_root

    async def test_restarts_daemon_on_new_root(self, tmp_path, settings):
        """list_roots() returns a different *project* root → daemon stop+start called."""
        new_root = tmp_path / "other_project"
        new_root.mkdir()
        (new_root / ".git").mkdir()  # a real project root (git repo) — eligible to switch

        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        mock_graph.get_embedding_config = AsyncMock(return_value=None)
        old_daemon = AsyncMock()
        old_daemon.stop = AsyncMock()
        app = AppContext(
            bus=AsyncMock(),
            graph=mock_graph,
            settings=settings,
            embed=embed,
            daemon=old_daemon,
            resolved_root=settings.project_root,
            limiter=unpaced(),
        )

        # Mock list_roots to return a different root
        mock_root = MagicMock()
        mock_root.uri = new_root.as_uri()
        mock_result = MagicMock()
        mock_result.roots = [mock_root]

        ctx = MagicMock()
        ctx.session.list_roots = AsyncMock(return_value=mock_result)

        # Mock the new DaemonManager that _switch_root creates
        mock_new_daemon = AsyncMock()
        mock_new_daemon.start = AsyncMock(return_value=False)
        with patch("code_atlas.server.mcp.DaemonManager", return_value=mock_new_daemon):
            await _maybe_update_root(app, ctx)

        assert app.roots_checked is True
        old_daemon.stop.assert_awaited_once()
        assert app.settings.project_root == new_root
        assert app.resolved_root == new_root

    async def test_a_root_that_enables_embeddings_preloads_litellm_first(self, tmp_path, settings, monkeypatch):
        """The launch config had them off, so nothing preloaded; the new root's client must not import cold."""
        from contextlib import asynccontextmanager

        from code_atlas.server.mcp import _switch_root

        new_root = tmp_path / "other_project"
        new_root.mkdir()
        (new_root / ".git").mkdir()
        (new_root / "atlas.local.toml").write_text("[embeddings]\nenabled = true\n", encoding="utf-8")
        settings.embeddings.enabled = False

        order: list[str] = []

        async def preload() -> None:
            order.append("preload")

        def client(*_args: Any, **_kwargs: Any) -> MagicMock:
            order.append("client")
            return MagicMock()

        @asynccontextmanager
        async def queue(*_args: Any, **_kwargs: Any):
            yield AsyncMock(), None

        monkeypatch.setattr("code_atlas.server.mcp.preload_litellm", preload)
        monkeypatch.setattr("code_atlas.server.mcp.EmbedClient", client)
        monkeypatch.setattr("code_atlas.server.mcp.use_queue", queue)
        app = AppContext(
            bus=AsyncMock(),
            graph=AsyncMock(),
            settings=settings,
            embed=None,
            daemon=AsyncMock(),
            resolved_root=settings.project_root,
            limiter=unpaced(),
            auto_index=False,
        )
        await _switch_root(app, new_root)
        assert app.settings.embeddings.enabled
        assert order == ["preload", "client"]

    async def test_ignores_non_project_root(self, tmp_path, settings):
        """A probed root that is not an Atlas project (no atlas.toml, not a git root)
        must NOT hijack the served project namespace — identity stays stable."""
        bare_root = tmp_path / "not_a_project"
        bare_root.mkdir()  # no .git, no atlas.toml

        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        mock_graph = AsyncMock()
        old_daemon = AsyncMock()
        old_daemon.stop = AsyncMock()
        app = AppContext(
            bus=AsyncMock(),
            graph=mock_graph,
            settings=settings,
            embed=embed,
            daemon=old_daemon,
            resolved_root=settings.project_root,
            limiter=unpaced(),
        )

        mock_root = MagicMock()
        mock_root.uri = bare_root.as_uri()
        mock_result = MagicMock()
        mock_result.roots = [mock_root]

        ctx = MagicMock()
        ctx.session.list_roots = AsyncMock(return_value=mock_result)

        await _maybe_update_root(app, ctx)

        assert app.roots_checked is True
        old_daemon.stop.assert_not_awaited()
        assert app.settings.project_root == settings.project_root
        assert app.resolved_root == settings.project_root


# ---------------------------------------------------------------------------
# QueryTimeoutError handling in MCP tools (no DB needed)
# ---------------------------------------------------------------------------


class TestQueryTimeout:
    """Verify each tool returns QUERY_TIMEOUT error envelope on timeout."""

    @pytest.fixture
    def timeout_app(self, settings):
        """AppContext with graph.execute mocked to raise QueryTimeoutError."""
        mock_graph = AsyncMock(spec=GraphClient)
        mock_graph.execute = AsyncMock(side_effect=QueryTimeoutError(10.0, "MATCH (n) RETURN n"))
        mock_graph.text_search = AsyncMock(side_effect=QueryTimeoutError(10.0, "text_search"))
        mock_graph.vector_search = AsyncMock(side_effect=QueryTimeoutError(10.0, "vector_search"))
        mock_graph.graph_search = AsyncMock(side_effect=QueryTimeoutError(10.0, "graph_search"))
        mock_graph.get_project_status = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_project_status"))
        mock_graph.get_project_embedding_model = AsyncMock(return_value=None)
        mock_graph.count_entities = AsyncMock(side_effect=QueryTimeoutError(10.0, "count_entities"))
        # analyze_repo/generate_diagram/trace_path/find_dead_code/find_complexity_hotspots/
        # blast_radius now call named GraphBackend methods (query construction moved into
        # GraphClient — see graph/protocol.py) instead of graph.execute() directly, so the
        # mock needs those entry points configured too, not just .execute().
        mock_graph.get_structure_overview = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_structure_overview"))
        mock_graph.get_diagram_packages = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_diagram_packages"))
        mock_graph.trace_path_between = AsyncMock(side_effect=QueryTimeoutError(10.0, "trace_path_between"))
        mock_graph.get_dead_code_candidates = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_dead_code_candidates"))
        mock_graph.get_complexity_hotspots = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_complexity_hotspots"))
        mock_graph.get_module_summary = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_module_summary"))
        mock_graph.node_exists = AsyncMock(side_effect=QueryTimeoutError(10.0, "node_exists"))
        # get_node/get_context/index_status/list_projects now call named GraphBackend methods
        # (query construction moved into GraphClient — see graph/protocol.py) instead of
        # graph.execute() directly, so the mock needs those entry points configured too.
        mock_graph.get_node_exact_matches = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_node_exact_matches"))
        mock_graph.get_node_partial_matches = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_node_partial_matches"))
        mock_graph.get_entity_by_uid = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_entity_by_uid"))
        mock_graph.get_label_counts = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_label_counts"))
        mock_graph.get_project_dependency_edges = AsyncMock(
            side_effect=QueryTimeoutError(10.0, "get_project_dependency_edges")
        )
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        return AppContext(bus=AsyncMock(), graph=mock_graph, settings=settings, embed=embed, limiter=unpaced())

    async def test_get_node_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "get_node", name="Foo")
        assert result["code"] == "QUERY_TIMEOUT"
        assert "error" in result

    async def test_cypher_query_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "cypher_query", query="MATCH (n:Callable) RETURN n")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_get_context_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "get_context", uid="proj:mod.Foo")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_text_search_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "text_search", query="foo")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_vector_search_timeout(self, timeout_app):
        """vector_search graph call timeout (after successful embedding)."""
        with patch.object(timeout_app.embed, "embed_one", new_callable=AsyncMock, return_value=[0.1] * 768):
            result = await _invoke_tool(timeout_app, "vector_search", query="foo")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_index_status_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "index_status")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_list_projects_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "list_projects")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_analyze_repo_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "analyze_repo", analysis="structure", project="p")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_generate_diagram_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "generate_diagram", type="packages", project="p")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_trace_path_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "trace_path", from_uid="p:a", to_uid="p:b")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_find_dead_code_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "find_dead_code", project="p")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_find_complexity_hotspots_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "find_complexity_hotspots", project="p")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_blast_radius_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "blast_radius", uid="p:a")
        assert result["code"] == "QUERY_TIMEOUT"

    async def test_summarize_module_timeout(self, timeout_app):
        result = await _invoke_tool(timeout_app, "summarize_module", path="pkg", project="p")
        assert result["code"] == "QUERY_TIMEOUT"

    @pytest.mark.parametrize(
        ("tool", "kwargs"),
        [
            ("get_context", {"uid": "p:a"}),
            ("trace_path", {"from_uid": "p:a", "to_uid": "p:b"}),
            ("blast_radius", {"uid": "p:a"}),
            ("cypher_query", {"query": "MATCH (n) RETURN n"}),
        ],
    )
    async def test_a_timeout_resolving_an_overlay_view_is_an_envelope(self, timeout_app, monkeypatch, tool, kwargs):
        """An overlay session's view is read from the graph (plan C26): a timeout there is the
        tool's QUERY_TIMEOUT, not an exception out of the tool."""
        import code_atlas.server.mcp as mcp_mod

        async def served(_app):
            return "p@br"

        monkeypatch.setattr(mcp_mod, "_served_project", served)
        timeout_app.graph.get_project_status = AsyncMock(
            return_value=[
                {"n": {"name": "p", "root_path": "/r/p"}},
                {"n": {"name": "p@br", "mode": "overlay", "base_project": "p", "main_root": "/r/p"}},
            ]
        )
        timeout_app.graph.get_view_inputs = AsyncMock(side_effect=QueryTimeoutError(10.0, "get_view_inputs"))
        result = await _invoke_tool(timeout_app, tool, **kwargs)
        assert result["code"] == "QUERY_TIMEOUT"


# ---------------------------------------------------------------------------
# _compact_node detail modes (no DB needed)
# ---------------------------------------------------------------------------


class TestCompactNodeDetail:
    """Verify _compact_node respects the detail parameter."""

    def _make_record(self) -> dict[str, Any]:
        """Build a fake node record with source and a long docstring."""

        class FakeNode(dict):
            labels: ClassVar[list[str]] = ["Callable"]

            def items(self):
                return super().items()

        node = FakeNode(
            uid="proj:mod.func",
            name="func",
            qualified_name="mod.func",
            kind="function",
            file_path="mod.py",
            line_start=1,
            line_end=10,
            signature="def func(x: int) -> str",
            docstring="A" * 300,
            visibility="public",
            source="def func(x: int) -> str:\n    return str(x)",
        )
        return {"node": node, "score": 1.5}

    def test_summary_truncates_docstring(self):
        record = self._make_record()
        result = _compact_node(record, detail="summary")
        assert result["docstring"].endswith("...")
        assert len(result["docstring"]) < 300
        assert "source" not in result

    def test_full_includes_source_and_full_docstring(self):
        record = self._make_record()
        result = _compact_node(record, detail="full")
        assert result["docstring"] == "A" * 300
        assert result["source"] == "def func(x: int) -> str:\n    return str(x)"

    def test_default_is_summary(self):
        record = self._make_record()
        result = _compact_node(record)
        assert "source" not in result


# ---------------------------------------------------------------------------
# _parse_rel_types / _clamp_depth (trace_path / blast_radius helpers)
# ---------------------------------------------------------------------------


class TestParseRelTypes:
    def test_empty_returns_default(self):
        types, error = _parse_rel_types("", ("CALLS",))
        assert types == ("CALLS",)
        assert error is None

    def test_valid_csv_parsed(self):
        types, error = _parse_rel_types("CALLS, IMPORTS", ("CALLS",))
        assert types == ("CALLS", "IMPORTS")
        assert error is None

    def test_invalid_rel_type_errors(self):
        types, error = _parse_rel_types("NOT_A_REL", ("CALLS",))
        assert types == ("CALLS",)
        assert error is not None
        assert error["code"] == "INVALID_EDGE_TYPES"


class TestClampDepth:
    def test_clamps_above_max(self):
        assert _clamp_depth(999) == 10

    def test_clamps_below_min(self):
        assert _clamp_depth(0) == 1

    def test_passes_through_in_range(self):
        assert _clamp_depth(5) == 5


# ---------------------------------------------------------------------------
# First-index readiness gate (Phase 4) — _ensure_root() wait/timeout, and
# app_lifespan's needs_first_index/first_index_ready computation
# ---------------------------------------------------------------------------


class _FakeSchemaGraph:
    """Stateful graph.get_schema_version()/ensure_schema() double.

    ensure_schema() flips the stored version from *initial_version* to the
    current SCHEMA_VERSION, mirroring GraphClient's real behavior — a
    regression guard for computing needs_first_index from the version
    BEFORE calling ensure_schema() (calling ensure_schema() first would
    always observe a non-None version afterward).
    """

    def __init__(self, initial_version: int | None) -> None:
        self._version = initial_version
        self.ping = AsyncMock(return_value=True)
        self.close = AsyncMock()
        self.get_embedding_config = AsyncMock(return_value=None)
        self.get_project_embedding_model = AsyncMock(return_value=None)

        self.ensure_schema_calls = 0
        self.reconcile_schema = AsyncMock()

    async def get_schema_version(self) -> int | None:
        return self._version

    async def ensure_schema(self) -> None:
        self.ensure_schema_calls += 1
        self._version = SCHEMA_VERSION


class _FakeDaemonManager:
    """DaemonManager stand-in for app_lifespan tests — never runs real catch-up,
    so first_index_ready is left exactly as app_lifespan itself set it."""

    def __init__(self) -> None:
        self.start = AsyncMock(return_value=True)
        self.stop = AsyncMock()


def _stub_backends(monkeypatch, graph):
    """Stub the one scope the lifespan opens, rather than the factory it used to call.

    The lifespan takes its graph and bus from a single `use_backends` context now, so
    patching `create_graph_client` no longer intercepts anything -- it is not imported
    there any more, and monkeypatch fails loudly rather than silently passing, which is
    how these four tests caught the change.
    """
    import contextlib

    from code_atlas.backends import Backends

    @contextlib.asynccontextmanager
    async def fake_scope(_settings, **_kw):
        yield Backends(graph=graph, limiter=AsyncMock(), bus=AsyncMock())

    monkeypatch.setattr("code_atlas.server.mcp.use_backends", fake_scope)


class TestAppLifespanNeedsFirstIndex:
    """needs_first_index/first_index_ready computed in app_lifespan (mcp.py)."""

    async def test_already_provisioned_backend_never_waits(self, settings, monkeypatch):
        from code_atlas.server.mcp import create_mcp_server

        settings.embeddings.enabled = False
        graph = _FakeSchemaGraph(initial_version=SCHEMA_VERSION)
        _stub_backends(monkeypatch, graph)
        monkeypatch.setattr("code_atlas.server.mcp.DaemonManager", _FakeDaemonManager)

        mcp = create_mcp_server(settings, catchup=False)
        lifespan = mcp.settings.lifespan
        assert lifespan is not None
        async with lifespan(mcp) as app_ctx:
            assert app_ctx.needs_first_index is False
            assert app_ctx.first_index_ready.is_set() is True

    async def test_fresh_backend_needs_first_index_and_starts_unready(self, settings, monkeypatch):
        from code_atlas.server.mcp import create_mcp_server

        settings.embeddings.enabled = False
        graph = _FakeSchemaGraph(initial_version=None)
        _stub_backends(monkeypatch, graph)
        monkeypatch.setattr("code_atlas.server.mcp.DaemonManager", _FakeDaemonManager)

        mcp = create_mcp_server(settings, catchup=False)
        lifespan = mcp.settings.lifespan
        assert lifespan is not None
        async with lifespan(mcp) as app_ctx:
            assert app_ctx.needs_first_index is True
            assert app_ctx.first_index_ready.is_set() is False


class TestStartupStaysOffTheHandshake:
    """What the lifespan no longer waits for: litellm's import, the schema reconcile, the daemon."""

    def test_importing_the_server_does_not_import_litellm(self):
        """litellm costs ~4s to import, and the server and CLI paid it before answering anything."""
        code = """
import os, sys
os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
import code_atlas.cli, code_atlas.server.mcp
from code_atlas.search import embeddings
assert "litellm" not in sys.modules, "litellm was imported at module load"
assert embeddings.litellm.aembedding is not None, "tests patch it through this attribute"
assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True", "the cost map fetch blocks the import"
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120)
        assert result.returncode == 0, result.stderr[-2000:]

    async def test_a_current_graph_is_reconciled_after_the_handshake(self, settings, monkeypatch):
        from code_atlas.server.mcp import create_mcp_server

        settings.embeddings.enabled = False
        graph = _FakeSchemaGraph(initial_version=SCHEMA_VERSION)
        hold = asyncio.Event()
        graph.reconcile_schema = AsyncMock(side_effect=hold.wait)
        _stub_backends(monkeypatch, graph)
        monkeypatch.setattr("code_atlas.server.mcp.DaemonManager", _FakeDaemonManager)

        mcp = create_mcp_server(settings, catchup=False)
        assert mcp.settings.lifespan is not None
        async with mcp.settings.lifespan(mcp):
            assert graph.ensure_schema_calls == 0, "a current graph needs no setup before the handshake"
            await asyncio.sleep(0)
            graph.reconcile_schema.assert_awaited_once()
        # Still waiting on `hold` when the server stopped, and shutdown did not hang on it.
        assert not hold.is_set()

    @pytest.mark.parametrize("version", [None, SCHEMA_VERSION - 1])
    async def test_a_fresh_or_older_graph_is_set_up_before_the_handshake(self, settings, monkeypatch, version):
        from code_atlas.server.mcp import create_mcp_server

        settings.embeddings.enabled = False
        graph = _FakeSchemaGraph(initial_version=version)
        _stub_backends(monkeypatch, graph)
        monkeypatch.setattr("code_atlas.server.mcp.DaemonManager", _FakeDaemonManager)

        mcp = create_mcp_server(settings, catchup=False)
        assert mcp.settings.lifespan is not None
        async with mcp.settings.lifespan(mcp):
            assert graph.ensure_schema_calls == 1
            graph.reconcile_schema.assert_not_awaited()

    async def test_the_daemon_starts_only_after_litellm_is_loaded_off_the_loop(self, settings, monkeypatch):
        """The daemon builds an EmbedClient on the loop; a cold import there would stall the handshake."""
        from code_atlas.server.mcp import _spawn_indexing

        order: list[str] = []

        async def preload() -> None:
            await asyncio.sleep(0)
            order.append("preload")

        async def start(*_args: Any, **_kwargs: Any) -> bool:
            order.append("start")
            return True

        monkeypatch.setattr("code_atlas.server.mcp.preload_litellm", preload)
        daemon = MagicMock(standby=False, start=AsyncMock(side_effect=start))
        task = _spawn_indexing(
            daemon,
            settings,
            AsyncMock(),
            AsyncMock(),
            limiter=AsyncMock(),
            catchup=False,
            auto_index=True,
            first_index_ready=asyncio.Event(),
        )
        assert task is not None
        assert await task is True
        assert order == ["preload", "start"]


class TestEmbeddingStateOfALongLivedServer:
    """One HTTP server outlives many sessions: the service and the stored model change under it."""

    @pytest.fixture
    def world(self, settings, monkeypatch):
        """``up`` is the embedding service, ``model`` what the project was embedded under."""
        from types import SimpleNamespace

        world = SimpleNamespace(up=True, model=None, calls=0)

        async def aembedding(**kwargs):
            world.calls += 1
            if not world.up:
                msg = "connection refused"
                raise RuntimeError(msg)
            return SimpleNamespace(data=[{"embedding": [0.1] * 8} for _ in kwargs["input"]])

        async def stored_model(project):
            return world.model if project == derive_project_name(settings.project_root) else None

        monkeypatch.setattr("code_atlas.search.embeddings.litellm.aembedding", aembedding)
        monkeypatch.setattr("code_atlas.server.mcp.DaemonManager", _FakeDaemonManager)
        monkeypatch.setattr("code_atlas.server.mcp.assert_embedding_dimension_matches", AsyncMock())
        graph = _FakeSchemaGraph(initial_version=SCHEMA_VERSION)
        graph.get_project_embedding_model = AsyncMock(side_effect=stored_model)
        graph.vector_search = AsyncMock(return_value=[])  # ty: ignore[unresolved-attribute]
        _stub_backends(monkeypatch, graph)
        return world

    @pytest.fixture
    def serve(self, settings, world):
        from contextlib import asynccontextmanager

        from code_atlas.server.mcp import create_mcp_server

        @asynccontextmanager
        async def serve():
            mcp = create_mcp_server(settings, shared=True)
            assert mcp.settings.lifespan is not None
            async with mcp.settings.lifespan(mcp) as app:
                app.staleness = None
                # The startup probe runs after the handshake; these tests start after it.
                assert app.embed_setup is not None
                await app.embed_setup
                yield app

        return serve

    async def test_vector_search_names_a_service_that_was_down_at_startup(self, world, serve):
        world.up = False
        async with serve() as app:
            down = await _invoke_tool(app, "vector_search", query="x", project="p")
            assert down["code"] == "EMBED_ERROR", "a model mismatch would send the agent to --reset-embeddings"
            world.up = True
            assert (await _invoke_tool(app, "vector_search", query="x", project="p"))["results"] == []

    async def test_hybrid_search_skips_a_service_that_was_down_at_startup_until_it_answers(self, world, serve):
        from code_atlas.server.mcp import _hybrid_embedder

        world.up = False
        async with serve() as app:
            assert await _hybrid_embedder(app) is None
            assert app.embed_probe is None, "the startup attempt counts: no probe until the cooldown is over"

            app.embed_probe_after = 0.0
            assert await _hybrid_embedder(app) is None
            await app.embed_probe
            assert app.embed_down is True

            world.up = True
            app.embed_probe_after = 0.0
            assert await _hybrid_embedder(app) is None, "a search never waits for the probe"
            await app.embed_probe
            assert await _hybrid_embedder(app) is not None

    async def test_a_service_that_dies_later_costs_one_search_not_every_search(self, world, serve):
        from code_atlas.server.mcp import _hybrid_embedder

        async with serve() as app:
            embedder = await _hybrid_embedder(app)
            assert embedder is not None
            await embedder.embed_one("cached")

            world.up = False
            with pytest.raises(EmbeddingError):
                await embedder.embed_one("new")
            assert await _hybrid_embedder(app) is None

            await app.embed_probe
            assert app.embed_down is True, "the probe must not be answered from the query cache"

            world.up = True
            app.embed_probe_after = 0.0
            await _hybrid_embedder(app)
            await app.embed_probe
            assert await _hybrid_embedder(app) is not None

    async def test_the_hybrid_tool_uses_that_embedder(self, world, serve, monkeypatch):
        seen = []

        async def search(*_args, embed, **_kw):
            seen.append(embed)
            return []

        monkeypatch.setattr("code_atlas.server.mcp._hybrid_search", search)
        async with serve() as app:
            await _invoke_tool(app, "hybrid_search", query="x")
            world.up = False
            assert (await _invoke_tool(app, "vector_search", query="new", project="p"))["code"] == "EMBED_ERROR"
            await _invoke_tool(app, "hybrid_search", query="x")
        assert seen[0] is not None
        assert seen[1] is None, "vector_search had just found the service down"

    async def test_one_probe_at_a_time_and_none_after_shutdown(self, serve, monkeypatch):
        from code_atlas.server.mcp import _hybrid_embedder

        started = []

        async def hang(_self):
            started.append(1)
            await asyncio.Event().wait()

        async with serve() as app:
            monkeypatch.setattr(EmbedClient, "health_check", hang)
            app.embed_down = True
            for _ in range(3):
                app.embed_probe_after = 0.0  # a probe can outlast its cooldown
                await _hybrid_embedder(app)
                await asyncio.sleep(0)
            assert started == [1]
        assert app.embed_probe.cancelled()

    async def test_the_handshake_does_not_wait_for_the_embedding_probe(self, settings, world, monkeypatch):
        """The lifespan is what `initialize` waits for; the provider probe runs after it."""
        from code_atlas.server.mcp import create_mcp_server

        release = asyncio.Event()

        async def slow_probe(_self):
            await release.wait()
            return True

        from code_atlas.server.mcp import _hybrid_embedder

        monkeypatch.setattr(EmbedClient, "health_check", slow_probe)
        mcp = create_mcp_server(settings, shared=True)
        assert mcp.settings.lifespan is not None
        # Bounded: a lifespan that waits for the probe would otherwise wait forever here.
        async with asyncio.timeout(10), mcp.settings.lifespan(mcp) as app:
            app.staleness = None
            assert app.embed is None
            assert app.embed_setup is not None
            assert not app.embed_setup.done()

            from code_atlas.indexing.daemon import DaemonManager

            app.daemon = DaemonManager()  # health_check reads its state; never started
            health = await _invoke_tool(app, "health_check")
            embeddings = next(c for c in health["checks"] if c["name"] == "embeddings")
            assert embeddings["status"] == "warn"
            assert "Pending" in embeddings["message"], "a probe still running is not a failure"

            # A search in the first seconds waits for the probe rather than reporting vectors off.
            search = asyncio.create_task(_invoke_tool(app, "vector_search", query="x", project="p"))
            hybrid = asyncio.create_task(_hybrid_embedder(app))
            await asyncio.sleep(0.05)
            assert not search.done()
            assert not hybrid.done()
            release.set()
            assert (await search)["results"] == []
            assert await hybrid is not None
            assert app.embed is not None
            assert app.embed_down is False

    async def test_a_recent_success_is_not_bought_again(self, settings, world, serve):
        """The session-start hook's day-long cache answers for the billed startup probe."""
        from code_atlas.hooks import embeddings_known_ok

        async with serve():
            pass
        assert world.calls == 1
        assert embeddings_known_ok(settings), "a probe that succeeded is recorded for the next start"

        async with serve() as app:
            assert app.embed is not None
            assert app.embed_down is False
        assert world.calls == 1, "a cached success must not be probed again"

    async def test_a_cache_that_cannot_be_written_does_not_cost_the_vectors(self, settings, world, serve, monkeypatch):
        """On Windows the replace fails while the hook or another session reads the file."""

        def locked(_settings):
            raise PermissionError(13, "Access is denied")

        monkeypatch.setattr("code_atlas.server.mcp.remember_embeddings_ok", locked)
        async with serve() as app:
            assert app.embed is not None
            assert app.embed_down is False

    async def test_hybrid_search_waits_only_briefly_for_a_hanging_probe(self, settings, world, monkeypatch):
        """Against a hanging provider the setup runs for minutes; a search answers without vectors."""
        from code_atlas.server.mcp import _hybrid_embedder, create_mcp_server

        async def hang(_self):
            await asyncio.Event().wait()

        monkeypatch.setattr(EmbedClient, "health_check", hang)
        settings.health.check_timeout_s = 0.05
        mcp = create_mcp_server(settings, shared=True)
        assert mcp.settings.lifespan is not None
        async with asyncio.timeout(10), mcp.settings.lifespan(mcp) as app:
            app.staleness = None
            async with asyncio.timeout(1):
                assert await _hybrid_embedder(app) is None
            assert app.embed_setup is not None
            assert not app.embed_setup.done()
            # vector_search has nothing but vectors, so it keeps the longer wait.
            search = asyncio.create_task(_invoke_tool(app, "vector_search", query="x", project="p"))
            await asyncio.sleep(0.2)
            assert not search.done()
            search.cancel()

    async def test_hybrid_search_does_not_wait_for_vectors_a_mismatch_would_drop(self, settings, world, monkeypatch):
        from code_atlas.server.mcp import _hybrid_embedder, create_mcp_server

        async def hang(_self):
            await asyncio.Event().wait()

        monkeypatch.setattr(EmbedClient, "health_check", hang)
        world.model = "another-model"
        settings.health.check_timeout_s = 60.0
        mcp = create_mcp_server(settings, shared=True)
        assert mcp.settings.lifespan is not None
        async with asyncio.timeout(10), mcp.settings.lifespan(mcp) as app:
            app.staleness = None
            async with asyncio.timeout(1):
                assert await _hybrid_embedder(app) is None

    async def test_a_failed_probe_is_never_cached(self, settings, world, serve):
        from code_atlas.hooks import embeddings_known_ok

        world.up = False
        async with serve() as app:
            assert app.embed_down is True
        assert not embeddings_known_ok(settings)

    async def test_a_model_mismatch_lasts_only_as_long_as_it_is_true(self, settings, world, serve):
        """`atlas index --reset-embeddings` runs in another process, and costs money to repeat."""
        from code_atlas.server.mcp import _hybrid_embedder

        world.model = "another-model"
        async with serve() as app:
            refused = await _invoke_tool(app, "vector_search", query="x", project="p")
            assert refused["code"] == "MODEL_MISMATCH"
            assert "another-model" in refused["error"]
            assert "restart the server" in refused["error"], "its own model may be the outdated one"
            assert await _hybrid_embedder(app) is None

            world.model = settings.embeddings.model
            assert (await _invoke_tool(app, "vector_search", query="x", project="p"))["results"] == []
            assert await _hybrid_embedder(app) is not None

            world.model = "another-model"  # and the other way round: never compare two models' vectors
            assert (await _invoke_tool(app, "vector_search", query="y", project="p"))["code"] == "MODEL_MISMATCH"


class TestFindCommunitiesBackendVisibility:
    """find_communities is Memgraph-only — its clustering is pure Python (no MAGE), but
    the module inventory / module-pair CALLS reads it clusters are still raw Cypher with
    no GraphBackend method. Hidden from tools/list entirely on the embedded SQLite
    backend, present on Memgraph."""

    async def test_hidden_on_sqlite_backend(self, settings, tmp_path, monkeypatch):
        from code_atlas.server.mcp import create_mcp_server

        settings.embeddings.enabled = False
        # The test owns this one: _stub_backends yields it without closing it, because
        # the real use_backends() closes only what it opened itself.
        async with SqliteGraphClient(tmp_path / "graph.sqlite3") as graph:
            _stub_backends(monkeypatch, graph)
            monkeypatch.setattr("code_atlas.server.mcp.DaemonManager", _FakeDaemonManager)

            mcp = create_mcp_server(settings, catchup=False)
            lifespan = mcp.settings.lifespan
            assert lifespan is not None
            async with lifespan(mcp):
                tool_names = {t.name for t in await mcp.list_tools()}
                assert "find_communities" not in tool_names
                assert "find_dead_code" in tool_names  # sanity: other shortcut tools stay

    async def test_present_on_memgraph_backend(self, settings, monkeypatch):
        from code_atlas.server.mcp import create_mcp_server

        settings.embeddings.enabled = False
        graph = _FakeSchemaGraph(initial_version=SCHEMA_VERSION)
        _stub_backends(monkeypatch, graph)
        monkeypatch.setattr("code_atlas.server.mcp.DaemonManager", _FakeDaemonManager)

        mcp = create_mcp_server(settings, catchup=False)
        lifespan = mcp.settings.lifespan
        assert lifespan is not None
        async with lifespan(mcp):
            tool_names = {t.name for t in await mcp.list_tools()}
            assert "find_communities" in tool_names


class TestEnsureRootGate:
    """_ensure_root()'s bounded wait/timeout enforcement (mcp.py)."""

    async def test_blocks_then_proceeds_once_ready(self, settings):
        """A tool call against a fresh backend blocks until first_index_ready fires,
        then proceeds normally — mirrors what every gated @mcp.tool call does."""
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        ready = asyncio.Event()
        app = AppContext(
            bus=AsyncMock(),
            graph=graph,
            settings=settings,
            embed=embed,
            needs_first_index=True,
            first_index_ready=ready,
            limiter=unpaced(),
        )
        ctx = _FakeCtx(app)

        async def _unblock_shortly():
            await asyncio.sleep(0.05)
            ready.set()

        asyncio.get_running_loop().create_task(_unblock_shortly())

        result = await asyncio.wait_for(_ensure_root(ctx), timeout=2.0)  # ty: ignore[invalid-argument-type]
        assert result is app

    async def test_never_unblocked_raises_index_not_ready_within_bounded_time(self, settings, monkeypatch):
        """Simulates daemon.start(limiter=unpaced()) returning False (queue unreachable, catch-up
        never runs) — the gate must fail fast with a bounded wait, never hang."""
        monkeypatch.setattr("code_atlas.server.mcp._INDEX_READY_TIMEOUT_S", 0.05)
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(
            bus=AsyncMock(),
            graph=graph,
            settings=settings,
            embed=embed,
            needs_first_index=True,
            first_index_ready=asyncio.Event(),
            limiter=unpaced(),
        )
        ctx = _FakeCtx(app)

        with pytest.raises(IndexNotReadyError):
            await asyncio.wait_for(_ensure_root(ctx), timeout=2.0)  # ty: ignore[invalid-argument-type]

    async def test_require_index_false_bypasses_wait(self, settings):
        """health_check/index_status pass require_index=False — must return
        immediately even though first_index_ready is never set."""
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(
            bus=AsyncMock(),
            graph=graph,
            settings=settings,
            embed=embed,
            needs_first_index=True,
            first_index_ready=asyncio.Event(),
            limiter=unpaced(),
        )
        ctx = _FakeCtx(app)

        result = await asyncio.wait_for(_ensure_root(ctx, require_index=False), timeout=1.0)  # ty: ignore[invalid-argument-type]
        assert result is app


class TestGatedToolsSurfaceIndexRequired:
    """End-to-end (via _invoke_tool): gated tools return INDEX_REQUIRED;
    health_check bypasses the gate entirely."""

    async def test_get_node_surfaces_index_required(self, settings, monkeypatch):
        monkeypatch.setattr("code_atlas.server.mcp._INDEX_READY_TIMEOUT_S", 0.05)
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = AppContext(
            bus=AsyncMock(),
            graph=graph,
            settings=settings,
            embed=embed,
            needs_first_index=True,
            first_index_ready=asyncio.Event(),
            limiter=unpaced(),
        )

        result = await asyncio.wait_for(_invoke_tool(app, "get_node", name="Foo"), timeout=2.0)
        assert result["code"] == "INDEX_REQUIRED"
        graph.execute.assert_not_awaited()

    async def test_health_check_bypasses_gate(self, settings):
        from code_atlas.server.health import CheckResult, CheckStatus, HealthReport

        report = HealthReport(
            checks=[CheckResult(name="memgraph", status=CheckStatus.OK, message="Connected")],
            elapsed_ms=1.0,
        )
        graph = AsyncMock(spec=GraphClient)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        daemon = AsyncMock()
        app = AppContext(
            bus=AsyncMock(),
            graph=graph,
            settings=settings,
            embed=embed,
            daemon=daemon,
            needs_first_index=True,
            first_index_ready=asyncio.Event(),  # never set
            limiter=unpaced(),
        )

        with patch("code_atlas.server.mcp.run_health_checks", new_callable=AsyncMock, return_value=report):
            result = await asyncio.wait_for(_invoke_tool(app, "health_check"), timeout=1.0)

        assert result["ok"] is True


# ---------------------------------------------------------------------------
# summarize_module — ADR-0013 shortcut tool over analyze_repo("module_summary")
# ---------------------------------------------------------------------------


class TestSummarizeModule:
    """summarize_module is a thin wrapper (ADR-0013), so what matters is that it
    delegates with the analysis pre-set and forwards path/limit/test patterns
    exactly like find_dead_code/find_complexity_hotspots do."""

    @pytest.fixture
    def summary_app(self, settings):
        mock_graph = AsyncMock(spec=GraphClient)
        mock_graph.get_module_summary = AsyncMock(
            return_value={
                "modules": [{"qn": "pkg.mod", "name": "mod", "file_path": "pkg/mod.py", "docstring": None}],
                "entities": [],
                "internal_edges": [],
                "fan_in": [],
                "fan_out": [],
                "docs": [],
            }
        )
        return AppContext(
            bus=AsyncMock(),
            graph=mock_graph,
            settings=settings,
            embed=EmbedClient(settings.embeddings, limiter=unpaced()),
            limiter=unpaced(),
        )

    async def test_shortcut_delegates_with_analysis_preset(self, summary_app):
        result = await _invoke_tool(summary_app, "summarize_module", path="pkg", project="proj")

        assert result["analysis"] == "module_summary"
        assert result["path"] == "pkg"
        summary_app.graph.get_module_summary.assert_awaited_once()

    async def test_shortcut_scales_limit_before_hitting_the_backend(self, summary_app):
        await _invoke_tool(summary_app, "summarize_module", path="pkg", project="proj", limit=5)

        assert summary_app.graph.get_module_summary.call_args[0] == ("proj", "pkg", 50, 150)

    async def test_shortcut_clamps_limit_to_max(self, summary_app):
        await _invoke_tool(summary_app, "summarize_module", path="pkg", project="proj", limit=10_000)

        assert summary_app.graph.get_module_summary.call_args[0][2] == 100 * 10

    async def test_exclude_tests_false_disables_boundary_filtering(self, summary_app):
        """exclude_tests=False must reach _resolve_test_patterns the same way the
        other analyze_repo shortcuts wire it."""
        summary_app.graph.get_module_summary = AsyncMock(
            return_value={
                "modules": [{"qn": "pkg.mod", "name": "mod", "file_path": "pkg/mod.py", "docstring": None}],
                "entities": [],
                "internal_edges": [],
                "fan_in": [
                    {
                        "from_qn": "tests.unit.test_mod.test_x",
                        "from_name": "test_x",
                        "from_path": "tests/unit/test_mod.py",
                        "from_label": "Callable",
                        "to_qn": "pkg.mod.f",
                        "rel_type": "CALLS",
                        "props": {},
                    }
                ],
                "fan_out": [],
                "docs": [],
            }
        )

        filtered = await _invoke_tool(summary_app, "summarize_module", path="pkg", project="proj")
        unfiltered = await _invoke_tool(
            summary_app, "summarize_module", path="pkg", project="proj", exclude_tests=False
        )

        assert filtered["fan_in_count"] == 0
        assert unfiltered["fan_in_count"] == 1

    async def test_missing_path_is_a_clean_error_not_a_query(self, summary_app):
        result = await _invoke_tool(summary_app, "summarize_module", path="", project="proj")

        assert result["code"] == "PATH_REQUIRED"
        summary_app.graph.get_module_summary.assert_not_awaited()

    async def test_analyze_repo_exposes_the_same_analysis(self, summary_app):
        result = await _invoke_tool(summary_app, "analyze_repo", analysis="module_summary", project="proj", path="pkg")

        assert result["analysis"] == "module_summary"


# ---------------------------------------------------------------------------
# Backend identity on every tool result (ATL-133)
# ---------------------------------------------------------------------------


class _RecordingSpan:
    """Captures what a tool span was told, without needing the OTel SDK."""

    def __init__(self, name: str, attributes: dict | None = None) -> None:
        self.name = name
        self.attributes = dict(attributes or {})
        self.exceptions: list[BaseException] = []
        self.status: object = None

    def set_attribute(self, key, value) -> None:
        self.attributes[key] = value

    def set_status(self, status, description=None) -> None:
        self.status = status if description is None else (status, description)

    def record_exception(self, exception, **_kwargs) -> None:
        self.exceptions.append(exception)

    def end(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        pass


class _RecordingTracer:
    def __init__(self) -> None:
        self.spans: list[_RecordingSpan] = []

    def start_as_current_span(self, name, **kwargs):
        span = _RecordingSpan(name, kwargs.get("attributes"))
        self.spans.append(span)
        return span


class TestNoIndexMode:
    """Indexing is per-worktree, not per-session.

    When several agent sessions share one checkout, each MCP server starts its own
    watcher over the same files and its own catch-up against the same lease. The extra
    ones contribute nothing but contention -- and one such collision is what left a
    real index idle with 30k embeddings outstanding.
    """

    @staticmethod
    def _args(auto_index: bool):
        from code_atlas.indexing.daemon import DaemonManager
        from code_atlas.settings import AtlasSettings

        return DaemonManager(), AtlasSettings(), asyncio.Event(), auto_index

    async def test_disabled_starts_nothing_and_says_why(self):
        from code_atlas.server.mcp import _spawn_indexing

        daemon, settings, ready, auto_index = self._args(False)
        started: list[object] = []
        daemon.start = lambda *a, **kw: started.append(a)

        # graph is only forwarded to daemon.start, which is stubbed here
        task = _spawn_indexing(
            daemon,
            settings,
            None,  # ty: ignore[invalid-argument-type]
            None,  # ty: ignore[invalid-argument-type]
            limiter=unpaced(),
            catchup=True,
            auto_index=auto_index,
            first_index_ready=ready,
        )

        assert task is None
        assert started == []
        assert "--no-index" in daemon.disabled_reason

    async def test_disabled_still_releases_the_readiness_gate(self):
        """Nothing else will ever set this event. Left clear, every tool call that needs
        an index blocks on it for the full readiness timeout before answering -- a
        query-only server that is slow for no reason."""
        from code_atlas.server.mcp import _spawn_indexing

        daemon, settings, ready, auto_index = self._args(False)
        assert not ready.is_set()

        _spawn_indexing(
            daemon,
            settings,
            None,  # ty: ignore[invalid-argument-type]
            None,  # ty: ignore[invalid-argument-type]
            limiter=unpaced(),
            catchup=True,
            auto_index=auto_index,
            first_index_ready=ready,
        )

        assert ready.is_set()

    async def test_enabled_starts_the_daemon(self):
        from code_atlas.server.mcp import _spawn_indexing

        daemon, settings, ready, auto_index = self._args(True)
        calls: list[dict] = []

        async def fake_start(*_a, **kw):
            calls.append(kw)
            return True

        daemon.start = fake_start

        # graph is only forwarded to daemon.start, which is stubbed here
        task = _spawn_indexing(
            daemon,
            settings,
            None,  # ty: ignore[invalid-argument-type]
            None,  # ty: ignore[invalid-argument-type]
            limiter=unpaced(),
            catchup=True,
            auto_index=auto_index,
            first_index_ready=ready,
        )
        assert task is not None
        await task

        assert calls, "daemon.start was never called"
        assert calls[0]["catchup"] is True
        assert daemon.disabled_reason == ""

    async def test_a_failed_start_logs_its_actual_error(self):
        """The done-callback runs outside any ``except``, so a loguru call that relies on
        ``sys.exc_info()`` logs "NoneType: None" -- 231 such lines hid every real cause."""
        from loguru import logger

        from code_atlas.server.mcp import _spawn_indexing

        daemon, settings, ready, auto_index = self._args(True)

        async def failing_start(*_a, **_kw):
            raise RuntimeError("valkey says OOM")

        daemon.start = failing_start
        records: list[str] = []
        sink = logger.add(records.append, level="ERROR", format="{message}\n{exception}")
        try:
            task = _spawn_indexing(
                daemon,
                settings,
                None,  # ty: ignore[invalid-argument-type]
                None,  # ty: ignore[invalid-argument-type]
                limiter=unpaced(),
                catchup=True,
                auto_index=auto_index,
                first_index_ready=ready,
            )
            assert task is not None
            with contextlib.suppress(RuntimeError):
                await task
            await asyncio.sleep(0)  # done-callbacks run on the next loop iteration
        finally:
            logger.remove(sink)

        logged = "".join(records)
        assert "Daemon startup failed" in logged
        assert "valkey says OOM" in logged
        assert "NoneType: None" not in logged


class TestToolTracing:
    """`_tracer` existed in mcp.py from the day telemetry was added and was never used.

    Every trace the system produced started in the middle of the stack -- graph.execute,
    hybrid_search, embed.embed_one -- with nothing above it naming the tool an agent had
    called. On an agent-facing server that is the one span you cannot do without.
    """

    @staticmethod
    def _server():
        from code_atlas.server.mcp import create_mcp_server
        from code_atlas.settings import AtlasSettings

        return create_mcp_server(AtlasSettings())

    async def test_a_tool_call_opens_a_named_span(self, monkeypatch):
        import code_atlas.server.mcp as mcp_mod

        tracer = _RecordingTracer()
        monkeypatch.setattr(mcp_mod, "_tracer", tracer)
        server = self._server()
        tool = next(t for t in server._tool_manager._tools.values() if t.name == "schema_info")

        await tool.fn()

        assert [sp.name for sp in tracer.spans] == ["mcp.tool.schema_info"]
        assert tracer.spans[0].attributes["mcp.tool"] == "schema_info"
        assert tracer.spans[0].attributes["mcp.status"] == "ok"

    async def test_every_registered_tool_is_traced(self, monkeypatch):
        """Derived from the registry, not a hand-written list -- same reason as the
        backend stamp: a 24th tool must not ship silently untraced."""
        import code_atlas.server.mcp as mcp_mod

        tracer = _RecordingTracer()
        monkeypatch.setattr(mcp_mod, "_tracer", tracer)
        server = self._server()
        server._tool_manager._tools.clear()

        @server.tool(description="probe")
        async def probe() -> dict:
            return {"ok": True}

        tool = next(iter(server._tool_manager._tools.values()))
        await tool.fn()
        assert tracer.spans[0].name == "mcp.tool.probe"

    async def test_an_error_payload_marks_the_span_failed(self, monkeypatch):
        """Most tools here report failure by *returning* {"error": ...}. Without this
        the span looks clean and the failure is invisible to every error filter."""
        import code_atlas.server.mcp as mcp_mod

        tracer = _RecordingTracer()
        monkeypatch.setattr(mcp_mod, "_tracer", tracer)
        server = self._server()
        server._tool_manager._tools.clear()

        @server.tool(description="probe")
        async def probe() -> dict:
            return {"error": "boom", "code": "QUERY_ERROR"}

        tool = next(iter(server._tool_manager._tools.values()))
        await tool.fn()

        span = tracer.spans[0]
        assert span.attributes["mcp.status"] == "error"
        assert span.attributes["mcp.code"] == "QUERY_ERROR"
        assert span.status is not None, "an error payload must set span status"

    async def test_a_raised_exception_is_recorded_and_re_raised(self, monkeypatch):
        import code_atlas.server.mcp as mcp_mod

        tracer = _RecordingTracer()
        monkeypatch.setattr(mcp_mod, "_tracer", tracer)
        server = self._server()
        server._tool_manager._tools.clear()

        @server.tool(description="probe")
        async def probe() -> dict:
            raise RuntimeError("kaboom")

        tool = next(iter(server._tool_manager._tools.values()))
        # A ToolError, whose text the SDK passes on; the span still records the original.
        with pytest.raises(ToolError, match="kaboom"):
            await tool.fn()

        span = tracer.spans[0]
        assert [type(e) for e in span.exceptions] == [RuntimeError]
        assert span.attributes["mcp.status"] == "exception"

    async def test_a_tool_call_records_its_metrics(self, monkeypatch):
        import code_atlas.server.mcp as mcp_mod
        import code_atlas.telemetry as tel

        calls: list[tuple] = []
        latencies: list[tuple] = []
        monkeypatch.setattr(
            tel._metrics, "tool_calls", type("C", (), {"add": lambda _s, n, a=None: calls.append((n, a))})()
        )
        monkeypatch.setattr(
            tel._metrics, "tool_latency", type("H", (), {"record": lambda _s, n, a=None: latencies.append((n, a))})()
        )
        monkeypatch.setattr(mcp_mod, "_tracer", _RecordingTracer())

        server = self._server()
        tool = next(t for t in server._tool_manager._tools.values() if t.name == "schema_info")
        await tool.fn()

        assert calls == [(1, {"tool": "schema_info", "status": "ok"})]
        assert latencies[0][1] == {"tool": "schema_info"}
        assert latencies[0][0] >= 0

    async def test_tracing_and_stamping_compose_without_eating_the_schema(self):
        """Two wrappers now sit between MCPServer and each tool. MCPServer builds schemas by
        inspecting the function, so a wrapper that dropped __wrapped__ would publish
        every tool as taking no arguments -- silently, and only visible to a client."""
        server = self._server()
        tools = {t.name: t for t in await server.list_tools()}
        params = set((tools["get_node"].input_schema or {}).get("properties", {}))
        assert {"name", "label", "limit", "offset", "detail"} <= params


class TestBackendStamp:
    """`backend.graph` defaults to "auto" and falls back to SQLite whenever Memgraph
    is unreachable, which on a machine without Docker is the ordinary outcome. Before
    ATL-133 only index_status said so, and an agent reading find_dead_code or
    blast_radius could not tell which engine answered it.
    """

    @staticmethod
    def _server():
        from code_atlas.server.mcp import create_mcp_server
        from code_atlas.settings import AtlasSettings

        return create_mcp_server(AtlasSettings())

    async def test_every_registered_tool_is_stamped(self):
        """Derived from the registry, never a hand-written list.

        A hand-written list is how the 24th tool ships unstamped: nothing fails, the
        payload is simply silent about a degraded backend, which is the exact failure
        mode this story exists to remove.
        """
        server = self._server()
        tools = await server.list_tools()
        assert len(tools) >= 23

        unwrapped = [t.name for t in server._tool_manager._tools.values() if not hasattr(t.fn, "__wrapped__")]
        assert unwrapped == [], f"tools registered without the backend stamp: {unwrapped}"

    async def test_every_tool_advertises_read_only(self):
        """Clients use the hint to decide whether a call needs confirmation. A tool that
        writes should fail here and be exempted by name."""
        tools = await self._server().list_tools()
        unmarked = [t.name for t in tools if t.annotations is None or t.annotations.read_only_hint is not True]
        assert unmarked == []

    async def test_the_stamp_is_transparent_to_the_schema(self):
        """The wrapper must not eat the parameters — MCPServer builds each tool's schema
        by inspecting the function, and a bare *args/**kwargs wrapper would publish
        every tool as taking nothing."""
        server = self._server()
        tools = {t.name: t for t in await server.list_tools()}
        params = set((tools["get_node"].input_schema or {}).get("properties", {}))
        assert {"name", "label", "limit"} <= params

    async def test_a_healthy_backend_says_nothing(self, monkeypatch):
        """Silence means the supported configuration. Adding a field to every healthy
        result would cost tokens on every call to say nothing."""
        import code_atlas.server.mcp as mcp_mod

        monkeypatch.setattr(mcp_mod, "_BACKEND_NOTE", {})
        server = self._server()
        tool = next(t for t in server._tool_manager._tools.values() if t.name == "schema_info")

        result = await tool.fn()

        assert "backend" not in result
        assert "backend_warning" not in result

    async def test_a_degraded_backend_names_itself(self, monkeypatch):
        import code_atlas.server.mcp as mcp_mod

        note = {"backend": "sqlite-embedded", "backend_warning": "Answered by the embedded backend."}
        monkeypatch.setattr(mcp_mod, "_BACKEND_NOTE", note)
        server = self._server()
        tool = next(t for t in server._tool_manager._tools.values() if t.name == "schema_info")

        result = await tool.fn()

        assert result["backend"] == "sqlite-embedded"
        assert result["backend_warning"] == note["backend_warning"]

    async def test_a_tool_that_already_named_the_backend_is_not_overwritten(self, monkeypatch):
        """index_status carries the backend in its own payload shape. The stamp must
        defer to it rather than double-writing a possibly different string."""
        import code_atlas.server.mcp as mcp_mod

        monkeypatch.setattr(mcp_mod, "_BACKEND_NOTE", {"backend": "sqlite-embedded"})
        server = self._server()
        server._tool_manager._tools.clear()

        @server.tool(description="probe")
        async def probe() -> dict:
            return {"backend": "already-said-it", "ok": True}

        tool = next(iter(server._tool_manager._tools.values()))
        assert (await tool.fn())["backend"] == "already-said-it"

    def test_the_warning_text_has_one_source(self):
        """One string, one source. Two tools disagreeing about what "degraded" means is
        worse than neither saying it, and a copied literal is how they drift apart."""
        import inspect

        import code_atlas.server.mcp as mcp_mod

        source = inspect.getsource(mcp_mod)
        assert source.count("Answered by the embedded SQLite fallback") == 1

    def test_a_non_sqlite_backend_produces_no_note_at_all(self):
        import code_atlas.server.mcp as mcp_mod

        assert mcp_mod._backend_note(object()) == {}


# ---------------------------------------------------------------------------
# Following the session into a worktree (no DB needed)
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def repo_with_worktree(tmp_path: Path) -> tuple[Path, Path]:
    """A repository with one linked worktree where Claude Code puts them."""
    main = tmp_path / "repo"
    main.mkdir()
    _git(main, "init", "-q")
    _git(main, "commit", "-q", "--allow-empty", "-m", "init")
    _git(main, "worktree", "add", "-q", ".claude/worktrees/lane", "-b", "lane")
    return main.resolve(), (main / ".claude" / "worktrees" / "lane").resolve()


class TestFollowSessionCwd:
    """`atlas mcp` re-roots onto the checkout the session works in, as its hooks record it."""

    @pytest.fixture
    def harness(self, repo_with_worktree, monkeypatch):
        from contextlib import asynccontextmanager
        from types import SimpleNamespace

        from code_atlas import hooks
        from code_atlas.server import mcp as mcp_module

        main, worktree = repo_with_worktree
        monkeypatch.setenv("CLAUDE_PID", "4242")
        opened: list[SimpleNamespace] = []
        spawned: list[tuple[Path, object]] = []
        ping = AsyncMock(return_value=True)

        @asynccontextmanager
        async def fake_use_queue(settings, *, limiter, project_name):
            bus = SimpleNamespace(project=project_name, closed=False, ping=ping)
            opened.append(bus)
            yield bus, limiter
            bus.closed = True

        def fake_spawn(daemon, settings, graph, bus, **_kw):
            spawned.append((settings.project_root, bus))

        monkeypatch.setattr(mcp_module, "use_queue", fake_use_queue)
        monkeypatch.setattr(mcp_module, "_spawn_indexing", fake_spawn)

        launch = AtlasSettings(project_root=main)
        launch.embeddings.enabled = False
        launch_bus = AsyncMock()
        app = AppContext(
            bus=launch_bus,
            graph=AsyncMock(),
            settings=launch,
            embed=None,
            limiter=unpaced(),
            launch_settings=launch,
            launch_bus=launch_bus,
            bound_project="repo",
            launch_project="repo",
        )

        def move(cwd: Path) -> None:
            hooks.record_session_cwd({"session_id": "s1", "new_cwd": str(cwd)}, "cwd-changed")

        return SimpleNamespace(
            app=app,
            main=main,
            worktree=worktree,
            opened=opened,
            spawned=spawned,
            move=move,
            launch_bus=launch_bus,
            ping=ping,
        )

    async def test_a_worktree_gets_its_own_bus_and_indexer(self, harness):
        """The bus is bound to one project, and streams, consumer groups and the indexer
        lease are all keyed by it. Keeping the launch bus across a switch indexed the
        worktree through the main checkout's streams under the main checkout's lease."""
        from code_atlas.server.mcp import _follow_session_cwd

        harness.move(harness.worktree / "src")

        assert await _follow_session_cwd(harness.app) is True

        assert harness.app.settings.project_root == harness.worktree
        assert [b.project for b in harness.opened] == ["lane@lane"]
        assert harness.app.bus is harness.opened[0]
        assert harness.spawned == [(harness.worktree, harness.opened[0])], "indexes the worktree, on its bus"

    async def test_back_in_the_main_checkout_restores_the_launch_bus(self, harness):
        from code_atlas.server.mcp import _follow_session_cwd

        harness.move(harness.worktree)
        await _follow_session_cwd(harness.app)
        harness.move(harness.main / "src" / "deep")  # a cd inside the checkout stays on its root
        await _follow_session_cwd(harness.app)

        assert harness.app.settings is harness.app.launch_settings
        assert harness.app.bus is harness.launch_bus
        assert harness.opened[0].closed, "the worktree's queue scope is closed when the session leaves it"
        assert harness.spawned[-1] == (harness.main, harness.launch_bus)

    async def test_another_repository_is_not_followed(self, harness, tmp_path):
        from code_atlas.server.mcp import _follow_session_cwd

        other = tmp_path / "elsewhere"
        other.mkdir()
        _git(other, "init", "-q")
        harness.move(other)

        assert await _follow_session_cwd(harness.app) is True
        assert harness.app.settings.project_root == harness.main
        assert harness.opened == []

    async def test_no_record_leaves_mcp_roots_in_charge(self, harness, monkeypatch):
        from code_atlas.server.mcp import _follow_session_cwd

        monkeypatch.delenv("CLAUDE_PID")
        assert await _follow_session_cwd(harness.app) is False

    async def test_a_worktree_not_indexed_yet_is_answered_from_the_main_checkout(self, harness):
        from code_atlas.server.mcp import _follow_session_cwd, _served_project

        harness.move(harness.worktree)
        await _follow_session_cwd(harness.app)

        indexed = {"repo": "a" * 40}
        harness.app.graph.get_project_git_hash = AsyncMock(side_effect=indexed.get)
        assert await _served_project(harness.app) == "repo"
        indexed["lane@lane"] = "a" * 40
        assert await _served_project(harness.app) == "lane@lane"

    async def test_a_launch_project_that_was_deleted_is_not_answered_from(self, harness):
        """Started in a worktree, the launch name goes with the branch switch: the new indexer
        deletes it first, and every search was empty until the new index had finished."""
        from code_atlas.server.mcp import _follow_session_cwd, _served_project

        harness.move(harness.worktree)
        await _follow_session_cwd(harness.app)
        harness.app.graph.get_project_git_hash = AsyncMock(return_value=None)
        assert await _served_project(harness.app) == "lane@lane"

    async def test_queries_stay_on_the_indexed_project_until_the_server_moves(self, harness):
        """After a `git switch` the root has a new name that nothing is indexed under yet."""
        from code_atlas.server.mcp import _follow_session_cwd, _served_project

        harness.move(harness.worktree)
        await _follow_session_cwd(harness.app)
        _git(harness.worktree, "switch", "-q", "-c", "other")

        harness.app.graph.get_project_git_hash = AsyncMock(return_value="a" * 40)
        assert await _served_project(harness.app) == "lane@lane"

    async def test_a_branch_switch_inside_the_worktree_is_a_new_project(self, harness):
        """A worktree is named `<dir>@<branch>`, so `git switch` renames its project under an
        unchanged root. Comparing roots alone kept indexing under the old branch's name."""
        from code_atlas.server.mcp import _follow_session_cwd

        harness.move(harness.worktree)
        await _follow_session_cwd(harness.app)
        _git(harness.worktree, "switch", "-q", "-c", "other")

        await _follow_session_cwd(harness.app)  # same cwd record: the poll alone notices

        assert [b.project for b in harness.opened] == ["lane@lane", "lane@other"]
        assert harness.app.bus is harness.opened[1]
        assert harness.opened[0].closed
        assert harness.app.bound_project == "lane@other"

    async def test_a_rebase_that_stops_keeps_the_branchs_project(self, harness):
        """HEAD is detached until it is done. Renaming the project for that long deleted its index
        and bought every vector again, once on the way out and once on the way back."""
        from code_atlas.server.mcp import _follow_session_cwd

        tree = harness.worktree
        _git(tree, "switch", "-q", "-c", "topic")  # not the directory's name, which a detached HEAD falls back to
        harness.move(tree)
        await _follow_session_cwd(harness.app)
        for branch, text in (("topic", "ours"), ("upstream", "theirs")):
            if branch != "topic":
                _git(tree, "switch", "-q", "-c", branch, "topic~1")
            (tree / "f.txt").write_text(text)
            _git(tree, "add", "f.txt")
            _git(tree, "commit", "-q", "-m", text)
        _git(tree, "switch", "-q", "topic")

        with pytest.raises(subprocess.CalledProcessError):
            _git(tree, "rebase", "-q", "upstream")
        assert "ref:" not in (harness.main / ".git" / "worktrees" / "lane" / "HEAD").read_text()
        await _follow_session_cwd(harness.app)
        _git(tree, "rebase", "--abort")
        await _follow_session_cwd(harness.app)

        assert [b.project for b in harness.opened] == ["lane@topic"]

    @pytest.mark.parametrize("shared", [True, False])
    async def test_a_branch_switch_is_followed_without_a_session(self, harness, monkeypatch, shared):
        """A shared server, or any client but Claude Code. Staying on the old name emptied every
        search once the next cleanup deleted that project (``gc_worktree_projects``)."""
        from code_atlas.server.mcp import _follow_session_cwd, _served_project

        harness.move(harness.worktree)
        await _follow_session_cwd(harness.app)
        if shared:
            harness.app.shared = True
            harness.move(harness.main)  # one client's session, which the others must not feel
        else:
            monkeypatch.delenv("CLAUDE_PID")
        harness.app.embed_down = True
        _git(harness.worktree, "switch", "-q", "-c", "other")

        for _ in range(2):
            await _follow_session_cwd(harness.app)

        assert [b.project for b in harness.opened] == ["lane@lane", "lane@other"], "moved exactly once"
        assert harness.spawned[-1] == (harness.worktree, harness.opened[1])
        assert harness.app.embed_down is False, "the new settings may name another service"
        harness.app.graph.get_project_git_hash = AsyncMock(return_value="a" * 40)
        assert await _served_project(harness.app) == "lane@other"

    async def test_a_move_that_fails_leaves_the_server_working_where_it_was(self, harness, monkeypatch):
        from code_atlas.server.mcp import _follow_session_cwd

        app = harness.app
        app.daemon.stop = AsyncMock()
        harness.ping.side_effect = ConnectionError("queue is down")
        harness.move(harness.worktree)
        with pytest.raises(ConnectionError):
            await _follow_session_cwd(app)
        await _follow_session_cwd(app)

        assert len(harness.opened) == 1, "not retried on every poll"
        assert harness.opened[0].closed
        app.daemon.stop.assert_not_awaited()
        assert (app.settings, app.bus, app.bound_project) == (app.launch_settings, harness.launch_bus, "repo")

        harness.ping.side_effect = None
        app.retry_move_after = 0.0
        await _follow_session_cwd(app)
        assert app.bound_project == "lane@lane"

    async def test_a_shutdown_during_a_move_is_not_swallowed(self, harness):
        """The poller kept polling, and the shutdown waited for it forever."""
        from code_atlas.server.mcp import _follow_session_cwd

        unwinding, unwound = asyncio.Event(), asyncio.Event()

        async def catch_up():
            try:
                await asyncio.Event().wait()
            finally:
                unwinding.set()
                await unwound.wait()

        indexing = harness.app.indexing_task = asyncio.create_task(catch_up())
        await asyncio.sleep(0)
        harness.move(harness.worktree)
        poll = asyncio.create_task(_follow_session_cwd(harness.app))
        await unwinding.wait()
        poll.cancel()
        unwound.set()
        await asyncio.wait({poll, indexing})

        assert poll.cancelled()
        assert harness.spawned == []
        assert harness.opened[0].closed
