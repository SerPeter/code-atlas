"""Integration tests for GraphClient and schema application.

Requires a running Memgraph instance (docker compose up -d memgraph).
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from neo4j.exceptions import ClientError, TransientError

from code_atlas.graph.client import (
    _HASHED_ENTITY_LABELS,
    EmbedChunkWrite,
    EmbeddingsPresentError,
    QueryTimeoutError,
)
from code_atlas.graph.protocol import View
from code_atlas.indexing.orchestrator import _check_model_lock
from code_atlas.parsing.ast import ParsedEntity, ParsedRelationship, parse_file
from code_atlas.schema import (
    _ENTITY_LABELS,
    ECOSYSTEM_PYPI,
    GLOBAL_PROJECT,
    IMPORT_ECOSYSTEM,
    SCHEMA_VERSION,
    NodeLabel,
    RelType,
    Visibility,
    generate_clear_file_hashes_ddl,
    generate_vector_index_ddl,
)
from code_atlas.server.analysis import _analyze_communities
from code_atlas.settings import derive_project_name

if TYPE_CHECKING:
    from pathlib import Path

    from typer.testing import Result

    from code_atlas.graph.client import GraphClient
    from code_atlas.settings import AtlasSettings


pytestmark = [pytest.mark.integration]


# ---------------------------------------------------------------------------
# Connectivity
# ---------------------------------------------------------------------------


async def test_ping(graph_client: GraphClient):
    assert await graph_client.ping() is True


async def test_memgraph_memory_check_reads_a_real_server(graph_client: GraphClient, settings: AtlasSettings):
    """The health check's input, read from a real server: SHOW STORAGE INFO reports sizes as
    strings ('2.00GiB'), and the test container runs with `--memory-limit=2048` (tests/conftest.py)."""
    from code_atlas.server.health import check_memgraph_memory

    tracked, limit, vector_index = await graph_client.memory_usage()
    assert limit is not None
    assert tracked is not None
    assert 0 < tracked < limit
    assert vector_index is not None

    result = await check_memgraph_memory(graph_client, settings.memgraph)
    assert result is not None
    assert result.name == "memgraph_memory"
    assert "of memory limit" in result.message
    if limit == 2048 * 2**20:
        assert "of 2048 MiB" in result.message


# ---------------------------------------------------------------------------
# Schema lifecycle
# ---------------------------------------------------------------------------


async def test_ensure_schema_fresh_db(graph_client: GraphClient):
    """On a clean database, ensure_schema creates the version node and DDL."""
    await graph_client.ensure_schema()

    version = await graph_client.get_schema_version()
    assert version == SCHEMA_VERSION


async def test_ensure_schema_idempotent(graph_client: GraphClient):
    """Calling ensure_schema twice succeeds without error."""
    await graph_client.ensure_schema()
    await graph_client.ensure_schema()

    version = await graph_client.get_schema_version()
    assert version == SCHEMA_VERSION


async def test_ensure_schema_recreates_a_vector_index_lost_at_the_current_version(graph_client: GraphClient):
    """A current version node does not prove the indices still exist.

    Observed in the field: a graph with 5481 embedded Callables and zero vector
    indices. ensure_schema kept taking the "already current" branch, so nothing
    recreated them, and hybrid_search silently returned BM25-only results while
    health_check still reported the embedding provider healthy.
    """

    async def vector_labels() -> set[str]:
        rows = await graph_client.execute("SHOW INDEX INFO")
        # 3.12 reports vector-index labels as ":Callable", earlier versions as "Callable".
        return {str(r["label"]).removeprefix(":") for r in rows if "vector" in str(r.get("index type", "")).lower()}

    await graph_client.ensure_schema()
    assert "Callable" in await vector_labels()

    await graph_client.execute_write("DROP VECTOR INDEX vec_callable;")
    assert "Callable" not in await vector_labels()

    # Version is unchanged, so this takes the "already current" branch.
    await graph_client.ensure_schema()

    assert "Callable" in await vector_labels()
    assert await graph_client.get_schema_version() == SCHEMA_VERSION


async def test_ensure_schema_rejects_downgrade(graph_client: GraphClient):
    """A newer DB version should raise RuntimeError."""
    await graph_client.ensure_schema()

    # Manually bump the stored version higher than code version
    await graph_client.execute_write(
        f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = $v",
        {"v": SCHEMA_VERSION + 100},
    )

    with pytest.raises(RuntimeError, match="newer than code"):
        await graph_client.ensure_schema()


async def test_set_schema_version_no_duplicate_nodes(graph_client: GraphClient):
    """Migrating from an older version updates the existing SchemaVersion node in place."""
    await graph_client.ensure_schema()

    # Simulate an old database: force the stored version below current
    await graph_client.execute_write(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = 1")

    await graph_client.ensure_schema()  # migrates 1 → SCHEMA_VERSION

    records = await graph_client.execute(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) RETURN count(sv) AS cnt")
    assert records[0]["cnt"] == 1
    assert await graph_client.get_schema_version() == SCHEMA_VERSION


async def test_get_schema_version_returns_max_across_duplicates(graph_client: GraphClient):
    """Defensive: duplicate SchemaVersion nodes (pre-fix damage) resolve to the max version."""
    await graph_client.execute_write(f"CREATE (:{NodeLabel.SCHEMA_VERSION} {{version: 1}})")
    await graph_client.execute_write(f"CREATE (:{NodeLabel.SCHEMA_VERSION} {{version: $v}})", {"v": SCHEMA_VERSION})

    assert await graph_client.get_schema_version() == SCHEMA_VERSION


async def test_duplicate_schema_versions_collapsed_preserving_embedding_config(graph_client: GraphClient):
    """Migration collapses duplicate SchemaVersion nodes into one, keeping the embedding config."""
    # Pre-fix damage: stale duplicate carries the embedding config, newer node has none
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.SCHEMA_VERSION} {{version: 1, embedding_model: 'old-model', embedding_dimension: 768}})"
    )
    await graph_client.execute_write(f"CREATE (:{NodeLabel.SCHEMA_VERSION} {{version: 2}})")

    await graph_client.ensure_schema()  # migrates to SCHEMA_VERSION, collapsing duplicates

    records = await graph_client.execute(
        f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) "
        "RETURN sv.version AS v, sv.embedding_model AS m, sv.embedding_dimension AS d"
    )
    assert len(records) == 1
    assert records[0]["v"] == SCHEMA_VERSION
    assert (records[0]["m"], records[0]["d"]) == ("old-model", 768)
    assert await graph_client.get_embedding_config() == ("old-model", 768)


async def test_get_embedding_config_reads_canonical_node_across_duplicates(graph_client: GraphClient):
    """With duplicates still present, the config comes from the highest-version node, not an arbitrary one."""
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.SCHEMA_VERSION} {{version: 1, embedding_model: 'stale', embedding_dimension: 384}})"
    )
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.SCHEMA_VERSION} {{version: $v, embedding_model: 'current', embedding_dimension: 1024}})",
        {"v": SCHEMA_VERSION},
    )

    assert await graph_client.get_embedding_config() == ("current", 1024)


# ---------------------------------------------------------------------------
# Vector-index drop guard (embeddings disabled)
# ---------------------------------------------------------------------------


async def _vector_labels(client: GraphClient) -> set[str]:
    rows = await client.execute("SHOW INDEX INFO")
    return {str(r["label"]).removeprefix(":") for r in rows if "vector" in str(r.get("index type", "")).lower()}


async def _stage_embedded_graph_at_previous_version(client: GraphClient, settings) -> None:
    """Leave the graph one schema version behind, holding exactly one embedded node."""
    await client.ensure_schema()
    await client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'p:guard', project_name: 'p', "
        "name: 'guard', qualified_name: 'guard', embed_hash: 'h', embedding: $vec})",
        {"vec": [0.1] * client._dimension},
    )
    await client.execute_write(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = $v", {"v": SCHEMA_VERSION - 1})


def _lightweight_client(settings):
    """A second client on the same endpoints, with embeddings disabled."""
    from code_atlas.graph import client as graph_client_module

    no_embed = settings.model_copy(update={"embeddings": settings.embeddings.model_copy(update={"enabled": False})})
    return graph_client_module.GraphClient(no_embed)


async def test_migration_refuses_to_drop_vector_indices_of_an_embedded_graph(graph_client: GraphClient, settings):
    """A run with embeddings disabled must not silently disable semantic search.

    ``_migrate_indices`` drops every vector index unconditionally and recreates them
    only when embeddings are enabled, so this exact sequence took the production graph's
    semantic search down and left ``_reconcile_search_indices`` agreeing nothing was
    wrong. The vectors survive the drop, which is why refusing is cheap.
    """
    await _stage_embedded_graph_at_previous_version(graph_client, settings)
    assert "Callable" in await _vector_labels(graph_client)

    async with _lightweight_client(settings) as lightweight:
        with pytest.raises(EmbeddingsPresentError) as excinfo:
            await lightweight.ensure_schema()

    assert excinfo.value.embedded == 1
    assert "--force-drop-embeddings" in str(excinfo.value)
    # Refused means refused: neither the indices nor the version moved.
    assert "Callable" in await _vector_labels(graph_client)
    assert await graph_client.get_schema_version() == SCHEMA_VERSION - 1


async def test_force_drop_embeddings_waives_the_refusal(graph_client: GraphClient, settings):
    """The override exists for a graph whose vectors are known to be disposable."""
    await _stage_embedded_graph_at_previous_version(graph_client, settings)

    async with _lightweight_client(settings) as lightweight:
        await lightweight.ensure_schema(force_drop_embeddings=True)

    assert "Callable" not in await _vector_labels(graph_client)
    assert await graph_client.get_schema_version() == SCHEMA_VERSION


async def test_migration_with_embeddings_disabled_proceeds_on_an_unembedded_graph(graph_client: GraphClient, settings):
    """Nothing to lose, nothing to refuse — lightweight mode stays usable."""
    await graph_client.ensure_schema()
    await graph_client.execute_write(
        f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = $v", {"v": SCHEMA_VERSION - 1}
    )

    async with _lightweight_client(settings) as lightweight:
        await lightweight.ensure_schema()

    assert await graph_client.get_schema_version() == SCHEMA_VERSION


async def _embed_nodes(client: GraphClient, dimension: int, *, count: int = 3, uid: str = "test:c") -> None:
    await client.execute_write(
        "UNWIND range(1, $n) AS i CREATE (:Callable:Entity {uid: $uid + toString(i), project_name: 'test', "
        "name: 'f', qualified_name: 'c', file_path: 'a.py', kind: 'function', content_hash: 'h', "
        "embedding: $v, embed_hash: 'h', embed_model: 'm'})",
        {"n": count, "uid": uid, "v": [0.1] * dimension},
    )


async def _vector_dimensions(client: GraphClient) -> set[int]:
    return {r["dimension"] for r in await client.get_vector_index_info()}


async def test_vector_indices_change_dimension_right_after_a_delete(
    graph_client: GraphClient, monkeypatch: pytest.MonkeyPatch
):
    """Switching model just after a project was deleted, by `atlas project rm` for one.

    Memgraph keeps deleted nodes until its garbage collector runs, and CREATE VECTOR INDEX
    still checks their vectors. The first attempt must get past that: the retry outlasts the
    collector only sometimes.
    """
    await graph_client.ensure_schema()
    size = graph_client._dimension * 2
    await _embed_nodes(graph_client, graph_client._dimension)
    await graph_client.delete_project_data("test")

    async def _no_retry(_delay: float) -> None:
        pytest.fail("the first attempt was refused")

    with monkeypatch.context() as patched:
        patched.setattr("code_atlas.graph.client.asyncio.sleep", _no_retry)
        await graph_client.rebuild_vector_indices(size)

    assert await _vector_dimensions(graph_client) == {size}


async def test_a_rebuild_leaves_old_vectors_to_be_embedded_again(graph_client: GraphClient):
    """Another project's daemon can write an old-size vector between the clear and the rebuild.

    CREATE VECTOR INDEX destroys a vector it refuses and leaves an empty list behind, which
    counts as embedded, so the node would be missing from semantic search for good.
    """
    await graph_client.ensure_schema()
    old = graph_client._dimension
    await _embed_nodes(graph_client, old)

    await graph_client.rebuild_vector_indices(old * 2)

    assert await _vector_dimensions(graph_client) == {old * 2}
    assert len(await graph_client.find_unembedded_entities("test")) == 3


@pytest.mark.parametrize("count", [3, 50])
async def test_vectors_written_during_the_rebuild_are_embedded_again(
    graph_client: GraphClient, monkeypatch: pytest.MonkeyPatch, count: int
):
    """The same write, landing after the old vectors were discarded and before the CREATE.

    Each refused CREATE destroys one vector, and that node then fails any statement touching
    it. Discarding only one per attempt ran out of attempts on an ordinary embedding batch.
    """
    await graph_client.ensure_schema()
    old = graph_client._dimension
    discard, late = graph_client._discard_unindexable_vectors, [True]

    async def _discard_then_write(write, label: str, dimension: int) -> None:
        await discard(write, label, dimension)
        if late and label == NodeLabel.CALLABLE:
            late.pop()
            await _embed_nodes(graph_client, old, count=count)

    monkeypatch.setattr(graph_client, "_discard_unindexable_vectors", _discard_then_write)
    await graph_client.rebuild_vector_indices(old * 2)

    assert await _vector_dimensions(graph_client) == {old * 2}
    assert len(await graph_client.find_unembedded_entities("test")) == count


async def test_a_switch_finishes_while_another_daemon_keeps_embedding(graph_client: GraphClient, settings):
    """CREATE waits for exclusive access, and a writer that never pauses fills that wait with old-size
    vectors. Retrying cannot win that, so the writer has to be refused."""
    await graph_client.ensure_schema()
    old = graph_client._dimension
    await graph_client.set_embedding_config("m", old)
    await _embed_nodes(graph_client, old, count=200)
    batch = [(f"test:c{i}", [0.1] * old, "h") for i in range(1, 33)]

    async def _keep_embedding() -> None:
        async with type(graph_client)(settings) as daemon:
            while True:
                await daemon.write_embeddings_and_hashes(batch, labels=["Callable"] * len(batch), model="m")
                await asyncio.sleep(0.01)

    daemon = asyncio.create_task(_keep_embedding())
    await asyncio.sleep(0.2)
    await graph_client.rebuild_vector_indices(old * 2)
    with pytest.raises(RuntimeError, match=f"{old * 2}-dimension"):
        await asyncio.wait_for(daemon, timeout=10)

    assert await _vector_dimensions(graph_client) == {old * 2}
    assert len(await graph_client.find_unembedded_entities("test")) == 200


async def test_a_rebuild_that_was_cut_short_is_repaired_at_the_recorded_size(graph_client: GraphClient):
    """A process that died after a refused CREATE, which on Memgraph before 3.14 leaves a node
    no statement can read.

    Up to 3.12 the refused CREATE destroyed one vector, and the repair had to strip it so the
    node is embedded again. Since 3.14 a refused CREATE leaves every vector as it was (#4995),
    so nothing is destroyed. Either way, every node must end up readable, holding a vector of
    the recorded size or queued to be embedded again.
    """
    await graph_client.ensure_schema()
    right = graph_client._dimension
    await graph_client.set_embedding_config("m", right)
    await graph_client._drop_all_vector_indices()
    await _embed_nodes(graph_client, right)
    create = next(s for s in generate_vector_index_ddl(right * 2) if ":Callable(" in s)
    with pytest.raises(ClientError, match="dimensions"):
        await graph_client.execute_write(create)

    await graph_client.ensure_schema()
    assert await _vector_dimensions(graph_client) == {right}
    unembedded = {uid for uid, *_ in await graph_client.find_unembedded_entities("test")}
    assert len(unembedded) <= 1, "at most the destroyed one"
    rows = await graph_client.execute(
        "MATCH (n:Callable {project_name: 'test'}) RETURN n.uid AS uid, size(n.embedding) AS size"
    )
    kept = {"test:c1", "test:c2", "test:c3"} - unembedded
    assert {r["uid"]: r["size"] for r in rows if r["uid"] not in unembedded} == dict.fromkeys(kept, right)


@pytest.mark.parametrize("migrating", [False, True])
async def test_indices_come_back_at_the_recorded_size_not_the_configured_one(
    graph_client: GraphClient, migrating: bool
):
    """A process with no size configured assumes a default, and used to rebuild the indices at it."""
    await graph_client.ensure_schema()
    right = graph_client._dimension
    await graph_client.set_embedding_config("m", right)
    await _embed_nodes(graph_client, right)
    await graph_client._drop_all_vector_indices()
    if migrating:
        await graph_client.execute_write(
            f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = $v", {"v": SCHEMA_VERSION - 1}
        )

    graph_client._dimension = right * 2
    await graph_client.ensure_schema()

    assert await _vector_dimensions(graph_client) == {right}
    rows = await graph_client.execute("MATCH (n:Callable) RETURN DISTINCT size(n.embedding) AS s")
    assert rows == [{"s": right}]


async def test_a_graph_that_records_no_size_keeps_vectors_of_another_one(graph_client: GraphClient):
    await graph_client.ensure_schema()
    right = graph_client._dimension
    await _embed_nodes(graph_client, right)
    await graph_client._drop_all_vector_indices()

    graph_client._dimension = right * 2
    with pytest.raises(RuntimeError, match="no vector was changed"):
        await graph_client.ensure_schema()
    rows = await graph_client.execute("MATCH (n:Callable) RETURN DISTINCT size(n.embedding) AS s")
    assert rows == [{"s": right}]


async def test_an_index_of_another_size_is_rebuilt_at_startup(graph_client: GraphClient):
    """It refuses every vector the graph should hold, and looked present to the check for missing ones."""
    await graph_client.ensure_schema()
    right = graph_client._dimension
    await graph_client.set_embedding_config("m", right)
    await graph_client.execute_write("DROP VECTOR INDEX vec_callable;")
    await graph_client.execute_write(next(s for s in generate_vector_index_ddl(right * 2) if ":Callable(" in s))
    assert await _vector_dimensions(graph_client) == {right, right * 2}

    await graph_client.ensure_schema()
    assert await _vector_dimensions(graph_client) == {right}


async def test_a_process_of_the_old_size_starting_during_a_switch_does_not_undo_it(graph_client: GraphClient, settings):
    """It found the indices missing and put them back at the old size. The switch took those for its
    own and reported success, and every new vector was refused from then on."""
    await graph_client.ensure_schema()
    old = graph_client._dimension
    await graph_client.set_embedding_config("m", old)
    await _embed_nodes(graph_client, old, count=500)

    async def _keep_starting() -> None:
        while True:
            async with type(graph_client)(settings) as other:
                with contextlib.suppress(ClientError, TransientError):
                    await other.ensure_schema()

    starting = asyncio.create_task(_keep_starting())
    await asyncio.sleep(0.2)
    await graph_client.rebuild_vector_indices(old * 2)
    starting.cancel()
    await asyncio.wait({starting})

    await graph_client.ensure_schema()
    assert await _vector_dimensions(graph_client) == {old * 2}


async def test_a_switch_that_dies_halfway_does_not_keep_the_old_models_name(
    graph_client: GraphClient, monkeypatch: pytest.MonkeyPatch
):
    await graph_client.ensure_schema()
    old = graph_client._dimension
    await graph_client.set_embedding_config("old-model", old)

    async def _die(**_kw) -> None:
        msg = "killed"
        raise RuntimeError(msg)

    with monkeypatch.context() as patched:
        patched.setattr(graph_client, "_create_vector_indices", _die)
        with pytest.raises(RuntimeError, match="killed"):
            await _check_model_lock(graph_client, "new-model", old * 2, project="test", reindex=True)

    await graph_client.ensure_schema()
    await _check_model_lock(graph_client, "new-model", old * 2, project="test", reindex=True)
    assert await graph_client.get_embedding_config() == ("new-model", old * 2)
    assert await _vector_dimensions(graph_client) == {old * 2}


async def test_a_process_that_stalled_through_a_switch_does_not_strip_the_new_vectors(
    graph_client: GraphClient, settings
):
    await graph_client.ensure_schema()
    old = graph_client._dimension
    await graph_client.set_embedding_config("m", old)
    await graph_client.rebuild_vector_indices(old * 2)
    await _embed_nodes(graph_client, old * 2)

    async with type(graph_client)(settings) as stalled:
        await stalled._discard_unindexable_vectors(stalled.execute_write, "Callable", old)

    rows = await graph_client.execute("MATCH (n:Callable) RETURN DISTINCT size(n.embedding) AS s")
    assert rows == [{"s": old * 2}]


async def test_a_busy_graph_does_not_hold_up_startup(graph_client: GraphClient):
    """MCP servers await ensure_schema before answering. Waiting minutes here reads as a dead server."""
    await graph_client.ensure_schema()
    await graph_client.execute_write("DROP VECTOR INDEX vec_callable;")
    async with graph_client._driver.session() as session:
        tx = await session.begin_transaction()
        await (await tx.run("MATCH (n) RETURN n LIMIT 1")).consume()
        with pytest.raises(TransientError):
            await asyncio.wait_for(graph_client.ensure_schema(), timeout=60)
        await tx.rollback()


async def test_migration_v3_opens_enumeration_without_touching_the_file_hashes(graph_client: GraphClient):
    """Migrating from v2 clears Project.git_hash — and deliberately leaves file_hash alone.

    Inverted from the assertion it replaces. Until ATL-152 this migration also ran
    ``generate_clear_file_hashes_ddl``, which is the same admission twelve migrations
    wrote out one at a time. The re-parse now comes from the gate's own key instead:
    ``schema.EXTRACTION_EPOCH`` is folded into every ``file_hash``, so a stored value
    computed under an older epoch cannot match and the file is re-read anyway.

    What is NOT subsumed is enumeration. In delta mode only the files git reports as
    changed are ever published, so gate 2 is never asked about the rest — which is why
    ``git_hash`` must still be cleared here, and why this test asserts one and refuses
    the other rather than dropping the pair.
    """
    await graph_client.ensure_schema()

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.MODULE}:{NodeLabel.ENTITY} {{"
        "  uid: 'mig3:mod', project_name: 'mig3', name: 'mod',"
        "  qualified_name: 'mod', file_path: 'mod.py', kind: 'module',"
        "  content_hash: 'ch', file_hash: 'stale'"
        "})"
    )
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.PROJECT}:{NodeLabel.ENTITY} "
        f"{{uid: 'mig3', project_name: 'mig3', name: 'mig3', git_hash: 'oldcommit'}})"
    )
    # Force the stored version back to 2 (pre-v3 database)
    await graph_client.execute_write(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = 2")

    await graph_client.ensure_schema()

    mod = await graph_client.execute("MATCH (n {uid: 'mig3:mod'}) RETURN n.file_hash AS fh")
    assert mod[0]["fh"] == "stale", "a migration must no longer blank 845 hashes to force a re-parse"
    proj = await graph_client.execute("MATCH (p {uid: 'mig3'}) RETURN p.git_hash AS gh")
    assert proj[0]["gh"] is None
    assert await graph_client.get_schema_version() == SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Dimension-mismatch guard (ATL-150)
# ---------------------------------------------------------------------------
#
# Driven through the real ``atlas index`` because what ATL-150 fixes is an *order*,
# and the order belongs to the caller that knows the run's intent -- ``ensure_schema``
# is reached from four paths and stays deliberately dimension-blind. Asserting the
# guard anywhere below the CLI would only assert the order the test itself chose.
# The subject is still this file's, and sits next to the drop guard above: which
# vector indices survive a schema-applying run, and under what conditions it refuses.

_ATL150_MODEL = "atl150/embed"
"""Absent from litellm's registry on purpose: an unknown model resolves to no input
cap, so nothing chunks and no tokenizer is fetched (ADR-0040). The provider call
itself is stubbed."""


async def _vector_index_dimensions(client: GraphClient) -> dict[str, int]:
    """``{index_name: dimension}`` — what a drop-and-recreate at the wrong dimension
    silently changes, and therefore what "untouched" has to mean."""
    return {row["index_name"]: row["dimension"] for row in await client.get_vector_index_info()}


def _index_env(settings: AtlasSettings, *, dimension: int) -> dict[str, str]:
    """Pin every setting ``atlas index`` would otherwise resolve for itself.

    ``_run_index`` builds its own ``AtlasSettings`` from the target path rather than
    taking a fixture's, so whatever ``ATLAS_*`` the developer's shell exports reaches it.
    ``_export_atlas_env`` already overwrites the Memgraph and Valkey halves of that
    (7687/6379 → the test containers); they are repeated here so the safety does not
    depend on which fixture ran first. Nothing overwrites the ``[embeddings]`` half, and
    that one is not merely untidy: unpinned it can resolve to a real paid provider and a
    dimension of its own, which is both a billed call and the wrong number for the thing
    under test.
    """
    return {
        "ATLAS_BACKEND__GRAPH__MEMGRAPH__HOST": settings.memgraph.host,
        "ATLAS_BACKEND__GRAPH__MEMGRAPH__PORT": str(settings.memgraph.port),
        "ATLAS_BACKEND__GRAPH__MEMGRAPH__USERNAME": "",
        "ATLAS_BACKEND__GRAPH__MEMGRAPH__PASSWORD": "",
        "ATLAS_BACKEND__QUEUE__VALKEY__HOST": settings.redis.host,
        "ATLAS_BACKEND__QUEUE__VALKEY__PORT": str(settings.redis.port),
        "ATLAS_BACKEND__QUEUE__VALKEY__DB": "0",
        "ATLAS_BACKEND__QUEUE__VALKEY__PASSWORD": "",
        "ATLAS_BACKEND__QUEUE__VALKEY__STREAM_PREFIX": settings.redis.stream_prefix,
        "ATLAS_MONOREPO__AUTO_DETECT": "false",
        "ATLAS_EMBEDDINGS__ENABLED": "true",
        "ATLAS_EMBEDDINGS__PROVIDER": "tei",
        "ATLAS_EMBEDDINGS__MODEL": _ATL150_MODEL,
        "ATLAS_EMBEDDINGS__DIMENSION": str(dimension),
    }


async def _atlas_index(root: Path, env: dict[str, str], *args: str) -> Result:
    """Invoke the real ``atlas index`` and return click's result.

    In a worker thread because the command owns an ``asyncio.run`` of its own, which
    cannot be re-entered from inside pytest-asyncio's loop. ``--json`` is always on: it
    is the one output mode whose loguru sink is bound to ``sys.stderr`` at call time,
    so it is the one whose error message CliRunner can capture at all (the default
    sink is a Rich console built at import, pointing at the real stderr).

    The ``code_atlas.cli`` import is local rather than module-level so a run that
    deselects these tests never pays for it.
    """
    from typer.testing import CliRunner

    from code_atlas.cli import app

    return await asyncio.to_thread(
        CliRunner().invoke,
        app,
        ["--json", "index", str(root), "--no-git-check", *args],
        env=env,
    )


@pytest.fixture
def _stub_embed_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer the provider locally, at whatever dimension the run is configured for.

    Every index probes the service for the dimension it really emits (ATL-111) and then
    embeds for real. Neither is what ATL-150 is about, and an unreachable TEI turns a
    DDL-ordering test into four tenacity backoffs per run.
    """
    from code_atlas.search.embeddings import EmbedClient

    async def _embed_batch(self: EmbedClient, texts: list[str]) -> list[list[float]]:
        return [[0.1] * (self._settings.dimension or 768) for _ in texts]

    monkeypatch.setattr(EmbedClient, "embed_batch", _embed_batch)


@pytest.fixture
def clear_vs_schema_order(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the order in which a run clears vectors and applies the schema.

    Needed because on the *opted-in* path the two orders are indistinguishable by
    their end state: Memgraph 3.12 accepts a ``CREATE VECTOR INDEX`` at the new
    dimension over nodes still holding old-space vectors instead of failing, and the
    model lock rebuilds the indices afterwards either way. ADR-0042 fixes the order
    regardless, because a create that *does* fail on dimensions registers the index
    name anyway and poisons the label. Without this the test would pass against the
    bug it exists to pin.
    """
    from code_atlas.graph.client import GraphClient

    order: list[str] = []

    def _record(name: str) -> None:
        original = getattr(GraphClient, name)

        async def _recorded(self, *args, _name=name, _original=original, **kwargs):
            order.append(_name)
            return await _original(self, *args, **kwargs)

        monkeypatch.setattr(GraphClient, name, _recorded)

    _record("clear_embeddings")
    _record("ensure_schema")
    return order


async def test_dimension_mismatch_aborts_before_any_vector_index_is_touched(
    graph_client: GraphClient, settings: AtlasSettings, tmp_path: Path
):
    """The recorded incident, in miniature.

    ``_migrate_indices`` drops every vector index unconditionally and recreates them at
    the *configured* dimension, while the pipeline's only dimension comparison lived
    ~1400 lines later in ``_check_model_lock``. So a 768-configured run against the
    1536 production graph dropped the right indices, rebuilt them wrong and *then*
    printed an accurate error — 59,864 vectors orphaned by a message that arrived too
    late to matter. Staged one schema version behind, because the migration branch is
    the one that issues that DDL; on a current graph nothing would be dropped and the
    test would pass without the fix.

    Deliberately not given the embed stub: a run that aborts here never reaches the
    provider, and needing one would mean it did.
    """
    await graph_client.ensure_schema()
    await graph_client.set_embedding_config(_ATL150_MODEL, graph_client._dimension)
    await graph_client.execute_write(
        f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = $v", {"v": SCHEMA_VERSION - 1}
    )
    before = await _vector_index_dimensions(graph_client)
    assert before, "no vector indices exist, so 'untouched' would prove nothing"

    result = await _atlas_index(tmp_path, _index_env(settings, dimension=graph_client._dimension + 256))

    assert result.exit_code == 1, result.output
    assert await _vector_index_dimensions(graph_client) == before
    # Zero DDL, not merely the right dimension afterwards: a migration that ran and
    # happened to land on the same numbers would still have moved this.
    assert await graph_client.get_schema_version() == SCHEMA_VERSION - 1
    assert await graph_client.get_embedding_config() == (_ATL150_MODEL, graph_client._dimension)
    assert "--reset-embeddings" in result.stderr, result.stderr


@pytest.mark.usefixtures("_stub_embed_provider")
async def test_a_matching_dimension_still_applies_the_schema_and_indexes(
    graph_client: GraphClient, settings: AtlasSettings, tmp_path: Path
):
    """The guard is about mismatch, not about rebuilding (ATL-150's third constraint).

    A migration that legitimately rebuilds the indices on a graph whose dimension
    agrees must still run, and the run behind it must still index and embed — a guard
    that refused this would cost more than the bug it fixes.
    """
    await graph_client.ensure_schema()
    await graph_client.set_embedding_config(_ATL150_MODEL, graph_client._dimension)
    await graph_client.execute_write(
        f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = $v", {"v": SCHEMA_VERSION - 1}
    )
    (tmp_path / "mod.py").write_text("def handler():\n    return 1\n", encoding="utf-8")

    result = await _atlas_index(tmp_path, _index_env(settings, dimension=graph_client._dimension))

    assert result.exit_code == 0, result.output
    assert set((await _vector_index_dimensions(graph_client)).values()) == {graph_client._dimension}
    assert await graph_client.get_schema_version() == SCHEMA_VERSION
    embedded = await graph_client.execute(
        "MATCH (n {project_name: $p}) WHERE n.embedding IS NOT NULL RETURN count(n) AS c",
        {"p": derive_project_name(tmp_path)},
    )
    assert embedded[0]["c"] > 0, "nothing was indexed or embedded — the happy path is not exercised"


@pytest.mark.usefixtures("_stub_embed_provider")
async def test_a_graph_with_no_stored_dimension_is_not_blocked(
    graph_client: GraphClient, settings: AtlasSettings, tmp_path: Path
):
    """The guard compares against a *stored* dimension, and a first index has none.

    Whatever such a run configures is definitionally the right answer for an empty
    store: there is nothing to disagree with, and nothing to protect.
    """
    assert await graph_client.get_embedding_config() is None

    result = await _atlas_index(tmp_path, _index_env(settings, dimension=1024))

    assert result.exit_code == 0, result.output
    assert set((await _vector_index_dimensions(graph_client)).values()) == {1024}
    assert await graph_client.get_embedding_config() == (_ATL150_MODEL, 1024)


@pytest.mark.usefixtures("_stub_embed_provider")
async def test_reset_embeddings_leaves_no_vector_at_the_old_dimension(
    graph_client: GraphClient, settings: AtlasSettings, tmp_path: Path, clear_vs_schema_order: list[str]
):
    """ATL-150's second scenario — and the reason the order has to be fixed at all.

    ``--reset-embeddings`` exists to change the model or the dimension, so it drives
    into this landmine on every intended use: a ``CREATE VECTOR INDEX`` at the new
    dimension issued while the old-space vectors are still on the nodes, and a create
    that fails on dimensions registers the index name anyway and poisons the label.

    The seeded vectors belong to a project this run never names, which is the point: a
    dimension is global because the vector indices are, so its clear has to be global
    too. (Doing that for a *model* change instead is ATL-135.)
    """
    await graph_client.ensure_schema()
    await graph_client.set_embedding_config(_ATL150_MODEL, graph_client._dimension)
    old_vector = [0.1] * graph_client._dimension
    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'testatl150other:fn', "
        "project_name: 'testatl150other', name: 'fn', qualified_name: 'fn', embed_hash: 'h', "
        "embedding: $vec})",
        {"vec": old_vector},
    )
    await graph_client.write_embed_chunks(
        [EmbedChunkWrite("testatl150other:fn#chunk2", "testatl150other:fn", "testatl150other", 2, old_vector, "h2")],
        model=_ATL150_MODEL,
    )
    await graph_client.execute_write(
        f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = $v", {"v": SCHEMA_VERSION - 1}
    )

    clear_vs_schema_order.clear()  # drop this test's own setup calls

    result = await _atlas_index(tmp_path, _index_env(settings, dimension=1024), "--reset-embeddings", "--yes")

    assert result.exit_code == 0, result.output
    # ADR-0042 decision 3: clear, then rebuild. The trailing clear is the model lock's
    # own, finding nothing left to do — which is what "reuse the lock's scoping" means.
    assert clear_vs_schema_order == ["clear_embeddings", "ensure_schema", "clear_embeddings"]
    assert set((await _vector_index_dimensions(graph_client)).values()) == {1024}
    lengths = [
        r["len"]
        for r in await graph_client.execute(
            "MATCH (n) WHERE n.embedding IS NOT NULL RETURN DISTINCT size(n.embedding) AS len"
        )
    ]
    assert graph_client._dimension not in lengths, "a vector survived at the old dimension"
    seeded = await graph_client.execute(
        "MATCH (n {uid: 'testatl150other:fn'}) RETURN n.embedding IS NULL AS cleared, n.embed_hash AS hash"
    )
    assert (seeded[0]["cleared"], seeded[0]["hash"]) == (True, None)
    chunks = await graph_client.execute(f"MATCH (c:{NodeLabel.EMBED_CHUNK}) RETURN count(c) AS c")
    assert chunks[0]["c"] == 0
    assert await graph_client.get_embedding_config() == (_ATL150_MODEL, 1024)


# ---------------------------------------------------------------------------
# Node creation
# ---------------------------------------------------------------------------


async def test_create_code_nodes(graph_client: GraphClient):
    """Create TypeDef, Callable, and Value nodes with all expected properties."""
    await graph_client.ensure_schema()

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.TYPE_DEF}:{NodeLabel.ENTITY} {{"
        "  uid: $uid, project_name: $project, name: $name,"
        "  qualified_name: $qn, kind: $kind, file_path: $fp,"
        "  line_start: 10, line_end: 50, visibility: 'public',"
        "  tags: ['abstract', 'generic'], content_hash: 'abc123'"
        "})",
        {
            "uid": "proj:mod.MyClass",
            "project": "proj",
            "name": "MyClass",
            "qn": "mod.MyClass",
            "kind": "class",
            "fp": "src/mod.py",
        },
    )

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: $uid, project_name: $project, name: $name,"
        "  qualified_name: $qn, kind: $kind, file_path: $fp,"
        "  line_start: 15, line_end: 30, visibility: 'public',"
        "  tags: ['async'], content_hash: 'def456'"
        "})",
        {
            "uid": "proj:mod.MyClass.do_work",
            "project": "proj",
            "name": "do_work",
            "qn": "mod.MyClass.do_work",
            "kind": "method",
            "fp": "src/mod.py",
        },
    )

    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.VALUE}:{NodeLabel.ENTITY} {{"
        "  uid: $uid, project_name: $project, name: $name,"
        "  qualified_name: $qn, kind: $kind, file_path: $fp,"
        "  line_start: 1, line_end: 1, content_hash: 'ghi789'"
        "})",
        {
            "uid": "proj:mod.MAX_SIZE",
            "project": "proj",
            "name": "MAX_SIZE",
            "qn": "mod.MAX_SIZE",
            "kind": "constant",
            "fp": "src/mod.py",
        },
    )

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.TYPE_DEF} {{project_name: 'proj'}}) RETURN n.name AS name"
    )
    assert len(records) == 1
    assert records[0]["name"] == "MyClass"


async def test_create_relationships(graph_client: GraphClient):
    """Create a Project->Package->Module->TypeDef->Callable chain."""
    await graph_client.ensure_schema()

    # Create nodes individually with parameters, then link them
    nodes = [
        (
            NodeLabel.PROJECT,
            {
                "uid": "proj:proj",
                "project_name": "proj",
                "name": "proj",
                "qualified_name": "proj",
                "file_path": ".",
                "kind": "project",
                "content_hash": "p1",
            },
        ),
        (
            NodeLabel.PACKAGE,
            {
                "uid": "proj:proj.api",
                "project_name": "proj",
                "name": "api",
                "qualified_name": "proj.api",
                "file_path": "src/api",
                "kind": "package",
                "content_hash": "p2",
            },
        ),
        (
            NodeLabel.MODULE,
            {
                "uid": "proj:proj.api.auth",
                "project_name": "proj",
                "name": "auth",
                "qualified_name": "proj.api.auth",
                "file_path": "src/api/auth.py",
                "kind": "module",
                "content_hash": "p3",
            },
        ),
        (
            NodeLabel.TYPE_DEF,
            {
                "uid": "proj:proj.api.auth.UserService",
                "project_name": "proj",
                "name": "UserService",
                "qualified_name": "proj.api.auth.UserService",
                "file_path": "src/api/auth.py",
                "kind": "class",
                "content_hash": "p4",
            },
        ),
        (
            NodeLabel.CALLABLE,
            {
                "uid": "proj:proj.api.auth.UserService.validate",
                "project_name": "proj",
                "name": "validate",
                "qualified_name": "proj.api.auth.UserService.validate",
                "file_path": "src/api/auth.py",
                "kind": "method",
                "content_hash": "p5",
            },
        ),
    ]

    for label, props in nodes:
        await graph_client.execute_write(f"CREATE (n:{label} $props)", {"props": props})

    # Create relationships
    rels = [
        ("proj:proj", RelType.CONTAINS, "proj:proj.api"),
        ("proj:proj.api", RelType.CONTAINS, "proj:proj.api.auth"),
        ("proj:proj.api.auth", RelType.DEFINES, "proj:proj.api.auth.UserService"),
        ("proj:proj.api.auth.UserService", RelType.DEFINES, "proj:proj.api.auth.UserService.validate"),
    ]
    for from_uid, rel_type, to_uid in rels:
        await graph_client.execute_write(
            f"MATCH (a {{uid: $from_uid}}), (b {{uid: $to_uid}}) CREATE (a)-[:{rel_type}]->(b)",
            {"from_uid": from_uid, "to_uid": to_uid},
        )

    records = await graph_client.execute(
        f"MATCH (p:{NodeLabel.PROJECT} {{project_name: 'proj'}})"
        f"-[:{RelType.CONTAINS}*1..2]->"
        f"(m:{NodeLabel.MODULE})"
        " RETURN m.name AS name"
    )
    assert len(records) == 1
    assert records[0]["name"] == "auth"


async def test_project_isolation(graph_client: GraphClient):
    """Two projects with same entity names should be independent."""
    await graph_client.ensure_schema()

    for project in ("alpha", "beta"):
        await graph_client.execute_write(
            f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "  uid: $uid, project_name: $project, name: 'main',"
            "  qualified_name: $qn, kind: 'function', file_path: 'main.py',"
            "  content_hash: $hash"
            "})",
            {
                "uid": f"{project}:main",
                "project": project,
                "qn": "main",
                "hash": f"h_{project}",
            },
        )

    alpha = await graph_client.execute(f"MATCH (n:{NodeLabel.CALLABLE} {{project_name: 'alpha'}}) RETURN n.uid AS uid")
    beta = await graph_client.execute(f"MATCH (n:{NodeLabel.CALLABLE} {{project_name: 'beta'}}) RETURN n.uid AS uid")
    assert len(alpha) == 1
    assert len(beta) == 1
    assert alpha[0]["uid"] != beta[0]["uid"]


async def test_uniqueness_constraint_enforced(graph_client: GraphClient):
    """Duplicate uid on the same label should be rejected."""
    await graph_client.ensure_schema()

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.MODULE}:{NodeLabel.ENTITY} {{"
        "  uid: 'dup:test', project_name: 'dup', name: 'test',"
        "  qualified_name: 'test', file_path: 'test.py', kind: 'module',"
        "  content_hash: 'h1'"
        "})"
    )

    with pytest.raises(Exception, match="uid"):
        await graph_client.execute_write(
            f"CREATE (:{NodeLabel.MODULE}:{NodeLabel.ENTITY} {{"
            "  uid: 'dup:test', project_name: 'dup', name: 'test2',"
            "  qualified_name: 'test2', file_path: 'test2.py', kind: 'module',"
            "  content_hash: 'h2'"
            "})"
        )


async def test_tags_query(graph_client: GraphClient):
    """Nodes with tags can be queried with WHERE ... IN n.tags."""
    await graph_client.ensure_schema()

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: 'tag:proj.async_func', project_name: 'tag', name: 'async_func',"
        "  qualified_name: 'proj.async_func', kind: 'function', file_path: 'f.py',"
        "  tags: ['async', 'generator'], content_hash: 'th1'"
        "})"
    )
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: 'tag:proj.sync_func', project_name: 'tag', name: 'sync_func',"
        "  qualified_name: 'proj.sync_func', kind: 'function', file_path: 'f.py',"
        "  tags: [], content_hash: 'th2'"
        "})"
    )

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.CALLABLE} {{project_name: 'tag'}}) WHERE 'async' IN n.tags RETURN n.name AS name"
    )
    assert len(records) == 1
    assert records[0]["name"] == "async_func"


# ---------------------------------------------------------------------------
# Vector indices
# ---------------------------------------------------------------------------


async def test_vector_index_created(graph_client: GraphClient):
    """After ensure_schema, vector indices should be visible."""
    await graph_client.ensure_schema()

    info = await graph_client.get_vector_index_info()
    index_names = {r.get("index_name", r.get("name", "")) for r in info}
    # At minimum, the Callable index should exist
    assert "vec_callable" in index_names


async def test_write_and_search_embeddings(graph_client: GraphClient):
    """Write embedding vectors to nodes, then search via the vector index."""
    await graph_client.ensure_schema()

    # Create a Callable node
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: 'vec:proj.my_func', project_name: 'vec', name: 'my_func',"
        "  qualified_name: 'proj.my_func', kind: 'function', file_path: 'f.py',"
        "  content_hash: 'v1'"
        "})"
    )

    # Write embedding (dimension must match vector index)
    dim = graph_client._dimension
    vector = [1.0] + [0.0] * (dim - 1)
    await graph_client.write_embeddings([("vec:proj.my_func", vector)])

    # Through the public API, not raw Cypher. The raw form reads `node.uid` straight off
    # whatever the index returns, and Memgraph 3.12 keeps handing back deleted nodes — so
    # this test aborted with "Trying to get a property from a deleted object" whenever a
    # churn-heavy suite ran before it, testing the one path no caller uses.
    records = await graph_client.vector_search(vector, label="Callable", limit=5, view=View())
    assert len(records) >= 1
    assert records[0]["node"]["uid"] == "vec:proj.my_func"
    assert records[0]["similarity"] > 0.9


async def test_vector_search_survives_an_index_full_of_deleted_nodes(graph_client: GraphClient):
    """A polluted index must not silently return fewer results than it holds.

    Memgraph 3.12 leaves entries for deleted nodes in the vector index and still ranks
    them, so they consume the fetch budget and the liveness guard then drops them. The
    result is a short answer with nothing to say it was short — worse than an error,
    because semantic search just quietly stops finding things after a re-index.
    """
    await graph_client.ensure_schema()
    dim = graph_client._dimension
    vector = [1.0] + [0.0] * (dim - 1)
    # The tombstones match the query EXACTLY and the live rows only partially, so the
    # dead entries outrank them deterministically. Giving both the same vector leaves the
    # order among ties to the index, and a live row can land in the first page by luck —
    # which is how the first version of this test passed with the escalation disabled.
    live_vector = [0.6, 0.8] + [0.0] * (dim - 2)

    # Bury the live rows under enough tombstones to swamp any single page.
    for i in range(40):
        uid = f"dead:n{i}"
        await graph_client.execute_write(
            f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: $uid, project_name: 'dead', name: $n, "
            "qualified_name: $n, kind: 'function', file_path: 'f.py', content_hash: 'h'})",
            {"uid": uid, "n": f"n{i}"},
        )
        await graph_client.write_embeddings([(uid, vector)])
    await graph_client.execute_write("MATCH (n {project_name: 'dead'}) DETACH DELETE n")

    for i in range(2):
        uid = f"live:n{i}"
        await graph_client.execute_write(
            f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: $uid, project_name: 'live', name: $n, "
            "qualified_name: $n, kind: 'function', file_path: 'f.py', content_hash: 'h'})",
            {"uid": uid, "n": f"n{i}"},
        )
        await graph_client.write_embeddings([(uid, live_vector)])

    records = await graph_client.vector_search(
        vector, label="Callable", limit=2, project="live", view=View.base(["live"])
    )
    assert len(records) == 2, f"live rows crowded out by tombstones: got {[r['node']['uid'] for r in records]}"


async def test_vector_search_scope_filter(graph_client: GraphClient):
    """Two projects with embeddings — verify scope isolation via post-filter."""
    await graph_client.ensure_schema()

    dim = graph_client._dimension
    vector_a = [1.0] + [0.0] * (dim - 1)
    vector_b = [0.0, 1.0] + [0.0] * (dim - 2)

    for project, vec, name in [("alpha", vector_a, "func_a"), ("beta", vector_b, "func_b")]:
        uid = f"{project}:{name}"
        await graph_client.execute_write(
            f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "  uid: $uid, project_name: $project, name: $name,"
            "  qualified_name: $qn, kind: 'function', file_path: 'f.py',"
            "  content_hash: $hash"
            "})",
            {
                "uid": uid,
                "project": project,
                "name": name,
                "qn": name,
                "hash": f"h_{project}",
            },
        )
        await graph_client.write_embeddings([(uid, vec)])

    # Through the public API: it owns the scope filter, and the raw procedure returns
    # entries for nodes deleted by earlier tests which crowd the live rows out of a
    # fixed page. Assert on uids rather than a bare count so a foreign row cannot pass.
    records = await graph_client.vector_search(vector_a, label="Callable", limit=10, view=View())
    uids = {r["node"]["uid"] for r in records}
    assert {"alpha:func_a", "beta:func_b"} <= uids

    scoped = await graph_client.vector_search(
        vector_a, label="Callable", limit=10, project="alpha", view=View.base(["alpha"])
    )
    assert [r["node"]["uid"] for r in scoped] == ["alpha:func_a"]


async def test_vector_search_threshold(graph_client: GraphClient):
    """Threshold filter discards low-similarity results."""
    await graph_client.ensure_schema()

    dim = graph_client._dimension
    vector_a = [1.0] + [0.0] * (dim - 1)
    vector_b = [0.0, 1.0] + [0.0] * (dim - 2)

    for name, vec in [("near", vector_a), ("far", vector_b)]:
        uid = f"thresh:{name}"
        await graph_client.execute_write(
            f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "  uid: $uid, project_name: 'thresh', name: $name,"
            "  qualified_name: $qn, kind: 'function', file_path: 'f.py',"
            "  content_hash: $hash"
            "})",
            {"uid": uid, "name": name, "qn": name, "hash": f"h_{name}"},
        )
        await graph_client.write_embeddings([(uid, vec)])

    # Through the public API, which owns the threshold filter.
    records = await graph_client.vector_search(
        vector_a, label="Callable", limit=10, project="thresh", view=View.base(["thresh"])
    )
    assert {r["node"]["uid"] for r in records} == {"thresh:near", "thresh:far"}

    high_sim = await graph_client.vector_search(
        vector_a, label="Callable", limit=10, project="thresh", threshold=0.9, view=View.base(["thresh"])
    )
    assert [r["node"]["uid"] for r in high_sim] == ["thresh:near"]


# ---------------------------------------------------------------------------
# Text (BM25) search
# ---------------------------------------------------------------------------


async def test_text_search_method(graph_client: GraphClient):
    """GraphClient.text_search() returns a list of dicts."""
    await graph_client.ensure_schema()

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: 'txt:proj.search_func', project_name: 'txt', name: 'search_func',"
        "  qualified_name: 'proj.search_func', kind: 'function', file_path: 'f.py',"
        "  docstring: 'A function that searches things.'"
        "})"
    )

    results = await graph_client.text_search("search_func", view=View())
    assert isinstance(results, list)


async def test_text_search_with_project_filter(graph_client: GraphClient):
    """text_search with project filter returns only matching project."""
    await graph_client.ensure_schema()

    for project in ("alpha", "beta"):
        await graph_client.execute_write(
            f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
            "  uid: $uid, project_name: $project, name: 'common_func',"
            "  qualified_name: $qn, kind: 'function', file_path: 'f.py',"
            "  docstring: 'A common function.'"
            "})",
            {
                "uid": f"{project}:common_func",
                "project": project,
                "qn": f"{project}.common_func",
            },
        )

    results = await graph_client.text_search("common_func", project="alpha", view=View.base(["alpha"]))
    assert isinstance(results, list)
    # All returned results (if any) should belong to alpha
    for r in results:
        node = r.get("node") or r.get("n")
        if node and hasattr(node, "get"):
            assert node.get("project_name") == "alpha"


async def test_text_search_escapes_syntax_special_chars(graph_client: GraphClient):
    """BM25 queries containing raw Tantivy syntax characters (parens, brackets,
    colons, quotes) must not crash the text index into an empty result set —
    common in code-shaped queries like signatures or generics (client.py:1690).
    """
    await graph_client.ensure_schema()

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: 'bm25esc:proj.embed_batch', project_name: 'bm25esc', name: 'embed_batch',"
        "  qualified_name: 'proj.embed_batch', kind: 'function', file_path: 'f.py',"
        "  docstring: 'embed_batch(texts) processes a dict[str, Any] of embeddings.'"
        "})"
    )

    for query in ["embed_batch(texts)", "dict[str, Any]", 'unbalanced "quote', "std::vector"]:
        results = await graph_client.text_search(query, project="bm25esc", view=View.base(["bm25esc"]))
        assert isinstance(results, list), f"query {query!r} should not raise"

    for query in ["embed_batch(texts)", "dict[str, Any]"]:
        results = await graph_client.text_search(query, project="bm25esc", view=View.base(["bm25esc"]))
        names = [node.get("name") for r in results if (node := (r.get("node") or r.get("n"))) is not None]
        assert "embed_batch" in names, f"query {query!r} returned no match: {results}"


async def test_text_search_finds_route_shaped_queries(graph_client: GraphClient):
    """A query term wrapped in slashes (`/users/`) is a URL path, not a regex.

    Memgraph 3.15 parses a term that starts and ends with `/` as a regex and rejects it
    (#5526). text_search catches the error and returns nothing, so a route search came
    back empty instead of finding the handler.
    """
    await graph_client.ensure_schema()

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: 'bm25route:api.list_users', project_name: 'bm25route', name: 'list_users',"
        "  qualified_name: 'api.list_users', kind: 'function', file_path: 'api.py',"
        "  docstring: 'GET /users/ returns every user.'"
        "})"
    )

    for query in ["/users/", "GET /users/", "/users/:id", "users /api/"]:
        results = await graph_client.text_search(query, project="bm25route", view=View.base(["bm25route"]))
        names = [node.get("name") for r in results if (node := (r.get("node") or r.get("n"))) is not None]
        assert "list_users" in names, f"query {query!r} returned no match: {results}"


async def test_get_text_index_info(graph_client: GraphClient):
    """get_text_index_info() returns a list (may be empty without indices)."""
    await graph_client.ensure_schema()
    info = await graph_client.get_text_index_info()
    assert isinstance(info, list)


# ---------------------------------------------------------------------------
# Embed data preservation across upsert
# ---------------------------------------------------------------------------


async def test_upsert_preserves_embed_data(graph_client: GraphClient):
    """embed_hash+embedding survive a DELETE+CREATE upsert cycle when QN matches."""
    await graph_client.ensure_schema()

    project = "etest"
    fp = "src/mod.py"

    entities = [
        ParsedEntity(
            name="my_func",
            qualified_name=f"{project}:mod.my_func",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=1,
            line_end=5,
            file_path=fp,
            docstring="A test function.",
            signature="my_func()",
        ),
    ]

    # First upsert — creates the node
    await graph_client.upsert_file_entities(project, fp, entities, [])

    # Manually set embed_hash + embedding on the node (must match vector index dimension)
    embed_hash = "abc123"
    dim = graph_client._dimension
    embedding = [0.1] * dim
    await graph_client.execute_write(
        "MATCH (n {qualified_name: 'mod.my_func', project_name: $p}) SET n.embed_hash = $hash, n.embedding = $vec",
        {"p": project, "hash": embed_hash, "vec": embedding},
    )

    # Second upsert — same entity (simulates re-parse with no rename)
    await graph_client.upsert_file_entities(project, fp, entities, [])

    # Verify embed data was preserved
    records = await graph_client.execute(
        "MATCH (n {qualified_name: 'mod.my_func', project_name: $p}) RETURN n.embed_hash AS hash, n.embedding AS vec",
        {"p": project},
    )
    assert len(records) == 1
    assert records[0]["hash"] == embed_hash
    # Memgraph 3.12 round-trips a vector-indexed property through float32, so 0.1 reads
    # back as 0.10000000149011612. Cosine similarity is unaffected, and exact float64
    # round-trip was never something this schema promised.
    assert records[0]["vec"] == pytest.approx(embedding, rel=1e-6)


async def test_upsert_drops_embed_for_removed_entity(graph_client: GraphClient):
    """Embed data is NOT carried forward when an entity is removed from the file."""
    await graph_client.ensure_schema()

    project = "etest2"
    fp = "src/mod2.py"

    # Two entities initially
    entities = [
        ParsedEntity(
            name="func_a",
            qualified_name=f"{project}:mod2.func_a",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=1,
            line_end=3,
            file_path=fp,
        ),
        ParsedEntity(
            name="func_b",
            qualified_name=f"{project}:mod2.func_b",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=5,
            line_end=8,
            file_path=fp,
        ),
    ]

    await graph_client.upsert_file_entities(project, fp, entities, [])

    # Set embed data on both (must match vector index dimension)
    dim = graph_client._dimension
    for qn in ("mod2.func_a", "mod2.func_b"):
        await graph_client.execute_write(
            "MATCH (n {qualified_name: $qn, project_name: $p}) SET n.embed_hash = 'hash_' + $qn, n.embedding = $vec",
            {"qn": qn, "p": project, "vec": [1.0] * dim},
        )

    # Re-upsert with only func_a (func_b was deleted from the file)
    await graph_client.upsert_file_entities(project, fp, [entities[0]], [])

    # func_a should still have its embed data
    records_a = await graph_client.execute(
        "MATCH (n {qualified_name: 'mod2.func_a', project_name: $p}) RETURN n.embed_hash AS hash",
        {"p": project},
    )
    assert len(records_a) == 1
    assert records_a[0]["hash"] == "hash_mod2.func_a"

    # func_b should no longer exist
    records_b = await graph_client.execute(
        "MATCH (n {qualified_name: 'mod2.func_b', project_name: $p}) RETURN n",
        {"p": project},
    )
    assert len(records_b) == 0


async def test_write_embed_hashes(graph_client: GraphClient):
    """write_embed_hashes correctly sets embed_hash on nodes."""
    await graph_client.ensure_schema()

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: 'eh:proj.func', project_name: 'eh', name: 'func',"
        "  qualified_name: 'proj.func', kind: 'function', file_path: 'f.py'"
        "})"
    )

    await graph_client.write_embed_hashes([("eh:proj.func", "deadbeef")])

    records = await graph_client.execute("MATCH (n {qualified_name: 'proj.func'}) RETURN n.embed_hash AS hash")
    assert records[0]["hash"] == "deadbeef"


async def test_read_entity_texts_includes_embed_fields(graph_client: GraphClient):
    """read_entity_texts returns embed_hash and embedding fields."""
    await graph_client.ensure_schema()

    dim = graph_client._dimension
    embedding = [0.1] * dim
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: 'ret:proj.func', project_name: 'ret', name: 'func',"
        "  qualified_name: 'proj.func', kind: 'function', file_path: 'f.py',"
        "  embed_hash: 'abc', embedding: $emb, content_hash: 'ch'"
        "})",
        {"emb": embedding},
    )

    results = await graph_client.read_entity_texts(["ret:proj.func"])
    assert len(results) == 1
    assert results[0]["uid"] == "ret:proj.func"
    assert results[0]["embed_hash"] == "abc"
    assert results[0]["has_embedding"] is True


# ---------------------------------------------------------------------------
# DOCUMENTS edge creation
# ---------------------------------------------------------------------------


async def test_upsert_with_documents_rels(graph_client: GraphClient):
    """Full flow: pre-create a code entity, upsert markdown with DOCUMENTS rels, verify edges."""
    await graph_client.ensure_schema()

    project = "doclink"

    # Pre-create a code entity (the target of the doc link)
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: $uid, project_name: $project, name: $name,"
        "  qualified_name: $qn, kind: 'function', file_path: 'src/auth.py'"
        "})",
        {
            "uid": f"{project}:auth.validate_token",
            "project": project,
            "name": "validate_token",
            "qn": "auth.validate_token",
        },
    )

    # Now upsert a markdown file with a DOCUMENTS relationship targeting that entity
    doc_fp = "docs/auth.md"
    section_qn = f"{project}:{doc_fp} > Auth > validate_token"
    entities = [
        ParsedEntity(
            name="auth.md",
            qualified_name=f"{project}:{doc_fp}",
            label=NodeLabel.DOC_FILE,
            kind="doc_file",
            line_start=1,
            line_end=10,
            file_path=doc_fp,
        ),
        ParsedEntity(
            name="validate_token",
            qualified_name=section_qn,
            label=NodeLabel.DOC_SECTION,
            kind="section",
            line_start=3,
            line_end=8,
            file_path=doc_fp,
            header_level=2,
            header_path="Auth > validate_token",
        ),
    ]
    relationships = [
        ParsedRelationship(
            from_qualified_name=f"{project}:{doc_fp}",
            rel_type=RelType.CONTAINS,
            to_name=section_qn,
        ),
        ParsedRelationship(
            from_qualified_name=section_qn,
            rel_type=RelType.DOCUMENTS,
            to_name="validate_token",
            properties={"link_type": "explicit", "confidence": 0.9, "is_file_ref": False},
        ),
    ]

    # DOCUMENTS is post-batch now (see _POST_BATCH_REL_TYPES): the upsert writes the
    # structural rels, the resolution flush creates the doc links. Mirrors consumers.py.
    doc_rels = [r for r in relationships if r.rel_type == RelType.DOCUMENTS]
    await graph_client.upsert_file_entities(
        project, doc_fp, entities, [r for r in relationships if r.rel_type != RelType.DOCUMENTS]
    )
    await graph_client.resolve_doc_links(project, doc_rels)

    # Verify DOCUMENTS edge was created with correct properties
    records = await graph_client.execute(
        f"MATCH (d:{NodeLabel.DOC_SECTION})-[r:{RelType.DOCUMENTS}]->(c:{NodeLabel.CALLABLE}) "
        "RETURN d.name AS doc_name, c.name AS code_name, r.link_type AS link_type, r.confidence AS confidence"
    )
    assert len(records) == 1
    assert records[0]["doc_name"] == "validate_token"
    assert records[0]["code_name"] == "validate_token"
    assert records[0]["link_type"] == "explicit"
    assert records[0]["confidence"] == 0.9


# ---------------------------------------------------------------------------
# Note vault round-trip (Phase 1 — knowledge convergence)
# ---------------------------------------------------------------------------


async def test_note_round_trip_links_to_and_derived_from(graph_client: GraphClient):
    """A vault markdown file parses to a Note node whose LINKS_TO/DERIVED_FROM edges
    actually materialize in the graph — the RelType-routing fix under test."""
    await graph_client.ensure_schema()
    project = "notevault"

    parsed_b = parse_file("docs/notes/b.md", b"---\nid: b\nkind: note\n---\n\nTarget note.\n", project)
    assert parsed_b is not None
    await graph_client.upsert_file_entities(project, parsed_b.file_path, parsed_b.entities, parsed_b.relationships)

    parsed_a = parse_file(
        "docs/notes/a.md",
        b"---\nid: a\nkind: note\nderived_from: [b]\n---\n\nSee [[b]] for context.\n",
        project,
    )
    assert parsed_a is not None
    await graph_client.upsert_file_entities(project, parsed_a.file_path, parsed_a.entities, parsed_a.relationships)

    note_records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{project_name: $p}}) RETURN n.uid AS uid ORDER BY uid", {"p": project}
    )
    assert {r["uid"] for r in note_records} == {f"{project}:note:a", f"{project}:note:b"}

    links = await graph_client.execute(
        f"MATCH (a:{NodeLabel.NOTE} {{uid: $a}})-[:{RelType.LINKS_TO}]->"
        f"(b:{NodeLabel.NOTE} {{uid: $b}}) RETURN count(*) AS cnt",
        {"a": f"{project}:note:a", "b": f"{project}:note:b"},
    )
    assert links[0]["cnt"] == 1

    derived = await graph_client.execute(
        f"MATCH (a:{NodeLabel.NOTE} {{uid: $a}})-[:{RelType.DERIVED_FROM}]->"
        f"(b:{NodeLabel.NOTE} {{uid: $b}}) RETURN count(*) AS cnt",
        {"a": f"{project}:note:a", "b": f"{project}:note:b"},
    )
    assert derived[0]["cnt"] == 1

    # Backlinks are queryable in the reverse direction too — the point of the exercise.
    backlinks = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $b}})<-[:{RelType.LINKS_TO}]-(m:{NodeLabel.NOTE}) RETURN m.uid AS uid",
        {"b": f"{project}:note:b"},
    )
    assert backlinks[0]["uid"] == f"{project}:note:a"


async def test_unresolved_wikilink_creates_no_phantom_edge(graph_client: GraphClient):
    """A wikilink to a note that doesn't exist creates no edge and no phantom node."""
    await graph_client.ensure_schema()
    project = "notevault2"

    parsed = parse_file("docs/notes/a.md", b"---\nid: a\nkind: note\n---\n\nSee [[does-not-exist]].\n", project)
    assert parsed is not None
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, parsed.relationships)

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{project_name: $p}})-[:{RelType.LINKS_TO}]->() RETURN count(*) AS cnt",
        {"p": project},
    )
    assert records[0]["cnt"] == 0
    phantom = await graph_client.execute(
        "MATCH (n {uid: $uid}) RETURN count(n) AS cnt", {"uid": f"{project}:note:does-not-exist"}
    )
    assert phantom[0]["cnt"] == 0


# ---------------------------------------------------------------------------
# Explicit anchors + staleness (Phase 3 — anchors + staleness)
# ---------------------------------------------------------------------------


def _split_anchor_rels(
    relationships: list[ParsedRelationship],
) -> tuple[list[ParsedRelationship], list[ParsedRelationship]]:
    """Mirror consumers.py's ``_is_anchor`` split — anchor-type DOCUMENTS rels are
    resolved separately via ``resolve_anchors``, not through the immediate
    ``_create_relationships``/``resolve_doc_links`` path (see indexing/consumers.py)."""
    anchor_rels = [
        r for r in relationships if r.rel_type == RelType.DOCUMENTS and r.properties.get("link_type") == "anchor"
    ]
    other_rels = [r for r in relationships if r not in anchor_rels]
    return other_rels, anchor_rels


async def test_anchor_uid_form_resolves_with_hash(graph_client: GraphClient):
    """A uid-form anchor resolves directly and captures the target's content_hash."""
    await graph_client.ensure_schema()
    project = "anchor_uid"
    fp = "src/foo.py"
    target = _make_entity(project, "Bar", fp, label=NodeLabel.TYPE_DEF, kind="class", content_hash="v1")
    await graph_client.upsert_file_entities(project, fp, [target], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{project}:src.foo.Bar]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(b) "
        "RETURN r.anchor_hash AS hash, r.stale AS stale, b.name AS name"
    )
    assert len(records) == 1
    assert records[0]["hash"] == "v1"
    assert records[0]["stale"] is False
    assert records[0]["name"] == "Bar"


async def test_anchor_uid_form_unresolved_records_on_note(graph_client: GraphClient):
    """A uid anchor with no matching target is recorded unresolved, not a phantom edge."""
    await graph_client.ensure_schema()
    project = "anchor_uid_miss"

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{project}:src.foo.Missing]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    note_uid = f"{project}:note:a"
    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}}) RETURN n.unresolved_anchors AS unresolved", {"uid": note_uid}
    )
    assert records[0]["unresolved"] == [f"{project}:src.foo.Missing"]

    edges = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}})-[:{RelType.DOCUMENTS}]->() RETURN count(*) AS cnt",
        {"uid": note_uid},
    )
    assert edges[0]["cnt"] == 0


async def test_anchor_bare_path_form_resolves_to_module(graph_client: GraphClient):
    """A bare relative path anchor resolves to the file's Module node within the note's own project."""
    await graph_client.ensure_schema()
    project = "anchor_path"
    fp = "src/watcher.py"
    module = ParsedEntity(
        name="watcher",
        qualified_name=f"{project}:src.watcher",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=20,
        file_path=fp,
        content_hash="mod_v1",
    )
    await graph_client.upsert_file_entities(project, fp, [module], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{fp}]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(b:{NodeLabel.MODULE}) "
        "RETURN r.anchor_hash AS hash"
    )
    assert len(records) == 1
    assert records[0]["hash"] == "mod_v1"


async def test_anchor_symbol_refinement_resolves_to_callable(graph_client: GraphClient):
    """A #Symbol suffix narrows a path anchor to a specific entity within the file."""
    await graph_client.ensure_schema()
    project = "anchor_symbol"
    fp = "src/watcher.py"
    module = ParsedEntity(
        name="watcher",
        qualified_name=f"{project}:src.watcher",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=20,
        file_path=fp,
        content_hash="mod_v1",
    )
    file_watcher = _make_entity(project, "FileWatcher", fp, label=NodeLabel.TYPE_DEF, kind="class", content_hash="c_v1")
    await graph_client.upsert_file_entities(project, fp, [module, file_watcher], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{fp}#FileWatcher]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(b) "
        "RETURN b.name AS name, labels(b) AS labels"
    )
    assert len(records) == 1
    assert records[0]["name"] == "FileWatcher"
    assert NodeLabel.TYPE_DEF.value in records[0]["labels"]


async def test_anchor_ambiguous_symbol_falls_back_to_file_level(graph_client: GraphClient):
    """An ambiguous #Symbol (two same-named entities in one file) falls back to the
    file-level anchor rather than failing outright or guessing (decision Q9)."""
    await graph_client.ensure_schema()
    project = "anchor_amb_sym"
    fp = "src/dup.py"
    module = ParsedEntity(
        name="dup",
        qualified_name=f"{project}:src.dup",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=20,
        file_path=fp,
        content_hash="mod_v1",
    )
    dup1 = ParsedEntity(
        name="Thing",
        qualified_name=f"{project}:src.dup.Thing#1",
        label=NodeLabel.TYPE_DEF,
        kind="class",
        line_start=2,
        line_end=5,
        file_path=fp,
        content_hash="d1",
    )
    dup2 = ParsedEntity(
        name="Thing",
        qualified_name=f"{project}:src.dup.Thing#2",
        label=NodeLabel.TYPE_DEF,
        kind="class",
        line_start=7,
        line_end=10,
        file_path=fp,
        content_hash="d2",
    )
    await graph_client.upsert_file_entities(project, fp, [module, dup1, dup2], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{fp}#Thing]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(b) RETURN labels(b) AS labels"
    )
    assert len(records) == 1
    assert NodeLabel.MODULE.value in records[0]["labels"]

    note_records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}}) RETURN n.unresolved_anchors AS unresolved",
        {"uid": f"{project}:note:a"},
    )
    assert note_records[0]["unresolved"] == []


async def test_anchor_project_prefixed_path_cross_project(graph_client: GraphClient):
    """A project-prefixed path anchor resolves in the NAMED project, not the note's own."""
    await graph_client.ensure_schema()
    target_project = "anchor_target_proj"
    note_project = "anchor_note_proj"
    fp = "src/shared.py"
    module = ParsedEntity(
        name="shared",
        qualified_name=f"{target_project}:src.shared",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=10,
        file_path=fp,
        content_hash="shared_v1",
    )
    await graph_client.upsert_file_entities(target_project, fp, [module], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{target_project}:{fp}]\n---\n\nBody.\n".encode(),
        note_project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(note_project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{project_name: $np}})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->"
        f"(b:{NodeLabel.MODULE} {{project_name: $tp}}) RETURN r.anchor_hash AS hash",
        {"np": note_project, "tp": target_project},
    )
    assert len(records) == 1
    assert records[0]["hash"] == "shared_v1"


async def test_anchor_absolute_path_via_root_path(graph_client: GraphClient):
    """An absolute-path anchor resolves via longest-prefix match against Project.root_path."""
    await graph_client.ensure_schema()
    project = "anchor_abs"
    root = "/repo/anchor_abs"
    await graph_client.merge_project_node(project, root_path=root)

    fp = "src/thing.py"
    module = ParsedEntity(
        name="thing",
        qualified_name=f"{project}:src.thing",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=10,
        file_path=fp,
        content_hash="thing_v1",
    )
    await graph_client.upsert_file_entities(project, fp, [module], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: ['{root}/{fp}']\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(b:{NodeLabel.MODULE}) "
        "RETURN r.anchor_hash AS hash"
    )
    assert len(records) == 1
    assert records[0]["hash"] == "thing_v1"


async def test_anchor_resolve_is_idempotent_on_replay(graph_client: GraphClient):
    """Calling resolve_anchors twice with the same rels list must not create a
    duplicate DOCUMENTS edge — mirrors the deferred-resolution retry path in
    indexing/consumers.py's ``_flush_deferred_resolution``, where a later
    resolver failing (e.g. resolve_imports for another project) re-raises
    before the pending-rels accumulator is cleared, so a batch retry replays
    the same anchor rels through resolve_anchors again."""
    await graph_client.ensure_schema()
    project = "anchor_idempotent"
    fp = "src/foo.py"
    target = _make_entity(project, "Bar", fp, label=NodeLabel.TYPE_DEF, kind="class", content_hash="v1")
    await graph_client.upsert_file_entities(project, fp, [target], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{project}:src.foo.Bar]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)

    await graph_client.resolve_anchors(anchors)
    await graph_client.resolve_anchors(anchors)  # replay, e.g. after a batch retry

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(b) "
        "RETURN count(r) AS cnt, r.anchor_hash AS hash, r.stale AS stale"
    )
    assert records[0]["cnt"] == 1
    assert records[0]["hash"] == "v1"
    assert records[0]["stale"] is False


async def test_anchor_ambiguous_file_path_stays_unresolved(graph_client: GraphClient):
    """Two nodes sharing the same file_path within a project make a bare path
    anchor ambiguous — it must stay unresolved rather than arbitrarily
    linking to one of the two (mirrors the symbol-ambiguity refusal above)."""
    await graph_client.ensure_schema()
    project = "anchor_amb_file"
    fp = "src/dup.py"
    module_a = ParsedEntity(
        name="dup_a",
        qualified_name=f"{project}:src.dup_a",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=5,
        file_path=fp,
        content_hash="a_v1",
    )
    module_b = ParsedEntity(
        name="dup_b",
        qualified_name=f"{project}:src.dup_b",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=5,
        file_path=fp,
        content_hash="b_v1",
    )
    await graph_client.upsert_file_entities(project, fp, [module_a, module_b], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{fp}]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    edges = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE})-[:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->() RETURN count(*) AS cnt"
    )
    assert edges[0]["cnt"] == 0

    note_records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}}) RETURN n.unresolved_anchors AS unresolved",
        {"uid": f"{project}:note:a"},
    )
    assert note_records[0]["unresolved"] == [fp]


async def test_anchor_unresolved_cleared_when_target_appears(graph_client: GraphClient):
    """A note whose anchor now resolves is cleared, not left with a stale failure list."""
    await graph_client.ensure_schema()
    project = "anchor_heal"

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{project}:src.foo.Bar]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    note_uid = f"{project}:note:a"
    before = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}}) RETURN n.unresolved_anchors AS unresolved", {"uid": note_uid}
    )
    assert before[0]["unresolved"] == [f"{project}:src.foo.Bar"]

    target = _make_entity(project, "Bar", "src/foo.py", label=NodeLabel.TYPE_DEF, kind="class", content_hash="v1")
    await graph_client.upsert_file_entities(project, "src/foo.py", [target], [])

    # Re-run resolution for the same anchor rel (mirrors the retry-on-appearance pass).
    await graph_client.resolve_anchors(anchors)

    after = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}}) RETURN n.unresolved_anchors AS unresolved", {"uid": note_uid}
    )
    assert after[0]["unresolved"] == []

    edges = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}})-[:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->() "
        "RETURN count(*) AS cnt",
        {"uid": note_uid},
    )
    assert edges[0]["cnt"] == 1


async def test_invalidate_stale_anchors_marks_stale_on_content_change(graph_client: GraphClient):
    """Editing an anchored entity's content flags the anchoring note's edge stale."""
    await graph_client.ensure_schema()
    project = "anchor_stale"
    fp = "src/foo.py"
    target = _make_entity(project, "Bar", fp, label=NodeLabel.TYPE_DEF, kind="class", content_hash="v1")
    await graph_client.upsert_file_entities(project, fp, [target], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{project}:src.foo.Bar]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    target_uid = f"{project}:src.foo.Bar"

    marked = await graph_client.invalidate_stale_anchors({target_uid})
    assert marked == 0

    edited = _make_entity(project, "Bar", fp, label=NodeLabel.TYPE_DEF, kind="class", content_hash="v2")
    await graph_client.upsert_file_entities(project, fp, [edited], [])

    marked = await graph_client.invalidate_stale_anchors({target_uid})
    assert marked == 1

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(b) RETURN r.stale AS stale"
    )
    assert records[0]["stale"] is True


async def test_invalidate_stale_anchors_empty_input_is_noop(graph_client: GraphClient):
    """Guard the fast paths: no changed uids and unrelated uids both mark nothing."""
    await graph_client.ensure_schema()
    assert await graph_client.invalidate_stale_anchors(set()) == 0
    assert await graph_client.invalidate_stale_anchors({"nonexistent:uid"}) == 0


async def test_delete_anchored_entity_marks_note_broken(graph_client: GraphClient):
    """Deleting an anchor's target sets has_broken_anchors in the same delete statement."""
    await graph_client.ensure_schema()
    project = "anchor_delete"
    fp = "src/foo.py"
    target = _make_entity(project, "Bar", fp, label=NodeLabel.TYPE_DEF, kind="class", content_hash="v1")
    await graph_client.upsert_file_entities(project, fp, [target], [])

    parsed = parse_file(
        "docs/notes/a.md",
        f"---\nid: a\nkind: note\nanchors: [{project}:src.foo.Bar]\n---\n\nBody.\n".encode(),
        project,
    )
    assert parsed is not None
    other, anchors = _split_anchor_rels(parsed.relationships)
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, other)
    await graph_client.resolve_anchors(anchors)

    note_uid = f"{project}:note:a"
    before = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}}) RETURN n.has_broken_anchors AS broken", {"uid": note_uid}
    )
    assert not before[0]["broken"]

    await graph_client.delete_file_entities(project, fp)

    after = await graph_client.execute(
        f"MATCH (n:{NodeLabel.NOTE} {{uid: $uid}}) RETURN n.has_broken_anchors AS broken", {"uid": note_uid}
    )
    assert after[0]["broken"] is True

    gone = await graph_client.execute("MATCH (n {uid: $uid}) RETURN count(n) AS cnt", {"uid": f"{project}:src.foo.Bar"})
    assert gone[0]["cnt"] == 0


async def test_resolve_doc_links_is_idempotent(graph_client: GraphClient):
    """Running the same doc link twice must not create a second edge.

    Every other post-batch resolver MERGEs; this one used ``CREATE`` and leaned on the
    per-file relationship rewrite to revoke the previous run's edges. ATL-151 made that
    rewrite conditional -- a file whose parse produced an identical relationship set no
    longer deletes and recreates its edges -- while the doc rels are still buffered for
    the flush, because the ADR-0026 replay buffer is deliberately kept. Measured on this
    repo before the fix: 213 DOCUMENTS edges became 432 over three no-op ``--full`` runs,
    growing without bound. The SQLite port already used ``INSERT OR IGNORE``, so this was
    also a silent divergence between the two backends.
    """
    await graph_client.ensure_schema()
    project = "docidem"

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{"
        "  uid: $uid, project_name: $project, name: $name,"
        "  qualified_name: $qn, kind: 'function', file_path: 'src/auth.py'"
        "})",
        {
            "uid": f"{project}:auth.validate_token",
            "project": project,
            "name": "validate_token",
            "qn": "auth.validate_token",
        },
    )
    doc_fp = "docs/auth.md"
    section_qn = f"{project}:{doc_fp} > Auth"
    await graph_client.upsert_file_entities(
        project,
        doc_fp,
        [
            ParsedEntity(
                name="Auth",
                qualified_name=section_qn,
                label=NodeLabel.DOC_SECTION,
                kind="section",
                line_start=1,
                line_end=8,
                file_path=doc_fp,
                header_level=2,
                header_path="Auth",
            )
        ],
        [],
    )
    doc_rels = [
        ParsedRelationship(
            from_qualified_name=section_qn,
            rel_type=RelType.DOCUMENTS,
            to_name="validate_token",
            properties={"link_type": "explicit", "confidence": 0.9, "is_file_ref": False},
        )
    ]

    await graph_client.resolve_doc_links(project, doc_rels)
    await graph_client.resolve_doc_links(project, doc_rels)

    records = await graph_client.execute(
        f"MATCH (:{NodeLabel.DOC_SECTION})-[r:{RelType.DOCUMENTS}]->() RETURN count(r) AS n"
    )
    assert records[0]["n"] == 1, "a second resolution pass duplicated the doc link"


async def test_resolve_doc_links_ambiguous_match_creates_no_edge(graph_client: GraphClient):
    """Two same-named callables in a project: a heuristic doc ref is left unresolved,
    not fanned out into one edge per candidate (the multi-link bug this fix closes)."""
    await graph_client.ensure_schema()
    project = "doclink_ambiguous"
    fp1, fp2 = "src/a.py", "src/b.py"
    dup1 = _make_entity(project, "process", fp1, content_hash="p1")
    dup2 = _make_entity(project, "process", fp2, content_hash="p2")
    await graph_client.upsert_file_entities(project, fp1, [dup1], [])
    await graph_client.upsert_file_entities(project, fp2, [dup2], [])

    doc_fp = "docs/architecture.md"
    doc_entities = [
        ParsedEntity(
            name="architecture.md",
            qualified_name=f"{project}:docs/architecture.md",
            label=NodeLabel.DOC_FILE,
            kind="doc_file",
            line_start=1,
            line_end=5,
            file_path=doc_fp,
        ),
        ParsedEntity(
            name="Overview",
            qualified_name=f"{project}:docs/architecture.md > Overview",
            label=NodeLabel.DOC_SECTION,
            kind="section",
            line_start=1,
            line_end=5,
            file_path=doc_fp,
        ),
    ]
    doc_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:docs/architecture.md > Overview",
            rel_type=RelType.DOCUMENTS,
            to_name="process",
            properties={"link_type": "symbol_mention", "confidence": 0.8},
        ),
    ]
    # Post-batch: the upsert carries no DOCUMENTS, resolve_doc_links decides. Passing
    # doc_rels to the upsert instead would make this assertion pass vacuously.
    await graph_client.upsert_file_entities(project, doc_fp, doc_entities, [])
    await graph_client.resolve_doc_links(project, doc_rels)

    records = await graph_client.execute(
        f"MATCH (:{NodeLabel.DOC_SECTION} {{project_name: $p}})-[:{RelType.DOCUMENTS}]->() RETURN count(*) AS cnt",
        {"p": project},
    )
    assert records[0]["cnt"] == 0


async def test_resolve_doc_links_excludes_note_and_docsection_targets(graph_client: GraphClient):
    """A heuristic doc ref never lands on another Note, even on an exact name match."""
    await graph_client.ensure_schema()
    project = "doclink_excl"

    note = ParsedEntity(
        name="helper",
        qualified_name=f"{project}:note:helper-note",
        label=NodeLabel.NOTE,
        kind="note",
        line_start=1,
        line_end=1,
        file_path="docs/notes/helper-note.md",
    )
    await graph_client.upsert_file_entities(project, "docs/notes/helper-note.md", [note], [])

    doc_fp = "docs/architecture.md"
    doc_entities = [
        ParsedEntity(
            name="architecture.md",
            qualified_name=f"{project}:docs/architecture.md",
            label=NodeLabel.DOC_FILE,
            kind="doc_file",
            line_start=1,
            line_end=5,
            file_path=doc_fp,
        ),
        ParsedEntity(
            name="Overview",
            qualified_name=f"{project}:docs/architecture.md > Overview",
            label=NodeLabel.DOC_SECTION,
            kind="section",
            line_start=1,
            line_end=5,
            file_path=doc_fp,
        ),
    ]
    doc_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:docs/architecture.md > Overview",
            rel_type=RelType.DOCUMENTS,
            to_name="helper",
            properties={"link_type": "symbol_mention", "confidence": 0.8},
        ),
    ]
    # Post-batch: see the ambiguous-match test above for why doc_rels must not go
    # through the upsert here.
    await graph_client.upsert_file_entities(project, doc_fp, doc_entities, [])
    await graph_client.resolve_doc_links(project, doc_rels)

    records = await graph_client.execute(
        f"MATCH (:{NodeLabel.DOC_SECTION} {{project_name: $p}})-[:{RelType.DOCUMENTS}]->() RETURN count(*) AS cnt",
        {"p": project},
    )
    assert records[0]["cnt"] == 0


def _doc_section_with_file_ref(project: str, doc_fp: str, to_name: str) -> tuple[list, list]:
    """A DocFile + DocSection pair emitting one ``is_file_ref`` DOCUMENTS ref."""
    section_qn = f"{project}:{doc_fp} > Overview"
    entities = [
        ParsedEntity(
            name=doc_fp.rsplit("/", 1)[-1],
            qualified_name=f"{project}:{doc_fp}",
            label=NodeLabel.DOC_FILE,
            kind="doc_file",
            line_start=1,
            line_end=5,
            file_path=doc_fp,
        ),
        ParsedEntity(
            name="Overview",
            qualified_name=section_qn,
            label=NodeLabel.DOC_SECTION,
            kind="section",
            line_start=1,
            line_end=5,
            file_path=doc_fp,
        ),
    ]
    rels = [
        ParsedRelationship(
            from_qualified_name=section_qn,
            rel_type=RelType.DOCUMENTS,
            to_name=to_name,
            properties={"link_type": "file_ref", "confidence": 0.85, "is_file_ref": True},
        )
    ]
    return entities, rels


async def _doc_link_targets(graph_client: GraphClient, project: str) -> list[str]:
    records = await graph_client.execute(
        f"MATCH (:{NodeLabel.DOC_SECTION} {{project_name: $p}})-[:{RelType.DOCUMENTS}]->(b) "
        "RETURN b.file_path AS fp ORDER BY fp",
        {"p": project},
    )
    return [r["fp"] for r in records]


async def test_resolve_doc_links_file_ref_resolves_to_a_single_entity_file(graph_client: GraphClient):
    """The happy path for the file_ref branch: one path, one entity, one edge."""
    await graph_client.ensure_schema()
    project = "docfile_solo"
    await graph_client.upsert_file_entities(
        project, "src/solo.py", [_make_entity(project, "helper", "src/solo.py", content_hash="s1")], []
    )

    doc_fp = "docs/architecture.md"
    entities, rels = _doc_section_with_file_ref(project, doc_fp, "src/solo.py")
    await graph_client.upsert_file_entities(project, doc_fp, entities, [])
    await graph_client.resolve_doc_links(project, rels)

    assert await _doc_link_targets(graph_client, project) == ["src/solo.py"]


async def test_resolve_doc_links_file_ref_is_ambiguous_within_one_file(graph_client: GraphClient):
    """Two entities in the referenced file: ambiguity is counted in NODES, not paths,
    so a single matching path with two entities still resolves to nothing."""
    await graph_client.ensure_schema()
    project = "docfile_twoents"
    fp = "src/pair.py"
    await graph_client.upsert_file_entities(
        project,
        fp,
        [
            _make_entity(project, "alpha", fp, content_hash="a1"),
            _make_entity(project, "beta", fp, content_hash="b1"),
        ],
        [],
    )

    doc_fp = "docs/architecture.md"
    entities, rels = _doc_section_with_file_ref(project, doc_fp, fp)
    await graph_client.upsert_file_entities(project, doc_fp, entities, [])
    await graph_client.resolve_doc_links(project, rels)

    assert await _doc_link_targets(graph_client, project) == []


async def test_resolve_doc_links_file_ref_is_ambiguous_across_two_paths(graph_client: GraphClient):
    """A bare ``util.py`` suffix matches two different files with one entity each.

    Per path the count is 1, so a per-path uniqueness check would happily create two
    edges — or arbitrarily pick one. The rule is one candidate node in TOTAL across
    every matching path, which is what the graph-side ``size(candidates) = 1``
    decided when the suffix match still ran in Cypher.
    """
    await graph_client.ensure_schema()
    project = "docfile_twopaths"
    for fp, name in (("pkg/a/util.py", "reada"), ("pkg/b/util.py", "readb")):
        await graph_client.upsert_file_entities(project, fp, [_make_entity(project, name, fp, content_hash=name)], [])

    doc_fp = "docs/architecture.md"
    entities, rels = _doc_section_with_file_ref(project, doc_fp, "util.py")
    await graph_client.upsert_file_entities(project, doc_fp, entities, [])
    await graph_client.resolve_doc_links(project, rels)

    assert await _doc_link_targets(graph_client, project) == []


# ---------------------------------------------------------------------------
# Delta upsert
# ---------------------------------------------------------------------------


def _make_entity(
    project: str,
    name: str,
    fp: str,
    *,
    label: NodeLabel = NodeLabel.CALLABLE,
    kind: str = "function",
    line_start: int = 1,
    line_end: int = 5,
    docstring: str | None = None,
    signature: str | None = None,
    content_hash: str = "",
) -> ParsedEntity:
    """Helper to build a ParsedEntity with content_hash."""
    module = fp.replace("/", ".").removesuffix(".py")
    return ParsedEntity(
        name=name,
        qualified_name=f"{project}:{module}.{name}",
        label=label,
        kind=kind,
        line_start=line_start,
        line_end=line_end,
        file_path=fp,
        docstring=docstring,
        signature=signature,
        content_hash=content_hash,
    )


async def test_upsert_delta_no_changes(graph_client: GraphClient):
    """Upserting the same entities twice returns all unchanged, no graph writes."""
    await graph_client.ensure_schema()

    project = "delta1"
    fp = "src/mod.py"
    entities = [
        _make_entity(project, "func_a", fp, content_hash="aaa111"),
        _make_entity(project, "func_b", fp, line_start=6, line_end=10, content_hash="bbb222"),
    ]

    result1 = await graph_client.upsert_file_entities(project, fp, entities, [])
    assert len(result1.added) == 2
    assert len(result1.unchanged) == 0

    result2 = await graph_client.upsert_file_entities(project, fp, entities, [])
    assert len(result2.unchanged) == 2
    assert result2.added == []
    assert result2.modified == []
    assert result2.deleted == []


async def test_upsert_delta_added_entity(graph_client: GraphClient):
    """Adding a new entity to a file is classified as 'added'."""
    await graph_client.ensure_schema()

    project = "delta2"
    fp = "src/mod.py"
    entity_a = _make_entity(project, "func_a", fp, content_hash="aaa111")

    await graph_client.upsert_file_entities(project, fp, [entity_a], [])

    entity_b = _make_entity(project, "func_b", fp, line_start=6, line_end=10, content_hash="bbb222")
    result = await graph_client.upsert_file_entities(project, fp, [entity_a, entity_b], [])
    assert "src.mod.func_b" in result.added
    assert "src.mod.func_a" in result.unchanged
    assert result.deleted == []
    assert result.modified == []

    # Verify both nodes exist in graph
    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.CALLABLE} {{project_name: $p, file_path: $f}}) RETURN n.name AS name",
        {"p": project, "f": fp},
    )
    names = {r["name"] for r in records}
    assert names == {"func_a", "func_b"}


async def test_upsert_delta_deleted_entity(graph_client: GraphClient):
    """Removing an entity from a file is classified as 'deleted'."""
    await graph_client.ensure_schema()

    project = "delta3"
    fp = "src/mod.py"
    entities = [
        _make_entity(project, "func_a", fp, content_hash="aaa111"),
        _make_entity(project, "func_b", fp, line_start=6, line_end=10, content_hash="bbb222"),
    ]

    await graph_client.upsert_file_entities(project, fp, entities, [])

    # Re-upsert with only func_a
    result = await graph_client.upsert_file_entities(project, fp, [entities[0]], [])
    assert "src.mod.func_b" in result.deleted
    assert "src.mod.func_a" in result.unchanged
    assert result.added == []
    assert result.modified == []

    # Verify func_b is gone
    records = await graph_client.execute(
        f"MATCH (n {{project_name: $p, file_path: $f}}) "
        f"WHERE NOT n:{NodeLabel.PACKAGE} AND NOT n:{NodeLabel.PROJECT} "
        "RETURN n.name AS name",
        {"p": project, "f": fp},
    )
    names = {r["name"] for r in records}
    assert names == {"func_a"}


async def test_upsert_delta_modified_entity(graph_client: GraphClient):
    """Changing an entity's content_hash is classified as 'modified'."""
    await graph_client.ensure_schema()

    project = "delta4"
    fp = "src/mod.py"
    entity_v1 = _make_entity(project, "func_a", fp, docstring="Version 1", content_hash="hash_v1")

    await graph_client.upsert_file_entities(project, fp, [entity_v1], [])

    entity_v2 = _make_entity(project, "func_a", fp, docstring="Version 2", content_hash="hash_v2")
    result = await graph_client.upsert_file_entities(project, fp, [entity_v2], [])
    assert "src.mod.func_a" in result.modified
    assert result.added == []
    assert result.deleted == []
    assert result.unchanged == []

    # Verify the node was updated in graph
    records = await graph_client.execute(
        "MATCH (n {uid: $uid}) RETURN n.docstring AS doc, n.content_hash AS hash",
        {"uid": f"{project}:src.mod.func_a"},
    )
    assert len(records) == 1
    assert records[0]["doc"] == "Version 2"
    assert records[0]["hash"] == "hash_v2"


async def test_upsert_delta_preserves_embeddings_unchanged(graph_client: GraphClient):
    """Unchanged entities keep their embed_hash and embedding without save/restore."""
    await graph_client.ensure_schema()

    project = "delta5"
    fp = "src/mod.py"
    entity = _make_entity(project, "func_a", fp, content_hash="stable_hash")

    await graph_client.upsert_file_entities(project, fp, [entity], [])

    # Set embed data
    dim = graph_client._dimension
    embedding = [0.5] * dim
    await graph_client.execute_write(
        "MATCH (n {uid: $uid}) SET n.embed_hash = $hash, n.embedding = $vec",
        {"uid": f"{project}:src.mod.func_a", "hash": "embed_abc", "vec": embedding},
    )

    # Re-upsert with same content_hash — should be unchanged
    result = await graph_client.upsert_file_entities(project, fp, [entity], [])
    assert "src.mod.func_a" in result.unchanged

    # Verify embed data is still there (never deleted because entity was unchanged)
    records = await graph_client.execute(
        "MATCH (n {uid: $uid}) RETURN n.embed_hash AS hash, n.embedding AS vec",
        {"uid": f"{project}:src.mod.func_a"},
    )
    assert len(records) == 1
    assert records[0]["hash"] == "embed_abc"
    assert records[0]["vec"] == embedding


async def test_upsert_updates_positions_on_shift(graph_client: GraphClient):
    """Adding an entity above existing ones updates their line_start/line_end."""
    await graph_client.ensure_schema()

    project = "delta_pos"
    fp = "src/mod.py"

    # Initial: func_b at lines 1-5
    entity_b = _make_entity(project, "func_b", fp, line_start=1, line_end=5, content_hash="bbb")
    await graph_client.upsert_file_entities(project, fp, [entity_b], [])

    # Set embed data on func_b — should be preserved after position update
    dim = graph_client._dimension
    await graph_client.execute_write(
        "MATCH (n {uid: $uid}) SET n.embed_hash = $hash, n.embedding = $vec",
        {"uid": f"{project}:src.mod.func_b", "hash": "emb_b", "vec": [0.5] * dim},
    )

    # Now add func_a above it — func_b shifts to lines 6-10
    entity_a = _make_entity(project, "func_a", fp, line_start=1, line_end=4, content_hash="aaa")
    entity_b_shifted = _make_entity(project, "func_b", fp, line_start=6, line_end=10, content_hash="bbb")

    result = await graph_client.upsert_file_entities(project, fp, [entity_a, entity_b_shifted], [])
    assert "src.mod.func_a" in result.added
    assert "src.mod.func_b" in result.unchanged

    # Verify func_b's position was updated
    records = await graph_client.execute(
        "MATCH (n {uid: $uid}) RETURN n.line_start AS ls, n.line_end AS le, n.embed_hash AS hash",
        {"uid": f"{project}:src.mod.func_b"},
    )
    assert len(records) == 1
    assert records[0]["ls"] == 6
    assert records[0]["le"] == 10
    # Embed data preserved — no re-embedding needed
    assert records[0]["hash"] == "emb_b"


async def test_upsert_body_only_edit_classified_modified(graph_client: GraphClient):
    """A body-only edit (same signature/docstring) is classified modified, not unchanged."""
    await graph_client.ensure_schema()

    project = "delta_body"
    fp = "src/mod.py"

    parsed1 = parse_file(fp, b"def f():\n    return 1\n", project)
    assert parsed1 is not None
    await graph_client.upsert_file_entities(project, fp, parsed1.entities, parsed1.relationships)

    parsed2 = parse_file(fp, b"def f():\n    return 2\n", project)
    assert parsed2 is not None
    result = await graph_client.upsert_file_entities(project, fp, parsed2.entities, parsed2.relationships)

    assert "mod.f" in result.modified
    assert "mod.f" not in result.unchanged

    records = await graph_client.execute("MATCH (n {uid: $uid}) RETURN n.source AS src", {"uid": f"{project}:mod.f"})
    assert len(records) == 1
    assert "return 2" in records[0]["src"]


async def test_upsert_shifted_positions_updated_on_modified_only(graph_client: GraphClient):
    """Position shifts apply for unchanged entities even when nothing was added/deleted."""
    await graph_client.ensure_schema()

    project = "delta_shift_mod"
    fp = "src/mod.py"

    entities_v1 = [
        _make_entity(project, "func_a", fp, line_start=1, line_end=5, content_hash="a1"),
        _make_entity(project, "func_b", fp, line_start=7, line_end=11, content_hash="b"),
    ]
    await graph_client.upsert_file_entities(project, fp, entities_v1, [])

    # func_a grows (modified); func_b is unchanged but shifted down
    entities_v2 = [
        _make_entity(project, "func_a", fp, line_start=1, line_end=8, content_hash="a2"),
        _make_entity(project, "func_b", fp, line_start=10, line_end=14, content_hash="b"),
    ]
    result = await graph_client.upsert_file_entities(project, fp, entities_v2, [])
    assert "src.mod.func_a" in result.modified
    assert "src.mod.func_b" in result.unchanged

    records = await graph_client.execute(
        "MATCH (n {uid: $uid}) RETURN n.line_start AS ls, n.line_end AS le",
        {"uid": f"{project}:src.mod.func_b"},
    )
    assert (records[0]["ls"], records[0]["le"]) == (10, 14)
    records_a = await graph_client.execute(
        "MATCH (n {uid: $uid}) RETURN n.line_end AS le",
        {"uid": f"{project}:src.mod.func_a"},
    )
    assert records_a[0]["le"] == 8


async def test_upsert_positions_updated_on_pure_shift(graph_client: GraphClient):
    """A pure position shift (e.g. comment inserted above) still updates stored positions."""
    await graph_client.ensure_schema()

    project = "delta_shift_pure"
    fp = "src/mod.py"

    await graph_client.upsert_file_entities(
        project, fp, [_make_entity(project, "func_a", fp, line_start=2, line_end=6, content_hash="a")], []
    )
    result = await graph_client.upsert_file_entities(
        project, fp, [_make_entity(project, "func_a", fp, line_start=4, line_end=8, content_hash="a")], []
    )
    assert result.unchanged == ["src.mod.func_a"]
    assert result.modified == []

    records = await graph_client.execute(
        "MATCH (n {uid: $uid}) RETURN n.line_start AS ls, n.line_end AS le",
        {"uid": f"{project}:src.mod.func_a"},
    )
    assert (records[0]["ls"], records[0]["le"]) == (4, 8)


# ---------------------------------------------------------------------------
# Import resolution
# ---------------------------------------------------------------------------


def _setup_module_node(project: str, fp: str) -> tuple[list[ParsedEntity], str]:
    """Helper: create a Module entity for import resolution tests.

    Returns (entities, module_uid).
    """
    module_qn = fp.replace("/", ".").removesuffix(".py")
    uid = f"{project}:{module_qn}"
    entity = ParsedEntity(
        name=fp.rsplit("/", 1)[-1].removesuffix(".py"),
        qualified_name=uid,
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=1,
        file_path=fp,
        content_hash="mod_hash",
    )
    return [entity], uid


async def test_resolve_imports_external(graph_client: GraphClient):
    """Module with external-only imports creates ExternalPackage + ExternalSymbol nodes."""
    await graph_client.ensure_schema()

    project = "imp_ext"
    fp = "src/app.py"
    entities, mod_uid = _setup_module_node(project, fp)
    await graph_client.upsert_file_entities(project, fp, entities, [])

    import_rels = [
        ParsedRelationship(
            from_qualified_name=mod_uid,
            rel_type=RelType.IMPORTS,
            to_name="loguru.logger",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    # ExternalPackage created
    pkg_records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.EXTERNAL_PACKAGE} {{project_name: $p}}) RETURN n.uid AS uid, n.name AS name",
        {"p": project},
    )
    assert len(pkg_records) == 1
    assert pkg_records[0]["name"] == "loguru"

    # ExternalSymbol created
    sym_records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.EXTERNAL_SYMBOL} {{project_name: $p}}) "
        "RETURN n.uid AS uid, n.name AS name, n.package AS pkg",
        {"p": project},
    )
    assert len(sym_records) == 1
    assert sym_records[0]["name"] == "logger"
    assert sym_records[0]["pkg"] == "loguru"

    # CONTAINS edge: ExternalPackage → ExternalSymbol
    contains = await graph_client.execute(
        f"MATCH (p:{NodeLabel.EXTERNAL_PACKAGE})-[:{RelType.CONTAINS}]->(s:{NodeLabel.EXTERNAL_SYMBOL}) "
        "RETURN p.name AS pkg, s.name AS sym",
    )
    assert len(contains) == 1

    # IMPORTS edge: Module → ExternalSymbol
    imports = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE})-[:{RelType.IMPORTS}]->(s:{NodeLabel.EXTERNAL_SYMBOL}) "
        "RETURN m.name AS mod, s.name AS sym",
    )
    assert len(imports) == 1
    assert imports[0]["sym"] == "logger"


async def test_resolve_imports_internal(graph_client: GraphClient):
    """Module importing from another indexed module creates IMPORTS edge to internal entity."""
    await graph_client.ensure_schema()

    project = "imp_int"

    # Create two modules: app.py imports utils.helper
    fp_utils = "src/utils.py"
    utils_entities = [
        ParsedEntity(
            name="utils",
            qualified_name=f"{project}:src.utils",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=1,
            file_path=fp_utils,
            content_hash="utils_hash",
        ),
        ParsedEntity(
            name="helper",
            qualified_name=f"{project}:src.utils.helper",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=2,
            line_end=5,
            file_path=fp_utils,
            content_hash="helper_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_utils, utils_entities, [])

    fp_app = "src/app.py"
    app_entities, app_uid = _setup_module_node(project, fp_app)
    await graph_client.upsert_file_entities(project, fp_app, app_entities, [])

    import_rels = [
        ParsedRelationship(
            from_qualified_name=app_uid,
            rel_type=RelType.IMPORTS,
            to_name="src.utils.helper",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    # IMPORTS edge to internal entity (no External* nodes created)
    imports = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE} {{name: 'app'}})-[:{RelType.IMPORTS}]->(c:{NodeLabel.CALLABLE}) "
        "RETURN c.name AS name",
    )
    assert len(imports) == 1
    assert imports[0]["name"] == "helper"

    # No external nodes
    ext = await graph_client.execute(
        f"MATCH (n:{NodeLabel.EXTERNAL_PACKAGE} {{project_name: $p}}) RETURN n", {"p": project}
    )
    assert len(ext) == 0


async def test_resolve_imports_mixed(graph_client: GraphClient):
    """Both internal and external imports are correctly classified."""
    await graph_client.ensure_schema()

    project = "imp_mix"

    # Internal target
    fp_utils = "src/utils.py"
    utils_entities = [
        ParsedEntity(
            name="utils",
            qualified_name=f"{project}:src.utils",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=1,
            file_path=fp_utils,
            content_hash="u_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_utils, utils_entities, [])

    fp_app = "src/app.py"
    app_entities, app_uid = _setup_module_node(project, fp_app)
    await graph_client.upsert_file_entities(project, fp_app, app_entities, [])

    import_rels = [
        ParsedRelationship(
            from_qualified_name=app_uid,
            rel_type=RelType.IMPORTS,
            to_name="src.utils",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
        ParsedRelationship(
            from_qualified_name=app_uid,
            rel_type=RelType.IMPORTS,
            to_name="pydantic.BaseModel",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    # Internal import
    internal = await graph_client.execute(
        f"MATCH (:{NodeLabel.MODULE} {{name: 'app'}})-[:{RelType.IMPORTS}]->(n:{NodeLabel.MODULE}) "
        "RETURN n.name AS name",
    )
    assert len(internal) == 1
    assert internal[0]["name"] == "utils"

    # External import
    external = await graph_client.execute(
        f"MATCH (:{NodeLabel.MODULE} {{name: 'app'}})-[:{RelType.IMPORTS}]->(n:{NodeLabel.EXTERNAL_SYMBOL}) "
        "RETURN n.name AS name",
    )
    assert len(external) == 1
    assert external[0]["name"] == "BaseModel"


async def test_resolve_imports_idempotent(graph_client: GraphClient):
    """Re-running resolve_imports does not duplicate External* nodes (MERGE)."""
    await graph_client.ensure_schema()

    project = "imp_idem"
    fp = "src/app.py"
    entities, mod_uid = _setup_module_node(project, fp)
    await graph_client.upsert_file_entities(project, fp, entities, [])

    import_rels = [
        ParsedRelationship(
            from_qualified_name=mod_uid,
            rel_type=RelType.IMPORTS,
            to_name="requests.get",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]

    # Run twice
    await graph_client.resolve_imports(project, import_rels)
    await graph_client.resolve_imports(project, import_rels)

    # Should still be exactly one ExternalPackage and one ExternalSymbol
    pkgs = await graph_client.execute(
        f"MATCH (n:{NodeLabel.EXTERNAL_PACKAGE} {{project_name: $p}}) RETURN n", {"p": project}
    )
    assert len(pkgs) == 1

    syms = await graph_client.execute(
        f"MATCH (n:{NodeLabel.EXTERNAL_SYMBOL} {{project_name: $p}}) RETURN n", {"p": project}
    )
    assert len(syms) == 1


async def test_resolve_imports_bare_package(graph_client: GraphClient):
    """Bare package import (e.g. `import os`) creates IMPORTS edge to ExternalPackage directly."""
    await graph_client.ensure_schema()

    project = "imp_bare"
    fp = "src/app.py"
    entities, mod_uid = _setup_module_node(project, fp)
    await graph_client.upsert_file_entities(project, fp, entities, [])

    import_rels = [
        ParsedRelationship(
            from_qualified_name=mod_uid,
            rel_type=RelType.IMPORTS,
            to_name="os",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    # IMPORTS edge points directly to ExternalPackage (no ExternalSymbol)
    imports = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE})-[:{RelType.IMPORTS}]->(p:{NodeLabel.EXTERNAL_PACKAGE}) RETURN p.name AS name",
    )
    assert len(imports) == 1
    assert imports[0]["name"] == "os"

    # No ExternalSymbol for bare import
    syms = await graph_client.execute(
        f"MATCH (n:{NodeLabel.EXTERNAL_SYMBOL} {{project_name: $p}}) RETURN n", {"p": project}
    )
    assert len(syms) == 0


# ---------------------------------------------------------------------------
# ATL-146 — a manifest version is one project's statement about a package
# ---------------------------------------------------------------------------


async def _seed_importer(graph_client: GraphClient, project: str, *packages: str) -> None:
    """A module in *project* importing *packages*, plus the Project node they hang off.

    Both endpoints matter. ``update_external_package_versions`` MATCHes and never MERGEs
    the ExternalPackage, so without the import there is no node for the edge to land on;
    and the Project node is the edge's other end, which the pre-v18 node-property write
    never needed — a test carried over unchanged would silently write nothing.
    """
    entities, mod_uid = _setup_module_node(project, "src/app.py")
    await graph_client.upsert_file_entities(project, "src/app.py", entities, [])
    await graph_client.merge_project_node(project)
    await graph_client.resolve_imports(
        project,
        [
            ParsedRelationship(
                from_qualified_name=mod_uid,
                rel_type=RelType.IMPORTS,
                to_name=pkg,
                properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
            )
            for pkg in packages
        ],
    )


async def _dependency_versions(graph_client: GraphClient, project: str) -> dict[str, str | None]:
    """What ``Project -[DEPENDS_ON]-> ExternalPackage`` records for *project*.

    Reads the edge itself rather than going through ``get_structure_overview``, so a
    reader-side bug cannot mask a writer-side one: the point of the move is that the
    *writer* stops colliding, and a report returning the right string proves nothing
    about where that string lives.
    """
    records = await graph_client.execute(
        f"MATCH (:{NodeLabel.PROJECT} {{uid: $p}})-[d:{RelType.DEPENDS_ON}]->(ep:{NodeLabel.EXTERNAL_PACKAGE}) "
        "RETURN ep.name AS name, d.version AS version",
        {"p": project},
    )
    return {r["name"]: r["version"] for r in records}


async def test_a_manifest_version_lands_on_the_dependency_edge(graph_client: GraphClient):
    """The version is a property of the dependency, not a fact about the package (v18).

    This test previously asserted ``n.version`` on the ExternalPackage node, which is
    the shape ATL-146 removed — a package does not have a version, a project's use of it
    does.
    """
    await graph_client.ensure_schema()

    project = "test_imp_ver"
    await _seed_importer(graph_client, project, "loguru", "pydantic")

    await graph_client.update_external_package_versions(
        project, {"pypi/loguru": "~=0.7", "pypi/pydantic": ">=2.0,<3.0"}
    )

    assert await _dependency_versions(graph_client, project) == {"loguru": "~=0.7", "pydantic": ">=2.0,<3.0"}


async def test_two_projects_keep_their_own_versions_of_one_package(graph_client: GraphClient):
    """The bug this story exists to fix, and the only reason the edge was worth adding.

    As a node property the version lived on ``{project}:ext/{name}``, survivable only
    while that uid stayed project-scoped. The moment two projects share one
    ExternalPackage node — which is exactly what ATL-088 does — the second index
    overwrites the first last-writer-wins, silently and with no error. Asserting both
    values is what makes globalization safe to attempt.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests")
    await _seed_importer(graph_client, "test_lib", "requests")

    await graph_client.update_external_package_versions("test_app", {"pypi/requests": "2.31.0"})
    await graph_client.update_external_package_versions("test_lib", {"pypi/requests": "2.28.0"})

    assert await _dependency_versions(graph_client, "test_app") == {"requests": "2.31.0"}
    assert await _dependency_versions(graph_client, "test_lib") == {"requests": "2.28.0"}


async def test_the_version_is_not_left_on_the_package_node(graph_client: GraphClient):
    """A leftover ``ep.version`` is worse than no version: it is the stale one.

    Two homes for one value means whichever reader was not updated keeps serving the
    first project to index, forever, and nothing in the graph marks it as stale.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests")

    await graph_client.update_external_package_versions("test_app", {"pypi/requests": "2.31.0"})

    records = await graph_client.execute(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{project_name: $p}}) RETURN ep.version AS version",
        {"p": "test_app"},
    )
    assert [r["version"] for r in records] == [None]


async def test_a_package_dropped_from_the_manifest_loses_its_edge(graph_client: GraphClient):
    """A stale node property was inert; a stale edge is a false assertion.

    ``requests`` leaving the manifest means the project no longer depends on it, and
    unlike a leftover property the edge is visible to every traversal and to the
    SBOM-shaped reads this edge exists to support.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests", "loguru")

    await graph_client.update_external_package_versions("test_app", {"pypi/requests": "2.31.0", "pypi/loguru": "0.7.2"})
    await graph_client.update_external_package_versions("test_app", {"pypi/loguru": "0.7.2"})

    assert await _dependency_versions(graph_client, "test_app") == {"loguru": "0.7.2"}


async def test_a_version_write_leaves_project_to_project_edges_intact(graph_client: GraphClient):
    """Two producers now share DEPENDS_ON, and only the endpoint labels keep them apart.

    ``create_depends_on_edges`` writes Project -> Project; this writes
    Project -> ExternalPackage. The replace-not-accumulate pre-delete here is scoped to
    ``:ExternalPackage`` targets; relax that label and every monorepo index erases the
    cross-project dependency graph on its way to writing a manifest version.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests")
    await graph_client.merge_project_node("test_lib")
    await graph_client.execute_write(
        f"MATCH (a:{NodeLabel.PROJECT} {{uid: 'test_app'}}), (b:{NodeLabel.PROJECT} {{uid: 'test_lib'}}) "
        f"CREATE (a)-[:{RelType.DEPENDS_ON}]->(b)"
    )

    await graph_client.update_external_package_versions("test_app", {"pypi/requests": "2.31.0"})

    assert await graph_client.get_project_dependency_edges() == [{"from_proj": "test_app", "to_proj": "test_lib"}]


async def test_a_manifest_coordinate_nothing_imports_writes_no_edge(graph_client: GraphClient):
    """MATCH, never MERGE — an unmatched manifest key is a deliberate no-op.

    go.mod, pom.xml, build.gradle and composer.json name distribution coordinates that
    cannot be mapped to an import root from the manifest alone, so most of their keys
    match no node. MERGE here would mint an ExternalPackage *and* a dependency edge for
    every declared-but-unimported coordinate in every Go/Java/PHP project.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests")

    await graph_client.update_external_package_versions(
        "test_app", {"pypi/requests": "2.31.0", "pypi/never-imported": "9.9.9"}
    )

    assert await _dependency_versions(graph_client, "test_app") == {"requests": "2.31.0"}
    counts = await graph_client.execute(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE}) RETURN count(ep) AS cnt",
    )
    assert counts[0]["cnt"] == 1


async def test_the_dependency_report_reads_the_version_off_the_edge(graph_client: GraphClient):
    """``analyze_repo(analysis="structure")`` builds its rows straight from these keys.

    Its ``external_dependencies`` rows carry exactly these keys (``ecosystem`` since
    ATL-194, because a name alone no longer identifies a package), so a read
    that quietly returned ``None`` for every version would pass every pre-existing
    assertion about the report — not one of them looks at the value.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests", "loguru")
    await graph_client.update_external_package_versions("test_app", {"pypi/requests": "2.31.0"})

    rows = (await graph_client.get_structure_overview("test_app", "", 20, view=View.base(["test_app"])))[
        "external_deps"
    ]

    by_name = {r["package"]: dict(r) for r in rows}
    assert by_name["requests"] == {"package": "requests", "ecosystem": "pypi", "version": "2.31.0", "imported_by": 1}
    # An imported-but-undeclared package still appears, unversioned. A plain MATCH would
    # shrink the report to only the packages someone pinned, which is the minority on
    # any Go/Java/PHP project.
    assert by_name["loguru"] == {"package": "loguru", "ecosystem": "pypi", "version": None, "imported_by": 1}


async def test_another_projects_pin_does_not_leak_into_this_ones_report(graph_client: GraphClient):
    """The report's OPTIONAL MATCH must be pinned to the reading project's own edge.

    Two DEPENDS_ON edges into one ExternalPackage is the shape ATL-088 creates and the
    reason ``(:Project {uid: $project})`` is written out rather than left bare, so the
    second edge is seeded by hand: while the node is still ``{project}:ext/{name}`` the
    two projects address different nodes and nothing can collide, which makes the
    natural version of this test pass against a query missing the constraint.

    Both halves of the damage are asserted — an unpinned match reports the sibling's pin
    as this project's, and its extra row multiplies the ``imported_by`` count that ranks
    the whole list.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests")
    await graph_client.merge_project_node("test_lib")
    await graph_client.update_external_package_versions("test_app", {"pypi/requests": "2.31.0"})
    await graph_client.execute_write(
        f"MATCH (p:{NodeLabel.PROJECT} {{uid: 'test_lib'}}), "
        f"(ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: 'test_app:ext/pypi/requests'}}) "
        f"CREATE (p)-[:{RelType.DEPENDS_ON} {{version: '2.28.0'}}]->(ep)"
    )

    rows = (await graph_client.get_structure_overview("test_app", "", 20, view=View.base(["test_app"])))[
        "external_deps"
    ]

    assert [dict(r) for r in rows] == [
        {"package": "requests", "ecosystem": "pypi", "version": "2.31.0", "imported_by": 1}
    ]


async def test_v18_migration_moves_node_versions_onto_the_dependency_edge(graph_client: GraphClient):
    """A version cannot be re-derived from source text, so clear-and-reparse loses it.

    Every other migration of this shape hands the work back to the parser, which the
    file-hash gate makes cheap and certain. A version comes from a manifest read only
    during ``atlas index``, and nothing guarantees an index happens before someone calls
    ``analyze_repo(analysis="structure")`` — so dropping the property and waiting would
    report every dependency as unversioned for an unbounded window, with no error to
    explain it.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests")
    # The pre-v18 shape, written the way v17 wrote it.
    await graph_client.execute_write(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: 'test_app:ext/pypi/requests'}}) SET ep.version = '2.31.0'"
    )
    await graph_client.execute_write(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = 17")

    # Driven directly rather than through ensure_schema: a v17 graph now runs v18 and then
    # v20, and v20 deletes every external node so it can be re-minted under its ecosystem
    # (ATL-194). Through ensure_schema the edges v18 writes are gone before the assertions,
    # with both migrations behaving exactly as designed. The composed outcome is asserted
    # by test_v20_drops_the_external_nodes_for_re_minting.
    await graph_client._migrate_v18_versions_moved_to_dependency_edge()

    assert await _dependency_versions(graph_client, "test_app") == {"requests": "2.31.0"}
    left = await graph_client.execute(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: 'test_app:ext/pypi/requests'}}) RETURN ep.version AS version"
    )
    assert left[0]["version"] is None, "the stale node property is the one a not-yet-updated reader would pick"


async def test_v20_drops_the_external_nodes_for_re_minting(graph_client: GraphClient):
    """The composed outcome a real v17 graph gets: v18 moves the versions, then v20 deletes
    the external nodes entirely so they can be re-minted under their ecosystem (ATL-194).

    v18's work being discarded is not waste worth avoiding -- it is one cheap SET on nodes
    that are about to go, and keeping the ladder's steps independent is worth more than
    skipping it. What matters is that the DETACH takes the edges with the nodes, so nothing
    is left pointing at a uid that no longer exists.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests")
    await graph_client.execute_write(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: 'test_app:ext/pypi/requests'}}) SET ep.version = '2.31.0'"
    )
    await graph_client.execute_write(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = 17")

    await graph_client.ensure_schema()

    gone = await graph_client.execute(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: 'test_app:ext/pypi/requests'}}) RETURN ep.uid AS uid"
    )
    assert gone == [], "the external node survived v20"
    assert await _dependency_versions(graph_client, "test_app") == {}, (
        "a DEPENDS_ON edge outlived the node it pointed at"
    )
    assert await graph_client.get_schema_version() == SCHEMA_VERSION


async def test_v18_migration_keeps_the_version_of_an_orphaned_package(graph_client: GraphClient):
    """An orphan gets no edge, so an unconditional REMOVE turns "moved" into "dropped".

    The edge's other end is the Project node; a package left behind by a deleted project
    has nowhere to move to. Gating the REMOVE on the value having actually landed keeps
    it recoverable, and these are exactly the rows nobody would think to check — the
    reader returns null for them either way, so the loss is invisible.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "requests")
    await graph_client.execute_write(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: 'test_app:ext/pypi/requests'}}) SET ep.version = '2.31.0'"
    )
    await graph_client.execute_write(f"MATCH (p:{NodeLabel.PROJECT} {{uid: 'test_app'}}) DETACH DELETE p")
    await graph_client.execute_write(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = 17")

    # Driven directly rather than through ensure_schema: a v17 graph now runs v18 and then
    # v20, and v20 deletes every external node so it can be re-minted under its ecosystem
    # (ATL-194). Through ensure_schema the edges v18 writes are gone before the assertions,
    # with both migrations behaving exactly as designed. The composed outcome is asserted
    # by test_v20_drops_the_external_nodes_for_re_minting.
    await graph_client._migrate_v18_versions_moved_to_dependency_edge()

    assert await _dependency_versions(graph_client, "test_app") == {}
    kept = await graph_client.execute(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: 'test_app:ext/pypi/requests'}}) RETURN ep.version AS version"
    )
    assert kept[0]["version"] == "2.31.0"


async def test_the_rewrite_only_touches_its_own_projects_importers(graph_client: GraphClient):
    """A stub's rewrite must re-point only the importers of the project that owns it.

    This pins an invariant rather than reproducing a reachable bug, and the distinction is
    the point. The rewrite statements are anchored on the stub uid alone, so they are
    correct today only because the uid is ``{project}:ext/{name}`` -- no other project's
    module can be holding an edge to it. That is a property of the naming convention, not
    of the query, and ATL-088 proposes to replace the uid with a global ``ext/{name}``,
    at which point one project's resolution silently re-points every sibling repo's
    imports onto its own package.

    So the cross-project edge is constructed by hand: it is not reachable through
    ``resolve_imports`` today, and a test that waited for it to be reachable would only
    start failing after the change that makes it a data-corruption bug.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "shared")
    await graph_client.merge_package_node("test_lib", "shared", "shared", "shared/__init__.py")

    # A module in a THIRD project, pointed at test_app's stub.
    entities, other_mod = _setup_module_node("test_other", "src/other.py")
    await graph_client.upsert_file_entities("test_other", "src/other.py", entities, [])
    await graph_client.merge_project_node("test_other")
    stub_uid = "test_app:ext/pypi/shared"
    await graph_client.execute_write(
        f"MATCH (src:{NodeLabel.MODULE} {{uid: $src}}) "
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: $ep}}) "
        f"MERGE (src)-[:{RelType.IMPORTS}]->(ep)",
        {"src": other_mod, "ep": stub_uid},
    )

    async def _targets(project: str) -> set[str]:
        rows = await graph_client.execute(
            f"MATCH (:{NodeLabel.MODULE} {{project_name: $p}})-[:{RelType.IMPORTS}]->(t) RETURN collect(t.uid) AS uids",
            {"p": project},
        )
        return set(rows[0]["uids"]) if rows else set()

    assert stub_uid in await _targets("test_other"), "the fixture never built the cross-project edge"

    await graph_client.resolve_cross_project_imports(["test_app", "test_lib", "test_other"])

    real_pkg = "test_lib:shared"
    assert real_pkg in await _targets("test_app"), "the owning project's import was not rewired"
    assert await _targets("test_other") == {stub_uid}, (
        "a sibling project's import was re-pointed by another project's resolution"
    )


async def test_resolve_cross_project_imports_is_idempotent(graph_client: GraphClient):
    """Running the rewire twice must not leave two parallel IMPORTS edges.

    A post-batch resolver runs on every flush, so it has to be idempotent on its own.
    This one used `CREATE` and was idempotent only by accident: the importer's per-file
    relationship rewrite swept its outgoing IMPORTS before every re-parse. ATL-151 makes
    that rewrite conditional, so the rewired edge now survives and a bare CREATE adds one
    more parallel copy per re-index, without bound — the shape measured in
    `resolve_doc_links`, where three no-op `--full` runs took DOCUMENTS from 213 to 432.

    Single-project runs never reach the write at all (`len(project_names) < 2` returns
    early), which is why this needs two projects to prove anything.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "shared")
    await graph_client.merge_package_node("test_lib", "shared", "shared", "shared/__init__.py")

    async def _edge_count() -> int:
        rows = await graph_client.execute(
            f"MATCH (:{NodeLabel.MODULE} {{project_name: 'test_app'}})-[r:{RelType.IMPORTS}]->"
            f"(:{NodeLabel.PACKAGE} {{project_name: 'test_lib'}}) RETURN count(r) AS c"
        )
        return rows[0]["c"] if rows else 0

    await graph_client.resolve_cross_project_imports(["test_app", "test_lib"])
    assert await _edge_count() == 1, "the stub was never rewired, so re-running proves nothing"

    # The second pass has to re-create the stub the first one deleted, exactly as a real
    # re-index does: resolve_imports re-MERGEs it before cross-project resolution runs.
    for _ in range(2):
        await _seed_importer(graph_client, "test_app", "shared")
        await graph_client.resolve_cross_project_imports(["test_app", "test_lib"])
        assert await _edge_count() == 1, "a re-run added a parallel IMPORTS edge"


async def test_a_rewired_cross_project_stub_takes_its_version_edge_with_it(graph_client: GraphClient):
    """A stub that gets rewired to a real Package must not leave the version edge behind.

    This is the behaviour SQLite was written to match, and it was pinned only there.
    Memgraph gets it free from ``DETACH DELETE`` while SQLite needs two explicit deletes
    plus a ``rel_type <> 'DEPENDS_ON'`` exclusion in its liveness count -- so the side
    that gets it free is the side with nothing proving it still does, and a future
    rewrite of that delete has no test standing in its way.

    Worth stating plainly because it is not obvious from the code: in a monorepo, a
    project declaring a *sibling* package in its manifest has this edge written at index
    step 7 and destroyed by cross-project resolution moments later. Pre-v18 the node
    property died the same way, so it is not a regression -- but nothing surfaces it.
    """
    await graph_client.ensure_schema()
    await _seed_importer(graph_client, "test_app", "shared")
    # The sibling's real Package is what makes the stub resolvable -- the cross-project
    # pass matches ExternalPackage.name against Package nodes.
    await graph_client.merge_package_node("test_lib", "shared", "shared", "shared/__init__.py")
    await graph_client.update_external_package_versions("test_app", {"pypi/shared": "1.0.0"})
    assert await _dependency_versions(graph_client, "test_app") == {"shared": "1.0.0"}

    # Asserting the rewire structurally, not by the return value: Memgraph's
    # ExternalPackage rewire loop does not increment `rewired` while its ExternalSymbol
    # loop does, so a package-only rewire reports 0 here and 1 on SQLite. Pre-existing
    # and orthogonal to v18 -- the count is a debug-log figure, not a contract -- but it
    # is a real divergence the conformance suite does not cover.
    await graph_client.resolve_cross_project_imports(["test_app", "test_lib"])

    rewired = await graph_client.execute(
        f"MATCH (:{NodeLabel.MODULE} {{project_name: 'test_app'}})-[:{RelType.IMPORTS}]->"
        f"(pkg:{NodeLabel.PACKAGE} {{project_name: 'test_lib'}}) RETURN pkg.name AS name"
    )
    assert [r["name"] for r in rewired] == ["shared"], "the stub was never rewired, so the delete proves nothing"

    survivors = await graph_client.execute(
        f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: 'test_app:ext/shared'}}) RETURN ep"
    )
    assert survivors == [], "the rewired stub survived its own version edge"
    assert await _dependency_versions(graph_client, "test_app") == {}


async def test_resolve_imports_prefix_fallback_reexport(graph_client: GraphClient):
    """Imports of re-exported names resolve to the closest containing module, not External* stubs."""
    await graph_client.ensure_schema()

    project = "imp_prefix"
    fp_utils = "pkg/utils.py"
    utils_entities = [
        ParsedEntity(
            name="utils",
            qualified_name=f"{project}:pkg.utils",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=5,
            file_path=fp_utils,
            content_hash="u_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_utils, utils_entities, [])

    fp_app = "pkg/app.py"
    app_entities = [
        ParsedEntity(
            name="app",
            qualified_name=f"{project}:pkg.app",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=5,
            file_path=fp_app,
            content_hash="a_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_app, app_entities, [])

    # 'reexported_helper' is not a stored entity — only the containing module is
    import_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:pkg.app",
            rel_type=RelType.IMPORTS,
            to_name="pkg.utils.reexported_helper",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    imports = await graph_client.execute(
        f"MATCH (:{NodeLabel.MODULE} {{name: 'app'}})-[:{RelType.IMPORTS}]->(n:{NodeLabel.MODULE}) "
        "RETURN n.name AS name",
    )
    assert len(imports) == 1
    assert imports[0]["name"] == "utils"

    ext = await graph_client.execute(
        f"MATCH (n {{project_name: $p}}) "
        f"WHERE n:{NodeLabel.EXTERNAL_PACKAGE} OR n:{NodeLabel.EXTERNAL_SYMBOL} RETURN n",
        {"p": project},
    )
    assert len(ext) == 0


async def test_resolve_imports_prefix_fallback_python_only(graph_client: GraphClient):
    """The dotted-prefix fallback must not fire for non-Python importers.

    A C# ``using System.Collections.Generic`` must classify as external even
    when the project happens to contain a module named 'System' — dotted import
    paths in non-Python languages live in a different namespace than the
    path-derived qualified_names, so a prefix hit would be a misclassification.
    """
    await graph_client.ensure_schema()

    project = "imp_lang_gate"
    for name, qn, fp in (("System", "System", "System.cs"), ("App", "src.App", "src/App.cs")):
        entities = [
            ParsedEntity(
                name=name,
                qualified_name=f"{project}:{qn}",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=5,
                file_path=fp,
                content_hash=f"{name}_hash",
            ),
        ]
        await graph_client.upsert_file_entities(project, fp, entities, [])

    import_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.App",
            rel_type=RelType.IMPORTS,
            to_name="System.Collections.Generic",
            properties={IMPORT_ECOSYSTEM: "nuget"},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    internal = await graph_client.execute(
        f"MATCH (:{NodeLabel.MODULE} {{uid: $u}})-[:{RelType.IMPORTS}]->(m:{NodeLabel.MODULE}) RETURN m.name AS name",
        {"u": f"{project}:src.App"},
    )
    assert internal == []

    ext = await graph_client.execute(
        f"MATCH (:{NodeLabel.MODULE} {{uid: $u}})-[:{RelType.IMPORTS}]->(s:{NodeLabel.EXTERNAL_SYMBOL}) "
        "RETURN s.qualified_name AS qn",
        {"u": f"{project}:src.App"},
    )
    assert [r["qn"] for r in ext] == ["ext/nuget/System.Collections.Generic"]


async def test_resolve_imports_from_package_node(graph_client: GraphClient):
    """IMPORTS edges from __init__.py (Package-labeled) source nodes are created."""
    await graph_client.ensure_schema()

    project = "imp_pkg"
    pkg_entity = ParsedEntity(
        name="pkg",
        qualified_name=f"{project}:pkg",
        label=NodeLabel.PACKAGE,
        kind="package",
        line_start=1,
        line_end=2,
        file_path="pkg/__init__.py",
        content_hash="p_hash",
    )
    await graph_client.upsert_file_entities(project, "pkg/__init__.py", [pkg_entity], [])

    for mod_name in ("mod", "types"):
        entities = [
            ParsedEntity(
                name=mod_name,
                qualified_name=f"{project}:pkg.{mod_name}",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=5,
                file_path=f"pkg/{mod_name}.py",
                content_hash=f"{mod_name}_hash",
            ),
        ]
        await graph_client.upsert_file_entities(project, f"pkg/{mod_name}.py", entities, [])

    import_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:pkg",
            rel_type=RelType.IMPORTS,
            to_name="pkg.mod",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
        ParsedRelationship(
            from_qualified_name=f"{project}:pkg",
            rel_type=RelType.IMPORTS,
            to_name="pkg.types",
            properties={"type_only": True},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    normal = await graph_client.execute(
        f"MATCH (p:{NodeLabel.PACKAGE} {{uid: $u}})-[:{RelType.IMPORTS}]->(m:{NodeLabel.MODULE} {{name: 'mod'}}) "
        "RETURN count(*) AS cnt",
        {"u": f"{project}:pkg"},
    )
    assert normal[0]["cnt"] == 1

    type_only = await graph_client.execute(
        f"MATCH (p:{NodeLabel.PACKAGE} {{uid: $u}})-[e:{RelType.IMPORTS}]->(m:{NodeLabel.MODULE} {{name: 'types'}}) "
        "RETURN e.type_only AS to",
        {"u": f"{project}:pkg"},
    )
    assert len(type_only) == 1
    assert type_only[0]["to"] is True


async def test_src_layout_end_to_end_import_resolution(graph_client: GraphClient):
    """Full src-layout chain: parse → upsert → resolve produces internal Package→Callable IMPORTS."""
    await graph_client.ensure_schema()

    project = "imp_srclayout"
    parsed_init = parse_file("src/mypkg/__init__.py", b"from .util import helper\n", project)
    parsed_util = parse_file("src/mypkg/util.py", b"def helper():\n    return 1\n", project)
    assert parsed_init is not None
    assert parsed_util is not None

    import_rels = [r for r in parsed_init.relationships if r.rel_type == RelType.IMPORTS]
    assert import_rels, "parser should emit an IMPORTS rel for the relative import"

    await graph_client.upsert_file_entities(
        project, "src/mypkg/__init__.py", parsed_init.entities, parsed_init.relationships
    )
    await graph_client.upsert_file_entities(
        project, "src/mypkg/util.py", parsed_util.entities, parsed_util.relationships
    )

    await graph_client.resolve_imports(project, import_rels)

    imports = await graph_client.execute(
        f"MATCH (p:{NodeLabel.PACKAGE} {{project_name: $proj, name: 'mypkg'}})-[:{RelType.IMPORTS}]->"
        f"(c:{NodeLabel.CALLABLE}) RETURN c.name AS name",
        {"proj": project},
    )
    assert len(imports) == 1
    assert imports[0]["name"] == "helper"

    ext = await graph_client.execute(
        f"MATCH (n {{project_name: $proj}}) "
        f"WHERE n:{NodeLabel.EXTERNAL_PACKAGE} OR n:{NodeLabel.EXTERNAL_SYMBOL} RETURN n",
        {"proj": project},
    )
    assert len(ext) == 0


# ---------------------------------------------------------------------------
# Cross-project import resolution
# ---------------------------------------------------------------------------


async def test_cross_project_resolution_rewires_all_symbols(graph_client: GraphClient):
    """Cross-project resolution rewires EVERY matched symbol, not just one row per query."""
    await graph_client.ensure_schema()

    proj_app, proj_lib = "xp_app", "xp_lib"

    # Project A: module importing two symbols from libpkg
    fp_app = "src/app.py"
    app_entities, app_uid = _setup_module_node(proj_app, fp_app)
    await graph_client.upsert_file_entities(proj_app, fp_app, app_entities, [])
    import_rels = [
        ParsedRelationship(
            from_qualified_name=app_uid,
            rel_type=RelType.IMPORTS,
            to_name="libpkg.func_one",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
        ParsedRelationship(
            from_qualified_name=app_uid,
            rel_type=RelType.IMPORTS,
            to_name="libpkg.func_two",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]
    await graph_client.resolve_imports(proj_app, import_rels)

    # Project B: the real libpkg package with both callables
    await graph_client.merge_package_node(proj_lib, "libpkg", "libpkg", "libpkg/__init__.py")
    lib_entities = [
        ParsedEntity(
            name="mod",
            qualified_name=f"{proj_lib}:libpkg.mod",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path="libpkg/mod.py",
            content_hash="m",
        ),
        ParsedEntity(
            name="func_one",
            qualified_name=f"{proj_lib}:libpkg.mod.func_one",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=1,
            line_end=2,
            file_path="libpkg/mod.py",
            content_hash="f1",
        ),
        ParsedEntity(
            name="func_two",
            qualified_name=f"{proj_lib}:libpkg.mod.func_two",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=4,
            line_end=5,
            file_path="libpkg/mod.py",
            content_hash="f2",
        ),
    ]
    await graph_client.upsert_file_entities(proj_lib, "libpkg/mod.py", lib_entities, [])

    rewired = await graph_client.resolve_cross_project_imports([proj_app, proj_lib])
    assert rewired == 2

    edges = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE} {{project_name: $a}})-[:{RelType.IMPORTS}]->"
        f"(c:{NodeLabel.CALLABLE} {{project_name: $b}}) "
        "RETURN c.name AS name ORDER BY c.name",
        {"a": proj_app, "b": proj_lib},
    )
    assert [e["name"] for e in edges] == ["func_one", "func_two"]

    stubs = await graph_client.execute(
        f"MATCH (n:{NodeLabel.EXTERNAL_SYMBOL} {{project_name: $a}}) RETURN n",
        {"a": proj_app},
    )
    assert len(stubs) == 0


# ---------------------------------------------------------------------------
# CALLS resolution
# ---------------------------------------------------------------------------


async def test_resolve_calls_via_import(graph_client: GraphClient):
    """Module imports a function, calls it → CALLS edge created to imported target."""
    await graph_client.ensure_schema()

    project = "call_imp"

    # Module A defines helper
    fp_utils = "src/utils.py"
    utils_entities = [
        ParsedEntity(
            name="utils",
            qualified_name=f"{project}:src.utils",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp_utils,
            content_hash="u_hash",
        ),
        ParsedEntity(
            name="helper",
            qualified_name=f"{project}:src.utils.helper",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=2,
            line_end=5,
            file_path=fp_utils,
            content_hash="h_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_utils, utils_entities, [])

    # Module B imports helper and has a function that calls it
    fp_app = "src/app.py"
    app_entities = [
        ParsedEntity(
            name="app",
            qualified_name=f"{project}:src.app",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp_app,
            content_hash="a_hash",
        ),
        ParsedEntity(
            name="main",
            qualified_name=f"{project}:src.app.main",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=3,
            line_end=8,
            file_path=fp_app,
            content_hash="m_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_app, app_entities, [])

    # Create IMPORTS edge: app module → helper
    import_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.app",
            rel_type=RelType.IMPORTS,
            to_name="src.utils.helper",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    # Now resolve calls: main() calls helper()
    call_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.app.main",
            rel_type=RelType.CALLS,
            to_name="helper",
        ),
    ]
    await graph_client.resolve_calls(project, call_rels)

    # Verify CALLS edge: main → helper, tagged resolved/import
    records = await graph_client.execute(
        f"MATCH (a:{NodeLabel.CALLABLE})-[r:{RelType.CALLS}]->(b:{NodeLabel.CALLABLE}) "
        "RETURN a.name AS caller, b.name AS callee, r.confidence AS confidence, r.strategy AS strategy",
    )
    assert len(records) == 1
    assert records[0]["caller"] == "main"
    assert records[0]["callee"] == "helper"
    assert records[0]["confidence"] == "resolved"
    assert records[0]["strategy"] == "import"


async def test_resolve_calls_same_class(graph_client: GraphClient):
    """Method calls sibling method → resolves to sibling."""
    await graph_client.ensure_schema()

    project = "call_sib"
    fp = "src/mod.py"

    entities = [
        ParsedEntity(
            name="mod",
            qualified_name=f"{project}:src.mod",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=20,
            file_path=fp,
            content_hash="mod_hash",
        ),
        ParsedEntity(
            name="MyClass",
            qualified_name=f"{project}:src.mod.MyClass",
            label=NodeLabel.TYPE_DEF,
            kind="class",
            line_start=2,
            line_end=18,
            file_path=fp,
            content_hash="cls_hash",
        ),
        ParsedEntity(
            name="process",
            qualified_name=f"{project}:src.mod.MyClass.process",
            label=NodeLabel.CALLABLE,
            kind="method",
            line_start=3,
            line_end=8,
            file_path=fp,
            content_hash="proc_hash",
        ),
        ParsedEntity(
            name="validate",
            qualified_name=f"{project}:src.mod.MyClass.validate",
            label=NodeLabel.CALLABLE,
            kind="method",
            line_start=10,
            line_end=15,
            file_path=fp,
            content_hash="val_hash",
        ),
    ]
    rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:src.mod.MyClass",
        ),
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod.MyClass",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:src.mod.MyClass.process",
        ),
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod.MyClass",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:src.mod.MyClass.validate",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp, entities, rels)

    # process() calls validate()
    call_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod.MyClass.process",
            rel_type=RelType.CALLS,
            to_name="validate",
        ),
    ]
    await graph_client.resolve_calls(project, call_rels)

    records = await graph_client.execute(
        f"MATCH (a:{NodeLabel.CALLABLE})-[:{RelType.CALLS}]->(b:{NodeLabel.CALLABLE}) "
        "RETURN a.name AS caller, b.name AS callee",
    )
    assert len(records) == 1
    assert records[0]["caller"] == "process"
    assert records[0]["callee"] == "validate"


async def test_resolve_calls_constructor(graph_client: GraphClient):
    """Constructor call (bare name is a class, not a function) → resolves to its __init__."""
    await graph_client.ensure_schema()

    project = "call_ctor"
    fp = "src/mod.py"

    entities = [
        ParsedEntity(
            name="mod",
            qualified_name=f"{project}:src.mod",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=20,
            file_path=fp,
            content_hash="mod_hash",
        ),
        ParsedEntity(
            name="Widget",
            qualified_name=f"{project}:src.mod.Widget",
            label=NodeLabel.TYPE_DEF,
            kind="class",
            line_start=2,
            line_end=10,
            file_path=fp,
            content_hash="cls_hash",
        ),
        ParsedEntity(
            name="__init__",
            qualified_name=f"{project}:src.mod.Widget.__init__",
            label=NodeLabel.CALLABLE,
            kind="method",
            line_start=3,
            line_end=5,
            file_path=fp,
            content_hash="init_hash",
        ),
        ParsedEntity(
            name="build",
            qualified_name=f"{project}:src.mod.build",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=12,
            line_end=15,
            file_path=fp,
            content_hash="build_hash",
        ),
    ]
    rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:src.mod.Widget",
        ),
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod.Widget",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:src.mod.Widget.__init__",
        ),
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:src.mod.build",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp, entities, rels)

    # build() calls Widget(...)
    call_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod.build",
            rel_type=RelType.CALLS,
            to_name="Widget",
        ),
    ]
    await graph_client.resolve_calls(project, call_rels)

    records = await graph_client.execute(
        f"MATCH (a:{NodeLabel.CALLABLE})-[:{RelType.CALLS}]->(b:{NodeLabel.CALLABLE}) "
        "RETURN a.name AS caller, b.name AS callee",
    )
    assert len(records) == 1
    assert records[0]["caller"] == "build"
    assert records[0]["callee"] == "__init__"


async def test_resolve_calls_constructor_via_import(graph_client: GraphClient):
    """Constructor call to an imported class → resolves to its __init__, not the TypeDef.

    import_map is shared with USES_TYPE resolution, so an imported class's entry
    points at the TypeDef's own uid — the CALLS strategy must redirect that to the
    TypeDef's __init__ rather than returning a non-Callable uid the edge-creation
    Cypher would silently drop.
    """
    await graph_client.ensure_schema()

    project = "call_ctor_imp"

    fp_widget = "src/widget.py"
    widget_entities = [
        ParsedEntity(
            name="widget",
            qualified_name=f"{project}:src.widget",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp_widget,
            content_hash="w_hash",
        ),
        ParsedEntity(
            name="Widget",
            qualified_name=f"{project}:src.widget.Widget",
            label=NodeLabel.TYPE_DEF,
            kind="class",
            line_start=2,
            line_end=8,
            file_path=fp_widget,
            content_hash="cls_hash",
        ),
        ParsedEntity(
            name="__init__",
            qualified_name=f"{project}:src.widget.Widget.__init__",
            label=NodeLabel.CALLABLE,
            kind="method",
            line_start=3,
            line_end=5,
            file_path=fp_widget,
            content_hash="init_hash",
        ),
    ]
    widget_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.widget",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:src.widget.Widget",
        ),
        ParsedRelationship(
            from_qualified_name=f"{project}:src.widget.Widget",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:src.widget.Widget.__init__",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_widget, widget_entities, widget_rels)

    fp_app = "src/app.py"
    app_entities = [
        ParsedEntity(
            name="app",
            qualified_name=f"{project}:src.app",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp_app,
            content_hash="a_hash",
        ),
        ParsedEntity(
            name="build",
            qualified_name=f"{project}:src.app.build",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=3,
            line_end=8,
            file_path=fp_app,
            content_hash="b_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_app, app_entities, [])

    import_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.app",
            rel_type=RelType.IMPORTS,
            to_name="src.widget.Widget",
            properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
        ),
    ]
    await graph_client.resolve_imports(project, import_rels)

    call_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.app.build",
            rel_type=RelType.CALLS,
            to_name="Widget",
        ),
    ]
    await graph_client.resolve_calls(project, call_rels)

    records = await graph_client.execute(
        f"MATCH (a:{NodeLabel.CALLABLE})-[:{RelType.CALLS}]->(b:{NodeLabel.CALLABLE}) "
        "RETURN a.name AS caller, b.name AS callee",
    )
    assert len(records) == 1
    assert records[0]["caller"] == "build"
    assert records[0]["callee"] == "__init__"


async def test_resolve_calls_unresolved_skipped(graph_client: GraphClient):
    """Call to builtin (e.g. 'print') → no edge created, no crash."""
    await graph_client.ensure_schema()

    project = "call_unres"
    fp = "src/mod.py"

    entities = [
        ParsedEntity(
            name="mod",
            qualified_name=f"{project}:src.mod",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp,
            content_hash="mod_hash",
        ),
        ParsedEntity(
            name="func",
            qualified_name=f"{project}:src.mod.func",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=2,
            line_end=5,
            file_path=fp,
            content_hash="f_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp, entities, [])

    call_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod.func",
            rel_type=RelType.CALLS,
            to_name="print",
        ),
    ]
    await graph_client.resolve_calls(project, call_rels)

    # No CALLS edges should exist
    records = await graph_client.execute(
        f"MATCH ()-[r:{RelType.CALLS}]->() RETURN count(r) AS cnt",
    )
    assert records[0]["cnt"] == 0


async def test_resolve_calls_deduplication(graph_client: GraphClient):
    """Same call from same caller twice → single CALLS edge."""
    await graph_client.ensure_schema()

    project = "call_dedup"
    fp = "src/mod.py"

    entities = [
        ParsedEntity(
            name="mod",
            qualified_name=f"{project}:src.mod",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp,
            content_hash="mod_hash",
        ),
        ParsedEntity(
            name="caller_func",
            qualified_name=f"{project}:src.mod.caller_func",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=2,
            line_end=5,
            file_path=fp,
            content_hash="cf_hash",
        ),
        ParsedEntity(
            name="target_func",
            qualified_name=f"{project}:src.mod.target_func",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=7,
            line_end=10,
            file_path=fp,
            content_hash="tf_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp, entities, [])

    # Two CALLS rels pointing to the same target from same caller
    call_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod.caller_func",
            rel_type=RelType.CALLS,
            to_name="target_func",
        ),
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod.caller_func",
            rel_type=RelType.CALLS,
            to_name="target_func",
        ),
    ]
    await graph_client.resolve_calls(project, call_rels)

    # Only one CALLS edge
    records = await graph_client.execute(
        f"MATCH (a)-[r:{RelType.CALLS}]->(b) RETURN a.name AS caller, b.name AS callee",
    )
    assert len(records) == 1
    assert records[0]["caller"] == "caller_func"
    assert records[0]["callee"] == "target_func"


async def test_resolve_calls_ambiguous_project_wide(graph_client: GraphClient):
    """Bare name matches >1 project-wide candidate → an edge to each, tagged ambiguous (ADR-0014)."""
    await graph_client.ensure_schema()

    project = "call_ambig"

    fp_a = "src/mod_a.py"
    mod_a_entities = [
        ParsedEntity(
            name="mod_a",
            qualified_name=f"{project}:src.mod_a",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp_a,
            content_hash="a_hash",
        ),
        ParsedEntity(
            name="run",
            qualified_name=f"{project}:src.mod_a.run",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=2,
            line_end=5,
            file_path=fp_a,
            content_hash="run_a_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_a, mod_a_entities, [])

    fp_b = "src/mod_b.py"
    mod_b_entities = [
        ParsedEntity(
            name="mod_b",
            qualified_name=f"{project}:src.mod_b",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp_b,
            content_hash="b_hash",
        ),
        ParsedEntity(
            name="run",
            qualified_name=f"{project}:src.mod_b.run",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=2,
            line_end=5,
            file_path=fp_b,
            content_hash="run_b_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_b, mod_b_entities, [])

    fp_c = "src/mod_c.py"
    mod_c_entities = [
        ParsedEntity(
            name="mod_c",
            qualified_name=f"{project}:src.mod_c",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=10,
            file_path=fp_c,
            content_hash="c_hash",
        ),
        ParsedEntity(
            name="caller",
            qualified_name=f"{project}:src.mod_c.caller",
            label=NodeLabel.CALLABLE,
            kind="function",
            line_start=2,
            line_end=5,
            file_path=fp_c,
            content_hash="caller_hash",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp_c, mod_c_entities, [])

    # caller() calls run() — no import, no shared class/file with either candidate.
    call_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.mod_c.caller",
            rel_type=RelType.CALLS,
            to_name="run",
        ),
    ]
    await graph_client.resolve_calls(project, call_rels)

    records = await graph_client.execute(
        f"MATCH (a:{NodeLabel.CALLABLE})-[r:{RelType.CALLS}]->(b:{NodeLabel.CALLABLE}) "
        "RETURN b.name AS callee, b.file_path AS callee_fp, r.confidence AS confidence, r.strategy AS strategy",
    )
    assert len(records) == 2
    callee_fps = {r["callee_fp"] for r in records}
    assert callee_fps == {fp_a, fp_b}
    for record in records:
        assert record["callee"] == "run"
        assert record["confidence"] == "ambiguous"
        assert record["strategy"] == "project_wide"


# ---------------------------------------------------------------------------
# CALLS edge weighting (amends ADR-0014)
# ---------------------------------------------------------------------------


async def _calls_props(graph_client: GraphClient, project: str) -> list[dict]:
    """Every CALLS edge in *project* with the five properties resolve_calls writes."""
    return await graph_client.execute(
        f"MATCH (a:{NodeLabel.CALLABLE} {{project_name: $p}})-[r:{RelType.CALLS}]->(b:{NodeLabel.CALLABLE}) "
        "RETURN a.name AS caller, b.name AS callee, b.file_path AS callee_fp, "
        "r.confidence AS confidence, r.strategy AS strategy, r.candidate_count AS candidate_count, "
        "r.from_test AS from_test, r.weight AS weight",
        {"p": project},
    )


async def test_resolve_calls_writes_a_numeric_positive_weight(graph_client: GraphClient):
    """The weight MUST arrive as a real number, not a string.

    MAGE's GetNumericProperty silently falls back to 1.0 for a missing or
    non-numeric property, so a string weight would make weighted Leiden
    indistinguishable from the unweighted call it replaced — no error, no
    warning, byte-identical output. Assert the driver hands back a Python
    float/int (Bolt preserves the Cypher type) and that it is strictly
    positive, since Leiden divides gamma by the sum of weights.
    """
    await graph_client.ensure_schema()
    project = "call_weight"
    fp = "src/mod.py"

    entities = [
        _make_entity(project, "caller", fp, content_hash="c1"),
        _make_entity(project, "helper", fp, line_start=10, line_end=15, content_hash="h1"),
    ]
    await graph_client.upsert_file_entities(project, fp, entities, [])
    await graph_client.resolve_calls(
        project,
        [ParsedRelationship(from_qualified_name=f"{project}:src.mod.caller", rel_type=RelType.CALLS, to_name="helper")],
    )

    records = await _calls_props(graph_client, project)

    assert len(records) == 1
    weight = records[0]["weight"]
    assert isinstance(weight, int | float), f"weight is {type(weight)}, not numeric — MAGE would read it as 1.0"
    assert not isinstance(weight, bool)
    assert weight > 0
    assert weight == 1.0
    assert records[0]["candidate_count"] == 1
    assert records[0]["from_test"] is False
    assert records[0]["confidence"] == "resolved"


async def test_resolve_calls_ambiguous_edges_split_the_weight(graph_client: GraphClient):
    """Two candidates → candidate_count 2 on each edge and half the weight."""
    await graph_client.ensure_schema()
    project = "call_weight_ambig"

    for mod in ("a", "b"):
        await graph_client.upsert_file_entities(
            project,
            f"src/mod_{mod}.py",
            [_make_entity(project, "run", f"src/mod_{mod}.py", content_hash=f"run_{mod}")],
            [],
        )
    await graph_client.upsert_file_entities(
        project, "src/mod_c.py", [_make_entity(project, "caller", "src/mod_c.py", content_hash="c")], []
    )

    await graph_client.resolve_calls(
        project,
        [ParsedRelationship(from_qualified_name=f"{project}:src.mod_c.caller", rel_type=RelType.CALLS, to_name="run")],
    )

    records = await _calls_props(graph_client, project)

    assert len(records) == 2
    for record in records:
        assert record["candidate_count"] == 2
        assert record["weight"] == 0.5
        assert record["confidence"] == "ambiguous"


async def test_resolve_calls_flags_and_damps_test_callers(graph_client: GraphClient):
    """A caller under tests/ is tagged from_test and its edge is damped below a
    production call's — that ordering is what makes blast_radius rank production
    impact first."""
    await graph_client.ensure_schema()
    project = "call_weight_test"

    await graph_client.upsert_file_entities(
        project, "src/mod.py", [_make_entity(project, "helper", "src/mod.py", content_hash="h")], []
    )
    await graph_client.upsert_file_entities(
        project,
        "tests/check_mod.py",
        [_make_entity(project, "exercise", "tests/check_mod.py", content_hash="t")],
        [],
    )

    await graph_client.resolve_calls(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:tests.check_mod.exercise",
                rel_type=RelType.CALLS,
                to_name="helper",
            )
        ],
    )

    records = await _calls_props(graph_client, project)

    assert len(records) == 1
    assert records[0]["from_test"] is True
    assert records[0]["candidate_count"] == 1
    assert 0 < records[0]["weight"] < 1.0


async def _weighted_call_graph(graph_client: GraphClient, project: str) -> None:
    """Four callables and two equal-length routes a -> d.

    ``a -> b -> d`` is fully resolved production; ``a -> c -> d`` is ambiguous
    and test-provenance. Edges are written directly rather than through
    resolve_calls so the weights under test are exact.
    """
    fp = "src/mod.py"
    entities = [
        _make_entity(project, name, fp, line_start=i * 10, line_end=i * 10 + 5, content_hash=name)
        for i, name in enumerate(("a", "b", "c", "d"))
    ]
    await graph_client.upsert_file_entities(project, fp, entities, [])

    async def link(src: str, dst: str, weight: float, *, confidence: str, from_test: bool) -> None:
        await graph_client.execute_write(
            f"MATCH (x:{NodeLabel.CALLABLE} {{uid: $f}}), (y:{NodeLabel.CALLABLE} {{uid: $t}}) "
            f"MERGE (x)-[e:{RelType.CALLS}]->(y) SET e += $props",
            {
                "f": f"{project}:src.mod.{src}",
                "t": f"{project}:src.mod.{dst}",
                "props": {"weight": weight, "confidence": confidence, "from_test": from_test, "strategy": "test"},
            },
        )

    await link("a", "b", 1.0, confidence="resolved", from_test=False)
    await link("b", "d", 1.0, confidence="resolved", from_test=False)
    await link("a", "c", 0.25, confidence="ambiguous", from_test=True)
    await link("c", "d", 0.25, confidence="ambiguous", from_test=True)


async def test_trace_path_prefers_the_higher_weight_route_among_equal_length_paths(graph_client: GraphClient):
    """Both routes are two hops; the all-resolved production one must win."""
    await graph_client.ensure_schema()
    project = "trace_weight"
    await _weighted_call_graph(graph_client, project)

    result = await graph_client.trace_path_between(
        f"{project}:src.mod.a", f"{project}:src.mod.d", 4, (RelType.CALLS.value,), view=View()
    )

    assert result["found"] is True
    assert result["hop_count"] == 2
    assert [hop["to"]["name"] for hop in result["hops"]] == ["b", "d"]
    assert result["path_weight"] == 1.0
    assert result["hops"][0]["weight"] == 1.0
    assert result["hops"][0]["from_test"] is False


async def test_blast_radius_scores_paths_and_flags_test_only_callers(graph_client: GraphClient):
    """confidence_score is the best path's weight product; test_only means no
    test-free path reaches the entity."""
    await graph_client.ensure_schema()
    project = "blast_weight"
    await _weighted_call_graph(graph_client, project)

    entries = {
        e["uid"]: e
        for e in await graph_client.compute_blast_radius(
            f"{project}:src.mod.d", "in", (RelType.CALLS.value,), 3, view=View()
        )
    }

    prod = entries[f"{project}:src.mod.b"]
    test_caller = entries[f"{project}:src.mod.c"]
    upstream = entries[f"{project}:src.mod.a"]

    assert prod["min_depth"] == 1
    assert prod["confidence_score"] == 1.0
    assert prod["test_only"] is False
    assert prod["ambiguous_only"] is False

    assert test_caller["min_depth"] == 1
    assert test_caller["confidence_score"] == 0.25
    assert test_caller["test_only"] is True
    assert test_caller["ambiguous_only"] is True

    # Reachable both ways; the production route is the better-scoring one, so it
    # is neither test_only nor ambiguous_only despite the a -> c -> d route.
    assert upstream["min_depth"] == 2
    assert upstream["confidence_score"] == 1.0
    assert upstream["test_only"] is False
    assert upstream["ambiguous_only"] is False


async def test_weighted_leiden_projects_numeric_calls_weights(graph_client: GraphClient):
    """Weighted Leiden cannot be validated by "the query succeeded".

    MAGE's GetNumericProperty falls through to 1.0 for a missing property AND
    for any non-numeric type, with no error and no warning — so pointing
    ``weight_property`` at a typo, or at the *string* ``confidence``, produces a
    clean run whose output is byte-identical to the unweighted call it was
    supposed to replace. This asserts the thing that actually distinguishes the
    two: the edges the projection spans carry a numeric, strictly-positive
    weight. The partition itself is not asserted — Leiden is documented as
    non-deterministic, so a single before/after comparison cannot separate a
    real weighting effect from run-to-run variance.

    Lives here rather than with the other analysis tests because what is under
    test is whether Memgraph/MAGE can read the weights this layer writes.
    """
    await graph_client.ensure_schema()
    project = "leiden_weight"
    await _weighted_call_graph(graph_client, project)

    rows = await graph_client.execute(
        f"MATCH (a {{project_name: $p}})-[r:{RelType.CALLS}]->(b {{project_name: $p}}) RETURN r.weight AS w",
        {"p": project},
    )

    assert rows, "no CALLS edges were projected — the weight assertion would be vacuous"
    for row in rows:
        weight = row["w"]
        assert isinstance(weight, int | float), f"weight is {type(weight)} — MAGE would silently read it as 1.0"
        assert not isinstance(weight, bool)
        assert weight > 0

    result = await _analyze_communities(graph_client, project, "", 10, view=View.base([project]))

    assert "error" not in result, result.get("error")
    assert result["analysis"] == "communities"


# ---------------------------------------------------------------------------
# IMPLEMENTS resolution (bare names vs uids)
# ---------------------------------------------------------------------------


async def _count_implements(graph_client: GraphClient, project: str, impl_name: str, iface_name: str) -> int:
    """Count (:TypeDef {impl_name})-[:IMPLEMENTS]->(:TypeDef {iface_name}) edges in *project*."""
    records = await graph_client.execute(
        f"MATCH (a:{NodeLabel.TYPE_DEF} {{project_name: $p, name: $impl}})-[:{RelType.IMPLEMENTS}]->"
        f"(b:{NodeLabel.TYPE_DEF} {{project_name: $p, name: $iface}}) RETURN count(*) AS cnt",
        {"p": project, "impl": impl_name, "iface": iface_name},
    )
    return records[0]["cnt"]


async def test_implements_bare_name_resolved(graph_client: GraphClient):
    """Parser-emitted bare-name IMPLEMENTS resolves to the same-project TypeDef by name."""
    await graph_client.ensure_schema()

    project = "impl_bare"
    fp = "src/log.py"
    entities = [
        _make_entity(project, "Logger", fp, label=NodeLabel.TYPE_DEF, kind="interface", content_hash="ifc"),
        _make_entity(
            project,
            "FileLogger",
            fp,
            label=NodeLabel.TYPE_DEF,
            kind="class",
            line_start=6,
            line_end=10,
            content_hash="cls",
        ),
    ]
    rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.log.FileLogger",
            rel_type=RelType.IMPLEMENTS,
            to_name="Logger",
        ),
    ]
    await graph_client.upsert_file_entities(project, fp, entities, rels)

    assert await _count_implements(graph_client, project, "FileLogger", "Logger") == 1


async def test_implements_bare_name_cross_file(graph_client: GraphClient):
    """IMPLEMENTS resolves across files — the interface lives in another module."""
    await graph_client.ensure_schema()

    project = "impl_xfile"
    iface = _make_entity(
        project, "Logger", "src/contracts.py", label=NodeLabel.TYPE_DEF, kind="interface", content_hash="i"
    )
    await graph_client.upsert_file_entities(project, "src/contracts.py", [iface], [])

    impl = _make_entity(
        project, "FileLogger", "src/service.py", label=NodeLabel.TYPE_DEF, kind="class", content_hash="c"
    )
    rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.service.FileLogger",
            rel_type=RelType.IMPLEMENTS,
            to_name="Logger",
        ),
    ]
    await graph_client.upsert_file_entities(project, "src/service.py", [impl], rels)

    assert await _count_implements(graph_client, project, "FileLogger", "Logger") == 1


async def test_implements_ambiguous_name_fans_out(graph_client: GraphClient):
    """Ambiguous names fan out to all same-project matches; other projects get no edge."""
    await graph_client.ensure_schema()

    project = "impl_fan"
    for fp in ("src/log_a.py", "src/log_b.py"):
        iface = _make_entity(project, "Logger", fp, label=NodeLabel.TYPE_DEF, kind="interface", content_hash=f"i_{fp}")
        await graph_client.upsert_file_entities(project, fp, [iface], [])

    # Same-named TypeDef in a DIFFERENT project must not receive an edge
    other = "impl_fan_other"
    other_iface = _make_entity(
        other, "Logger", "src/log.py", label=NodeLabel.TYPE_DEF, kind="interface", content_hash="oi"
    )
    await graph_client.upsert_file_entities(other, "src/log.py", [other_iface], [])

    impl = _make_entity(project, "FileLogger", "src/svc.py", label=NodeLabel.TYPE_DEF, kind="class", content_hash="c")
    rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.svc.FileLogger",
            rel_type=RelType.IMPLEMENTS,
            to_name="Logger",
        ),
    ]
    await graph_client.upsert_file_entities(project, "src/svc.py", [impl], rels)

    assert await _count_implements(graph_client, project, "FileLogger", "Logger") == 2

    cross = await graph_client.execute(
        f"MATCH (:{NodeLabel.TYPE_DEF} {{project_name: $p}})-[:{RelType.IMPLEMENTS}]->"
        f"(b:{NodeLabel.TYPE_DEF} {{project_name: $o}}) RETURN count(*) AS cnt",
        {"p": project, "o": other},
    )
    assert cross[0]["cnt"] == 0


async def test_implements_unresolved_name_no_edge_no_error(graph_client: GraphClient):
    """Behavior pin: unresolvable interface names (external/stdlib) silently create no edge."""
    await graph_client.ensure_schema()

    project = "impl_unres"
    impl = _make_entity(project, "Task", "src/task.py", label=NodeLabel.TYPE_DEF, kind="class", content_hash="t")
    rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.task.Task",
            rel_type=RelType.IMPLEMENTS,
            to_name="Runnable",
        ),
    ]
    await graph_client.upsert_file_entities(project, "src/task.py", [impl], rels)

    records = await graph_client.execute(f"MATCH ()-[r:{RelType.IMPLEMENTS}]->() RETURN count(r) AS cnt")
    assert records[0]["cnt"] == 0


async def test_implements_uid_shape_detector_path_unbroken(graph_client: GraphClient):
    """uid-shaped IMPLEMENTS (detector-emitted, Callable→Callable) still flows through the uid path."""
    await graph_client.ensure_schema()

    project = "impl_uid"
    base = ParsedEntity(
        name="save",
        qualified_name=f"{project}:src.base.Base.save",
        label=NodeLabel.CALLABLE,
        kind="method",
        line_start=2,
        line_end=4,
        file_path="src/base.py",
        content_hash="b",
    )
    await graph_client.upsert_file_entities(project, "src/base.py", [base], [])

    child = ParsedEntity(
        name="save",
        qualified_name=f"{project}:src.app.Child.save",
        label=NodeLabel.CALLABLE,
        kind="method",
        line_start=2,
        line_end=4,
        file_path="src/app.py",
        content_hash="c",
    )
    rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:src.app.Child.save",
            rel_type=RelType.IMPLEMENTS,
            to_name=f"{project}:src.base.Base.save",
        ),
    ]
    await graph_client.upsert_file_entities(project, "src/app.py", [child], rels)

    records = await graph_client.execute(
        f"MATCH (a:{NodeLabel.CALLABLE} {{uid: $c}})-[:{RelType.IMPLEMENTS}]->(b:{NodeLabel.CALLABLE} {{uid: $b}}) "
        "RETURN count(*) AS cnt",
        {"c": f"{project}:src.app.Child.save", "b": f"{project}:src.base.Base.save"},
    )
    assert records[0]["cnt"] == 1


async def _parse_upsert_count_implements(
    graph_client: GraphClient,
    project: str,
    path: str,
    source: bytes,
    impl_name: str,
    iface_name: str,
) -> int:
    """Parse a real source file, upsert it, and count the resulting IMPLEMENTS edges."""
    parsed = parse_file(path, source, project)
    assert parsed is not None
    await graph_client.upsert_file_entities(project, path, parsed.entities, parsed.relationships)
    return await _count_implements(graph_client, project, impl_name, iface_name)


async def test_implements_e2e_typescript(graph_client: GraphClient):
    pytest.importorskip("tree_sitter_typescript")
    await graph_client.ensure_schema()
    cnt = await _parse_upsert_count_implements(
        graph_client,
        "impl_e2e_ts",
        "src/logger.ts",
        b"interface Logger { log(msg: string): void }\nclass FileLogger implements Logger { log(msg: string) {} }\n",
        "FileLogger",
        "Logger",
    )
    assert cnt == 1


async def test_implements_e2e_java(graph_client: GraphClient):
    pytest.importorskip("tree_sitter_java")
    await graph_client.ensure_schema()
    cnt = await _parse_upsert_count_implements(
        graph_client,
        "impl_e2e_java",
        "src/Example.java",
        b"interface PaymentHandler {}\npublic class OrderService implements PaymentHandler {}\n",
        "OrderService",
        "PaymentHandler",
    )
    assert cnt == 1


async def test_implements_e2e_csharp(graph_client: GraphClient):
    pytest.importorskip("tree_sitter_c_sharp")
    await graph_client.ensure_schema()
    cnt = await _parse_upsert_count_implements(
        graph_client,
        "impl_e2e_cs",
        "src/Example.cs",
        b"public interface IStore {}\npublic class Store : IStore {}\n",
        "Store",
        "IStore",
    )
    assert cnt == 1


async def test_implements_e2e_php(graph_client: GraphClient):
    pytest.importorskip("tree_sitter_php")
    await graph_client.ensure_schema()
    cnt = await _parse_upsert_count_implements(
        graph_client,
        "impl_e2e_php",
        "src/example.php",
        b"<?php\ninterface Cacheable {}\nclass User implements Cacheable {}\n",
        "User",
        "Cacheable",
    )
    assert cnt == 1


async def test_implements_e2e_rust(graph_client: GraphClient):
    pytest.importorskip("tree_sitter_rust")
    await graph_client.ensure_schema()
    cnt = await _parse_upsert_count_implements(
        graph_client,
        "impl_e2e_rust",
        "src/example.rs",
        b"struct Foo;\ntrait Bar {}\nimpl Bar for Foo {}\n",
        "Foo",
        "Bar",
    )
    assert cnt == 1


# ---------------------------------------------------------------------------
# Member DEFINES resolution (cross-file parent types)
# ---------------------------------------------------------------------------


def _module_entity(project: str, module_qn: str, fp: str) -> ParsedEntity:
    """Helper: a Module entity for member-DEFINES tests."""
    return ParsedEntity(
        name=module_qn.rsplit(".", 1)[-1],
        qualified_name=f"{project}:{module_qn}",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=20,
        file_path=fp,
        content_hash=f"mod_{module_qn}",
    )


def _typedef_entity(project: str, module_qn: str, name: str, fp: str) -> ParsedEntity:
    """Helper: a TypeDef entity for member-DEFINES tests."""
    return ParsedEntity(
        name=name,
        qualified_name=f"{project}:{module_qn}.{name}",
        label=NodeLabel.TYPE_DEF,
        kind="struct",
        line_start=2,
        line_end=5,
        file_path=fp,
        content_hash=f"td_{module_qn}.{name}",
    )


def _method_entity(project: str, qualified_name: str, name: str, fp: str) -> ParsedEntity:
    """Helper: a method Callable entity for member-DEFINES tests."""
    return ParsedEntity(
        name=name,
        qualified_name=qualified_name,
        label=NodeLabel.CALLABLE,
        kind="method",
        line_start=3,
        line_end=8,
        file_path=fp,
        content_hash=f"c_{qualified_name}",
    )


async def test_resolve_member_defines_cross_file(graph_client: GraphClient):
    """A Go-style method attaches to its receiver TypeDef declared in another same-package file."""
    await graph_client.ensure_schema()

    project = "member_x"

    server_entities = [
        _module_entity(project, "pkg.server", "pkg/server.go"),
        _typedef_entity(project, "pkg.server", "Server", "pkg/server.go"),
    ]
    await graph_client.upsert_file_entities(project, "pkg/server.go", server_entities, [])

    member_uid = f"{project}:pkg.routes.Server.Routes"
    routes_entities = [
        _module_entity(project, "pkg.routes", "pkg/routes.go"),
        _method_entity(project, member_uid, "Routes", "pkg/routes.go"),
    ]
    await graph_client.upsert_file_entities(project, "pkg/routes.go", routes_entities, [])

    member_rel = ParsedRelationship(
        from_qualified_name=f"{project}:pkg.routes",
        rel_type=RelType.DEFINES,
        to_name=member_uid,
        properties={"parent_type_name": "Server", "parent_scope": "package"},
    )
    await graph_client.resolve_member_defines(project, [member_rel])

    type_edges = await graph_client.execute(
        f"MATCH (t:{NodeLabel.TYPE_DEF} {{uid: $t}})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"t": f"{project}:pkg.server.Server", "m": member_uid},
    )
    assert type_edges[0]["cnt"] == 1

    module_edges = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"m": member_uid},
    )
    assert module_edges[0]["cnt"] == 0


async def test_resolve_member_defines_project_wide_unique(graph_client: GraphClient):
    """C++ header/impl split: a project-wide unique TypeDef wins when no parent_scope restricts it."""
    await graph_client.ensure_schema()

    project = "member_cpp"

    header_entities = [
        _module_entity(project, "include.widget", "include/widget.hpp"),
        _typedef_entity(project, "include.widget", "Widget", "include/widget.hpp"),
    ]
    await graph_client.upsert_file_entities(project, "include/widget.hpp", header_entities, [])

    member_uid = f"{project}:src.widget.Widget.draw"
    impl_entities = [
        _module_entity(project, "src.widget", "src/widget.cpp"),
        _method_entity(project, member_uid, "draw", "src/widget.cpp"),
    ]
    await graph_client.upsert_file_entities(project, "src/widget.cpp", impl_entities, [])

    member_rel = ParsedRelationship(
        from_qualified_name=f"{project}:src.widget",
        rel_type=RelType.DEFINES,
        to_name=member_uid,
        properties={"parent_type_name": "Widget"},
    )
    await graph_client.resolve_member_defines(project, [member_rel])

    type_edges = await graph_client.execute(
        f"MATCH (t:{NodeLabel.TYPE_DEF} {{uid: $t}})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"t": f"{project}:include.widget.Widget", "m": member_uid},
    )
    assert type_edges[0]["cnt"] == 1


async def test_resolve_member_defines_ambiguous_falls_back_to_module(graph_client: GraphClient):
    """Ambiguous parent names produce a Module fallback edge, never a guessed type edge."""
    await graph_client.ensure_schema()

    project = "member_amb"

    # Two same-named 'Server' TypeDefs in different directories + a unique 'Router' in a/
    a_entities = [
        _module_entity(project, "a.x", "a/x.cpp"),
        _typedef_entity(project, "a.x", "Server", "a/x.cpp"),
        _typedef_entity(project, "a.x", "Router", "a/x.cpp"),
    ]
    await graph_client.upsert_file_entities(project, "a/x.cpp", a_entities, [])
    b_entities = [
        _module_entity(project, "b.y", "b/y.cpp"),
        _typedef_entity(project, "b.y", "Server", "b/y.cpp"),
    ]
    await graph_client.upsert_file_entities(project, "b/y.cpp", b_entities, [])

    member_uid = f"{project}:c.z.Server.draw"
    member2_uid = f"{project}:c.z.Router.route"
    c_entities = [
        _module_entity(project, "c.z", "c/z.cpp"),
        _method_entity(project, member_uid, "draw", "c/z.cpp"),
        _method_entity(project, member2_uid, "route", "c/z.cpp"),
    ]
    await graph_client.upsert_file_entities(project, "c/z.cpp", c_entities, [])

    rels = [
        # Ambiguous project-wide (two Servers) — must fall back to the module
        ParsedRelationship(
            from_qualified_name=f"{project}:c.z",
            rel_type=RelType.DEFINES,
            to_name=member_uid,
            properties={"parent_type_name": "Server"},
        ),
        # Unique project-wide but parent_scope='package' forbids cross-directory guessing
        ParsedRelationship(
            from_qualified_name=f"{project}:c.z",
            rel_type=RelType.DEFINES,
            to_name=member2_uid,
            properties={"parent_type_name": "Router", "parent_scope": "package"},
        ),
    ]
    await graph_client.resolve_member_defines(project, rels)

    for uid in (member_uid, member2_uid):
        type_edges = await graph_client.execute(
            f"MATCH (:{NodeLabel.TYPE_DEF})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
            {"m": uid},
        )
        assert type_edges[0]["cnt"] == 0

        module_edges = await graph_client.execute(
            f"MATCH (m:{NodeLabel.MODULE} {{uid: $mod}})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
            {"mod": f"{project}:c.z", "m": uid},
        )
        assert module_edges[0]["cnt"] == 1


async def test_resolve_member_defines_same_dir_wins(graph_client: GraphClient):
    """The same-directory rung beats project-wide ambiguity (Go package rule)."""
    await graph_client.ensure_schema()

    project = "member_dir"

    pkg_entities = [
        _module_entity(project, "pkg.a", "pkg/a.go"),
        _typedef_entity(project, "pkg.a", "Server", "pkg/a.go"),
    ]
    await graph_client.upsert_file_entities(project, "pkg/a.go", pkg_entities, [])
    other_entities = [
        _module_entity(project, "other.b", "other/b.go"),
        _typedef_entity(project, "other.b", "Server", "other/b.go"),
    ]
    await graph_client.upsert_file_entities(project, "other/b.go", other_entities, [])

    member_uid = f"{project}:pkg.c.Server.Handle"
    c_entities = [
        _module_entity(project, "pkg.c", "pkg/c.go"),
        _method_entity(project, member_uid, "Handle", "pkg/c.go"),
    ]
    await graph_client.upsert_file_entities(project, "pkg/c.go", c_entities, [])

    member_rel = ParsedRelationship(
        from_qualified_name=f"{project}:pkg.c",
        rel_type=RelType.DEFINES,
        to_name=member_uid,
        properties={"parent_type_name": "Server", "parent_scope": "package"},
    )
    await graph_client.resolve_member_defines(project, [member_rel])

    same_dir = await graph_client.execute(
        f"MATCH (t:{NodeLabel.TYPE_DEF} {{uid: $t}})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"t": f"{project}:pkg.a.Server", "m": member_uid},
    )
    assert same_dir[0]["cnt"] == 1

    other_dir = await graph_client.execute(
        f"MATCH (t:{NodeLabel.TYPE_DEF} {{uid: $t}})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"t": f"{project}:other.b.Server", "m": member_uid},
    )
    assert other_dir[0]["cnt"] == 0

    module_edges = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"m": member_uid},
    )
    assert module_edges[0]["cnt"] == 0


async def test_member_defines_survives_parent_file_reupsert(graph_client: GraphClient):
    """Re-upserting the parent type's file must not destroy resolved cross-file member edges."""
    await graph_client.ensure_schema()

    project = "member_reup"

    server_td = _typedef_entity(project, "pkg.server", "Server", "pkg/server.go")
    server_entities = [_module_entity(project, "pkg.server", "pkg/server.go"), server_td]
    server_rels = [
        ParsedRelationship(
            from_qualified_name=f"{project}:pkg.server",
            rel_type=RelType.DEFINES,
            to_name=f"{project}:pkg.server.Server",
        )
    ]
    await graph_client.upsert_file_entities(project, "pkg/server.go", server_entities, server_rels)

    member_uid = f"{project}:pkg.routes.Server.Routes"
    routes_entities = [
        _module_entity(project, "pkg.routes", "pkg/routes.go"),
        _method_entity(project, member_uid, "Routes", "pkg/routes.go"),
    ]
    await graph_client.upsert_file_entities(project, "pkg/routes.go", routes_entities, [])

    member_rel = ParsedRelationship(
        from_qualified_name=f"{project}:pkg.routes",
        rel_type=RelType.DEFINES,
        to_name=member_uid,
        properties={"parent_type_name": "Server", "parent_scope": "package"},
    )
    await graph_client.resolve_member_defines(project, [member_rel])

    # Edit server.go (content change) and re-upsert: the file-scoped rel delete
    # must preserve the cross-file member edge it did not create.
    server_entities_v2 = [
        _module_entity(project, "pkg.server", "pkg/server.go"),
        replace(server_td, content_hash="td_v2"),
    ]
    await graph_client.upsert_file_entities(project, "pkg/server.go", server_entities_v2, server_rels)

    type_edges = await graph_client.execute(
        f"MATCH (t:{NodeLabel.TYPE_DEF} {{uid: $t}})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"t": f"{project}:pkg.server.Server", "m": member_uid},
    )
    assert type_edges[0]["cnt"] == 1

    # The type file's own same-file DEFINES edge is recreated normally
    own_edges = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE} {{uid: $mod}})-[:{RelType.DEFINES}]->(t {{uid: $t}}) RETURN count(*) AS cnt",
        {"mod": f"{project}:pkg.server", "t": f"{project}:pkg.server.Server"},
    )
    assert own_edges[0]["cnt"] == 1


async def test_resolve_member_defines_rerun_replaces_stale_parent(graph_client: GraphClient):
    """Re-resolution is authoritative: a previously-resolved type edge is dropped on fallback."""
    await graph_client.ensure_schema()

    project = "member_stale"

    a_entities = [_module_entity(project, "a.x", "a/x.cpp"), _typedef_entity(project, "a.x", "Widget", "a/x.cpp")]
    await graph_client.upsert_file_entities(project, "a/x.cpp", a_entities, [])

    member_uid = f"{project}:c.z.Widget.draw"
    c_entities = [_module_entity(project, "c.z", "c/z.cpp"), _method_entity(project, member_uid, "draw", "c/z.cpp")]
    await graph_client.upsert_file_entities(project, "c/z.cpp", c_entities, [])

    member_rel = ParsedRelationship(
        from_qualified_name=f"{project}:c.z",
        rel_type=RelType.DEFINES,
        to_name=member_uid,
        properties={"parent_type_name": "Widget"},
    )
    # First pass: project-wide unique — resolves to a/x.cpp's Widget
    await graph_client.resolve_member_defines(project, [member_rel])

    # A second same-named TypeDef appears — re-resolution becomes ambiguous
    b_entities = [_module_entity(project, "b.y", "b/y.cpp"), _typedef_entity(project, "b.y", "Widget", "b/y.cpp")]
    await graph_client.upsert_file_entities(project, "b/y.cpp", b_entities, [])
    await graph_client.resolve_member_defines(project, [member_rel])

    type_edges = await graph_client.execute(
        f"MATCH (:{NodeLabel.TYPE_DEF})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"m": member_uid},
    )
    assert type_edges[0]["cnt"] == 0

    module_edges = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE} {{uid: $mod}})-[:{RelType.DEFINES}]->(c {{uid: $m}}) RETURN count(*) AS cnt",
        {"mod": f"{project}:c.z", "m": member_uid},
    )
    assert module_edges[0]["cnt"] == 1


# ---------------------------------------------------------------------------
# Query timeout
# ---------------------------------------------------------------------------


async def test_execute_raises_query_timeout(graph_client: GraphClient):
    """Setting an impossibly short timeout triggers QueryTimeoutError."""
    graph_client._query_timeout_s = 0.0001
    with pytest.raises(QueryTimeoutError):
        await graph_client.execute("RETURN 1 AS n")


async def test_execute_write_raises_query_timeout(graph_client: GraphClient):
    """Setting an impossibly short write timeout triggers QueryTimeoutError."""
    original = graph_client._write_timeout_s
    graph_client._write_timeout_s = 0.0001
    try:
        with pytest.raises(QueryTimeoutError):
            await graph_client.execute_write("CREATE (n:_Tmp {x: 1})")
    finally:
        graph_client._write_timeout_s = original


# ---------------------------------------------------------------------------
# Overload uids (S6)
# ---------------------------------------------------------------------------


async def test_upsert_java_overloads_creates_distinct_nodes(graph_client: GraphClient):
    """S6 e2e: Java overloads survive upsert as distinct Callable nodes.

    Before the parser fix both overloads shared one qualified_name and
    ``_classify_file``'s qn-keyed dicts collapsed them to a single node.
    """
    pytest.importorskip("tree_sitter_java")
    await graph_client.ensure_schema()

    project = "test_ovl_java"
    path = "src/Example.java"
    source = (
        b"class A {\n"
        b"    void process(Order o) { helperOne(); }\n"
        b"    void process(java.util.List<Order> os, String... rest) { helperTwo(); }\n"
        b"}\n"
    )
    parsed = parse_file(path, source, project)
    assert parsed is not None
    await graph_client.upsert_file_entities(project, path, parsed.entities, parsed.relationships)

    records = await graph_client.execute(
        f"MATCH (c:{NodeLabel.CALLABLE} {{project_name: $p, name: 'process'}}) RETURN c.uid AS uid",
        {"p": project},
    )
    uids = {r["uid"] for r in records}
    assert len(records) == 2
    assert uids == {
        f"{project}:Example.A.process(Order)",
        f"{project}:Example.A.process(List<Order>,String[])",
    }

    defines = await graph_client.execute(
        f"MATCH (:{NodeLabel.TYPE_DEF} {{project_name: $p, name: 'A'}})-[:{RelType.DEFINES}]->"
        f"(c:{NodeLabel.CALLABLE}) RETURN c.uid AS uid",
        {"p": project},
    )
    assert uids <= {r["uid"] for r in defines}


# ---------------------------------------------------------------------------
# Deletion — foreign inbound edges and Package file_hash staleness
# ---------------------------------------------------------------------------


async def test_delete_file_entities_clears_package_file_hash(graph_client: GraphClient):
    """Deleting a file's entities also clears its surviving Package node's
    stale file_hash (client.py:638) — otherwise an identically re-created
    __init__.py is silently skipped forever by the AST consumer's hash gate.

    Since ATL-151 the same is true of ``rels_hash``, and for a sharper reason: this
    delete has just destroyed the very edges that fingerprint describes, so a surviving
    value is not merely stale but actively wrong. Both gate properties are asserted
    here because production clears them in one statement — a test that checked only one
    would go green on a change that half-reverted it.
    """
    await graph_client.ensure_schema()
    project = "pkgdel1"
    fp = "src/pkg/__init__.py"

    # Package node for __init__.py (created by orchestrator/parser), carrying
    # a stored file_hash from the last successful parse.
    await graph_client.merge_package_node(project, "src.pkg", "pkg", fp)
    await graph_client.execute_write(
        f"MATCH (n:{NodeLabel.PACKAGE} {{project_name: $p, file_path: $f}}) "
        "SET n.file_hash = 'stale_hash', n.rels_hash = 'stale_rels'",
        {"p": project, "f": fp},
    )

    # A Callable defined in the same __init__.py.
    entity = _make_entity(project, "helper", fp, content_hash="c1")
    await graph_client.upsert_file_entities(project, fp, [entity], [])

    deleted = await graph_client.delete_file_entities(project, fp)
    assert "src.pkg.__init__.helper" in deleted

    # The Package node itself must survive (the directory hierarchy still
    # needs it) but its stale file_hash must be cleared.
    pkg = await graph_client.execute(
        f"MATCH (n:{NodeLabel.PACKAGE} {{project_name: $p, file_path: $f}}) RETURN n.file_hash AS fh",
        {"p": project, "f": fp},
    )
    assert len(pkg) == 1
    assert pkg[0]["fh"] is None

    # The hash gate must see this file as unseen, so a re-created __init__.py
    # with identical content is reprocessed instead of silently skipped.
    hashes = await graph_client.get_batch_file_hashes(project, [fp])
    assert hashes[fp] is None
    assert (await graph_client.get_batch_rels_hashes(project, [fp]))[fp] is None


async def test_recreate_relationships_package_defines_no_duplicate(graph_client: GraphClient):
    """Re-indexing __init__.py must not accumulate duplicate DEFINES edges
    from its Package-labeled module entity (client.py:1992) — the relationship
    delete phase excludes Package-sourced rels, so the create phase must MERGE
    rather than CREATE to stay idempotent across re-indexes.
    """
    await graph_client.ensure_schema()
    project = "pkgdup1"
    fp = "src/pkg/__init__.py"
    pkg_uid = f"{project}:src.pkg"
    helper_uid = f"{project}:src.pkg.__init__.helper"

    await graph_client.merge_package_node(project, "src.pkg", "pkg", fp)

    rels = [
        ParsedRelationship(
            from_qualified_name=pkg_uid,
            rel_type=RelType.DEFINES,
            to_name=helper_uid,
        )
    ]

    async def _defines_count() -> int:
        records = await graph_client.execute(
            f"MATCH (:{NodeLabel.PACKAGE} {{uid: $pkg}})-[:{RelType.DEFINES}]->"
            f"(:{NodeLabel.CALLABLE} {{uid: $helper}}) RETURN count(*) AS cnt",
            {"pkg": pkg_uid, "helper": helper_uid},
        )
        return records[0]["cnt"]

    helper_v1 = _make_entity(project, "helper", fp, content_hash="v1")
    await graph_client.upsert_file_entities(project, fp, [helper_v1], rels)
    assert await _defines_count() == 1

    # Re-index with helper's content changed — forces relationship recreation
    # (the fast no-op path only triggers when nothing in the file changed).
    helper_v2 = _make_entity(project, "helper", fp, content_hash="v2")
    await graph_client.upsert_file_entities(project, fp, [helper_v2], rels)
    assert await _defines_count() == 1


async def test_batch_delete_preserves_foreign_inbound_edges(graph_client: GraphClient):
    """Deleting an entity that another, untouched file still references must
    not destroy that cross-file edge (client.py:1967) — if the entity
    reappears later (e.g. a brief comment-out/comment-back-in edit), the
    referencing file is never re-parsed and could never recreate it.
    """
    await graph_client.ensure_schema()
    project = "delfk1"

    # File A defines func_b — the entity that will be removed then restored.
    func_b = _make_entity(project, "func_b", "src/mod_a.py", content_hash="")

    await graph_client.upsert_file_entities(project, "src/mod_a.py", [func_b], [])

    # File B defines func_c, which OVERRIDES func_b — a uid-based cross-file
    # rel that is never re-derived by re-parsing file A alone.
    func_c = _make_entity(project, "func_c", "src/mod_b.py", content_hash="")
    rel = ParsedRelationship(
        from_qualified_name=func_c.qualified_name,
        rel_type=RelType.OVERRIDES,
        to_name=func_b.qualified_name,
    )
    await graph_client.upsert_file_entities(project, "src/mod_b.py", [func_c], [rel])

    async def _edge_count() -> int:
        records = await graph_client.execute(
            f"MATCH (:{NodeLabel.CALLABLE} {{uid: $c}})-[:{RelType.OVERRIDES}]->"
            f"(:{NodeLabel.CALLABLE} {{uid: $b}}) RETURN count(*) AS cnt",
            {"c": func_c.qualified_name, "b": func_b.qualified_name},
        )
        return records[0]["cnt"]

    assert await _edge_count() == 1

    # File A is re-parsed without func_b (e.g. temporarily commented out).
    # File B is never touched, so nothing could recreate the edge if it were
    # destroyed here.
    await graph_client.upsert_file_entities(project, "src/mod_a.py", [], [])
    assert await _edge_count() == 1

    # func_b reappears with identical content.
    await graph_client.upsert_file_entities(project, "src/mod_a.py", [func_b], [])
    assert await _edge_count() == 1


async def test_batch_delete_removes_member_with_cross_file_defines_edge(graph_client: GraphClient):
    """A genuinely deleted cross-file member (S5) must still be fully removed.

    Unlike the foreign OVERRIDES case above, a member's own incoming DEFINES
    edge from its (foreign-file) parent TypeDef is created by
    resolve_member_defines keyed off the MEMBER's own file — so it is always
    re-resolved whenever the member reappears, regardless of whether the
    parent's file is touched. Preserving the node here (as if it were an
    OVERRIDES-style edge) would make a deleted member an undeletable zombie.
    """
    await graph_client.ensure_schema()
    project = "member_del"

    server_entities = [
        _module_entity(project, "pkg.server", "pkg/server.go"),
        _typedef_entity(project, "pkg.server", "Server", "pkg/server.go"),
    ]
    await graph_client.upsert_file_entities(project, "pkg/server.go", server_entities, [])

    member_uid = f"{project}:pkg.routes.Server.Routes"
    routes_entities = [
        _module_entity(project, "pkg.routes", "pkg/routes.go"),
        _method_entity(project, member_uid, "Routes", "pkg/routes.go"),
    ]
    await graph_client.upsert_file_entities(project, "pkg/routes.go", routes_entities, [])

    member_rel = ParsedRelationship(
        from_qualified_name=f"{project}:pkg.routes",
        rel_type=RelType.DEFINES,
        to_name=member_uid,
        properties={"parent_type_name": "Server", "parent_scope": "package"},
    )
    await graph_client.resolve_member_defines(project, [member_rel])

    async def _node_count() -> int:
        records = await graph_client.execute(
            f"MATCH (c:{NodeLabel.CALLABLE} {{uid: $m}}) RETURN count(*) AS cnt",
            {"m": member_uid},
        )
        return records[0]["cnt"]

    assert await _node_count() == 1

    # Routes is removed from pkg/routes.go (routes.go itself is reprocessed —
    # the module entity remains, but the method is gone).
    await graph_client.upsert_file_entities(
        project, "pkg/routes.go", [_module_entity(project, "pkg.routes", "pkg/routes.go")], []
    )

    assert await _node_count() == 0


async def test_batch_delete_same_call_mutual_referrer_both_removed(graph_client: GraphClient):
    """A same-batch mutual reference must not needlessly preserve either side.

    _batch_delete_entities snapshots "foreign inbound edge" once before any
    deletes. If func_a's only foreign referrer is func_b, and func_b is ALSO
    being deleted in this same call (both files reprocessed to empty in one
    upsert_batch_entities call), func_b's edge to func_a is gone by the time
    the call completes either way (DETACH DELETE of func_b, or func_b's own
    outgoing edges being stripped) -- so func_a must be fully removed too,
    not kept around as an edge-stripped zombie node that would still surface
    in vector/text search and direct uid lookups after both source files are gone.
    """
    await graph_client.ensure_schema()
    project = "delfk2"

    func_a = _make_entity(project, "func_a", "src/mod_a.py", content_hash="")
    await graph_client.upsert_file_entities(project, "src/mod_a.py", [func_a], [])

    func_b = _make_entity(project, "func_b", "src/mod_b.py", content_hash="")
    rel = ParsedRelationship(
        from_qualified_name=func_b.qualified_name,
        rel_type=RelType.OVERRIDES,
        to_name=func_a.qualified_name,
    )
    await graph_client.upsert_file_entities(project, "src/mod_b.py", [func_b], [rel])

    async def _node_count(uid: str) -> int:
        records = await graph_client.execute("MATCH (n {uid: $uid}) RETURN count(*) AS cnt", {"uid": uid})
        return records[0]["cnt"]

    assert await _node_count(func_a.qualified_name) == 1
    assert await _node_count(func_b.qualified_name) == 1

    # Both files re-processed to empty in ONE batched call: func_a's only
    # foreign referrer (func_b) is being deleted in this SAME call.
    await graph_client.upsert_batch_entities(
        project,
        {
            "src/mod_a.py": ([], []),
            "src/mod_b.py": ([], []),
        },
    )

    assert await _node_count(func_a.qualified_name) == 0, "func_a preserved as a zombie node"
    assert await _node_count(func_b.qualified_name) == 0


# ---------------------------------------------------------------------------
# ADR/RFC citation resolution
# ---------------------------------------------------------------------------


async def _citation_edges(graph_client: GraphClient, project: str) -> list[tuple[str, str, str]]:
    """``(document uid, citing uid, citation)`` for every citation-type DOCUMENTS edge.

    Direction is doc → code, like every other DOCUMENTS edge, so the source is
    the cited document.
    """
    records = await graph_client.execute(
        f"MATCH (a {{project_name: $p}})-[r:{RelType.DOCUMENTS} {{link_type: 'citation'}}]->(b) "
        "RETURN a.uid AS src, b.uid AS dst, r.citation AS citation ORDER BY a.uid, b.uid",
        {"p": project},
    )
    return [(r["src"], r["dst"], r["citation"]) for r in records]


async def _unresolved_citations(graph_client: GraphClient, uid: str) -> list[str] | None:
    records = await graph_client.execute(
        "MATCH (n {uid: $uid}) RETURN n.unresolved_citations AS unresolved", {"uid": uid}
    )
    return records[0]["unresolved"] if records else None


def _adr_docfile(project: str, number: str, slug: str, *, directory: str = "wiki/adr") -> ParsedEntity:
    """A DocFile exactly as the markdown parser emits one for ``wiki/adr/NNNN-slug.md``."""
    path = f"{directory}/{number}-{slug}.md"
    return ParsedEntity(
        name=f"{number}-{slug}.md",
        qualified_name=f"{project}:{path}",
        label=NodeLabel.DOC_FILE,
        kind="doc_file",
        line_start=1,
        line_end=40,
        file_path=path,
        content_hash=f"doc-{number}",
    )


def _citing_callable(
    project: str,
    citations: list[str],
    *,
    content_hash: str = "c1",
    name: str = "resolve",
    file_path: str = "src/mod.py",
) -> ParsedEntity:
    """A Callable carrying ``citations`` the way extract_rationale leaves it.

    The property matters, not just the argument to ``resolve_citations``: the
    retry sweep re-reads ``n.citations`` as the source of truth.
    """
    module = file_path.removesuffix(".py").replace("/", ".")
    return ParsedEntity(
        name=name,
        qualified_name=f"{project}:{module}.{name}",
        label=NodeLabel.CALLABLE,
        kind="function",
        line_start=1,
        line_end=5,
        file_path=file_path,
        citations=citations,
        content_hash=content_hash,
    )


async def test_citation_resolves_through_the_real_parser(graph_client: GraphClient):
    """End-to-end: one WHY comment citing an ADR two different ways links both
    spellings to the single ADR document, while the RFC stays unresolved."""
    await graph_client.ensure_schema()
    project = "cite_e2e"

    adr = _adr_docfile(project, "0014", "calls-edge-confidence")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])

    source = (
        b"# WHY: cascade documented in ADR 14 and ADR-0014; wire format per RFC 793.\ndef resolve():\n    return 1\n"
    )
    parsed = parse_file("src/mod.py", source, project)
    assert parsed is not None
    await graph_client.upsert_file_entities(project, parsed.file_path, parsed.entities, parsed.relationships)

    citing = next(e for e in parsed.entities if e.citations)
    # Captured verbatim: the two ADR spellings do NOT unify at capture time.
    assert citing.citations == ["ADR-0014", "ADR-14", "RFC-793"]

    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    assert await _citation_edges(graph_client, project) == [(adr.qualified_name, citing.qualified_name, "ADR-14")]
    assert await _unresolved_citations(graph_client, citing.qualified_name) == ["RFC-793"]


async def test_citation_prefers_the_docfile_over_its_own_heading_section(graph_client: GraphClient):
    """The ADR markdown produces a DocFile *and* an ADR-0014 DocSection. Both
    answer to the same citation; the whole document must win."""
    await graph_client.ensure_schema()
    project = "cite_rank"

    body = b"# ADR-0014: CALLS Edge Confidence\n\n## Status\n\nAccepted.\n"
    parsed_doc = parse_file("wiki/adr/0014-calls-edge-confidence.md", body, project)
    assert parsed_doc is not None
    labels = {e.label for e in parsed_doc.entities}
    assert NodeLabel.DOC_FILE in labels
    assert NodeLabel.DOC_SECTION in labels
    await graph_client.upsert_file_entities(
        project, parsed_doc.file_path, parsed_doc.entities, parsed_doc.relationships
    )

    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    edges = await _citation_edges(graph_client, project)
    assert len(edges) == 1
    assert edges[0][0] == f"{project}:wiki/adr/0014-calls-edge-confidence.md"


async def test_citation_falls_back_to_a_heading_when_the_directory_is_not_scheme_named(graph_client: GraphClient):
    """wiki/decisions/ gives no filename scheme, but the document's own H1 does
    — at a confidence that admits it was inferred from a title."""
    await graph_client.ensure_schema()
    project = "cite_fallback"

    body = b"# ADR-0014: CALLS Edge Confidence\n\nBody.\n"
    parsed_doc = parse_file("wiki/decisions/0014-calls.md", body, project)
    assert parsed_doc is not None
    await graph_client.upsert_file_entities(
        project, parsed_doc.file_path, parsed_doc.entities, parsed_doc.relationships
    )

    citing = _citing_callable(project, ["ADR-14"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    edges = await _citation_edges(graph_client, project)
    assert len(edges) == 1
    section = next(e for e in parsed_doc.entities if e.label == NodeLabel.DOC_SECTION)
    assert edges[0][0] == section.qualified_name

    records = await graph_client.execute(
        f"MATCH ()-[r:{RelType.DOCUMENTS} {{link_type: 'citation'}}]->() RETURN r.confidence AS conf"
    )
    assert [r["conf"] for r in records] == [0.8]


async def test_a_document_that_merely_discusses_the_adr_is_not_linked(graph_client: GraphClient):
    """Real parser, real store: a ``## ADR-0014 ...`` subsection is a passage
    about the record, not the record. With no genuine ADR-0014 indexed it used
    to win by default, at confidence 1.0."""
    await graph_client.ensure_schema()
    project = "cite_mention"

    body = b"# Design log\n\n## ADR-0014 rationale\n\nWhy we went with confidence tags.\n"
    parsed_doc = parse_file("wiki/notes/design-log.md", body, project)
    assert parsed_doc is not None
    assert any(e.name == "ADR-0014 rationale" for e in parsed_doc.entities), "the risky heading must exist"
    await graph_client.upsert_file_entities(
        project, parsed_doc.file_path, parsed_doc.entities, parsed_doc.relationships
    )

    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    assert await _citation_edges(graph_client, project) == []
    assert await _unresolved_citations(graph_client, citing.qualified_name) == ["ADR-0014"]


async def test_citation_edge_is_distinguishable_from_anchor_and_heuristic_links(graph_client: GraphClient):
    """link_type keeps the three DOCUMENTS populations apart."""
    await graph_client.ensure_schema()
    project = "cite_linktype"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    records = await graph_client.execute(
        f"MATCH (a {{project_name: $p}})-[r:{RelType.DOCUMENTS}]->() RETURN r.link_type AS lt, r.confidence AS conf",
        {"p": project},
    )
    assert [(r["lt"], r["conf"]) for r in records] == [("citation", 1.0)]


async def test_citation_resolution_is_idempotent(graph_client: GraphClient):
    """Replaying the same batch (retry, overlapping windows) must not fan out edges."""
    await graph_client.ensure_schema()
    project = "cite_idem"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014", "ADR-14"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])

    payload = {citing.qualified_name: citing.citations}
    await graph_client.resolve_citations(project, payload)
    await graph_client.resolve_citations(project, payload)

    assert len(await _citation_edges(graph_client, project)) == 1


async def test_unresolved_citation_is_recorded_and_creates_no_phantom_node(graph_client: GraphClient):
    await graph_client.ensure_schema()
    project = "cite_missing"

    citing = _citing_callable(project, ["ADR-9999", "RFC-7231"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    assert await _citation_edges(graph_client, project) == []
    assert await _unresolved_citations(graph_client, citing.qualified_name) == ["ADR-9999", "RFC-7231"]
    counts = await graph_client.execute("MATCH (n {project_name: $p}) RETURN count(n) AS cnt", {"p": project})
    assert counts[0]["cnt"] == 1, "no node was invented for the external RFC"


async def test_ambiguous_citation_number_creates_no_edge(graph_client: GraphClient):
    """Two 0014-*.md files in two adr/ directories: no guessing."""
    await graph_client.ensure_schema()
    project = "cite_ambig"

    first = _adr_docfile(project, "0014", "a")
    second = _adr_docfile(project, "0014", "b", directory="docs/adr")
    await graph_client.upsert_file_entities(project, first.file_path, [first], [])
    await graph_client.upsert_file_entities(project, second.file_path, [second], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])

    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    assert await _citation_edges(graph_client, project) == []
    assert await _unresolved_citations(graph_client, citing.qualified_name) == ["ADR-0014"]


async def test_citation_does_not_resolve_across_projects(graph_client: GraphClient):
    """Every repo has an ADR-0001; a cross-project lookup would collide."""
    await graph_client.ensure_schema()
    other, mine = "cite_other", "cite_mine"

    adr = _adr_docfile(other, "0001", "x")
    await graph_client.upsert_file_entities(other, adr.file_path, [adr], [])
    citing = _citing_callable(mine, ["ADR-0001"])
    await graph_client.upsert_file_entities(mine, "src/mod.py", [citing], [])

    await graph_client.resolve_citations(mine, {citing.qualified_name: citing.citations})

    assert await _citation_edges(graph_client, mine) == []


async def test_retry_sweep_links_documents_indexed_after_the_citing_file(graph_client: GraphClient):
    """A cold full index publishes src/ before wiki/, so the per-batch pass has
    no ADR to find — the end-of-run sweep is what makes citations work at all."""
    await graph_client.ensure_schema()
    project = "cite_retry"

    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})
    assert await _citation_edges(graph_client, project) == []

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    await graph_client.resolve_citations(project, {}, retry_unresolved=True)

    assert await _citation_edges(graph_client, project) == [(adr.qualified_name, citing.qualified_name, "ADR-14")]
    assert await _unresolved_citations(graph_client, citing.qualified_name) == []


async def test_retry_sweep_clears_bookkeeping_when_the_citation_comment_is_deleted(graph_client: GraphClient):
    """``citations`` is the evidence, ``unresolved_citations`` only bookkeeping —
    the sweep re-reads the former so a removed comment stops being reported."""
    await graph_client.ensure_schema()
    project = "cite_removed"

    citing = _citing_callable(project, ["ADR-9999"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})
    assert await _unresolved_citations(graph_client, citing.qualified_name) == ["ADR-9999"]

    stripped = _citing_callable(project, [], content_hash="c2")
    await graph_client.upsert_file_entities(project, "src/mod.py", [stripped], [])
    await graph_client.resolve_citations(project, {}, retry_unresolved=True)

    assert await _unresolved_citations(graph_client, citing.qualified_name) == []


async def test_the_cited_document_reaches_the_citing_entity_through_get_linked_docs(graph_client: GraphClient):
    """The read path that get_context/expand_context use. A citation resolves to
    the whole document, so the doc-side filter has to admit DocFile."""
    await graph_client.ensure_schema()
    project = "cite_context"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    docs = await graph_client.get_linked_docs(citing.qualified_name, "", 10, view=View())

    assert [(d["node"]["uid"], d["link_type"]) for d in docs] == [(adr.qualified_name, "citation")]


async def test_the_citation_reaches_the_module_summary_the_right_way_round(graph_client: GraphClient):
    """``get_module_summary`` reports docs as (documentation node -> in-scope
    entity). A backwards edge would render with both ends swapped."""
    await graph_client.ensure_schema()
    project = "cite_summary"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})

    summary = await graph_client.get_module_summary(project, "src/", 100, 100, view=View.base([project]))

    # qualified_name is the uid without its project prefix.
    assert [(d["doc_qn"], d["to_qn"], d["link_type"]) for d in summary["docs"]] == [
        ("wiki/adr/0014-x.md", "src.mod.resolve", "citation")
    ]


async def test_reparsing_the_cited_adr_keeps_the_citation_edge(graph_client: GraphClient):
    """The edge leaves the ADR's node but is created by the citing file's parse,
    so the ADR's own relationship-delete phase must skip it — otherwise every
    edit to an ADR silently drops every citation pointing at it."""
    await graph_client.ensure_schema()
    project = "cite_reparse"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})
    assert len(await _citation_edges(graph_client, project)) == 1

    edited = replace(_adr_docfile(project, "0014", "x"), content_hash="doc-0014-edited")
    await graph_client.upsert_file_entities(project, edited.file_path, [edited], [])

    assert await _citation_edges(graph_client, project) == [(adr.qualified_name, citing.qualified_name, "ADR-14")]


async def test_deleting_the_citing_comment_revokes_the_citation_edge(graph_client: GraphClient):
    """The removal case, end to end on the real store. The edge runs INTO the
    citing file's entity, so ``_recreate_{file,batch}_relationships`` — which
    only ever sweep edges leaving the file being parsed — structurally cannot
    reach it. Without the file-scoped revoke pass it outlives its own comment
    forever."""
    await graph_client.ensure_schema()
    project = "cite_revoke"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations}, file_paths=["src/mod.py"])
    assert len(await _citation_edges(graph_client, project)) == 1

    # The `see ADR-0014` comment is edited away and the file is reparsed.
    stripped = _citing_callable(project, [], content_hash="c2")
    await graph_client.upsert_batch_entities(project, {"src/mod.py": ([stripped], [])})
    await graph_client.resolve_citations(project, {}, file_paths=["src/mod.py"])

    assert await _citation_edges(graph_client, project) == []


async def test_the_revoke_pass_only_touches_the_files_it_was_given(graph_client: GraphClient):
    """A batch reparsing one file must leave every other file's citations alone
    — the reason the scope is file paths and not the project."""
    await graph_client.ensure_schema()
    project = "cite_scope"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    mine = _citing_callable(project, ["ADR-0014"])
    theirs = _citing_callable(project, ["ADR-0014"], name="other", file_path="src/other.py")
    await graph_client.upsert_file_entities(project, "src/mod.py", [mine], [])
    await graph_client.upsert_file_entities(project, "src/other.py", [theirs], [])
    await graph_client.resolve_citations(
        project,
        {mine.qualified_name: mine.citations, theirs.qualified_name: theirs.citations},
        file_paths=["src/mod.py", "src/other.py"],
    )
    assert len(await _citation_edges(graph_client, project)) == 2

    await graph_client.resolve_citations(project, {}, file_paths=["src/mod.py"])

    assert await _citation_edges(graph_client, project) == [(adr.qualified_name, theirs.qualified_name, "ADR-14")]


async def test_the_retry_sweep_revokes_nothing(graph_client: GraphClient):
    """The sweep is project-wide and reparses nothing, so it gets no scope.
    Deleting there would wipe every citation in the project the moment any ADR
    is indexed. The unresolved entity shares a file with a resolved one, so a
    scope wrongly derived from the sweep's own pending set is caught too."""
    await graph_client.ensure_schema()
    project = "cite_sweep_scope"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    resolved = _citing_callable(project, ["ADR-0014"])
    broken = _citing_callable(project, ["ADR-9999"], name="broken")
    elsewhere = _citing_callable(project, ["ADR-0014"], name="other", file_path="src/other.py")
    await graph_client.upsert_file_entities(project, "src/mod.py", [resolved, broken], [])
    await graph_client.upsert_file_entities(project, "src/other.py", [elsewhere], [])
    await graph_client.resolve_citations(
        project,
        {
            resolved.qualified_name: resolved.citations,
            broken.qualified_name: broken.citations,
            elsewhere.qualified_name: elsewhere.citations,
        },
        file_paths=["src/mod.py", "src/other.py"],
    )
    before = await _citation_edges(graph_client, project)
    assert len(before) == 2

    await graph_client.resolve_citations(project, {}, retry_unresolved=True)

    assert await _citation_edges(graph_client, project) == before


async def test_reparsing_the_cited_adr_under_its_own_scope_keeps_the_citation(graph_client: GraphClient):
    """Same carve-out as the test above, one layer down. Editing the ADR puts the
    ADR's own file in the revoke scope; the scope is matched on the citing
    (target) side, so it must not hit. Matching it on the source side would drop
    every citation the ADR answers to on every edit."""
    await graph_client.ensure_schema()
    project = "cite_reparse_scoped"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations}, file_paths=["src/mod.py"])
    assert len(await _citation_edges(graph_client, project)) == 1

    edited = replace(_adr_docfile(project, "0014", "x"), content_hash="doc-0014-edited")
    await graph_client.upsert_file_entities(project, edited.file_path, [edited], [])
    await graph_client.resolve_citations(project, {}, file_paths=[adr.file_path], retry_unresolved=True)

    assert await _citation_edges(graph_client, project) == [(adr.qualified_name, citing.qualified_name, "ADR-14")]


async def test_deleting_the_citing_function_does_not_leave_it_a_zombie(graph_client: GraphClient):
    """The ADR's citation edge is inbound to the function from another file —
    exactly the shape that normally preserves a node. It must not here: the
    edge is recreatable from the citing file's next parse."""
    await graph_client.ensure_schema()
    project = "cite_zombie_code"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})
    assert len(await _citation_edges(graph_client, project)) == 1

    await graph_client.upsert_batch_entities(project, {"src/mod.py": ([], [])})

    records = await graph_client.execute("MATCH (n {uid: $uid}) RETURN count(n) AS cnt", {"uid": citing.qualified_name})
    assert records[0]["cnt"] == 0


async def test_deleting_the_cited_adr_does_not_leave_a_zombie_docfile(graph_client: GraphClient):
    """A cited ADR is still deletable — nothing about the citation pins it."""
    await graph_client.ensure_schema()
    project = "cite_zombie"

    adr = _adr_docfile(project, "0014", "x")
    await graph_client.upsert_file_entities(project, adr.file_path, [adr], [])
    citing = _citing_callable(project, ["ADR-0014"])
    await graph_client.upsert_file_entities(project, "src/mod.py", [citing], [])
    await graph_client.resolve_citations(project, {citing.qualified_name: citing.citations})
    assert len(await _citation_edges(graph_client, project)) == 1

    await graph_client.upsert_batch_entities(project, {adr.file_path: ([], [])})

    records = await graph_client.execute("MATCH (n {uid: $uid}) RETURN count(n) AS cnt", {"uid": adr.qualified_name})
    assert records[0]["cnt"] == 0


# ---------------------------------------------------------------------------
# Config references (EnvVar / ResourceFile) + reference-counted GC
# ---------------------------------------------------------------------------


def _reader_callable(project: str, *, name: str = "load", content_hash: str = "c1") -> ParsedEntity:
    return ParsedEntity(
        name=name,
        qualified_name=f"{project}:src.conf.{name}",
        label=NodeLabel.CALLABLE,
        kind="function",
        line_start=1,
        line_end=5,
        file_path="src/conf.py",
        content_hash=content_hash,
    )


def _env_ref(from_uid: str, name: str, **props: object) -> ParsedRelationship:
    return ParsedRelationship(
        from_qualified_name=from_uid, rel_type=RelType.READS_ENV, to_name=name, properties=dict(props)
    )


def _file_ref(from_uid: str, path: str, **props: object) -> ParsedRelationship:
    return ParsedRelationship(
        from_qualified_name=from_uid, rel_type=RelType.REFERENCES_FILE, to_name=path, properties=dict(props)
    )


async def _uid_exists(graph_client: GraphClient, uid: str) -> bool:
    records = await graph_client.execute("MATCH (n {uid: $uid}) RETURN count(n) AS cnt", {"uid": uid})
    return bool(records[0]["cnt"])


async def test_env_var_node_commits_with_the_global_sentinel(graph_client: GraphClient):
    """``project_name`` carries an existence constraint that Memgraph enforces at
    COMMIT, not at statement time — a violating write looks like it succeeded
    and kills the transaction later. Prove the sentinel actually commits.
    """
    await graph_client.ensure_schema()
    project = "test_envvar_commit"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])

    await graph_client.resolve_config_refs(project, [_env_ref(reader.qualified_name, "DATABASE_URL")])

    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.ENV_VAR} {{uid: 'env/DATABASE_URL'}}) "
        "RETURN n.project_name AS pn, n.name AS name, n.qualified_name AS qn"
    )
    assert records == [{"pn": GLOBAL_PROJECT, "name": "DATABASE_URL", "qn": "env/DATABASE_URL"}]


async def test_new_labels_inherit_the_entity_constraints(graph_client: GraphClient):
    """Joining ``_EXTERNAL_LABELS`` is what buys uid uniqueness and the
    uid+project_name existence constraints — prove the DDL really was
    generated and applied for the new labels, not silently skipped.
    """
    await graph_client.ensure_schema()

    with pytest.raises(Exception, match=r"(?i)constraint"):
        await graph_client.execute_write(
            f"CREATE (:{NodeLabel.ENV_VAR}:{NodeLabel.ENTITY} {{uid: 'env/NO_PROJECT', name: 'NO_PROJECT'}})"
        )

    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.RESOURCE_FILE}:{NodeLabel.ENTITY} "
        f"{{uid: 'p:res/a.json', project_name: 'p', name: 'a.json'}})"
    )
    with pytest.raises(Exception, match="uid"):
        await graph_client.execute_write(
            f"CREATE (:{NodeLabel.RESOURCE_FILE}:{NodeLabel.ENTITY} "
            f"{{uid: 'p:res/a.json', project_name: 'p', name: 'dup'}})"
        )


async def test_config_refs_create_both_node_kinds_and_their_edges(graph_client: GraphClient):
    await graph_client.ensure_schema()
    project = "test_config_refs"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])

    await graph_client.resolve_config_refs(
        project,
        [_env_ref(reader.qualified_name, "PORT"), _file_ref(reader.qualified_name, "./data/fixtures.json")],
    )

    records = await graph_client.execute(
        "MATCH (a {uid: $uid})-[r]->(b) WHERE type(r) IN ['READS_ENV', 'REFERENCES_FILE'] "
        "RETURN type(r) AS rel, labels(b)[0] AS label, b.uid AS uid ORDER BY rel",
        {"uid": reader.qualified_name},
    )
    assert records == [
        {"rel": "READS_ENV", "label": "EnvVar", "uid": "env/PORT"},
        {"rel": "REFERENCES_FILE", "label": "ResourceFile", "uid": f"{project}:res/data/fixtures.json"},
    ]


async def test_resource_file_carries_its_path_without_polluting_delta_detection(graph_client: GraphClient):
    """The path must land on file_path — it previously survived only inside the uid, so
    nothing filtering or rendering by file_path could see the node.

    But a ResourceFile's path names a file the project *references*, not one it indexed,
    so get_project_file_paths must not report it. If it did, every referenced data file
    would look like a source file that had since been deleted: the delta ratio inflates
    and a `deleted` FileChanged DETACH DELETEs the node on the next delta index.
    """
    await graph_client.ensure_schema()
    project = "test_resource_path"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])

    await graph_client.resolve_config_refs(
        project, [_file_ref(reader.qualified_name, "./data/fixtures.json"), _env_ref(reader.qualified_name, "PORT")]
    )

    rows = await graph_client.execute(
        f"MATCH (n:{NodeLabel.RESOURCE_FILE} {{project_name: $p}}) RETURN n.file_path AS fp", {"p": project}
    )
    assert [r["fp"] for r in rows] == ["data/fixtures.json"]

    indexed = await graph_client.get_project_file_paths(project)
    assert "src/conf.py" in indexed
    assert "data/fixtures.json" not in indexed


async def test_config_refs_persist_names_not_values(graph_client: GraphClient):
    """The security invariant, checked against the real store: a default value
    handed to the resolver must not survive anywhere on the node or the edge.
    """
    await graph_client.ensure_schema()
    project = "test_config_secret"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])
    secret = "sk-live-abc123"

    await graph_client.resolve_config_refs(
        project, [_env_ref(reader.qualified_name, "API_KEY", default=secret, value=secret)]
    )

    records = await graph_client.execute(
        f"MATCH (a)-[r:{RelType.READS_ENV}]->(n:{NodeLabel.ENV_VAR} {{uid: 'env/API_KEY'}}) "
        "RETURN properties(n) AS node_props, properties(r) AS edge_props"
    )
    assert records[0]["node_props"] == {
        "uid": "env/API_KEY",
        "project_name": GLOBAL_PROJECT,
        "name": "API_KEY",
        "qualified_name": "env/API_KEY",
    }
    assert records[0]["edge_props"] == {}


async def test_env_var_is_findable_by_a_project_scoped_text_search(graph_client: GraphClient):
    """The global sentinel must not be filtered out by project scoping —
    otherwise making these labels text-searchable buys nothing.
    """
    await graph_client.ensure_schema()
    project = "test_env_search"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])
    await graph_client.resolve_config_refs(project, [_env_ref(reader.qualified_name, "DATABASE_URL")])

    hits = await graph_client.text_search("DATABASE_URL", project=project, view=View.base([project]))

    assert "env/DATABASE_URL" in {h["node"].get("uid") for h in hits}


async def test_gc_keeps_referenced_nodes_and_sweeps_unreferenced_ones(graph_client: GraphClient):
    await graph_client.ensure_schema()
    project = "test_gc_basic"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])
    await graph_client.resolve_config_refs(
        project, [_env_ref(reader.qualified_name, "KEPT"), _file_ref(reader.qualified_name, "data/kept.json")]
    )
    # An unreferenced node, as a project wipe or a crashed run would leave one.
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.ENV_VAR}:{NodeLabel.ENTITY} {{uid: 'env/STRAY', project_name: $pn, "
        "name: 'STRAY', qualified_name: 'env/STRAY'})",
        {"pn": GLOBAL_PROJECT},
    )

    swept = await graph_client.gc_orphaned_reference_nodes()

    assert swept == 1
    assert not await _uid_exists(graph_client, "env/STRAY")
    assert await _uid_exists(graph_client, "env/KEPT")
    assert await _uid_exists(graph_client, f"{project}:res/data/kept.json")


async def test_reparse_dropping_the_last_reference_makes_the_node_collectable(graph_client: GraphClient):
    """The whole reference-counting contract end to end: relationship recreation
    removes the edge, so the node falls to zero incoming edges and the sweep
    reclaims it. A second env var still read by the file must survive.
    """
    await graph_client.ensure_schema()
    project = "test_gc_reparse"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])
    await graph_client.resolve_config_refs(
        project, [_env_ref(reader.qualified_name, "OLD"), _env_ref(reader.qualified_name, "STAYS")]
    )
    assert await _uid_exists(graph_client, "env/OLD")

    # Reparse: same entity, changed body, only one of the two env reads left.
    reparsed = _reader_callable(project, content_hash="c2")
    await graph_client.upsert_file_entities(project, "src/conf.py", [reparsed], [])
    await graph_client.resolve_config_refs(project, [_env_ref(reader.qualified_name, "STAYS")])

    assert await graph_client.gc_orphaned_reference_nodes() == 1
    assert not await _uid_exists(graph_client, "env/OLD")
    assert await _uid_exists(graph_client, "env/STAYS")


async def test_gc_reclaims_env_vars_orphaned_by_a_project_deletion(graph_client: GraphClient):
    """``delete_project_data`` matches on ``project_name`` and so cannot reach a
    ``_global`` node — the sweep is what keeps deleted projects from leaking
    env vars forever.
    """
    await graph_client.ensure_schema()
    project = "test_gc_projectrm"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])
    await graph_client.resolve_config_refs(
        project, [_env_ref(reader.qualified_name, "LEAKED"), _file_ref(reader.qualified_name, "data/gone.json")]
    )

    await graph_client.delete_project_data(project)
    assert await _uid_exists(graph_client, "env/LEAKED")  # survived, being global

    assert await graph_client.gc_orphaned_reference_nodes() == 1
    assert not await _uid_exists(graph_client, "env/LEAKED")


async def test_config_ref_targets_are_never_treated_as_import_targets(graph_client: GraphClient):
    """EnvVar/ResourceFile live in synthetic ``env/``/``res/`` namespaces that
    ``resolve_imports``' internal-entity lookup must not resolve into.
    """
    await graph_client.ensure_schema()
    project = "test_config_import_iso"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])
    await graph_client.resolve_config_refs(project, [_file_ref(reader.qualified_name, "data/fixtures.json")])

    await graph_client.resolve_imports(
        project,
        [
            ParsedRelationship(
                from_qualified_name=reader.qualified_name,
                rel_type=RelType.IMPORTS,
                to_name="res/data/fixtures.json",
                properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
            )
        ],
    )

    records = await graph_client.execute(
        f"MATCH (a {{uid: $uid}})-[:{RelType.IMPORTS}]->(b) RETURN labels(b)[0] AS label",
        {"uid": reader.qualified_name},
    )
    # Classified external (an ExternalSymbol stub), never matched to the
    # ResourceFile node that happens to carry that qualified_name.
    assert [r["label"] for r in records] == ["ExternalSymbol"]


async def _guard_verdict(graph_client: GraphClient) -> str | None:
    """Run the production-data guard out of band; return its abort message, if any.

    ``_assert_disposable_db`` aborts the whole pytest session on a hit, so it is
    called here with its ``_GUARD_OK`` memo cleared and the ``Exit`` caught —
    otherwise asserting on its behaviour would end the run either way.
    """
    from tests.integration.conftest import _GUARD_OK, _assert_disposable_db

    saved = set(_GUARD_OK)
    _GUARD_OK.clear()
    try:
        await _assert_disposable_db(graph_client, "localhost", 0)
    except pytest.exit.Exception as exc:  # pytest.exit raises Exit
        return str(exc)
    finally:
        _GUARD_OK.clear()
        _GUARD_OK.update(saved)
    return None


async def test_wipe_guard_allows_the_global_sentinel(graph_client: GraphClient):
    """A single indexed ``os.getenv`` call creates a ``_global`` node. Without an
    allowlist entry the guard would abort every subsequent integration session
    with a message that reads exactly like a production-safety incident.
    """
    await graph_client.ensure_schema()
    project = "test_guard_global"
    reader = _reader_callable(project)
    await graph_client.upsert_file_entities(project, "src/conf.py", [reader], [])
    await graph_client.resolve_config_refs(project, [_env_ref(reader.qualified_name, "DATABASE_URL")])

    assert await _guard_verdict(graph_client) is None


async def test_wipe_guard_still_trips_on_real_project_data(graph_client: GraphClient):
    """The allowlist must not weaken the guard: a real index is identified by its
    own project names, and those still abort.
    """
    await graph_client.ensure_schema()
    await graph_client.merge_project_node("my-production-repo")

    verdict = await _guard_verdict(graph_client)

    assert verdict is not None
    assert "my-production-repo" in verdict


async def test_v7_migration_opens_enumeration_for_the_re_parse_it_needs(graph_client: GraphClient):
    """A pre-v7 index has no EnvVar/ResourceFile nodes and nothing to derive them from,
    so every file must be re-parsed — which needs enumeration opened, and nothing else.

    ``git_hash`` is what a migration still has to clear; ``file_hash`` is left in place
    because the extraction epoch in its key already stops it matching (ATL-152). See
    test_migration_v3_opens_enumeration_without_touching_the_file_hashes.
    """
    await graph_client.ensure_schema()
    project = "test_v7_migration"
    module = ParsedEntity(
        name="conf",
        qualified_name=f"{project}:src.conf",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=1,
        file_path="src/conf.py",
        content_hash="c1",
    )
    await graph_client.upsert_file_entities(project, "src/conf.py", [module], [])
    await graph_client.merge_project_node(project, git_hash="deadbeef")
    await graph_client.set_batch_file_hashes(project, {"src/conf.py": "fh1"})
    await graph_client.execute_write(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = 6")

    await graph_client.ensure_schema()

    assert await graph_client.get_schema_version() == SCHEMA_VERSION
    records = await graph_client.execute(
        f"MATCH (m:{NodeLabel.MODULE} {{project_name: $p}}) RETURN m.file_hash AS fh", {"p": project}
    )
    assert [r["fh"] for r in records] == ["fh1"], "the epoch invalidates it; the migration must not blank it"
    assert await graph_client.get_project_git_hash(project) is None


# ---------------------------------------------------------------------------
# Batch file-hash round-trip — the incremental gate's whole basis
# ---------------------------------------------------------------------------


async def test_batch_file_hashes_round_trip_every_file(graph_client: GraphClient):
    """All files in a batch must be written AND read back, not just the first.

    Regression: both queries used `UNWIND ... MATCH (n {..}) WHERE n:Module OR
    n:Package`. That shape is order-sensitive in Memgraph and silently drops rows.
    Measured before the fix: SET wrote 1 of 3 hashes with every node present, and
    GET returned 0 of 3 when a non-matching path came first in the list. The
    file-hash gate is what makes indexing incremental, so this made nearly every
    file re-parse on every run — a silent, permanent performance loss with no error.
    """
    project = "test_batch_hash_roundtrip"
    files = ["a.py", "b.py", "c.py"]
    for i, fp in enumerate(files):
        await graph_client.upsert_file_entities(
            project,
            fp,
            [
                ParsedEntity(
                    name=f"mod{i}",
                    qualified_name=f"{project}:mod{i}",
                    label=NodeLabel.MODULE,
                    kind="module",
                    line_start=1,
                    line_end=1,
                    file_path=fp,
                    content_hash=f"h{i}",
                )
            ],
            [],
        )

    await graph_client.set_batch_file_hashes(project, {fp: f"hash-{fp}" for fp in files})

    # A path with no node, FIRST — the exact trigger that lost every row before.
    got = await graph_client.get_batch_file_hashes(project, ["missing.py", *files])

    assert got["missing.py"] is None
    assert {fp: got[fp] for fp in files} == {fp: f"hash-{fp}" for fp in files}


def _doc_file_entity(project: str, fp: str) -> ParsedEntity:
    return ParsedEntity(
        name=fp.rsplit("/", 1)[-1],
        qualified_name=f"{project}:{fp}",
        label=NodeLabel.DOC_FILE,
        kind="doc_file",
        line_start=1,
        line_end=5,
        file_path=fp,
    )


async def test_file_hash_round_trips_on_a_doc_file(graph_client: GraphClient):
    """Markdown produces a DocFile and no Module.

    Before DocFile joined FILE_HASH_LABELS the gate could never store a hash for a
    document and read back None forever, so every ``.md`` file re-parsed on every
    event. Measured on one repo: 2,651 of its 3,254 files were permanently ungated.
    """
    await graph_client.ensure_schema()
    project = "hash_docfile"
    fp = "docs/architecture.md"
    await graph_client.upsert_file_entities(project, fp, [_doc_file_entity(project, fp)], [])

    await graph_client.set_batch_file_hashes(project, {fp: "md-hash-1"})

    assert await graph_client.get_batch_file_hashes(project, [fp]) == {fp: "md-hash-1"}


async def test_a_null_hash_on_one_label_does_not_erase_a_real_one_on_another(graph_client: GraphClient):
    """The reader walks FILE_HASH_LABELS in order and must not let a later label's
    null clobber an earlier label's stored hash — the gate reads null as "never
    indexed" and would re-parse a file that is genuinely current."""
    await graph_client.ensure_schema()
    project = "hash_collide"
    fp = "src/hybrid.py"

    # Same path carrying both a Module (hashed) and a DocFile (never hashed).
    await graph_client.upsert_file_entities(
        project,
        fp,
        [
            ParsedEntity(
                name="hybrid",
                qualified_name=f"{project}:src.hybrid",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=1,
                file_path=fp,
            ),
            _doc_file_entity(project, fp),
        ],
        [],
    )
    await graph_client.execute_write(
        f"MATCH (n:{NodeLabel.MODULE} {{project_name: $p, file_path: $f}}) SET n.file_hash = 'real'",
        {"p": project, "f": fp},
    )

    assert await graph_client.get_batch_file_hashes(project, [fp]) == {fp: "real"}


# ---------------------------------------------------------------------------
# ATL-151 — the relationship fingerprint, at the graph API
# ---------------------------------------------------------------------------


async def test_both_gate_properties_round_trip_across_every_label(graph_client: GraphClient):
    """``file_hash`` and ``rels_hash`` are stored side by side and must not cross.

    Both accessor pairs now delegate to one ``_get_batch_file_prop`` /
    ``_set_batch_file_prop``, interpolating the property name into the Cypher. That
    removed a second copy of the inline-label, one-statement-per-label shape whose
    comments carry two measured row-loss incidents — and introduced the only way the
    two gates could ever be confused for each other, which is what this pins. A reader
    that returned the wrong property would answer "unchanged" from the wrong evidence,
    and neither gate would look broken from the outside.

    The missing path goes FIRST for the original reason: that ordering is what returned
    0 of 3 rows before the label moved inline, and the shared helper has to keep
    inheriting the fix rather than only the shape.
    """
    await graph_client.ensure_schema()
    project = "gate_props"
    module_fp, package_fp, doc_fp = "src/mod.py", "src/pkg/__init__.py", "wiki/adr/0001-x.md"

    await graph_client.upsert_file_entities(
        project,
        module_fp,
        [
            ParsedEntity(
                name="mod",
                qualified_name=f"{project}:src.mod",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=1,
                file_path=module_fp,
            )
        ],
        [],
    )
    await graph_client.merge_package_node(project, "src.pkg", "pkg", package_fp)
    await graph_client.upsert_file_entities(project, doc_fp, [_doc_file_entity(project, doc_fp)], [])

    files = [module_fp, package_fp, doc_fp]
    await graph_client.set_batch_file_hashes(project, {fp: f"fh-{fp}" for fp in files})
    await graph_client.set_batch_rels_hashes(project, {fp: f"rh-{fp}" for fp in files})

    probe = ["never_indexed.py", *files]
    got_file = await graph_client.get_batch_file_hashes(project, probe)
    got_rels = await graph_client.get_batch_rels_hashes(project, probe)

    assert got_file == {"never_indexed.py": None, **{fp: f"fh-{fp}" for fp in files}}
    assert got_rels == {"never_indexed.py": None, **{fp: f"rh-{fp}" for fp in files}}


async def test_clearing_the_gate_reopens_both_halves(graph_client: GraphClient):
    """``generate_clear_file_hashes_ddl`` is the one place that has to cover both.

    A caller that opened one gate and left the other shut produces the worst shape this
    story can make: a file that visibly re-parses on every run while declining to
    rewrite its relationships. The second node here carries a ``rels_hash`` and no
    ``file_hash`` — not a state the pipeline writes, but the predicate matches on
    *either* being present precisely so a node in it cannot be missed, and a predicate
    narrowed back to ``file_hash IS NOT NULL`` would leave it behind.
    """
    await graph_client.ensure_schema()
    project = "gate_clear"
    both_fp, rels_only_fp = "src/both.py", "src/rels_only.py"

    for fp, qn in ((both_fp, "src.both"), (rels_only_fp, "src.rels_only")):
        await graph_client.upsert_file_entities(
            project,
            fp,
            [
                ParsedEntity(
                    name=qn.rsplit(".", 1)[-1],
                    qualified_name=f"{project}:{qn}",
                    label=NodeLabel.MODULE,
                    kind="module",
                    line_start=1,
                    line_end=1,
                    file_path=fp,
                )
            ],
            [],
        )
    await graph_client.set_batch_file_hashes(project, {both_fp: "fh"})
    await graph_client.set_batch_rels_hashes(project, {both_fp: "rh", rels_only_fp: "rh"})

    await graph_client.execute_write(generate_clear_file_hashes_ddl())

    files = [both_fp, rels_only_fp]
    assert await graph_client.get_batch_file_hashes(project, files) == dict.fromkeys(files)
    assert await graph_client.get_batch_rels_hashes(project, files) == dict.fromkeys(files)


# ---------------------------------------------------------------------------
# ATL-151 — skipping TX2's rewrite (upsert_batch_entities(rels_unchanged=...))
# ---------------------------------------------------------------------------


def _gated_file(
    project: str, fp: str, *, content_hash: str = "v1"
) -> tuple[list[ParsedEntity], list[ParsedRelationship]]:
    """A module, one callable in it, and the same-file DEFINES edge between them.

    The smallest thing TX2 actually writes. Same-file on purpose: the delete phase
    deliberately spares *cross-file* DEFINES, so a cross-file fixture would survive a
    rewrite it never skipped and the marker below would prove nothing either way.
    """
    module_qn = fp.replace("/", ".").removesuffix(".py")
    module = ParsedEntity(
        name=module_qn.rsplit(".", 1)[-1],
        qualified_name=f"{project}:{module_qn}",
        label=NodeLabel.MODULE,
        kind="module",
        line_start=1,
        line_end=9,
        file_path=fp,
        content_hash="mod-v1",
    )
    fn = _make_entity(project, "handler", fp, content_hash=content_hash)
    return [module, fn], [
        ParsedRelationship(
            from_qualified_name=module.qualified_name, rel_type=RelType.DEFINES, to_name=fn.qualified_name
        )
    ]


async def _mark_rels(graph_client: GraphClient, project: str, fp: str) -> None:
    """Stamp a property no writer sets onto every edge out of *fp*'s entities.

    Counting edges cannot separate "left alone" from "deleted and recreated identically"
    — both end on the same number, which is exactly why the unconditional rewrite could
    have been swapped for the skip and every count-based test would still have passed.
    """
    await graph_client.execute_write(
        f"MATCH (n:{NodeLabel.ENTITY} {{project_name: $p, file_path: $f}})-[r]->() SET r.atl151_marker = 'survived'",
        {"p": project, "f": fp},
    )


async def _rel_marks(graph_client: GraphClient, project: str, fp: str) -> list[str | None]:
    """The mark on each edge still leaving *fp*, in target order. Three outcomes.

    ``["survived"]`` the rewrite was skipped, ``[None]`` it happened and the edge came
    back, ``[]`` the edge is gone.
    """
    records = await graph_client.execute(
        f"MATCH (n:{NodeLabel.ENTITY} {{project_name: $p, file_path: $f}})-[r]->(m) "
        "RETURN r.atl151_marker AS mark ORDER BY m.uid",
        {"p": project, "f": fp},
    )
    return [r["mark"] for r in records]


async def test_an_unchanged_file_named_unchanged_keeps_its_edges_untouched(graph_client: GraphClient):
    """ADR-0042 decision 4, at the API that implements it.

    Both halves are required and only the caller knows the first: the stored
    fingerprint equals the set being handed in. ``_rel_write_skips`` adds the half only
    the classification knows, and TX2 then leaves the file alone.
    """
    await graph_client.ensure_schema()
    project = "relskip_noop"
    fp = "src/mod.py"
    entities, rels = _gated_file(project, fp)

    await graph_client.upsert_batch_entities(project, {fp: (entities, rels)})
    await _mark_rels(graph_client, project, fp)
    assert await _rel_marks(graph_client, project, fp) == ["survived"], "precondition: the edge exists and is marked"

    await graph_client.upsert_batch_entities(project, {fp: (entities, rels)}, rels_unchanged={fp})
    assert await _rel_marks(graph_client, project, fp) == ["survived"]

    # Non-vacuity, and the whole difference the story buys: the identical call without
    # the fingerprint deletes and recreates the same edge to arrive back where it was.
    await graph_client.upsert_batch_entities(project, {fp: (entities, rels)})
    assert await _rel_marks(graph_client, project, fp) == [None]


async def test_a_file_whose_entity_moved_is_rewritten_even_when_offered_the_skip(graph_client: GraphClient):
    """An honest fingerprint is still not enough on its own.

    The rel set handed in is identical to the stored one here — only the callable's
    ``content_hash`` moved. TX1 creates added entities as fresh nodes with no edges and
    DETACH DELETEs removed ones, so a file with any classification delta has to be
    rewritten whatever its fingerprint says.
    """
    await graph_client.ensure_schema()
    project = "relskip_moved_entity"
    fp = "src/mod.py"
    entities_v1, rels = _gated_file(project, fp)
    entities_v2, rels_v2 = _gated_file(project, fp, content_hash="v2")
    assert rels == rels_v2, "the fingerprint must be honest, or this passes for the wrong reason"

    await graph_client.upsert_batch_entities(project, {fp: (entities_v1, rels)})
    await _mark_rels(graph_client, project, fp)

    await graph_client.upsert_batch_entities(project, {fp: (entities_v2, rels_v2)}, rels_unchanged={fp})
    assert await _rel_marks(graph_client, project, fp) == [None]


async def test_a_file_with_no_prior_data_is_never_skipped(graph_client: GraphClient):
    """A file whose edges have never been written cannot have them left alone.

    ``new_file_paths`` also drives the delete phase's skip, so a first-index file
    reaching TX2 as a skip candidate would be created with no relationships at all —
    silently, and permanently, because its ``file_hash`` is written the same run.
    """
    await graph_client.ensure_schema()
    project = "relskip_first_index"
    fp = "src/mod.py"
    entities, rels = _gated_file(project, fp)

    await graph_client.upsert_batch_entities(project, {fp: (entities, rels)}, rels_unchanged={fp})

    assert await _rel_marks(graph_client, project, fp) == [None], "a first index must write its edges"


async def test_an_edge_into_a_definition_the_batch_moved_is_rewritten(graph_client: GraphClient):
    """The guard the classification contributes that has nothing to do with the file itself.

    TX1 deletes before it creates, so a definition that moves between two files in one
    batch is destroyed and re-created under the same uid — and the edges into it died
    with the old node. Today's unconditional rewrite covers that by accident; the skip
    has to cover it on purpose, by refusing any file one of whose edge targets was
    deleted anywhere in the batch.

    The caller here is untouched and its fingerprint matches, so the classification is
    the only thing that can save the edge. The marker distinguishes the two outcomes
    that matter: ``[None]`` is the rewrite putting it back, ``[]`` is the skip losing it.
    """
    await graph_client.ensure_schema()
    project = "relskip_moved_target"
    parent_fp, old_fp, new_fp = "src/parent.py", "src/old_home.py", "src/new_home.py"
    member_uid = f"{project}:shared.member"

    def _member(fp: str) -> ParsedEntity:
        return replace(_make_entity(project, "member", fp, content_hash="m1"), qualified_name=member_uid)

    parent = _make_entity(project, "Parent", parent_fp, label=NodeLabel.TYPE_DEF, kind="class", content_hash="p1")
    # A DEFINES referrer deliberately does NOT preserve its target from deletion (it is
    # normally re-derived from the member's own file), which is what lets the node
    # actually be destroyed here rather than edge-stripped and kept.
    defines = ParsedRelationship(
        from_qualified_name=parent.qualified_name, rel_type=RelType.DEFINES, to_name=member_uid
    )

    await graph_client.upsert_batch_entities(
        project, {parent_fp: ([parent], [defines]), old_fp: ([_member(old_fp)], [])}
    )
    await _mark_rels(graph_client, project, parent_fp)
    assert await _rel_marks(graph_client, project, parent_fp) == ["survived"], "precondition: the edge exists"

    await graph_client.upsert_batch_entities(
        project,
        {parent_fp: ([parent], [defines]), old_fp: ([], []), new_fp: ([_member(new_fp)], [])},
        rels_unchanged={parent_fp, old_fp, new_fp},
    )

    homes = await graph_client.execute(
        f"MATCH (m:{NodeLabel.ENTITY} {{uid: $uid}}) RETURN m.file_path AS fp", {"uid": member_uid}
    )
    assert [r["fp"] for r in homes] == [new_fp], "precondition: the definition really did move"
    assert await _rel_marks(graph_client, project, parent_fp) == [None], (
        "the edge into the moved definition was not restored"
    )


async def test_the_rels_only_pass_never_honours_the_skip(graph_client: GraphClient):
    """The detector re-write exists precisely to rewrite, and has nothing to confirm with.

    ``rels_only`` runs no entity transaction, so there is no classification to supply
    the second half of the answer. Honouring the fingerprint there would drop the merged
    parser+detector set the pass is for, leaving the file with whatever step 3 wrote.
    """
    await graph_client.ensure_schema()
    project = "relskip_rels_only"
    fp = "src/mod.py"
    entities, rels = _gated_file(project, fp)

    await graph_client.upsert_batch_entities(project, {fp: (entities, rels)})
    await _mark_rels(graph_client, project, fp)

    await graph_client.upsert_batch_entities(project, {fp: (entities, rels)}, rels_only=True, rels_unchanged={fp})
    assert await _rel_marks(graph_client, project, fp) == [None]


async def test_resolve_calls_will_not_resolve_a_call_on_an_unknown_receiver(graph_client: GraphClient):
    """Uniqueness within the project is evidence of identity only if the name was looked
    up in the project's namespace.

    Reproduces the reported defect: the old Valkey embed cache's clear() called .scan(),
    and because FileScope.scan was the only project entity named "scan", project_unique
    claimed it as confidence:"resolved" with full weight. Nothing downstream could see
    the doubt — ambiguous_only cannot flag a resolved edge and the outline's annotation
    renders nothing when every property sits at its neutral value.
    """
    await graph_client.ensure_schema()
    project = "call_receiver"

    fp_t = "src/scanner.py"
    await graph_client.upsert_file_entities(
        project,
        fp_t,
        [
            ParsedEntity(
                name="scanner",
                qualified_name=f"{project}:src.scanner",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=9,
                file_path=fp_t,
                content_hash="t_mod",
            ),
            ParsedEntity(
                name="scan",
                qualified_name=f"{project}:src.scanner.scan",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=2,
                line_end=4,
                file_path=fp_t,
                content_hash="t_scan",
            ),
        ],
        [],
    )

    fp_c = "src/cache.py"
    await graph_client.upsert_file_entities(
        project,
        fp_c,
        [
            ParsedEntity(
                name="cache",
                qualified_name=f"{project}:src.cache",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=9,
                file_path=fp_c,
                content_hash="c_mod",
            ),
            ParsedEntity(
                name="clear",
                qualified_name=f"{project}:src.cache.clear",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=2,
                line_end=4,
                file_path=fp_c,
                content_hash="c_clear",
            ),
        ],
        [],
    )

    await graph_client.resolve_calls(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.cache.clear",
                rel_type=RelType.CALLS,
                to_name="scan",
                properties={"receiver": "self._valkey"},
            )
        ],
    )

    rows = await graph_client.execute(
        "MATCH (a {uid: $a})-[r:CALLS]->(b) RETURN r.confidence AS c, r.strategy AS s, b.uid AS t, r.weight AS w",
        {"a": f"{project}:src.cache.clear"},
    )
    assert len(rows) == 1
    # The edge survives — it is the best guess available and ADR-0014 materializes rather
    # than discards — but it no longer claims to be resolved.
    assert rows[0]["t"] == f"{project}:src.scanner.scan"
    assert rows[0]["c"] == "ambiguous"
    assert rows[0]["s"] == "unverified_receiver"
    # And the weight must fall with it. candidate_count is 1 here, so 1/candidate_count
    # alone would hand an unverifiable edge the same 1.0 a genuinely resolved call gets,
    # and the confidence flag would never reach Leiden or blast_radius ranking.
    assert rows[0]["w"] == 0.5


async def test_resolve_calls_still_resolves_self_and_bare_calls(graph_client: GraphClient):
    """The receiver gate must not regress ordinary resolution. `self.helper()` is exactly
    as lexically grounded as `helper()`, and same-file resolution is the bulk of correct
    edges — 4005 of them in the reference index against project_unique's 334.
    """
    await graph_client.ensure_schema()
    project = "call_self_ok"
    fp = "src/only.py"
    await graph_client.upsert_file_entities(
        project,
        fp,
        [
            ParsedEntity(
                name="only",
                qualified_name=f"{project}:src.only",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=9,
                file_path=fp,
                content_hash="o_mod",
            ),
            ParsedEntity(
                name="helper",
                qualified_name=f"{project}:src.only.helper",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=2,
                line_end=3,
                file_path=fp,
                content_hash="o_helper",
            ),
            ParsedEntity(
                name="caller",
                qualified_name=f"{project}:src.only.caller",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=5,
                line_end=7,
                file_path=fp,
                content_hash="o_caller",
            ),
        ],
        [],
    )

    await graph_client.resolve_calls(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.only.caller",
                rel_type=RelType.CALLS,
                to_name="helper",
                properties={"receiver": "self"},
            )
        ],
    )

    rows = await graph_client.execute(
        "MATCH (a {uid: $a})-[r:CALLS]->(b) RETURN r.confidence AS c",
        {"a": f"{project}:src.only.caller"},
    )
    assert [r["c"] for r in rows] == ["resolved"]


async def test_resolve_calls_skips_protocol_stubs_and_resolves_the_lone_implementation(graph_client: GraphClient):
    """A Protocol stub body can never execute, so an edge to one points at nothing.

    And once the stub is removed, a single remaining implementation is a resolution, not
    a guess — it must not fall into ATL-091's single-candidate branch and be re-damped to
    half weight. A Protocol declaring this very name IS the project-namespace evidence
    that branch looks for.
    """
    await graph_client.ensure_schema()
    project = "poly_one"
    fp = "src/backends.py"
    await graph_client.upsert_file_entities(
        project,
        fp,
        [
            ParsedEntity(
                name="backends",
                qualified_name=f"{project}:src.backends",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=40,
                file_path=fp,
                content_hash="m",
            ),
            ParsedEntity(
                name="Store",
                qualified_name=f"{project}:src.backends.Store",
                label=NodeLabel.TYPE_DEF,
                kind="class",
                line_start=3,
                line_end=6,
                file_path=fp,
                content_hash="proto",
            ),
            ParsedEntity(
                name="save",
                qualified_name=f"{project}:src.backends.Store.save",
                label=NodeLabel.CALLABLE,
                kind="method",
                line_start=4,
                line_end=5,
                file_path=fp,
                content_hash="proto_save",
                extra_properties={"is_stub": True},
            ),
            ParsedEntity(
                name="RealStore",
                qualified_name=f"{project}:src.backends.RealStore",
                label=NodeLabel.TYPE_DEF,
                kind="class",
                line_start=8,
                line_end=14,
                file_path=fp,
                content_hash="impl",
            ),
            ParsedEntity(
                name="save",
                qualified_name=f"{project}:src.backends.RealStore.save",
                label=NodeLabel.CALLABLE,
                kind="method",
                line_start=9,
                line_end=12,
                file_path=fp,
                content_hash="impl_save",
            ),
        ],
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.backends.Store",
                rel_type=RelType.DEFINES,
                to_name=f"{project}:src.backends.Store.save",
            ),
            ParsedRelationship(
                from_qualified_name=f"{project}:src.backends.RealStore",
                rel_type=RelType.DEFINES,
                to_name=f"{project}:src.backends.RealStore.save",
            ),
        ],
    )

    # The caller lives elsewhere, so same-file resolution cannot fire and the Protocol
    # partition is what has to pick the implementation.
    caller_fp = "src/service.py"
    await graph_client.upsert_file_entities(
        project,
        caller_fp,
        [
            ParsedEntity(
                name="service",
                qualified_name=f"{project}:src.service",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=10,
                file_path=caller_fp,
                content_hash="svc",
            ),
            ParsedEntity(
                name="caller",
                qualified_name=f"{project}:src.service.caller",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=3,
                line_end=6,
                file_path=caller_fp,
                content_hash="caller",
            ),
        ],
        [],
    )

    await graph_client.resolve_calls(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.service.caller",
                rel_type=RelType.CALLS,
                to_name="save",
                properties={"receiver": "self._store"},
            )
        ],
    )

    rows = await graph_client.execute(
        "MATCH (a {uid: $a})-[r:CALLS]->(b) RETURN b.uid AS t, r.confidence AS c, r.strategy AS s, r.weight AS w",
        {"a": f"{project}:src.service.caller"},
    )
    assert len(rows) == 1
    assert rows[0]["t"] == f"{project}:src.backends.RealStore.save"  # not the stub
    assert rows[0]["c"] == "resolved"
    assert rows[0]["s"] == "polymorphic_unique"
    assert rows[0]["w"] == 1.0  # NOT re-damped to 0.5 by the unverified-receiver rule


async def test_resolve_calls_uses_the_receivers_declared_type(graph_client: GraphClient):
    """Most of what a name-only resolver fans out is monomorphic: 772 of 915 measured
    sites call exactly one concrete class. The declared type picks it, which removes the
    false edges rather than re-weighting them.
    """
    await graph_client.ensure_schema()
    project = "recv_type"
    fp = "src/impls.py"
    ents = [
        ParsedEntity(
            name="impls",
            qualified_name=f"{project}:src.impls",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=40,
            file_path=fp,
            content_hash="m",
        )
    ]
    rels = []
    for cls in ("Alpha", "Beta"):
        ents.append(
            ParsedEntity(
                name=cls,
                qualified_name=f"{project}:src.impls.{cls}",
                label=NodeLabel.TYPE_DEF,
                kind="class",
                line_start=3,
                line_end=9,
                file_path=fp,
                content_hash=f"c{cls}",
            )
        )
        ents.append(
            ParsedEntity(
                name="run",
                qualified_name=f"{project}:src.impls.{cls}.run",
                label=NodeLabel.CALLABLE,
                kind="method",
                line_start=4,
                line_end=6,
                file_path=fp,
                content_hash=f"r{cls}",
            )
        )
        rels.append(
            ParsedRelationship(
                from_qualified_name=f"{project}:src.impls.{cls}",
                rel_type=RelType.DEFINES,
                to_name=f"{project}:src.impls.{cls}.run",
            )
        )
    await graph_client.upsert_file_entities(project, fp, ents, rels)

    caller_fp = "src/use.py"
    await graph_client.upsert_file_entities(
        project,
        caller_fp,
        [
            ParsedEntity(
                name="use",
                qualified_name=f"{project}:src.use",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=8,
                file_path=caller_fp,
                content_hash="u",
            ),
            ParsedEntity(
                name="caller",
                qualified_name=f"{project}:src.use.caller",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=2,
                line_end=5,
                file_path=caller_fp,
                content_hash="uc",
            ),
        ],
        [],
    )

    await graph_client.resolve_calls(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.use.caller",
                rel_type=RelType.CALLS,
                to_name="run",
                properties={"receiver": "engine", "receiver_type": "Beta"},
            )
        ],
    )

    rows = await graph_client.execute(
        "MATCH (a {uid: $a})-[r:CALLS]->(b) RETURN b.uid AS t, r.confidence AS c, r.strategy AS s",
        {"a": f"{project}:src.use.caller"},
    )
    assert len(rows) == 1, rows  # not one edge per same-named implementation
    assert rows[0]["t"] == f"{project}:src.impls.Beta.run"
    assert rows[0]["c"] == "resolved"
    assert rows[0]["s"] == "receiver_type"


async def test_receiver_type_never_resolves_onto_a_stub_body(graph_client: GraphClient):
    """The regression this pins: strategy ordering let receiver_type return BEFORE the
    stub filter, so annotating a parameter with the Protocol's own name — the entire
    point of a Protocol — produced a resolved, full-weight edge to a `...` body.

    36 such edges existed in the live graph, and they displaced the real targets, so the
    implementations they hid read as dead code.
    """
    await graph_client.ensure_schema()
    project = "stub_order"
    fp = "src/be.py"
    ents = [
        ParsedEntity(
            name="be",
            qualified_name=f"{project}:src.be",
            label=NodeLabel.MODULE,
            kind="module",
            line_start=1,
            line_end=40,
            file_path=fp,
            content_hash="m",
        )
    ]
    rels = []
    for cls, stub in (("Iface", True), ("Impl", False)):
        ents.append(
            ParsedEntity(
                name=cls,
                qualified_name=f"{project}:src.be.{cls}",
                label=NodeLabel.TYPE_DEF,
                kind="class",
                line_start=3,
                line_end=8,
                file_path=fp,
                content_hash=f"c{cls}",
            )
        )
        ents.append(
            ParsedEntity(
                name="run",
                qualified_name=f"{project}:src.be.{cls}.run",
                label=NodeLabel.CALLABLE,
                kind="method",
                line_start=4,
                line_end=6,
                file_path=fp,
                content_hash=f"r{cls}",
                extra_properties={"is_stub": True} if stub else {},
            )
        )
        rels.append(
            ParsedRelationship(
                from_qualified_name=f"{project}:src.be.{cls}",
                rel_type=RelType.DEFINES,
                to_name=f"{project}:src.be.{cls}.run",
            )
        )
    await graph_client.upsert_file_entities(project, fp, ents, rels)

    caller_fp = "src/call.py"
    await graph_client.upsert_file_entities(
        project,
        caller_fp,
        [
            ParsedEntity(
                name="call",
                qualified_name=f"{project}:src.call",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=6,
                file_path=caller_fp,
                content_hash="cm",
            ),
            ParsedEntity(
                name="user",
                qualified_name=f"{project}:src.call.user",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=2,
                line_end=4,
                file_path=caller_fp,
                content_hash="cu",
            ),
        ],
        [],
    )

    # `def user(dep: Iface)` — annotated with the PROTOCOL, the case that broke.
    await graph_client.resolve_calls(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.call.user",
                rel_type=RelType.CALLS,
                to_name="run",
                properties={"receiver": "dep", "receiver_type": "Iface"},
            )
        ],
    )

    rows = await graph_client.execute(
        "MATCH (a {uid: $a})-[r:CALLS]->(b) RETURN b.uid AS t, r.strategy AS s, r.confidence AS c",
        {"a": f"{project}:src.call.user"},
    )
    targets = {r["t"] for r in rows}
    assert f"{project}:src.be.Iface.run" not in targets, rows  # never the stub
    assert targets == {f"{project}:src.be.Impl.run"}
    assert rows[0]["s"] == "polymorphic_unique"


async def test_resolve_calls_declines_when_the_receiver_type_is_not_a_project_class(graph_client: GraphClient):
    """`seen.add(x)` on a builtin `set` is not a call to any project method named `add`.

    Two project classes named _Out.add and _Emit.add collected 78 false edges each this
    way, and one `run` collision inflated a blast_radius answer from 5 entities to 26.
    Knowing the receiver's type is a builtin is enough to decline outright.
    """
    await graph_client.ensure_schema()
    project = "ext_recv"
    fp = "src/m.py"
    await graph_client.upsert_file_entities(
        project,
        fp,
        [
            ParsedEntity(
                name="m",
                qualified_name=f"{project}:src.m",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=20,
                file_path=fp,
                content_hash="m",
            ),
            ParsedEntity(
                name="Bag",
                qualified_name=f"{project}:src.m.Bag",
                label=NodeLabel.TYPE_DEF,
                kind="class",
                line_start=2,
                line_end=6,
                file_path=fp,
                content_hash="bag",
            ),
            ParsedEntity(
                name="add",
                qualified_name=f"{project}:src.m.Bag.add",
                label=NodeLabel.CALLABLE,
                kind="method",
                line_start=3,
                line_end=4,
                file_path=fp,
                content_hash="bagadd",
            ),
            ParsedEntity(
                name="caller",
                qualified_name=f"{project}:src.m.caller",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=10,
                line_end=14,
                file_path=fp,
                content_hash="c",
            ),
        ],
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.m.Bag",
                rel_type=RelType.DEFINES,
                to_name=f"{project}:src.m.Bag.add",
            )
        ],
    )

    await graph_client.resolve_calls(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.m.caller",
                rel_type=RelType.CALLS,
                to_name="add",
                properties={"receiver": "seen", "receiver_type": "set"},
            )
        ],
    )

    rows = await graph_client.execute(
        "MATCH (a {uid: $a})-[r:CALLS]->(b) RETURN b.uid AS t", {"a": f"{project}:src.m.caller"}
    )
    assert rows == [], rows  # no edge at all, not a damped guess


async def test_content_hash_read_covers_every_entity_label(graph_client: GraphClient):
    """Every label the hash gate is supposed to see must come back from the batched read.

    ``get_batch_file_content_hashes`` used one label-free ``UNWIND ... MATCH (n {..})
    WHERE NOT n:Package AND NOT n:Project``, which cost a full graph scan per file path
    (~1.5s for a 30-file batch, paid up to twice per batch). It is now one indexed
    statement per label -- the same idiom, and for the same order-sensitivity reason, as
    ``get_batch_file_hashes`` above.

    Splitting by label introduces a failure this test exists to catch: a label omitted
    from the enumeration is not an error, it is an entity that reads back as absent. The
    caller's ``_classify_file`` then sees it as deleted and removes it on the next
    re-parse. ``_HASHED_ENTITY_LABELS`` is derived from ``_ENTITY_LABELS`` rather than
    hand-listed so it cannot drift, and this asserts the derivation end to end.
    """
    project = "test_hash_label_coverage"
    file_path = "cover.py"
    await graph_client.ensure_schema()

    # Enumerated from the semantic contract (_ENTITY_LABELS minus the two structural
    # labels the gate ignores), NOT from _HASHED_ENTITY_LABELS. Deriving the fixture
    # from the constant under test makes this vacuous: drop a label and the test simply
    # stops seeding it. Verified by dropping Value from _HASHED_ENTITY_LABELS -- the
    # earlier, self-referential version still passed.
    contract = sorted(_ENTITY_LABELS - {NodeLabel.PACKAGE, NodeLabel.PROJECT}, key=lambda lbl: lbl.value)
    assert set(contract) == set(_HASHED_ENTITY_LABELS), (
        "the hash gate no longer covers every entity label it is supposed to: "
        f"{sorted(lbl.value for lbl in set(contract) ^ set(_HASHED_ENTITY_LABELS))}"
    )

    expected: dict[str, str] = {}
    for i, label in enumerate(contract):
        uid = f"{project}:cover.e{i}"
        expected[uid] = label.value
        await graph_client.execute_write(
            f"CREATE (n:{label.value}:{NodeLabel.ENTITY.value} {{uid: $uid, project_name: $p, "
            f"name: $name, qualified_name: $qn, file_path: $fp, content_hash: 'h', "
            f"line_start: 1, line_end: 2}})",
            {"uid": uid, "p": project, "name": f"e{i}", "qn": f"cover.e{i}", "fp": file_path},
        )

    got = await graph_client.get_batch_file_content_hashes(project, [file_path])
    by_uid = got.get(file_path, {})

    missing = sorted(set(expected) - set(by_uid))
    assert not missing, f"labels dropped by the per-label split: {[expected[u] for u in missing]}"
    # The label each entity reports must still be its own, not the marker.
    assert {uid: data.label for uid, data in by_uid.items()} == expected

    # The single-file variant reads the same set — it was split the same way.
    single = await graph_client.get_file_content_hashes(project, file_path)
    assert set(single) == set(expected)


async def test_receiver_gate_recognises_a_class_that_defines_no_methods(graph_client: GraphClient):
    """A fields-only project class is still a project class.

    ``typedef_names`` is what lets the receiver gate decline `seen.add(x)` on a builtin
    `set`. Its docstring promises "Every TypeDef name in the project", but it was
    populated from the rows of the ``TypeDef-[:DEFINES]->Callable`` join, so a class with
    no methods contributed no name -- a fields-only dataclass, a TypedDict, a plain enum,
    a Go struct whose methods live outside the indexed set. Measured on this repo's own
    graph: 691 distinct TypeDef names, 514 reachable through that join. 177 of them --
    26% of the classes -- were invisible.

    The failure is silent edge loss, not a wrong edge: the gate concludes the receiver
    leaves the project and ``_resolve_one_call`` returns None, so the call is dropped
    with nothing to show for it.
    """
    await graph_client.ensure_schema()
    project = "fieldsonly_recv"
    fp = "src/m.py"
    await graph_client.upsert_file_entities(
        project,
        fp,
        [
            ParsedEntity(
                name="m",
                qualified_name=f"{project}:src.m",
                label=NodeLabel.MODULE,
                kind="module",
                line_start=1,
                line_end=30,
                file_path=fp,
                content_hash="m",
            ),
            # A class with fields but no methods -- nothing on the DEFINES join.
            ParsedEntity(
                name="Config",
                qualified_name=f"{project}:src.m.Config",
                label=NodeLabel.TYPE_DEF,
                kind="class",
                line_start=2,
                line_end=5,
                file_path=fp,
                content_hash="cfg",
            ),
            # A second class that does define one, so the join is non-empty overall and
            # the gate is genuinely active rather than disabled by an empty set.
            ParsedEntity(
                name="Loader",
                qualified_name=f"{project}:src.m.Loader",
                label=NodeLabel.TYPE_DEF,
                kind="class",
                line_start=8,
                line_end=14,
                file_path=fp,
                content_hash="ld",
            ),
            ParsedEntity(
                name="reload",
                qualified_name=f"{project}:src.m.Loader.reload",
                label=NodeLabel.CALLABLE,
                kind="method",
                line_start=9,
                line_end=11,
                file_path=fp,
                content_hash="rl",
            ),
            ParsedEntity(
                name="caller",
                qualified_name=f"{project}:src.m.caller",
                label=NodeLabel.CALLABLE,
                kind="function",
                line_start=20,
                line_end=24,
                file_path=fp,
                content_hash="c",
            ),
        ],
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.m.Loader",
                rel_type=RelType.DEFINES,
                to_name=f"{project}:src.m.Loader.reload",
            )
        ],
    )

    await graph_client.resolve_calls(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.m.caller",
                rel_type=RelType.CALLS,
                to_name="reload",
                properties={"receiver": "cfg", "receiver_type": "Config"},
            )
        ],
    )

    rows = await graph_client.execute(
        "MATCH (a {uid: $a})-[r:CALLS]->(b) RETURN b.uid AS t", {"a": f"{project}:src.m.caller"}
    )
    assert [r["t"] for r in rows] == [f"{project}:src.m.Loader.reload"], (
        "a call on a fields-only project class was dropped: Config defines no methods, "
        "so its name never reached typedef_names and the gate treated it as external"
    )


@pytest.mark.integration
class TestNoteSupersessionStamp:
    """The stamp pass that lets ranking stay property-only (ATL-129)."""

    @staticmethod
    async def _note(graph_client, slug: str) -> str:
        uid = f"test:note:{slug}"
        await graph_client.execute_write(
            "CREATE (n:Note:Entity {uid: $uid, qualified_name: $qn, project_name: 'test', "
            "name: $slug, file_path: $fp, content_hash: 'h', kind: 'note'})",
            {"uid": uid, "qn": f"note.{slug}", "slug": slug, "fp": f"wiki/notes/{slug}.md"},
        )
        return uid

    @staticmethod
    async def _stamp_of(graph_client, uid: str) -> tuple[str | None, list[str]]:
        rows = await graph_client.execute(
            "MATCH (n:Note {uid: $uid}) RETURN n.superseded_by AS s, n.contradicts_with AS c",
            {"uid": uid},
        )
        return (rows[0]["s"], list(rows[0]["c"] or [])) if rows else (None, [])

    async def test_a_supersedes_edge_stamps_its_target(self, graph_client):
        await graph_client.ensure_schema()
        new_uid = await self._note(graph_client, "thing-v2")
        old_uid = await self._note(graph_client, "thing-v1")
        await graph_client.execute_write(
            "MATCH (a:Note {uid: $a}), (b:Note {uid: $b}) MERGE (a)-[:SUPERSEDES]->(b)",
            {"a": new_uid, "b": old_uid},
        )

        await graph_client.stamp_note_relations([new_uid])

        assert (await self._stamp_of(graph_client, old_uid))[0] == new_uid
        assert (await self._stamp_of(graph_client, new_uid))[0] is None

    async def test_removing_the_supersession_clears_the_stamp(self, graph_client):
        """Scenario 2, and the reason the affected set is wider than the batch.

        The edit is to the *superseding* note; the note that must be un-stamped is the
        other one, which the batch never mentions. Scope the pass to the batch alone and
        the target stays demoted forever with nothing to say why.
        """
        await graph_client.ensure_schema()
        new_uid = await self._note(graph_client, "thing-v2")
        old_uid = await self._note(graph_client, "thing-v1")
        await graph_client.execute_write(
            "MATCH (a:Note {uid: $a}), (b:Note {uid: $b}) MERGE (a)-[:SUPERSEDES]->(b)",
            {"a": new_uid, "b": old_uid},
        )
        await graph_client.stamp_note_relations([new_uid])
        assert (await self._stamp_of(graph_client, old_uid))[0] == new_uid

        # The frontmatter entry goes away, so the edge does too — and the batch that
        # re-parses carries only the superseding note.
        await graph_client.execute_write("MATCH (:Note)-[r:SUPERSEDES]->(:Note) DELETE r")
        await graph_client.stamp_note_relations([new_uid])

        assert (await self._stamp_of(graph_client, old_uid))[0] is None

    async def test_contradiction_is_symmetric_and_stamps_both_ends(self, graph_client):
        await graph_client.ensure_schema()
        x_uid = await self._note(graph_client, "x")
        y_uid = await self._note(graph_client, "y")
        await graph_client.execute_write(
            "MATCH (a:Note {uid: $a}), (b:Note {uid: $b}) MERGE (a)-[:CONTRADICTS]->(b)",
            {"a": x_uid, "b": y_uid},
        )

        await graph_client.stamp_note_relations([x_uid, y_uid])

        assert (await self._stamp_of(graph_client, x_uid))[1] == [y_uid]
        assert (await self._stamp_of(graph_client, y_uid))[1] == [x_uid]

    async def test_re_stamping_an_unchanged_vault_is_idempotent(self, graph_client):
        """Re-indexing an unchanged vault must not churn properties — a spurious write
        marks the entity embed-dirty and re-bills the embedding."""
        await graph_client.ensure_schema()
        new_uid = await self._note(graph_client, "thing-v2")
        old_uid = await self._note(graph_client, "thing-v1")
        await graph_client.execute_write(
            "MATCH (a:Note {uid: $a}), (b:Note {uid: $b}) MERGE (a)-[:SUPERSEDES]->(b)",
            {"a": new_uid, "b": old_uid},
        )

        await graph_client.stamp_note_relations([new_uid])
        first = await self._stamp_of(graph_client, old_uid)
        await graph_client.stamp_note_relations([new_uid])
        second = await self._stamp_of(graph_client, old_uid)

        assert first == second


@pytest.mark.integration
class TestDbtModelDescription:
    """A dbt model's description comes from schema.yml; its structure comes from the
    .sql file. Two files, one concept — so the question is what happens when both
    upsert.

    ATL-132 proposed re-upserting the model's own uid from the yml carrying only a
    docstring, **conditional on** upsert-by-uid merging property-sparse entities.
    These tests are what settled it: it does not merge, it replaces, and whichever
    file indexed second won outright. The description lives on its own DocSection
    instead, linked by DOCUMENTS.
    """

    NL = b"\n"
    MODEL_SQL = b"{{ config(materialized='table') }}" + NL + b"select * from {{ ref('stg_orders') }}" + NL
    SCHEMA_YML = (
        b"version: 2"
        + NL
        + b"models:"
        + NL
        + b"  - name: orders"
        + NL
        + b"    description: Order facts, one row per order."
        + NL
    )

    @staticmethod
    async def _upsert(graph_client, project: str, path: str, source: bytes) -> None:
        parsed = parse_file(path, source, project)
        assert parsed is not None
        # DOCUMENTS is post-batch (see _POST_BATCH_REL_TYPES), so the upsert no longer
        # creates it — the consumer buffers it for the resolution flush. Mirrored here
        # because this drives the graph client directly, without the consumer.
        doc_rels = [r for r in parsed.relationships if r.rel_type == RelType.DOCUMENTS]
        await graph_client.upsert_file_entities(
            project, path, parsed.entities, [r for r in parsed.relationships if r.rel_type != RelType.DOCUMENTS]
        )
        if doc_rels:
            await graph_client.resolve_doc_links(project, doc_rels)

    @staticmethod
    async def _state(graph_client, project: str) -> tuple[list[str], str | None]:
        model = await graph_client.execute(
            "MATCH (n:TypeDef {uid: $uid}) RETURN n.tags AS tags", {"uid": f"{project}:dbt.model.orders"}
        )
        doc = await graph_client.execute(
            "MATCH (d:DocSection {uid: $uid}) RETURN d.docstring AS doc",
            {"uid": f"{project}:dbt.model.orders.description"},
        )
        assert model, "the model node does not exist"
        return (list(model[0]["tags"] or []), doc[0]["doc"] if doc else None)

    async def test_sql_then_yml_loses_nothing(self, graph_client):
        await graph_client.ensure_schema()
        project = "test-dbt-a"
        await self._upsert(graph_client, project, "models/orders.sql", self.MODEL_SQL)
        await self._upsert(graph_client, project, "models/schema.yml", self.SCHEMA_YML)

        tags, doc = await self._state(graph_client, project)
        assert "materialized:table" in tags
        assert doc == "Order facts, one row per order."

    async def test_yml_then_sql_loses_nothing(self, graph_client):
        """The order that actually tests it: nothing controls which file the watcher
        hands over first, so both have to be safe."""
        await graph_client.ensure_schema()
        project = "test-dbt-b"
        await self._upsert(graph_client, project, "models/schema.yml", self.SCHEMA_YML)
        await self._upsert(graph_client, project, "models/orders.sql", self.MODEL_SQL)

        tags, doc = await self._state(graph_client, project)
        assert "materialized:table" in tags
        assert doc == "Order facts, one row per order."

    async def test_the_description_is_linked_to_the_model_it_describes(self, graph_client):
        await graph_client.ensure_schema()
        project = "test-dbt-c"
        await self._upsert(graph_client, project, "models/orders.sql", self.MODEL_SQL)
        await self._upsert(graph_client, project, "models/schema.yml", self.SCHEMA_YML)

        rows = await graph_client.execute(
            "MATCH (d:DocSection {uid: $doc})-[:DOCUMENTS]->(m:TypeDef) RETURN m.uid AS uid",
            {"doc": f"{project}:dbt.model.orders.description"},
        )
        assert [r["uid"] for r in rows] == [f"{project}:dbt.model.orders"]


# ---------------------------------------------------------------------------
# Overflow embedding chunks
# ---------------------------------------------------------------------------


async def _seed_chunked_callable(client: GraphClient, *, uid: str = "test:big.fn") -> list[float]:
    """One embedded Callable plus two overflow chunks. Returns the chunk-2 vector."""
    await client.ensure_schema()
    on_node = [0.0] * client._dimension
    on_node[0] = 1.0
    on_chunk = [0.0] * client._dimension
    on_chunk[1] = 1.0

    await client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: $uid, project_name: 'test', "
        "name: 'fn', qualified_name: 'big.fn', kind: 'function', embed_hash: 'full', embedding: $vec})",
        {"uid": uid, "vec": on_node},
    )
    await client.write_embed_chunks(
        [
            EmbedChunkWrite(
                uid=f"{uid}#chunk2",
                parent_uid=uid,
                project_name="test",
                chunk_index=2,
                vector=on_chunk,
                embed_hash="h2",
            ),
            EmbedChunkWrite(
                uid=f"{uid}#chunk3",
                parent_uid=uid,
                project_name="test",
                chunk_index=3,
                vector=[0.0] * client._dimension,
                embed_hash="h3",
            ),
        ],
        model="test-model",
    )
    return on_chunk


async def test_a_chunk_hit_is_returned_as_its_parent(graph_client: GraphClient):
    """A chunk is a second vector for a node, not a result of its own."""
    on_chunk = await _seed_chunked_callable(graph_client)

    results = await graph_client.vector_search(on_chunk, limit=10, view=View())

    uids = [r["node"]["uid"] for r in results]
    assert "test:big.fn" in uids
    assert not any(uid.startswith("test:big.fn#chunk") for uid in uids)


async def test_a_node_matched_twice_is_returned_once_at_its_best_score(graph_client: GraphClient):
    """Summing or averaging would make rank depend on how the splitter happened to cut."""
    on_chunk = await _seed_chunked_callable(graph_client)

    results = await graph_client.vector_search(on_chunk, limit=10, view=View())

    matched = [r for r in results if r["node"]["uid"] == "test:big.fn"]
    assert len(matched) == 1
    # The chunk is the exact query vector; the node's own vector is orthogonal to it.
    assert matched[0]["similarity"] > 0.9


async def test_re_embedding_drops_the_previous_chunks(graph_client: GraphClient):
    """A node whose text shrank must not keep answering for content it no longer has."""
    await _seed_chunked_callable(graph_client)
    await graph_client.delete_embed_chunks(["test:big.fn"])

    rows = await graph_client.execute(f"MATCH (c:{NodeLabel.EMBED_CHUNK}) RETURN count(c) AS c")
    assert rows[0]["c"] == 0


async def test_orphaned_chunks_are_swept(graph_client: GraphClient):
    """A chunk has no edge to its parent, so DETACH DELETE cannot take it along."""
    await _seed_chunked_callable(graph_client)
    await graph_client.execute_write(f"MATCH (n:{NodeLabel.CALLABLE} {{uid: 'test:big.fn'}}) DETACH DELETE n")

    assert await graph_client.gc_orphaned_embed_chunks() == 2

    rows = await graph_client.execute(f"MATCH (c:{NodeLabel.EMBED_CHUNK}) RETURN count(c) AS c")
    assert rows[0]["c"] == 0


async def test_a_live_parent_keeps_its_chunks(graph_client: GraphClient):
    """Guards the sweep: one that deletes everything would pass the test above."""
    await _seed_chunked_callable(graph_client)

    assert await graph_client.gc_orphaned_embed_chunks() == 0

    rows = await graph_client.execute(f"MATCH (c:{NodeLabel.EMBED_CHUNK}) RETURN count(c) AS c")
    assert rows[0]["c"] == 2


async def test_chunks_are_not_marked_as_entities(graph_client: GraphClient):
    """The marker is what makes a node reachable by uid alone — a chunk must not be."""
    await _seed_chunked_callable(graph_client)

    rows = await graph_client.execute(
        f"MATCH (c:{NodeLabel.EMBED_CHUNK}) WHERE c:{NodeLabel.ENTITY} RETURN count(c) AS c"
    )
    assert rows[0]["c"] == 0


async def test_deleting_a_project_takes_its_chunks(graph_client: GraphClient):
    """They carry project_name for exactly this — 'atlas project rm' matches on it."""
    await _seed_chunked_callable(graph_client)
    await graph_client.delete_project_data("test")

    rows = await graph_client.execute(f"MATCH (c:{NodeLabel.EMBED_CHUNK}) RETURN count(c) AS c")
    assert rows[0]["c"] == 0


async def _seed_two_linked_projects(graph_client: GraphClient) -> None:
    """``test-a`` (30 callables, 10 modules, 3 chunks, one node under a label no list names) and
    ``test-b``, with CALLS edges both ways between them."""
    await graph_client.ensure_schema()
    for name in ("test-a", "test-b"):
        await graph_client.merge_project_node(name, root_path=f"/src/{name}")
    await graph_client.execute_write(
        f"UNWIND range(1, 30) AS i CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} "
        "{uid: 'test-a:f' + toString(i), project_name: 'test-a', name: 'f' + toString(i)})"
    )
    await graph_client.execute_write(
        f"UNWIND range(1, 10) AS i CREATE (:{NodeLabel.MODULE}:{NodeLabel.ENTITY} "
        "{uid: 'test-a:m' + toString(i), project_name: 'test-a', name: 'm' + toString(i)})"
    )
    await graph_client.execute_write(
        f"UNWIND range(1, 3) AS i CREATE (:{NodeLabel.EMBED_CHUNK} "
        "{uid: 'test-a:c' + toString(i), parent_uid: 'test-a:f1', project_name: 'test-a'})"
    )
    await graph_client.execute_write("CREATE (:Leftover {uid: 'test-a:x', project_name: 'test-a'})")
    await graph_client.execute_write(
        f"UNWIND range(1, 5) AS i CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} "
        "{uid: 'test-b:g' + toString(i), project_name: 'test-b', name: 'g' + toString(i)})"
    )
    await graph_client.execute_write(
        f"MATCH (a:{NodeLabel.CALLABLE} {{project_name: 'test-a'}}), "
        f"(b:{NodeLabel.CALLABLE} {{project_name: 'test-b'}}) "
        f"CREATE (a)-[:{RelType.CALLS}]->(b), (b)-[:{RelType.CALLS}]->(a)"
    )


async def _project_counts(graph_client: GraphClient) -> dict[str, int]:
    rows = await graph_client.execute("MATCH (n) RETURN n.project_name AS p, count(n) AS c")
    return {r["p"]: r["c"] for r in rows}


async def test_a_project_is_deleted_in_batches_and_its_neighbour_is_untouched(
    graph_client: GraphClient, monkeypatch: pytest.MonkeyPatch
):
    """One DETACH DELETE of a whole project is one transaction holding all of it until commit:
    on a Memgraph near its memory limit, freeing memory by removing a project ran out of it."""
    import code_atlas.graph.client as client_module

    await _seed_two_linked_projects(graph_client)
    monkeypatch.setattr(client_module, "DELETE_BATCH_SIZE", 7)
    writes: list[str] = []
    real_write = graph_client.execute_write

    async def recording_write(query: str, params=None):
        writes.append(query)
        await real_write(query, params)

    monkeypatch.setattr(graph_client, "execute_write", recording_write)

    await graph_client.delete_project_data("test-a")

    counts = await _project_counts(graph_client)
    assert "test-a" not in counts, "every node of the project, under every label, is gone"
    assert counts["test-b"] == 6, "the other project's nodes, Project node included, are untouched"
    edges = await graph_client.execute("MATCH ()-[r]->() RETURN count(r) AS c")
    assert edges[0]["c"] == 0, "edges between the two projects went with test-a"
    deletes = [q for q in writes if "DETACH DELETE" in q]
    assert all("LIMIT 7" in q for q in deletes)
    assert len([q for q in deletes if f":{NodeLabel.CALLABLE} " in q]) == 5, "30 callables, 7 at a time"
    assert writes[-1] == "FREE MEMORY"


async def test_an_interrupted_delete_keeps_the_project_listed_and_a_rerun_finishes_it(
    graph_client: GraphClient, monkeypatch: pytest.MonkeyPatch
):
    import code_atlas.graph.client as client_module

    await _seed_two_linked_projects(graph_client)
    monkeypatch.setattr(client_module, "DELETE_BATCH_SIZE", 7)
    real_write = graph_client.execute_write
    deletes = 0

    async def failing_write(query: str, params=None):
        nonlocal deletes
        if "DETACH DELETE" in query:
            deletes += 1
            if deletes == 3:
                raise RuntimeError("connection lost mid-delete")
        await real_write(query, params)

    monkeypatch.setattr(graph_client, "execute_write", failing_write)
    with pytest.raises(RuntimeError, match="connection lost"):
        await graph_client.delete_project_data("test-a")

    assert await graph_client.get_project_status("test-a"), "the Project node is deleted last"
    assert 0 < (await _project_counts(graph_client))["test-a"] < 45, "it stopped part-way"

    monkeypatch.setattr(graph_client, "execute_write", real_write)
    await graph_client.delete_project_data("test-a")

    counts = await _project_counts(graph_client)
    assert "test-a" not in counts
    assert counts["test-b"] == 6


async def test_analysis_queries_never_see_an_embed_chunk(graph_client: GraphClient):
    """The leaf query's filter is a blocklist, and a chunk passes every clause of it.

    It has no incoming IMPORTS/INHERITS/CALLS by construction — that is the point of
    keeping it off the :Entity marker — so every one would have been reported as a
    dead-end node in analyze_repo(analysis="centrality").
    """
    await _seed_chunked_callable(graph_client)

    structure = await graph_client.get_structure_overview("test", "", 50, view=View.base(["test"]))
    centrality = await graph_client.get_centrality_data("test", "", 50, view=View.base(["test"]))

    assert NodeLabel.EMBED_CHUNK.value not in {r["label"] for r in structure["counts"]}
    assert NodeLabel.EMBED_CHUNK.value not in {r["label"] for r in centrality["leaves"]}
    assert not any(str(r["qn"] or "").endswith("#chunk2") for r in centrality["leaves"])


async def test_clearing_embeddings_deletes_chunks_rather_than_emptying_them(graph_client: GraphClient):
    """A chunk's entire content is its vector; stripped of one it is unreachable."""
    await _seed_chunked_callable(graph_client)

    await graph_client.clear_embeddings("test")

    rows = await graph_client.execute(f"MATCH (c:{NodeLabel.EMBED_CHUNK}) RETURN count(c) AS c")
    assert rows[0]["c"] == 0


async def test_a_label_scoped_search_still_finds_a_chunk(graph_client: GraphClient):
    """Chunks 2..N are as much the Callable as chunk 1 is; excluding them would make
    label="Callable" find only the head of every long function."""
    on_chunk = await _seed_chunked_callable(graph_client)

    results = await graph_client.vector_search(on_chunk, label="Callable", limit=10, view=View())

    assert [r["node"]["uid"] for r in results] == ["test:big.fn"]
    assert results[0]["similarity"] > 0.9


async def test_a_label_scope_still_excludes_other_labels(graph_client: GraphClient):
    """Guards the guard: resolving chunks must not smuggle the parent past the scope."""
    on_chunk = await _seed_chunked_callable(graph_client)

    assert await graph_client.vector_search(on_chunk, label="Note", limit=10, view=View()) == []


async def test_a_chunk_vector_can_be_copied_by_dedup(graph_client: GraphClient):
    """The splitter re-anchors at blank lines, so a one-line edit leaves all but one
    chunk of a long node byte-identical. Those were re-billed anyway, because the
    lookup reads :Entity(embed_hash) and a chunk deliberately carries no marker."""
    await graph_client.ensure_schema()
    vec = [0.25] * graph_client._dimension
    await graph_client.write_embed_chunks(
        [EmbedChunkWrite("p:fn#chunk2", "p:fn", "p", 2, vec, "unchanged-chunk")],
        model="model-x",
    )

    found = await graph_client.find_embeddings_by_hash(["unchanged-chunk", "absent"], "model-x")

    assert set(found) == {"unchanged-chunk"}
    assert found["unchanged-chunk"] == vec


async def test_chunk_dedup_respects_the_model(graph_client: GraphClient):
    """Guards the guard: two models coexist at one dimension, and no dimension check
    can tell their spaces apart (ADR-0035)."""
    await graph_client.ensure_schema()
    await graph_client.write_embed_chunks(
        [EmbedChunkWrite("p:fn#chunk2", "p:fn", "p", 2, [0.25] * graph_client._dimension, "h")],
        model="model-x",
    )

    assert await graph_client.find_embeddings_by_hash(["h"], "model-y") == {}


async def test_an_entity_still_wins_over_a_chunk(graph_client: GraphClient):
    """Equal hash means equal text means equal vector, so this cannot differ — but the
    entity path must not stop being consulted."""
    await graph_client.ensure_schema()
    dim = graph_client._dimension
    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'p:e', project_name: 'p', name: 'e', "
        "qualified_name: 'e', embed_hash: 'shared', embed_model: 'model-x', embedding: $v})",
        {"v": [1.0] + [0.0] * (dim - 1)},
    )
    await graph_client.write_embed_chunks(
        [EmbedChunkWrite("p:fn#chunk2", "p:fn", "p", 2, [0.0] * dim, "shared")], model="model-x"
    )

    found = await graph_client.find_embeddings_by_hash(["shared"], "model-x")
    assert found["shared"][0] == 1.0


async def test_a_chunk_hit_reports_which_part_matched(graph_client: GraphClient):
    """The parent stands in for the chunk as the result, but a hit that says only
    'this file' makes the agent fetch and scan for what the index already knew."""
    await graph_client.ensure_schema()
    on_chunk = [0.0] * graph_client._dimension
    on_chunk[1] = 1.0
    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'test:big.fn', project_name: 'test', "
        "name: 'fn', qualified_name: 'big.fn', kind: 'function'})"
    )
    await graph_client.write_embed_chunks(
        [
            EmbedChunkWrite(
                uid="test:big.fn#chunk2",
                parent_uid="test:big.fn",
                project_name="test",
                chunk_index=2,
                vector=on_chunk,
                embed_hash="h2",
                snippet="test('POST JSON with upload progress', async t => {",
                line_start=412,
                line_end=437,
            )
        ],
        model="test-model",
    )

    results = await graph_client.vector_search(on_chunk, limit=5, view=View())

    hit = next(r for r in results if r["node"]["uid"] == "test:big.fn")
    assert hit["matched_chunk"]["chunk_index"] == 2
    assert "upload progress" in hit["matched_chunk"]["snippet"]
    assert (hit["matched_chunk"]["line_start"], hit["matched_chunk"]["line_end"]) == (412, 437)


async def test_a_node_that_matched_itself_reports_no_chunk(graph_client: GraphClient):
    """Guards the guard: matched_chunk must mean 'a chunk matched', not 'always set'."""
    await graph_client.ensure_schema()
    vec = [0.0] * graph_client._dimension
    vec[0] = 1.0
    await graph_client.execute_write(
        f"CREATE (n:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'test:plain', project_name: 'test', "
        "name: 'plain', qualified_name: 'plain', embed_hash: 'h', embedding: $v})",
        {"v": vec},
    )

    results = await graph_client.vector_search(vec, limit=5, view=View())

    hit = next(r for r in results if r["node"]["uid"] == "test:plain")
    assert not hit.get("matched_chunk")


# ---------------------------------------------------------------------------
# _link_named_callable — import scope
# ---------------------------------------------------------------------------


async def _seed_import_scope(graph_client: GraphClient, project: str) -> None:
    """src/app.py imports helper from src/utils.py. src/other.py has a same-named twin
    it does NOT import — the decoy that proves import scope is actually enforced."""
    for fp, mod, fn in (
        ("src/utils.py", "src.utils", "helper"),
        ("src/other.py", "src.other", "helper"),
        ("src/app.py", "src.app", "caller"),
    ):
        await graph_client.upsert_file_entities(
            project,
            fp,
            [
                ParsedEntity(
                    name=mod.rsplit(".", 1)[-1],
                    qualified_name=f"{project}:{mod}",
                    label=NodeLabel.MODULE,
                    kind="module",
                    line_start=1,
                    line_end=20,
                    file_path=fp,
                ),
                ParsedEntity(
                    name=fn,
                    qualified_name=f"{project}:{mod}.{fn}",
                    label=NodeLabel.CALLABLE,
                    kind="function",
                    line_start=2,
                    line_end=8,
                    file_path=fp,
                ),
            ],
            [],
        )
    await graph_client.resolve_imports(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.app",
                rel_type=RelType.IMPORTS,
                to_name="src.utils.helper",
                properties={IMPORT_ECOSYSTEM: ECOSYSTEM_PYPI},
            )
        ],
    )


async def test_value_reference_resolves_through_the_importing_module(graph_client: GraphClient):
    """The import strategy links a bare name to the entity the referrer's module imports."""
    await graph_client.ensure_schema()
    project = "vref_import"
    await _seed_import_scope(graph_client, project)

    await graph_client.resolve_value_references(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.app.caller",
                rel_type=RelType.REFERENCES,
                to_name="helper",
            )
        ],
    )

    records = await graph_client.execute(
        f"MATCH (a:{NodeLabel.CALLABLE} {{project_name: $p}})-[e:{RelType.REFERENCES}]->(b) "
        "RETURN a.name AS src, b.uid AS dst, e.strategy AS strategy",
        {"p": project},
    )
    assert [(r["src"], r["dst"], r["strategy"]) for r in records] == [
        ("caller", f"{project}:src.utils.helper", "import")
    ]


async def test_value_reference_ignores_a_same_named_twin_it_does_not_import(graph_client: GraphClient):
    """Precision guard for the fan-out rewrite.

    The import strategy used to match every (project_name, name) twin and then ask
    ``EXISTS { module imports this one }`` per candidate — index-backed but unselective,
    measured at 381 candidates for one name on the production graph and 5.3s for a single
    ref. It is now driven from the module's IMPORTS edges instead. That is only a valid
    rewrite if it still refuses the twin nobody imported, which is what this asserts: two
    Callables named ``helper`` exist, exactly one is reachable through an import.
    """
    await graph_client.ensure_schema()
    project = "vref_twin"
    await _seed_import_scope(graph_client, project)

    twins = await graph_client.execute(
        f"MATCH (b:{NodeLabel.CALLABLE} {{project_name: $p, name: 'helper'}}) RETURN count(b) AS n",
        {"p": project},
    )
    assert twins[0]["n"] == 2, "the decoy twin is missing, so this test proves nothing"

    await graph_client.resolve_value_references(
        project,
        [
            ParsedRelationship(
                from_qualified_name=f"{project}:src.app.caller",
                rel_type=RelType.REFERENCES,
                to_name="helper",
            )
        ],
    )

    records = await graph_client.execute(
        f"MATCH (:{NodeLabel.CALLABLE} {{project_name: $p}})-[:{RelType.REFERENCES}]->(b) RETURN b.uid AS dst",
        {"p": project},
    )
    assert [r["dst"] for r in records] == [f"{project}:src.utils.helper"], (
        "resolved to the un-imported twin — import scope is not being enforced"
    )


# ---------------------------------------------------------------------------
# Warehouse-object resolution (ATL-169)
# ---------------------------------------------------------------------------
#
# Every seeding helper below goes through `resolve_imports` rather than writing an
# ExternalSymbol by hand, and that is the whole point of how they are written. A first
# version hand-built the stub with `qualified_name = "warehouse.<obj>"`, all five tests
# passed, and the resolver matched NOTHING against a real index -- because
# `resolve_imports` mints external stubs under `ext/`, so the real name is
# `ext/warehouse.<obj>`. The fixtures agreed with the code about a shape neither the
# parser nor the graph ever produces.


async def _seed_warehouse_import(client, project: str, table: str, warehouse_object: str) -> str:
    """A BI table importing a warehouse object, minted the way an index really mints it."""
    table_uid = f"{project}:pbi.model.M.table.{table}"
    await client.upsert_file_entities(
        project,
        f"tables/{table}.tmdl",
        [
            ParsedEntity(
                name=table,
                qualified_name=table_uid,
                label=NodeLabel.TYPE_DEF,
                kind="pbi_table",
                line_start=1,
                line_end=2,
                file_path=f"tables/{table}.tmdl",
                visibility=Visibility.PUBLIC,
                content_hash=f"h-{table_uid}",
            )
        ],
        [],
    )
    await client.resolve_imports(
        project,
        [
            ParsedRelationship(
                from_qualified_name=table_uid,
                rel_type=RelType.IMPORTS,
                to_name=f"warehouse.{warehouse_object}",
                # `parse_file` stamps this on real TMDL/SQL output (ATL-194); without it
                # the stub mints under `ext/unknown/` and the resolver matches nothing.
                properties={"via": "partition", IMPORT_ECOSYSTEM: "warehouse"},
            )
        ],
    )
    return table_uid


async def _seed_dbt_model(client, project: str, name: str) -> str:
    uid = f"{project}:dbt.model.{name}"
    await client.upsert_file_entities(
        project,
        f"models/{name}.sql",
        [
            ParsedEntity(
                name=name,
                qualified_name=uid,
                label=NodeLabel.TYPE_DEF,
                kind="dbt_model",
                line_start=1,
                line_end=2,
                file_path=f"models/{name}.sql",
                visibility=Visibility.PUBLIC,
                content_hash=f"h-{uid}",
            )
        ],
        [],
    )
    return uid


async def _feeds_count(client, model_uid: str, table_uid: str) -> int:
    rows = await client.execute(
        f"MATCH (m {{uid: $m}})-[r:{RelType.FEEDS}]->(t {{uid: $t}}) RETURN count(r) AS c",
        {"m": model_uid, "t": table_uid},
    )
    return rows[0]["c"] if rows else 0


async def _warehouse_stubs(client) -> list[str]:
    rows = await client.execute(
        f"MATCH (es:{NodeLabel.EXTERNAL_SYMBOL}) WHERE es.qualified_name STARTS WITH 'ext/warehouse/warehouse.' "
        "RETURN es.qualified_name AS qn ORDER BY qn"
    )
    return [r["qn"] for r in rows]


async def test_the_seeded_stub_has_the_shape_the_resolver_looks_for(graph_client: GraphClient):
    """A guard on the fixtures, not on the resolver.

    The other tests here are only worth their runtime if the stub they seed is the one a
    real index produces. This asserts the shape directly, so a change to how
    `resolve_imports` names external symbols fails HERE -- loudly, with the reason -- rather
    than turning the four tests below into a suite that passes while the feature is dead.
    """
    await graph_client.ensure_schema()
    await _seed_warehouse_import(graph_client, "bi", "Orders", "fct_orders")
    assert await _warehouse_stubs(graph_client) == ["ext/warehouse/warehouse.fct_orders"]


async def test_a_dbt_model_feeds_the_bi_table_that_reads_it(graph_client: GraphClient):
    """The edge the whole story exists for: impact crossing the warehouse boundary.

    The BI file names an uppercase warehouse object, the dbt file names a lowercase model,
    and neither mentions the other. A case fold is the entire join.
    """
    await graph_client.ensure_schema()
    table_uid = await _seed_warehouse_import(graph_client, "bi", "Orders", "fct_orders")
    model_uid = await _seed_dbt_model(graph_client, "transform", "fct_orders")

    assert await graph_client.resolve_warehouse_objects(["bi", "transform"]) == 1
    assert await _feeds_count(graph_client, model_uid, table_uid) == 1
    assert await _warehouse_stubs(graph_client) == [], "the stub was rewired but not removed"


async def test_an_ambiguous_warehouse_object_is_graded_never_guessed(graph_client: GraphClient):
    """Two sub-projects owning a model of the same name is a real thing in a monorepo, and
    a case fold cannot tell them apart. Picking one would be a coin flip written as
    structural fact, so nothing is written and the collision becomes queryable."""
    await graph_client.ensure_schema()
    table_uid = await _seed_warehouse_import(graph_client, "bi", "Orders", "orders")
    a = await _seed_dbt_model(graph_client, "transform_a", "orders")
    b = await _seed_dbt_model(graph_client, "transform_b", "orders")

    assert await graph_client.resolve_warehouse_objects(["bi", "transform_a", "transform_b"]) == 0
    assert await _feeds_count(graph_client, a, table_uid) == 0
    assert await _feeds_count(graph_client, b, table_uid) == 0

    rows = await graph_client.execute(
        f"MATCH (t {{uid: $t}})-[r:{RelType.IMPORTS}]->(es:{NodeLabel.EXTERNAL_SYMBOL}) "
        "RETURN r.confidence AS confidence",
        {"t": table_uid},
    )
    assert [r["confidence"] for r in rows] == ["ambiguous"], "the stub must survive, graded"


async def test_an_unmatched_warehouse_object_keeps_its_stub(graph_client: GraphClient):
    """A BI table reading an object no model produces is hand-built or is drift. Either way
    somebody wants to know, so the stub is the answer rather than silence."""
    await graph_client.ensure_schema()
    await _seed_warehouse_import(graph_client, "bi", "Manual", "hand_built_thing")

    assert await graph_client.resolve_warehouse_objects(["bi"]) == 0
    assert await _warehouse_stubs(graph_client) == ["ext/warehouse/warehouse.hand_built_thing"]


async def test_resolve_warehouse_objects_is_idempotent(graph_client: GraphClient):
    """It runs on every index of a monorepo, and nothing else sweeps a FEEDS edge — so a
    CREATE would add one parallel copy per run, without bound."""
    await graph_client.ensure_schema()
    table_uid = await _seed_warehouse_import(graph_client, "bi", "Orders", "fct_orders")
    model_uid = await _seed_dbt_model(graph_client, "transform", "fct_orders")

    assert await graph_client.resolve_warehouse_objects(["bi", "transform"]) == 1
    for _ in range(2):
        # A real re-index re-mints the stub through resolve_imports before this runs.
        await _seed_warehouse_import(graph_client, "bi", "Orders", "fct_orders")
        await graph_client.resolve_warehouse_objects(["bi", "transform"])
        assert await _feeds_count(graph_client, model_uid, table_uid) == 1, "a re-run added a parallel FEEDS edge"


async def test_a_stub_two_tables_read_survives_a_partial_match(graph_client: GraphClient):
    """Deleting every stub after a successful match would take one another table still
    needs. Only stubs nothing points at any more may go."""
    await graph_client.ensure_schema()
    resolved = await _seed_warehouse_import(graph_client, "bi", "Orders", "fct_orders")
    await _seed_warehouse_import(graph_client, "bi", "Report", "no_such_model")
    model_uid = await _seed_dbt_model(graph_client, "transform", "fct_orders")

    await graph_client.resolve_warehouse_objects(["bi", "transform"])

    assert await _feeds_count(graph_client, model_uid, resolved) == 1
    assert await _warehouse_stubs(graph_client) == ["ext/warehouse/warehouse.no_such_model"]


# ---------------------------------------------------------------------------
# Uid lookups use an index
# ---------------------------------------------------------------------------


async def test_uid_only_lookups_never_scan_the_whole_graph(graph_client: GraphClient, monkeypatch: pytest.MonkeyPatch):
    """A caller holding only a uid must match on the ``:Entity`` marker, never on ``(n)``.

    Unlabelled, Memgraph can use no index and scans every node in the graph *per uid*:
    measured at 0.83 s each on a 131k-node graph, which put a 17k-uid embedding reclaim
    hours past its query timeout. The plan is the assertion rather than a clock — an
    empty test graph scans fast, and a ``ScanAll`` in the plan is the defect itself.
    """
    await graph_client.ensure_schema()
    await graph_client.execute_write(
        f"CREATE (m:{NodeLabel.MODULE}:{NodeLabel.ENTITY} {{uid: 'test:mod', project_name: 'test', "
        "name: 'mod', qualified_name: 'mod', file_path: 'pkg/mod.py'}) "
        f"CREATE (a:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'test:mod.a', project_name: 'test', "
        "name: 'a', qualified_name: 'mod.a', file_path: 'pkg/mod.py'}) "
        f"CREATE (b:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'test:mod.b', project_name: 'test', "
        "name: 'b', qualified_name: 'mod.b', file_path: 'pkg/mod.py'}) "
        f"CREATE (m)-[:{RelType.DEFINES}]->(a), (m)-[:{RelType.DEFINES}]->(b), (a)-[:{RelType.CALLS}]->(b)"
    )
    # The planner is cost-based: on three nodes it rightly prefers scanning the one Module
    # to an index lookup, which no real graph would. Filler gives it a real graph's shape.
    await graph_client.execute_write(
        f"UNWIND range(1, 500) AS i CREATE (:{NodeLabel.MODULE}:{NodeLabel.ENTITY} "
        "{uid: 'test:filler' + toString(i), project_name: 'test', name: 'f', qualified_name: 'f'})"
    )

    # Reads run for real, so a lookup that gates a second query (trace_path's existence
    # check) reaches it. Writes are only recorded: their plans are what is under test.
    statements: list[tuple[str, dict]] = []
    real_read = graph_client._execute_inner

    async def record_read(query, params=None):
        statements.append((query, params or {}))
        return await real_read(query, params)

    async def record_write(query, params=None):
        statements.append((query, params or {}))

    monkeypatch.setattr(graph_client, "_execute_inner", record_read)
    monkeypatch.setattr(graph_client, "_execute_write_inner", record_write)

    a, b = "test:mod.a", "test:mod.b"
    await graph_client.clear_embeddings_for_uids([a])
    await graph_client.read_entity_texts([a])
    await graph_client.read_embed_hashes([a])
    await graph_client.read_embed_lines([a])
    await graph_client.write_embeddings([(a, [0.0])])
    await graph_client.write_embed_hashes([(a, "h")])
    await graph_client.write_embed_lines([(a, ["l"])])
    await graph_client.write_embeddings_and_hashes([(a, [0.0], "h")])
    await graph_client.batch_call_stats([a], view=View())
    await graph_client.node_exists(a, view=View())
    await graph_client.trace_path_between(a, b, 3, (RelType.CALLS.value,), view=View())
    await graph_client.trace_path_between(a, a, 3, (RelType.CALLS.value,), view=View())
    await graph_client.compute_blast_radius(a, "out", (RelType.CALLS.value,), 2, view=View())
    await graph_client.get_diagram_module_detail("test", "pkg/mod.py", 10, view=View.base(["test"]))
    await graph_client.get_entity_by_uid(a, view=View())
    await graph_client.get_defining_parent(a, view=View())
    await graph_client.get_sibling_entities(a, 5, view=View())
    await graph_client.get_package_docstring(a, view=View())
    await graph_client.get_callers(a, "", 2, 10, view=View())
    await graph_client.get_callees(a, "", 2, 10, view=View())
    await graph_client.get_linked_docs(a, "", 10, view=View())
    await graph_client._batch_delete_entities({"": [a]})
    # No observed label for either endpoint: a batch's own citations always arrive this way.
    await graph_client._write_labelled_edges(
        [{"from_uid": a, "to_uid": b}],
        {},
        lambda x, y: (
            f"UNWIND $rels AS r MATCH (a{x} {{uid: r.from_uid}}), (b{y} {{uid: r.to_uid}}) MERGE (a)-[:CALLS]->(b)"
        ),
    )
    monkeypatch.undo()

    scans = []
    for query, params in statements:
        plan = [r["QUERY PLAN"] for r in await graph_client.execute(f"EXPLAIN {query}", params)]
        full = [step.strip() for step in plan if "ScanAll " in step and "ScanAllBy" not in step]
        if full:
            scans.append((query[:100], full))
    assert len(statements) > 25, "the recorder missed the calls it exists to inspect"
    assert scans == []


async def test_get_node_finds_a_uid_through_the_marker_index(graph_client: GraphClient):
    """Its uid branch was unlabelled whenever no label was given, so every `get_node` call
    scanned the whole graph to find one node. (The name branch is ATL-198.)"""
    await graph_client.ensure_schema()
    plan = [
        r["QUERY PLAN"].strip()
        for r in await graph_client.execute(
            "EXPLAIN MATCH (n:Entity {uid: $name}) RETURN n LIMIT 5", {"name": "test:x"}
        )
    ]
    assert any("ScanAllByLabelProperties (n :Entity {uid})" in step for step in plan), plan

    recorded: list[str] = []
    real_read = graph_client._execute_inner

    async def record_read(query, params=None):
        recorded.append(query)
        return await real_read(query, params)

    graph_client._execute_inner = record_read  # ty: ignore[invalid-assignment]
    try:
        await graph_client.get_node_exact_matches("test:x", "", 5, view=View())
    finally:
        del graph_client._execute_inner
    uid_branch = recorded[0].split("UNION ALL")[0]
    plan = [r["QUERY PLAN"].strip() for r in await graph_client.execute(f"EXPLAIN {uid_branch}", {"name": "test:x"})]
    assert any("ScanAllByLabelProperties (n :Entity {uid})" in step for step in plan), plan


async def test_find_embedded_entities_plans_stay_linear_in_the_kinds_list(
    graph_client: GraphClient, settings: AtlasSettings, monkeypatch: pytest.MonkeyPatch
):
    """`kind IN $kinds` across many labels at once planned a union scanning under nested
    `Unwind`s over the list: 3 kinds took 12 s and 4 never finished on a 70k-vector project,
    which hung the embedding-policy reclaim at the end of every index."""
    await graph_client.ensure_schema()
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'test:f', project_name: 'test', name: 'f', "
        "kind: 'function', file_path: 'a.py', embedding: $vec}) "
        f"CREATE (:{NodeLabel.DOC_SECTION}:{NodeLabel.ENTITY} {{uid: 'test:s', project_name: 'test', name: 's', "
        "kind: 'section', file_path: 'a.md', embedding: $vec}) "
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'test:m', project_name: 'test', name: 'm', "
        "kind: 'method', file_path: 'a.py'})",
        {"vec": [0.1] * (settings.embeddings.dimension or 768)},
    )
    statements: list[tuple[str, dict]] = []
    real_read = graph_client._execute_inner

    async def record_read(query, params=None):
        statements.append((query, params or {}))
        return await real_read(query, params)

    monkeypatch.setattr(graph_client, "_execute_inner", record_read)
    kinds = ["function", "section", "method", "constant", "field"]
    rows = await graph_client.find_embedded_entities("test", kinds=kinds)
    monkeypatch.undo()

    assert sorted(rows) == [("test:f", "function", "a.py"), ("test:s", "section", "a.md")]
    assert statements, "the recorder saw no statement"
    for query, params in statements:
        plan = [r["QUERY PLAN"].strip() for r in await graph_client.execute(f"EXPLAIN {query}", params)]
        assert not any("Union" in step for step in plan), f"one label per statement: {query[:80]}"
        assert sum("Unwind" in step for step in plan) <= 1, f"nested Unwinds over $kinds: {plan}"


async def test_dead_code_candidates_plan_one_project_scan_per_label(
    graph_client: GraphClient, monkeypatch: pytest.MonkeyPatch
):
    """Two plan bugs timed analyze_repo(dead_code) out at 10 s on production for a 12k-node
    project. `(n:Callable OR n:TypeDef) AND n.kind IN $code_kinds` planned a union of lookups on
    the database-wide kind index under nested Unwinds over 20 kinds; and the inbound-reference
    EXISTS, written from `src`, scanned the whole database once per candidate."""
    await graph_client.ensure_schema()
    await graph_client.execute_write(
        f"CREATE (:{NodeLabel.CALLABLE}:{NodeLabel.ENTITY} {{uid: 'test:dead', project_name: 'test', name: 'dead', "
        "qualified_name: 'm.dead', kind: 'function', file_path: 'b.py', line_start: 3}) "
        f"CREATE (:{NodeLabel.TYPE_DEF}:{NodeLabel.ENTITY} {{uid: 'test:Gone', project_name: 'test', name: 'Gone', "
        "qualified_name: 'm.Gone', kind: 'class', file_path: 'a.py', line_start: 9})"
    )
    # The planner is cost-based: on two nodes a scan is genuinely cheapest. Filler gives it a real shape.
    await graph_client.execute_write(
        f"UNWIND range(1, 500) AS i CREATE (:{NodeLabel.MODULE}:{NodeLabel.ENTITY} "
        "{uid: 'test:filler' + toString(i), project_name: 'test', name: 'f', qualified_name: 'f'})"
    )
    statements: list[tuple[str, dict]] = []
    real_read = graph_client._execute_inner

    async def record_read(query, params=None):
        statements.append((query, params or {}))
        return await real_read(query, params)

    monkeypatch.setattr(graph_client, "_execute_inner", record_read)
    rows = await graph_client.get_dead_code_candidates("test", "", view=View.base(["test"]))
    monkeypatch.undo()

    assert [r["qn"] for r in rows] == ["m.Gone", "m.dead"], "ordered by file, then line, across both labels"
    for query, params in statements:
        plan = [r["QUERY PLAN"].strip() for r in await graph_client.execute(f"EXPLAIN {query}", params)]
        assert not any(step.lstrip("* ").startswith("Union") for step in plan), plan
        assert sum("Unwind" in step for step in plan) <= 1, plan
        assert not any("ScanAll (" in step for step in plan), plan
