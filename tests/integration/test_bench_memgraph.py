"""`atlas bench --backend memgraph` beside a real project on the same Memgraph and Valkey."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from code_atlas.backends import use_backends
from code_atlas.events import EmbedDirty, EntityRef, FileChanged, Topic
from code_atlas.settings import derive_project_name

if TYPE_CHECKING:
    from pathlib import Path

    from code_atlas.graph.client import GraphClient
    from code_atlas.settings import AtlasSettings

pytestmark = [pytest.mark.integration]


def _bench(project: Path, settings: AtlasSettings) -> subprocess.CompletedProcess[str]:
    """Run the real command, aimed at the test stack. A subprocess, since it installs global telemetry."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ATLAS_")} | {
        "ATLAS_BACKEND__GRAPH__MEMGRAPH__HOST": settings.memgraph.host,
        "ATLAS_BACKEND__GRAPH__MEMGRAPH__PORT": str(settings.memgraph.port),
        "ATLAS_BACKEND__QUEUE__VALKEY__HOST": settings.redis.host,
        "ATLAS_BACKEND__QUEUE__VALKEY__PORT": str(settings.redis.port),
        "ATLAS_BACKEND__QUEUE__VALKEY__STREAM_PREFIX": settings.redis.stream_prefix,
        "PYTHONIOENCODING": "utf-8",
        "LITELLM_MODE": "PRODUCTION",  # or litellm loads the developer's .env into the run
    }
    command = "from code_atlas.cli import app; app()"
    return subprocess.run(
        [sys.executable, "-c", command, "bench", str(project), "--backend", "memgraph", "--label", "corpus"],
        env=env,
        cwd=project,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=240,
        check=False,
    )


@pytest.fixture
def project(tmp_path) -> Path:
    (tmp_path / ".git").mkdir()
    (tmp_path / "app.py").write_text('def greet():\n    """Say hello."""\n    return 1\n', encoding="utf-8")
    (tmp_path / "README.md").write_text("# Title\n\nSome words about greet.\n", encoding="utf-8")
    return tmp_path


async def test_the_real_projects_queue_is_left_alone(graph_client: GraphClient, settings, project):
    await graph_client.ensure_schema()
    name = derive_project_name(project)
    uid = f"{name}:app.greet"
    await graph_client.execute_write(
        "CREATE (:Callable:Entity {uid: $uid, project_name: $p, name: 'greet', qualified_name: 'app.greet', "
        "file_path: 'app.py', kind: 'function', content_hash: 'h'})",
        {"uid": uid, "p": name},
    )
    async with use_backends(settings, graph=graph_client, project_name=name) as real:
        assert real.bus is not None
        await real.bus.publish(Topic.FILE_CHANGED, FileChanged("app.py", "modified", name, str(project)))
        ref = EntityRef(qualified_name=uid, node_type="Callable", file_path="app.py")
        await real.bus.publish(Topic.EMBED_DIRTY, EmbedDirty(entity=ref, significance="HIGH"))

        result = await asyncio.to_thread(_bench, project, settings)
        assert result.returncode == 0, result.stdout + result.stderr

        for topic, group in ((Topic.FILE_CHANGED, "ast"), (Topic.EMBED_DIRTY, "embed")):
            await real.bus.ensure_group(topic, group)
            waiting = await real.bus.read_batch(topic, group, "test", count=10, block_ms=100)
            assert len(waiting) == 1, f"the benchmark took the real project's {topic.value} event"
        rows = await graph_client.execute("MATCH (n {uid: $uid}) RETURN n.embedding IS NULL AS clean", {"uid": uid})
        assert rows == [{"clean": True}]

        assert await graph_client.execute("MATCH (n {project_name: 'bench-corpus'}) RETURN n.uid") == []
        async with use_backends(settings, graph=graph_client, project_name="bench-corpus") as bench:
            assert bench.bus is not None
            assert await bench.bus.delete_project_queue() == 0, "the benchmark left its streams behind"


async def test_a_project_the_benchmark_did_not_create_is_not_deleted(graph_client: GraphClient, settings, project):
    """The run deletes `bench-<label>` when it ends, and a real project can have that name."""
    await graph_client.ensure_schema()
    await graph_client.execute_write("CREATE (:Module:Entity {uid: 'bench-corpus:a', project_name: 'bench-corpus'})")

    result = await asyncio.to_thread(_bench, project, settings)

    assert result.returncode == 1
    assert "already has a project 'bench-corpus'" in " ".join((result.stdout + result.stderr).split())
    assert await graph_client.execute("MATCH (n {project_name: 'bench-corpus'}) RETURN n.uid AS uid") == [
        {"uid": "bench-corpus:a"}
    ]


async def test_a_graph_of_another_dimension_is_refused(graph_client: GraphClient, settings, project):
    await graph_client.ensure_schema()
    await graph_client.set_embedding_config("someone-elses-model", 1536)

    result = await asyncio.to_thread(_bench, project, settings)

    assert result.returncode == 1
    assert "1536-dimension" in result.stdout + result.stderr
    assert await graph_client.get_embedding_config() == ("someone-elses-model", 1536)
