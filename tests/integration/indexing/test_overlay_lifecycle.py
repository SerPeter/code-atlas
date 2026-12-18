"""ADR-0057 base-side bookkeeping, end to end (plan PR6): raw_hash and its backfill,
content_epoch, base_generation, the recorded mode, and overlay eligibility (T10) for a real
linked worktree of a really indexed main checkout."""

from __future__ import annotations

import contextlib
import subprocess
from typing import TYPE_CHECKING

import pytest

from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.indexing.consumers import RAW_HASH_EPOCH, _compute_raw_hash
from code_atlas.indexing.orchestrator import (
    Eligibility,
    EmbeddingDimensionMismatchError,
    assert_embedding_dimension_matches,
    index_project,
    overlay_eligibility,
    queue_opener,
)
from code_atlas.schema import FILE_HASH_LABELS, NodeLabel
from code_atlas.search.ratelimit import unpaced
from code_atlas.settings import AtlasSettings, EmbeddingSettings, extraction_key
from tests.conftest import NO_EMBED, TEST_DRAIN_TIMEOUT_S
from tests.support.overlay_world import overlay_enabled  # noqa: F401 -- a fixture, used by name

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

pytestmark = pytest.mark.integration

_NOTE = "---\nid: why\nkind: note\n---\n\nBecause.\n"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A committed project with code, a package and a vault note."""
    root = tmp_path / "base"
    (root / "src").mkdir(parents=True)
    (root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "app.py").write_bytes(b"def hello():\r\n    return 1\r\n")
    (root / "wiki").mkdir()
    (root / "wiki" / "why.md").write_text(_NOTE, encoding="utf-8")
    _git(root, "init")
    _git(root, "config", "user.email", "test@test.com")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "core.autocrlf", "false")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "init")
    return root


@pytest.fixture
def lane(repo: Path) -> Path:
    """A linked worktree of *repo*: the checkout that would index as an overlay on it."""
    root = repo.parent / "lane"
    _git(repo, "worktree", "add", str(root), "-b", "lane")
    return root


@pytest.fixture
def parse_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every path the AST stage handed to the parser."""
    from code_atlas.indexing import consumers

    real = consumers.parse_file
    seen: list[str] = []

    def _counting(path, source, project_name, **kwargs):
        seen.append(path)
        return real(path, source, project_name, **kwargs)

    monkeypatch.setattr(consumers, "parse_file", _counting)
    return seen


async def _index(settings: AtlasSettings, graph_client, event_bus, **kwargs):
    return await index_project(
        settings, graph_client, event_bus, drain_timeout_s=TEST_DRAIN_TIMEOUT_S, limiter=unpaced(), **kwargs
    )


async def _project(graph_client, name: str) -> dict:
    (record,) = await graph_client.get_project_status(name)
    return record["n"]


async def _raw_hashes(graph_client, project: str) -> dict[str, str | None]:
    labels = [*FILE_HASH_LABELS, NodeLabel.NOTE]
    out: dict[str, str | None] = {}
    for label in labels:
        for r in await graph_client.execute(
            f"MATCH (n:{label} {{project_name: $p}}) WHERE n.file_path IS NOT NULL "
            "RETURN n.file_path AS fp, n.raw_hash AS raw",
            {"p": project},
        ):
            out[r["fp"]] = r["raw"]
    return out


class TestRawHash:
    async def test_every_file_node_and_note_carries_its_raw_hash(self, repo, graph_client, event_bus):
        settings = AtlasSettings(project_root=repo, embeddings=NO_EMBED)
        await graph_client.ensure_schema()

        await _index(settings, graph_client, event_bus)

        hashes = await _raw_hashes(graph_client, repo.name)
        key = extraction_key(settings)
        assert hashes["src/app.py"] == _compute_raw_hash(b"def hello():\n    return 1\n", key), "CRLF read as LF"
        assert hashes["wiki/why.md"] == _compute_raw_hash(_NOTE.encode(), key)
        assert all(hashes.values()), hashes

    async def test_a_file_the_gate_skips_keeps_the_raw_hash_of_the_bytes_it_was_parsed_from(
        self, repo, graph_client, event_bus, parse_calls
    ):
        """raw_hash names the bytes the base's nodes were extracted from. A trailing-space edit
        is invisible to file_hash, so the gate skips the file and its nodes stay as they were;
        moving raw_hash to the new bytes would tell a worktree holding those bytes that the
        base's nodes describe them -- the whitespace/line-number defect raw_hash exists for."""
        settings = AtlasSettings(project_root=repo, embeddings=NO_EMBED)
        await graph_client.ensure_schema()
        await _index(settings, graph_client, event_bus)
        before = (await _raw_hashes(graph_client, repo.name))["src/app.py"]
        (repo / "src" / "app.py").write_bytes(b"def hello():  \r\n    return 1\r\n")
        _git(repo, "commit", "-am", "trailing space")
        parse_calls.clear()

        await _index(settings, graph_client, event_bus)

        assert "src/app.py" not in parse_calls, "the hash gate skipped it"
        assert (await _raw_hashes(graph_client, repo.name))["src/app.py"] == before

    async def test_a_base_at_its_stored_head_backfills_without_a_reparse(
        self, repo, graph_client, event_bus, parse_calls
    ):
        """The graph a pre-PR6 index left: no raw_hash, no marker. A delta run at the stored
        HEAD would hand the hash pass nothing; the marker forces one enumeration instead."""
        settings = AtlasSettings(project_root=repo, embeddings=NO_EMBED)
        await graph_client.ensure_schema()
        await _index(settings, graph_client, event_bus)
        await graph_client.execute_write("MATCH (n) WHERE n.project_name = $p REMOVE n.raw_hash", {"p": repo.name})
        await graph_client.execute_write("MATCH (n:Project {uid: $p}) REMOVE n.raw_hash_epoch", {"p": repo.name})
        parse_calls.clear()

        result = await _index(settings, graph_client, event_bus)

        assert result.mode == "full"
        # A note has no file_hash, so it is outside the re-parse gate and re-parsed on every
        # enumeration; every gated file was stamped without one.
        assert parse_calls == ["wiki/why.md"]
        hashes = await _raw_hashes(graph_client, repo.name)
        assert set(hashes) >= {"src/app.py", "src/__init__.py", "wiki/why.md"}, hashes
        assert all(hashes.values()), hashes
        assert (await _project(graph_client, repo.name))["raw_hash_epoch"] == RAW_HASH_EPOCH

        parse_calls.clear()
        again = await _index(settings, graph_client, event_bus)
        assert (again.mode, again.files_published) == ("delta", 0), "the marker closes the enumeration"


class TestEpochAndGeneration:
    async def test_content_epoch_moves_once_per_writing_flush(self, repo, graph_client, event_bus):
        settings = AtlasSettings(project_root=repo, embeddings=NO_EMBED)
        await graph_client.ensure_schema()
        await _index(settings, graph_client, event_bus)
        first = (await _project(graph_client, repo.name))["content_epoch"]
        assert first >= 1

        await _index(settings, graph_client, event_bus)
        assert (await _project(graph_client, repo.name))["content_epoch"] == first, "nothing written, no move"

        (repo / "src" / "app.py").write_text("def hello():\n    return 2\n", encoding="utf-8")
        _git(repo, "commit", "-am", "change")
        await _index(settings, graph_client, event_bus)
        assert (await _project(graph_client, repo.name))["content_epoch"] == first + 1

    async def test_base_generation_survives_a_delta_run_and_changes_on_reset(self, repo, graph_client, event_bus):
        settings = AtlasSettings(project_root=repo, embeddings=NO_EMBED)
        await graph_client.ensure_schema()
        await _index(settings, graph_client, event_bus)
        generation = (await _project(graph_client, repo.name))["base_generation"]
        assert generation

        await _index(settings, graph_client, event_bus)
        assert (await _project(graph_client, repo.name))["base_generation"] == generation

        await _index(settings, graph_client, event_bus, reset=True)
        assert (await _project(graph_client, repo.name))["base_generation"] not in (None, generation)


class TestRecordedMode:
    async def test_the_closed_gate_records_every_project_as_full(self, repo, graph_client, event_bus):
        settings = AtlasSettings(project_root=repo, embeddings=NO_EMBED)
        await graph_client.ensure_schema()

        await _index(settings, graph_client, event_bus)

        node = await _project(graph_client, repo.name)
        assert node["mode"] == "full"
        assert node["mode_reason"] == "overlay indexing not enabled (ADR-0057 rollout)"
        assert node.get("base_project") is None

    async def test_overlay_generation_moves_only_when_the_shadow_set_changes(self, repo, graph_client):
        name = repo.name
        await graph_client.merge_project_node(name)
        state = {"mode": "overlay", "mode_reason": "test", "base_project": "base"}

        await graph_client.set_overlay_state(name, **state, shadow_paths=["b.py", "a.py"])
        assert (await _project(graph_client, name))["overlay_generation"] == 1
        await graph_client.set_overlay_state(name, **state, shadow_paths=["a.py", "b.py"])
        await graph_client.set_overlay_state(name, **state)
        # The status read never carries the shadow set (plan D10); the view's inputs do.
        inputs = await graph_client.get_view_inputs(name)
        assert inputs is not None
        assert (inputs["overlay_generation"], inputs["shadow_paths"]) == (1, ["a.py", "b.py"])

        await graph_client.set_overlay_state(name, **state, shadow_paths=["a.py"])
        await graph_client.set_overlay_state(name, mode="full", mode_reason="rebuilt", base_project=None)
        node = await _project(graph_client, name)
        assert (node["overlay_generation"], node["mode"], node.get("base_project")) == (2, "full", None)


@pytest.fixture
async def base(repo, graph_client, event_bus) -> str:
    """*repo* indexed and drained: the base a linked worktree of it would overlay."""
    await graph_client.ensure_schema()
    await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
    return repo.name


@contextlib.asynccontextmanager
async def _indexing(settings: AtlasSettings, project: str) -> AsyncIterator[None]:
    """Hold *project*'s indexer lease, as an `atlas index` of it running elsewhere would."""
    async with queue_opener(settings)(project) as bus:
        assert await bus.acquire_indexer_lease("elsewhere:1:base", 60_000)
        try:
            yield
        finally:
            await bus.release_indexer_lease("elsewhere:1:base")


class TestEligibility:
    """T10 against a real worktree, a real index of its main checkout and the real lease.

    Every verdict but the first needs the rollout gate open: closed, nothing reaches them."""

    async def test_the_closed_gate_answers_full(self, lane, base, graph_client):
        verdict = await overlay_eligibility(graph_client, AtlasSettings(project_root=lane, embeddings=NO_EMBED))

        assert verdict == Eligibility("full", "overlay indexing not enabled (ADR-0057 rollout)")

    @pytest.mark.usefixtures("overlay_enabled")
    async def test_a_worktree_of_an_indexed_main_checkout_overlays_it(self, lane, base, graph_client):
        """The control for every `full` below: the same world, nothing changed, is eligible."""
        verdict = await overlay_eligibility(graph_client, AtlasSettings(project_root=lane, embeddings=NO_EMBED))

        assert (verdict.mode, verdict.base) == ("overlay", base), verdict.reason

    @pytest.mark.usefixtures("overlay_enabled")
    async def test_the_main_checkout_itself_is_full(self, repo, base, graph_client):
        verdict = await overlay_eligibility(graph_client, AtlasSettings(project_root=repo, embeddings=NO_EMBED))

        assert verdict == Eligibility("full", "not a linked worktree")

    @pytest.mark.usefixtures("overlay_enabled")
    async def test_sqlite_is_full(self, lane, tmp_path):
        async with SqliteGraphClient(tmp_path / "graph.sqlite3") as sqlite:
            verdict = await overlay_eligibility(sqlite, AtlasSettings(project_root=lane, embeddings=NO_EMBED))

        assert verdict.mode == "full"
        assert "SQLite" in verdict.reason

    @pytest.mark.usefixtures("overlay_enabled")
    async def test_extraction_settings_of_its_own_are_full_even_while_the_base_indexes(self, lane, base, graph_client):
        """Plan C2: the base's own settings do not give the worktree's key, so no re-index of
        the base will ever make them agree -- waiting for one would wait forever."""
        (lane / "atlas.toml").write_text("[index]\nmax_source_chars = 1234\n", encoding="utf-8")
        settings = AtlasSettings(project_root=lane, embeddings=NO_EMBED)

        async with _indexing(settings, base):
            verdict = await overlay_eligibility(graph_client, settings)

        assert verdict.mode == "full"
        assert f"extraction settings differ from base '{base}'" in verdict.reason

    @pytest.mark.usefixtures("overlay_enabled")
    @pytest.mark.parametrize("stored", [None, "key-of-older-code"], ids=["never-finished", "older-code"])
    async def test_a_base_behind_the_current_key_waits_only_while_it_is_being_indexed(
        self, lane, base, graph_client, stored
    ):
        """Plan C2 + C11: the base's own settings give the worktree's key, so the mismatch is
        the base not yet re-indexed under the current code. That resolves itself only if
        something is indexing the base; with the lease free it never would."""
        await graph_client.execute_write(
            "MATCH (p:Project {name: $p}) SET p.extraction_key = $k", {"p": base, "k": stored}
        )
        settings = AtlasSettings(project_root=lane, embeddings=NO_EMBED)

        idle = await overlay_eligibility(graph_client, settings)
        async with _indexing(settings, base):
            waiting = await overlay_eligibility(graph_client, settings)

        assert idle.mode == "full"
        assert "nothing is indexing it" in idle.reason
        assert (waiting.mode, waiting.base) == ("wait", base)
        assert "elsewhere:1:base" in waiting.reason

    @pytest.mark.usefixtures("overlay_enabled")
    async def test_a_different_embedding_model_is_full(self, lane, base, graph_client):
        await graph_client.set_project_embedding_model(base, "provider/model-a")
        settings = AtlasSettings(project_root=lane, embeddings=EmbeddingSettings(model="provider/model-b"))

        verdict = await overlay_eligibility(graph_client, settings)

        assert verdict.mode == "full"
        assert f"embedding model provider/model-b differs from base '{base}' (provider/model-a)" in verdict.reason

    @pytest.mark.usefixtures("overlay_enabled")
    async def test_embeddings_on_one_side_only_is_full(self, lane, base, graph_client):
        """Null against set: a base with no vectors cannot stand in for a worktree that wants them."""
        settings = AtlasSettings(project_root=lane, embeddings=EmbeddingSettings(model="provider/model-a"))

        verdict = await overlay_eligibility(graph_client, settings)

        assert verdict.mode == "full"
        assert "(none)" in verdict.reason

    @pytest.mark.usefixtures("overlay_enabled")
    async def test_different_test_patterns_are_full(self, lane, base, graph_client):
        """Resolution-only, so outside the extraction key -- compared on their own."""
        (lane / "atlas.toml").write_text('[search]\ntest_patterns = ["spec_*.py"]\n', encoding="utf-8")

        verdict = await overlay_eligibility(graph_client, AtlasSettings(project_root=lane, embeddings=NO_EMBED))

        assert verdict.mode == "full"
        assert f"search.test_patterns differ from base '{base}'" in verdict.reason

    @pytest.mark.usefixtures("overlay_enabled")
    async def test_a_different_dimension_is_left_to_the_existing_database_wide_error(self, lane, base, graph_client):
        """Eligibility does not re-check the dimension: the vector indices are database-wide, so
        a worktree at another dimension is refused by the guard every index already runs."""
        await graph_client.set_embedding_config("provider/model-a", 8)
        await graph_client.set_project_embedding_model(base, "provider/model-a")
        settings = AtlasSettings(
            project_root=lane, embeddings=EmbeddingSettings(model="provider/model-a", dimension=16)
        )

        verdict = await overlay_eligibility(graph_client, settings)
        with pytest.raises(EmbeddingDimensionMismatchError, match="from 8 to 16"):
            await assert_embedding_dimension_matches(graph_client, settings)

        assert verdict.mode == "overlay", verdict.reason
