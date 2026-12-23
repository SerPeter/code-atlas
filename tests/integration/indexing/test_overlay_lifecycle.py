"""ADR-0057 end to end, against real linked worktrees of really indexed main checkouts.

Base-side bookkeeping (plan PR6): raw_hash and its backfill, content_epoch, base_generation,
the recorded mode, and overlay eligibility (T10). Storing an overlay (plan PR7): the diff, the
shadow set, tombstones, reverts, Hook B packages, and the order of the shadow-set writes."""

from __future__ import annotations

import contextlib
import subprocess
from typing import TYPE_CHECKING, Any

import pytest
from loguru import logger

from code_atlas import hooks
from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.events import Event, FileChanged
from code_atlas.indexing.consumers import RAW_HASH_EPOCH, ASTConsumer, _compute_raw_hash
from code_atlas.indexing.orchestrator import (
    Eligibility,
    EmbeddingDimensionMismatchError,
    assert_embedding_dimension_matches,
    index_monorepo,
    index_project,
    overlay_eligibility,
    queue_opener,
)
from code_atlas.schema import FILE_HASH_LABELS, NodeLabel
from code_atlas.search.engine import resolve_view
from code_atlas.search.ratelimit import unpaced
from code_atlas.settings import AtlasSettings, EmbeddingSettings, ScopeSettings, derive_project_name, extraction_key
from tests.conftest import NO_EMBED, TEST_DRAIN_TIMEOUT_S
from tests.support.overlay_world import (
    add_worktree,
    commit,
    make_repo,
    overlay_enabled,  # noqa: F401 -- a fixture, used by name
    write_files,
)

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
    async def test_every_project_is_recorded_as_full_by_default(self, repo, graph_client, event_bus):
        settings = AtlasSettings(project_root=repo, embeddings=NO_EMBED)
        await graph_client.ensure_schema()

        await _index(settings, graph_client, event_bus)

        node = await _project(graph_client, repo.name)
        assert node["mode"] == "full"
        assert node["mode_reason"] == "overlay indexing is off ([worktrees] overlay)"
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

    Every verdict but the first needs ``[worktrees] overlay`` on: off, nothing reaches them."""

    async def test_overlay_off_answers_full(self, lane, base, graph_client):
        verdict = await overlay_eligibility(graph_client, AtlasSettings(project_root=lane, embeddings=NO_EMBED))

        assert verdict == Eligibility("full", "overlay indexing is off ([worktrees] overlay)")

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


# ---------------------------------------------------------------------------
# Storing an overlay (plan PR7)
# ---------------------------------------------------------------------------

_BASE_FILES: dict[str, str | bytes] = {
    "pkg/__init__.py": "",
    "pkg/core.py": "def keep():\n    return 1\n",
    "pkg/sub/__init__.py": "",
    "pkg/sub/leaf.py": "def leaf():\n    return 3\n",
    "app.py": "def app():\n    return 0\n",
    "crlf.py": b"def crlf():\r\n    return 4\r\n",
    "gone.py": "def gone():\n    return 5\n",
    "old.py": "def moved():\n    return 6\n",
    "wiki/x.md": "---\nid: x\nkind: note\n---\n\nSee [[y]].\n",
    "wiki/y.md": "---\nid: y\nkind: note\n---\n\nThe other one.\n",
}
# What the worktree changes, each a case of plan PR7's test list.
_LANE_EDITS: dict[str, str | bytes | None] = {
    "pkg/core.py": "\ndef keep():\n    return 1\n",  # a blank line only: shadowed, line numbers move (T6)
    "crlf.py": b"def crlf():\n    return 4\n",  # line endings only: not shadowed, not parsed (T6)
    "gone.py": None,  # deleted: a tombstone
    "old.py": None,  # renamed: a tombstone ...
    "new.py": "def moved():\n    return 6\n",  # ... plus an add
    "pkg/__init__.py": "VERSION = 2\n",  # a shadowed __init__.py: a Package twin (Hook B, C1)
    "extra/__init__.py": "",  # a package the base lacks: minted in the overlay
    "wiki/x.md": "---\nid: x\nkind: note\n---\n\nSee [[y]], again.\n",  # links a note it left unchanged (C27)
}
_OWN = {"pkg/core.py", "pkg/__init__.py", "extra/__init__.py", "new.py", "wiki/x.md"}
_SHADOW = _OWN | {"gone.py", "old.py"}


@pytest.fixture
async def world(tmp_path: Path, graph_client) -> dict[str, Any]:
    """A main checkout indexed in full, and a linked worktree of it carrying _LANE_EDITS, not
    indexed yet. Git config is isolated, so no checkout differs from its commit in line endings."""
    repo = make_repo(tmp_path / "proj", _BASE_FILES)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "lane edits", _LANE_EDITS)
    await graph_client.ensure_schema()
    return {
        "repo": repo,
        "lane": lane,
        "base": repo.name,
        "own": derive_project_name(lane),
        "base_settings": AtlasSettings(project_root=repo, embeddings=NO_EMBED),
        "settings": AtlasSettings(project_root=lane, embeddings=NO_EMBED),
    }


async def _index_base(world: dict[str, Any], graph_client, event_bus) -> None:
    await _index(world["base_settings"], graph_client, event_bus)


async def _shadow(graph_client, project: str) -> set[str]:
    inputs = await graph_client.get_view_inputs(project)
    assert inputs is not None
    return set(inputs["shadow_paths"])


async def _one(graph_client, query: str, **params: Any) -> Any:
    (row,) = await graph_client.execute(query, params)
    return next(iter(row.values()))


async def _holes(graph_client, w: str, lane: Path) -> list[str]:
    """Files in W's checkout its view shows no copy of: shadowed in the base, absent in W."""
    view = await resolve_view(graph_client, w)
    held = await graph_client.get_project_file_paths(w)
    hidden = {key.split("|", 1)[1] for key in view.shadow}
    return sorted(p for p in hidden if (lane / p).is_file() and p not in held)


@pytest.mark.usefixtures("overlay_enabled")
class TestOverlayStorage:
    async def test_an_overlay_stores_only_what_differs(self, world, graph_client, event_bus, parse_calls):
        """T6, tombstones, a rename, Hook B and the physical half of T3, in one index of W."""
        b, w = world["base"], world["own"]
        await _index_base(world, graph_client, event_bus)
        parse_calls.clear()

        result = await _index(world["settings"], graph_client, event_bus)

        node = await _project(graph_client, w)
        assert (node["mode"], node["base_project"]) == ("overlay", b), node.get("mode_reason")
        assert result.mode == "delta"
        assert await _shadow(graph_client, w) == _SHADOW
        assert await graph_client.get_project_file_paths(w) == _OWN
        # Only what differs from the base reaches the parser: not crlf.py (CRLF-only), not
        # app.py or the unchanged package.
        assert set(parse_calls) == _OWN

        # T6: the blank line is W's, so W's copy of keep() has W's line numbers, the base's
        # keeps the base's -- each read from the bytes of its own checkout.
        line = "MATCH (n:Callable {uid: $u}) RETURN n.line_start AS line"
        for project, root in ((w, world["lane"]), (b, world["repo"])):
            source = (root / "pkg" / "core.py").read_bytes().split(b"\n")
            assert await _one(graph_client, line, u=f"{project}:pkg.core.keep") == source.index(b"def keep():") + 1
        assert await _one(graph_client, line, u=f"{w}:pkg.core.keep") == 2

        # A deletion and a rename (W's view): the base's gone.py and old.py are hidden by
        # tombstones, W holds moved() at its new path, and crlf.py reads through to the base.
        view = await resolve_view(graph_client, w)
        assert {k for k in view.shadow if k.startswith(f"{b}|")} == {f"{b}|{p}" for p in _SHADOW}
        assert await _one(graph_client, "MATCH (n {uid: $u}) RETURN n.file_path AS fp", u=f"{w}:new.moved") == "new.py"
        held = "MATCH (n:Callable {project_name: $p}) RETURN collect(n.name) AS names"
        assert "gone" not in await _one(graph_client, held, p=w)
        assert "crlf" not in await _one(graph_client, held, p=w)

        # T3, physical half: no plain-typed edge crosses between W and B. Checked before the
        # OVL_ edges below, so a cross-project edge of the wrong type fails here by name.
        crossing = await graph_client.execute(
            "MATCH (a)-[r]->(c) WHERE a.project_name IN $ps AND c.project_name IN $ps "
            "AND a.project_name <> c.project_name AND NOT type(r) STARTS WITH 'OVL_' "
            "RETURN a.uid AS a, type(r) AS t, c.uid AS c",
            {"ps": [w, b]},
        )
        assert crossing == [], crossing

        # Hook B: W mints the shadowed package and the one the base lacks, not pkg.sub; its
        # twin of pkg reaches the base's pkg.sub by OVL_CONTAINS (plan C1).
        minted = await graph_client.execute(
            "MATCH (p:Package {project_name: $w}) RETURN p.qualified_name AS qn ORDER BY qn", {"w": w}
        )
        assert [r["qn"] for r in minted] == ["extra", "pkg"]
        bridge = await graph_client.execute(
            "MATCH (a {uid: $a})-[r:OVL_CONTAINS]->(c {uid: $c}) RETURN r.view AS view",
            {"a": f"{w}:pkg", "c": f"{b}:pkg.sub"},
        )
        assert [r["view"] for r in bridge] == [w]

        # C27: W's changed note links the base's unchanged one by OVL_LINKS_TO, never plain.
        links = await graph_client.execute(
            "MATCH (x:Note {project_name: $w, file_path: 'wiki/x.md'})-[r]->(y:Note) "
            "RETURN type(r) AS t, y.project_name AS p, r.view AS view",
            {"w": w},
        )
        assert [(r["t"], r["p"], r["view"]) for r in links] == [("OVL_LINKS_TO", b, w)]

        # The base state W reconciled against, so its answers are not flagged stale (ADR-0057 §4).
        base_node = await _project(graph_client, b)
        node = await _project(graph_client, w)
        assert (node["base_epoch_seen"], node["base_generation_seen"]) == (
            base_node["content_epoch"],
            base_node["base_generation"],
        )

    async def test_a_file_reverted_to_the_base_leaves_the_overlay(self, world, graph_client, event_bus, parse_calls):
        """S shrinks, W's entities for it go, and so does the Package twin of a reverted
        __init__.py with its OVL_CONTAINS; files W still changes are not re-parsed."""
        b, w, lane = world["base"], world["own"], world["lane"]
        await _index_base(world, graph_client, event_bus)
        await _index(world["settings"], graph_client, event_bus)
        commit(lane, "revert", {p: _BASE_FILES[p] for p in ("pkg/core.py", "pkg/__init__.py")})
        parse_calls.clear()

        await _index(world["settings"], graph_client, event_bus)

        reverted = {"pkg/core.py", "pkg/__init__.py"}
        assert await _shadow(graph_client, w) == _SHADOW - reverted
        assert await graph_client.get_project_file_paths(w) == _OWN - reverted
        packages = await graph_client.execute(
            "MATCH (p:Package {project_name: $w}) RETURN p.qualified_name AS qn", {"w": w}
        )
        assert [r["qn"] for r in packages] == ["extra"]
        assert await _one(graph_client, "MATCH ()-[r:OVL_CONTAINS {view: $w}]->() RETURN count(r) AS n", w=w) == 0
        # A note carries no file_hash, so it is re-parsed whenever it is published, as in a
        # full project; every other file W still changes is skipped by its own hash gate.
        assert set(parse_calls) <= {"wiki/x.md"}, parse_calls
        assert await _one(graph_client, "MATCH (n {uid: $u}) RETURN count(n) AS n", u=f"{b}:pkg.core.keep") == 1

    async def test_the_shadow_set_never_hides_a_file_the_overlay_has_no_copy_of(
        self, world, graph_client, event_bus, monkeypatch
    ):
        """The write order under a crash (plan PR7 risks): a path present in W enters S only
        once W's nodes for it exist, and leaves S before they are deleted. Either way round a
        crash in between would leave a hole -- the base's copy hidden, W's absent."""
        w, lane = world["own"], world["lane"]
        await _index_base(world, graph_client, event_bus)
        holes: list[tuple[str, str]] = []
        set_state, delete_file = graph_client.set_overlay_state, graph_client.delete_file_entities

        async def checked_state(project: str, **kwargs: Any) -> None:
            if project == w and kwargs.get("shadow_paths") is not None:
                held = await graph_client.get_project_file_paths(w)
                holes.extend(
                    ("S before nodes", p) for p in kwargs["shadow_paths"] if (lane / p).is_file() and p not in held
                )
            await set_state(project, **kwargs)

        async def checked_delete(project: str, file_path: str) -> list[str]:
            if project == w and (lane / file_path).is_file() and file_path in await _shadow(graph_client, w):
                holes.append(("nodes before S", file_path))
            return await delete_file(project, file_path)

        monkeypatch.setattr(graph_client, "set_overlay_state", checked_state)
        monkeypatch.setattr(graph_client, "delete_file_entities", checked_delete)

        await _index(world["settings"], graph_client, event_bus)
        commit(lane, "revert", {"pkg/core.py": _BASE_FILES["pkg/core.py"]})
        await _index(world["settings"], graph_client, event_bus)

        assert holes == []
        assert "pkg/core.py" not in await _shadow(graph_client, w)

    async def test_a_failure_between_the_upsert_and_the_shadow_write_leaves_a_duplicate_not_a_hole(
        self, world, graph_client, event_bus, monkeypatch
    ):
        """The crash the write order exists for, injected (plan PR7 risks): W's nodes for a
        changed file are written, the shadow-set write after them fails. The view then shows
        both copies -- a duplicate, which the next run repairs -- and never neither."""
        b, w, lane = world["base"], world["own"], world["lane"]
        await _index_base(world, graph_client, event_bus)
        await _index(world["settings"], graph_client, event_bus)
        write_files(lane, {"app.py": "def app():\n    return 9\n"})

        with monkeypatch.context() as mp:
            set_state = graph_client.set_overlay_state

            async def failing(project: str, **kwargs: Any) -> None:
                if project == w and "app.py" in (kwargs.get("shadow_paths") or ()):
                    raise RuntimeError("injected: crashed before the shadow-set write")
                await set_state(project, **kwargs)

            mp.setattr(graph_client, "set_overlay_state", failing)
            consumer = ASTConsumer(event_bus, graph_client, world["settings"], project_root=lane)
            event = FileChanged(path="app.py", change_type="modified", project_name=w, project_root=str(lane))
            with pytest.raises(RuntimeError, match="injected"):  # at the batch's flush, after its upsert
                await consumer.process_batch([event], "crash")

        assert "app.py" in await graph_client.get_project_file_paths(w), "the upsert landed"
        assert f"{b}|app.py" not in (await resolve_view(graph_client, w)).shadow, "the base's copy still shows"
        assert await _holes(graph_client, w, lane) == []

        await _index(world["settings"], graph_client, event_bus)

        assert "app.py" in await _shadow(graph_client, w), "the next run closes the duplicate"
        assert await _holes(graph_client, w, lane) == []

    async def test_a_failure_between_the_shadow_removal_and_the_delete_leaves_a_duplicate_not_a_hole(
        self, world, graph_client, event_bus, monkeypatch
    ):
        """The revert's half of the same rule, injected: the path leaves the shadow set, the
        delete of W's copy fails. Both copies show until the next run reverts it again."""
        b, w, lane = world["base"], world["own"], world["lane"]
        await _index_base(world, graph_client, event_bus)
        await _index(world["settings"], graph_client, event_bus)
        write_files(lane, {"pkg/core.py": _BASE_FILES["pkg/core.py"]})

        with monkeypatch.context() as mp:
            delete_file = graph_client.delete_file_entities

            async def failing(project: str, file_path: str) -> list[str]:
                if (project, file_path) == (w, "pkg/core.py"):
                    raise RuntimeError("injected: crashed before the delete")
                return await delete_file(project, file_path)

            mp.setattr(graph_client, "delete_file_entities", failing)
            consumer = ASTConsumer(event_bus, graph_client, world["settings"], project_root=lane)
            event = FileChanged(path="pkg/core.py", change_type="modified", project_name=w, project_root=str(lane))
            with pytest.raises(RuntimeError, match="injected"):
                await consumer.process_batch([event], "crash")

        assert "pkg/core.py" in await graph_client.get_project_file_paths(w), "W's copy is still there"
        assert f"{b}|pkg/core.py" not in (await resolve_view(graph_client, w)).shadow, "and so is the base's"
        assert await _holes(graph_client, w, lane) == []

        await _index(world["settings"], graph_client, event_bus)

        assert "pkg/core.py" not in await graph_client.get_project_file_paths(w), "the next run reverts it"
        assert "pkg/core.py" not in await _shadow(graph_client, w)
        assert await _holes(graph_client, w, lane) == []

    async def test_a_consumer_on_its_own_writes_the_overlay(self, world, graph_client, event_bus):
        """Plan C5: the AST stage reads the overlay state itself, so a watcher's or a daemon's
        consumer stores W exactly as an index run does -- without the orchestrator's help."""
        b, w, lane = world["base"], world["own"], world["lane"]
        await _index_base(world, graph_client, event_bus)
        await _index(world["settings"], graph_client, event_bus)
        graph_client.set_overlay(w, None)  # nothing the orchestrator registered survives
        write_files(lane, {"app.py": None, "pkg/sub/leaf.py": "def leaf():\n    return 30\n"})
        consumer = ASTConsumer(event_bus, graph_client, world["settings"], project_root=lane)
        events: list[Event] = [
            FileChanged(path=p, change_type=c, project_name=w, project_root=str(lane))
            for p, c in (("app.py", "deleted"), ("pkg/sub/leaf.py", "modified"))
        ]

        await consumer.process_batch(events, "watch")
        await consumer._flush_deferred_resolution(final=True)

        assert await _shadow(graph_client, w) == _SHADOW | {"app.py", "pkg/sub/leaf.py"}
        assert "pkg/sub/leaf.py" in await graph_client.get_project_file_paths(w)
        assert graph_client._overlays[w].base == b

    async def test_an_overlay_that_only_deleted_files_is_indexed_for_the_hooks(
        self, tmp_path, graph_client, event_bus, settings
    ):
        """C27: an overlay with no entities of its own is still the worktree's graph project, so
        a grep hook answers from its view -- a name it deleted is not shown from main's nodes."""
        repo = make_repo(tmp_path / "proj", _BASE_FILES)
        lane = add_worktree(repo, tmp_path / "lane", "lane")
        commit(lane, "delete", {"app.py": None})
        await graph_client.ensure_schema()
        await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
        w = derive_project_name(lane)
        await _index(AtlasSettings(project_root=lane, embeddings=NO_EMBED), graph_client, event_bus)
        assert await graph_client.count_entities(w) == 0

        mg = settings.memgraph
        ctx = {
            "project": w,
            "backend": "memgraph",
            "uri": f"bolt://{mg.host}:{mg.port}",
            "timeout_s": settings.health.connect_timeout_s,
            "linked_worktree": True,
        }
        picked = hooks._pick_project(ctx, hooks._run(ctx, hooks._count_query(ctx), projects=[w, repo.name]))

        assert picked.get("graph_project") == w, picked
        assert {r["name"] for r in hooks.lookup(picked, ["app", "keep"])} == {"keep"}

    async def test_a_base_being_rebuilt_makes_the_run_wait(self, world, graph_client, event_bus):
        """Plan D12: while the base's lease is held under an older key, W indexes nothing."""
        b, w = world["base"], world["own"]
        await _index_base(world, graph_client, event_bus)
        await graph_client.execute_write("MATCH (p:Project {name: $p}) SET p.extraction_key = 'older'", {"p": b})

        async with _indexing(world["settings"], b):
            result = await _index(world["settings"], graph_client, event_bus)

        assert (result.mode, result.files_published) == ("wait", 0)
        assert await graph_client.get_project_status(w) == []

    async def test_an_overlay_note_link_keeps_the_base_note_out_of_the_orphans(self, world, graph_client, event_bus):
        """C27: knowledge_health's orphan check in W's view counts W's link to the base's note y.
        Without OVL_LINKS_TO, W's x links nothing and the base's x is shadowed: both orphans."""
        b, w = world["base"], world["own"]
        await _index_base(world, graph_client, event_bus)
        await _index(world["settings"], graph_client, event_bus)

        orphans = await graph_client.get_orphan_notes(view=await resolve_view(graph_client, w))
        assert {(r["project_name"], r["file_path"]) for r in orphans} == set()
        base_orphans = await graph_client.get_orphan_notes(view=await resolve_view(graph_client, b))
        assert {(r["project_name"], r["file_path"]) for r in base_orphans} == set()

    async def test_a_scoped_run_decides_nothing_outside_its_scope(self, world, graph_client, event_bus):
        """A --scope run scans a subset: a base file outside it is not a tombstone, and a held
        file outside it is not lost. Read as the whole checkout, one scoped run would hide every
        other base file behind nothing and delete W's own copies of the rest."""
        b, w, lane = world["base"], world["own"], world["lane"]
        await _index_base(world, graph_client, event_bus)
        await _index(world["settings"], graph_client, event_bus)
        seen = (await _project(graph_client, w))["base_epoch_seen"]
        await graph_client.bump_content_epoch([b])
        write_files(lane, {"pkg/core.py": "def keep():\n    return 10\n"})

        await _index(world["settings"], graph_client, event_bus, scope_paths=["pkg"])

        assert await _shadow(graph_client, w) == _SHADOW
        assert await graph_client.get_project_file_paths(w) == _OWN
        assert await _holes(graph_client, w, lane) == []
        # Only the subset was diffed, so the base state is not recorded as reconciled.
        assert (await _project(graph_client, w))["base_epoch_seen"] == seen
        # The twin of the shadowed pkg/__init__.py keeps its bridge to the base's pkg.sub.
        bridges = await _one(
            graph_client,
            "MATCH ({uid: $a})-[r:OVL_CONTAINS {view: $w}]->({uid: $c}) RETURN count(r) AS n",
            a=f"{w}:pkg",
            c=f"{b}:pkg.sub",
            w=w,
        )
        assert bridges == 1

    async def test_a_first_scoped_run_hides_only_what_it_diffed(self, world, graph_client, event_bus):
        """The same on a worktree's first index: only the scoped files it diffed are shadowed."""
        w, lane = world["own"], world["lane"]
        await _index_base(world, graph_client, event_bus)

        await _index(world["settings"], graph_client, event_bus, scope_paths=["pkg"])

        assert await _shadow(graph_client, w) == {"pkg/core.py", "pkg/__init__.py"}
        assert await _holes(graph_client, w, lane) == []
        assert (await _project(graph_client, w)).get("base_epoch_seen") is None

    async def test_a_configured_scope_decides_nothing_outside_it(self, world, graph_client, event_bus):
        """A ``[scope] paths`` in the settings narrows the scan exactly as --scope does, so the
        overlay decision must be narrowed the same way: the scan is not the whole checkout."""
        w, lane = world["own"], world["lane"]
        await _index_base(world, graph_client, event_bus)
        await _index(world["settings"], graph_client, event_bus)
        write_files(lane, {"pkg/core.py": "def keep():\n    return 10\n"})
        scoped = AtlasSettings(project_root=lane, embeddings=NO_EMBED, scope=ScopeSettings(paths=["pkg"]))

        await _index(scoped, graph_client, event_bus)

        assert await _shadow(graph_client, w) == _SHADOW
        assert await graph_client.get_project_file_paths(w) == _OWN
        assert await _holes(graph_client, w, lane) == []

    async def test_turning_the_setting_off_rebuilds_the_full_copy(self, world, graph_client, event_bus, monkeypatch):
        """An overlay holds only what differs, so one recorded as full without the rest would
        silently answer for a handful of files."""
        w = world["own"]
        await _index_base(world, graph_client, event_bus)
        await _index(world["settings"], graph_client, event_bus)
        assert await graph_client.get_project_file_paths(w) == _OWN
        monkeypatch.setenv("ATLAS_WORKTREES__OVERLAY", "false")
        settings = AtlasSettings(project_root=world["lane"], embeddings=NO_EMBED)

        await _index(settings, graph_client, event_bus)

        node = await _project(graph_client, w)
        assert (node["mode"], node.get("base_project")) == ("full", None)
        in_base = await graph_client.get_project_file_paths(world["base"])
        assert await graph_client.get_project_file_paths(w) == (in_base - {"gone.py", "old.py"}) | _OWN
        assert not (await resolve_view(graph_client, w)).shadow
        overlay_edges = "MATCH (n {project_name: $w})-[r]-() WHERE type(r) STARTS WITH 'OVL_' RETURN count(r) AS c"
        assert await _one(graph_client, overlay_edges, w=w) == 0

    @pytest.mark.parametrize("scope", [["pkg"], None], ids=["scoped", "unscoped"])
    async def test_a_scoped_rebuild_of_a_full_copy_says_what_it_left_to_the_base(
        self, world, graph_client, event_bus, monkeypatch, scope
    ):
        """Plan D19 under --scope: the switch deletes W's whole full copy, but only the scope is
        re-indexed, so every other file reads through to the base until an unscoped run. That is
        said out loud; an unscoped switch re-indexes everything and has nothing to add."""
        b, w = world["base"], world["own"]
        await _index_base(world, graph_client, event_bus)
        with monkeypatch.context() as mp:
            mp.setenv("ATLAS_WORKTREES__OVERLAY", "false")
            settings = AtlasSettings(project_root=world["lane"], embeddings=NO_EMBED)
            await _index(settings, graph_client, event_bus)
        assert (await _project(graph_client, w))["mode"] == "full"
        warnings: list[str] = []
        sink = logger.add(lambda msg: warnings.append(str(msg)), level="WARNING", format="{message}")
        try:
            await _index(world["settings"], graph_client, event_bus, scope_paths=scope)
        finally:
            logger.remove(sink)

        assert any(m.startswith(f"'{w}' was indexed in full; rebuilding it as an overlay") for m in warnings), warnings
        message = (
            f"Scoped run on '{w}': its full copy is removed but only pkg is re-indexed; "
            f"files outside it show base '{b}' until an unscoped index run"
        )
        expected = [message] if scope else []
        assert [m.strip() for m in warnings if m.startswith("Scoped run on")] == expected


_MONO_BASE: dict[str, str | bytes] = {
    "tool.py": "def tool():\n    return 0\n",
    "services/auth/pyproject.toml": '[project]\nname = "auth"\n',
    "services/auth/auth/__init__.py": "",
    "services/auth/auth/service.py": "def login():\n    return 1\n",
}


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_monorepo_sub_project_shadows_by_its_own_relative_paths(tmp_path, graph_client, event_bus):
    """The plan's first-day check: a sub-project stores file_paths relative to its own root,
    and its overlay's shadow set uses the same convention against its paired base sub-project,
    so the view's key ``B/sub|path`` meets the base node's ``project_name|file_path``."""
    repo = make_repo(tmp_path / "mono", _MONO_BASE)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "edit", {"services/auth/auth/service.py": "def login():\n    return 2\n"})
    await graph_client.ensure_schema()
    for root in (repo, lane):
        await index_monorepo(
            AtlasSettings(project_root=root, embeddings=NO_EMBED),
            graph_client,
            event_bus,
            drain_timeout_s=TEST_DRAIN_TIMEOUT_S,
            limiter=unpaced(),
        )
    b_sub, w_sub = f"{repo.name}/auth", f"{derive_project_name(lane)}/auth"

    base_paths = await graph_client.get_project_file_paths(b_sub)
    assert "auth/service.py" in base_paths, base_paths
    inputs = await graph_client.get_view_inputs(w_sub)
    assert inputs is not None
    assert (inputs["mode"], inputs["base_project"], inputs["shadow_paths"]) == ("overlay", b_sub, ["auth/service.py"])
    view = await resolve_view(graph_client, derive_project_name(lane))
    assert f"{b_sub}|auth/service.py" in view.shadow


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_configured_scope_narrows_a_monorepo_overlay_in_each_project_s_own_paths(
    tmp_path, graph_client, event_bus
):
    """A ``[scope] paths`` narrows the sub-project's scan (translated to its own root) and the
    root project's scan: each overlay decision is narrowed by the same paths, in the same
    convention, or one scoped run tombstones every base file outside them and deletes W's own
    copies of the rest. Each project has an unchanged base file outside the scope (``lib.py``,
    ``pyproject.toml``) and a file of W's own outside it (``tool.py``, ``extra/helper.py``)."""
    repo = make_repo(
        tmp_path / "mono",
        {
            **_MONO_BASE,
            "lib.py": "def lib():\n    return 0\n",
            "tools/a.py": "def a():\n    return 0\n",
            "services/auth/extra/helper.py": "def h():\n    return 0\n",
        },
    )
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    edits = {
        "tool.py": "def tool():\n    return 1\n",
        "tools/a.py": "def a():\n    return 1\n",
        "services/auth/auth/service.py": "def login():\n    return 2\n",
        "services/auth/extra/helper.py": "def h():\n    return 1\n",
    }
    commit(lane, "edit", edits)
    await graph_client.ensure_schema()

    async def index(root: Path, scope: list[str] | None = None) -> None:
        settings = AtlasSettings(project_root=root, embeddings=NO_EMBED, scope=ScopeSettings(paths=scope or []))
        await index_monorepo(settings, graph_client, event_bus, drain_timeout_s=TEST_DRAIN_TIMEOUT_S, limiter=unpaced())

    await index(repo)
    await index(lane)
    write_files(
        lane,
        {
            "tools/a.py": "def a():\n    return 2\n",
            "services/auth/auth/service.py": "def login():\n    return 3\n",
            # Inside the scope, so a tombstone: proves the sub's scope is in its own paths.
            "services/auth/auth/__init__.py": None,
        },
    )

    await index(lane, ["services/auth/auth", "tools"])

    w_root = derive_project_name(lane)
    sub_own = {"auth/service.py", "extra/helper.py"}
    expected = {
        w_root: (lane, {"tool.py", "tools/a.py"}, {"tool.py", "tools/a.py"}),
        f"{w_root}/auth": (lane / "services" / "auth", sub_own | {"auth/__init__.py"}, sub_own),
    }
    for project, (root, shadow, own) in expected.items():
        inputs = await graph_client.get_view_inputs(project)
        assert inputs is not None
        held = await graph_client.get_project_file_paths(project)
        assert (set(inputs["shadow_paths"]), held) == (shadow, own), project
        assert [p for p in inputs["shadow_paths"] if (root / p).is_file() and p not in held] == [], project


# ---------------------------------------------------------------------------
# Resolving an overlay (plan PR8a)
# ---------------------------------------------------------------------------

_RES_BASE: dict[str, str | bytes] = {
    "pyproject.toml": '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["loguru>=0.7"]\n',
    "lib/__init__.py": "",
    "lib/base_mod.py": (
        "class Base:\n"
        "    def __init__(self):\n"
        "        self.v = 1\n\n"
        "    def method(self):\n"
        "        return 1\n\n\n"
        "class Other:\n"
        "    pass\n\n\n"
        "def helper():\n"
        "    return 2\n"
    ),
    "lib/log.py": (
        "import os\nfrom typing import TYPE_CHECKING\n\nfrom loguru import logger\n\n\n"
        "def log():\n    logger.info(os.getenv('PR8A_VAR'))\n"
    ),
    "lib/errors.py": "class E(Exception):\n    pass\n",
    "lib/shadowed.py": "def dup():\n    return 7\n\n\ndef stay():\n    return 8\n",
    "app.py": "def app():\n    return 0\n",
    "gopkg/t.go": "package gopkg\n\ntype T struct{}\n",
    "gopkg/m.go": "package gopkg\n\nfunc (t T) M() {}\n",
    "gopkg/h.go": "package gopkg\n\nfunc (t T) H() {}\n",
    "wiki/x.md": "---\nid: x\nkind: note\n---\n\nSee [[y]].\n",
    "wiki/y.md": "---\nid: y\nkind: note\n---\n\nThe other one.\n",
    "wiki/gone.md": "---\nid: gone\nkind: note\n---\n\nDeleted in the worktree.\n",
}
_RES_LANE: dict[str, str | bytes | None] = {
    "app.py": (
        "import os\n"
        "from typing import TYPE_CHECKING\n\n"
        "from loguru import logger, pr8a_missing\n\n"
        "from lib import shadowed\n"
        "from lib.base_mod import Base, helper\n\n"
        "if TYPE_CHECKING:\n"
        "    from lib.base_mod import Other\n\n\n"
        "class Child(Base):\n"
        "    pass\n\n\n"
        "class MyErr(Exception):\n"
        "    pass\n\n\n"
        "def run(x: Base) -> int:\n"
        "    logger.info(os.getenv('PR8A_VAR'))\n"
        "    Base()\n"
        "    return helper()\n\n\n"
        "def again():\n"
        "    return dup()\n"
    ),
    "lib/shadowed.py": "def stay():\n    return 8\n",  # dup() moved out
    "lib/moved.py": "def dup():\n    return 7\n",
    "gopkg/m.go": "package gopkg\n\nfunc (t T) M() {}\n\nfunc (t T) N() {\n\tt.H()\n}\n",
    "wiki/x.md": "---\nid: x\nkind: note\n---\n\nSee [[y]] and [[gone]].\n",
    "wiki/gone.md": None,
    "wiki/w.md": "---\nid: w\nkind: note\nsupersedes: [y]\nderived_from: [y]\n---\n\nNewer.\n",
}


@pytest.fixture
async def resolved(tmp_path: Path, graph_client, event_bus) -> dict[str, Any]:
    """_RES_BASE indexed in full, and a linked worktree carrying _RES_LANE indexed as its overlay."""
    repo = make_repo(tmp_path / "proj", _RES_BASE)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "lane edits", _RES_LANE)
    await graph_client.ensure_schema()
    world = {
        "repo": repo,
        "lane": lane,
        "base": repo.name,
        "own": derive_project_name(lane),
        "base_settings": AtlasSettings(project_root=repo, embeddings=NO_EMBED),
        "settings": AtlasSettings(project_root=lane, embeddings=NO_EMBED),
    }
    await _index(world["base_settings"], graph_client, event_bus)
    await _index(world["settings"], graph_client, event_bus)
    assert (await _project(graph_client, world["own"]))["mode"] == "overlay"
    return world


async def _w_edges(graph_client, w: str) -> set[tuple[str, str, str, str | None]]:
    """Every edge touching W or carrying W's view: (from uid, type, to uid, view)."""
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE a.project_name = $w OR c.project_name = $w OR r.view = $w "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, r.view AS view",
        {"w": w},
    )
    return {(r["a"], r["t"], r["c"], r["view"]) for r in rows}


async def _edge_props(graph_client, w: str) -> list[tuple[str, str, str, list]]:
    """The edges of :func:`_w_edges` with their properties, sorted: an idempotence snapshot."""
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE a.project_name = $w OR c.project_name = $w OR r.view = $w "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, properties(r) AS props",
        {"w": w},
    )
    return sorted((r["a"], r["t"], r["c"], sorted(r["props"].items())) for r in rows)


async def _assert_isolated(graph_client, w: str) -> None:
    """T3, physical half: no plain-typed edge joins W to another project (its base or
    `_global`), and every OVL_ edge touching W is of W's own view."""
    rows = await graph_client.execute(
        "MATCH (a)-[r]->(c) WHERE (a.project_name = $w OR c.project_name = $w OR r.view = $w) "
        "AND ((a.project_name <> c.project_name AND NOT type(r) STARTS WITH 'OVL_') "
        "OR (type(r) STARTS WITH 'OVL_' AND r.view <> $w)) "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, r.view AS view",
        {"w": w},
    )
    assert rows == [], rows


@pytest.mark.usefixtures("overlay_enabled")
class TestOverlayResolution:
    """An overlay's references into its unchanged base are OVL_<T> {view: W} edges (plan PR8a)."""

    async def test_calls_into_the_base_are_overlay_edges_with_the_calls_facts(self, resolved, graph_client):
        b, w = resolved["base"], resolved["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:app.run", "OVL_CALLS", f"{b}:lib.base_mod.helper", w) in edges
        facts = await graph_client.execute(
            "MATCH ({uid: $a})-[r:OVL_CALLS]->({uid: $c}) RETURN r.confidence AS c, r.strategy AS s, r.weight AS wt",
            {"a": f"{w}:app.run", "c": f"{b}:lib.base_mod.helper"},
        )
        assert len(facts) == 1
        assert all(v is not None for v in facts[0].values()), facts
        # A call into W's own copy stays plain.
        assert (f"{w}:app.again", "CALLS", f"{w}:lib.moved.dup", None) in edges
        await _assert_isolated(graph_client, w)

    async def test_constructor_and_receiver_calls_resolve_through_the_base(self, resolved, graph_client):
        """A constructor call of a base class reaches its __init__; a Go method W added to a
        base type calls, through its receiver, a method defined in an unchanged base file."""
        b, w = resolved["base"], resolved["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:app.run", "OVL_CALLS", f"{b}:lib.base_mod.Base.__init__", w) in edges
        assert (f"{w}:gopkg.m.T.N", "OVL_CALLS", f"{b}:gopkg.h.T.H", w) in edges

    async def test_a_function_moved_out_of_a_changed_file_is_not_a_base_candidate(self, resolved, graph_client):
        """The shadow set is written before the flush resolves: the base's dup() lives in
        lib/shadowed.py, which W changed in that same flush, so it is no candidate -- no
        ambiguous fan-out to it, and no OVL_ edge into any node of a shadowed file."""
        b, w = resolved["base"], resolved["own"]
        into_shadowed = await graph_client.execute(
            "MATCH (a)-[r]->(c) WHERE r.view = $w AND c.project_name = $b AND c.file_path IN $shadow "
            "RETURN a.uid AS a, type(r) AS t, c.uid AS c",
            {"w": w, "b": b, "shadow": sorted(await _shadow(graph_client, w))},
        )
        assert into_shadowed == []
        calls = await graph_client.execute(
            "MATCH ({uid: $a})-[r]->(c) WHERE type(r) IN ['CALLS', 'OVL_CALLS'] "
            "RETURN c.uid AS c, r.confidence AS conf",
            {"a": f"{w}:app.again"},
        )
        assert [r["c"] for r in calls] == [f"{w}:lib.moved.dup"], calls

    async def test_imports(self, resolved, graph_client):
        b, w = resolved["base"], resolved["own"]
        edges = await _w_edges(graph_client, w)

        for target in ("lib.base_mod.Base", "lib.base_mod.helper"):
            assert (f"{w}:app", "OVL_IMPORTS", f"{b}:{target}", w) in edges
        type_only = await _one(
            graph_client,
            "MATCH ({uid: $a})-[r:OVL_IMPORTS]->({uid: $c}) RETURN r.type_only AS t",
            a=f"{w}:app",
            c=f"{b}:lib.base_mod.Other",
        )
        assert type_only is True
        # A module W shadowed resolves to W's twin, plainly, never to the base's copy.
        assert (f"{w}:app", "IMPORTS", f"{w}:lib.shadowed", None) in edges
        assert not any(c == f"{b}:lib.shadowed" for _, _, c, _ in edges)
        await _assert_isolated(graph_client, w)

    async def test_external_imports_reuse_the_base_stubs(self, resolved, graph_client):
        """W mints no ExternalPackage, and an ExternalSymbol only for the one name its base
        never had -- under the base's package, joined to it by OVL_CONTAINS."""
        b, w = resolved["base"], resolved["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:app", "OVL_IMPORTS", f"{b}:ext/pypi/loguru.logger", w) in edges
        assert (f"{w}:app", "OVL_IMPORTS", f"{b}:ext/pypi/typing.TYPE_CHECKING", w) in edges
        packages = await graph_client.execute(
            "MATCH (n:ExternalPackage {project_name: $w}) RETURN n.uid AS u", {"w": w}
        )
        assert packages == []
        symbols = await graph_client.execute("MATCH (n:ExternalSymbol {project_name: $w}) RETURN n.uid AS u", {"w": w})
        minted = f"{w}:ext/pypi/loguru.pr8a_missing"
        assert [r["u"] for r in symbols] == [minted]
        assert (f"{b}:ext/pypi/loguru", "OVL_CONTAINS", minted, w) in edges
        assert (f"{w}:app", "IMPORTS", minted, None) in edges
        await _assert_isolated(graph_client, w)

    async def test_inheritance_and_type_references(self, resolved, graph_client):
        b, w = resolved["base"], resolved["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:app.Child", "OVL_INHERITS", f"{b}:lib.base_mod.Base", w) in edges
        # The builtins stub is the base's: W mints none of its own.
        assert (f"{w}:app.MyErr", "OVL_INHERITS", f"{b}:ext/pypi/builtins.Exception", w) in edges
        assert (f"{w}:app.run", "OVL_USES_TYPE", f"{b}:lib.base_mod.Base", w) in edges
        await _assert_isolated(graph_client, w)

    async def test_a_member_added_to_a_base_type_is_defined_by_it(self, resolved, graph_client, event_bus):
        """Go: W's methods in a changed file, on a type in an unchanged base file, hang off the
        base TypeDef by OVL_DEFINES. A re-parse of that file by the base keeps them."""
        b, w, repo = resolved["base"], resolved["own"], resolved["repo"]
        members = {(f"{b}:gopkg.t.T", "OVL_DEFINES", f"{w}:gopkg.m.T.{m}", w) for m in ("M", "N")}
        assert members <= await _w_edges(graph_client, w)

        commit(repo, "touch T", {"gopkg/t.go": "package gopkg\n\n// T is a type.\ntype T struct{}\n"})
        await _index(resolved["base_settings"], graph_client, event_bus)

        assert members <= await _w_edges(graph_client, w)

    async def test_notes_link_supersede_and_derive_from_an_unchanged_base_note(self, resolved, graph_client):
        b, w = resolved["base"], resolved["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:note:x", "OVL_LINKS_TO", f"{b}:note:y", w) in edges
        assert (f"{w}:note:w", "OVL_SUPERSEDES", f"{b}:note:y", w) in edges
        assert (f"{w}:note:w", "OVL_DERIVED_FROM", f"{b}:note:y", w) in edges
        # A note W deleted has nothing to link to: no edge to either copy.
        assert not any(c.endswith(":note:gone") for _, _, c, _ in edges), edges
        await _assert_isolated(graph_client, w)

    async def test_env_reads_and_manifest_dependencies(self, resolved, graph_client):
        b, w = resolved["base"], resolved["own"]
        env = await graph_client.execute(
            "MATCH ({uid: $a})-[r]->(e:EnvVar) RETURN type(r) AS t, e.project_name AS p, r.view AS view",
            {"a": f"{w}:app.run"},
        )
        assert [(r["t"], r["p"], r["view"]) for r in env] == [("OVL_READS_ENV", "_global", w)]
        deps = await graph_client.execute(
            "MATCH (:Project {uid: $w})-[r]->(ep:ExternalPackage) RETURN type(r) AS t, ep.uid AS u, "
            "r.view AS view, r.version AS version",
            {"w": w},
        )
        assert [(r["t"], r["u"], r["view"]) for r in deps] == [("OVL_DEPENDS_ON", f"{b}:ext/pypi/loguru", w)]
        assert deps[0]["version"]
        await _assert_isolated(graph_client, w)

    async def test_a_manifest_that_drops_a_package_drops_its_overlay_dependency(
        self, resolved, graph_client, event_bus
    ):
        """The OVL_DEPENDS_ON set is replaced, like the plain one: a package W's manifest no
        longer names loses its edge, even though the base still holds the package."""
        b, w = resolved["base"], resolved["own"]
        manifest = _RES_BASE["pyproject.toml"]
        assert isinstance(manifest, str)
        commit(resolved["lane"], "swap dependency", {"pyproject.toml": manifest.replace("loguru>=0.7", "attrs>=23")})

        await _index(resolved["settings"], graph_client, event_bus)

        deps = await graph_client.execute(
            "MATCH (:Project {uid: $w})-[r]->(ep:ExternalPackage) RETURN type(r) AS t, ep.uid AS u", {"w": w}
        )
        assert deps == []
        assert await _one(graph_client, "MATCH (n {uid: $u}) RETURN count(n) AS n", u=f"{b}:ext/pypi/loguru") == 1
        await _assert_isolated(graph_client, w)

    async def test_main_deleting_a_called_function_takes_the_overlay_edge_with_it(
        self, resolved, graph_client, event_bus
    ):
        """T5: the base deletes helper(); the node goes -- no zombie kept alive for W -- and so
        do W's OVL_CALLS and OVL_IMPORTS into it."""
        b, w, repo = resolved["base"], resolved["own"], resolved["repo"]
        helper = f"{b}:lib.base_mod.helper"
        assert (f"{w}:app.run", "OVL_CALLS", helper, w) in await _w_edges(graph_client, w)
        source = _RES_BASE["lib/base_mod.py"]
        assert isinstance(source, str)
        commit(repo, "drop helper", {"lib/base_mod.py": source.split("\n\n\ndef helper")[0] + "\n"})

        await _index(resolved["base_settings"], graph_client, event_bus)

        assert await _one(graph_client, "MATCH (n {uid: $u}) RETURN count(n) AS n", u=helper) == 0
        assert not any(c == helper for _, _, c, _ in await _w_edges(graph_client, w))
        await _assert_isolated(graph_client, w)

    async def test_a_second_run_leaves_the_edges_as_they_were(self, resolved, graph_client, event_bus):
        w = resolved["own"]
        before = await _edge_props(graph_client, w)

        await _index(resolved["settings"], graph_client, event_bus, full_reindex=True)

        assert await _edge_props(graph_client, w) == before
        await _assert_isolated(graph_client, w)

    @pytest.mark.xfail(
        strict=True,
        reason="gap: nothing re-resolves W's unchanged files when a path enters the shadow set, so "
        "their OVL_ edges keep pointing at the base copy the view now hides (also hits a first "
        "index spanning several flushes)",
    )
    async def test_a_base_file_w_starts_changing_later_takes_its_callers_along(self, resolved, graph_client, event_bus):
        """app.py (unchanged this run) calls the base's helper(); W then edits lib/base_mod.py,
        keeping helper(). In W's view run() still calls helper() -- now W's twin."""
        w = resolved["own"]
        source = _RES_BASE["lib/base_mod.py"]
        assert isinstance(source, str)
        commit(resolved["lane"], "touch base_mod", {"lib/base_mod.py": "# edited in W\n" + source})

        await _index(resolved["settings"], graph_client, event_bus)

        assert "lib/base_mod.py" in await _shadow(graph_client, w)
        assert (f"{w}:app.run", "CALLS", f"{w}:lib.base_mod.helper", None) in await _w_edges(graph_client, w)

    @pytest.mark.xfail(
        strict=True,
        reason="gap: a revert deletes W's twin through the zombie-preserving delete, so W's own plain "
        "in-edges keep it alive beside the base copy, and nothing re-points them at the base",
    )
    async def test_a_reverted_file_hands_its_importers_back_to_the_base(self, resolved, graph_client, event_bus):
        b, w = resolved["base"], resolved["own"]
        commit(resolved["lane"], "revert shadowed", {"lib/shadowed.py": _RES_BASE["lib/shadowed.py"]})

        await _index(resolved["settings"], graph_client, event_bus)

        assert "lib/shadowed.py" not in await _shadow(graph_client, w)
        assert await graph_client.get_project_file_paths(w) & {"lib/shadowed.py"} == set()
        assert (f"{w}:app", "OVL_IMPORTS", f"{b}:lib.shadowed", w) in await _w_edges(graph_client, w)

    async def test_the_view_reads_through_the_overlay_edges(self, resolved, graph_client):
        """End to end: get_context, blast_radius and trace_path from W's run() reach the base's
        helper() in W's view, over the edge resolution wrote -- nothing seeded."""
        from code_atlas.search.engine import expand_context
        from code_atlas.server.analysis import blast_radius, trace_path

        b, w = resolved["base"], resolved["own"]
        run, helper = f"{w}:app.run", f"{b}:lib.base_mod.helper"
        view = await resolve_view(graph_client, w)

        ctx = await expand_context(graph_client, run, view=view)
        assert ctx is not None
        assert helper in {c.uid for c in ctx.callees}
        blast = await blast_radius(graph_client, run, direction="callees", max_depth=2, view=view)
        assert {a["uid"]: a["via"] for a in blast["affected"]}.get(helper) == ["CALLS"]
        trace = await trace_path(graph_client, run, helper, max_depth=3, view=view)
        assert trace["found"]
        assert [(h["from"]["uid"], h["to"]["uid"], h.get("overlay", False)) for h in trace["hops"]] == [
            (run, helper, True)
        ]
        # The base's own view does not see W's edge.
        base_view = await resolve_view(graph_client, b)
        blast_b = await blast_radius(graph_client, helper, direction="callers", max_depth=1, view=base_view)
        assert run not in {a["uid"] for a in blast_b["affected"]}


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_full_worktree_writes_no_overlay_edges(tmp_path, graph_client, event_bus):
    """A worktree indexed in full (here: extraction settings of its own) holds its own copy of
    everything and resolves within it: no OVL_ edge, and nothing crossing into the base."""
    repo = make_repo(tmp_path / "proj", _RES_BASE)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "lane edits", _RES_LANE)
    write_files(lane, {"atlas.toml": "[index]\nmax_source_chars = 1234\n"})
    await graph_client.ensure_schema()
    w = derive_project_name(lane)
    await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
    await _index(AtlasSettings(project_root=lane, embeddings=NO_EMBED), graph_client, event_bus)

    assert (await _project(graph_client, w))["mode"] == "full"
    edges = await _w_edges(graph_client, w)
    assert (f"{w}:app.run", "CALLS", f"{w}:lib.base_mod.helper", None) in edges, "the control"
    assert [e for e in edges if e[1].startswith("OVL_") or e[3] is not None] == []
    # A full project reads `_global`'s EnvVars by plain READS_ENV, as it always has; it never
    # reaches into the base.
    assert not [e for e in edges if e[0].startswith(f"{repo.name}:") or e[2].startswith(f"{repo.name}:")]


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_class_implementing_a_base_interface_is_an_overlay_edge(tmp_path, graph_client, event_bus):
    """The IMPLEMENTS name route's base half: W's class implementing an interface declared in
    an unchanged base file gets OVL_IMPLEMENTS {view}; an interface W declares itself stays
    plain."""
    repo = make_repo(tmp_path / "proj", {"ts/i.ts": "export interface I {}\n", "ts/c.ts": "export class C {}\n"})
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(
        lane,
        "implement",
        {"ts/c.ts": "export interface J {}\n\nexport class C implements I, J {}\n"},
    )
    await graph_client.ensure_schema()
    b, w = repo.name, derive_project_name(lane)
    await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
    await _index(AtlasSettings(project_root=lane, embeddings=NO_EMBED), graph_client, event_bus)

    edges = await _w_edges(graph_client, w)
    assert (f"{w}:ts.c.C", "OVL_IMPLEMENTS", f"{b}:ts.i.I", w) in edges
    assert (f"{w}:ts.c.C", "IMPLEMENTS", f"{w}:ts.c.J", None) in edges
    await _assert_isolated(graph_client, w)


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_sibling_call_in_a_member_w_added_to_a_base_type_resolves_through_its_parent(
    tmp_path, graph_client, event_bus
):
    """Rust: W adds ``n`` to a base type's ``impl`` in another file, and ``n`` calls
    ``self.h()``. ``h`` exists on two types, so only the caller's parent -- the base TypeDef,
    known through W's own OVL_DEFINES -- picks T's.

    The member's DEFINES is resolved after the calls of the flush that parsed it, so like a
    full project's, the first resolution is by name; a reindex's final replay re-resolves it
    with the parent known. W's overlay runs are delta runs, so the replay is the forced one."""
    repo = make_repo(
        tmp_path / "proj",
        {
            "rs/t.rs": "pub struct T;\n",
            "rs/h.rs": "impl T {\n    pub fn h(&self) {}\n}\n",
            "rs/m.rs": "impl T {\n    pub fn m(&self) {}\n}\n",
            "rs/u.rs": "pub struct U;\n\nimpl U {\n    pub fn h(&self) {}\n}\n",
        },
    )
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(
        lane,
        "n",
        {"rs/m.rs": "impl T {\n    pub fn m(&self) {}\n\n    pub fn n(&self) {\n        self.h();\n    }\n}\n"},
    )
    await graph_client.ensure_schema()
    b, w = repo.name, derive_project_name(lane)
    settings = AtlasSettings(project_root=lane, embeddings=NO_EMBED)
    await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
    await _index(settings, graph_client, event_bus)
    assert (f"{b}:rs.t.T", "OVL_DEFINES", f"{w}:rs.m.T.n", w) in await _w_edges(graph_client, w)

    await _index(settings, graph_client, event_bus, full_reindex=True)

    calls = await graph_client.execute(
        "MATCH ({uid: $a})-[r]->(c) RETURN type(r) AS t, c.uid AS c, r.strategy AS s, r.view AS view",
        {"a": f"{w}:rs.m.T.n"},
    )
    assert {"t": "OVL_CALLS", "c": f"{b}:rs.h.T.h", "s": "sibling", "view": w} in calls, calls
    await _assert_isolated(graph_client, w)


# ---------------------------------------------------------------------------
# Resolving an overlay: docs, detectors, conformance (plan PR8b)
# ---------------------------------------------------------------------------

_REST_BASE: dict[str, str | bytes] = {
    "lib/__init__.py": "",
    "lib/core.py": "def compute():\n    return 1\n\n\ndef helper():\n    return 2\n",
    "lib/proto.py": (
        "from typing import Protocol\n\n\n"
        "class Notifier(Protocol):\n    def notify(self) -> None: ...\n\n    def close(self) -> None: ...\n"
    ),
    "lib/base.py": "class Base:\n    def run(self):\n        return 1\n",
    "lib/deps.py": "def get_db():\n    return 1\n",
    "lib/io.py": "def load():\n    return open('data/x.json')\n",
    "lib/gone.py": "def gone():\n    return 0\n",
    "lib/form.py": "class Form:\n    def area(self):\n        return 0\n",
    "lib/proto2.py": "from typing import Protocol\n\n\nclass Sink(Protocol):\n    def write(self) -> None: ...\n",
    "app.py": "def app():\n    return 0\n",
    "wiki/adr/0007-thing.md": "# ADR-0007: Thing\n\nBody.\n",
    "wiki/y.md": "---\nid: y\nkind: note\n---\n\nThe base note.\n",
    "wiki/z.md": "---\nid: z\nkind: note\n---\n\nAn older note.\n",
    "wiki/b.md": "---\nid: b\nkind: note\nanchors: [lib/gone.py]\n---\n\nAbout gone.\n",
    "docs/guide.md": "# Guide\n\n## Usage\n\nNothing yet.\n",
    "docs/other.md": "# Other\n\nText.\n",
}
# Each line is one PR8b edge out of W's changed files into its unchanged base.
_REST_LANE: dict[str, str | bytes | None] = {
    "app.py": (
        "from lib.core import compute, helper\n"
        "from lib.deps import get_db\n\n"
        "__all__ = ['compute']\n\n\n"
        # Conforms to the base's Protocol (OVL_IMPLEMENTS, class and methods).
        "class LogNotifier:\n    def notify(self) -> None:\n        pass\n\n"
        "    def close(self) -> None:\n        pass\n\n\n"
        # A citation of the base's ADR; a base provider injected; a value reference.
        "# WHY: see ADR-0007\n"
        "def app(db=Depends(get_db)):\n"
        "    return list(map(helper, [1]))\n\n\n"
        # The base's ResourceFile.
        "def load2():\n    return open('data/x.json')\n\n\n"
        # Also defined in the base's unchanged lib/io.py: a doc mention of it is ambiguous.
        "def load():\n    return 0\n"
    ),
    "lib/child.py": "from lib.base import Base\n\n\nclass Child(Base):\n    def run(self):\n        return 2\n",
    "lib/gone.py": None,
    "tests/test_core.py": "def test_compute():\n    assert True\n",
    # Names only the base's hidden copies still define: each must link to nothing.
    "tests/test_gone.py": "def test_gone():\n    assert True\n",
    "lib/form.py": None,
    "lib/circle.py": "from lib.form import Form\n\n\nclass Circle(Form):\n    def area(self):\n        return 2\n",
    "lib/proto2.py": "class Sink:\n    def write(self) -> None: ...\n",
    "lib/writer.py": "class FileWriter:\n    def write(self) -> None:\n        pass\n",
    "wiki/w.md": (
        "---\nid: w\nkind: note\ncontradicts: [y]\nsupersedes: [z]\nanchors: [lib/core.py, app.py]\n---\n\nNewer.\n"
    ),
    "docs/guide.md": "# Guide\n\n## Usage\n\nCall `compute`, or `load`, as docs/other.md says.\n",
}


@pytest.fixture
async def rest(tmp_path: Path, graph_client, event_bus) -> dict[str, Any]:
    """_REST_BASE indexed in full, and a linked worktree carrying _REST_LANE indexed as its overlay."""
    repo = make_repo(tmp_path / "proj", _REST_BASE)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "lane edits", _REST_LANE)
    await graph_client.ensure_schema()
    world = {
        "repo": repo,
        "lane": lane,
        "base": repo.name,
        "own": derive_project_name(lane),
        "base_settings": AtlasSettings(project_root=repo, embeddings=NO_EMBED),
        "settings": AtlasSettings(project_root=lane, embeddings=NO_EMBED),
    }
    await _index(world["base_settings"], graph_client, event_bus)
    await _index(world["settings"], graph_client, event_bus)
    assert (await _project(graph_client, world["own"]))["mode"] == "overlay"
    return world


async def _w_doc_edges(graph_client, w: str) -> set[tuple[str, str, str, str | None, str | None]]:
    """Every DOCUMENTS / OVL_DOCUMENTS edge touching W: (from, type, to, view, link_type)."""
    rows = await graph_client.execute(
        "MATCH (a)-[r:DOCUMENTS|OVL_DOCUMENTS]->(c) "
        "WHERE a.project_name = $w OR c.project_name = $w OR r.view = $w "
        "RETURN a.uid AS a, type(r) AS t, c.uid AS c, r.view AS view, r.link_type AS lt",
        {"w": w},
    )
    return {(r["a"], r["t"], r["c"], r["view"], r["lt"]) for r in rows}


@pytest.mark.usefixtures("overlay_enabled")
class TestOverlayResolutionRest:
    """The remaining resolvers -- conformance, detectors, value references, docs, citations,
    anchors, resource files, note stamps -- write OVL_<T> {view: W} into the base (plan PR8b)."""

    async def test_a_class_conforming_to_a_base_protocol(self, rest, graph_client):
        b, w = rest["base"], rest["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:app.LogNotifier", "OVL_IMPLEMENTS", f"{b}:lib.proto.Notifier", w) in edges
        for m in ("notify", "close"):
            assert (f"{w}:app.LogNotifier.{m}", "OVL_IMPLEMENTS", f"{b}:lib.proto.Notifier.{m}", w) in edges
        facts = await graph_client.execute(
            "MATCH ({uid: $a})-[r:OVL_IMPLEMENTS]->({uid: $c}) RETURN r.inferred AS i, r.confidence AS c",
            {"a": f"{w}:app.LogNotifier", "c": f"{b}:lib.proto.Notifier"},
        )
        assert facts == [{"i": True, "c": "inferred"}]
        await _assert_isolated(graph_client, w)

    async def test_detectors_link_a_test_an_override_and_an_injection_into_the_base(self, rest, graph_client):
        """TestMapping, the override detector and the DI detector look names up through the
        base: a W test of a base function, a W override of a base method, and a base provider
        injected into a W function -- an OVL_ edge with the base node as its *source*."""
        b, w = rest["base"], rest["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:tests.test_core.test_compute", "OVL_TESTS", f"{b}:lib.core.compute", w) in edges
        assert (f"{w}:lib.child.Child.run", "OVL_OVERRIDES", f"{b}:lib.base.Base.run", w) in edges
        assert (f"{b}:lib.deps.get_db", "OVL_INJECTED_INTO", f"{w}:app.app", w) in edges
        await _assert_isolated(graph_client, w)

    async def test_a_name_only_a_hidden_base_copy_defines_links_nothing(self, rest, graph_client):
        """The base fallbacks stop at the shadow set: a test of a function in a file W deleted,
        an override of a method of a class in a file W deleted, and a class matching a Protocol
        W made a plain class would each reach the base's hidden copy -- in a full copy of W's
        checkout none of them has a target."""
        b, w = rest["base"], rest["own"]
        edges = await _w_edges(graph_client, w)

        # Controls: the referrers exist.
        assert (f"{w}:lib.circle", "DEFINES", f"{w}:lib.circle.Circle", None) in edges, edges
        assert (f"{w}:lib.writer", "DEFINES", f"{w}:lib.writer.FileWriter", None) in edges, edges
        assert (f"{w}:tests.test_gone", "DEFINES", f"{w}:tests.test_gone.test_gone", None) in edges, edges
        hidden = {
            f"{b}:lib.gone.gone",
            f"{b}:lib.form.Form.area",
            f"{b}:lib.proto2.Sink",
            f"{b}:lib.proto2.Sink.write",
        }
        assert [e for e in edges if e[2] in hidden] == []
        await _assert_isolated(graph_client, w)

    async def test_value_references_and_a_re_export_through_an_overlay_import(self, rest, graph_client):
        b, w = rest["base"], rest["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:app", "OVL_EXPORTS", f"{b}:lib.core.compute", w) in edges
        assert (f"{w}:app.app", "OVL_REFERENCES", f"{b}:lib.core.helper", w) in edges
        facts = await graph_client.execute(
            "MATCH ({uid: $a})-[r:OVL_REFERENCES]->({uid: $c}) RETURN r.strategy AS s",
            {"a": f"{w}:app.app", "c": f"{b}:lib.core.helper"},
        )
        assert facts == [{"s": "import"}]
        await _assert_isolated(graph_client, w)

    async def test_doc_links_resolve_over_the_union_and_refuse_its_ambiguity(self, rest, graph_client):
        """A W doc mentioning a name only the base defines links to it by OVL_DOCUMENTS, and a
        file it names likewise; a name both W and an unchanged base file define is ambiguous
        in a full copy of the checkout, so it stays unresolved here too."""
        b, w = rest["base"], rest["own"]
        links = {
            (t, c, view, lt)
            for a, t, c, view, lt in await _w_doc_edges(graph_client, w)
            if a.startswith(f"{w}:docs/guide.md")
        }

        assert ("OVL_DOCUMENTS", f"{b}:lib.core.compute", w, "symbol_mention") in links, links
        assert ("OVL_DOCUMENTS", f"{b}:docs/other.md", w, "file_ref") in links, links
        assert not [link for link in links if link[1].endswith((".load", "io.load"))], links
        await _assert_isolated(graph_client, w)

    async def test_a_citation_of_a_base_document_survives_the_base_re_parsing_it(self, rest, graph_client, event_bus):
        """D6: the citation runs out of the base's ADR into W's entity. The base's re-parse of
        that document rewrites the document's out-edges, and must leave the overlay's alone."""
        b, w, repo = rest["base"], rest["own"], rest["repo"]
        citation = (f"{b}:wiki/adr/0007-thing.md", "OVL_DOCUMENTS", f"{w}:app.app", w, "citation")
        assert citation in await _w_doc_edges(graph_client, w)
        before = (await _raw_hashes(graph_client, b))["wiki/adr/0007-thing.md"]

        commit(repo, "edit the ADR", {"wiki/adr/0007-thing.md": "# ADR-0007: Thing\n\nBody, edited.\n"})
        await _index(rest["base_settings"], graph_client, event_bus)

        assert (await _raw_hashes(graph_client, b))["wiki/adr/0007-thing.md"] != before, "the control: a re-parse"
        assert citation in await _w_doc_edges(graph_client, w)
        await _assert_isolated(graph_client, w)

    async def test_an_anchor_falls_back_to_the_base_outside_the_shadow_set(self, rest, graph_client):
        """W's note anchors an unchanged file (the base's module, by OVL_DOCUMENTS) and a file
        W changed (W's own module, plainly) -- never the base's hidden copy of it."""
        b, w = rest["base"], rest["own"]
        anchors = {(t, c, view) for a, t, c, view, lt in await _w_doc_edges(graph_client, w) if lt == "anchor"}

        assert ("OVL_DOCUMENTS", f"{b}:lib.core", w) in anchors, anchors
        assert ("DOCUMENTS", f"{w}:app", None) in anchors, anchors
        assert not [a for a in anchors if a[1] == f"{b}:app"], anchors
        has_broken = await _one(graph_client, "MATCH (n {uid: $u}) RETURN n.has_broken_anchors AS h", u=f"{w}:note:w")
        assert not has_broken
        await _assert_isolated(graph_client, w)

    async def test_a_resource_file_the_base_references_is_reused(self, rest, graph_client):
        b, w = rest["base"], rest["own"]
        edges = await _w_edges(graph_client, w)

        assert (f"{w}:app.load2", "OVL_REFERENCES_FILE", f"{b}:res/data/x.json", w) in edges
        minted = await graph_client.execute("MATCH (n:ResourceFile {project_name: $w}) RETURN n.uid AS u", {"w": w})
        assert minted == []
        await _assert_isolated(graph_client, w)

    async def test_a_stamp_reads_the_overlay_note_s_own_edges_and_never_stamps_the_base(self, rest, graph_client):
        """The consumer's stamp is called directly: its pending-uid key is broken for every
        project (a separate bug), so through indexing no note is ever stamped."""
        b, w = rest["base"], rest["own"]
        assert (f"{w}:note:w", "OVL_CONTRADICTS", f"{b}:note:y", w) in await _w_edges(graph_client, w)

        await graph_client.stamp_note_relations([f"{w}:note:w", f"{b}:note:y", f"{b}:note:z"])

        rows = await graph_client.execute(
            "MATCH (n:Note) WHERE n.uid IN $u RETURN n.uid AS uid, n.contradicts_with AS cw, n.superseded_by AS sb",
            {"u": [f"{w}:note:w", f"{b}:note:y", f"{b}:note:z"]},
        )
        stamps = {r["uid"]: (r["cw"] or [], r["sb"]) for r in rows}
        assert stamps == {f"{w}:note:w": ([f"{b}:note:y"], None), f"{b}:note:y": ([], None), f"{b}:note:z": ([], None)}

    @pytest.mark.xfail(
        strict=True,
        reason="G5: a base note's superseded_by / contradicts_with across the boundary would be the overlay "
        "writing the base; Phase 2 computes them at query time in W's view",
    )
    async def test_g5_a_base_note_superseded_or_contradicted_in_the_overlay_is_stamped(self, rest, graph_client):
        b, w = rest["base"], rest["own"]
        await graph_client.stamp_note_relations([f"{b}:note:y", f"{b}:note:z"])
        rows = await graph_client.execute(
            "MATCH (n:Note) WHERE n.uid IN $u RETURN n.uid AS uid, n.contradicts_with AS cw, n.superseded_by AS sb",
            {"u": [f"{b}:note:y", f"{b}:note:z"]},
        )
        stamps = {r["uid"]: (r["cw"], r["sb"]) for r in rows}
        assert stamps == {f"{b}:note:y": ([f"{w}:note:w"], None), f"{b}:note:z": ([], f"{w}:note:w")}

    @pytest.mark.xfail(
        strict=True,
        reason="G5: W deleted lib/gone.py, so in W's view the base note b anchors nothing; flagging it would be "
        "the overlay writing the base -- Phase 2 computes has_broken_anchors at query time",
    )
    async def test_g5_a_base_note_anchoring_a_file_the_overlay_deleted_is_broken(self, rest, graph_client):
        b = rest["base"]
        assert await _one(graph_client, "MATCH (n {uid: $u}) RETURN n.has_broken_anchors AS h", u=f"{b}:note:b")

    async def test_a_stale_anchor_is_flagged_only_on_the_overlay_s_own_twin(self, rest, graph_client):
        """invalidate_stale_anchors: an anchor of W's view into W's own twin (the shape PR9's
        retarget writes; seeded here) goes stale when the twin changes. W's anchor into a base
        node does not when the base's node changes: W's copy of that file did not."""
        b, w = rest["base"], rest["own"]
        await graph_client.execute_write(
            "MATCH (n {uid: $n}), (e {uid: $e}) "
            "MERGE (n)-[:OVL_DOCUMENTS {link_type: 'anchor', view: $w, anchor_hash: 'old', stale: false}]->(e)",
            {"n": f"{b}:note:y", "e": f"{w}:app.app", "w": w},
        )
        await graph_client.execute_write("MATCH (e {uid: $e}) SET e.content_hash = 'changed'", {"e": f"{b}:lib.core"})

        assert await graph_client.invalidate_stale_anchors({f"{w}:app.app", f"{b}:lib.core"}) == 1

        rows = await graph_client.execute(
            "MATCH (a)-[r:OVL_DOCUMENTS {link_type: 'anchor'}]->(c) RETURN a.uid AS a, c.uid AS c, r.stale AS s"
        )
        assert {(r["a"], r["c"], r["s"]) for r in rows} == {
            (f"{b}:note:y", f"{w}:app.app", True),
            (f"{w}:note:w", f"{b}:lib.core", False),
        }

    async def test_a_second_run_leaves_the_edges_as_they_were(self, rest, graph_client, event_bus):
        w = rest["own"]
        before = await _edge_props(graph_client, w)

        await _index(rest["settings"], graph_client, event_bus, full_reindex=True)

        assert await _edge_props(graph_client, w) == before
        await _assert_isolated(graph_client, w)

    async def test_the_view_reads_through_the_new_edges(self, rest, graph_client):
        """End to end: in W's view, W's function's context carries the base ADR citing it,
        and the base Protocol's blast radius reaches W's conforming class; the base's view
        sees neither."""
        from code_atlas.search.engine import expand_context
        from code_atlas.server.analysis import blast_radius

        b, w = rest["base"], rest["own"]
        adr, proto, cls = f"{b}:wiki/adr/0007-thing.md", f"{b}:lib.proto.Notifier", f"{w}:app.LogNotifier"
        view, base_view = await resolve_view(graph_client, w), await resolve_view(graph_client, b)

        ctx = await expand_context(graph_client, f"{w}:app.app", view=view)
        assert ctx is not None
        assert adr in {d.uid for d in ctx.docs}
        blast = await blast_radius(graph_client, proto, direction="callers", max_depth=1, view=view)
        assert {a["uid"]: a["via"] for a in blast["affected"]}.get(cls) == ["IMPLEMENTS"]

        blast_b = await blast_radius(graph_client, proto, direction="callers", max_depth=1, view=base_view)
        assert cls not in {a["uid"] for a in blast_b["affected"]}


@pytest.mark.usefixtures("overlay_enabled")
async def test_a_full_worktree_resolves_the_rest_within_its_own_copy(tmp_path, graph_client, event_bus):
    """The PR8b passes in full mode: every edge stays plain and inside W's own copy."""
    repo = make_repo(tmp_path / "proj", _REST_BASE)
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "lane edits", _REST_LANE)
    write_files(lane, {"atlas.toml": "[index]\nmax_source_chars = 1234\n"})
    await graph_client.ensure_schema()
    w = derive_project_name(lane)
    await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
    await _index(AtlasSettings(project_root=lane, embeddings=NO_EMBED), graph_client, event_bus)

    assert (await _project(graph_client, w))["mode"] == "full"
    edges = await _w_edges(graph_client, w)
    for control in (
        (f"{w}:app.LogNotifier", "IMPLEMENTS", f"{w}:lib.proto.Notifier", None),
        (f"{w}:tests.test_core.test_compute", "TESTS", f"{w}:lib.core.compute", None),
        (f"{w}:lib.child.Child.run", "OVERRIDES", f"{w}:lib.base.Base.run", None),
        (f"{w}:lib.deps.get_db", "INJECTED_INTO", f"{w}:app.app", None),
        (f"{w}:app", "EXPORTS", f"{w}:lib.core.compute", None),
        (f"{w}:wiki/adr/0007-thing.md", "DOCUMENTS", f"{w}:app.app", None),
        (f"{w}:app.load2", "REFERENCES_FILE", f"{w}:res/data/x.json", None),
    ):
        assert control in edges, control
    assert [e for e in edges if e[1].startswith("OVL_") or e[3] is not None] == []
    assert not [e for e in edges if e[0].startswith(f"{repo.name}:") or e[2].startswith(f"{repo.name}:")]


@pytest.mark.usefixtures("overlay_enabled")
@pytest.mark.xfail(
    strict=True,
    reason="Detectors run in the AST batch, after the upsert but before the flush writes that batch's "
    "paths into the shadow set, so a base fallback still sees the base's copy of a file the same run "
    "changed: W's Square.area gets OVL_OVERRIDES to the hidden base Shape.area, which W's next run "
    "removes again",
)
async def test_an_override_of_a_method_w_removed_in_the_same_run_links_nothing(tmp_path, graph_client, event_bus):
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
    b, w = repo.name, derive_project_name(lane)
    await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
    await _index(AtlasSettings(project_root=lane, embeddings=NO_EMBED), graph_client, event_bus)

    edges = await _w_edges(graph_client, w)
    assert (f"{w}:lib.square.Square", "INHERITS", f"{w}:lib.shape.Shape", None) in edges, "the control"
    assert [e for e in edges if e[2] == f"{b}:lib.shape.Shape.area"] == []


@pytest.mark.usefixtures("overlay_enabled")
@pytest.mark.xfail(
    strict=True,
    reason="C1: no generic out-edge retarget -- a TypeDef W changed gets no edge to its members in the "
    "base's unchanged files (Go methods in another file), so in W's view they hang off nothing",
)
async def test_a_typedef_w_changed_keeps_its_members_in_unchanged_base_files(tmp_path, graph_client, event_bus):
    repo = make_repo(
        tmp_path / "proj",
        {"gopkg/t.go": "package gopkg\n\ntype T struct{}\n", "gopkg/h.go": "package gopkg\n\nfunc (t T) H() {}\n"},
    )
    lane = add_worktree(repo, tmp_path / "lane", "lane")
    commit(lane, "touch T", {"gopkg/t.go": "package gopkg\n\n// T, in W.\ntype T struct{}\n"})
    await graph_client.ensure_schema()
    b, w = repo.name, derive_project_name(lane)
    settings = AtlasSettings(project_root=lane, embeddings=NO_EMBED)
    await _index(AtlasSettings(project_root=repo, embeddings=NO_EMBED), graph_client, event_bus)
    await _index(settings, graph_client, event_bus)
    commit(lane, "touch T again", {"gopkg/t.go": "package gopkg\n\n// T, in W, again.\ntype T struct{}\n"})
    await _index(settings, graph_client, event_bus)

    assert (f"{w}:gopkg.t.T", "OVL_DEFINES", f"{b}:gopkg.h.T.H", w) in await _w_edges(graph_client, w)
