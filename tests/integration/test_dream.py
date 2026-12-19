"""Integration test for the deterministic dream-mode report (code_atlas.dream).

Requires Memgraph + Valkey (provided by conftest fixtures).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from code_atlas.dream import VaultRoot, build_dream_report
from code_atlas.graph.protocol import View
from code_atlas.indexing.orchestrator import index_project
from code_atlas.search.ratelimit import unpaced

if TYPE_CHECKING:
    from pathlib import Path

    from code_atlas.events import EventBus
    from code_atlas.graph.client import GraphClient
    from code_atlas.settings import AtlasSettings

pytestmark = pytest.mark.integration


def _write(root: Path, rel_path: str, content: str) -> None:
    full = root / rel_path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(content, encoding="utf-8")


async def test_build_dream_report_end_to_end(
    settings: AtlasSettings,
    graph_client: GraphClient,
    event_bus: EventBus,
    tmp_path: Path,
) -> None:
    """A vault with an orphan, a dangling link, and a duplicate id is fully flagged."""
    settings.embeddings.enabled = False
    await graph_client.ensure_schema()

    vault_dir = tmp_path / "vault"
    # note-a links to note-b (neither is an orphan) and to a nonexistent note (dangling).
    # It also has an explicit anchors: reference to a nonexistent target (unresolved).
    _write(
        vault_dir,
        "note-a.md",
        "---\nid: note-a\nkind: note\nanchors: [ghost-anchor]\n---\n\n# A\n\nSee [[note-b]] and [[note-ghost]].\n",
    )
    _write(vault_dir, "note-b.md", "---\nid: note-b\nkind: note\n---\n\n# B\n\nNo outgoing links.\n")
    # note-c has no links at all — a true orphan.
    _write(vault_dir, "note-c.md", "---\nid: note-c\nkind: note\n---\n\n# C\n\nIsolated.\n")
    # Duplicate id: two files resolve to the same note uid.
    _write(vault_dir, "note-d.md", "---\nid: note-d\nkind: note\n---\n\n# D\n\nFirst copy.\n")
    _write(vault_dir, "sub/note-d-copy.md", "---\nid: note-d\nkind: note\n---\n\n# D copy\n\nSecond copy.\n")
    # An inbox draft.
    _write(vault_dir, "inbox/draft-one.md", "---\nid: draft-one\nkind: draft\n---\n\n# Draft\n\nJust a draft.\n")

    result = await index_project(
        settings,
        graph_client,
        event_bus,
        project_name="test-vault",
        project_root=vault_dir,
        drain_timeout_s=60.0,
        limiter=unpaced(),
    )
    assert result.drained, "indexing the test vault did not drain"

    report = await build_dream_report(graph_client, [VaultRoot(path=vault_dir, project_name="test-vault")], view=View())

    orphan_uids = {n.uid for n in report.orphan_notes}
    assert "test-vault:note:note-c" in orphan_uids
    assert "test-vault:note:note-a" not in orphan_uids
    assert "test-vault:note:note-b" not in orphan_uids

    dangling_targets = {d.target_uid for d in report.dangling_links}
    assert "test-vault:note:note-ghost" in dangling_targets

    broken = next((b for b in report.broken_anchors if b.uid == "test-vault:note:note-a"), None)
    assert broken is not None
    assert broken.unresolved_anchors == ["ghost-anchor"]

    dup = next((d for d in report.duplicate_ids if d.qualified_name == "test-vault:note:note-d"), None)
    assert dup is not None
    assert sorted(dup.file_paths) == ["note-d.md", "sub/note-d-copy.md"]

    assert report.inbox_count == 1
    assert report.inbox_paths == ["inbox/draft-one.md"]

    # No embeddings were generated (embeddings disabled), so similarity is empty.
    assert report.similar_pairs == []
    assert report.promotion_candidates == []


# -- Overlay views (ADR-0057, plan PR5/C10) -------------------------------------------
#
# A hand-written vault graph, no indexing: the base `tv`, an overlay `tv@br` that changed
# wiki/b.md and deleted wiki/d.md, and a full worktree `tv@x` with its own copy of note a.
# The overlay's changed b links to the base's unchanged c over OVL_LINKS_TO.

TB, TW, TX = "test_tv", "test_tv@br", "test_tv@x"

_PROJECTS = [
    {"uid": TB, "mode": "full", "root_path": "/r/tv"},
    {
        "uid": TW,
        "mode": "overlay",
        "base_project": TB,
        "shadow_paths": ["wiki/b.md", "wiki/d.md"],
        "main_root": "/r/tv",
    },
    {"uid": TX, "mode": "full", "main_root": "/r/tv"},
]
_NOTES = [  # uid, project, file_path, name, kind
    (f"{TB}:note:a", TB, "wiki/a.md", "Alpha", "note"),
    (f"{TB}:note:b", TB, "wiki/b.md", "Beta", "note"),
    (f"{TB}:note:c", TB, "wiki/c.md", "Gamma", "note"),
    (f"{TB}:note:d", TB, "wiki/d.md", "Delta", "draft"),
    (f"{TW}:note:b", TW, "wiki/b.md", "Beta", "note"),
    (f"{TX}:note:a", TX, "wiki/a.md", "Alpha", "draft"),
]
_LINKS = [  # type, from, to, view
    ("LINKS_TO", f"{TB}:note:a", f"{TB}:note:b", None),
    ("OVL_LINKS_TO", f"{TB}:note:a", f"{TW}:note:b", TW),
    ("OVL_LINKS_TO", f"{TW}:note:b", f"{TB}:note:c", TW),
]


async def _add_vault_rows(graph: GraphClient, projects: list[dict], notes: list[tuple], links: list[tuple]) -> None:
    if projects:
        await graph.execute_write(
            "UNWIND $rows AS row CREATE (p:Project:Entity) SET p = row, p.name = row.uid, p.project_name = row.uid",
            {"rows": projects},
        )
    for uid, project, path, name, kind in notes:
        await graph.execute_write(
            "CREATE (:Note:Entity {uid: $uid, project_name: $p, file_path: $f, name: $name, kind: $kind})",
            {"uid": uid, "p": project, "f": path, "name": name, "kind": kind},
        )
    for rel, a, b, view in links:
        props = "{view: $view}" if view else ""
        await graph.execute_write(
            f"MATCH (a {{uid: $a}}), (b {{uid: $b}}) CREATE (a)-[:{rel} {props}]->(b)", {"a": a, "b": b, "view": view}
        )


@pytest.fixture
async def vault_world(graph_client: GraphClient) -> GraphClient:
    await graph_client.ensure_schema()
    await _add_vault_rows(graph_client, _PROJECTS, _NOTES, _LINKS)
    return graph_client


class TestDreamInAView:
    async def test_the_base_view_answers_as_if_no_worktree_existed(self, vault_world):
        """T3 (C10): the worktrees' notes and OVL_ links are not the base's."""
        from code_atlas.search.engine import resolve_view

        view = await resolve_view(vault_world, TB)
        before = await build_dream_report(vault_world, [], view=view)
        await vault_world.execute_write("MATCH (n) WHERE n.project_name IN $ws DETACH DELETE n", {"ws": [TW, TX]})
        after = await build_dream_report(vault_world, [], view=View())
        assert before == after
        # And the worktrees were there to hide: c is an orphan only in the base, a's copy a draft only in tv@x.
        assert {n.uid for n in before.orphan_notes} == {f"{TB}:note:c", f"{TB}:note:d"}
        assert before.inbox_paths == ["wiki/d.md"]

    async def test_an_overlay_reads_its_own_notes_and_the_base_outside_its_shadow(self, vault_world):
        from code_atlas.search.engine import resolve_view

        view = await resolve_view(vault_world, TW)
        assert view.is_overlay
        # c is linked from the overlay's own b over OVL_LINKS_TO; d was deleted here; the base's b
        # is the overlay's b, so its title is no collision and its base link is out of view.
        orphans = await vault_world.get_orphan_notes(view=view)
        assert orphans == []
        dedup = {r["uid"] for r in await vault_world.get_notes_for_dedup(view=view)}
        assert dedup == {f"{TB}:note:a", f"{TB}:note:c", f"{TW}:note:b"}
        assert await vault_world.get_inbox_note_paths(view=view) == []
        report = await build_dream_report(vault_world, [], view=view)
        assert report.similar_pairs == []

    async def test_an_overlay_uid_of_an_unchanged_note_resolves_to_the_base(self, vault_world, tmp_path):
        """Dangling links: W's vault on disk names W's uids; an unchanged note is the base's."""
        from code_atlas.search.engine import resolve_view

        view = await resolve_view(vault_world, TW)
        uids = [f"{TW}:note:{s}" for s in ("a", "b", "c", "d", "ghost")]
        assert await vault_world.get_existing_uids(uids, view=view) == {f"{TW}:note:{s}" for s in ("a", "b", "c")}
        # The base view never reads through, and does not see the overlay's own note.
        base = await resolve_view(vault_world, TB)
        assert await vault_world.get_existing_uids([*uids, f"{TB}:note:a"], view=base) == {f"{TB}:note:a"}

        vault = tmp_path / "wiki"
        _write(vault, "e.md", "---\nid: e\nkind: note\n---\n\n# E\n\nSee [[c]], [[d]] and [[ghost]].\n")
        report = await build_dream_report(vault_world, [VaultRoot(path=vault, project_name=TW)], view=view)
        assert sorted(d.target_uid for d in report.dangling_links) == [f"{TW}:note:d", f"{TW}:note:ghost"]

    async def test_a_link_counts_only_in_the_view_that_wrote_it(self, vault_world):
        """Orphans accept OVL_LINKS_TO of *this* view: a sibling overlay's link to a base note
        does not make it linked here, and does there."""
        from code_atlas.search.engine import resolve_view

        to2 = "test_tv@o2"
        await _add_vault_rows(
            vault_world,
            [{"uid": to2, "mode": "overlay", "base_project": TB, "shadow_paths": ["wiki/x.md"], "main_root": "/r/tv"}],
            [(f"{TB}:note:e", TB, "wiki/e.md", "Epsilon", "note"), (f"{to2}:note:x", to2, "wiki/x.md", "Xi", "note")],
            # From its own note, and between two base notes (its edit of a base link): both ends
            # of the second are in tv@br's view, so only the edge's view keeps it out.
            [
                ("OVL_LINKS_TO", f"{to2}:note:x", f"{TB}:note:e", to2),
                ("OVL_LINKS_TO", f"{TB}:note:e", f"{TB}:note:a", to2),
            ],
        )

        def orphans(rows: list[dict]) -> set[str]:
            return {r["uid"] for r in rows}

        assert orphans(await vault_world.get_orphan_notes(view=await resolve_view(vault_world, TW))) == {f"{TB}:note:e"}
        assert orphans(await vault_world.get_orphan_notes(view=await resolve_view(vault_world, to2))) == {
            f"{TB}:note:c",
            f"{TB}:note:d",
        }
        base = await resolve_view(vault_world, TB)
        assert orphans(await vault_world.get_orphan_notes(view=base)) == {
            f"{TB}:note:c",
            f"{TB}:note:d",
            f"{TB}:note:e",
        }

    async def test_a_title_collision_outside_the_shadow_is_still_reported(self, vault_world):
        """The shadowed base twin is skipped, not every base note: the overlay's own note may
        still collide with a base note of a file it left alone -- inside one checkout's vault,
        so it is no cross-project promotion."""
        from code_atlas.search.engine import resolve_view

        await _add_vault_rows(
            vault_world,
            [],
            [(f"{TB}:note:f", TB, "wiki/f.md", "Zeta", "note"), (f"{TW}:note:g", TW, "wiki/g.md", "Zeta", "note")],
            [],
        )
        report = await build_dream_report(vault_world, [], view=await resolve_view(vault_world, TW))
        assert [(p.uid_a, p.uid_b, p.match) for p in report.similar_pairs] == [
            (f"{TB}:note:f", f"{TW}:note:g", "title")
        ]
        assert report.promotion_candidates == []
        # The base view sees neither W's note nor a collision.
        assert (await build_dream_report(vault_world, [], view=await resolve_view(vault_world, TB))).similar_pairs == []


class TestKnowledgeHealthInAView:
    """The knowledge_health tool answers for the session's checkout (plan C10/C26)."""

    @pytest.fixture
    def session(self, vault_world, event_bus, settings, monkeypatch):
        from code_atlas.search.embeddings import EmbedClient
        from code_atlas.server import mcp
        from code_atlas.server.mcp import AppContext

        def make(project: str) -> AppContext:
            async def served(_app):
                return project

            monkeypatch.setattr(mcp, "_served_project", served)
            embed = EmbedClient(settings.embeddings, limiter=unpaced())
            return AppContext(graph=vault_world, bus=event_bus, settings=settings, embed=embed, limiter=unpaced())

        return make

    @staticmethod
    async def _health(app) -> dict:
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(app, "knowledge_health")
        assert "error" not in result, result
        result.pop("query_ms")
        return result

    async def test_main_answers_as_if_no_worktree_existed(self, session, vault_world):
        """T3 (C10): main hides every worktree's notes and links."""
        app = session(TB)
        before = await self._health(app)
        assert before["checkout"] == [TB]
        assert {n["uid"] for n in before["orphan_notes"]} == {f"{TB}:note:c", f"{TB}:note:d"}
        await vault_world.execute_write("MATCH (n) WHERE n.project_name IN $ws DETACH DELETE n", {"ws": [TW, TX]})
        after = await self._health(app)
        assert before == after

    async def test_an_overlay_answers_for_its_checkout(self, session):
        result = await self._health(session(TW))
        assert result["checkout"] == [TW]
        assert result["orphan_notes"] == []
        assert (result["inbox_count"], result["similar_pairs"]) == (0, [])

    async def test_a_full_worktree_answers_from_its_own_copy(self, session):
        result = await self._health(session(TX))
        assert result["checkout"] == [TX]
        assert [n["uid"] for n in result["orphan_notes"]] == [f"{TX}:note:a"]
        assert result["inbox_paths"] == ["wiki/a.md"]
