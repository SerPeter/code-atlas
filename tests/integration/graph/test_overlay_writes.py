"""Base deletes and rewrites keep out of overlay edges (ADR-0057, plan PR7 commit 1: D6/D7/C22).

No indexing: entities go in through the real upsert path, and the ``OVL_`` edges an overlay's
resolution will write later are seeded by hand. ``tb`` is the base, ``tb@br`` a worktree
overlay on it; every ``OVL_`` edge carries ``view: tb@br``. The rule under test: an ``OVL_``
edge is deleted or rewritten only by the project whose view it is, and keeps no node alive.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from code_atlas.parsing.ast import ParsedEntity, ParsedRelationship
from code_atlas.schema import NodeLabel, RelType

if TYPE_CHECKING:
    from code_atlas.graph.client import GraphClient

pytestmark = [pytest.mark.integration]

B, W = "tb", "tb@br"

_KIND = {
    NodeLabel.MODULE: "module",
    NodeLabel.CALLABLE: "function",
    NodeLabel.TYPE_DEF: "class",
    NodeLabel.DOC_FILE: "doc_file",
}


def _ent(uid: str, label: NodeLabel, fp: str, version: str = "v1") -> ParsedEntity:
    return ParsedEntity(
        name=uid.rpartition(":")[2].rpartition(".")[2],
        qualified_name=uid,
        label=label,
        kind=_KIND[label],
        line_start=1,
        line_end=5,
        file_path=fp,
        content_hash=f"{uid}@{version}",
    )


def _defines(module: str, *members: str) -> list[ParsedRelationship]:
    return [ParsedRelationship(from_qualified_name=module, rel_type=RelType.DEFINES, to_name=m) for m in members]


# Each file: its project, path, entities and the DEFINES its parse writes.
_FILES: dict[str, tuple[str, str, list[tuple[str, NodeLabel]], list[ParsedRelationship]]] = {
    "B mod": (
        B,
        "mod.py",
        [
            ("tb:mod", NodeLabel.MODULE),
            ("tb:mod.target_fn", NodeLabel.CALLABLE),
            ("tb:mod.helper", NodeLabel.CALLABLE),
            ("tb:mod.Widget", NodeLabel.TYPE_DEF),
        ],
        _defines("tb:mod", "tb:mod.target_fn", "tb:mod.helper", "tb:mod.Widget"),
    ),
    "B caller": (
        B,
        "caller.py",
        [
            ("tb:caller", NodeLabel.MODULE),
            ("tb:caller.run", NodeLabel.CALLABLE),
            ("tb:caller.keep", NodeLabel.CALLABLE),
        ],
        _defines("tb:caller", "tb:caller.run", "tb:caller.keep"),
    ),
    "B member": (
        B,
        "member.py",
        [("tb:member", NodeLabel.MODULE), ("tb:member.m1", NodeLabel.CALLABLE)],
        [],
    ),
    "B adr": (B, "docs/adr.md", [("tb:adr", NodeLabel.DOC_FILE)], []),
    "W mod": (
        W,
        "mod.py",
        [
            ("tb@br:mod", NodeLabel.MODULE),
            ("tb@br:mod.target_fn", NodeLabel.CALLABLE),
            ("tb@br:mod.helper", NodeLabel.CALLABLE),
            ("tb@br:mod.Gadget", NodeLabel.TYPE_DEF),
            ("tb@br:mod.m2", NodeLabel.CALLABLE),
            ("tb@br:mod.m3", NodeLabel.CALLABLE),
        ],
        _defines("tb@br:mod", "tb@br:mod.target_fn", "tb@br:mod.helper", "tb@br:mod.Gadget"),
    ),
    "W caller": (
        W,
        "caller.py",
        [("tb@br:caller", NodeLabel.MODULE), ("tb@br:caller.keep", NodeLabel.CALLABLE)],
        _defines("tb@br:caller", "tb@br:caller.keep"),
    ),
    "W adr": (W, "docs/adr.md", [("tb@br:adr", NodeLabel.DOC_FILE)], []),
}


def _file(key: str, version: str = "v1", *, drop: tuple[str, ...] = ()) -> tuple[str, str, list, list]:
    """*key*'s project, path, entities (minus *drop*) at *version*, and its DEFINES."""
    project, fp, ents, rels = _FILES[key]
    entities = [_ent(uid, label, fp, version) for uid, label in ents if uid not in drop]
    return project, fp, entities, [r for r in rels if r.to_name not in drop]


async def _edge(graph: GraphClient, rel: str, a: str, b: str, **props: Any) -> None:
    await graph.execute_write(
        f"MATCH (a {{uid: $a}}), (b {{uid: $b}}) CREATE (a)-[r:{rel}]->(b) SET r = $props",
        {"a": a, "b": b, "props": props},
    )


async def _edges(graph: GraphClient) -> set[tuple[str, str, str]]:
    rows = await graph.execute(
        "MATCH (a)-[r]->(b) WHERE a.project_name IN $ps OR b.project_name IN $ps "
        "RETURN type(r) AS t, a.uid AS a, b.uid AS b",
        {"ps": [B, W]},
    )
    return {(r["t"], r["a"], r["b"]) for r in rows}


async def _exists(graph: GraphClient, uid: str) -> bool:
    return bool(await graph.execute("MATCH (n {uid: $uid}) RETURN n.uid", {"uid": uid}))


@pytest.fixture
async def world(graph_client: GraphClient) -> GraphClient:
    await graph_client.ensure_schema()
    for key in _FILES:
        project, fp, entities, rels = _file(key)
        await graph_client.upsert_file_entities(project, fp, entities, rels)
    return graph_client


async def _reparse(graph: GraphClient, path: str, keys: list[str], drop: tuple[str, ...] = ()) -> None:
    """Re-parse *keys* (one project) with every entity changed, through the single-file
    path (``_recreate_file_relationships``) or the batched one (``_recreate_batch_relationships``)."""
    files = [_file(k, "v2", drop=drop) for k in keys]
    if path == "file":
        for project, fp, entities, rels in files:
            await graph.upsert_file_entities(project, fp, entities, rels)
    else:
        (project,) = {f[0] for f in files}
        await graph.upsert_batch_entities(project, {fp: (entities, rels) for _, fp, entities, rels in files})


@pytest.mark.parametrize("path", ["file", "batch"])
async def test_a_base_rewrite_never_touches_an_overlay_edge(world, path):
    """D6: B re-parsing the files its nodes live in deletes and recreates its own edges, and
    leaves every edge of W's view alone -- a retarget, a member DEFINES and a citation."""
    await _edge(world, "CALLS", "tb:caller.run", "tb:mod.target_fn")
    overlay = {
        ("OVL_CALLS", "tb:caller.run", "tb@br:mod.target_fn"),
        ("OVL_DEFINES", "tb:mod.Widget", "tb@br:mod.m2"),
        ("OVL_DOCUMENTS", "tb:adr", "tb@br:mod.target_fn"),
    }
    await _edge(world, "OVL_CALLS", "tb:caller.run", "tb@br:mod.target_fn", view=W, retarget=True)
    await _edge(world, "OVL_DEFINES", "tb:mod.Widget", "tb@br:mod.m2", view=W)
    await _edge(world, "OVL_DOCUMENTS", "tb:adr", "tb@br:mod.target_fn", view=W, link_type="citation")

    await _reparse(world, path, ["B caller", "B mod", "B adr"])

    edges = await _edges(world)
    assert ("CALLS", "tb:caller.run", "tb:mod.target_fn") not in edges  # the delete phase did run
    assert ("DEFINES", "tb:caller", "tb:caller.run") in edges  # ...and the parse's own edges are back
    assert overlay <= edges


@pytest.mark.parametrize("path", ["file", "batch"])
async def test_an_overlay_rewrite_replaces_its_own_edges_and_keeps_its_carve_outs(world, path):
    """C22: W's rewrite deletes W's own OVL_ edges out of the re-parsed file, as B's deletes
    B's plain ones -- except a cross-file OVL_DEFINES and a citation OVL_DOCUMENTS, which the
    member's and the citing file's parses own."""
    await _edge(world, "OVL_CALLS", "tb@br:mod.target_fn", "tb:caller.run", view=W)
    await _edge(world, "OVL_DEFINES", "tb@br:mod.Gadget", "tb:member.m1", view=W)
    await _edge(world, "OVL_DOCUMENTS", "tb@br:adr", "tb:caller.run", view=W, link_type="citation")
    # Same file: no carve-out, so W's own rewrite takes it.
    await _edge(world, "OVL_DEFINES", "tb@br:mod.Gadget", "tb:mod.helper", view=W)

    await _reparse(world, path, ["W mod", "W adr"])

    edges = await _edges(world)
    assert ("OVL_CALLS", "tb@br:mod.target_fn", "tb:caller.run") not in edges
    assert ("OVL_DEFINES", "tb@br:mod.Gadget", "tb:mod.helper") not in edges
    assert ("OVL_DEFINES", "tb@br:mod.Gadget", "tb:member.m1") in edges
    assert ("OVL_DOCUMENTS", "tb@br:adr", "tb:caller.run") in edges
    assert ("DEFINES", "tb@br:mod", "tb@br:mod.target_fn") in edges


async def test_a_base_delete_leaves_no_zombie_behind_an_overlay_caller(world):
    """D7 (T5): an OVL_CALLS into a base function does not keep it alive as an edge-stripped
    zombie in main's view. A plain foreign caller still does, as before."""
    await _edge(world, "OVL_CALLS", "tb@br:caller.keep", "tb:mod.target_fn", view=W)
    await _edge(world, "CALLS", "tb:caller.keep", "tb:mod.helper")

    await _reparse(world, "file", ["B mod"], drop=("tb:mod.target_fn", "tb:mod.helper"))

    assert not await _exists(world, "tb:mod.target_fn")
    assert await _exists(world, "tb:mod.helper")
    assert ("OVL_CALLS", "tb@br:caller.keep", "tb:mod.target_fn") not in await _edges(world)


async def test_an_overlay_delete_leaves_no_zombie_behind_a_retarget(world):
    """D7, the other direction (U3): a W twin that unchanged base callers reach only over a
    retarget is deleted with its file entry, not kept forever in W's view."""
    await _edge(world, "OVL_CALLS", "tb:caller.run", "tb@br:mod.target_fn", view=W, retarget=True)

    await _reparse(world, "file", ["W mod"], drop=("tb@br:mod.target_fn",))

    assert not await _exists(world, "tb@br:mod.target_fn")


async def test_a_preserved_node_keeps_the_overlay_edges_it_does_not_own(world):
    """D6 (U4): a node kept alive by a plain foreign caller loses the outgoing edges its own
    project owns. For a base node that leaves W's retarget in place; for a W node it takes
    W's own OVL_ edge too."""
    await _edge(world, "CALLS", "tb:caller.keep", "tb:mod.helper")
    await _edge(world, "CALLS", "tb:mod.helper", "tb:caller.run")
    await _edge(world, "OVL_CALLS", "tb:mod.helper", "tb@br:mod.target_fn", view=W, retarget=True)
    await _edge(world, "CALLS", "tb@br:caller.keep", "tb@br:mod.helper")
    await _edge(world, "OVL_CALLS", "tb@br:mod.helper", "tb:caller.run", view=W)

    await _reparse(world, "file", ["B mod"], drop=("tb:mod.helper",))
    await _reparse(world, "file", ["W mod"], drop=("tb@br:mod.helper",))

    assert await _exists(world, "tb:mod.helper")
    assert await _exists(world, "tb@br:mod.helper")
    edges = await _edges(world)
    assert ("CALLS", "tb:mod.helper", "tb:caller.run") not in edges
    assert ("OVL_CALLS", "tb:mod.helper", "tb@br:mod.target_fn") in edges
    assert ("OVL_CALLS", "tb@br:mod.helper", "tb:caller.run") not in edges


async def test_member_defines_re_resolution_drops_only_its_own_overlay_edges(world):
    """The typed member-DEFINES delete gains its OVL_ variant, scoped to the resolving
    project's view. Two W members in one call: neither loses its delete to the planner."""
    await _edge(world, "OVL_DEFINES", "tb@br:mod.Gadget", "tb:member.m1", view=W)
    await _edge(world, "OVL_DEFINES", "tb:mod.Widget", "tb@br:mod.m2", view=W)
    await _edge(world, "DEFINES", "tb@br:mod.Gadget", "tb@br:mod.m3")

    def member(module: str, uid: str) -> ParsedRelationship:
        return ParsedRelationship(
            from_qualified_name=module,
            rel_type=RelType.DEFINES,
            to_name=uid,
            properties={"parent_type_name": "Nope"},  # no TypeDef: the module fallback
        )

    await world.resolve_member_defines(B, [member("tb:member", "tb:member.m1")])
    assert ("OVL_DEFINES", "tb@br:mod.Gadget", "tb:member.m1") in await _edges(world)

    await world.resolve_member_defines(W, [member("tb@br:mod", "tb@br:mod.m2"), member("tb@br:mod", "tb@br:mod.m3")])
    edges = await _edges(world)
    assert ("OVL_DEFINES", "tb:mod.Widget", "tb@br:mod.m2") not in edges
    assert ("DEFINES", "tb@br:mod.Gadget", "tb@br:mod.m3") not in edges
    assert {("DEFINES", "tb@br:mod", "tb@br:mod.m2"), ("DEFINES", "tb@br:mod", "tb@br:mod.m3")} <= edges


async def test_a_citation_revoke_drops_only_its_own_overlay_citations(world):
    """The typed citation revoke gains its OVL_ variant, scoped to the revoking project's view:
    B re-parsing a citing file leaves W's citation of it, W's revoke takes its own."""
    await _edge(world, "DOCUMENTS", "tb:adr", "tb:caller.run", link_type="citation")
    await _edge(world, "OVL_DOCUMENTS", "tb@br:adr", "tb:caller.run", view=W, link_type="citation")
    await _edge(world, "OVL_DOCUMENTS", "tb:adr", "tb@br:mod.target_fn", view=W, link_type="citation")

    await world.resolve_citations(B, {}, file_paths=["caller.py"])
    edges = await _edges(world)
    assert ("DOCUMENTS", "tb:adr", "tb:caller.run") not in edges
    assert ("OVL_DOCUMENTS", "tb@br:adr", "tb:caller.run") in edges

    await world.resolve_citations(W, {}, file_paths=["mod.py"])
    assert ("OVL_DOCUMENTS", "tb:adr", "tb@br:mod.target_fn") not in await _edges(world)
