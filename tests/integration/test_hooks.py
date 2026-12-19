"""The routing hooks' raw Cypher, against a real Memgraph.

The hooks bypass GraphClient (it takes seconds to import, and they run on every grep), so
their queries are not covered by anything else that exercises the graph layer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from code_atlas import hooks
from code_atlas.parsing.ast import ParsedEntity
from code_atlas.schema import SCHEMA_VERSION, NodeLabel, Visibility

if TYPE_CHECKING:
    from code_atlas.graph.client import GraphClient
    from code_atlas.settings import AtlasSettings

pytestmark = pytest.mark.integration

PROJECT = "test_hooks"


def _entity(name: str, label: NodeLabel = NodeLabel.CALLABLE) -> ParsedEntity:
    return ParsedEntity(
        name=name,
        qualified_name=f"{PROJECT}:mod.{name}",
        label=label,
        kind="function" if label == NodeLabel.CALLABLE else "class",
        line_start=7,
        line_end=9,
        file_path="mod.py",
        docstring=None,
        signature=None,
        visibility=Visibility.PUBLIC,
        content_hash="h",
    )


async def test_memgraph_context_and_lookup(graph_client: GraphClient, settings: AtlasSettings) -> None:
    await graph_client.ensure_schema()  # the fixture wipes every node, the SchemaVersion marker included
    entities = [_entity("target"), _entity("caller_a"), _entity("caller_b"), _entity("Holder", NodeLabel.TYPE_DEF)]
    await graph_client.upsert_file_entities(PROJECT, "mod.py", entities, [])
    await graph_client.execute_write(
        "UNWIND $edges AS e MATCH (a {uid: e[0]}), (b {uid: e[1]}) "
        "FOREACH (_ IN CASE WHEN e[2] = 'CALLS' THEN [1] ELSE [] END | CREATE (a)-[:CALLS]->(b)) "
        "FOREACH (_ IN CASE WHEN e[2] = 'REFERENCES' THEN [1] ELSE [] END | CREATE (a)-[:REFERENCES]->(b))",
        {
            "edges": [
                [f"{PROJECT}:mod.caller_a", f"{PROJECT}:mod.target", "CALLS"],
                [f"{PROJECT}:mod.caller_b", f"{PROJECT}:mod.target", "CALLS"],
                [f"{PROJECT}:mod.Holder", f"{PROJECT}:mod.target", "REFERENCES"],
            ]
        },
    )

    mg = settings.memgraph
    ctx: dict[str, Any] = {
        "project": PROJECT,
        "backend": "memgraph",
        "uri": f"bolt://{mg.host}:{mg.port}",
        "timeout_s": settings.health.connect_timeout_s,
    }
    picked = hooks._pick_project(ctx, hooks._run(ctx, hooks._count_query(ctx), projects=[PROJECT, "test_absent"]))
    assert picked["available"] is True
    assert picked["entities"] == 4
    assert picked["schema"] == SCHEMA_VERSION

    rows = hooks.lookup(picked, ["target", "missing"])
    assert len(rows) == 1
    row = rows[0]
    assert (row["uid"], row["label"], row["file"], row["line"]) == (f"{PROJECT}:mod.target", "Callable", "mod.py", 7)
    assert (row["callers"], row["refs"]) == (2, 3)


# An overlay worktree of PROJECT (ADR-0057) that changed mod.py, a sibling overlay, and a
# full worktree with its own copy of mod.py and util.py. Each node: uid, project, file. Each
# edge: type, from, to, the view of an OVL_ edge.
WT, SIB, FULL = f"{PROJECT}@br", f"{PROJECT}@other", f"{PROJECT}@full"
_NODES = [
    (f"{PROJECT}:mod.target", PROJECT, "mod.py"),  # shadowed by WT's twin
    (f"{PROJECT}:util.helper", PROJECT, "util.py"),  # unchanged: WT reads it from the base
    (f"{PROJECT}:caller.run", PROJECT, "caller.py"),
    (f"{WT}:mod.target", WT, "mod.py"),
    (f"{SIB}:x.other_run", SIB, "x.py"),
    (f"{FULL}:mod.target", FULL, "mod.py"),
    (f"{FULL}:util.helper", FULL, "util.py"),
]
_EDGES = [
    ("CALLS", f"{PROJECT}:caller.run", f"{PROJECT}:util.helper", None),
    ("CALLS", f"{PROJECT}:mod.target", f"{PROJECT}:util.helper", None),  # from a shadowed caller
    ("CALLS", f"{PROJECT}:caller.run", f"{PROJECT}:mod.target", None),
    ("OVL_CALLS", f"{WT}:mod.target", f"{PROJECT}:util.helper", WT),  # WT's twin still calls it
    ("OVL_CALLS", f"{PROJECT}:caller.run", f"{WT}:mod.target", WT),  # the retargeted base caller
    ("OVL_CALLS", f"{SIB}:x.other_run", f"{PROJECT}:util.helper", SIB),  # another worktree's call
    ("CALLS", f"{FULL}:mod.target", f"{FULL}:util.helper", None),  # the full copy's own call
]


@pytest.fixture
async def worktree_world(graph_client: GraphClient, settings: AtlasSettings) -> dict[str, Any]:
    """The seeded graph, and the connection half of a hook context for it."""
    await graph_client.ensure_schema()
    await graph_client.execute_write(
        "UNWIND $rows AS row CREATE (p:Project:Entity) SET p = row, p.name = row.uid, p.project_name = row.uid",
        {
            "rows": [
                {"uid": PROJECT, "mode": "full"},
                {"uid": WT, "mode": "overlay", "base_project": PROJECT, "shadow_paths": ["mod.py"]},
                {"uid": SIB, "mode": "overlay", "base_project": PROJECT, "shadow_paths": ["x.py"]},
                {"uid": FULL, "mode": "full", "main_root": "/r/test_hooks"},
            ]
        },
    )
    for uid, project, path in _NODES:
        await graph_client.execute_write(
            "CREATE (:Callable:Entity {uid: $uid, project_name: $p, file_path: $f, name: $name, line_start: 3})",
            {"uid": uid, "p": project, "f": path, "name": uid.rsplit(".", 1)[1]},
        )
    for rel, a, b, view in _EDGES:
        props = "{view: $view}" if view else ""
        await graph_client.execute_write(
            f"MATCH (a {{uid: $a}}), (b {{uid: $b}}) CREATE (a)-[:{rel} {props}]->(b)", {"a": a, "b": b, "view": view}
        )
    mg = settings.memgraph
    return {"backend": "memgraph", "uri": f"bolt://{mg.host}:{mg.port}", "timeout_s": settings.health.connect_timeout_s}


def _session(conn: dict[str, Any], project: str, *, linked_worktree: bool) -> dict[str, Any]:
    """The context resolve_context builds for a session in *project*'s checkout: the count
    query picks the graph project (the checkout's own first, then main), as it does live."""
    ctx = {**conn, "project": project, "linked_worktree": linked_worktree}
    candidates = [project, PROJECT] if linked_worktree else [project]
    return hooks._pick_project(ctx, hooks._run(ctx, hooks._count_query(ctx), projects=candidates))


async def test_an_overlay_worktree_lookup_reads_through_to_its_base(worktree_world: dict[str, Any]) -> None:
    """Plan PR5/C26: in an overlay worktree an unchanged name is found in the base, a shadowed
    base node is not, an inbound OVL_CALLS of this overlay counts, and another's does not."""
    worktree = _session(worktree_world, WT, linked_worktree=True)
    assert worktree["graph_project"] == WT
    rows = {r["uid"]: r for r in hooks.lookup(worktree, ["helper", "target", "other_run"])}
    assert set(rows) == {f"{PROJECT}:util.helper", f"{WT}:mod.target"}
    # helper: the base caller and the overlay's own twin -- not the shadowed base caller, not SIB's.
    assert (rows[f"{PROJECT}:util.helper"]["callers"], rows[f"{PROJECT}:util.helper"]["refs"]) == (2, 2)
    assert rows[f"{WT}:mod.target"]["callers"] == 1  # the retargeted base caller

    # The main checkout's lookup is today's: its own nodes and base edges only.
    main = _session(worktree_world, PROJECT, linked_worktree=False)
    rows = {r["uid"]: r for r in hooks.lookup(main, ["helper", "target", "other_run"])}
    assert set(rows) == {f"{PROJECT}:util.helper", f"{PROJECT}:mod.target"}
    assert rows[f"{PROJECT}:util.helper"]["callers"] == 2


async def test_main_hides_a_full_worktree_and_the_full_worktree_hides_main(worktree_world: dict[str, Any]) -> None:
    """C26: a full worktree is a copy of main, not part of main's answer -- and in its own
    session it answers from its copy alone, never reading through to main."""
    main = _session(worktree_world, PROJECT, linked_worktree=False)
    rows = {r["uid"]: r for r in hooks.lookup(main, ["helper", "target"])}
    assert set(rows) == {f"{PROJECT}:util.helper", f"{PROJECT}:mod.target"}

    full = _session(worktree_world, FULL, linked_worktree=True)
    assert full["graph_project"] == FULL
    rows = {r["uid"]: r for r in hooks.lookup(full, ["helper", "target", "run"])}
    assert set(rows) == {f"{FULL}:util.helper", f"{FULL}:mod.target"}
    assert (rows[f"{FULL}:util.helper"]["callers"], rows[f"{FULL}:util.helper"]["refs"]) == (1, 1)


@pytest.mark.parametrize("project", [PROJECT, WT, FULL])
async def test_a_lookup_is_one_round_trip(
    worktree_world: dict[str, Any], project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hooks run on every grep: the worktree's Project read is folded into the lookup itself."""
    import neo4j

    ctx = _session(worktree_world, project, linked_worktree=project != PROJECT)
    sent: list[str] = []
    run = neo4j.Session.run

    def counting(self: Any, query: Any, *args: Any, **kwargs: Any) -> Any:
        sent.append(str(query))
        return run(self, query, *args, **kwargs)

    monkeypatch.setattr(neo4j.Session, "run", counting)
    assert hooks.lookup(ctx, ["helper", "target"])
    assert len(sent) == 1, sent
