"""Structural type contract for graph backends (Memgraph ``GraphClient`` and the
SQLite fallback ``SqliteGraphClient``).

Generalizes — doesn't replace — the narrow ``SearchGraph``/``GraphExecutor``
Protocols in :mod:`code_atlas.search.engine`, which remain valid subsets for
their specific call sites. ``GraphBackend`` covers the ~46 portable
``GraphClient`` methods identified as backend-agnostic (plain read/write CRUD,
resolution, embeddings, search) — the handful of Memgraph/MAGE-specific calls
(raw Cypher via ``execute``/``execute_write``, community detection) are *not*
part of this contract; callers that need those must branch on backend
capability themselves (see ``server/analysis.py``'s communities guard).

Like ``SearchGraph``/``GraphExecutor``, this Protocol is TYPE_CHECKING-only (``View``,
the read-scope value every query read takes, is the one runtime class here) —
it exists purely for static structural typing, never for runtime isinstance
checks. Modules that want to type a graph handle against this contract import
it inside their own ``if TYPE_CHECKING:`` block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from code_atlas.schema import NodeLabel

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence
    from typing import Protocol

# Labels whose ``file_path`` names the file they are *referenced from*, not a file that owns
# them, so a shadowed path must not hide them (plan D4).
REFERENCE_LABELS: frozenset[str] = frozenset({NodeLabel.ENV_VAR, NodeLabel.RESOURCE_FILE})


def _frozen_map[V](items: Mapping[str, V]) -> Mapping[str, V]:
    # Always copy: a MappingProxyType passed in may still front a dict its caller mutates.
    return MappingProxyType(dict(items))


@dataclass(frozen=True, slots=True)
class View:
    """Which part of the graph a query read answers from (ADR-0057).

    Every query-tool read takes one, as a required keyword, so the type checker finds every
    caller. A *base* view (``view is None``) is how every reader sees the graph today; an
    *overlay* view answers for worktree ``view`` from its own nodes plus its ``bases``' nodes
    outside the ``shadow`` set. A *union* view (plan C26) answers for several checkouts at once:
    ``views`` then names every overlay whose ``OVL_`` edges it admits, ``view`` the first of them.
    Unlike the ``GraphBackend`` protocol below, this class exists at runtime: callers build it.

    The mappings are read-only copies, so a View is immutable but **not hashable**:
    ``__hash__`` is ``None``, so ``hash()`` refuses it up front. Nothing keys a dict by one.
    """

    __hash__ = None

    view: str | None = None
    """The overlay worktree this view answers for; ``None`` for a base view."""
    projects: tuple[str, ...] = ()
    """Search scope: own project (and monorepo subs), bases, ``_global``, extra vaults."""
    code_projects: tuple[str, ...] = ()
    """Analysis scope: own projects (monorepo subs included) and bases, without ``_global`` or
    vaults; ``narrow_for_analysis`` cuts it to one directory."""
    bases: tuple[str, ...] = ()
    """The base projects an overlay view reads through to."""
    shadow: Mapping[str, bool] = field(default_factory=lambda: MappingProxyType({}))
    """``"<base project>|<file_path>"`` -> True for every base file the overlay replaces."""
    hidden: Mapping[str, bool] = field(default_factory=lambda: MappingProxyType({}))
    """Project name -> True for every worktree project this view must not see."""
    twins: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({}))
    """Base project -> the own projects overlaying it (``B`` -> ``(W,)``, ``B/sub`` -> ``(W/sub,)``);
    more than one only in a union view."""
    views: Mapping[str, bool] = field(default_factory=lambda: MappingProxyType({}))
    """Overlay view name -> True for every overlay whose ``OVL_`` edges this view admits.
    Defaults to ``{view: True}``; empty for a base view, which admits none."""
    checkouts: tuple[str, ...] = ()
    """The checkouts this view answers for, named in every query tool's answer (plan C26)."""
    code_dirs: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    """Code project -> its directory, ``/``-separated: relative to its checkout's root as
    ``resolve_view`` builds it (``""`` for the top project), relative to the analysed directory
    once ``narrow_for_analysis`` has narrowed the view. A project without an entry has no known
    directory and is shown with its stored paths."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "shadow", _frozen_map(self.shadow))
        object.__setattr__(self, "hidden", _frozen_map(self.hidden))
        object.__setattr__(self, "twins", _frozen_map(self.twins))
        object.__setattr__(self, "code_dirs", _frozen_map(self.code_dirs))
        views = self.views or ({self.view: True} if self.view is not None else {})
        object.__setattr__(self, "views", _frozen_map(views))

    @property
    def is_overlay(self) -> bool:
        return self.view is not None

    @property
    def is_plain(self) -> bool:
        """Nothing to filter: a read in this view must emit exactly today's query."""
        return self.view is None and not self.shadow and not self.hidden

    def params(self) -> dict[str, Any]:
        """The view as Cypher parameters, under the one set of names every query uses.

        ``atlas_view`` is the ``views`` map, not a name: one edge predicate,
        ``v[r.view] IS NOT NULL``, then serves a single overlay and a union of several alike,
        and an empty map (a base view) admits no ``OVL_`` edge."""
        return {
            "atlas_projects": list(self.projects),
            "atlas_bases": list(self.bases),
            "atlas_shadow_map": dict(self.shadow),
            "atlas_hidden_map": dict(self.hidden),
            "atlas_view": dict(self.views),
        }

    def visible(self, project: str, file_path: str | None, labels: Iterable[str] = ()) -> bool:
        """The node predicate in Python, for post-filters. Map semantics, as in Cypher: a node
        without a ``file_path`` is never shadowed, and neither is a reference node (D4)."""
        if project in self.hidden:
            return False
        if file_path is None or not REFERENCE_LABELS.isdisjoint(labels):
            return True
        return f"{project}|{file_path}" not in self.shadow

    def twin_uids(self, uid: str) -> list[str]:
        """The uids *uid* has in the overlays when it belongs to a base project: ``B:mod.fn`` ->
        ``[W:mod.fn]``, ``B/sub:mod.fn`` -> ``[W/sub:mod.fn]``; every listed overlay's, in order,
        in a union view (plan C26). Whether those nodes exist is the caller's question. Matched
        on the stored pairing, longest base first, never by parsing a project name out of the uid."""
        for base in sorted(self.twins, key=len, reverse=True):
            if uid.startswith(f"{base}:"):
                return [own + uid[len(base) :] for own in self.twins[base]]
        return []

    @classmethod
    def base(
        cls,
        projects: Sequence[str],
        code_projects: Sequence[str] | None = None,
        hidden: Iterable[str] = (),
        checkouts: Sequence[str] = (),
        dirs: Mapping[str, str] | None = None,
    ) -> View:
        """A base view over *projects*; *code_projects* defaults to the same list. *hidden* names
        the worktree projects that are not this view's (plan C26): ``get_node``, which is not
        project-scoped, must not answer from them. *dirs* is ``code_dirs``."""
        return cls(
            projects=tuple(projects),
            code_projects=tuple(projects if code_projects is None else code_projects),
            hidden=dict.fromkeys(hidden, True),
            checkouts=tuple(checkouts),
            code_dirs=dirs or {},
        )

    @classmethod
    def overlay(
        cls,
        *,
        own: Sequence[str],
        twins: Mapping[str, str],
        shadow_paths: Mapping[str, Sequence[str]],
        extra: Sequence[str] = (),
        hidden: Iterable[str] = (),
        checkouts: Sequence[str] = (),
        dirs: Mapping[str, str] | None = None,
    ) -> View:
        """Worktree ``own[0]``'s view (``own`` also lists its monorepo subs), reading through the
        base projects in *twins* (base -> the own project overlaying it) outside each base's
        *shadow_paths*. *extra* are the vaults searched beside it. Its code is every own project
        and every base; *dirs* is ``code_dirs``."""
        bases = tuple(twins)
        projects = dict.fromkeys([*own, *bases, *extra])
        return cls(
            view=own[0],
            projects=tuple(projects),
            code_projects=tuple(dict.fromkeys([*own, *bases])),
            code_dirs=dirs or {},
            bases=bases,
            shadow={f"{base}|{path}": True for base, paths in shadow_paths.items() for path in paths},
            hidden=dict.fromkeys(hidden, True),
            twins={base: (w,) for base, w in twins.items()},
            # Each own project's indexer writes its OVL_ edges under its own name, a monorepo
            # sub-project's included: the view admits them all.
            views=dict.fromkeys(own, True),
            checkouts=tuple(checkouts) or (own[0],),
        )

    @classmethod
    def union(
        cls,
        *,
        own: Sequence[str],
        overlays: Sequence[str],
        twins: Mapping[str, Sequence[str]],
        shadow: Iterable[str],
        bases: Sequence[str],
        extra: Sequence[str] = (),
        hidden: Iterable[str] = (),
        checkouts: Sequence[str] = (),
        dirs: Mapping[str, str] | None = None,
    ) -> View:
        """Several checkouts at once (plan C26): *own* lists each one's projects, *overlays* the
        overlay views among them -- whose ``OVL_`` edges are all admitted -- and *shadow* the
        ``"<base>|<path>"`` keys that none of them leaves unchanged. With no overlay listed this
        is a base view over *own* and *bases*. *dirs* is ``code_dirs``."""
        projects = tuple(dict.fromkeys([*own, *bases, *extra]))
        return cls(
            view=overlays[0] if overlays else None,
            projects=projects,
            code_projects=tuple(dict.fromkeys([*own, *bases])),
            bases=tuple(bases),
            shadow=dict.fromkeys(shadow, True),
            hidden=dict.fromkeys(hidden, True),
            twins={base: tuple(ws) for base, ws in twins.items()},
            views=dict.fromkeys(overlays, True),
            checkouts=tuple(checkouts),
            code_dirs=dirs or {},
        )


@dataclass(frozen=True, slots=True)
class OverlayContext:
    """What the write side needs to store a project as an overlay (ADR-0057, plan D8).

    Held per project by ``GraphClient.set_overlay`` and read by the writes that behave
    differently for an overlay (the package hierarchy, note links). *base* is the project the
    overlay reads through. A monorepo sub-project is a project of its own here, registered
    with its paired base sub-project, so no sub pairing is carried: everything a writer needs
    is one Project node's ``base_project``, which is also all the AST consumer reads.
    The shadow set is not held here: it changes per batch, so its readers re-read it.

    *pending* is in-process run state, never stored (plan PR9, C28 ii): the paths this run is
    about to parse into the overlay that the shadow set does not hold yet. A resolver defers a
    rel whose winner is a base node in one of them, rather than link it to a copy the run is
    about to hide. The AST stage drops a path once its batch has settled it, and drops them all
    before the final flush, so a path that never arrives cannot hold an edge back for good.
    """

    base: str
    pending: frozenset[str] = frozenset()


if TYPE_CHECKING:
    from code_atlas.graph.client import (
        CallStats,
        EmbedChunkWrite,
        ReplayableRels,
        RetargetStats,
        UpsertResult,
        _AnchorLookup,
        _CallLookup,
        _CitationLookup,
    )
    from code_atlas.parsing.ast import ParsedEntity, ParsedRelationship
    from code_atlas.parsing.detectors import PropertyEnrichment

    class GraphBackend(Protocol):
        """Structural subset of ``GraphClient`` shared by every graph backend.

        Covers connection lifecycle, schema bootstrap, entity/relationship
        CRUD, cross-file resolution, embeddings, and search — everything
        downstream modules (``indexing/*``, ``server/analysis.py``,
        ``dream.py``, ``parsing/detectors.py``, ``search/guidance.py``) need
        from whatever graph object they're constructed with.
        """

        # -- Connection lifecycle / schema ---------------------------------

        async def ping(self) -> bool: ...

        async def execute(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]: ...

        async def execute_write(self, query: str, params: dict[str, Any] | None = None) -> None: ...

        async def ensure_schema(self) -> None: ...

        async def get_schema_version(self) -> int | None: ...

        async def close(self) -> None: ...

        # -- Entity / relationship CRUD -------------------------------------

        async def upsert_file_entities(
            self,
            project_name: str,
            file_path: str,
            entities: list[ParsedEntity],
            relationships: list[ParsedRelationship],
        ) -> UpsertResult: ...

        async def upsert_batch_entities(
            self,
            project_name: str,
            file_data: dict[str, tuple[list[ParsedEntity], list[ParsedRelationship]]],
            *,
            rels_only: bool = False,
            rels_unchanged: Collection[str] = (),
        ) -> dict[str, UpsertResult]: ...

        async def delete_file_entities(self, project_name: str, file_path: str) -> list[str]: ...

        async def merge_project_node(self, project_name: str, **metadata: Any) -> None: ...

        async def get_batch_file_hashes(self, project_name: str, file_paths: list[str]) -> dict[str, str | None]: ...

        async def set_batch_file_hashes(
            self,
            project_name: str,
            file_hashes: dict[str, str],
            *,
            raw_hashes: Mapping[str, str] | None = None,
            raw_fill_only: Collection[str] = (),
        ) -> None: ...

        async def get_batch_rels_hashes(self, project_name: str, file_paths: list[str]) -> dict[str, str | None]: ...

        async def set_batch_rels_hashes(self, project_name: str, rels_hashes: dict[str, str]) -> None: ...

        async def merge_package_node(
            self, project_name: str, qualified_name: str, name: str, file_path: str
        ) -> None: ...

        # *shadowed*: for a project with an overlay context, the __init__.py paths whose
        # content differs from the base's -- a package is minted in the overlay only for
        # those, or where the base lacks it (ADR-0057 Hook B). Ignored otherwise.
        async def merge_package_batch(
            self, project_name: str, packages: list[tuple[str, str, str]], *, shadowed: Collection[str] = ()
        ) -> None: ...

        async def create_contains_edge(self, from_uid: str, to_uid: str) -> None: ...

        async def delete_project_data(self, project_name: str) -> None: ...

        async def update_project_metadata(self, project_name: str, **metadata: Any) -> None: ...

        # ADR-0057 bookkeeping. set_overlay_state records how a project was indexed (mode,
        # mode_reason, base_project; shadow_paths advances overlay_generation when it changes);
        # bump_content_epoch advances content_epoch once per AST flush that wrote the project.
        # The embedded backend has no overlays: it stores mode/mode_reason/base_project and
        # treats shadow_paths and the epoch as no-ops.
        async def set_overlay_state(
            self,
            project: str,
            *,
            mode: str,
            mode_reason: str,
            base_project: str | None,
            shadow_paths: Sequence[str] | None = None,
        ) -> None: ...

        async def bump_content_epoch(self, projects: Sequence[str]) -> None: ...

        # The write side of an overlay (ADR-0057, plan PR7). set_overlay registers -- or with
        # None clears -- the overlay context of a project for the writes that differ for one
        # (plan D8); the embedded backend holds no overlay, so it only accepts None.
        # get_base_raw_hashes reads a base's shadow keys: {file_path: raw_hash or None} for
        # *paths*, or for every file of the base when *paths* is None; a path the base lacks
        # is absent. delete_overlay_package removes an overlay's Package twin of a reverted
        # __init__.py.
        def set_overlay(self, project: str, ctx: OverlayContext | None) -> None: ...

        def overlay_context(self, project: str) -> OverlayContext | None: ...

        # Keeping an overlay's edges where its view needs them (ADR-0057, plan PR9). A path
        # entering the shadow set takes the overlay's own edges on its base copies along to the
        # twins (repoint_overlay_edges returns the citing entities whose citation it dropped, for
        # the caller to re-resolve); a reverted path hands them back to the base's copies
        # (repoint_overlay_edges_to_base); retarget_overlay_edges re-derives the base's edges into
        # the overlay's twins over *paths*, or its whole shadow set. No-ops without an overlay
        # context, so the embedded backend, which holds none, does nothing.
        async def repoint_overlay_edges(
            self, project: str, *, entered: Collection[str], siblings: Collection[str] = ()
        ) -> dict[str, list[str]]: ...

        async def repoint_overlay_edges_to_base(
            self, project: str, *, paths: Collection[str], siblings: Collection[str] = ()
        ) -> int: ...

        async def retarget_overlay_edges(
            self, project: str, *, paths: Collection[str] | None = None
        ) -> RetargetStats: ...

        async def get_base_raw_hashes(self, base: str, paths: Sequence[str] | None = None) -> dict[str, str | None]: ...

        async def delete_overlay_package(self, project: str, file_path: str) -> None: ...

        # An overlay whose base moved re-parses every file it holds (plan PR9 §7.3).
        async def clear_overlay_gate_hashes(self, project: str) -> None: ...

        async def get_project_status(self, project_name: str | None = None) -> list[dict[str, Any]]: ...

        # What an overlay View is built from (ADR-0057): the project's overlay state and its
        # base's epochs. None when the project is unknown; always None on the embedded
        # backend, which holds no overlay.
        async def get_view_inputs(self, project: str) -> dict[str, Any] | None: ...

        async def get_project_git_hash(self, project_name: str) -> str | None: ...

        async def get_project_extraction_key(self, project_name: str) -> str | None: ...

        async def get_project_file_paths(self, project_name: str) -> set[str]: ...

        async def count_entities(self, project_name: str) -> int: ...

        # count_project_data is the blast-radius read a destructive run makes BEFORE
        # it removes anything (ADR-0042 decision 2). One row per project the operation
        # reaches: {name, nodes, relationships, embedded_nodes, embed_chunks}, covering
        # the exact project_name and every "{project_name}/" child — the two
        # destructive calls reach that set by different routes, so the caller picks the
        # rows its action touches. `relationships` counts every edge with at least one
        # endpoint in that project, which is what DETACH DELETE removes; an edge
        # between two in-scope projects is therefore in both rows, so render them and
        # never sum that column.
        async def count_project_data(self, project_name: str) -> list[dict[str, Any]]: ...

        # -- Cross-file resolution -------------------------------------------

        # These three return the rels they could not settle for good. Resolution
        # reads the graph as it stands at that flush, so a callee upserted by a
        # *later* batch is invisible and the hash gate then never re-parses the
        # caller — the edge would be lost for the life of the index. See
        # ReplayableRels for the two ways that goes wrong and what each costs to
        # replay; ASTConsumer._retry_rels is what replays them.
        async def resolve_imports(self, project_name: str, import_rels: list[ParsedRelationship]) -> ReplayableRels: ...

        async def resolve_calls(
            self,
            project_name: str,
            call_rels: list[ParsedRelationship],
            *,
            lookup: _CallLookup | None = None,
            name_to_typedefs: dict[str, list[tuple[str, str]]] | None = None,
            test_patterns: Sequence[str] | None = None,
        ) -> ReplayableRels: ...

        async def build_anchor_lookup(self) -> _AnchorLookup: ...

        async def resolve_anchors(
            self,
            anchor_rels: list[ParsedRelationship],
            *,
            lookup: _AnchorLookup | None = None,
        ) -> None: ...

        async def invalidate_stale_anchors(self, changed_uids: set[str]) -> int: ...

        async def build_citation_lookup(self, project_name: str) -> _CitationLookup: ...

        # resolve_citations turns the ``citations`` strings extract_rationale
        # recorded on an entity ("ADR-0014") into DOCUMENTS(link_type='citation')
        # edges running (cited document) -> (citing entity), the same direction
        # every other DOCUMENTS edge runs; whatever fails to resolve lands on
        # the citing node's ``unresolved_citations``. ``confidence`` grades how
        # the document was identified — 1.0 only for a numbered file in a
        # scheme-named directory.
        # ``file_paths`` is the citing files being reparsed: their inbound
        # citation edges are deleted before the new ones are written, which is
        # the ONLY thing that revokes a citation whose comment was removed (the
        # edge is inbound to the citing file, so the _recreate_* delete phases
        # never see it). Pass it whenever a parse produced the payload, even if
        # the payload is empty — that empty case IS the removal. Leave it None
        # for project-wide ``retry_unresolved`` sweeps, which must not delete.
        async def resolve_citations(
            self,
            project_name: str,
            citations_by_uid: dict[str, list[str]],
            *,
            file_paths: Collection[str] | None = None,
            lookup: _CitationLookup | None = None,
            retry_unresolved: bool = False,
        ) -> None: ...

        # resolve_config_refs MERGEs the EnvVar/ResourceFile node each
        # READS_ENV/REFERENCES_FILE reference points at (the target does not
        # exist until this call creates it, like an ExternalPackage stub) and
        # links it. Names only: nothing from the reference's ``properties``
        # reaches the graph — see graph/client.py's "capture NAMES, never
        # VALUES" invariant.
        async def resolve_config_refs(self, project_name: str, ref_rels: list[ParsedRelationship]) -> None: ...

        # resolve_doc_links creates the heuristic DOCUMENTS edges (symbol_mention /
        # file_ref) a DocSection or Note emits. Deferred to the resolution flush
        # rather than written per file: the file_ref branch matches on a path
        # SUFFIX, which no index can serve, so it scans the project once per call.
        # An ambiguous match — more than one candidate node — stays unresolved.
        async def resolve_doc_links(self, project_name: str, doc_rels: list[ParsedRelationship]) -> None: ...

        # gc_orphaned_reference_nodes deletes EnvVar/ResourceFile nodes with
        # zero incoming edges. Those labels get no structural edges, so
        # incoming-edge count is their reference count. Run it AFTER the
        # batch's resolve_config_refs — between the relationship delete and
        # the recreate, a still-referenced node is momentarily unreferenced.
        async def gc_orphaned_reference_nodes(self) -> int: ...

        async def resolve_type_refs(
            self,
            project_name: str,
            type_rels: list[ParsedRelationship],
            *,
            lookup: _CallLookup | None = None,
            name_to_typedefs: dict[str, list[tuple[str, str]]] | None = None,
        ) -> ReplayableRels: ...

        async def resolve_member_defines(
            self,
            project_name: str,
            member_rels: list[ParsedRelationship],
            *,
            lookup: _CallLookup | None = None,
            name_to_typedefs: dict[str, list[tuple[str, str]]] | None = None,
        ) -> None: ...

        async def build_resolution_lookup(
            self, project_name: str
        ) -> tuple[_CallLookup, dict[str, list[tuple[str, str]]]]: ...

        async def update_external_package_versions(self, project_name: str, versions: dict[str, str]) -> None: ...

        async def upsert_external_stubs(
            self,
            project_name: str,
            package: str,
            symbols: list[dict[str, Any]],
            *,
            version: str = "",
            source: str = "",
        ) -> int: ...

        async def get_stubbed_package_versions(self, project_name: str) -> dict[str, str]: ...

        async def classify_external_package_provenance(self, project_name: str) -> dict[str, int]: ...

        async def get_package_dependents(
            self, name: str = "", *, min_projects: int = 1, exclude_stdlib: bool = False, limit: int = 100
        ) -> list[dict[str, Any]]: ...

        async def resolve_cross_project_imports(self, project_names: list[str]) -> int: ...

        async def resolve_warehouse_objects(self, project_names: list[str]) -> int: ...

        async def create_depends_on_edges(self, project_names: list[str]) -> int: ...

        async def apply_property_enrichments(self, enrichments: list[PropertyEnrichment]) -> None: ...

        # -- Detector lookups (parsing/languages/*.py) -------------------------

        async def find_entity_uids(
            self, project_name: str, wanted: list[tuple[str, str]]
        ) -> dict[tuple[str, str], str]: ...

        async def find_overridden_method(
            self, project_name: str, bases: list[str], method_name: str
        ) -> tuple[str, list[str]] | None: ...

        # -- Embeddings -------------------------------------------------------

        async def get_embedding_config(self) -> tuple[str, int] | None: ...

        async def set_embedding_config(self, model: str, dimension: int) -> None: ...

        async def get_project_embedding_model(self, project: str) -> str | None: ...

        async def set_project_embedding_model(self, project: str, model: str) -> None: ...

        async def get_embedding_models_by_project(self) -> dict[str, str]: ...

        async def resolve_value_references(self, project_name: str, ref_rels: list[ParsedRelationship]) -> None: ...

        async def resolve_protocol_conformance(self, project_name: str) -> int: ...

        async def resolve_inherits(self, project_name: str, inherit_rels: list[ParsedRelationship]) -> None: ...

        async def read_entity_texts(
            self,
            uids: list[str],
            *,
            labels: list[str] | None = None,
            chunk_size: int = 200,
        ) -> list[dict[str, Any]]: ...

        async def read_embed_hashes(
            self, uids: list[str], *, labels: list[str] | None = None
        ) -> dict[str, tuple[str | None, bool]]: ...

        async def find_unembedded_entities(
            self, project_name: str, *, limit: int = 5000, exclude_kinds: Collection[str] = ()
        ) -> list[tuple[str, str, str, str]]: ...

        async def find_embedded_entities(
            self, project_name: str, *, kinds: Collection[str] = ()
        ) -> list[tuple[str, str, str]]: ...

        async def clear_embeddings_for_uids(self, uids: list[str]) -> int: ...

        async def write_embeddings(
            self,
            items: list[tuple[str, list[float]]],
            chunk_size: int = 50,
            *,
            labels: list[str] | None = None,
        ) -> None: ...

        async def write_embed_hashes(
            self, items: list[tuple[str, str]], *, labels: list[str] | None = None
        ) -> None: ...

        async def read_embed_lines(
            self, uids: list[str], *, labels: list[str] | None = None
        ) -> dict[str, list[str]]: ...

        async def write_embed_lines(
            self, items: list[tuple[str, list[str]]], *, labels: list[str] | None = None
        ) -> None: ...

        async def write_embeddings_and_hashes(
            self,
            items: list[tuple[str, list[float], str]],
            *,
            labels: list[str] | None = None,
            model: str = "",
        ) -> None: ...

        async def write_embed_chunks(self, items: list[EmbedChunkWrite], *, model: str = "") -> None: ...

        async def delete_embed_chunks(self, parent_uids: list[str]) -> None: ...

        async def gc_orphaned_embed_chunks(self, project_name: str = "") -> int: ...

        async def find_embeddings_by_hash(self, hashes: list[str], model: str) -> dict[str, list[float]]: ...

        async def stamp_note_relations(self, note_uids: list[str]) -> int: ...

        async def clear_embeddings(self, project: str | None = None) -> int: ...

        async def count_embeddings_by_project(self) -> dict[str, int]: ...

        # -- Search -------------------------------------------------------------

        async def graph_search(
            self,
            query: str,
            label: str = "",
            limit: int = 20,
            project: str = "",
            projects: list[str] | None = None,
            *,
            view: View,
        ) -> list[dict[str, Any]]: ...

        async def text_search(
            self,
            query: str,
            label: str = "",
            limit: int = 20,
            project: str = "",
            projects: list[str] | None = None,
            *,
            view: View,
        ) -> list[dict[str, Any]]: ...

        async def vector_search(
            self,
            vector: list[float],
            label: str = "",
            limit: int = 20,
            project: str = "",
            threshold: float = 0.0,
            projects: list[str] | None = None,
            *,
            view: View,
        ) -> list[dict[str, Any]]: ...

        async def get_vector_index_info(self) -> list[dict[str, Any]]: ...

        async def get_text_index_info(self) -> list[dict[str, Any]]: ...

        async def rebuild_vector_indices(self, dimension: int) -> None: ...

        async def batch_call_stats(self, uids: list[str], *, top_n: int = 5, view: View) -> dict[str, CallStats]: ...

        # -- Analysis / diagram queries (server/analysis.py) ------------------
        #
        # One method per analyze_repo sub-analysis / generate_diagram diagram
        # type (plus trace_path/blast_radius) — each returns the raw record
        # data that function needs, already backend-agnostic (plain dicts, no
        # Memgraph Node/Relationship objects). The Python-side business logic
        # (sorting, dedup, SCC cycle detection, health scoring, Mermaid
        # rendering) stays in analysis.py, unchanged, operating on this data
        # identically regardless of which backend produced it. Communities
        # (MAGE Leiden clustering) is deliberately NOT part of this contract —
        # see server/analysis.py's _analyze_communities isinstance guard.

        async def node_exists(self, uid: str, *, view: View) -> bool: ...

        # trace_path_between returns from_exists/to_exists/found/hop_count/hops
        # plus path_weight (product of the chosen path's CALLS edge weights;
        # used to break ties between equal-hop-count paths).
        async def trace_path_between(
            self,
            from_uid: str,
            to_uid: str,
            max_depth: int,
            edge_types: tuple[str, ...],
            *,
            view: View,
        ) -> dict[str, Any]: ...

        # compute_blast_radius entries carry uid/name/qualified_name/label/
        # file_path/min_depth/direction plus three confidence signals:
        # ambiguous_only, confidence_score (best path's edge-weight product)
        # and test_only (reachable only through from_test CALLS edges).
        async def compute_blast_radius(
            self,
            uid: str,
            direction_kind: str,
            edge_types: tuple[str, ...],
            max_depth: int,
            *,
            view: View,
        ) -> list[dict[str, Any]]: ...

        async def get_structure_overview(
            self,
            project: str,
            path: str,
            limit: int,
            *,
            view: View,
        ) -> dict[str, list[dict[str, Any]]]: ...

        async def get_centrality_data(
            self, project: str, path: str, limit: int, *, view: View
        ) -> dict[str, list[dict[str, Any]]]: ...

        async def get_module_import_edges(
            self, project: str, path: str, *, view: View
        ) -> dict[str, list[dict[str, Any]]]: ...

        async def get_dependency_external_counts(
            self, project: str, path: str, *, view: View
        ) -> dict[str, list[dict[str, Any]]]: ...

        async def get_quality_data(self, project: str, path: str, *, view: View) -> dict[str, list[dict[str, Any]]]: ...

        async def get_patterns_data(
            self, project: str, path: str, limit: int, *, view: View
        ) -> dict[str, list[dict[str, Any]]]: ...

        async def get_dead_code_candidates(self, project: str, path: str, *, view: View) -> list[dict[str, Any]]: ...

        async def get_complexity_hotspots(
            self, project: str, path: str, limit: int, *, view: View
        ) -> list[dict[str, Any]]: ...

        async def get_git_signals_data(
            self,
            project: str,
            path: str,
            limit: int,
            bus_factor_threshold: int,
            *,
            view: View,
        ) -> dict[str, list[dict[str, Any]]]: ...

        async def get_diagram_packages(
            self, project: str, path: str, max_nodes: int, *, view: View
        ) -> list[dict[str, Any]]: ...

        async def get_diagram_inheritance(
            self, project: str, path: str, max_nodes: int, *, view: View
        ) -> list[dict[str, Any]]: ...

        async def get_diagram_module_detail(
            self, project: str, path: str, max_nodes: int, *, view: View
        ) -> dict[str, Any] | None: ...

        # get_module_summary returns six record lists keyed
        # modules/entities/internal_edges/fan_in/fan_out/docs — everything
        # analyze_repo(analysis="module_summary") needs to render a whole
        # module/package skeleton plus its scope boundary. Edge records carry a
        # decoded ``props`` dict (all relationship properties, whatever they
        # are) rather than a fixed confidence/strategy pair, so new CALLS edge
        # properties surface without a backend change.
        async def get_module_summary(
            self,
            project: str,
            path: str,
            limit: int,
            edge_limit: int,
            *,
            view: View,
        ) -> dict[str, list[dict[str, Any]]]: ...

        # -- Context expansion / navigation (search/engine.py's expand_context) --

        async def get_entity_by_uid(self, uid: str, label: str = "", *, view: View) -> dict[str, Any] | None: ...

        async def get_defining_parent(self, uid: str, *, view: View) -> dict[str, Any] | None: ...

        async def get_sibling_entities(self, uid: str, limit: int, *, view: View) -> list[dict[str, Any]]: ...

        async def get_package_docstring(self, uid: str, *, view: View) -> str | None: ...

        async def get_callers(
            self, uid: str, label: str, call_depth: int, limit: int, *, view: View
        ) -> list[dict[str, Any]]: ...

        async def get_callees(
            self, uid: str, label: str, call_depth: int, limit: int, *, view: View
        ) -> list[dict[str, Any]]: ...

        async def get_linked_docs(self, uid: str, label: str, limit: int, *, view: View) -> list[dict[str, Any]]: ...

        # -- get_node cascade / status queries (server/mcp.py, cli.py) -----------

        async def get_node_exact_matches(
            self, name: str, label: str, limit: int, *, view: View
        ) -> list[dict[str, Any]]: ...

        async def get_node_partial_matches(
            self, name: str, label: str, limit: int, *, view: View
        ) -> list[dict[str, Any]]: ...

        async def get_label_counts(self) -> dict[str, int]: ...

        async def get_project_dependency_edges(self) -> list[dict[str, Any]]: ...

        # -- Dream-mode lint queries (dream.py) -----------------------------------

        # Global reads over every project's notes. A base view sends today's text and drops
        # the hidden worktrees' rows in Python; an overlay view reads through the view (C10).

        async def get_existing_uids(self, uids: list[str], *, view: View) -> set[str]: ...

        async def get_orphan_notes(self, *, view: View) -> list[dict[str, Any]]: ...

        async def get_broken_anchor_notes(self, *, view: View) -> list[dict[str, Any]]: ...

        async def get_inbox_note_paths(self, *, view: View) -> list[str]: ...

        async def get_notes_for_dedup(self, *, view: View) -> list[dict[str, Any]]: ...

        # -- Git signals write path (indexing/git_signals.py) --------------------

        async def write_git_file_signals(self, project_name: str, label: str, items: list[dict[str, Any]]) -> int: ...

        async def write_co_change_edges(self, project_name: str, pairs: list[dict[str, Any]]) -> int: ...
