"""Async Memgraph client for Code Atlas.

Handles connection lifecycle, schema application, and version management.
Uses the neo4j async driver (Bolt protocol) which is compatible with Memgraph.
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import contextvars
import re
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import batched, groupby
from operator import attrgetter, itemgetter
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, NamedTuple, Self, TypeVar

from loguru import logger
from neo4j import AsyncGraphDatabase
from neo4j.exceptions import ClientError, TransientError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from code_atlas.schema import (
    _EMBEDDABLE_LABELS,
    _ENTITY_LABELS,
    _GRANT_ONLY_KINDS,
    _REFERENCE_COUNTED_LABELS,
    _TEXT_SEARCHABLE_LABELS,
    COMPONENT_ALIAS_PREFIXES,
    CUSTOM_COMPONENT_PREFIX,
    ECOSYSTEM_PYPI,
    ECOSYSTEM_UNKNOWN,
    FILE_HASH_LABELS,
    GLOBAL_PROJECT,
    IMPORT_ATOMIC_NAME,
    IMPORT_ECOSYSTEM,
    OVERLAY_PREFIX,
    PROVENANCE_DECLARED,
    PROVENANCE_STDLIB,
    PROVENANCE_UNDECLARED,
    RESOURCE_FILE_PREFIX,
    SCHEMA_VERSION,
    STDLIB_MODULE_NAMES,
    CallableKind,
    NodeLabel,
    NoteKind,
    RelType,
    TypeDefKind,
    base_type,
    build_vector_index_specs,
    env_var_uid,
    external_qualified_name,
    generate_composite_index_ddl,
    generate_drop_redundant_marker_ddl,
    generate_drop_text_index_ddl,
    generate_drop_vector_index_ddl,
    generate_existence_constraint_ddl,
    generate_index_ddl,
    generate_text_index_ddl,
    generate_unique_constraint_ddl,
    generate_vector_index_ddl,
    overlay_type,
    primary_label_expr,
    resource_file_uid,
    view_type_is,
    view_types,
)
from code_atlas.settings import SearchSettings, matches_test_pattern
from code_atlas.telemetry import caller_name, get_metrics, get_tracer
from code_atlas.telemetry import is_enabled as telemetry_enabled

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Generator, Iterable, Mapping, Sequence

    from neo4j import AsyncDriver

    from code_atlas.graph.protocol import OverlayContext, View
    from code_atlas.parsing.ast import ParsedEntity, ParsedRelationship
    from code_atlas.parsing.detectors import PropertyEnrichment
    from code_atlas.schema import VectorIndexSpec
    from code_atlas.settings import AtlasSettings

_tracer = get_tracer(__name__)


#: This module's own pass-through frames. `execute` and friends are what every read
#: and write goes through, so labelling by them would say "the time went into
#: execute" for every query in the system.
_QUERY_PLUMBING = frozenset(
    {
        "_timed_query",
        "execute",
        "execute_write",
        "execute_write_patient",
        "_execute_inner",
        "_execute_write_inner",
        "_execute_write_with_retry",
    }
)


@contextmanager
def _timed_query(kind: str) -> Generator[None]:
    """Record one graph round-trip against the method that made it.

    Attributed by *calling method*, not by query text. The text is unusable as a metric
    label -- a hundred-odd distinct statements is survivable, but `cypher_query` passes
    agent-authored Cypher straight through, so the label set would be unbounded and would
    carry user content into the metrics store. Method names are a closed set at exactly
    the granularity "which read is costing me" needs.

    The frame walk only happens when telemetry is on, and costs about a microsecond
    against a network round-trip.
    """
    if not telemetry_enabled():
        yield
        return
    op = caller_name(_QUERY_PLUMBING)
    started = time.perf_counter()
    try:
        yield
    finally:
        get_metrics().graph_query_seconds.record(time.perf_counter() - started, {"op": op, "kind": kind})


_VALID_LABELS: frozenset[str] = frozenset(lbl.value for lbl in NodeLabel)

# ---------------------------------------------------------------------------
# Relationship routing registry
#
# Every RelType must be creatable by *some* code path, or entities carrying
# it are silently dropped with no edges and no error (the exact failure
# class _validate_relationship_routing guards against — see schema.py's
# _validate_schema_completeness for the analogous node-label guarantee).
# ---------------------------------------------------------------------------

# Routed by _create_relationships via a direct uid-to-uid MATCH+MERGE.
_UID_ROUTED_REL_TYPES: frozenset[RelType] = frozenset(
    {
        RelType.DEFINES,
        RelType.CONTAINS,
        RelType.OVERRIDES,
        RelType.EXPORTS,
        RelType.TESTS,
        RelType.HANDLES_ROUTE,
        RelType.HANDLES_EVENT,
        RelType.HANDLES_COMMAND,
        RelType.INJECTED_INTO,
        RelType.LINKS_TO,
        RelType.DERIVED_FROM,
        RelType.SUPERSEDES,
        RelType.CONTRADICTS,
    }
)

# Routed by _create_relationships via name matching (INHERITS/IMPLEMENTS by type
# name). IMPLEMENTS also has a uid-shaped path (detector-emitted target uids), but
# it always falls back to this name-matched route for parser-emitted bare names.
_NAME_ROUTED_REL_TYPES: frozenset[RelType] = frozenset(
    {
        RelType.IMPLEMENTS,
    }
)

# Resolved post-batch, after all files in a batch are upserted (see
# GraphClient.resolve_calls / resolve_imports / resolve_uses_type /
# resolve_config_refs) — not part of _create_relationships at all.
# READS_ENV/REFERENCES_FILE belong here because their *target* node does not
# exist until resolution MERGEs it, exactly like an ExternalPackage stub.
# Rows per CALLS-edge write. The sweep is project-wide (ADR-0026), so its size
# tracks the codebase, not a batch — fmtlib/fmt alone resolves tens of thousands
# of edges. Chunking keeps any single transaction well inside the write timeout.
_CALLS_WRITE_CHUNK = 2000

_CASE_INSENSITIVE_NAMESPACES: frozenset[str] = frozenset(
    {
        # apex.py coins these
        "apex",
        "sobject",
        "label",
        "page",
        "component",
        # salesforce.py coins these
        "flow",
        "cmdt",
        "aura",
        "lwc",
        "validationrule",
        "recordtype",
        "fieldset",
        "weblink",
        "listview",
        "permset",
        "profile",
        "flexipage",
        "quickaction",
        "app",
        "layout",
        "tab",
        "messagechannel",
        "globalvalueset",
    }
)
"""Root qualified-name segments whose names Salesforce itself matches case-insensitively.

``FROM ACCOUNT`` in Apex and ``Account.object-meta.xml`` are the same object, and an
LWC importing ``@salesforce/apex/marketServices.foo`` against a class named
``MarketServices`` deploys. **Only Salesforce works this way** — Python, TypeScript,
Go and Rust imports are case-sensitive, and folding those would mint edges the
language itself rejects.

The gate is on the *node* side: a node enters the fold map only if its
``qualified_name``'s first dotted segment is one of these. In a repo with no
Salesforce metadata the map is therefore empty and the feature costs one
``partition()`` per node. Six of these segments (``app``, ``page``, ``component``,
``layout``, ``tab``, ``profile``) are also plausible directory names, but a
path-derived qualified name is rooted at a top-level directory (``src.``,
``force-app.``), so a bare one never appears first: measured across 77,540 entities
in three non-Salesforce repos, zero entered the map.

Literals rather than an import from ``parsing.languages.*`` — the graph layer does
not depend on a parser module, the same rule ``_WAREHOUSE_PREFIX`` follows. The
integration tests resolve through real parser output, so the two cannot drift
silently.
"""


def resolve_component_alias(
    to_name: str,
    internal_map: dict[str, str],
    folded_map: dict[str, str | None] | None = None,
) -> str | None:
    """The uid a ``cmp.<Name>`` target resolves to, or ``None``.

    Nothing mints a ``cmp.`` node: the prefix is a parser saying "a custom component
    named X, whose kind this file cannot determine". Salesforce shares one ``c``
    namespace between Aura and LWC and forbids the two from holding the same name,
    so at most one of ``aura.X`` / ``lwc.X`` exists in a deployable org and the first
    alias to match is the only one that can.

    *folded_map* is consulted after an exact alias misses, because a component name
    is an API name and Salesforce matches those case-insensitively like every other
    — ``<c:MyPanel>`` against a bundle folder named ``myPanel`` is the same
    component. Without it the two fixes compose into a gap: ``cmp.`` can never be a
    fold key itself, since nothing mints a ``cmp.`` qualified_name, so the widened
    target routes around the fold that would otherwise have caught it. An ambiguous
    fold refuses, exactly as it does everywhere else.

    Shared by both backends for the same reason :func:`build_case_folded_map` is:
    they are hand-written mirrors and a divergence here resolves an edge on one
    backend and stubs it on the other, silently.
    """
    if not to_name.startswith(CUSTOM_COMPONENT_PREFIX):
        return None
    bare = to_name[len(CUSTOM_COMPONENT_PREFIX) :]
    for alias in COMPONENT_ALIAS_PREFIXES:
        uid = internal_map.get(alias + bare)
        if uid is not None:
            return uid
    if folded_map is None:
        return None
    for alias in COMPONENT_ALIAS_PREFIXES:
        uid = folded_map.get((alias + bare).lower())
        if uid is not None:
            return uid
    return None


def build_case_folded_map(pairs: Iterable[tuple[str, str]]) -> dict[str, str | None]:
    """``lowercased qualified_name -> uid``, or ``None`` where two nodes collide.

    Shared by both backends rather than written twice, because the two
    ``resolve_imports`` implementations are hand-written mirrors and a divergence
    here would be silent: one backend would resolve an edge the other left as a
    stub, and the conformance ledger classifies resolution passes as not
    output-compared.

    Only nodes under :data:`_CASE_INSENSITIVE_NAMESPACES` enter the map — see there
    for why the gate is on the node side and why it is empty in a repo with no
    Salesforce metadata.

    A key mapping to ``None`` is a refusal, not a miss. Two SObjects differing only
    by case cannot both exist in one org, but two *nodes* can — a monorepo, a
    managed package, a parse artefact — and picking one would point an edge at an
    arbitrary member of the pair. ADR-0032's "a uid must identify exactly one
    definition" applied to what an edge points at.
    """
    folded: dict[str, str | None] = {}
    for qualified_name, uid in pairs:
        if not qualified_name:
            continue
        namespace, dot, _rest = qualified_name.partition(".")
        if not dot or namespace not in _CASE_INSENSITIVE_NAMESPACES:
            continue
        key = qualified_name.lower()
        folded[key] = None if key in folded else uid
    return folded


_WAREHOUSE_PREFIX = "ext/warehouse/warehouse."
"""How a warehouse-object stub's ``qualified_name`` actually reads once minted.

Two `warehouse` segments, and both earn their place. The first is the **ecosystem**
(ATL-194), which every external node now carries; the second is the namespace the SQL and
TMDL parsers emit as part of ``to_name`` (``warehouse.fct_orders``), which predates it.
They are not redundant -- an ecosystem segment is generated, a name segment is parsed --
but they do look it, which is why this says so.

NOT ``powerbi.WAREHOUSE_PREFIX``, and the difference cost a round of green-but-meaningless
tests: the parser emits an import target of ``warehouse.<obj>``, and ``resolve_imports``
then mints the stub under ``ext/`` like every other external symbol. Matching the parser's
spelling here found nothing at all against the real pipeline, while hand-seeded fixtures
that skipped the minting step passed happily.

Kept as a literal rather than imported so the graph layer does not depend on a parser
module; the integration tests seed through ``resolve_imports`` so the two cannot drift
without something failing.
"""

_WAREHOUSE_PRODUCER_KINDS: frozenset[str] = frozenset({"dbt_model", "dbt_snapshot"})
"""Entity kinds that produce a warehouse object. Both come from ``sql.py``'s dbt mode."""

# Labels the per-file content-hash reads cover: every entity label except the two
# structural ones the hash gate deliberately ignores. Package and Project carry a
# file_hash rather than per-entity content hashes, and the callers' `_classify_file`
# would treat them as entities that vanished. Derived from _ENTITY_LABELS rather than
# listed, so a new label joins the hash gate automatically instead of silently
# looking like a deleted entity on its first re-parse.
_HASHED_ENTITY_LABELS: tuple[NodeLabel, ...] = tuple(
    sorted(_ENTITY_LABELS - {NodeLabel.PACKAGE, NodeLabel.PROJECT}, key=lambda lbl: lbl.value)
)

# Labels whose file_path names a file this project *indexed*. Reference-counted
# stubs are excluded even though they carry a file_path: theirs names a file the
# project merely mentions, and counting it made every referenced data file look
# like a source file since deleted (see get_project_file_paths).
_INDEXED_FILE_LABELS: tuple[NodeLabel, ...] = tuple(
    sorted(
        _ENTITY_LABELS - {NodeLabel.PROJECT, NodeLabel.RESOURCE_FILE, NodeLabel.ENV_VAR},
        key=lambda lbl: lbl.value,
    )
)

# delete_project_data removes a project this many nodes per statement. One DETACH DELETE
# of a whole project is one transaction holding every deleted node and edge until commit,
# which on a Memgraph idling near its --memory-limit is how removing a project to free
# memory runs out of it instead.
DELETE_BATCH_SIZE = 5000
# ...and collects what the deletes freed every this many batches, and once at the end.
_DELETE_FREE_MEMORY_EVERY = 10
# Chunks first, so no batch strands a chunk whose parent is gone; the Project node is not
# here at all, because it is deleted last.
_PROJECT_DELETE_LABELS: tuple[NodeLabel, ...] = (
    NodeLabel.EMBED_CHUNK,
    *sorted(_ENTITY_LABELS - {NodeLabel.PROJECT}, key=lambda lbl: lbl.value),
)

# Labels an in-project import may resolve onto: everything an entity can be except
# the external stubs an unresolved import would itself mint, and the Project node.
_IMPORT_TARGET_LABELS: tuple[NodeLabel, ...] = tuple(
    sorted(
        _ENTITY_LABELS
        - {
            NodeLabel.EXTERNAL_PACKAGE,
            NodeLabel.EXTERNAL_SYMBOL,
            NodeLabel.RESOURCE_FILE,
            NodeLabel.ENV_VAR,
            NodeLabel.PROJECT,
        },
        key=lambda lbl: lbl.value,
    )
)

# --- Overlay retargets (ADR-0057, plan PR9) ---------------------------------------------
# The labels a shadowed file can hold: what a path entering or leaving an overlay's shadow set
# hides or shows. EnvVar and ResourceFile carry the *referenced* file's path (D4) and are never
# a shadowed endpoint; the external stubs carry none.
_SHADOWABLE_LABELS: tuple[NodeLabel, ...] = (
    NodeLabel.PACKAGE,
    NodeLabel.MODULE,
    NodeLabel.TYPE_DEF,
    NodeLabel.CALLABLE,
    NodeLabel.VALUE,
    NodeLabel.DOC_FILE,
    NodeLabel.DOC_SECTION,
    NodeLabel.NOTE,
)
# Who owns a base edge decides whether an overlay copies it (plan PR9 §1.1). These are owned
# by their SOURCE's file: a visible base source keeps its edge into a shadowed target, onto the
# overlay's twin. Citation DOCUMENTS are the exception inside DOCUMENTS (owned by the citing,
# i.e. target, file) and are re-resolved by key instead (C31). Never: CONTAINS (Hook B and uid
# routing), READS_ENV / REFERENCES_FILE / DEPENDS_ON (D4 targets, never shadowed),
# CO_CHANGES_WITH (D13), SIMILAR_TO.
_RETARGET_IN_TYPES: tuple[RelType, ...] = (
    RelType.CALLS,
    RelType.IMPORTS,
    RelType.USES_TYPE,
    RelType.INHERITS,
    RelType.IMPLEMENTS,
    RelType.OVERRIDES,
    RelType.TESTS,
    RelType.EXPORTS,
    RelType.REFERENCES,
    RelType.FEEDS,
    RelType.HANDLES_ROUTE,
    RelType.HANDLES_EVENT,
    RelType.HANDLES_COMMAND,
    RelType.REGISTERED_BY,
    RelType.DOCUMENTS,
    RelType.LINKS_TO,
    RelType.SUPERSEDES,
    RelType.CONTRADICTS,
    RelType.DERIVED_FROM,
)
# Owned by their TARGET's file: a cross-file DEFINES by the member's parse (the `_recreate_*`
# carve-out), an INJECTED_INTO by the consumer's detector. A shadowed source keeps its edge
# into a visible base target, from the overlay's twin (C30).
_RETARGET_OUT_TYPES: tuple[RelType, ...] = (RelType.DEFINES, RelType.INJECTED_INTO)
_RETARGET_PLAIN = "|".join((*_RETARGET_IN_TYPES, *_RETARGET_OUT_TYPES))
_RETARGET_OVL = "|".join(overlay_type(t) for t in (*_RETARGET_IN_TYPES, *_RETARGET_OUT_TYPES))
# Every relationship type but CONTAINS, plain and overlay: what a re-point (C28 i) moves.
# CONTAINS is Hook B's and uid routing's (R3), apart from the one revert case it handles itself.
_REPOINT_TYPES: tuple[RelType, ...] = tuple(t for t in RelType if t is not RelType.CONTAINS)
_REPOINT_OVL = "|".join(overlay_type(t) for t in _REPOINT_TYPES)
_ANY_PLAIN = "|".join(RelType)
# One seek per this many paths or uids.
_OVERLAY_SEEK_CHUNK = 500


@dataclass(frozen=True, slots=True)
class RetargetStats:
    """What one :meth:`GraphClient.retarget_overlay_edges` call changed (plan PR9)."""

    created: int = 0
    deleted: int = 0
    kept: int = 0


@dataclass(frozen=True, slots=True)
class _RetargetPlan:
    """The reads of a retarget sweep: the edges it wants and the retarget edges that exist,
    each keyed ``(from uid, overlay type, to uid, link_type or '')``."""

    desired: dict[tuple[str, str, str, str], dict[str, Any]]
    existing: set[tuple[str, str, str, str]]


def _repoint_merge_query(rel_type: str) -> str:
    """A re-pointed edge's write: an overlay type in the row's view ``e.v``, a plain type as is;
    DOCUMENTS keyed by its link type as well. ``ON CREATE`` only, so an edge the overlay's own
    resolution already wrote keeps its own (fresher) facts."""
    keys = ["view: e.v"] if rel_type.startswith(OVERLAY_PREFIX) else []
    if base_type(rel_type) == RelType.DOCUMENTS:
        keys.append("link_type: e.lt")
    body = f" {{{', '.join(keys)}}}" if keys else ""
    return (
        f"UNWIND $rels AS e MATCH (a:{NodeLabel.ENTITY} {{uid: e.a}}), (b:{NodeLabel.ENTITY} {{uid: e.b}}) "
        f"MERGE (a)-[r:{rel_type}{body}]->(b) ON CREATE SET r += e.props"
    )


def _retarget_desired(
    rows: list[dict[str, Any]],
    shadow: Mapping[str, bool],
    twin: Callable[[str], str],
    twins: Mapping[str, str | None],
) -> tuple[dict[tuple[str, str, str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Apply the ownership rule to base edges ``{a, afp, t, b, bfp, props}`` (plan PR9 §1.1).

    Returns the wanted retarget edges, keyed ``(from, overlay type, to, link_type)``, and the
    citations ``{entity, citation}`` out of a shadowed document into a visible entity, which are
    re-resolved by key rather than copied. *twins* maps each existing twin uid to its
    ``content_hash``, which decides whether a retargeted anchor is stale.
    """
    desired: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    citations: list[dict[str, Any]] = []
    for r in rows:
        props = {k: v for k, v in (r["props"] or {}).items() if k not in ("view", "retarget")}
        lt = props.get("link_type") or ""
        a_hidden, b_hidden = r["afp"] in shadow, r["bfp"] in shadow
        if r["t"] == RelType.DOCUMENTS and lt == "citation":
            if a_hidden and not b_hidden and props.get("citation"):
                citations.append({"entity": r["b"], "citation": props["citation"]})
            continue
        if r["t"] in _RETARGET_OUT_TYPES:
            if not (a_hidden and not b_hidden and twin(r["a"]) in twins):
                continue
            key = (twin(r["a"]), overlay_type(r["t"]), r["b"], lt)
        else:
            if a_hidden or not b_hidden or twin(r["b"]) not in twins:
                continue
            key = (r["a"], overlay_type(r["t"]), twin(r["b"]), lt)
            if lt == "anchor":
                props["stale"] = props.get("anchor_hash") != twins[twin(r["b"])]
        desired[key] = props
    return desired, citations


def _retarget_merge_query(rel_type: str) -> str:
    """A retarget edge's write: ``OVL_<T> {view: $w, retarget: true}`` (DOCUMENTS keyed by its
    link type too), its facts refreshed from the base edge it copies on every sweep."""
    lt = ", link_type: e.lt" if base_type(rel_type) == RelType.DOCUMENTS else ""
    return (
        f"UNWIND $rels AS e MATCH (a:{NodeLabel.ENTITY} {{uid: e.a}}), (b:{NodeLabel.ENTITY} {{uid: e.b}}) "
        f"MERGE (a)-[r:{rel_type} {{view: $w, retarget: true{lt}}}]->(b) SET r += e.props"
    )


_POST_BATCH_REL_TYPES: frozenset[RelType] = frozenset(
    {
        RelType.CALLS,
        RelType.IMPORTS,
        RelType.USES_TYPE,
        RelType.READS_ENV,
        RelType.REFERENCES_FILE,
        RelType.REFERENCES,
        # Same reason as REFERENCES: the registrar is named, not uid'd, and must resolve
        # in the decorated entity's own scope rather than by a project-wide match.
        RelType.REGISTERED_BY,
        # INHERITS is here, not name-routed, because a base is very often external
        # (StrEnum, ABC, Protocol, BaseSettings) and the ExternalSymbol it must point at
        # is MERGEd by resolve_imports — which runs in the deferred flush, after
        # _create_relationships. Written at create time the MATCH simply found nothing,
        # so 43 of 45 classes with a base carried no inheritance edge at all.
        RelType.INHERITS,
        # Every DOCUMENTS route is post-batch. The heuristic ones (symbol_mention,
        # file_ref) used to resolve inline in _create_relationships, which made a
        # whole-graph scan part of writing each doc file: measured 57ms per file
        # against a 78k-node graph, and trading-bot is 2,651 doc files. Pooling them
        # into the flush also fixes a correctness hole the inline route could not —
        # a doc referencing a file indexed LATER in the same run saw a target that
        # did not exist yet, and the reference was silently dropped rather than
        # retried. Two DOCUMENTS lanes were already post-batch — anchors via
        # resolve_anchors, and citations via resolve_citations, the latter driven by
        # the entity's `citations` property — and resolve_doc_links now joins them.
        RelType.DOCUMENTS,
    }
)

# Config references, split out of _POST_BATCH_REL_TYPES so callers that only
# care about the EnvVar/ResourceFile pair (the AST consumer's partitioning,
# the SQLite backend's create-phase skip list) do not have to re-enumerate it.
_CONFIG_REF_REL_TYPES: frozenset[RelType] = frozenset(
    {
        RelType.READS_ENV,
        RelType.REFERENCES_FILE,
    }
)

# Created by dedicated, out-of-band methods rather than per-file parsing:
# DEPENDS_ON has two producers with different endpoint shapes — project-to-project
# (the monorepo dependency graph, create_depends_on_edges) and Project ->
# ExternalPackage carrying the manifest-declared version
# (update_external_package_versions, since v18). Neither is parser-driven, which
# is the only thing this set asserts; do NOT read it as "project-to-project", and
# label BOTH endpoints in any query over it or the two producers' edges mix.
# SIMILAR_TO is materialized by the (future) dream-mode consolidation pass, not parsing;
# CO_CHANGES_WITH is written by indexing/git_signals.py's write_git_signals,
# triggered by the one-shot `atlas mine-git-history` CLI command, not by the
# parsing/indexing pipeline.
_OUT_OF_BAND_REL_TYPES: frozenset[RelType] = frozenset(
    {
        RelType.DEPENDS_ON,
        RelType.SIMILAR_TO,
        RelType.CO_CHANGES_WITH,
        # Written by resolve_warehouse_objects at monorepo level, not by any parser: the
        # producer and the consumer are in different sub-projects and neither file names
        # the other.
        RelType.FEEDS,
    }
)


def _validate_relationship_routing() -> None:
    """Ensure every RelType is routed by some code path.

    Raises RuntimeError at import time if any RelType is missing — prevents
    a new relationship type from silently producing zero edges.

    ## Migration rule

    Every routed type ``T`` has an overlay twin ``OVL_T`` (``schema.overlay_type``) that the
    same router writes for an overlay project when the target is its base's (ADR-0057). It is
    not a ``RelType`` member, so nothing here enumerates it. Any data migration that clears
    ``T`` edges -- the ``_migrate_v*`` steps that delete CALLS by strategy, confidence or
    weight, or clear a resolver's edges so the next index rewrites them -- must clear
    ``OVL_T`` in the same step, or an overlay keeps edges its base just lost.
    """
    routed = _UID_ROUTED_REL_TYPES | _NAME_ROUTED_REL_TYPES | _POST_BATCH_REL_TYPES | _OUT_OF_BAND_REL_TYPES
    missing = set(RelType) - routed
    if missing:
        raise RuntimeError(f"RelTypes not routed anywhere in GraphClient: {missing}")


_validate_relationship_routing()


# ---------------------------------------------------------------------------
# Config references (EnvVar / ResourceFile)
#
# SECURITY INVARIANT — capture NAMES, never VALUES.
#
# ``os.getenv("API_KEY", "sk-live-abc123")`` puts a live secret in the default
# argument, and a referenced config file's *contents* are secrets far more
# often than its path is.  If a value or a default ever reached a node
# property, it would be persisted in the graph AND — for any label that is
# embeddable — shipped verbatim to a third-party embedding API.
#
# The invariant is enforced structurally rather than by review: _plan_config_refs
# builds each node from a fixed four-key allowlist derived only from the
# reference's *target name*, and never reads ``rel.properties`` at all.  Edges
# are written bare for the same reason — a parser that starts attaching a
# ``default=`` property cannot leak it through this path.  Neither label is in
# _EMBEDDABLE_LABELS, so nothing here can reach an embedding provider even if
# the allowlist were widened later.
# ---------------------------------------------------------------------------


class _ConfigRefPlan(NamedTuple):
    """Nodes to MERGE and edges to create for one batch of config references."""

    env_nodes: dict[str, dict[str, str]]  # uid -> allowlisted node properties
    file_nodes: dict[str, dict[str, str]]  # uid -> allowlisted node properties
    edges: list[tuple[str, str, str]]  # (from_uid, to_uid, rel_type)


def _normalize_resource_path(raw: str) -> str:
    """Canonicalize a referenced path so one file yields one node.

    Backslashes fold to forward slashes and leading ``./`` segments are
    stripped, so ``./data\\fixtures.json`` and ``data/fixtures.json`` converge.
    Nothing else is rewritten: the path is not resolved against the filesystem
    (the reference may well point at a file that does not exist) and ``..`` is
    left intact rather than collapsed, since collapsing it would silently merge
    references made from different directories.
    """
    path = raw.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _plan_config_refs(project_name: str, ref_rels: list[ParsedRelationship]) -> _ConfigRefPlan:
    """Turn READS_ENV/REFERENCES_FILE references into nodes + edges to write.

    Pure and backend-agnostic — both graph backends share it so they cannot
    drift on uid construction, normalization, or the names-only allowlist.
    """
    env_nodes: dict[str, dict[str, str]] = {}
    file_nodes: dict[str, dict[str, str]] = {}
    edges: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    for rel in ref_rels:
        if rel.rel_type == RelType.READS_ENV:
            name = rel.to_name.strip()
            if not name:
                continue
            uid = env_var_uid(name)
            # GLOBAL_PROJECT, not project_name: one node per variable name
            # across every indexed repo (see schema.env_var_uid).
            env_nodes.setdefault(
                uid,
                {"uid": uid, "project_name": GLOBAL_PROJECT, "name": name, "qualified_name": uid},
            )
        elif rel.rel_type == RelType.REFERENCES_FILE:
            path = _normalize_resource_path(rel.to_name)
            if not path:
                continue
            uid = resource_file_uid(project_name, path)
            file_nodes.setdefault(
                uid,
                {
                    "uid": uid,
                    "project_name": project_name,
                    "name": path.rsplit("/", 1)[-1],
                    "qualified_name": f"{RESOURCE_FILE_PREFIX}{path}",
                    # Without this the path survives only inside the uid, so nothing that
                    # filters or renders by file_path can see the node at all.
                    "file_path": path,
                },
            )
        else:
            continue

        key = (rel.from_qualified_name, uid, rel.rel_type.value)
        if key not in seen:
            seen.add(key)
            edges.append(key)

    return _ConfigRefPlan(env_nodes=env_nodes, file_nodes=file_nodes, edges=edges)


def _assert_valid_label(label: str) -> None:
    """Raise ValueError if *label* is not a known NodeLabel value.

    Prevents Cypher injection when labels are interpolated into queries.
    """
    if label not in _VALID_LABELS:
        msg = f"Invalid node label: {label!r}"
        raise ValueError(msg)


# Every stage truncates at ``fetch_limit``, so *which* rows survive is part of the
# answer -- and without an ORDER BY that was decided by storage order (ATL-186). The
# caller's sort is stable and `rrf_fuse` reads list position as rank, so an arbitrary
# order was being fused as if it were a relevance signal.
#
# The key is mirrored verbatim in ``sqlite_graph.graph_search``; the two are compared
# by ``test_conformance``'s ranked assertions, so they must move together.
#
# * **tier** -- a node whose *name* contains the query beats one where only its
#   qualified_name (its module path) does. Not a new policy: the cascade already prices
#   a name match at 3.0 above a suffix match at 2.0. This applies that same rule inside
#   stage 3's flat 1.0 bucket, which the cascade left unordered.
# * **name** -- alphabetical, and the reason is de-clustering rather than alphabetisation.
#   A uid is ``project:module.path.name``, so ordering by it walks one module's entire
#   block: measured on the live graph, ``ORDER BY n.uid`` returned 188 of 189 rows from a
#   single module for "client", and was *worse* than storage order on every metric.
#   Ordering by name interleaves modules (mean longest same-module run 24 vs 100).
# * **uid** -- the tie-break, so the result is total and reproducible.
#
# ``size(name)`` was measured and rejected: it de-clusters slightly better but fetches
# ~36% more config/private-attribute nodes, ranks short false-substring hits above long
# true ones ("Research" over ``hybrid_search`` for query "search"), and its SQLite mirror
# needs ``length(CAST(x AS BLOB))`` because Memgraph ``size()`` counts UTF-8 *bytes*
# while SQLite ``length()`` counts code points -- a divergence no ASCII fixture can see.
# The tie-break for any query that cuts with a LIMIT (ATL-192). `qualified_name` is stable
# across rewrites and meaningful to a reader; `uid` is unique, so the pair is a total order
# and the cut is reproducible. Without it the surviving rows are whichever the storage
# engine reached first, which differs between the two backends and changes when a node is
# rewritten -- invisible until somebody compares two answers.
_LIMITED_QUERY_ORDER = "ORDER BY coalesce(n.qualified_name, ''), n.uid"


_GRAPH_SEARCH_ORDER = (
    "ORDER BY CASE WHEN coalesce(n.name,'') CONTAINS $query THEN 0 ELSE 1 END, coalesce(n.name,''), n.uid"
)


# -- The overlay view's query form (ADR-0057 Decision 2) ----------------------------
#
# A plain view -- no overlay anywhere -- sends exactly today's text (plan D2). Any other
# view binds its parameters once, ahead of the first MATCH, and tests every node and edge
# the read reaches against the bound names. Read inside a filter lambda, a `$param` map or
# list is re-evaluated per expanded edge: 10-1300x slower and still correct, so nothing
# but the static guard (T14) would notice. A UNION branch and a CALL {} subquery each need
# their own prelude or import.
_VIEW_PRELUDE = "WITH $atlas_shadow_map AS m, $atlas_projects AS ps, $atlas_view AS v, $atlas_hidden_map AS h"


def _node_ok(var: str) -> str:
    """*var* is in the view: not in a hidden project (plan D3), and not on a shadowed path.

    A null ``file_path`` makes a null key, which is never shadowed, so a Package or Project
    stays visible. EnvVar and ResourceFile are exempt (plan D4): their ``file_path`` names the
    file they are referenced from, not one that owns them.
    """
    return (
        f"h[{var}.project_name] IS NULL AND ({var}:{NodeLabel.ENV_VAR} OR {var}:{NodeLabel.RESOURCE_FILE} "
        f"OR m[{var}.project_name + '|' + {var}.file_path] IS NULL)"
    )


def _edge_ok(rvar: str) -> str:
    """*rvar* is in the view: a base edge, or an overlay edge of one of the view's overlays.

    ``v`` is the ``views`` map (``View.params``), so a union of several overlays (plan C26)
    needs no other text than one overlay does; with none (``v`` empty) every overlay edge is
    out. An ``OVL_`` edge always carries ``view``, and a null key reads as null anyway.
    """
    return f"(NOT type({rvar}) STARTS WITH 'OVL_' OR v[{rvar}.view] IS NOT NULL)"


def _view_params(view: View) -> dict[str, Any]:
    """The bound names' values; none for a plain view, whose text binds nothing."""
    return {} if view.is_plain else view.params()


def reads_one_project(project: str, view: View) -> bool:
    """An analysis read sends today's text: a plain view over *project* alone (plan D2)."""
    return view.is_plain and set(view.code_projects) <= {project}


@dataclass(frozen=True)
class AnalysisScope:
    """How an analysis read (``analyze_repo``, ``generate_diagram``, the web map) reads when it
    cannot send today's single-project text (``reads_one_project``): over ``View.code_projects``
    -- one checkout's own project and its bases (plan C8) -- and, in a view that filters,
    through the view's predicates.

    The projects are UNWOUND, one ``{project_name: cp}`` anchor per project, so every anchor
    keeps its label+project_name index seek; ``cps`` is the same list, for the far end of an
    edge. The view prelude binds ``m`` (the shadow map), so a Module in these texts is ``mo``.

    A read whose projects sit in different directories (``dirs``: a monorepo root with its
    sub-projects, narrowed by ``narrow_for_analysis``) also binds ``pd``, project -> the prefix
    its file paths are shown with, and matches and returns every path through ``at``. Without
    one, every text is the single-directory text.
    """

    view: View
    project: str

    @property
    def dirs(self) -> bool:
        """Some read project's files are shown under a directory prefix."""
        return any(self.view.code_dirs.get(p) for p in self.view.code_projects)

    @property
    def several(self) -> bool:
        """The read spans several checkouts, so neither a path nor a qualified name names one
        module: rows that are joined in Python carry their project."""
        return len(self.view.checkouts) > 1

    def at(self, var: str) -> str:
        """*var*'s file path as the analysis shows it and matches ``$path`` against: relative to
        the analysed directory. A node outside the read projects keeps its stored path, and a
        null path stays null."""
        if not self.dirs:
            return f"{var}.file_path"
        return f"(coalesce(pd[{var}.project_name], '') + {var}.file_path)"

    def project_of(self, var: str, column: str) -> str:
        """``, {var}.project_name AS {column}`` when ``several``; nothing otherwise."""
        return f", {var}.project_name AS {column}" if self.several else ""

    @property
    def _bind(self) -> str:
        return ", $code_dirs AS pd" if self.dirs else ""

    @property
    def pre(self) -> str:
        """Everything before the first MATCH: the prelude, then the anchor's UNWIND."""
        head = f"{_VIEW_PRELUDE}, " if not self.view.is_plain else "WITH "
        return f"{head}$code_projects AS cps{self._bind} UNWIND cps AS cp "

    @property
    def pre_any(self) -> str:
        """``pre`` without the UNWIND, for a read with a label disjunction on either end: it
        matches ``n.project_name IN cps``. Memgraph 3.15 plans ``UNWIND cps AS cp MATCH (n
        {project_name: cp}) WHERE (n:A OR n:B) AND <property filter>`` as a Union of label scans
        under a Distinct on ``n`` alone, which drops every project's rows after the first. On the
        far end of an UNWIND-anchored edge the same Union is one planner choice away, so no
        disjunction sits under an UNWIND at all."""
        head = f"{_VIEW_PRELUDE}, " if not self.view.is_plain else "WITH "
        return f"{head}$code_projects AS cps{self._bind} "

    @property
    def pre_uid(self) -> str:
        """The prelude alone, for a read anchored on a uid rather than on the projects."""
        return "" if self.view.is_plain else f"{_VIEW_PRELUDE} "

    @property
    def carry(self) -> str:
        """The bound names a ``WITH`` must pass on for the predicates after it."""
        names = ", cps" if self.view.is_plain else ", m, ps, v, h, cps"
        return f"{names}, pd" if self.dirs else names

    def node(self, *variables: str) -> str:
        """`` AND`` the node predicate for each of *variables*; nothing in a plain view."""
        if self.view.is_plain:
            return ""
        return "".join(f" AND {_node_ok(var)}" for var in variables)

    def edge(self, *variables: str) -> str:
        """`` AND`` the edge predicate for each of *variables*. Only an overlay view admits an
        ``OVL_`` type at all, so no other view needs it."""
        if not self.view.is_overlay:
            return ""
        return "".join(f" AND {_edge_ok(var)}" for var in variables)

    def params(self, params: dict[str, Any]) -> dict[str, Any]:
        scoped = {**params, "code_projects": list(self.view.code_projects) or [self.project], **_view_params(self.view)}
        if self.dirs:
            scoped["code_dirs"] = {p: f"{d}/" for p in self.view.code_projects if (d := self.view.code_dirs.get(p))}
        return scoped


def base_type_of(rvar: str, view: View) -> str:
    """``type(rvar)`` as its base type, in Cypher: an ``OVL_CALLS`` edge reads as CALLS to
    everyone given the answer, already where ORDER BY and LIMIT see it (ADR-0057). Only an
    overlay view reaches an ``OVL_`` edge, so any other reads ``type(rvar)`` as it is."""
    if not view.is_overlay:
        return f"type({rvar})"
    return f"CASE WHEN type({rvar}) STARTS WITH 'OVL_' THEN substring(type({rvar}), 4) ELSE type({rvar}) END"


def _drop_hidden(rows: list[dict[str, Any]], view: View) -> list[dict[str, Any]]:
    """A base view's filter, in Python: rows of the worktree projects the view hides go
    (plan C10). Nothing to drop in a plain view, so its rows come back as they are."""
    if not view.hidden:
        return rows
    return [r for r in rows if r.get("project_name") not in view.hidden]


def _base_twin_uids(view: View, uid: str) -> list[str]:
    """The base uids an overlay's own *uid* reads through to: ``W:note:x`` -> ``[B:note:x]``
    (``View.twin_uids`` the other way round). Matched on the stored pairing, longest own
    project first, never by parsing a project name out of the uid."""
    bases_of: dict[str, list[str]] = {}
    for base, owns in view.twins.items():
        for own in owns:
            bases_of.setdefault(own, []).append(base)
    for own in sorted(bases_of, key=len, reverse=True):
        if uid.startswith(f"{own}:"):
            return [base + uid[len(own) :] for base in bases_of[own]]
    return []


def _row_visible(record: dict[str, Any], view: View) -> bool:
    """``View.visible`` for a search row, after chunk resolution."""
    node = record.get("node") or record.get("n")
    if node is None or not hasattr(node, "get"):
        return False
    return view.visible(node.get("project_name", ""), node.get("file_path"), getattr(node, "labels", None) or ())


def _build_graph_search_query(
    label: str,
    project_clause: str,
    fetch_limit: int,
    view: View,
) -> str:
    """Build a UNION ALL Cypher query for the 3-stage graph search cascade.

    Collapses exact / suffix / contains matching into a single round-trip.

    ORDER BY and LIMIT bind per branch, not to the union -- verified on Memgraph 3.12.0,
    and the plan puts OrderBy *below* Limit in each branch, so each stage is a true top-N
    rather than a truncation that is then sorted. Stage 1 and stage 2 carry the same key
    because they truncate too: "__init__" has 286 exact-name matches on this repo alone.
    The view's node predicate sits inside each branch, ahead of its LIMIT, so rows the view
    hides never take a slot.
    """
    label_filter = f":{label}" if label else ""
    order = _GRAPH_SEARCH_ORDER
    prelude = "" if view.is_plain else f"{_VIEW_PRELUDE} "
    clause = project_clause if view.is_plain else f"{project_clause} AND {_node_ok('n')}"

    return (
        f"{prelude}MATCH (n{label_filter}) WHERE n.name = $query{clause} "
        f"RETURN n AS node, 3.0 AS score {order} LIMIT {fetch_limit} "
        f"UNION ALL "
        f"{prelude}MATCH (n{label_filter}) WHERE n.qualified_name ENDS WITH $suffix{clause} "
        f"RETURN n AS node, 2.0 AS score {order} LIMIT {fetch_limit} "
        f"UNION ALL "
        f"{prelude}MATCH (n{label_filter}) WHERE (n.qualified_name CONTAINS $query OR n.name CONTAINS $query)"
        f"{clause} RETURN n AS node, 1.0 AS score {order} LIMIT {fetch_limit}"
    )


def _without_embedding(props: dict[str, Any]) -> dict[str, Any]:
    """A node map as ``n {.*, embedding: null}`` returns it, minus that null key."""
    node = {k: v for k, v in props.items() if k != "embedding"}
    node["_labels"] = sorted(node.get("_labels") or [])
    return node


def _format_path_hops(path_nodes: list[Any], path_rels: list[Any]) -> list[dict[str, Any]]:
    """Render a Cypher path's nodes/relationships into per-hop dicts for ``trace_path_between``.

    Includes the CALLS ``confidence``/``strategy`` edge properties (ADR-0014)
    and the ``weight``/``from_test`` properties that amend it, when present on
    the traversed edge — ``weight`` explains why this path won an equal-hop-count
    tie-break, ``from_test`` shows the hop runs through a test caller. An overlay
    edge reports its base type, plus ``overlay: true`` (ADR-0057).
    """
    hops: list[dict[str, Any]] = []
    for i, rel in enumerate(path_rels):
        from_props = dict(path_nodes[i].items()) if hasattr(path_nodes[i], "items") else {}
        to_props = dict(path_nodes[i + 1].items()) if hasattr(path_nodes[i + 1], "items") else {}
        rel_props = dict(rel.items()) if hasattr(rel, "items") else {}
        rel_type = getattr(rel, "type", None)
        hop: dict[str, Any] = {
            "from": {"uid": from_props.get("uid"), "name": from_props.get("name")},
            "to": {"uid": to_props.get("uid"), "name": to_props.get("name")},
            "edge_type": base_type(rel_type) if rel_type is not None else None,
        }
        if rel_type is not None and rel_type != hop["edge_type"]:
            hop["overlay"] = True
        if "confidence" in rel_props:
            hop["confidence"] = rel_props["confidence"]
        if "strategy" in rel_props:
            hop["strategy"] = rel_props["strategy"]
        if "weight" in rel_props:
            hop["weight"] = rel_props["weight"]
        if "from_test" in rel_props:
            hop["from_test"] = rel_props["from_test"]
        # Where the call happens, not where the caller is defined (ATL-105). Reported on
        # the hop rather than the node because it is a property of the EDGE — the same
        # caller reaches different callees from different lines.
        if rel_props.get("line") is not None:
            hop["at_line"] = rel_props["line"]
            if rel_props.get("site_count", 1) > 1:
                hop["site_count"] = rel_props["site_count"]
        hops.append(hop)
    return hops


class QueryTimeoutError(Exception):
    """Raised when a read query exceeds the configured timeout."""

    def __init__(self, timeout_s: float, query_prefix: str = "") -> None:
        self.timeout_s = timeout_s
        self.query_prefix = query_prefix
        super().__init__(f"Query timed out after {timeout_s}s: {query_prefix}")


class VectorDimensionError(ValueError):
    """Raised instead of sending a query vector whose size is not the index's.

    Not a courtesy check: Memgraph 3.15 does not validate the size, and its distance
    code reads a short vector past its end. That segfaults the whole server, and a
    container restart policy turns one bad caller into a crash loop.
    """

    def __init__(self, got: int, index: str, expected: int) -> None:
        self.got = got
        self.expected = expected
        super().__init__(
            f"Query vector has {got} dimensions but {index} holds {expected}-dimension vectors. "
            "The embedding model or [embeddings] dimension this process runs with differs from the graph's."
        )


class EmbeddingsPresentError(RuntimeError):
    """Raised when a schema migration would drop vector indices a graph still needs.

    ``_migrate_indices`` drops every vector index unconditionally and recreates them
    only when this process has embeddings enabled. So a single command run with
    ``embeddings.enabled = false`` -- including the *automatic* disable in
    ``cli.py`` when the embedding endpoint is merely unreachable -- silently takes
    semantic search down on a graph holding tens of thousands of vectors, and nothing
    puts it back: ``_reconcile_search_indices`` expects no vector indices when
    embeddings are off, so every later startup agrees the graph is fine.

    The vectors themselves survive; only the indices go. Re-running with embeddings
    enabled rebuilds them from the stored vectors, which is why this is a refusal
    rather than a warning: the recovery is cheap, and the failure is invisible.
    """

    def __init__(self, embedded: int) -> None:
        self.embedded = embedded
        super().__init__(
            f"Refusing to migrate the schema: this process has embeddings disabled, but the graph "
            f"holds {embedded:,} embedded node(s). Migrating would drop every vector index and not "
            f"recreate it, disabling semantic search with no error anywhere. "
            f"Re-run with embeddings enabled (check that the embedding endpoint is reachable -- an "
            f"unreachable one disables them automatically), or pass --force-drop-embeddings to "
            f"proceed anyway."
        )


class EmbedChunkWrite(NamedTuple):
    """One overflow vector, ready to write. See :meth:`GraphClient.write_embed_chunks`."""

    uid: str
    parent_uid: str
    project_name: str
    chunk_index: int
    vector: list[float]
    embed_hash: str

    snippet: str = ""
    """A bounded prefix of the chunk's text, so a hit can say what it matched.

    Stored because nothing else holds it: a chunk keeps a vector and a hash, never the
    text they were made from. Without it a search that matched chunk 7 of a long node
    returns the node and the agent must fetch and scan it to find out why -- paying for
    information the index had and discarded.
    """

    line_start: int | None = None
    """First line of the file this chunk covers, when that is derivable."""

    line_end: int | None = None
    """Last line, likewise. Both are None when the chunk falls in a node's header or
    docstring rather than its source, because only the source has a known offset from
    the entity's own ``line_start``. Null is the honest answer there; a guessed line
    sends an agent to the wrong place, which is worse than sending it to the node."""


class EntityHashData(NamedTuple):
    """Stored entity data used for delta comparison during upsert."""

    content_hash: str
    line_start: int
    line_end: int
    signature: str | None
    docstring: str | None
    label: str


@dataclass(frozen=True)
class UpsertResult:
    """Result of a delta-aware upsert for a single file."""

    added: list[str] = field(default_factory=list)  # qualified_names of new entities
    modified: list[str] = field(default_factory=list)  # qualified_names with changed content_hash
    deleted: list[str] = field(default_factory=list)  # qualified_names removed from file
    unchanged: list[str] = field(default_factory=list)  # qualified_names with matching content_hash
    modified_significance: dict[str, str] = field(default_factory=dict)  # qualified_name → Significance value
    # Unchanged content at a new position: no delta, but a reader of the file sees it move (plan PR9 C32).
    shifted: list[str] = field(default_factory=list)


@dataclass
class _FileClassification:
    """Delta classification for a single file's entities."""

    added: list[ParsedEntity]
    modified: list[ParsedEntity]
    deleted_by_label: dict[str, list[str]]  # label → [uids]
    shifted: list[ParsedEntity]
    result: UpsertResult


def _classify_file(
    old_data: dict[str, EntityHashData],
    entities: list[ParsedEntity],
    strip_uid: Callable[[str], str],
) -> _FileClassification:
    """Pure-Python classification of entities for a single file.

    Compares new entities against *old_data* and classifies each as
    added/modified/deleted/unchanged.  Shared by both single-file and
    batched upsert paths.
    """
    new_hashes = {e.qualified_name: e.content_hash for e in entities}
    new_entity_map = {e.qualified_name: e for e in entities}

    old_uids = set(old_data)
    new_uids = set(new_hashes)

    added_uids = new_uids - old_uids
    deleted_uids = old_uids - new_uids
    common_uids = old_uids & new_uids
    modified_uids = {uid for uid in common_uids if old_data[uid].content_hash != new_hashes[uid]}
    unchanged_uids = common_uids - modified_uids

    # Deleted entities grouped by label for index-backed deletion
    deleted_by_label: dict[str, list[str]] = defaultdict(list)
    for uid in deleted_uids:
        deleted_by_label[old_data[uid].label].append(uid)

    # Significance per modified entity
    mod_significance: dict[str, str] = {}
    for uid in modified_uids:
        old = old_data[uid]
        new_entity = new_entity_map[uid]
        qn = strip_uid(uid)
        if (new_entity.signature or "") != (old.signature or ""):
            mod_significance[qn] = "HIGH"
        elif (new_entity.docstring or "") != (old.docstring or ""):
            mod_significance[qn] = "MODERATE"
        else:
            # The body: the node is rewritten all the same, but whether its vector is
            # bought again depends on how much of it moved (`body_change_threshold`).
            mod_significance[qn] = "TRIVIAL"

    # Position shifts for unchanged entities
    shifted: list[ParsedEntity] = []
    for uid in unchanged_uids:
        entity = new_entity_map[uid]
        if (entity.line_start, entity.line_end) != (old_data[uid].line_start, old_data[uid].line_end):
            shifted.append(entity)

    return _FileClassification(
        added=[new_entity_map[uid] for uid in added_uids],
        modified=[new_entity_map[uid] for uid in modified_uids],
        deleted_by_label=dict(deleted_by_label),
        shifted=shifted,
        result=UpsertResult(
            added=[strip_uid(uid) for uid in added_uids],
            modified=[strip_uid(uid) for uid in modified_uids],
            deleted=[strip_uid(uid) for uid in deleted_uids],
            unchanged=[strip_uid(uid) for uid in unchanged_uids],
            modified_significance=mod_significance,
            shifted=[strip_uid(e.qualified_name) for e in shifted],
        ),
    )


@dataclass
class _BatchClassification:
    """Cross-file classification of entities for batched upsert."""

    all_added: list[ParsedEntity]
    all_modified: list[ParsedEntity]
    all_deleted_by_label: dict[str, list[str]]  # label → [uids]
    all_shifted: list[ParsedEntity]
    per_file_results: dict[str, UpsertResult]  # file_path → UpsertResult
    new_file_paths: set[str]  # files with no prior data (skip rel delete)


def _rel_write_skips(
    classification: _BatchClassification,
    file_rels: dict[str, list[ParsedRelationship]],
    rels_unchanged: Collection[str],
) -> set[str]:
    """Files whose relationship rewrite is provably a no-op, so TX2 can leave them alone.

    *rels_unchanged* is the caller's half of the answer -- the stored ``rels_hash``
    equals the fingerprint of the set being passed in (``consumers._rels_hash``). This
    adds the half only the classification knows, and both halves are required:

    - **Nothing was added, modified or deleted for the file.** TX1 creates added entities
      as fresh nodes with no edges and DETACH DELETEs removed ones, so an identical rel
      set still has to be written when either happened.
    - **No target of the file's edges was deleted anywhere in this batch.** TX1 deletes
      before it creates, so a definition that moved between two files in the same batch is
      destroyed and re-created under the same uid; the edges into it died with the old
      node and only a rewrite puts them back. Today's unconditional rewrite covers that by
      accident, so the skip has to cover it on purpose.

    A file with no prior data is never a candidate -- its edges have never been written.
    """
    candidates = {fp for fp in rels_unchanged if fp in file_rels and fp not in classification.new_file_paths}
    if not candidates:
        return set()
    deleted_uids = {uid for uids in classification.all_deleted_by_label.values() for uid in uids}
    skips: set[str] = set()
    for fp in candidates:
        result = classification.per_file_results.get(fp)
        if result is None or result.added or result.modified or result.deleted:
            continue
        if deleted_uids and any(r.to_name in deleted_uids for r in file_rels[fp]):
            continue
        skips.add(fp)
    return skips


def _node_project_name(record: dict[str, Any]) -> str:
    """Extract project_name from a record containing a neo4j Node."""
    node = record.get("node") or record.get("n")
    if node is None:
        return ""
    if hasattr(node, "get"):
        return node.get("project_name", "")
    return ""


def _project_data_rows(rows: list[dict[str, Any]], project_name: str) -> list[dict[str, Any]]:
    """Finish a ``count_project_data`` answer: *project_name* always gets a row, sorted.

    Shared by both backends so the preflight cannot read differently depending on which
    one answered. A project with nothing in it still gets a zeroed row -- "0 nodes" is
    something a human can act on, where an empty list reads as "the count failed", and
    ADR-0042 makes those two outcomes mean opposite things.
    """
    if not any(row["name"] == project_name for row in rows):
        rows = [*rows, {"name": project_name, "nodes": 0, "relationships": 0, "embedded_nodes": 0, "embed_chunks": 0}]
    return sorted(rows, key=lambda row: row["name"])


def _record_uid(record: dict[str, Any]) -> str | None:
    """Extract uid from a record containing a neo4j Node."""
    node = record.get("node") or record.get("n")
    if node is None or not hasattr(node, "get"):
        return None
    return node.get("uid")


def _is_embed_chunk(record: dict[str, Any]) -> bool:
    """True when this vector-search row is an overflow chunk, not a node proper."""
    node = record.get("node") or record.get("n")
    labels = getattr(node, "labels", None)
    return bool(labels) and NodeLabel.EMBED_CHUNK.value in labels


def _node_has_label(record: dict[str, Any], label: str) -> bool:
    """Whether the record's node carries *label*, case-insensitively.

    The comparison is loose because the label reaching ``vector_search`` came from a
    caller's argument, not from ``NodeLabel``.
    """
    node = record.get("node") or record.get("n")
    labels = getattr(node, "labels", None) or ()
    wanted = label.casefold()
    return any(str(name).casefold() == wanted for name in labels)


def _chunk_facts(record: dict[str, Any]) -> dict[str, Any]:
    """What the matching chunk knew, for a result that now names its parent."""
    node = record.get("node") or record.get("n")
    get = node.get if hasattr(node, "get") else (lambda _k, _d=None: None)
    return {
        "chunk_index": get("chunk_index"),
        "snippet": get("snippet") or "",
        "line_start": get("line_start"),
        "line_end": get("line_end"),
    }


def _chunk_parent_uid(record: dict[str, Any]) -> str | None:
    node = record.get("node") or record.get("n")
    if node is None or not hasattr(node, "get"):
        return None
    return node.get("parent_uid")


def _best_similarity_per_uid(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse rows onto one per uid, keeping the highest similarity.

    A long node is present in the index several times -- once on the node and once per
    overflow chunk -- and the question a search asks is whether *any* part of it
    matches, so the best-scoring part is the node's score. Summing or averaging would
    make a long node's rank depend on how the splitter happened to cut it.
    """
    best: dict[str, dict[str, Any]] = {}
    unkeyed: list[dict[str, Any]] = []
    for record in records:
        uid = _record_uid(record)
        if uid is None:
            unkeyed.append(record)
            continue
        current = best.get(uid)
        if current is None or record.get("similarity", 0) > current.get("similarity", 0):
            best[uid] = record
    return [*best.values(), *unkeyed]


_BM25_RRF_K = 60
_BM25_UNSAFE_CHARS = frozenset('(){}[]^":')


def _sanitize_bm25_query(query: str) -> str:
    """Neutralize Tantivy query-syntax characters that make
    ``text_search.search_all`` raise on syntax-invalid input.

    Parens, brackets, braces, caret, colon, and quote are common in
    code-shaped queries (``embed_batch(texts)``, ``dict[str, Any]``,
    ``std::vector``) but are reserved Tantivy query syntax; an unbalanced
    or nested occurrence raises inside Memgraph. Replaced with spaces
    (not stripped) to keep word boundaries sane.

    ``/`` is escaped rather than replaced: since Memgraph 3.15 a term wrapped in
    slashes (``/users/``) is a regex and is rejected (#5526). An escaped slash is
    a literal one, so a URL path or file path matches exactly what it did on 3.12.
    """
    return "".join(" " if ch in _BM25_UNSAFE_CHARS else ch for ch in query).replace("/", r"\/")


def _fuse_bm25_results(
    results_per_index: list[list[dict[str, Any]]],
    k: int = _BM25_RRF_K,
) -> list[dict[str, Any]]:
    """Fuse per-index BM25 result lists via reciprocal rank fusion.

    Raw BM25 scores from ``text_search.search_all`` are not comparable
    across different label indices — each label has its own separate
    Tantivy index with its own corpus statistics (document frequency,
    average document length). Each index's own ranking (by its own score)
    is valid, so fusing by rank position avoids the cross-corpus bias of
    comparing raw scores directly. Returns records sorted by fused score
    descending, with ``score`` replaced by the fused value.
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    rec_by_uid: dict[str, dict[str, Any]] = {}
    for batch in results_per_index:
        for rank, rec in enumerate(batch):
            uid = _record_uid(rec)
            if uid is None:
                continue
            rrf_scores[uid] += 1.0 / (k + rank + 1)
            rec_by_uid.setdefault(uid, rec)
    fused = [{**rec_by_uid[uid], "score": score} for uid, score in rrf_scores.items()]
    fused.sort(key=lambda r: r["score"], reverse=True)
    return fused


@dataclass(frozen=True)
class _AnchorLookup:
    """Pre-built, cross-project lookup tables for anchor (path-form) resolution.

    Anchors may target code in any project (uid/project-prefixed/absolute
    path forms), so — unlike CALLS/IMPORTS resolution — this lookup spans
    the whole graph rather than one project's own entities.
    """

    # project → file_path → [(uid, content_hash)]
    file_by_path: dict[str, dict[str, list[tuple[str, str]]]]
    # project → file_path → name → [(uid, content_hash)]
    symbols_by_path: dict[str, dict[str, dict[str, list[tuple[str, str]]]]]
    project_roots: dict[str, str]  # project → root_path (posix, resolved, no trailing slash)
    # The overlays this writer resolves for (ADR-0057, plan PR8b): overlay -> (base, shadow
    # set). An overlay's two path tables above already hold its base's unshadowed files.
    overlays: dict[str, tuple[str, frozenset[str]]] = field(default_factory=dict)
    # note uid -> its overlay project, for every Note of an overlay in ``overlays``.
    overlay_notes: dict[str, str] = field(default_factory=dict)


def _resolve_anchor_path(project: str, path: str, lookup: _AnchorLookup) -> tuple[str, str] | None:
    """Resolve a path anchor to ``(file_uid, file_content_hash)`` within *project*.

    Exact ``file_path`` match first; falls back to a unique-suffix match
    (mirrors the suffix convention ``resolve_doc_links`` uses for file
    refs). An ambiguous exact or suffix match resolves to nothing rather
    than guessing.
    """
    files = lookup.file_by_path.get(project)
    if not files:
        return None
    exact = files.get(path)
    if exact is not None:
        return exact[0] if len(exact) == 1 else None
    suffix = "/" + path
    candidates = [v for fp, vs in files.items() if fp.endswith(suffix) for v in vs]
    return candidates[0] if len(candidates) == 1 else None


def _resolve_anchor_symbol(project: str, file_path: str, symbol: str, lookup: _AnchorLookup) -> tuple[str, str] | None:
    """Resolve a ``#Symbol`` refinement to ``(uid, content_hash)``; ``None`` if missing/ambiguous."""
    candidates = lookup.symbols_by_path.get(project, {}).get(file_path, {}).get(symbol, [])
    return candidates[0] if len(candidates) == 1 else None


def _resolve_absolute_anchor(target: str, lookup: _AnchorLookup) -> tuple[str, str] | None:
    """Resolve an absolute-path anchor to ``(project, relative_path)`` via longest-prefix match."""
    best_project: str | None = None
    best_len = -1
    for project, root in lookup.project_roots.items():
        prefix = root.rstrip("/") + "/"
        if target.startswith(prefix) and len(prefix) > best_len:
            best_project, best_len = project, len(prefix)
    if best_project is None:
        return None
    return best_project, target[best_len:]


def _resolve_one_path_anchor(rel: ParsedRelationship, lookup: _AnchorLookup) -> tuple[str, str] | None:
    """Resolve a single path/project_path/absolute_path anchor to ``(uid, content_hash)``.

    Uid-form anchors are handled separately (a direct batched graph read) —
    this covers only the three path-shaped forms.
    """
    form = rel.properties.get("anchor_form", "")
    target: tuple[str, str] | None = None
    project_for_symbol = ""

    if form == "path":
        project_for_symbol = rel.from_qualified_name.split(":", 1)[0]
        target = _resolve_anchor_path(project_for_symbol, rel.to_name, lookup)
    elif form == "project_path":
        project_for_symbol = rel.properties.get("anchor_project", "")
        target = _resolve_anchor_path(project_for_symbol, rel.to_name, lookup)
    elif form == "absolute_path":
        resolved_loc = _resolve_absolute_anchor(rel.to_name, lookup)
        if resolved_loc is not None:
            project_for_symbol, rel_path = resolved_loc
            target = _resolve_anchor_path(project_for_symbol, rel_path, lookup)

    if target is None:
        return None

    symbol = rel.properties.get("anchor_symbol")
    if symbol:
        # Ambiguous/missing symbol falls back to the file-level anchor
        # rather than failing outright (decision Q9).
        sym_target = _resolve_anchor_symbol(project_for_symbol, rel.to_name, symbol, lookup)
        if sym_target is not None:
            return sym_target
    return target


# ---------------------------------------------------------------------------
# Citation resolution (ADR/RFC references captured by extract_rationale)
#
# CANONICAL FORM
# --------------
# ``extract_rationale`` stores what the author wrote, verbatim-ish, in the
# entity's ``citations`` list ("ADR-14", "ADR-0014", "RFC-793"). That string is
# the *evidence* and is never rewritten — normalising at capture time would
# throw away the only record of what the comment actually said, and any
# padding rule that unifies "ADR 14" with "ADR-0014" would also turn "RFC 793"
# into the nonexistent "RFC-0793".
#
# So the canonical form lives here, at resolution time, and is not a string at
# all: a citation's identity is the pair ``(scheme, number)`` — scheme
# case-folded, number compared as an *integer*. Leading zeros stop mattering
# without anything being padded or stripped destructively:
#
#     "ADR-14" "ADR 0014" "adr#014"  -> ("ADR", 14)
#     "RFC 793" "rfc-793"            -> ("RFC", 793)
#
# Document nodes are keyed into the same space (``_document_citation_keys``),
# so an ADR whose filename is ``0014-calls-edge-confidence.md`` answers to
# ``("ADR", 14)`` and both spellings above find it. Edges record the canonical
# pair rendered back as ``"<SCHEME>-<number>"`` (unpadded, e.g. ``"ADR-14"``)
# in their ``citation`` property, so the edge is self-describing and identical
# regardless of which spelling produced it.
#
# DIRECTION
# ---------
# The emitted edge runs ``(document) -[:DOCUMENTS {link_type:'citation'}]->
# (citing entity)`` — document to code, the same way every other DOCUMENTS
# edge runs. The evidence was found on the code side ("see ADR-14"), but the
# fact it establishes is the ordinary one: that ADR documents this function.
# Writing it the other way round would make DOCUMENTS the only relationship in
# the schema whose direction depends on which parser noticed it, and every
# reader (get_linked_docs, get_module_summary, the module-summary renderer,
# the zombie-preservation carve-out — in two backends) would have to special-
# case the exception forever. Provenance is not lost: ``link_type='citation'``
# says the edge came from a reference in the code, and ``citation`` records the
# identifier as canonicalised. See ``resolve_citations`` for the ownership
# consequence — the edge is owned by the CITING file's parse, not by the
# document's, so it is carved out of the document's relationship-delete phase.
# ---------------------------------------------------------------------------

# A whole captured citation string. The separator class matches the one
# ``parsing.ast._citation_pattern`` accepts, so any string that extractor can
# emit round-trips, plus the raw forms a human might hand-write. The scheme is
# letters-only so the separator can be absent ("ADR0014") without the scheme
# greedily swallowing the leading digits.
_CITATION_KEY_RE = re.compile(r"^(?P<scheme>[A-Za-z]{2,16})[ \t\-_#]?(?P<number>\d{1,6})$")

# Same shape but anchored only at the start, for document *titles*
# ("# ADR-0014: CALLS Edge Confidence").
_DOC_TITLE_RE = re.compile(r"^(?P<scheme>[A-Za-z]{2,16})[ \t\-_#]?(?P<number>\d{1,6})\b")

# The near-universal numbered-document filename convention: ``0014-slug.md``.
# Deliberately not tied to any parent directory — see ``_directory_scheme``.
_DOC_FILENAME_RE = re.compile(r"^(?P<number>\d{1,6})[-_]")

# Candidate strength, lowest wins. A whole numbered file beats the heading
# inside it, so "cite ADR-0014" links the document, not its H1 section.
_CITATION_RANK_FILENAME = 0
_CITATION_RANK_FILE_TITLE = 1
_CITATION_RANK_DOC_HEADING = 2

# Confidence stamped on the edge, per winning rank. Only the filename form is
# structural evidence — a file *named* ``0014-*.md`` inside an ``adr/``
# directory is that ADR, there is nothing to infer. The two title forms are
# inference from prose ("ADR 22 rollout notes" is a note *about* ADR-22 as
# plausibly as it is ADR-22), and the edge says so rather than claiming 1.0.
_CITATION_RANK_CONFIDENCE: dict[int, float] = {
    _CITATION_RANK_FILENAME: 1.0,
    _CITATION_RANK_FILE_TITLE: 0.9,
    _CITATION_RANK_DOC_HEADING: 0.8,
}

# Only a document's own top-level heading is treated as naming that document.
# A deeper heading that starts with an identifier ("## ADR-0014 rationale",
# "### ADR-0014 was rejected") is a passage *discussing* the record, and
# matching it produced the resolver's worst failure mode: when the real ADR
# lived outside a scheme-named directory, the only candidate left was some
# unrelated document that merely mentions the number, linked at confidence
# 1.0. A confidently wrong edge is worse than no edge, so those citations are
# now recorded as unresolved instead. The cost is the "one file, many records"
# layout (a changelog of ``## ADR-NNNN`` sections), which stops resolving —
# that layout is served by giving each record its own file, and an unresolved
# citation is still reported on the citing node.
_CITATION_DOC_HEADING_LEVEL = 1

_FILE_LEVEL_DOC_LABELS: frozenset[str] = frozenset({NodeLabel.DOC_FILE.value, NodeLabel.NOTE.value})


def _citation_key(citation: str) -> tuple[str, int] | None:
    """Canonical match key for one captured citation string, or ``None`` if unparseable.

    ``"ADR-0014"`` and ``"ADR 14"`` both yield ``("ADR", 14)``; ``"RFC 793"``
    yields ``("RFC", 793)`` and is never zero-padded. See the module-section
    comment above for why normalisation happens here rather than at capture.
    """
    match = _CITATION_KEY_RE.match(citation.strip())
    if match is None:
        return None
    return match.group("scheme").upper(), int(match.group("number"))


def _render_citation_key(key: tuple[str, int]) -> str:
    """Canonical key rendered back to a string for the edge's ``citation`` property."""
    return f"{key[0]}-{key[1]}"


def _directory_scheme(directory: str) -> str:
    """Scheme a document *directory* name implies — ``adr``/``ADRs`` → ``ADR``.

    This is how ``wiki/adr/0014-foo.md`` gets an ``ADR`` scheme without the
    ADR directory being hardcoded anywhere: whatever the containing folder is
    called *is* the scheme, singularised and upper-cased. A repo using
    ``docs/adr``, ``doc/adrs`` or ``notes/rfc`` works identically, and a
    directory that is not a plausible scheme token (``notes``, ``2026-07``)
    simply yields a key nothing cites.
    """
    token = directory.strip().upper()
    if token.endswith("S") and len(token) > 1:
        token = token[:-1]
    return token if token.isalpha() and 2 <= len(token) <= 16 else ""


def _document_citation_keys(
    label: str, name: str, file_path: str, header_level: int | None = None
) -> list[tuple[tuple[str, int], int]]:
    """Citation keys a document node answers to, each paired with a match rank.

    Three forms, none requiring a configured ADR path, in descending strength:

    * **filename shape** — a file-level node (DocFile/Note) named
      ``NNNN-slug.md`` inside a scheme-named directory (``adr/``, ``rfcs/``).
      Strongest: it identifies a whole document structurally.
    * **file title shape** — a file-level node whose own name *starts* with a
      scheme+number (``ADR-0014: CALLS Edge Confidence``, ``ADR-0014-foo.md``).
      Catches repos whose decision records live in a differently-named folder.
    * **document heading shape** — a DocSection that is its file's top-level
      heading, i.e. the document's title by another route.

    *header_level* is the DocSection's heading depth; a section only qualifies
    at depth ``_CITATION_DOC_HEADING_LEVEL``. Deeper headings, and sections
    passed with no level at all, are treated as mentions and produce no key —
    see ``_CITATION_DOC_HEADING_LEVEL`` for why that is worth the miss.
    """
    keys: list[tuple[tuple[str, int], int]] = []
    is_file_level = label in _FILE_LEVEL_DOC_LABELS

    if is_file_level and file_path:
        posix = PurePosixPath(file_path.replace("\\", "/"))
        filename_match = _DOC_FILENAME_RE.match(posix.stem)
        scheme = _directory_scheme(posix.parent.name)
        if filename_match is not None and scheme:
            keys.append(((scheme, int(filename_match.group("number"))), _CITATION_RANK_FILENAME))

    titles_document = is_file_level or header_level == _CITATION_DOC_HEADING_LEVEL
    title_match = _DOC_TITLE_RE.match(name.strip()) if titles_document else None
    if title_match is not None:
        rank = _CITATION_RANK_FILE_TITLE if is_file_level else _CITATION_RANK_DOC_HEADING
        keys.append(((title_match.group("scheme").upper(), int(title_match.group("number"))), rank))

    return keys


@dataclass(frozen=True)
class _CitationLookup:
    """Per-project index from canonical citation key to candidate document uids.

    ``by_key[("ADR", 14)]`` is a list of ``(rank, uid)`` candidates — see
    ``_document_citation_keys`` for what the ranks mean.

    ``uid_label`` keeps the label the lookup scan already read, so the DOCUMENTS
    write can match the document side on a label-property index instead of
    scanning every node once per row.
    """

    by_key: dict[tuple[str, int], list[tuple[int, str]]]
    uid_label: dict[str, str] = field(default_factory=dict)
    # An overlay's lookup (ADR-0057, plan PR8b): the document uids taken from its base. A
    # citation of one is written OVL_DOCUMENTS {view}. Empty for a full project.
    base_uids: frozenset[str] = frozenset()


def _pick_citation_target(key: tuple[str, int], lookup: _CitationLookup) -> tuple[str, float] | None:
    """Best ``(document uid, edge confidence)`` for *key*, or ``None`` when missing or ambiguous.

    The strongest available rank wins outright — a DocFile and the H1
    DocSection inside it both answer to ``("ADR", 14)``, and that is not
    ambiguity, it is one document described twice. A genuine tie *within* the
    winning rank (two ``0014-*.md`` files in two ``adr/`` directories) resolves
    to nothing rather than guessing, matching the never-multi-link discipline
    ``resolve_anchors``/``resolve_doc_links`` already use.

    The winning rank also fixes the confidence written onto the edge
    (``_CITATION_RANK_CONFIDENCE``): a weaker form of evidence still links,
    but it does not get to claim certainty.
    """
    candidates = lookup.by_key.get(key)
    if not candidates:
        return None
    best_rank = min(rank for rank, _ in candidates)
    winners = {uid for rank, uid in candidates if rank == best_rank}
    if len(winners) != 1:
        return None
    return next(iter(winners)), _CITATION_RANK_CONFIDENCE[best_rank]


@dataclass(frozen=True)
class _CallLookup:
    """Pre-built lookup tables for CALLS resolution."""

    name_to_callables: dict[str, list[tuple[str, str, str]]]  # name → [(uid, file_path, vis)]
    import_map: dict[str, dict[str, str]]  # module_uid → {imported_name: target_uid}
    caller_to_parent: dict[str, str]  # callable_uid → parent TypeDef uid
    parent_children: dict[str, list[str]]  # parent_uid → [child_uids]
    uid_to_info: dict[str, tuple[str, str]]  # uid → (name, file_path)
    # Callables whose body is literally `...` or which are @abstractmethod. Per-method,
    # not per-class: an ABC's concrete methods are real code and must stay resolvable.
    stub_callables: frozenset[str] = frozenset()
    # Every TypeDef name in the project, so a receiver whose declared type is NOT one of
    # them can be recognised as leaving the project entirely.
    typedef_names: frozenset[str] = frozenset()
    # An overlay's lookup (ADR-0057, plan PR8a): the uids its rows took from the base. An edge
    # into one is written as OVL_<T> {view}. Empty for a full project.
    base_uids: frozenset[str] = frozenset()
    # The base uids among them in a file this run is about to parse into the overlay (plan PR9,
    # C28 ii): a rel whose winner is one is deferred, not linked to a copy about to be hidden.
    pending_uids: frozenset[str] = frozenset()


def _typedef_init_uid(typedef_uid: str, lk: _CallLookup) -> str | None:
    """Return the uid of *typedef_uid*'s ``__init__`` Callable child, if any."""
    for child_uid in lk.parent_children.get(typedef_uid, []):
        child_info = lk.uid_to_info.get(child_uid)
        if child_info and child_info[0] == "__init__":
            return child_uid
    return None


# Receiver expressions that denote the enclosing instance, where an attribute call is
# still lexically grounded: `self.helper()` is exactly as resolvable as `helper()`.
# Anything else — `client.scan()`, `self._valkey.scan()` — names a member of a type the
# indexer may never have seen.
_SELF_RECEIVERS = frozenset({"self", "cls", "this"})

# Receivers a name is looked up THROUGH lexically rather than on some object whose type
# the indexer may never have seen. `super()` belongs here and `self` does not cover it:
# it names the caller's own base, so it is a lexical reference in exactly the sense that
# matters. Excluding it sent all 8 `super().__init__()` sites to a 47-way project-wide
# fanout — 376 edges asserting nothing, and the largest single source of noise the
# receiver gate would otherwise have introduced.
_GROUNDED_RECEIVERS = _SELF_RECEIVERS | {"super()"}

# Strategies whose match is a name coincidence rather than a lexical resolution. Kept as
# edges (ADR-0014 materializes rather than discards) but never marked resolved.
_UNVERIFIED_STRATEGIES = frozenset({"unverified_receiver", "unverified_wide"})

# Strategies whose answer the caller's own file already settles: a sibling method or a
# same-file definition is upserted in the same batch as the caller, so no later batch can
# change it. Every other strategy reads the project-wide candidate list and is therefore
# only as good as the graph at that instant. `unverified_receiver` is the sharp edge:
# it fires when exactly ONE candidate name exists, so a callee whose class has not been
# indexed yet leaves a confident edge pointing at the wrong implementation, which nothing
# later revisits. Resolution against a partial graph is stale in the same way an
# unresolved call is, and the consumer replays both — see ASTConsumer._retry_rels.
_FILE_LOCAL_STRATEGIES = frozenset({"sibling", "same_file"})


@dataclass(frozen=True)
class ReplayableRels:
    """What a resolver could not settle for good, split by what replaying it costs.

    ``unresolved`` matched nothing. It may match once a later batch upserts the
    target, and a replay that still fails writes nothing at all — cheap enough to
    redo on every flush, which is also what lets a running daemon link an existing
    caller to a function added afterwards.

    ``stale_candidates`` *did* resolve, but through the project-wide candidate
    list, so the answer is only as good as the graph at that instant. Replaying
    one rewrites every edge it owns, so the whole class is worth redoing exactly
    once — at the end of a run, when the candidate list is finally complete.
    """

    unresolved: list[ParsedRelationship] = field(default_factory=list)
    stale_candidates: list[ParsedRelationship] = field(default_factory=list)


def _is_abstract_stub(uid: str, lk: _CallLookup) -> bool:
    """Whether *uid*'s body can never be what runs — a `...` body or @abstractmethod.

    Asked of the method, not its class. Asking the class conflated Protocol (all stubs)
    with ABC (one abstractmethod among many real ones) and deleted true callees.
    """
    return uid in lk.stub_callables


def _resolve_one_call(  # noqa: PLR0911, PLR0912
    project_name: str,
    rel: ParsedRelationship,
    lk: _CallLookup,
    name_to_typedefs: dict[str, list[tuple[str, str]]] | None = None,
    test_callables: frozenset[str] = frozenset(),
) -> tuple[list[str], str] | None:
    """Resolve a single CALLS relationship to one or more candidate target uids.

    Returns ``(candidate_uids, strategy)``, or ``None`` if nothing matched at all.
    A single-element ``candidate_uids`` is an unambiguous match (the caller tags
    the edge ``confidence: "resolved"``); more than one element means the bare
    name matched multiple candidates that could not be disambiguated (the caller
    tags every resulting edge ``confidence: "ambiguous"`` instead of discarding
    them, per ADR-0014).

    *test_callables* holds the uids of Callables defined in test code (see
    ``_test_callable_uids``); it gates the candidate-hygiene filter on the
    name-matching strategies.  Defaulting to empty disables that filter, which
    is why both production call sites pass it explicitly.
    """
    caller_uid = rel.from_qualified_name
    bare_name = rel.to_name

    # Before any strategy: a known receiver type that names no class in this project means
    # the callee is not in this project either — `seen.add(x)` on a `set` is not a call to
    # any project method named `add`. This has to precede the name-matching strategies,
    # because a same-file match on `add` is exactly the false positive. The collisions it
    # removes produced 78 edges each onto two unrelated project classes, and inflated one
    # blast_radius answer from 5 entities to 26.
    receiver_type = str(rel.properties.get("receiver_type") or "")
    if receiver_type and lk.typedef_names and receiver_type not in lk.typedef_names:
        return None

    # Strategies 2 and 3 are LEXICAL lookups, and only a grounded receiver is looked up
    # lexically. `bus.acquire_indexer_lease()` is not: co-location in one file is a
    # coincidence, not evidence of identity — the very reasoning ADR-0022 used to damp
    # project-wide matches. Ungated, Strategy 3 awarded that call to the same-file
    # `EventBus` twin at confidence "resolved" and full weight, so `SqliteEventBus`'s
    # method read dead while the wrong twin absorbed its only caller.
    receiver = str(rel.properties.get("receiver") or "")
    grounded_receiver = not receiver or receiver in _GROUNDED_RECEIVERS

    # Derive caller's module uid — find the longest module prefix in import_map.
    # A caller absent from uid_to_info is not a Callable, so it IS the module (a call at
    # module scope): start one segment higher and let its own uid match. Stripping a
    # segment first, as a Callable caller must, walked `pkg.mod` up to the PACKAGE and
    # silently read another module's imports — which is the one thing standing between a
    # module-scope `Field(...)` and a wrong edge onto a same-named project function.
    caller_qn = caller_uid.split(":", 1)[1] if ":" in caller_uid else caller_uid
    parts = caller_qn.split(".")
    module_uid: str | None = None
    for i in range(len(parts) if caller_uid not in lk.uid_to_info else len(parts) - 1, 0, -1):
        candidate = f"{project_name}:{'.'.join(parts[:i])}"
        if candidate in lk.import_map:
            module_uid = candidate
            break

    # Strategy 1: Import match. import_map is shared with USES_TYPE resolution
    # (client.py:resolve_type_refs), so its targets aren't Callable-scoped — an
    # imported class resolves here to the TypeDef's own uid, which the CALLS
    # edge-creation Cypher (:Callable-scoped) would silently drop. Redirect a
    # non-Callable import target to its __init__ (constructor call) before
    # falling through to the remaining strategies.
    if module_uid and bare_name in lk.import_map.get(module_uid, {}):
        target_uid = lk.import_map[module_uid][bare_name]
        if target_uid in lk.uid_to_info:
            return ([target_uid], "import")
        init_uid = _typedef_init_uid(target_uid, lk)
        if init_uid is not None:
            return ([init_uid], "import")

    # Strategy 2: Same-class sibling
    if grounded_receiver and caller_uid in lk.caller_to_parent:
        parent_uid = lk.caller_to_parent[caller_uid]
        for sibling_uid in lk.parent_children.get(parent_uid, []):
            if sibling_uid == caller_uid:
                continue
            sib_info = lk.uid_to_info.get(sibling_uid)
            if sib_info and sib_info[0] == bare_name and not _is_abstract_stub(sibling_uid, lk):
                return ([sibling_uid], "sibling")

    # Strategy 3: Same-file match
    caller_info = lk.uid_to_info.get(caller_uid)
    caller_fp = caller_info[1] if caller_info else ""
    if grounded_receiver and caller_fp:
        for uid, fp, _vis in lk.name_to_callables.get(bare_name, []):
            if fp == caller_fp and uid != caller_uid and not _is_abstract_stub(uid, lk):
                return ([uid], "same_file")

    # Strategy 4: Project-wide match. Previously only fired when exactly 1
    # candidate existed (ambiguous names like run/close/get were left
    # unresolved to avoid false positives from external attribute calls such
    # as asyncio.run(), session.run()). Now every candidate is returned —
    # unambiguous (len==1) resolves normally; ambiguous (len>1) still
    # materializes an edge to each candidate, tagged confidence:"ambiguous"
    # by the caller instead of being discarded (ADR-0014).
    candidates = _narrow_candidates(lk.name_to_callables.get(bare_name, []), caller_uid, caller_fp, test_callables)

    non_self = [uid for uid, _fp, _vis in candidates if uid != caller_uid]

    # Strategy 3.5: the receiver's declared type. Most of what looks like polymorphism is
    # not — measured, 772 of 915 fanned-out sites call exactly ONE concrete class, and
    # only 24 the Protocol. They are monomorphic calls on concretely-typed receivers that
    # a name-only resolver spreads across every implementation. Knowing the type removes
    # the false edges rather than re-weighting them, which is why it leaves total graph
    # weight unchanged where a containment heuristic inflated it 16%.
    # Drop stub candidates FIRST, before any strategy consults the list. Doing this after
    # the receiver-type branch let 36 edges resolve straight onto a `...` Protocol body at
    # full confidence — the exact outcome the filter exists to prevent, and worse than the
    # ambiguity it replaced, because a resolved edge is trusted and it displaced the real
    # target. A filter that a strategy can return past is not a filter.
    real = [uid for uid in non_self if not _is_abstract_stub(uid, lk)]

    declared = str(rel.properties.get("receiver_type") or "")
    if declared and len(real) > 1:
        # The parent is a TypeDef, and uid_to_info holds Callables only — its class name
        # comes from the uid's last dotted segment, e.g. "proj:pkg.mod.Store" -> "Store".
        owned = [uid for uid in real if lk.caller_to_parent.get(uid, "").rsplit(".", 1)[-1] == declared]
        if len(owned) == 1:
            return (owned, "receiver_type")

    if real and len(real) < len(non_self):
        # Exactly one implementation behind a declaration is a resolution, not a guess,
        # and must NOT fall through to the single-candidate branch below: the receiver
        # test there would re-tag it unverified at half weight. A Protocol declaring this
        # very name IS the project-namespace evidence that branch looks for, so
        # re-damping it would be precisely backwards.
        return (real, "polymorphic_unique" if len(real) == 1 else "polymorphic")
    non_self = real or non_self

    if len(non_self) == 1:
        # Uniqueness within the project is evidence of identity only if the name was
        # looked up in the project's namespace. For `client.scan()` it was not: the
        # receiver's type may never have been indexed, so the single same-named entity
        # is a coincidence, not the callee. The edge is still worth recording — it is
        # the best guess available — but it must not claim to be resolved. Verified in
        # the field: the old Valkey embed cache's clear() called .scan() and this branch pointed it
        # at FileScope.scan with confidence "resolved" and full weight.
        if receiver and receiver not in _SELF_RECEIVERS:
            return (non_self, "unverified_receiver")
        return (non_self, "project_unique")
    if len(non_self) > 1:
        # The receiver is just as unverifiable here as it is with one candidate, and
        # ATL-091 only damped the single-candidate case: 1498 of 1506 multi-candidate
        # sites in the reference index have a non-self receiver and none were damped.
        # Applying the same doubt to the same evidence is the point.
        receiver = str(rel.properties.get("receiver") or "")
        if receiver and receiver not in _SELF_RECEIVERS:
            return (non_self, "unverified_wide")
        return (non_self, "project_wide")

    # Strategy 5: Constructor call (bare_name is a class, not a function) — a
    # `ClassName(...)` call's bare name is the class name, but the constructor
    # itself is named `__init__`, so it never matches any strategy above. Runs
    # last so it never steals priority from a real function-name match. Same
    # "return every candidate" discipline as Strategy 4: multiple classes
    # sharing the bare name now all resolve (ambiguously) instead of being
    # dropped.
    if name_to_typedefs is not None:
        typedef_candidates = name_to_typedefs.get(bare_name, [])
        init_uids = [
            init_uid for td_uid, _fp in typedef_candidates if (init_uid := _typedef_init_uid(td_uid, lk)) is not None
        ]
        if init_uids:
            return (init_uids, "constructor")

    return None


# ---------------------------------------------------------------------------
# CALLS edge weighting (amends ADR-0014)
#
# ADR-0014 tags every CALLS edge with two *categorical* facts (`confidence`,
# `strategy`) and explicitly rejected a numeric score as premature precision.
# Three consumers since needed a magnitude rather than a category: MAGE's
# weighted Leiden (which silently runs unweighted unless a numeric property is
# persisted on the relationship), blast_radius impact ranking, and trace_path's
# equal-hop-count tie-break.
#
# ADR-0014's objection is honored by storing the *raw observed facts* on the
# edge — `candidate_count` (how many targets the winning strategy returned) and
# `from_test` (whether the caller lives in test code) — and deriving `weight`
# from them here, in one place. Consumers that want the underlying evidence
# read the facts; consumers that need a scalar read the derived weight.
#
# Caveat inherited from _resolve_one_call: strategies 1-3 early-return a
# single-element candidate list, so `candidate_count == 1` means "this strategy
# committed to one target", not "provably unique".

# Base weight of one fully-resolved, non-test call edge. Deliberately 1.0
# because MAGE reads a *missing* weight property as 1.0 — IMPORTS edges carry
# no weight, so this makes "a certain production call" worth exactly one
# import, which is the reference point _analyze_communities documents. Change
# this and that equivalence silently stops holding.
_CALL_WEIGHT_BASE = 1.0
# Test callers do exercise their callee, so their edges are damped rather than
# dropped: a test-only caller ranks below every production caller, above none.
_CALL_WEIGHT_TEST_DAMPING = 0.25

# An unverified-receiver edge names one project entity, but the real callee may be a
# method of a type that was never indexed. Halving says exactly that: at best an even
# split between the name match and something outside the graph. Without it the edge is
# marked ambiguous and still weighted like a certainty, because 1/candidate_count with
# candidate_count 1 is 1.0 — the flag alone never reaches Leiden or blast_radius ranking.
_CALL_WEIGHT_UNVERIFIED_DAMPING = 0.5
# Strictly-positive floor. MAGE's Leiden normalizes gamma by the sum of edge
# weights, so a zero total yields NaN and silently meaningless communities.
_MIN_CALL_WEIGHT = 1e-6
# What a missing/unweighted edge counts as when traversals multiply weights
# together. Matches MAGE's own default so weighted Leiden and the Python-side
# consumers agree about untagged edges (IMPORTS, USES_TYPE, and CALLS edges
# written before this change).
_DEFAULT_EDGE_WEIGHT = 1.0


def _checked_edge_weight(weight: float) -> float:
    """*weight*, if it is in (0, 1]; raise otherwise. Every written ``weight`` passes here.

    The traversals depend on the range, not just on a sign. ``trace_path_between`` and
    ``compute_blast_radius`` find the best weight product with ``*WSHORTEST`` over
    ``-log(weight)``, which needs ``weight > 0``; and they are exact only because no
    weight exceeds 1, so a cycle can never raise a product and the best path is a simple
    one. A clamp would hide the writer that broke that, so this refuses instead. NaN
    fails the comparison and is refused too.
    """
    if not 0.0 < weight <= 1.0:
        msg = f"edge weight {weight!r} is outside (0, 1]; traversals rank by it and require that range"
        raise ValueError(msg)
    return weight


# The WSHORTEST cost of one hop. `assert` makes a stored weight outside (0, 1] fail the
# query instead of mis-ranking: a weight of 0 costs +inf and is silently kept, one above 1
# costs less than nothing. Evaluated only for the edges the expansion relaxes -- exactly the
# ones whose weight can change the answer -- so it adds a comparison per edge and no scan.
_WEIGHT_COST_LAMBDA = (
    f"(r, n | CASE WHEN assert(coalesce(r.weight, {_DEFAULT_EDGE_WEIGHT}) > 0 "
    f"AND coalesce(r.weight, {_DEFAULT_EDGE_WEIGHT}) <= 1, 'edge weight outside (0, 1]') "
    f"THEN -log(coalesce(r.weight, {_DEFAULT_EDGE_WEIGHT})) END)"
)

# How far vector search will re-ask when a polluted index crowds live rows out of the
# page. Bounded rather than open-ended: each escalation is another index scan, and an
# index that is mostly tombstones is a re-index problem, not something to page through.
_VECTOR_PAGE_ESCALATIONS = 2
_VECTOR_PAGE_GROWTH = 8
_VECTOR_PAGE_MAX = 1000

# Default test-path patterns behind the `from_test` flag. Single-sourced from
# SearchSettings rather than re-listed here so the graph layer cannot drift
# from the search layer's rule; resolve_calls takes an override for projects
# that configure their own patterns.
_DEFAULT_TEST_PATTERNS: tuple[str, ...] = tuple(SearchSettings().test_patterns)


# A call can only resolve to a definition in the same *namespace group* — not the same
# language. The two differ, and the difference is the whole point of the grouping:
#
#   * TypeScript and JavaScript share one namespace. A `.ts` file genuinely calls a
#     function defined in a `.js` file; splitting them would drop real edges.
#   * C and C++ share one. They interoperate by design, and `.h` is routed to either
#     grammar by a content sniff, so the split is not even stable per file.
#   * Java and C# do NOT, despite sharing `jvm.py`. Sharing a walker is an
#     implementation detail; sharing a call namespace is a language fact.
#
# Derived from the extension rather than from a stored property, deliberately. The
# language a file was parsed as is not persisted, and adding it would mean a schema
# bump and a full re-index for a distinction this map already makes correctly —
# grouping is coarser than the grammar choice, so the one case where extension and
# grammar can disagree (`.h`) lands in the same group either way.
_NAMESPACE_GROUPS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "js",
    ".tsx": "js",
    ".mts": "js",
    ".cts": "js",
    ".js": "js",
    ".jsx": "js",
    ".mjs": "js",
    ".cjs": "js",
    ".c": "cfamily",
    ".h": "cfamily",
    ".cpp": "cfamily",
    ".cc": "cfamily",
    ".cxx": "cfamily",
    ".hpp": "cfamily",
    ".hh": "cfamily",
    ".hxx": "cfamily",
    ".java": "java",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".cls": "apex",
    ".trigger": "apex",
}


def _namespace_group(file_path: str) -> str:
    """The call-namespace group *file_path* belongs to, or ``""`` when unknown.

    An empty string means "do not partition on this" — an unmapped extension must
    never cause a candidate to be filtered out, only to go unfiltered.
    """
    suffix = PurePosixPath(file_path.replace("\\", "/")).suffix.lower()
    return _NAMESPACE_GROUPS.get(suffix, "")


def _narrow_candidates(
    candidates: list[tuple[str, str, str]],
    caller_uid: str,
    caller_fp: str,
    test_callables: frozenset[str],
) -> list[tuple[str, str, str]]:
    """Drop candidates a call at *caller_uid* could not possibly be reaching.

    Runs before any name-matching strategy reads the list, and that placement is
    load-bearing rather than tidy: the surviving count becomes ``candidate_count``,
    which drives every edge's weight (ADR-0014). A candidate left in the pool does not
    merely add a wrong edge — it halves the weight of the right one.

    The two filters differ in what they do when narrowing empties the pool, and the
    difference is the point rather than an inconsistency.

    *Namespace group* — **strict; an empty result stays empty.** A TypeScript ``render``
    and a Python ``render`` are different functions sharing a name. Worse than the extra
    candidate: with only one language's definition present, ``project_unique`` reports
    the cross-language match as confidence "resolved" rather than ambiguous, which is a
    confident wrong edge. There is no reading under which a Python function is "the best
    available answer" for a TypeScript call site — it cannot be reached in-process at
    all — so no candidate is the correct answer. This is ADR-0030's bug on a second
    axis; that ADR deferred this variant as near-zero value on a pure-Python repo, and
    indexing a polyglot project ends the deferral.

    Safe by construction when the mapping does not know a language: an unmapped
    extension yields ``""`` for the caller, and the filter does not run at all.

    *Test provenance* (ADR-0030) — **falls back to the unfiltered pool.** Production code
    cannot depend on test code, an architectural invariant rather than a preference, so a
    non-test call site never resolves onto a test definition. But where every definition
    of a name lives in test code, that genuinely IS the best available answer — a
    production→test call is unusual, not impossible — so emptying the pool would trade a
    diluted-but-present edge for a silent absence, the failure ADR-0014 exists to
    prevent. The converse is not an invariant either, since calling the code under test
    is what a test is for, so a test caller filters nothing.
    """
    caller_group = _namespace_group(caller_fp)
    if caller_group:
        candidates = [c for c in candidates if _namespace_group(c[1]) == caller_group]

    if test_callables and caller_uid not in test_callables:
        production = [c for c in candidates if c[0] not in test_callables]
        candidates = production or candidates

    return candidates


def _test_callable_uids(lk: _CallLookup, patterns: list[str]) -> frozenset[str]:
    """Uids of Callables whose definition lives in test code.

    Derived from the *effective* patterns a caller passed to ``resolve_calls``
    rather than from ``_DEFAULT_TEST_PATTERNS``, so a project that configures its
    own ``search.test_patterns`` filters candidates by the same rule that decides
    ``from_test``.  Computed once per resolution pass — ``uid_to_info`` is already
    ``uid → (name, file_path)``, which is exactly ``matches_test_pattern``'s input.

    Note the Module gap this inherits: module-scope callers are absent from
    ``uid_to_info`` (that absence is how ``_resolve_one_call`` detects them), so an
    import-time call in a test file is treated as production code here, exactly as
    it already is for ``from_test``.
    """
    return frozenset(uid for uid, (name, fp) in lk.uid_to_info.items() if matches_test_pattern(fp, name, patterns))


# Both weight numbers above are heuristics, not measurements — they are
# expected to be retuned once there is evidence about what ranks well.

# What a USES_TYPE edge is worth, by how it was resolved. Weight was scoped to CALLS
# because only that resolver matched a bare name against a candidate SET — but that
# reasoning never held here: strategy 3 below is project-wide *uniqueness*, exactly the
# shape ADR-0022 demoted for calls, and all 1,640 edges were written indistinguishable
# from an exact import match. The resolver computed which rung fired and dropped it at
# write time — the same fact-computed-then-discarded pattern ADR-0022 and ADR-0023 record.
#
# Reuses the two existing tiers rather than inventing a third: an unverified name match is
# "at best an even split between the name and something outside the graph", and that is as
# true of a type annotation as of a receiver.
_TYPE_REF_FACTS: dict[str, tuple[str, float]] = {
    "import": ("resolved", _checked_edge_weight(_CALL_WEIGHT_BASE)),
    "same_file": ("resolved", _checked_edge_weight(_CALL_WEIGHT_BASE)),
    "project_unique": ("ambiguous", _checked_edge_weight(_CALL_WEIGHT_BASE * _CALL_WEIGHT_UNVERIFIED_DAMPING)),
}
# Strongest first — one (source, target) pair can be resolved by several rels, and the best
# evidence should describe the single stored edge (mirrors _combine_call_edge_facts).
_TYPE_REF_RANK = ("import", "same_file", "project_unique")

# A structural conformance match (ADR-0025) is declared nowhere in the source: it is derived
# from method-set containment. Damped for the same reason as an unverified call — it is the
# best evidence available and may not claim to be a fact. ADR-0025 measured it at 20 of 20
# here, which argues this tier is too harsh; used anyway rather than minting a third,
# unmeasured tier. Retune when there is evidence about what ranks well.
_INFERRED_IMPLEMENTS_WEIGHT = _checked_edge_weight(_CALL_WEIGHT_BASE * _CALL_WEIGHT_UNVERIFIED_DAMPING)

# Callable/TypeDef kinds that denote *invocable code*, i.e. entities for which
# "nothing calls this" is evidence rather than a tautology.
#
# Derived from the schema enums rather than listed by hand, because the two
# families of parsers already differ exactly along that line:
#   - Code parsers (python, typescript, go, rust, jvm, cpp, ruby, php, shell)
#     assign every Callable/TypeDef a CallableKind/TypeDefKind member.
#   - Infra/config parsers (hcl, sql, config, containerfile) mint free-form
#     kind strings for things that are declarations, not code —
#     'terraform_resource', 'k8s_resource', 'sql_table', 'docker_stage',
#     'ci_job', 'ansible_task', 'xml_element', ...
# Those declarations can never be the target of a resolved CALLS edge, so a
# label-only dead-code filter reports every last one of them as dead.
#
# A kind deny-list or a file-extension/language allow-list would both have to
# grow with every language added — the same drift trap as `_DEFAULT_INCLUDE`
# in indexing/orchestrator.py. This set instead grows automatically: a new code
# parser reuses the enums and is included for free, while a new infra parser
# inventing its own kind vocabulary is excluded for free.
#
# Plain ``str`` values, not enum members: this set is handed to the Bolt driver
# and to sqlite3 as a query parameter.
_FRAMEWORK_HOOK_DECORATORS: frozenset[str] = frozenset(
    {
        # Invoked by the library, never by this codebase — so a by-name test can only ever
        # report them dead. Bare names: `decorator_name` holds the last component.
        "model_validator",
        "field_validator",
        "field_serializer",
        "model_serializer",
        "computed_field",
        "validator",
        "root_validator",
        "fixture",
        "hookimpl",
    }
)


_CODE_ENTITY_KINDS: frozenset[str] = frozenset(str(k) for k in (*CallableKind, *TypeDefKind))


def _call_edge_weight(candidate_count: int, from_test: bool, strategy: str = "") -> float:
    """Derive a CALLS edge's numeric weight from its raw observed facts.

    ``1 / candidate_count`` spreads one call's worth of evidence across the
    candidates the resolver could not disambiguate; ``from_test`` then damps
    the result. The return value is always strictly positive.

    An unverified receiver is damped separately because candidate_count cannot express
    it: the resolver found exactly one name match, so the count is 1 and the quotient is
    a full-confidence 1.0, even though the real callee may not be in the graph at all.
    """
    weight = _CALL_WEIGHT_BASE / max(candidate_count, 1)
    if strategy in _UNVERIFIED_STRATEGIES:
        weight *= _CALL_WEIGHT_UNVERIFIED_DAMPING
    if from_test:
        weight *= _CALL_WEIGHT_TEST_DAMPING
    return _checked_edge_weight(max(weight, _MIN_CALL_WEIGHT))


class _CallEdgeFacts(NamedTuple):
    """Observed facts for one ``(caller, callee)`` CALLS edge.

    N call sites from the same caller to the same callee collapse into a single
    edge, so these are the *combined* observations — see
    :func:`_combine_call_edge_facts`.
    """

    confidence: str
    strategy: str
    candidate_count: int
    from_test: bool
    # Where the CALL happens, not where the caller is defined. "Who calls X" pointed at
    # the caller's `def` line, which is the wrong line in any caller longer than a few
    # statements. ``line`` is the FIRST such site (lowest line) and ``site_count`` says
    # how many collapsed into this edge, so a reader knows whether one is the whole story.
    line: int | None = None
    site_count: int = 1


def _direct_call_lines(row: dict[str, Any]) -> dict[str, Any]:
    """``at_lines`` for a DIRECT dependent, or nothing at all.

    ``via_lines`` must hold only the lines of edges joining the queried entity and this
    one directly: those are the dependent's own call sites, and pointing a reader there is
    correct. A line from any longer route belongs to some intermediate hop and names a
    DIFFERENT file. That held for dependents found only at depth >= 2, but a direct
    dependent that was ALSO reachable the long way once collected the long routes' first-hop
    lines too, so ``at_lines`` pointed into other callers' files.

    Omitted entirely rather than emitted as null: an absent key reads as "not applicable",
    a null reads as "we looked and there is none".
    """
    if row.get("min_depth") != 1:
        return {}
    lines = sorted({ln for ln in (row.get("via_lines") or []) if isinstance(ln, int)})
    return {"at_lines": lines} if lines else {}


def _combine_call_edge_facts(existing: _CallEdgeFacts, observed: _CallEdgeFacts) -> _CallEdgeFacts:
    """Combine two observations of the same ``(caller, callee)`` pair.

    The prior rule was last-write-wins, which made a pair's stored confidence
    depend on parse order — a site resolved unambiguously by strategy 3 could
    be overwritten by a later ambiguous strategy-4 site, or the reverse. This
    keeps the *best-evidenced* observation instead (lowest ``candidate_count``;
    ties keep the one seen first, so the result is order-stable), and treats
    ``from_test`` as true only when *every* observed call site was in test code
    — one production caller is enough to make the edge production-relevant.

    ``line`` deliberately does NOT follow ``best``: the best-evidenced observation
    and the first call site are different questions, and a reader following the edge
    wants the earliest place the call appears. ``site_count`` sums so a single
    reported line never implies a single call.
    """
    best = observed if observed.candidate_count < existing.candidate_count else existing
    lines = [ln for ln in (existing.line, observed.line) if ln is not None]
    return _CallEdgeFacts(
        best.confidence,
        best.strategy,
        best.candidate_count,
        existing.from_test and observed.from_test,
        min(lines) if lines else None,
        existing.site_count + observed.site_count,
    )


@dataclass(frozen=True)
class CallStats:
    """Caller/callee statistics for a single entity."""

    caller_count: int = 0
    callee_count: int = 0
    caller_names: list[str] = field(default_factory=list)
    callee_names: list[str] = field(default_factory=list)


# Per-task transaction context — prevents leaking between concurrent asyncio tasks.
_active_tx_var: contextvars.ContextVar[Any] = contextvars.ContextVar("_active_tx_var", default=None)

_T = TypeVar("_T")


# Duplicate SchemaVersion nodes (pre-fix damage): the canonical one is the highest version,
# config-bearing preferred.
_CANONICAL_SCHEMA_VERSION = (
    "ORDER BY coalesce(sv.version, -1) DESC, (CASE WHEN sv.embedding_model IS NULL THEN 0 ELSE 1 END) DESC LIMIT 1"
)


def _touches_destroyed_vector(exc: ClientError) -> bool:
    """Whether a statement failed on a vector that a refused CREATE VECTOR INDEX destroyed."""
    return "vector index" in str(exc).lower()


_MEMGRAPH_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMGTP]i)?B\s*$")
_MEMGRAPH_SIZE_UNITS = {None: 1, "Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "Pi": 2**50}


def _parse_memgraph_size(value: object) -> int | None:
    """Bytes from a ``SHOW STORAGE INFO`` size such as ``'2.00GiB'`` or ``'0B'``; None for anything else.

    Memgraph 3.12 and 3.15 both report memory as a rounded human-readable string, not a number.
    """
    if isinstance(value, int):
        return value
    match = _MEMGRAPH_SIZE_RE.match(value) if isinstance(value, str) else None
    if match is None:
        return None
    return int(float(match.group(1)) * _MEMGRAPH_SIZE_UNITS[match.group(2)])


class GraphClient:
    """Async Memgraph client wrapping the neo4j Bolt driver.

    Follows the same lifecycle pattern as EventBus: construct → ping → use → close.
    """

    def __init__(self, settings: AtlasSettings, *, driver: AsyncDriver | None = None) -> None:
        mg = settings.memgraph
        self._uri = f"bolt://{mg.host}:{mg.port}"
        auth = (mg.username, mg.password) if mg.username else None
        # liveness_check_timeout defaults to None in the driver -- pooled connections are
        # never rechecked. The daemon and every MCP server hold this pool for days, so a
        # Memgraph restart or a half-open socket (NAT timeout, laptop sleep) gets handed
        # out dead and surfaces as a failed tool call. Reads make that worse than it is on
        # the queue side: the @retry here covers writes on TransientError (MVCC
        # conflicts), not ServiceUnavailable, and not reads at all.
        #
        # This is the Bolt half of the decision already recorded for Valkey in
        # events.py's health_check_interval -- same processes, same lifetimes, same
        # argument. 0 means "use the driver's default", i.e. no checking.
        self._driver: AsyncDriver = (
            driver
            if driver is not None
            else AsyncGraphDatabase.driver(
                self._uri,
                auth=auth,
                liveness_check_timeout=mg.liveness_check_timeout_s or None,
            )
        )
        self._dimension = settings.embeddings.dimension or 768
        self._embeddings_enabled = settings.embeddings.enabled
        self._query_timeout_s = mg.query_timeout_s
        self._write_timeout_s = mg.write_timeout_s
        # Projects being written as overlays, and what they overlay (ADR-0057, plan D8):
        # instance state, filled by whoever is writing them -- the orchestrator from its
        # eligibility verdict, the AST consumer from each batch's read of the Project node.
        self._overlays: dict[str, OverlayContext] = {}

    @property
    def dimension(self) -> int:
        """Current embedding vector dimension used for vector indices."""
        return self._dimension

    async def ping(self) -> bool:
        """Health check — returns True if Memgraph is reachable."""
        records = await self.execute("RETURN 1 AS n")
        return len(records) == 1 and records[0]["n"] == 1

    async def memory_usage(self) -> tuple[int | None, int | None, int | None]:
        """``(memory_tracked, memory_limit, vector_index_memory_tracked)`` in bytes, from ``SHOW STORAGE INFO``.

        ``memory_tracked`` is what Memgraph enforces ``--memory-limit`` against (not the larger
        resident size). A field this server does not report, or reports as a non-size such as
        ``unlimited``, is None.
        """
        rows = await self.execute("SHOW STORAGE INFO")
        info = {row["storage info"]: row["value"] for row in rows}
        return (
            _parse_memgraph_size(info.get("memory_tracked")),
            _parse_memgraph_size(info.get("memory_limit")),
            _parse_memgraph_size(info.get("vector_index_memory_tracked")),
        )

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Execute a read query and return results as a list of dicts."""
        active_tx = _active_tx_var.get()
        if active_tx is not None:
            # Timed too, and separately labelled. The batched upserts run every one of
            # their statements through here, so leaving this branch out would have made
            # atlas_graph_query_seconds silently exclude the heaviest writes in the
            # system while still looking like total database time.
            with _timed_query("read_tx"):
                result = await active_tx.run(query, params or {})
                return [dict(record) async for record in result]
        with (
            _tracer.start_as_current_span("graph.execute", attributes={"db.statement": query[:200]}),
            _timed_query("read"),
        ):
            try:
                return await asyncio.wait_for(self._execute_inner(query, params), timeout=self._query_timeout_s)
            except TimeoutError:
                raise QueryTimeoutError(self._query_timeout_s, query[:120]) from None

    async def _execute_inner(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Inner execute without timeout — used by ``execute()``."""
        async with self._driver.session() as session:
            result = await session.run(query, params or {})  # ty: ignore[invalid-argument-type]  # dynamic Cypher
            return [dict(record) async for record in result]

    async def execute_write(self, query: str, params: dict[str, Any] | None = None) -> None:
        """Execute a write query with automatic retry on transient conflicts.

        Consumes the result to ensure server-side errors (e.g. constraint
        violations) are raised instead of being silently dropped.

        When called inside a managed transaction (``_active_tx_var`` is set),
        errors propagate directly — the managed transaction handles retries.
        """
        active_tx = _active_tx_var.get()
        if active_tx is not None:
            with _timed_query("write_tx"):
                result = await active_tx.run(query, params or {})
                await result.consume()
                return
        await self._execute_write_with_retry(query, params)

    @retry(
        retry=retry_if_exception_type(TransientError),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=0.1, min=0.1, max=2),
        before_sleep=lambda rs: logger.warning(
            "Transient conflict, retrying {} in {:.1f}s (attempt {}): {}",
            rs.fn.__qualname__,  # ty: ignore[unresolved-attribute]  # tenacity's RetryCallState is loosely typed in its stubs
            rs.next_action.sleep,  # ty: ignore[unresolved-attribute]  # tenacity's RetryCallState is loosely typed in its stubs
            rs.attempt_number,
            rs.outcome.exception(),  # ty: ignore[unresolved-attribute]  # tenacity's RetryCallState is loosely typed in its stubs
        ),
        reraise=True,
    )
    async def _execute_write_with_retry(self, query: str, params: dict[str, Any] | None = None) -> None:
        """Standalone write with retry + timeout (not used inside managed transactions)."""
        with _tracer.start_as_current_span("graph.execute_write", attributes={"db.statement": query[:200]}):
            try:
                with _timed_query("write"):
                    await asyncio.wait_for(self._execute_write_inner(query, params), timeout=self._write_timeout_s)
            except TimeoutError:
                raise QueryTimeoutError(self._write_timeout_s, query[:120]) from None

    async def _execute_write_inner(self, query: str, params: dict[str, Any] | None = None) -> None:
        """Inner execute_write without timeout."""
        async with self._driver.session() as session:
            result = await session.run(query, params or {})  # ty: ignore[invalid-argument-type]  # dynamic Cypher
            await result.consume()

    async def get_schema_version(self) -> int | None:
        """Read the current schema version from the SchemaVersion node.

        Returns the MAX across nodes — defensive against duplicate
        SchemaVersion nodes left behind by the pre-fix migration MERGE.
        """
        records = await self.execute(f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) RETURN max(sv.version) AS version")
        if not records:
            return None
        return records[0]["version"]

    async def ensure_schema(self, *, force_drop_embeddings: bool = False) -> None:
        """Apply or migrate the graph schema.

        - Fresh DB (no version): apply all DDL, create version node.
        - Same version: no-op.
        - Older version: drop & recreate vector/text indices, bump version.
        - Newer version: raise RuntimeError (downgrade not supported).

        *force_drop_embeddings* waives the :class:`EmbeddingsPresentError` guard on the
        migration branch. It is the only way past a graph that still holds vectors while
        this process has embeddings disabled -- see :meth:`_guard_embedding_drop`.
        """
        stored = await self.get_schema_version()

        if stored is None:
            logger.info("Fresh database — applying schema v{}", SCHEMA_VERSION)
            await self._apply_full_schema()
            await self._set_schema_version(SCHEMA_VERSION)
            logger.info("Schema v{} applied successfully", SCHEMA_VERSION)

        elif stored == SCHEMA_VERSION:
            logger.debug("Schema v{} already current — no migration needed", SCHEMA_VERSION)
            await self.reconcile_schema()

        elif stored < SCHEMA_VERSION:
            logger.info("Migrating schema v{} → v{}", stored, SCHEMA_VERSION)
            await self._guard_embedding_drop(force=force_drop_embeddings)
            await self._migrate_indices()
            await self._run_data_migrations(stored)
            await self._reconcile_marker_labels()
            await self._set_schema_version(SCHEMA_VERSION)
            logger.info("Schema migrated to v{}", SCHEMA_VERSION)

        else:
            msg = (
                f"Database schema v{stored} is newer than code v{SCHEMA_VERSION}. "
                f"Downgrade is not supported — update your Code Atlas installation."
            )
            raise RuntimeError(msg)

    async def reconcile_schema(self) -> None:
        """What ``ensure_schema`` does to a graph already at the current version.

        Public so a caller can run it off its own critical path: the MCP server answers its
        handshake first and reconciles in the background, because the marker sweep writes
        across every entity label and costs ~0.7s on a large graph, on every start.
        """
        await self._reconcile_search_indices()
        # Not covered by the migration chain: a stale writer can strip the invariant
        # back off *after* the migration ran. See _reconcile_marker_labels.
        await self._reconcile_marker_labels()

    async def get_file_content_hashes(self, project_name: str, file_path: str) -> dict[str, EntityHashData]:
        """Return ``{uid: EntityHashData}`` for non-structural nodes."""
        out: dict[str, EntityHashData] = {}
        for label in _HASHED_ENTITY_LABELS:
            records = await self.execute(
                f"MATCH (n:{label} {{project_name: $p, file_path: $f}}) "
                "RETURN n.uid AS uid, n.content_hash AS hash, n.line_start AS ls, n.line_end AS le, "
                "n.signature AS sig, n.docstring AS doc",
                {"p": project_name, "f": file_path},
            )
            for r in records:
                out[r["uid"]] = EntityHashData(
                    r["hash"] or "", r["ls"] or 0, r["le"] or 0, r["sig"], r["doc"], label.value
                )
        return out

    async def get_batch_file_content_hashes(
        self,
        project_name: str,
        file_paths: list[str],
    ) -> dict[str, dict[str, EntityHashData]]:
        """Return ``{file_path: {uid: EntityHashData}}`` for multiple files.

        The label is inline on the pattern and there is one statement per label, for
        the reason ``get_batch_file_hashes`` documents: ``UNWIND ... MATCH (n {{...}})
        WHERE n:Label`` is order-sensitive in Memgraph and silently drops rows. It also
        makes the match index-driven -- unlabelled, Memgraph could use neither the
        ``(project_name, file_path)`` composite nor anything else, so it ran one full
        graph scan *per file path*, measured at ~1.5s for a 30-file batch and paid up
        to twice per batch (step 3, then step 4b for detector rels).

        The :Entity marker is deliberately not used here: schema v14 trimmed the marker
        down to ``(uid)`` and ``(project_name, name)``, so it carries no file_path index
        and the planner would pick ``(project_name, name)`` -- a worse plan than the
        per-label composite.
        """
        if not file_paths:
            return {}
        result: dict[str, dict[str, EntityHashData]] = defaultdict(dict)
        for label in _HASHED_ENTITY_LABELS:
            records = await self.execute(
                f"UNWIND $fps AS fp "
                f"MATCH (n:{label} {{project_name: $p, file_path: fp}}) "
                "RETURN n.file_path AS fp, n.uid AS uid, n.content_hash AS hash, "
                "n.line_start AS ls, n.line_end AS le, "
                "n.signature AS sig, n.docstring AS doc",
                {"p": project_name, "fps": file_paths},
            )
            for r in records:
                result[r["fp"]][r["uid"]] = EntityHashData(
                    r["hash"] or "", r["ls"] or 0, r["le"] or 0, r["sig"], r["doc"], label.value
                )
        return dict(result)

    async def upsert_file_entities(
        self,
        project_name: str,
        file_path: str,
        entities: list[ParsedEntity],
        relationships: list[ParsedRelationship],
    ) -> UpsertResult:
        """Delta-aware upsert: only write changed entities to the graph.

        Compares ``content_hash`` of new entities against stored values to
        classify each as added/modified/deleted/unchanged.  Unchanged entities
        are skipped entirely — their embed data is never touched.

        All graph reads and writes run inside a single managed transaction
        for atomicity and reduced session overhead.  ``session.execute_write``
        auto-retries on ``TransientError`` (MVCC conflicts).

        Returns an ``UpsertResult`` describing what changed.
        """

        async def _tx_fn(tx: Any) -> UpsertResult:
            token = _active_tx_var.set(tx)
            try:
                return await self._upsert_file_entities_inner(project_name, file_path, entities, relationships)
            finally:
                _active_tx_var.reset(token)

        async with self._driver.session() as session:
            return await session.execute_write(_tx_fn)

    async def _upsert_file_entities_inner(
        self,
        project_name: str,
        file_path: str,
        entities: list[ParsedEntity],
        relationships: list[ParsedRelationship],
    ) -> UpsertResult:
        """Core upsert logic — runs inside a managed transaction via ``_active_tx_var``."""
        old_data = await self.get_file_content_hashes(project_name, file_path)
        fc = _classify_file(old_data, entities, self._strip_uid)

        # Fast path: no content changes — apply position-only drift and skip
        # relationship recreation (rels can't change if no entity content changed)
        if not fc.added and not fc.modified and not fc.result.deleted:
            if fc.shifted:
                await self._batch_update_positions(fc.shifted)
            logger.debug("Delta skip (no content changes) for {}", file_path)
            return fc.result

        # Apply delta (all writes route through _active_tx_var)
        if fc.deleted_by_label:
            await self._batch_delete_entities(fc.deleted_by_label)
        if fc.added:
            await self._batch_create_entities(project_name, fc.added)
        if fc.modified:
            await self._batch_update_entities(fc.modified)
        if fc.shifted:
            await self._batch_update_positions(fc.shifted)

        # Recreate ALL relationships for the file (delete old, create new).
        await self._recreate_file_relationships(project_name, file_path, relationships, skip_delete=not old_data)

        logger.debug(
            "Upserted {} (added={}, modified={}, deleted={}, unchanged={}) for {}",
            len(entities),
            len(fc.result.added),
            len(fc.result.modified),
            len(fc.result.deleted),
            len(fc.result.unchanged),
            file_path,
        )
        return fc.result

    @staticmethod
    def _strip_uid(uid: str) -> str:
        """Strip project prefix from uid to get qualified_name."""
        return uid.split(":", 1)[1] if ":" in uid else uid

    @staticmethod
    def _classify_batch(
        old_data: dict[str, dict[str, EntityHashData]],
        file_data: dict[str, tuple[list[ParsedEntity], list[ParsedRelationship]]],
    ) -> _BatchClassification:
        """Pure-Python classification of entities across multiple files.

        Compares new entities against *old_data* (from ``get_batch_file_content_hashes``)
        and produces cross-file lists for batched graph writes.
        """
        all_added: list[ParsedEntity] = []
        all_modified: list[ParsedEntity] = []
        all_deleted_by_label: dict[str, list[str]] = defaultdict(list)
        all_shifted: list[ParsedEntity] = []
        per_file_results: dict[str, UpsertResult] = {}
        new_file_paths: set[str] = set()

        strip = GraphClient._strip_uid

        for file_path, (entities, _rels) in file_data.items():
            file_old = old_data.get(file_path, {})
            if not file_old:
                new_file_paths.add(file_path)

            fc = _classify_file(file_old, entities, strip)

            all_added.extend(fc.added)
            all_modified.extend(fc.modified)
            for lbl, uids in fc.deleted_by_label.items():
                all_deleted_by_label[lbl].extend(uids)
            all_shifted.extend(fc.shifted)
            per_file_results[file_path] = fc.result

        return _BatchClassification(
            all_added=all_added,
            all_modified=all_modified,
            all_deleted_by_label=dict(all_deleted_by_label),
            all_shifted=all_shifted,
            per_file_results=per_file_results,
            new_file_paths=new_file_paths,
        )

    async def upsert_batch_entities(
        self,
        project_name: str,
        file_data: dict[str, tuple[list[ParsedEntity], list[ParsedRelationship]]],
        *,
        rels_only: bool = False,
        rels_unchanged: Collection[str] = (),
    ) -> dict[str, UpsertResult]:
        """Batched multi-file upsert using two sequential managed transactions.

        TX1 (Entity CRUD): batch hash read → classify → delete/create/update/positions.
        TX2 (Relationships): delete old rels → create new rels → INHERITS → DOCUMENTS.

        Returns ``{file_path: UpsertResult}`` for each file in *file_data* -- empty when
        *rels_only*, since no classification is performed.

        *rels_only* skips the entity transaction entirely. The AST consumer calls this a
        second time per batch, purely to re-write relationships for files whose detectors
        emitted some -- passing the same ParsedEntity objects it just wrote. That pass
        provably classifies to nothing: content_hash was advanced by the first call and
        the entities are the identical objects, so added/modified/deleted and shifted are
        all empty, and the transaction is one read plus a begin/commit that write nothing.
        new_file_paths is empty by construction on that pass (every file now has prior
        data), which is exactly what the relationship rewrite needs: delete first, for
        every file, then recreate the merged set.

        *rels_unchanged* names files whose stored relationship fingerprint already equals
        the set being passed in; TX2 drops the ones ``_rel_write_skips`` confirms against
        the classification, and is skipped entirely when that leaves nothing to write
        (ADR-0042 decision 4). Never honoured on the *rels_only* pass, which has no
        classification to confirm anything with and exists precisely to rewrite.
        """
        if not file_data:
            return {}

        file_paths = list(file_data)

        # --- TX1: Entity CRUD ---
        async def _entity_tx(tx: Any) -> _BatchClassification:
            token = _active_tx_var.set(tx)
            try:
                old_data = await self.get_batch_file_content_hashes(project_name, file_paths)
                classification = self._classify_batch(old_data, file_data)

                if classification.all_deleted_by_label:
                    await self._batch_delete_entities(classification.all_deleted_by_label)
                if classification.all_added:
                    await self._batch_create_entities(project_name, classification.all_added)
                if classification.all_modified:
                    await self._batch_update_entities(classification.all_modified)
                if classification.all_shifted:
                    await self._batch_update_positions(classification.all_shifted)

                return classification
            finally:
                _active_tx_var.reset(token)

        if rels_only:
            classification = None
        else:
            async with self._driver.session() as session:
                classification = await session.execute_write(_entity_tx)

        # --- TX2: Relationships ---
        file_rels = {fp: rels for fp, (_, rels) in file_data.items()}
        new_file_paths = set() if classification is None else classification.new_file_paths

        if rels_unchanged and classification is not None:
            skips = _rel_write_skips(classification, file_rels, rels_unchanged)
            if skips:
                logger.debug("Rel rewrite skipped for {}/{} unchanged file(s)", len(skips), len(file_rels))
                file_rels = {fp: rels for fp, rels in file_rels.items() if fp not in skips}

        async def _rel_tx(tx: Any) -> None:
            token = _active_tx_var.set(tx)
            try:
                await self._recreate_batch_relationships(project_name, file_rels, new_file_paths)
            finally:
                _active_tx_var.reset(token)

        # An empty map makes _recreate_batch_relationships write nothing, so the whole
        # transaction is a session plus a begin/commit for no work. That is the shape a
        # no-op re-check takes once every file in the batch is skipped.
        if file_rels:
            async with self._driver.session() as session:
                await session.execute_write(_rel_tx)

        if classification is None:
            logger.debug("Batch relationship rewrite for {} file(s)", len(file_data))
            return {}

        total_added = sum(len(r.added) for r in classification.per_file_results.values())
        total_modified = sum(len(r.modified) for r in classification.per_file_results.values())
        total_deleted = sum(len(r.deleted) for r in classification.per_file_results.values())
        logger.debug(
            "Batch upsert {} files (added={}, modified={}, deleted={})",
            len(file_data),
            total_added,
            total_modified,
            total_deleted,
        )

        return classification.per_file_results

    async def delete_file_entities(self, project_name: str, file_path: str) -> list[str]:
        """Delete all non-structural entity nodes for a file. Returns deleted uids."""
        old_data = await self.get_file_content_hashes(project_name, file_path)
        if old_data:
            uids_by_label: dict[str, list[str]] = defaultdict(list)
            for uid, data in old_data.items():
                uids_by_label[data.label].append(uid)
            await self._batch_delete_entities(dict(uids_by_label))
        # A Package node for this path (e.g. __init__.py) is intentionally not
        # deleted — the directory hierarchy may still need it — but its stored
        # gate properties must be cleared. Otherwise an identically re-created file is
        # silently skipped forever by the hash gate (get_batch_file_hashes), and its
        # relationship fingerprint would still claim the edges this delete just removed.
        await self.execute_write(
            f"MATCH (n:{NodeLabel.PACKAGE} {{project_name: $p, file_path: $f}}) "
            "SET n.file_hash = NULL, n.rels_hash = NULL",
            {"p": project_name, "f": file_path},
        )
        return [self._strip_uid(uid) for uid in old_data]

    async def merge_project_node(self, project_name: str, **metadata: Any) -> None:
        """Create or update a Project node by uid.

        ``base_generation`` is stamped only when the node is created (ADR-0057, plan D11): a
        ``--reset`` deletes the node and so restarts ``content_epoch``, and a worktree that
        cached what it read at epoch N must not mistake the rebuilt project's epoch N for the
        old one. A fresh token per creation is what makes the pair unambiguous.
        """
        uid = project_name
        props = {"uid": uid, "project_name": project_name, "name": project_name, **metadata}
        set_clause = ", ".join(f"n.{k} = ${k}" for k in props)
        await self.execute_write(
            f"MERGE (n:{NodeLabel.PROJECT}:{NodeLabel.ENTITY} {{uid: $uid}}) "
            f"ON CREATE SET n.base_generation = $base_generation SET {set_clause}",
            {**props, "base_generation": uuid.uuid4().hex},
        )

    async def _get_batch_file_prop(
        self,
        project_name: str,
        file_paths: list[str],
        prop: str,
    ) -> dict[str, str | None]:
        """Read one gate property off the FILE_HASH_LABELS nodes, one RTT per label.

        *prop* is a literal from this module, never user input — it is interpolated
        because a Cypher property name cannot be a parameter.

        The label filter MUST be inline on the node pattern, not a post-MATCH WHERE.
        ``UNWIND ... MATCH (n {...}) WHERE n:Label`` is order-sensitive in Memgraph and
        silently drops rows: measured, a batch of 3 existing files with one non-matching
        path FIRST returned 0 rows. That made the hash gate read back nothing and
        re-parse everything. One statement per label because the inline form takes a
        single label.

        Shared by both gate properties so that shape exists once — a second copy
        written from the same template is exactly how the second one drifts.
        """
        result: dict[str, str | None] = dict.fromkeys(file_paths)
        for label in FILE_HASH_LABELS:
            records = await self.execute(
                f"UNWIND $fps AS fp "
                f"MATCH (n:{label} {{project_name: $p, file_path: fp}}) "
                f"RETURN n.file_path AS fp, n.{prop} AS v",
                {"p": project_name, "fps": file_paths},
            )
            for r in records:
                # A path should have exactly one file-level node, so these do not
                # normally collide. Guarding anyway: a later label returning a null
                # value must not erase an earlier one's real value, because the gate
                # reads a null as "never indexed" and re-parses.
                if r["v"] is not None or result[r["fp"]] is None:
                    result[r["fp"]] = r["v"]
        return result

    async def _set_batch_file_prop(
        self,
        project_name: str,
        values: dict[str, str],
        prop: str,
    ) -> None:
        """Write one gate property onto the FILE_HASH_LABELS nodes, one statement per label.

        Inline label, one statement per label — see ``_get_batch_file_prop``. With the
        post-MATCH ``WHERE n:Module OR n:Package`` form this wrote only the FIRST file's
        hash per call (measured: 1 of 3, with every file's node present), so the
        incremental hash gate recorded almost nothing and re-parsed the repo on every run.
        """
        params = [{"fp": fp, "v": v} for fp, v in values.items()]
        for label in FILE_HASH_LABELS:
            await self.execute_write(
                f"UNWIND $items AS item "
                f"MATCH (n:{label} {{project_name: $p, file_path: item.fp}}) "
                f"SET n.{prop} = item.v",
                {"p": project_name, "items": params},
            )

    async def get_batch_file_hashes(
        self,
        project_name: str,
        file_paths: list[str],
    ) -> dict[str, str | None]:
        """Return ``{file_path: file_hash}`` for the FILE_HASH_LABELS nodes in one RTT.

        Returns ``None`` for files that have no stored hash.
        """
        if not file_paths:
            return {}
        return await self._get_batch_file_prop(project_name, file_paths, "file_hash")

    async def set_batch_file_hashes(
        self,
        project_name: str,
        file_hashes: dict[str, str],
        *,
        raw_hashes: Mapping[str, str] | None = None,
        raw_fill_only: Collection[str] = (),
    ) -> None:
        """Write ``file_hash`` on the FILE_HASH_LABELS nodes for each file path.

        *raw_hashes* (the ADR-0057 shadow key, ``consumers._compute_raw_hash``) is written by
        the same statement, so a file never carries one hash from this run and the other from
        an earlier one. It also goes onto ``Note`` nodes, which have no ``file_hash`` -- a note
        is outside the re-parse gate, but a worktree still has to tell whether it changed.

        *raw_fill_only* are the paths the hash gate skipped: their nodes were extracted from
        earlier bytes, so a stored ``raw_hash`` -- the hash of those bytes -- is kept, and only
        a missing one is filled (the backfill).
        """
        if not file_hashes:
            return
        if raw_hashes is None:
            await self._set_batch_file_prop(project_name, file_hashes, "file_hash")
            return
        fill = set(raw_fill_only)
        params = [{"fp": fp, "v": v, "r": raw_hashes.get(fp), "k": fp in fill} for fp, v in file_hashes.items()]
        raw = "n.raw_hash = CASE WHEN item.k THEN coalesce(n.raw_hash, item.r) ELSE item.r END"
        # Inline label, one statement per label -- see _get_batch_file_prop.
        for label in FILE_HASH_LABELS:
            await self.execute_write(
                f"UNWIND $items AS item "
                f"MATCH (n:{label} {{project_name: $p, file_path: item.fp}}) "
                f"SET n.file_hash = item.v, {raw}",
                {"p": project_name, "items": params},
            )
        await self.execute_write(
            f"UNWIND $items AS item MATCH (n:{NodeLabel.NOTE} {{project_name: $p, file_path: item.fp}}) SET {raw}",
            {"p": project_name, "items": params},
        )

    async def get_batch_rels_hashes(
        self,
        project_name: str,
        file_paths: list[str],
    ) -> dict[str, str | None]:
        """Return ``{file_path: rels_hash}`` for the FILE_HASH_LABELS nodes in one RTT.

        Its own call rather than a second value on ``get_batch_file_hashes`` because the
        two gates are asked about different sets of files: ``file_hash`` for every live
        path and only when the gate is trusted, ``rels_hash`` for the files that survived
        it — which is every file under ``--full``, the run the fingerprint exists for,
        and a handful under the gate.
        """
        if not file_paths:
            return {}
        return await self._get_batch_file_prop(project_name, file_paths, "rels_hash")

    async def set_batch_rels_hashes(
        self,
        project_name: str,
        rels_hashes: dict[str, str],
    ) -> None:
        """Write ``rels_hash`` on the FILE_HASH_LABELS nodes for each file path."""
        if not rels_hashes:
            return
        await self._set_batch_file_prop(project_name, rels_hashes, "rels_hash")

    async def merge_package_node(self, project_name: str, qualified_name: str, name: str, file_path: str) -> None:
        """Create or update a Package node by uid."""
        uid = f"{project_name}:{qualified_name}"
        await self.execute_write(
            f"MERGE (n:{NodeLabel.PACKAGE}:{NodeLabel.ENTITY} {{uid: $uid}}) "
            f"SET n.project_name = $project_name, n.name = $name, "
            f"n.qualified_name = $qualified_name, n.file_path = $file_path",
            {
                "uid": uid,
                "project_name": project_name,
                "name": name,
                "qualified_name": qualified_name,
                "file_path": file_path,
            },
        )

    async def create_contains_edge(self, from_uid: str, to_uid: str) -> None:
        """Create an idempotent CONTAINS relationship between two nodes."""
        await self.execute_write(
            f"MATCH (a:{NodeLabel.ENTITY} {{uid: $from_uid}}), (b:{NodeLabel.ENTITY} {{uid: $to_uid}}) "
            f"MERGE (a)-[:{RelType.CONTAINS}]->(b)",
            {"from_uid": from_uid, "to_uid": to_uid},
        )

    async def merge_package_batch(
        self,
        project_name: str,
        packages: list[tuple[str, str, str]],
        *,
        shadowed: Collection[str] = (),
    ) -> None:
        """Create/update Package nodes and CONTAINS edges in two batched queries.

        Each tuple is ``(qualified_name, name, file_path)``.  Parent UIDs are
        derived from the dotted *qualified_name* prefix; top-level packages
        point to the Project node.

        A project with an overlay context goes through :meth:`_merge_overlay_packages`
        instead, with *shadowed* the ``__init__.py`` paths whose content differs from its
        base's.
        """
        if not packages:
            return
        if (ctx := self._overlays.get(project_name)) is not None:
            await self._merge_overlay_packages(project_name, ctx, packages, set(shadowed))
            return

        params = []
        for qn, name, fp in packages:
            uid = f"{project_name}:{qn}"
            parent_qn = qn.rsplit(".", 1)[0] if "." in qn else None
            parent_uid = f"{project_name}:{parent_qn}" if parent_qn else project_name
            params.append(
                {
                    "uid": uid,
                    "project_name": project_name,
                    "name": name,
                    "qualified_name": qn,
                    "file_path": fp,
                    "parent_uid": parent_uid,
                }
            )

        await self.execute_write(
            f"UNWIND $pkgs AS p "
            f"MERGE (n:{NodeLabel.PACKAGE}:{NodeLabel.ENTITY} {{uid: p.uid}}) "
            f"SET n.project_name = p.project_name, n.name = p.name, "
            f"n.qualified_name = p.qualified_name, n.file_path = p.file_path",
            {"pkgs": params},
        )
        await self.execute_write(
            f"UNWIND $pkgs AS p "
            f"MATCH (parent:{NodeLabel.ENTITY} {{uid: p.parent_uid}}), (child:{NodeLabel.ENTITY} {{uid: p.uid}}) "
            f"MERGE (parent)-[:{RelType.CONTAINS}]->(child)",
            {"pkgs": params},
        )

    async def _merge_overlay_packages(
        self,
        project_name: str,
        ctx: OverlayContext,
        packages: list[tuple[str, str, str]],
        shadowed: set[str],
    ) -> None:
        """An overlay's package hierarchy (ADR-0057 Hook B, plan PR7/C1): minted only where it differs.

        - A package is minted in the overlay only where the base lacks its qualified name or
          its ``__init__.py`` is in *shadowed*; everywhere else the overlay reads the base's.
        - A minted package whose parent the base holds and the overlay did not mint hangs off
          the base's parent by ``OVL_CONTAINS {view}``; under a parent it minted, or at the top
          (its own Project node), by plain CONTAINS, as in a full index.
        - A minted twin of a base package reaches the base's children it did not replace by
          ``OVL_CONTAINS {view}`` (plan C1), so they stay under it in the overlay's view.

        The overlay's package-to-package ``OVL_CONTAINS`` edges are rebuilt on every call, so
        one that no longer applies does not outlive the reason it was written for.
        """
        base = ctx.base
        rows = await self.execute(
            f"MATCH (p:{NodeLabel.PACKAGE} {{project_name: $b}}) RETURN p.qualified_name AS qn",
            {"b": base},
        )
        base_qns = {r["qn"] for r in rows}
        own = [(qn, name, fp) for qn, name, fp in packages if qn not in base_qns or fp in shadowed]
        own_qns = {qn for qn, _, _ in own}
        minted: list[dict[str, Any]] = []
        bridges: list[dict[str, str]] = []
        for qn, name, fp in own:
            uid = f"{project_name}:{qn}"
            parent_qn = qn.rsplit(".", 1)[0] if "." in qn else None
            parent_uid: str | None
            if parent_qn is not None and parent_qn in base_qns and parent_qn not in own_qns:
                bridges.append({"from": f"{base}:{parent_qn}", "to": uid})
                parent_uid = None  # held by the bridge instead
            else:
                parent_uid = f"{project_name}:{parent_qn}" if parent_qn else project_name
            minted.append(
                {
                    "uid": uid,
                    "project_name": project_name,
                    "name": name,
                    "qualified_name": qn,
                    "file_path": fp,
                    "parent_uid": parent_uid,
                }
            )

        twins = [{"base": f"{base}:{qn}", "own": f"{project_name}:{qn}"} for qn in own_qns & base_qns]
        if twins:
            children = await self.execute(
                f"UNWIND $twins AS t MATCH (p:{NodeLabel.PACKAGE} {{uid: t.base}})-[:{RelType.CONTAINS}]->(c) "
                "RETURN t.own AS own, c.uid AS uid, c.qualified_name AS qn, c.file_path AS fp, labels(c) AS labels",
                {"twins": twins},
            )
            bridges += [
                {"from": c["own"], "to": c["uid"]}
                for c in children
                if {NodeLabel.PACKAGE, NodeLabel.MODULE} & set(c["labels"])
                and c["qn"] not in own_qns
                and c["fp"] not in shadowed
            ]

        if minted:
            await self.execute_write(
                f"UNWIND $pkgs AS p "
                f"MERGE (n:{NodeLabel.PACKAGE}:{NodeLabel.ENTITY} {{uid: p.uid}}) "
                f"SET n.project_name = p.project_name, n.name = p.name, "
                f"n.qualified_name = p.qualified_name, n.file_path = p.file_path",
                {"pkgs": minted},
            )
            await self.execute_write(
                f"UNWIND $pkgs AS p "
                f"MATCH (parent:{NodeLabel.ENTITY} {{uid: p.parent_uid}}), (child:{NodeLabel.ENTITY} {{uid: p.uid}}) "
                f"MERGE (parent)-[:{RelType.CONTAINS}]->(child)",
                {"pkgs": [p for p in minted if p["parent_uid"] is not None]},
            )
        ovl_contains = overlay_type(RelType.CONTAINS)
        own_pkg, any_pkg = f"(:{NodeLabel.PACKAGE} {{project_name: $v}})", f"(:{NodeLabel.PACKAGE})"
        # Each delete is anchored on the overlay's own packages, so it seeks an index.
        for pattern in (
            f"{own_pkg}-[r:{ovl_contains} {{view: $v}}]->{any_pkg}",
            f"{any_pkg}-[r:{ovl_contains} {{view: $v}}]->{own_pkg}",
        ):
            await self.execute_write(f"MATCH {pattern} DELETE r", {"v": project_name})
        if bridges:
            await self.execute_write(
                f"UNWIND $edges AS e "
                f"MATCH (a:{NodeLabel.ENTITY} {{uid: e.from}}), (b:{NodeLabel.ENTITY} {{uid: e.to}}) "
                f"MERGE (a)-[:{ovl_contains} {{view: $v}}]->(b)",
                {"edges": bridges, "v": project_name},
            )

    async def delete_overlay_package(self, project: str, file_path: str) -> None:
        """Remove *project*'s Package twin of *file_path*, an ``__init__.py`` reverted to its base's
        content (ADR-0057, plan PR7). Its overlay is reading the base's package again, so the twin
        is a duplicate; ``delete_file_entities`` keeps a Package on purpose, which is right for a
        full project and wrong here. Its ``OVL_CONTAINS`` edges go with it."""
        await self.execute_write(
            f"MATCH (n:{NodeLabel.PACKAGE} {{project_name: $p, file_path: $f}}) DETACH DELETE n",
            {"p": project, "f": file_path},
        )

    async def clear_overlay_gate_hashes(self, project: str) -> None:
        """Forget *project*'s stored ``file_hash`` and ``rels_hash`` on every file-level node, so
        its next run re-parses every file it holds and rewrites their relationships (ADR-0057,
        plan PR9 §7.3): what an overlay resolved into a base that has since moved. One statement
        per label, inline, as every gate-property write is."""
        for label in FILE_HASH_LABELS:
            await self.execute_write(
                f"MATCH (n:{label} {{project_name: $p}}) SET n.file_hash = NULL, n.rels_hash = NULL",
                {"p": project},
            )

    def set_overlay(self, project: str, ctx: OverlayContext | None) -> None:
        """Register *project* as an overlay written with *ctx*, or with None as not one (plan D8)."""
        if ctx is None:
            self._overlays.pop(project, None)
        else:
            self._overlays[project] = ctx

    def overlay_context(self, project: str) -> OverlayContext | None:
        """The overlay context registered for *project* by :meth:`set_overlay`, or None."""
        return self._overlays.get(project)

    async def _overlay_candidates(self, project: str) -> tuple[OverlayContext, Mapping[str, bool]] | None:
        """*project*'s overlay context and current shadow set, or None when it is not an overlay.

        The one switch every resolver takes (ADR-0057, plan PR8a). None costs no query, so a
        full project's resolution sends exactly the statements it always did. For an overlay
        the resolution rule is:

        - candidate rows are the overlay's own first, then the base's rows whose ``file_path``
          is not in the shadow set (a row without a file -- an external stub -- is never
          shadowed);
        - the uids taken from the base are kept as ``base_uids``;
        - a writer emits ``OVL_<T> {view: project}`` exactly when its target is in
          ``base_uids``, and the plain type otherwise.

        Ownership is never decided by parsing a uid. The shadow set is read here, per call,
        never cached: it changes per flush (plan D8).
        """
        ctx = self._overlays.get(project)
        if ctx is None:
            return None
        inputs = await self.get_view_inputs(project)
        return ctx, dict.fromkeys((inputs or {}).get("shadow_paths") or (), True)

    # --- Re-pointing and retargeting (ADR-0057, plan PR9) ----------------------------------
    # Ownership is read from stored rows (project_name, file_path), never parsed out of a uid.
    # A twin's uid is built from the stored pairing exactly as View.twin_uids does: the same
    # qualified name under the other project's prefix.

    async def _nodes_in_paths(self, project: str, paths: Collection[str]) -> dict[str, tuple[str, str | None, str]]:
        """``uid -> (file_path, content_hash, label)`` of *project*'s shadowable nodes in *paths*.

        One statement per label and chunk, each on the label's (project_name, file_path)
        composite index -- a bare file_path seek would return every worktree's copy of the path.
        """
        out: dict[str, tuple[str, str | None, str]] = {}
        fps = sorted(paths)
        for label in _SHADOWABLE_LABELS:
            for chunk in batched(fps, _OVERLAY_SEEK_CHUNK, strict=False):
                for r in await self.execute(
                    f"UNWIND $fps AS fp MATCH (n:{label} {{project_name: $p, file_path: fp}}) "
                    "RETURN n.uid AS uid, n.file_path AS fp, n.content_hash AS h",
                    {"p": project, "fps": list(chunk)},
                ):
                    out[r["uid"]] = (r["fp"], r["h"], label.value)
        return out

    async def _existing_uids(self, uids: Collection[str]) -> dict[str, str | None]:
        """``uid -> content_hash`` for the uids in *uids* that exist."""
        out: dict[str, str | None] = {}
        for chunk in batched(sorted(uids), _OVERLAY_SEEK_CHUNK, strict=False):
            for r in await self.execute(
                f"UNWIND $uids AS u MATCH (n:{NodeLabel.ENTITY} {{uid: u}}) RETURN n.uid AS uid, n.content_hash AS h",
                {"uids": list(chunk)},
            ):
                out[r["uid"]] = r["h"]
        return out

    async def _edges_at(self, uids: Collection[str], pattern: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Rows of *pattern* -- a query tail after ``UNWIND $us AS u`` -- over *uids*, chunked."""
        rows: list[dict[str, Any]] = []
        for chunk in batched(sorted(uids), _OVERLAY_SEEK_CHUNK, strict=False):
            rows += await self.execute(f"UNWIND $us AS u {pattern}", {**params, "us": list(chunk)})
        return rows

    async def _write_edges_by_type(
        self, rows: list[dict[str, Any]], make_query: Callable[[str], str], **params: Any
    ) -> None:
        """Write ``{t, a, b, lt, props}`` rows grouped by relationship type, chunked; *make_query*
        renders one type's statement over ``UNWIND $rels AS e``."""
        for rel_type, group in groupby(sorted(rows, key=itemgetter("t")), key=itemgetter("t")):
            for chunk in batched(list(group), _CALLS_WRITE_CHUNK, strict=False):
                await self.execute_write(make_query(rel_type), {"rels": list(chunk), **params})

    async def repoint_overlay_edges(
        self, project: str, *, entered: Collection[str], siblings: Collection[str] = ()
    ) -> dict[str, list[str]]:
        """Move *project*'s own overlay edges off the base nodes in *entered*, paths that just
        entered its shadow set, onto its twins (ADR-0057, plan PR9 C28 i).

        An overlay resolved its unchanged-in-this-flush files against the base copy of a path it
        later changed -- a later batch of a first index, or a watch-mode edit -- so its ``OVL_``
        edges still name the copy its view now hides. Each one, in both directions, moves:

        - onto the twin of every endpoint in *entered*; written plain when both new endpoints are
          the checkout's own, ``OVL_<T>`` in the edge's own view otherwise; ``ON CREATE`` only,
          so an edge the overlay's own resolution just wrote keeps its fresher facts;
        - deleted outright when a needed twin does not exist -- the overlay removed or renamed
          the target, and its view holds nothing for the edge to reach.

        *siblings* are the other overlays of the same checkout -- a monorepo worktree's root and
        sub-projects. Their edges into what *project* now hides move too: an unchanged sibling's
        import of the base copy lands on *project*'s twin, as a plain edge between the two, the
        way a full copy's does. The caller names them; membership of a checkout is never parsed
        out of a project name here.

        Never a retarget (those are the sweep's), never CONTAINS (Hook B's, R3). A citation is
        matched by key, not by identity (R4): one whose citing entity is the overlay's is deleted,
        and its ``citations`` are returned ``{uid: raws}`` for the caller to re-resolve through
        the overlay's lookup; a sibling's citation is left alone. Anchors moved onto a twin are
        re-checked for staleness.
        """
        ctx = self._overlays.get(project)
        if ctx is None or not entered:
            return {}
        base = ctx.base
        moved = await self._nodes_in_paths(base, entered)
        if not moved:
            return {}
        views = sorted({project, *siblings})
        params = {"views": views}
        filt = "WHERE r.view IN $views AND r.retarget IS NULL"
        inbound = await self._edges_at(
            moved,
            f"MATCH (b:{NodeLabel.ENTITY} {{uid: u}})<-[r:{_REPOINT_OVL}]-(a) {filt} "
            "RETURN a.uid AS a, a.project_name AS ap, type(r) AS t, u AS b, b.project_name AS bp, "
            "r.view AS v, properties(r) AS props, a.citations AS cites",
            params,
        )
        outbound = await self._edges_at(
            moved,
            f"MATCH (a:{NodeLabel.ENTITY} {{uid: u}})-[r:{_REPOINT_OVL}]->(b) {filt} "
            "RETURN u AS a, a.project_name AS ap, type(r) AS t, b.uid AS b, b.project_name AS bp, "
            "r.view AS v, properties(r) AS props, b.citations AS cites",
            params,
        )
        old: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
        for r in (*inbound, *outbound):
            lt = (r["props"] or {}).get("link_type") or ""
            if lt == "citation" and r["v"] != project:
                continue  # a sibling's citation: its key is resolved through the sibling's lookup
            old[(r["a"], r["t"], r["b"], lt, r["v"])] = r
        if not old:
            return {}

        def twin(uid: str) -> str:
            return project + uid[len(base) :]

        twins = await self._existing_uids({twin(u) for u in moved})
        requeue: dict[str, list[str]] = {}
        new: list[dict[str, Any]] = []
        for (a, t, b, lt, v), r in old.items():
            if lt == "citation" and r["bp"] == project:
                requeue[b] = list(r["cites"] or [])
                continue
            na, nb = (twin(a) if a in moved else a), (twin(b) if b in moved else b)
            if (a in moved and na not in twins) or (b in moved and nb not in twins):
                continue  # the overlay removed what the edge reached: nothing to move it onto
            own = (a in moved or r["ap"] in views) and (b in moved or r["bp"] in views)
            props = {k: v for k, v in (r["props"] or {}).items() if k not in ("view", "retarget")}
            new.append({"t": base_type(t) if own else t, "a": na, "b": nb, "lt": lt, "v": v, "props": props})

        await self._write_edges_by_type(new, _repoint_merge_query)
        await self._write_edges_by_type(
            [{"t": t, "a": a, "b": b, "lt": lt, "v": v} for a, t, b, lt, v in old],
            lambda t: (
                f"UNWIND $rels AS e MATCH (a:{NodeLabel.ENTITY} {{uid: e.a}})-[r:{t}]->"
                f"(b:{NodeLabel.ENTITY} {{uid: e.b}}) "
                "WHERE r.view = e.v AND r.retarget IS NULL AND coalesce(r.link_type, '') = e.lt DELETE r"
            ),
        )
        anchored = {e["b"] for e in new if e["lt"] == "anchor" and e["b"] in twins}
        if anchored:
            await self.invalidate_stale_anchors(anchored)
        logger.debug(
            "Overlay '{}': re-pointed {} edge(s) onto twins, dropped {}, re-resolving {} citing entit(ies)",
            project,
            len(new),
            len(old) - len(new) - len(requeue),
            len(requeue),
        )
        return requeue

    async def repoint_overlay_edges_to_base(
        self, project: str, *, paths: Collection[str], siblings: Collection[str] = ()
    ) -> int:
        """Hand *project*'s own edges into its copies of *paths* -- files reverted to the base's
        content -- back to the base's copies (ADR-0057, plan PR9 C28 i). Returns how many moved.

        Called between the shadow-set removal and the delete of the overlay's copies. Each plain
        edge between a reverting node and one of the overlay's other files is deleted; the ones
        the overlay still owns are re-written onto the base copy as ``OVL_<T> {view}`` (R2):

        - into a reverting node, an edge owned by its source's file (the overlay's, which did not
          revert); a CONTAINS only from one of its Package twins, as Hook B's bridge (R3);
        - out of a reverting node, an edge owned by its target's file: a cross-file DEFINES, an
          INJECTED_INTO, a citation (identical bytes, so identical keys).

        The rest -- owned by the reverted file, now the base's -- are the retarget sweep's to
        derive. With no plain edge from another file left on it, a twin is deleted outright
        rather than kept as a zombie beside the base copy (``_batch_delete_entities``).

        *siblings* are the other overlays of the same checkout (see :meth:`repoint_overlay_edges`):
        a sibling's plain edge into a reverting twin is handed back the same way, as ``OVL_<T>``
        in the sibling's own view.
        """
        ctx = self._overlays.get(project)
        if ctx is None or not paths:
            return 0
        base = ctx.base
        nodes = await self._nodes_in_paths(project, paths)
        if not nodes:
            return 0
        params = {"w": project, "views": sorted({project, *siblings}), "paths": sorted(paths)}
        other = "WHERE x.project_name IN $views AND NOT (x.project_name = $w AND coalesce(x.file_path, '') IN $paths)"
        inbound = await self._edges_at(
            nodes,
            f"MATCH (n:{NodeLabel.ENTITY} {{uid: u}})<-[r:{_ANY_PLAIN}]-(x) {other} "
            f"RETURN x.uid AS a, type(r) AS t, u AS b, x.project_name AS xp, properties(r) AS props, "
            f"x:{NodeLabel.PACKAGE} AS pkg",
            params,
        )
        outbound = await self._edges_at(
            nodes,
            f"MATCH (n:{NodeLabel.ENTITY} {{uid: u}})-[r:{_ANY_PLAIN}]->(x) {other} "
            "RETURN u AS a, type(r) AS t, x.uid AS b, x.project_name AS xp, properties(r) AS props, false AS pkg",
            params,
        )
        if not inbound and not outbound:
            return 0

        def base_copy(uid: str) -> str:
            return base + uid[len(project) :]

        copies = await self._existing_uids({base_copy(u) for u in nodes})
        out_types = {*_RETARGET_OUT_TYPES, RelType.DOCUMENTS}
        new: list[dict[str, Any]] = []
        old: list[dict[str, Any]] = []
        for into, rows in ((True, inbound), (False, outbound)):
            for r in rows:
                props = dict(r["props"] or {})
                lt = props.get("link_type") or ""
                old.append({"t": r["t"], "a": r["a"], "b": r["b"], "lt": lt})
                citation = r["t"] == RelType.DOCUMENTS and lt == "citation"
                if into:
                    keep = (r["t"] == RelType.CONTAINS and r["pkg"]) or (
                        r["t"] not in (*_RETARGET_OUT_TYPES, RelType.CONTAINS) and not citation
                    )
                else:
                    keep = r["t"] in out_types and (r["t"] != RelType.DOCUMENTS or citation)
                end = r["b"] if into else r["a"]
                if not keep or base_copy(end) not in copies:
                    continue
                a, b = (r["a"], base_copy(end)) if into else (base_copy(end), r["b"])
                new.append({"t": overlay_type(r["t"]), "a": a, "b": b, "lt": lt, "v": r["xp"], "props": props})

        await self._write_edges_by_type(new, _repoint_merge_query)
        await self._write_edges_by_type(
            old,
            lambda t: (
                f"UNWIND $rels AS e MATCH (a:{NodeLabel.ENTITY} {{uid: e.a}})-[r:{t}]->"
                f"(b:{NodeLabel.ENTITY} {{uid: e.b}}) WHERE coalesce(r.link_type, '') = e.lt DELETE r"
            ),
        )
        logger.debug("Overlay '{}': handed {} edge(s) back to the base's copies", project, len(new))
        return len(new)

    async def retarget_overlay_edges(self, project: str, *, paths: Collection[str] | None = None) -> RetargetStats:
        """Make *project*'s retarget edges over *paths* (None: its whole shadow set) what the
        ownership rule says they are (ADR-0057, plan PR9 §1).

        A base edge whose owning file is visible in the overlay, with its other end in a shadowed
        file, is copied onto the overlay's twin of that end as ``OVL_<T> {view, retarget: true}``:

        - owned by its source (``_RETARGET_IN_TYPES``): a visible base source, a shadowed target
          with a twin -> ``(source)-[OVL_T]->(twin)``. Inferred IMPLEMENTS is never copied: it is
          derived from the Protocol's methods, which live in the shadowed file (R6);
        - owned by its target (``_RETARGET_OUT_TYPES``): a shadowed source with a twin, a visible
          target -> ``(twin)-[OVL_T]->(target)`` (C30);
        - a citation out of a shadowed document into a visible citing entity is re-resolved by its
          key through the overlay's citation lookup (C31, option b; R5): a retitled document
          answers to a different key, so a copy by identity would be a false citation. A target
          the base holds is left alone -- that would be a base-to-base overlay edge (Phase 2).

        Nothing owned by a shadowed file is ever copied out of it (C1): the overlay re-parsed
        that file and owns its edges. The existing retarget edges are read at every node of both
        projects in *paths*, in both directions -- a base endpoint that has just become shadowed
        included (R1) -- and diffed against the wanted set: what is no longer wanted is deleted,
        the rest merged with fresh facts. Never delete-all-then-rebuild, which would leave a window
        with no retarget at all.
        """
        overlay = await self._overlay_candidates(project)
        if overlay is None:
            return RetargetStats()
        plan = await self._retarget_plan(project, overlay, paths)
        return await self._retarget_apply(project, plan)

    async def _retarget_plan(
        self,
        project: str,
        overlay: tuple[OverlayContext, Mapping[str, bool]],
        paths: Collection[str] | None,
    ) -> _RetargetPlan:
        """The reads of :meth:`retarget_overlay_edges`: what it wants, and what exists."""
        ctx, shadow = overlay
        base = ctx.base
        scope = set(shadow) if paths is None else set(paths)
        if not scope:
            return _RetargetPlan({}, set())
        base_nodes = await self._nodes_in_paths(base, scope)
        own_nodes = await self._nodes_in_paths(project, scope)

        def twin(uid: str) -> str:
            return project + uid[len(base) :]

        hidden = {u for u, (fp, _, _) in base_nodes.items() if fp in shadow}
        visible = base_nodes.keys() - hidden
        wanted_twins = {twin(u) for u in hidden}
        twins: dict[str, str | None] = {u: h for u, (_, h, _) in own_nodes.items() if u in wanted_twins}
        if missing := wanted_twins - twins.keys():
            twins.update(await self._existing_uids(missing))
        with_twin = {u for u in hidden if twin(u) in twins}
        doc_labels = {NodeLabel.DOC_FILE.value, NodeLabel.DOC_SECTION.value, NodeLabel.NOTE.value}
        hidden_docs = {u for u in hidden if base_nodes[u][2] in doc_labels}

        params = {"b": base}
        filt = "WHERE x.project_name = $b AND coalesce(r.inferred, false) = false"
        rows = await self._edges_at(
            with_twin | visible,
            f"MATCH (y:{NodeLabel.ENTITY} {{uid: u}})<-[r:{_RETARGET_PLAIN}]-(x) {filt} "
            "RETURN x.uid AS a, x.file_path AS afp, type(r) AS t, u AS b, y.file_path AS bfp, "
            "properties(r) AS props",
            params,
        )
        rows += await self._edges_at(
            with_twin | hidden_docs | visible,
            f"MATCH (y:{NodeLabel.ENTITY} {{uid: u}})-[r:{_RETARGET_PLAIN}]->(x) {filt} "
            "RETURN u AS a, y.file_path AS afp, type(r) AS t, x.uid AS b, x.file_path AS bfp, "
            "properties(r) AS props",
            params,
        )
        # Every twin a row may land on that the seek above did not see (a twin outside *paths*).
        if paths is not None:
            ends = {r["a"] for r in rows if r["afp"] in shadow} | {r["b"] for r in rows if r["bfp"] in shadow}
            if extra := {twin(u) for u in ends} - twins.keys():
                twins.update(await self._existing_uids(extra))

        desired, citations = _retarget_desired(rows, shadow, twin, twins)
        if citations:
            desired.update(await self._retarget_citations(project, citations))

        existing: set[tuple[str, str, str, str]] = set()
        anchors = base_nodes.keys() | own_nodes.keys()
        ret = "r.view = $w AND r.retarget = true"
        for pattern in (
            (
                f"MATCH (n:{NodeLabel.ENTITY} {{uid: u}})<-[r:{_RETARGET_OVL}]-(o) WHERE {ret} "
                "RETURN o.uid AS a, type(r) AS t, u AS b, r.link_type AS lt"
            ),
            (
                f"MATCH (n:{NodeLabel.ENTITY} {{uid: u}})-[r:{_RETARGET_OVL}]->(o) WHERE {ret} "
                "RETURN u AS a, type(r) AS t, o.uid AS b, r.link_type AS lt"
            ),
        ):
            found = await self._edges_at(anchors, pattern, {"w": project})
            existing |= {(r["a"], r["t"], r["b"], r["lt"] or "") for r in found}
        return _RetargetPlan(desired, existing)

    async def _retarget_citations(
        self, project: str, citations: list[dict[str, Any]]
    ) -> dict[tuple[str, str, str, str], dict[str, Any]]:
        """Re-resolve the base's citations out of documents *project* shadows through its own
        citation lookup (C31, option b): ``{entity, citation}`` rows, keyed by the rendered key
        the base edge carries (R5) -- never every citation of the citing entity."""
        lookup = await self.build_citation_lookup(project)
        out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for c in citations:
            key = _citation_key(c["citation"])
            if key is None:
                continue
            target = _pick_citation_target(key, lookup)
            if target is None or target[0] in lookup.base_uids or target[0] == c["entity"]:
                continue
            out[(target[0], overlay_type(RelType.DOCUMENTS), c["entity"], "citation")] = {
                "link_type": "citation",
                "citation": _render_citation_key(key),
                "confidence": target[1],
            }
        return out

    async def _retarget_apply(self, project: str, plan: _RetargetPlan) -> RetargetStats:
        """The writes of :meth:`retarget_overlay_edges`: delete what is no longer wanted, merge
        the rest -- one statement per type and chunk, MERGE keyed so a rerun adds nothing."""
        stale = plan.existing - plan.desired.keys()
        await self._write_edges_by_type(
            [{"t": t, "a": a, "b": b, "lt": lt} for a, t, b, lt in stale],
            lambda t: (
                f"UNWIND $rels AS e MATCH (a:{NodeLabel.ENTITY} {{uid: e.a}})-[r:{t}]->"
                f"(b:{NodeLabel.ENTITY} {{uid: e.b}}) "
                "WHERE r.view = $w AND r.retarget = true AND coalesce(r.link_type, '') = e.lt DELETE r"
            ),
            w=project,
        )
        await self._write_edges_by_type(
            [{"t": t, "a": a, "b": b, "lt": lt, "props": props} for (a, t, b, lt), props in plan.desired.items()],
            _retarget_merge_query,
            w=project,
        )
        kept = len(plan.desired.keys() & plan.existing)
        stats = RetargetStats(created=len(plan.desired) - kept, deleted=len(stale), kept=kept)
        if stats.created or stats.deleted:
            logger.debug(
                "Overlay '{}': {} retarget edge(s) created, {} deleted, {} kept",
                project,
                stats.created,
                stats.deleted,
                stats.kept,
            )
        return stats

    async def get_base_raw_hashes(self, base: str, paths: Sequence[str] | None = None) -> dict[str, str | None]:
        """*base*'s shadow keys (ADR-0057): ``{file_path: raw_hash}`` from its file-level nodes and
        notes, for *paths* or -- with None -- for every file it holds, which doubles as its path
        list. A path the base lacks is absent; one it holds without a ``raw_hash`` yet maps to
        None, which an overlay reads as "differs".

        One statement per label, the label inline -- see ``_get_batch_file_prop``.
        """
        if paths is not None and not paths:
            return {}
        out: dict[str, str | None] = {}
        for label in (*FILE_HASH_LABELS, NodeLabel.NOTE):
            if paths is None:
                query = (
                    f"MATCH (n:{label} {{project_name: $b}}) WHERE n.file_path IS NOT NULL "
                    "RETURN n.file_path AS fp, n.raw_hash AS raw"
                )
            else:
                query = (
                    f"UNWIND $fps AS fp MATCH (n:{label} {{project_name: $b, file_path: fp}}) "
                    "RETURN n.file_path AS fp, n.raw_hash AS raw"
                )
            for r in await self.execute(query, {"b": base, "fps": list(paths or ())}):
                # A later label's null never erases an earlier one's hash (one file, two nodes).
                if r["raw"] is not None or out.get(r["fp"]) is None:
                    out[r["fp"]] = r["raw"]
        return out

    async def delete_project_data(self, project_name: str) -> None:
        """Delete all nodes belonging to a project, in batches of :data:`DELETE_BATCH_SIZE`.

        Each batch is its own auto-commit statement, label by label so it seeks the
        per-label ``project_name`` index, then one label-free sweep for anything carrying
        ``project_name`` under a label not listed. Every pass repeats until an existence
        probe comes back empty: what a ``DETACH DELETE`` reports having removed is not
        evidence (see :meth:`count_project_data`).

        The Project node goes last, so a delete interrupted half-way leaves the project
        listed, and running it again finishes the job instead of stranding nodes no
        ``atlas status`` names.
        """
        params = {"p": project_name}
        batches = 0
        not_project = f"NOT ('{NodeLabel.PROJECT}' IN labels(n))"
        # `IN labels(n)` rather than a `WHERE NOT n:Project` predicate: a label filter after
        # an inline-property match is order-sensitive on this engine and silently drops rows.
        matches = [
            *(f"MATCH (n:{label} {{project_name: $p}})" for label in _PROJECT_DELETE_LABELS),
            f"MATCH (n {{project_name: $p}}) WHERE {not_project}",
            f"MATCH (n:{NodeLabel.PROJECT} {{project_name: $p}})",
        ]
        for match in matches:
            while await self.execute(f"{match} RETURN 1 AS found LIMIT 1", params):
                await self.execute_write(f"{match} WITH n LIMIT {DELETE_BATCH_SIZE} DETACH DELETE n", params)
                batches += 1
                if batches % _DELETE_FREE_MEMORY_EVERY == 0:
                    await self.execute_write("FREE MEMORY")
        if batches:
            await self.execute_write("FREE MEMORY")

    async def update_project_metadata(self, project_name: str, **metadata: Any) -> None:
        """Update properties on the Project node."""
        uid = project_name
        set_clause = ", ".join(f"n.{k} = ${k}" for k in metadata)
        if not set_clause:
            return
        await self.execute_write(
            f"MATCH (n:{NodeLabel.PROJECT} {{uid: $uid}}) SET {set_clause}",
            {"uid": uid, **metadata},
        )

    async def set_overlay_state(
        self,
        project: str,
        *,
        mode: str,
        mode_reason: str,
        base_project: str | None,
        shadow_paths: Sequence[str] | None = None,
    ) -> None:
        """Record how *project* was indexed (ADR-0057): ``mode``, why, and the base it reads through.

        A ``None`` *base_project* removes the property, so a project rebuilt full stops naming
        the base it used to overlay. *shadow_paths* left ``None`` keeps the stored set;
        ``overlay_generation`` advances exactly when a given set differs from the stored one,
        which is what a reader's view cache keys on. Compared sorted, so the caller's order is
        not a change.
        """
        shadow = sorted(shadow_paths) if shadow_paths is not None else None
        await self.execute_write(
            f"MATCH (n:{NodeLabel.PROJECT} {{uid: $uid}}) "
            "WITH n, ($shadow IS NOT NULL AND coalesce(n.shadow_paths, []) <> $shadow) AS changed "
            "SET n.mode = $mode, n.mode_reason = $reason, n.base_project = $base, "
            "n.overlay_generation = CASE WHEN changed THEN coalesce(n.overlay_generation, 0) + 1 "
            "ELSE n.overlay_generation END, "
            "n.shadow_paths = CASE WHEN changed THEN $shadow ELSE n.shadow_paths END",
            {"uid": project, "mode": mode, "reason": mode_reason, "base": base_project, "shadow": shadow},
        )

    async def bump_content_epoch(self, projects: Sequence[str]) -> None:
        """Advance ``content_epoch`` once on each of *projects* -- once per AST flush that wrote it.

        The only coupling from a base project to the worktrees overlaying it (ADR-0057 §4): a
        worktree sees the epoch move and re-diffs against the base's ``raw_hash``. A missing
        epoch counts as 0.
        """
        if not projects:
            return
        await self.execute_write(
            f"UNWIND $projects AS p MATCH (n:{NodeLabel.PROJECT} {{uid: p}}) "
            "SET n.content_epoch = coalesce(n.content_epoch, 0) + 1",
            {"projects": list(projects)},
        )

    async def get_project_status(self, project_name: str | None = None) -> list[dict[str, Any]]:
        """Query Project nodes for status display.

        Without ``shadow_paths``: an overlay's can run to thousands of paths, and the one
        reader that needs them asks ``get_view_inputs`` (plan D10).
        """
        # `shadow_paths: null` keeps the list on the server; the null key is dropped here.
        if project_name:
            records = await self.execute(
                f"MATCH (n:{NodeLabel.PROJECT} {{uid: $uid}}) RETURN n {{.*, shadow_paths: null}} AS n",
                {"uid": project_name},
            )
        else:
            records = await self.execute(f"MATCH (n:{NodeLabel.PROJECT}) RETURN n {{.*, shadow_paths: null}} AS n")
        return [{"n": {k: v for k, v in r["n"].items() if k != "shadow_paths"}} for r in records]

    async def get_view_inputs(self, project: str) -> dict[str, Any] | None:
        """*project*'s overlay state and its base's epochs, in one read -- what an overlay View
        is built from (ADR-0057, plan D10/D11). None when *project* is unknown.

        Keys: ``mode``, ``mode_reason``, ``base_project``, ``shadow_paths`` (a list, never null),
        ``overlay_generation``, ``base_epoch_seen``, ``base_generation_seen``, and the base's
        ``base_content_epoch`` / ``base_generation`` (null without a base).
        """
        records = await self.execute(
            f"MATCH (w:{NodeLabel.PROJECT} {{uid: $uid}}) "
            f"OPTIONAL MATCH (b:{NodeLabel.PROJECT}) WHERE b.uid = w.base_project "
            "RETURN w.mode AS mode, w.mode_reason AS mode_reason, w.base_project AS base_project, "
            "coalesce(w.shadow_paths, []) AS shadow_paths, w.overlay_generation AS overlay_generation, "
            "w.base_epoch_seen AS base_epoch_seen, w.base_generation_seen AS base_generation_seen, "
            "b.content_epoch AS base_content_epoch, b.base_generation AS base_generation",
            {"uid": project},
        )
        return dict(records[0]) if records else None

    async def get_project_git_hash(self, project_name: str) -> str | None:
        """Read stored git_hash from the Project node."""
        records = await self.execute(
            f"MATCH (n:{NodeLabel.PROJECT} {{uid: $uid}}) RETURN n.git_hash AS git_hash",
            {"uid": project_name},
        )
        if not records or records[0]["git_hash"] is None:
            return None
        return records[0]["git_hash"]

    async def get_project_extraction_key(self, project_name: str) -> str | None:
        """Read the stored ``extraction_key`` from the Project node.

        The enumeration half of the ATL-152 gate: ``_decide_delta_mode`` compares this
        against ``settings.extraction_key`` and enumerates everything when they differ,
        because ``file_hash`` is only ever consulted for a file the run already published.
        ``None`` (never indexed, or indexed before the key existed) reads as "differs",
        which is what makes the first run after the upgrade re-check the whole project.
        """
        records = await self.execute(
            f"MATCH (n:{NodeLabel.PROJECT} {{uid: $uid}}) RETURN n.extraction_key AS key",
            {"uid": project_name},
        )
        if not records:
            return None
        return records[0]["key"]

    async def get_project_file_paths(self, project_name: str) -> set[str]:
        """Return all distinct file_paths indexed for a project.

        Includes Package nodes (from ``__init__.py``) so delta detection
        doesn't treat them as newly added on every re-index.
        """
        # Reference-counted stubs are excluded even though they now carry a file_path:
        # theirs names a file this project *mentions*, not one it indexed. Counting it
        # here would make every referenced data file look like a source file that had
        # since been deleted — inflating the delta ratio and publishing a `deleted`
        # FileChanged that DETACH DELETEs the node on every delta index.
        #
        # One indexed statement per label rather than one label-free MATCH: unlabelled
        # this planned as a whole-graph ScanAll (~66k nodes visited to return a few
        # hundred paths), twice per project at index start. The label list is derived
        # from _ENTITY_LABELS so a new label joins automatically -- omitting one here
        # makes its files look deleted and publishes a `deleted` FileChanged.
        paths: set[str] = set()
        for label in _INDEXED_FILE_LABELS:
            records = await self.execute(
                f"MATCH (n:{label} {{project_name: $p}}) RETURN DISTINCT n.file_path AS fp",
                {"p": project_name},
            )
            paths.update(r["fp"] for r in records if r["fp"])
        return paths

    async def count_entities(self, project_name: str) -> int:
        """Count all entity nodes (Module, TypeDef, Callable, Value, Package) for a project."""
        records = await self.execute(
            "MATCH (n {project_name: $project_name}) "
            f"WHERE n:{NodeLabel.MODULE} OR n:{NodeLabel.TYPE_DEF} OR n:{NodeLabel.CALLABLE} "
            f"OR n:{NodeLabel.VALUE} OR n:{NodeLabel.PACKAGE} "
            "RETURN count(n) AS cnt",
            {"project_name": project_name},
        )
        return records[0]["cnt"] if records else 0

    async def count_project_data(self, project_name: str) -> list[dict[str, Any]]:
        """What a destructive run on *project_name* would remove, counted before it starts.

        ADR-0042 decision 2: an operation on the destruction axis states its own blast
        radius first, and one that cannot describe it aborts rather than proceed on an
        estimate -- the failure it prevents is unrecoverable and metered. It has to be
        its own read: ``DETACH DELETE n RETURN count(n)`` answers 0, because the rows
        are gone before the aggregate runs (the same trap noted on
        :meth:`gc_orphaned_embed_chunks`).

        One row per project in scope -- the exact name plus every ``{project_name}/``
        child -- because the two destructive calls reach that set by different routes:
        a monorepo reset calls :meth:`delete_project_data` once per prefixed
        sub-project, while :meth:`clear_embeddings` matches name-or-prefix in a single
        call. The caller knows which of those it is about to run and renders the rows
        that apply; one merged number would over-report for the other.

        ``relationships`` counts every edge with at least one endpoint in that project,
        which is exactly what ``DETACH DELETE`` removes -- including the cross-project
        DEPENDS_ON/IMPORTS edges that re-indexing the target alone will not rebuild. An
        edge between two in-scope projects therefore appears in both rows: render the
        rows, never sum that column.
        """
        params = {"project": project_name, "prefix": f"{project_name}/"}
        # Label-free, matching delete_project_data's own `MATCH (n {project_name: $p})`.
        # Enumerating labels here would UNDER-report the moment a label is added to the
        # writer and not to this list -- the one failure this read exists to prevent.
        # It is not the slower choice either: the prefix half is STARTS WITH, which
        # Memgraph plans as ScanAll even with a label and a (project_name) index.
        #
        # `'EmbedChunk' IN labels(n)` as an expression rather than a `WHERE n:EmbedChunk`
        # predicate: a post-hoc label filter after an inline-property match is
        # order-sensitive on this engine and silently drops rows.
        rows = await self.execute(
            "MATCH (n) WHERE n.project_name = $project OR n.project_name STARTS WITH $prefix "
            "RETURN n.project_name AS name, count(n) AS nodes, "
            f"sum(CASE WHEN n.embedding IS NOT NULL AND NOT ('{NodeLabel.EMBED_CHUNK}' IN labels(n)) "
            "THEN 1 ELSE 0 END) AS embedded_nodes, "
            f"sum(CASE WHEN '{NodeLabel.EMBED_CHUNK}' IN labels(n) THEN 1 ELSE 0 END) AS embed_chunks",
            params,
        )
        # A second statement rather than an OPTIONAL MATCH folded into the first:
        # expanding edges off the node match multiplies every node row by its degree,
        # and the node counts above would be wrong by a factor nobody would notice.
        # UNWIND both endpoints so an edge that LEAVES the project is still reported by
        # the project it leaves; WITH DISTINCT collapses the double entry an internal
        # edge produces, so each edge is counted once per project it touches.
        edge_rows = await self.execute(
            "MATCH (a)-[r]->(b) "
            "WHERE a.project_name = $project OR a.project_name STARTS WITH $prefix "
            "OR b.project_name = $project OR b.project_name STARTS WITH $prefix "
            "UNWIND [a.project_name, b.project_name] AS name "
            "WITH DISTINCT name, r "
            "WHERE name = $project OR name STARTS WITH $prefix "
            "RETURN name, count(r) AS relationships",
            params,
        )
        rels = {r["name"]: r["relationships"] for r in edge_rows}
        return _project_data_rows(
            [
                {
                    "name": r["name"],
                    "nodes": r["nodes"],
                    "relationships": rels.get(r["name"], 0),
                    "embedded_nodes": r["embedded_nodes"],
                    "embed_chunks": r["embed_chunks"],
                }
                for r in rows
            ],
            project_name,
        )

    # -- Import resolution helpers ---------------------------------------------

    async def resolve_imports(  # noqa: PLR0912, PLR0915
        self,
        project_name: str,
        import_rels: list[ParsedRelationship],
    ) -> ReplayableRels:
        """Resolve IMPORTS relationships after all files in a batch have been upserted.

        Classifies each import as internal (target exists in graph) or external
        (no match → create ExternalPackage/ExternalSymbol stubs), then creates
        IMPORTS edges for both.

        Every rel whose exact dotted name matched nothing comes back as a
        ``stale_candidate``: it is either genuinely external, or an in-project
        target that had not been upserted yet, and nothing here can tell those
        apart. Both cases resolve to *something* — a stub, or the dotted-prefix
        fallback below — so a replay would rewrite edges either way, which is why
        none of them go in ``unresolved``.
        """
        if not import_rels:
            return ReplayableRels()

        # 1. Query all internal entity qualified_name → uid.
        #    Every referenced-not-defined label is excluded: their
        #    qualified_names live in synthetic namespaces (ext/, res/) that an
        #    import must never resolve into.
        # One indexed statement per label: unlabelled this planned as a whole-graph
        # ScanAll (~66k nodes visited to return ~24k) on every flush. Splitting also
        # removes the primary_label_expr round trip -- each statement already knows
        # its label, which is exactly the value `lbl` was being read back for.
        records = []
        for label in _IMPORT_TARGET_LABELS:
            rows = await self.execute(
                f"MATCH (n:{label} {{project_name: $p}}) "
                "RETURN n.qualified_name AS qn, n.uid AS uid, n.file_path AS fp",
                {"p": project_name},
            )
            records.extend({**r, "lbl": label.value} for r in rows)
        overlay = await self._overlay_candidates(project_name)
        base_uids: set[str] = set()
        # Base targets in a file this run is about to parse into the overlay (C28 ii).
        pending_uids: set[str] = set()
        if overlay is not None:
            # The base's targets after the overlay's own, outside the shadow set, and never one
            # whose qualified name the overlay holds itself (ADR-0057, plan PR8a).
            own_qns = {r["qn"] for r in records}
            for label in _IMPORT_TARGET_LABELS:
                rows = await self.execute(
                    f"MATCH (n:{label} {{project_name: $p}}) "
                    "RETURN n.qualified_name AS qn, n.uid AS uid, n.file_path AS fp",
                    {"p": overlay[0].base},
                )
                kept = [r for r in rows if r["fp"] not in overlay[1] and r["qn"] not in own_qns]
                records.extend({**r, "lbl": label.value} for r in kept)
                base_uids.update(r["uid"] for r in kept)
                pending_uids.update(r["uid"] for r in kept if r["fp"] in overlay[0].pending)
        internal_map: dict[str, str] = {}
        py_importers: set[str] = set()  # uids of Python-file entities (prefix fallback is Python-only)
        # uid -> label, so the IMPORTS write can match on a label-property index
        # instead of scanning. Read from the graph rather than guessed: an importer
        # is a Module in every language observed, but labelling by assumption is
        # what once dropped every module-scope CALLS edge with no error at all.
        # A uid missing here is safe — `_write_labelled_edges` falls back to the
        # unlabelled form for its group.
        #
        # The label must be the node's own, not the :Entity marker every node also
        # carries, so this reads `primary_label_expr` rather than `labels(n)[0]`.
        # Memgraph returns labels in write order, so `[0]` happens to be right for
        # nodes written primary-label-first and silently wrong for any that are
        # not -- and here "wrong" means a group matched on `:Entity` instead of the
        # real label. That still writes the edge (the marker is on the node too),
        # but it gives back the whole-graph scan this grouping exists to avoid.
        uid_label: dict[str, str] = {}
        for r in records:
            internal_map[r["qn"]] = r["uid"]
            uid_label[r["uid"]] = r["lbl"]
            if (r["fp"] or "").endswith((".py", ".pyi")):
                py_importers.add(r["uid"])
        # Consulted only when the exact match misses; empty unless the project holds
        # Salesforce-namespaced nodes. One extra pass over `records` rather than a branch
        # inside the loop above, so both backends can share one builder.
        folded_map = build_case_folded_map((r["qn"], r["uid"]) for r in records)

        # 2. Classify imports as internal or external
        import_edges: list[dict[str, Any]] = []  # [{from_uid, to_uid, type_only?}]
        ext_packages: dict[tuple[str, str], dict[str, str]] = {}  # (ecosystem, top_level) → node props
        ext_symbols: dict[tuple[str, str], dict[str, str]] = {}  # (ecosystem, dotted_path) → node props
        inexact: list[ParsedRelationship] = []
        deferred: list[ParsedRelationship] = []

        for rel in import_rels:
            to_name = rel.to_name
            from_uid = rel.from_qualified_name  # already project-prefixed uid
            is_type_only = rel.properties.get("type_only", False)

            # Internal match — exact first; for Python importers, fall back to
            # progressively shorter dotted prefixes (imports of re-exported or
            # non-entity names resolve to the closest containing module/package).
            # The fallback is Python-only per S2: in other languages, dotted
            # import paths (java.util.List, System.Collections.Generic) live in
            # a different namespace than path-derived qualified_names, so a
            # prefix hit there would misclassify an external import as internal.
            target_uid = internal_map.get(to_name) or resolve_component_alias(to_name, internal_map, folded_map)
            if target_uid is None:
                # Retry later: the name may belong to a module this run has not
                # upserted yet. The prefix fallback below hides that — it lands
                # on the root Package, which looks like a resolved import and is
                # useless for the import-match strategy in _resolve_one_call.
                inexact.append(rel)
                # A Salesforce-namespaced target may still match case-insensitively.
                # This stays AFTER `inexact.append` deliberately: a folded match is a
                # guess a later batch could improve on, so the rel must remain
                # replayable and the docstring's "every rel whose exact dotted name
                # matched nothing comes back" stays literally true.
                target_uid = folded_map.get(to_name.lower())
                if target_uid is None and from_uid in py_importers:
                    prefix = to_name
                    while target_uid is None and "." in prefix:
                        prefix = prefix.rsplit(".", 1)[0]
                        target_uid = internal_map.get(prefix)
            if target_uid is not None and target_uid in pending_uids:
                # An overlay's base target this run is about to replace (C28 ii): retried at the
                # next flush rather than linked -- and never by the prefix fallback, whose guess
                # a later, better answer would not remove (ATL-204).
                if inexact and inexact[-1] is rel:
                    inexact.pop()
                deferred.append(rel)
                continue
            if target_uid is not None:
                edge: dict[str, Any] = {"from_uid": from_uid, "to_uid": target_uid}
                if is_type_only:
                    edge["type_only"] = True
                import_edges.append(edge)
                continue

            # External import — derive top-level package. A parser that marked the name
            # atomic (a container image reference) has already given us the package name;
            # see schema.IMPORT_ATOMIC_NAME for why that is a parser's call and not ours.
            top_level = to_name if rel.properties.get(IMPORT_ATOMIC_NAME) else to_name.split(".")[0]
            if not top_level:
                logger.debug("Skipping malformed import name {!r} from {}", to_name, from_uid)
                continue
            # The ecosystem is part of the identity (ATL-194). `redis` the Python client
            # and `redis` the server image are unrelated artifacts with unrelated versions,
            # and one node could hold only one of their answers. Anything reaching here
            # without the property is pre-ATL-194 parser output being replayed; `unknown`
            # keeps it addressable rather than dropping it.
            ecosystem = rel.properties.get(IMPORT_ECOSYSTEM) or ECOSYSTEM_UNKNOWN
            pkg_qn = external_qualified_name(ecosystem, top_level)
            pkg_uid = f"{project_name}:{pkg_qn}"
            pkg_key = (ecosystem, top_level)

            if pkg_key not in ext_packages:
                ext_packages[pkg_key] = {
                    "uid": pkg_uid,
                    "project_name": project_name,
                    "name": top_level,
                    "qualified_name": pkg_qn,
                    "ecosystem": ecosystem,
                }

            if to_name == top_level:
                # Bare package import (e.g. `import os`) → point to ExternalPackage
                edge = {"from_uid": from_uid, "to_uid": pkg_uid}
                if is_type_only:
                    edge["type_only"] = True
                import_edges.append(edge)
                uid_label[pkg_uid] = NodeLabel.EXTERNAL_PACKAGE
            else:
                # Symbol import (e.g. `from loguru import logger`) → ExternalSymbol
                sym_qn = external_qualified_name(ecosystem, to_name)
                sym_uid = f"{project_name}:{sym_qn}"
                sym_name = to_name.rsplit(".", 1)[-1]
                if (ecosystem, to_name) not in ext_symbols:
                    ext_symbols[(ecosystem, to_name)] = {
                        "uid": sym_uid,
                        "project_name": project_name,
                        "name": sym_name,
                        "qualified_name": sym_qn,
                        "package": top_level,
                        "ecosystem": ecosystem,
                        "pkg_uid": pkg_uid,
                    }
                edge = {"from_uid": from_uid, "to_uid": sym_uid}
                if is_type_only:
                    edge["type_only"] = True
                import_edges.append(edge)
                uid_label[sym_uid] = NodeLabel.EXTERNAL_SYMBOL

        if overlay is not None:
            await self._reuse_base_stubs(overlay[0].base, ext_packages, ext_symbols, import_edges, uid_label, base_uids)

        # 3. MERGE ExternalPackage nodes
        if ext_packages:
            await self.execute_write(
                f"UNWIND $packages AS pkg "
                f"MERGE (n:{NodeLabel.EXTERNAL_PACKAGE}:{NodeLabel.ENTITY} {{uid: pkg.uid}}) "
                f"ON CREATE SET n.project_name = pkg.project_name, n.name = pkg.name, "
                f"n.qualified_name = pkg.qualified_name "
                f"SET n.ecosystem = pkg.ecosystem",
                {"packages": list(ext_packages.values())},
            )

        # 4. MERGE ExternalSymbol nodes
        if ext_symbols:
            await self.execute_write(
                f"UNWIND $symbols AS sym "
                f"MERGE (n:{NodeLabel.EXTERNAL_SYMBOL}:{NodeLabel.ENTITY} {{uid: sym.uid}}) "
                f"ON CREATE SET n.project_name = sym.project_name, n.name = sym.name, "
                f"n.qualified_name = sym.qualified_name, n.package = sym.package "
                f"SET n.ecosystem = sym.ecosystem",
                {"symbols": list(ext_symbols.values())},
            )

        # 5. CONTAINS edges (ExternalPackage → ExternalSymbol)
        contains_edges = [
            {"pkg_uid": sym["pkg_uid"], "sym_uid": sym["uid"]}
            for sym in ext_symbols.values()
            if sym["pkg_uid"] not in base_uids
        ]
        base_contains = [
            {"pkg_uid": sym["pkg_uid"], "sym_uid": sym["uid"]}
            for sym in ext_symbols.values()
            if sym["pkg_uid"] in base_uids
        ]
        if contains_edges:
            await self.execute_write(
                f"UNWIND $edges AS e "
                f"MATCH (p:{NodeLabel.EXTERNAL_PACKAGE} {{uid: e.pkg_uid}}), "
                f"(s:{NodeLabel.EXTERNAL_SYMBOL} {{uid: e.sym_uid}}) "
                f"MERGE (p)-[:{RelType.CONTAINS}]->(s)",
                {"edges": contains_edges},
            )
        if base_contains:
            # A symbol the overlay minted under a package only its base holds.
            await self.execute_write(
                f"UNWIND $edges AS e "
                f"MATCH (p:{NodeLabel.EXTERNAL_PACKAGE} {{uid: e.pkg_uid}}), "
                f"(s:{NodeLabel.EXTERNAL_SYMBOL} {{uid: e.sym_uid}}) "
                f"MERGE (p)-[:{overlay_type(RelType.CONTAINS)} {{view: $v}}]->(s)",
                {"edges": base_contains, "v": project_name},
            )

        # 6. IMPORTS edges (both internal and external targets)
        #    Split into type_only and normal for efficient batching
        if base_uids:
            await self._write_overlay_imports(
                project_name, [e for e in import_edges if e["to_uid"] in base_uids], uid_label
            )
            import_edges = [e for e in import_edges if e["to_uid"] not in base_uids]
        normal_edges = [e for e in import_edges if not e.get("type_only")]
        type_only_edges = [e for e in import_edges if e.get("type_only")]

        if normal_edges:
            await self._write_labelled_edges(
                normal_edges,
                uid_label,
                lambda a, b: (
                    f"UNWIND $rels AS r "
                    f"MATCH (a{a} {{uid: r.from_uid}}), (b{b} {{uid: r.to_uid}}) "
                    f"MERGE (a)-[:{RelType.IMPORTS}]->(b)"
                ),
            )
        if type_only_edges:
            await self._write_labelled_edges(
                type_only_edges,
                uid_label,
                lambda a, b: (
                    f"UNWIND $rels AS r "
                    f"MATCH (a{a} {{uid: r.from_uid}}), (b{b} {{uid: r.to_uid}}) "
                    f"MERGE (a)-[e:{RelType.IMPORTS}]->(b) ON CREATE SET e.type_only = true"
                ),
            )

        logger.debug(
            "Resolved {} imports ({} packages, {} symbols created, {} inexact)",
            len(import_rels),
            len(ext_packages),
            len(ext_symbols),
            len(inexact),
        )
        return ReplayableRels(unresolved=deferred, stale_candidates=inexact)

    async def _reuse_base_stubs(
        self,
        base: str,
        ext_packages: dict[tuple[str, str], dict[str, str]],
        ext_symbols: dict[tuple[str, str], dict[str, str]],
        import_edges: list[dict[str, Any]],
        uid_label: dict[str, str],
        base_uids: set[str],
    ) -> None:
        """Point an overlay's external imports at its base's stubs where the base has them
        (ADR-0057, plan PR8a), so the overlay mints an ExternalPackage/ExternalSymbol only for
        a name its base never imported.

        The overlay's own stub, when it already holds one, wins -- its rows come first. A stub
        taken from the base leaves *ext_packages*/*ext_symbols* (nothing to MERGE), its uid
        joins *base_uids*, and every import edge and minted symbol's ``pkg_uid`` naming the
        overlay's would-be uid is rewritten to it in place.
        """
        remap: dict[str, str] = {}
        for label, stubs in ((NodeLabel.EXTERNAL_PACKAGE, ext_packages), (NodeLabel.EXTERNAL_SYMBOL, ext_symbols)):
            if not stubs:
                continue
            in_base = {s["uid"]: f"{base}:{s['qualified_name']}" for s in stubs.values()}
            rows = await self.execute(
                f"UNWIND $uids AS u MATCH (n:{label} {{uid: u}}) RETURN n.uid AS uid",
                {"uids": sorted({*in_base, *in_base.values()})},
            )
            found = {r["uid"] for r in rows}
            for key, stub in list(stubs.items()):
                base_uid = in_base[stub["uid"]]
                if stub["uid"] not in found and base_uid in found:
                    remap[stub["uid"]] = base_uid
                    uid_label[base_uid] = label
                    base_uids.add(base_uid)
                    del stubs[key]
        for sym in ext_symbols.values():
            sym["pkg_uid"] = remap.get(sym["pkg_uid"], sym["pkg_uid"])
        for edge in import_edges:
            edge["to_uid"] = remap.get(edge["to_uid"], edge["to_uid"])

    async def _write_overlay_imports(
        self, project_name: str, edges: list[dict[str, Any]], uid_label: Mapping[str, str]
    ) -> None:
        """An overlay's imports of base targets, as ``OVL_IMPORTS {view}`` (``type_only`` kept)."""
        ovl = overlay_type(RelType.IMPORTS)
        for type_only, on_create in ((False, ""), (True, " ON CREATE SET e.type_only = true")):
            group = [e for e in edges if bool(e.get("type_only")) is type_only]
            if not group:
                continue
            await self._write_labelled_edges(
                group,
                uid_label,
                lambda a, b, on_create=on_create: (
                    f"UNWIND $rels AS r "
                    f"MATCH (a{a} {{uid: r.from_uid}}), (b{b} {{uid: r.to_uid}}) "
                    f"MERGE (a)-[e:{ovl} {{view: $v}}]->(b){on_create}"
                ),
                params={"v": project_name},
            )

    async def resolve_config_refs(self, project_name: str, ref_rels: list[ParsedRelationship]) -> None:
        """MERGE EnvVar/ResourceFile nodes and their READS_ENV/REFERENCES_FILE edges.

        Runs post-batch for the same reason ``resolve_imports`` does: the target
        node does not exist until this call creates it.

        Node properties come from :func:`_plan_config_refs`'s four-key allowlist
        and edges are written bare — see the module-level "capture NAMES, never
        VALUES" invariant above.  ``MERGE ... ON CREATE SET`` (never a bare
        ``SET``) means a re-resolve of an existing node cannot overwrite it
        either.
        """
        if not ref_rels:
            return

        plan = _plan_config_refs(project_name, ref_rels)
        base_files: set[str] = set()
        if (ctx := self._overlays.get(project_name)) is not None and plan.file_nodes:
            base_files = await self._reuse_base_resource_files(ctx, plan)

        for label, nodes in (
            (NodeLabel.ENV_VAR, plan.env_nodes),
            (NodeLabel.RESOURCE_FILE, plan.file_nodes),
        ):
            if not nodes:
                continue
            await self.execute_write(
                f"UNWIND $nodes AS n "
                f"MERGE (x:{label}:{NodeLabel.ENTITY} {{uid: n.uid}}) "
                f"ON CREATE SET x.project_name = n.project_name, x.name = n.name, "
                f"x.qualified_name = n.qualified_name "
                # Unconditional, unlike the rest, so nodes created before file_path was
                # planned self-heal on the next resolve instead of needing a migration.
                # Safe for EnvVar, whose node dicts carry no such key: a missing map key
                # is null in Cypher and SET to null is a no-op.
                f"SET x.file_path = n.file_path",
                {"nodes": list(nodes.values())},
            )

        for rel_type in (RelType.READS_ENV, RelType.REFERENCES_FILE):
            edges = [{"from_uid": f, "to_uid": t} for f, t, rt in plan.edges if rt == rel_type.value]
            if not edges:
                continue
            if rel_type == RelType.READS_ENV and project_name in self._overlays:
                # An EnvVar belongs to `_global`, which an overlay treats like a base: the edge
                # is the overlay's own, so its view names it (ADR-0057, plan C3).
                await self.execute_write(
                    f"UNWIND $rels AS r "
                    f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}), (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
                    f"MERGE (a)-[:{overlay_type(rel_type)} {{view: $v}}]->(b)",
                    {"rels": edges, "v": project_name},
                )
                continue
            into_base = [e for e in edges if e["to_uid"] in base_files]
            if into_base:
                # An overlay's reference to a file its base already references: the base's
                # ResourceFile, reached by the overlay's own OVL_ edge (ADR-0057, plan PR8b).
                edges = [e for e in edges if e["to_uid"] not in base_files]
                await self.execute_write(
                    f"UNWIND $rels AS r "
                    f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}), (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
                    f"MERGE (a)-[:{overlay_type(rel_type)} {{view: $v}}]->(b)",
                    {"rels": into_base, "v": project_name},
                )
            if not edges:
                continue
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}), (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
                f"MERGE (a)-[:{rel_type}]->(b)",
                {"rels": edges},
            )

        logger.debug(
            "Resolved {} config refs ({} env vars, {} resource files)",
            len(ref_rels),
            len(plan.env_nodes),
            len(plan.file_nodes),
        )

    async def _reuse_base_resource_files(self, ctx: OverlayContext, plan: _ConfigRefPlan) -> set[str]:
        """Point an overlay's file references at its base's ResourceFile where the base has one
        (ADR-0057, plan PR8b), as ``_reuse_base_stubs`` does for external imports: the overlay
        mints ``W:res/<path>`` only for a path its base never referenced.

        Its own node, when it already holds one, wins. A ResourceFile is a reference node, so the
        shadow set never hides it (D4). The reused nodes leave ``plan.file_nodes`` and the plan's
        edges are re-pointed in place; returns their uids.
        """
        in_base = {uid: resource_file_uid(ctx.base, node["file_path"]) for uid, node in plan.file_nodes.items()}
        rows = await self.execute(
            f"UNWIND $uids AS u MATCH (n:{NodeLabel.RESOURCE_FILE} {{uid: u}}) RETURN n.uid AS uid",
            {"uids": sorted({*in_base, *in_base.values()})},
        )
        found = {r["uid"] for r in rows}
        remap = {own: base for own, base in in_base.items() if own not in found and base in found}
        for own in remap:
            del plan.file_nodes[own]
        plan.edges[:] = [(f, remap.get(t, t), rt) for f, t, rt in plan.edges]
        return set(remap.values())

    async def gc_orphaned_reference_nodes(self) -> int:
        """Delete EnvVar/ResourceFile nodes that nothing points at any more.

        These labels are reference-counted: they exist only because some entity
        referenced them, and they receive no structural edges, so incoming-edge
        count *is* the reference count (see schema._REFERENCE_COUNTED_LABELS).
        ``_recreate_batch_relationships`` drops every outgoing edge of a
        reparsed file's entities before recreating them, so the last reference
        vanishing from source is exactly the last incoming edge vanishing here.

        Must run *after* the batch's ``resolve_config_refs``, never between the
        edge-delete and the recreate — in that window a still-referenced node has
        zero edges.

        The ``project_name IS NOT NULL`` predicate is not a filter, it is an index
        hint. The schema registers no label-ONLY indices, so a bare ``MATCH (n:EnvVar)``
        cannot be index-driven and Memgraph planned ``ScanAll -> Filter(:EnvVar)``,
        evaluating the pattern filter once per node in the whole graph — twice per
        flush. Every entity label carries an existence constraint on ``project_name``
        (schema.EXISTENCE_CONSTRAINTS), so the predicate is a tautology no committed
        node can fail, but it lets the planner use the ``(project_name)`` index. This
        docstring previously claimed the scan was already label-indexed; it was not.

        ``inDegree(n) = 0`` rather than ``NOT ()-[]->(n)``, which means the same thing:
        depending on the graph's size and indices, Memgraph may plan the pattern from its
        anonymous end, a ``ScanAll`` per candidate. On a 572k-node graph that was 86M node
        visits and 28s per flush, against about 1ms for the degree lookup. A small test graph
        gets the good plan, so the cost does not show there.
        """
        total = 0
        for label in sorted(_REFERENCE_COUNTED_LABELS, key=lambda lbl: lbl.value):
            records = await self.execute(
                f"MATCH (n:{label}) WHERE n.project_name IS NOT NULL AND inDegree(n) = 0 RETURN n.uid AS uid"
            )
            uids = [r["uid"] for r in records if r["uid"]]
            if not uids:
                continue
            await self.execute_write(
                f"UNWIND $uids AS uid MATCH (n:{label} {{uid: uid}}) DETACH DELETE n",
                {"uids": uids},
            )
            total += len(uids)
        if total:
            logger.debug("GC swept {} orphaned reference node(s)", total)
        return total

    async def resolve_calls(
        self,
        project_name: str,
        call_rels: list[ParsedRelationship],
        *,
        lookup: _CallLookup | None = None,
        name_to_typedefs: dict[str, list[tuple[str, str]]] | None = None,
        test_patterns: Sequence[str] | None = None,
    ) -> ReplayableRels:
        """Resolve CALLS relationships after all files in a batch have been upserted.

        Each call rel has a bare name (e.g. ``"some_func"``) as ``to_name``.
        Resolution strategy (in priority order):
        1. **Import match** — caller's module imports something with that name.
        2. **Same-class sibling** — if caller is a method, check siblings in same TypeDef.
        3. **Same-file match** — any Callable with that name in the same file.
        4. **Project-wide match** — every Callable with that name.
        5. **Constructor call** — bare_name is a class name; resolves to its `__init__`(s).
        6. **Unresolved** — skip silently (builtins, dynamic calls).

        Every created edge is tagged ``confidence`` (``"resolved"`` for a single
        candidate, ``"ambiguous"`` when strategy 4/5 matched more than one — see
        ADR-0014) and ``strategy`` (``"import"|"sibling"|"same_file"|"project_unique"|
        "project_wide"|"constructor"``), plus three properties amending ADR-0014:
        ``candidate_count`` (how many targets the winning strategy returned),
        ``from_test`` (the caller lives in test code), and the numeric ``weight``
        derived from those two by :func:`_call_edge_weight`.

        *test_patterns* overrides the glob patterns behind ``from_test``;
        ``None`` uses ``SearchSettings``' defaults. A caller whose uid is absent
        from the lookup (not yet upserted, or a NULL file_path) has no path to
        match and is treated as non-test.

        Returns every rel whose answer could still change: the ones that matched
        nothing, plus the ones a project-wide strategy answered — see
        ``_FILE_LOCAL_STRATEGIES`` for why those two are the same problem, and
        ``ASTConsumer._retry_rels`` for what replays them.
        """
        if not call_rels:
            return ReplayableRels()

        lookup, name_to_typedefs = await self._resolution_inputs(project_name, lookup, name_to_typedefs)

        # Resolve each call. Several call sites can produce the same (from,to)
        # pair; _combine_call_edge_facts decides what the single stored edge says.
        patterns = list(_DEFAULT_TEST_PATTERNS if test_patterns is None else test_patterns)
        test_callables = _test_callable_uids(lookup, patterns)
        caller_is_test: dict[str, bool] = {}
        edges: dict[tuple[str, str], _CallEdgeFacts] = {}
        resolved = 0
        ambiguous = 0
        replay = ReplayableRels()
        for rel in call_rels:
            result = _resolve_one_call(project_name, rel, lookup, name_to_typedefs, test_callables)
            if result is None:
                replay.unresolved.append(rel)
                continue
            candidate_uids, strategy = result
            if lookup.pending_uids and not lookup.pending_uids.isdisjoint(candidate_uids):
                # An overlay's base candidate this run is about to replace (C28 ii): retried at
                # the next flush, by which time its own copy exists and the base's is hidden.
                replay.unresolved.append(rel)
                continue
            if strategy not in _FILE_LOCAL_STRATEGIES:
                replay.stale_candidates.append(rel)
            # A lone candidate is not enough on its own: an unverified receiver yields
            # exactly one name match and still cannot be trusted, so candidate_count 1
            # with confidence "ambiguous" is a real and informative combination.
            confidence = (
                "resolved" if len(candidate_uids) == 1 and strategy not in _UNVERIFIED_STRATEGIES else "ambiguous"
            )
            if confidence == "resolved":
                resolved += 1
            else:
                ambiguous += 1
            caller_uid = rel.from_qualified_name
            from_test = caller_is_test.get(caller_uid)
            if from_test is None:
                caller_name, caller_fp = lookup.uid_to_info.get(caller_uid, ("", ""))
                from_test = matches_test_pattern(caller_fp, caller_name, patterns)
                caller_is_test[caller_uid] = from_test
            site_line = rel.properties.get("line")
            observed = _CallEdgeFacts(
                confidence,
                strategy,
                len(candidate_uids),
                from_test,
                site_line if isinstance(site_line, int) else None,
            )
            for target_uid in candidate_uids:
                key = (caller_uid, target_uid)
                prior = edges.get(key)
                edges[key] = observed if prior is None else _combine_call_edge_facts(prior, observed)

        # Batch-create CALLS edges
        if edges:
            edge_params = [
                {
                    "f": f,
                    "t": t,
                    "confidence": facts.confidence,
                    "strategy": facts.strategy,
                    "candidate_count": facts.candidate_count,
                    "from_test": facts.from_test,
                    "weight": _call_edge_weight(facts.candidate_count, facts.from_test, facts.strategy),
                    "line": facts.line,
                    "site_count": facts.site_count,
                }
                for (f, t), facts in edges.items()
            ]
            await self._write_call_edges(project_name, edge_params, lookup)

        logger.debug(
            "Resolved {} CALLS edges ({} ambiguous, {} unresolved)", resolved, ambiguous, len(replay.unresolved)
        )
        return replay

    async def _write_labelled_edges(
        self,
        edges: list[dict[str, Any]],
        uid_label: Mapping[str, str],
        make_query: Callable[[str, str], str],
        *,
        from_key: str = "from_uid",
        to_key: str = "to_uid",
        params: Mapping[str, Any] | None = None,
    ) -> None:
        """Write uid-keyed edges, grouped so each endpoint matches on its own index.

        An unlabelled ``{uid: ...}`` match can use no label-property index, so
        Memgraph scans every node once per row — measured at 4.289s against 0.055s
        for 300 rows with both endpoints unlabelled, 78x, on a 26k-node graph.

        Labelling by assumption is not an option here: constraining a source to the
        label it "obviously" has is exactly what once dropped every module-scope
        CALLS edge with no error at all. So the label comes from *observed* data —
        a scan this method's callers already perform — and **any uid absent from
        ``uid_label`` falls back to the ``:Entity`` marker for its group alone**.
        Every uid-bearing node but an ``EmbedChunk`` carries the marker, so the
        fallback narrows nothing, and its ``uid`` index keeps the lookup indexed. It
        used to fall back to no label at all, and a batch's own citations always
        arrive without one: 40 ms per row against 0.25 ms on a 131k-node graph.
        """
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for edge in edges:
            a = uid_label.get(edge[from_key]) or NodeLabel.ENTITY.value
            b = uid_label.get(edge[to_key]) or NodeLabel.ENTITY.value
            grouped[(a, b)].append(edge)

        for (a_label, b_label), group in grouped.items():
            query = make_query(f":{a_label}", f":{b_label}")
            for chunk in batched(group, _CALLS_WRITE_CHUNK, strict=False):
                await self.execute_write(query, {"rels": list(chunk), **(params or {})})

    async def _write_call_edges(
        self, project_name: str, edge_params: list[dict[str, Any]], lookup: _CallLookup
    ) -> None:
        """Write resolved CALLS edges, one labelled and chunked pass per source label.

        A call source is a Callable or, for a call made at import time, the Module.
        Constraining the match to ``:Callable`` once dropped every module-scope edge
        without an error, so it was made unlabelled — but an unlabelled ``{uid: ...}``
        match can use no label-property index, and Memgraph then scans every node once
        per row. Measured on a 26k-node graph: **2.809s against 0.048s** for 200
        lookups, 58x, which timed the write out entirely partway through fmtlib/fmt.

        Partitioning restores the index without narrowing what is written.
        ``uid_to_info`` holds every Callable uid, and absence from it is the same signal
        ``_resolve_one_call`` uses to detect module scope, so the split is exact rather
        than a heuristic. The target was always labelled: only a Callable can be
        executed.

        Chunked as well, because this sweep is project-wide (ADR-0026) and its size
        tracks the codebase rather than a batch — indexing must not fail on a project
        merely for being large.
        """
        by_label: dict[str, list[dict[str, Any]]] = {NodeLabel.CALLABLE: [], NodeLabel.MODULE: []}
        for param in edge_params:
            label = NodeLabel.CALLABLE if param["f"] in lookup.uid_to_info else NodeLabel.MODULE
            by_label[label].append(param)

        # An overlay's call into its base is the same edge under its OVL_ type, in its own
        # view (ADR-0057, plan PR8a); a full project's lookup holds no base uid.
        writes = (
            (RelType.CALLS.value, "", {}, lambda p: p["t"] not in lookup.base_uids),
            (overlay_type(RelType.CALLS), " {view: $v}", {"v": project_name}, lambda p: p["t"] in lookup.base_uids),
        )
        for source_label, params in by_label.items():
            for rel_type, view_props, extra, wanted in writes:
                rows = [p for p in params if wanted(p)]
                for chunk in batched(rows, _CALLS_WRITE_CHUNK, strict=False):
                    await self.execute_write(
                        f"UNWIND $rels AS r "
                        f"MATCH (a:{source_label} {{uid: r.f}}), (b:{NodeLabel.CALLABLE} {{uid: r.t}}) "
                        f"MERGE (a)-[e:{rel_type}{view_props}]->(b) "
                        f"SET e.confidence = r.confidence, e.strategy = r.strategy, "
                        f"e.candidate_count = r.candidate_count, e.from_test = r.from_test, "
                        f"e.weight = r.weight, e.line = r.line, e.site_count = r.site_count",
                        {"rels": list(chunk), **extra},
                    )

    async def build_anchor_lookup(self) -> _AnchorLookup:
        """Build the cross-project lookup tables needed for anchor resolution."""
        # Both sweeps are cross-project by design (an anchor may target any project),
        # so there is no project_name to match on -- but `MATCH (n) WHERE n:Module OR ...`
        # planned as a whole-graph ScanAll twice. One statement per label with the
        # existence-constraint predicate as an index hint keeps the same rows.
        # ``project_name IS NOT NULL`` is an index hint, not a filter: the schema
        # registers no label-ONLY indices, so a bare ``MATCH (n:Label)`` plans as
        # ScanAll + Filter over the whole graph. Every entity label carries an
        # existence constraint on project_name, so the predicate is a tautology no
        # committed node can fail, but it lets the planner use the (project_name) index.
        file_by_path: dict[str, dict[str, list[tuple[str, str]]]] = {}
        note_rows: list[tuple[str, str]] = []  # (uid, project) of every Note
        for label in (NodeLabel.MODULE, NodeLabel.DOC_FILE, NodeLabel.NOTE):
            file_records = await self.execute(
                f"MATCH (n:{label}) WHERE n.project_name IS NOT NULL "
                "RETURN n.project_name AS project, n.file_path AS fp, n.uid AS uid, n.content_hash AS hash"
            )
            for r in file_records:
                file_by_path.setdefault(r["project"], {}).setdefault(r["fp"], []).append((r["uid"], r["hash"] or ""))
            if label == NodeLabel.NOTE:
                note_rows = [(r["uid"], r["project"]) for r in file_records]

        symbols_by_path: dict[str, dict[str, dict[str, list[tuple[str, str]]]]] = {}
        for label in (NodeLabel.CALLABLE, NodeLabel.TYPE_DEF, NodeLabel.VALUE):
            symbol_records = await self.execute(
                f"MATCH (n:{label}) WHERE n.project_name IS NOT NULL "
                "RETURN n.project_name AS project, n.file_path AS fp, n.name AS name, "
                "n.uid AS uid, n.content_hash AS hash"
            )
            for r in symbol_records:
                proj_map = symbols_by_path.setdefault(r["project"], {})
                proj_map.setdefault(r["fp"] or "", {}).setdefault(r["name"], []).append((r["uid"], r["hash"] or ""))

        project_records = await self.execute(
            f"MATCH (p:{NodeLabel.PROJECT}) WHERE p.root_path IS NOT NULL "
            "RETURN p.project_name AS project, p.root_path AS root"
        )
        project_roots = {r["project"]: r["root"] for r in project_records if r["root"]}

        overlays: dict[str, tuple[str, frozenset[str]]] = {}
        overlay_notes: dict[str, str] = {}
        for project in sorted(self._overlays):
            # An overlay's anchor reaches every file a full copy of its checkout would hold:
            # its own, then its base's outside the shadow set (ADR-0057, plan PR8b).
            if (overlay := await self._overlay_candidates(project)) is None:
                continue
            base, shadow = overlay[0].base, frozenset(overlay[1])
            overlays[project] = (base, shadow)
            file_by_path[project] = {
                **{fp: v for fp, v in file_by_path.get(base, {}).items() if fp not in shadow},
                **file_by_path.get(project, {}),
            }
            symbols_by_path[project] = {
                **{fp: v for fp, v in symbols_by_path.get(base, {}).items() if fp not in shadow},
                **symbols_by_path.get(project, {}),
            }
            overlay_notes.update((uid, project) for uid, owner in note_rows if uid and owner == project)

        return _AnchorLookup(
            file_by_path=file_by_path,
            symbols_by_path=symbols_by_path,
            project_roots=project_roots,
            overlays=overlays,
            overlay_notes=overlay_notes,
        )

    async def resolve_anchors(
        self,
        anchor_rels: list[ParsedRelationship],
        *,
        lookup: _AnchorLookup | None = None,
    ) -> None:
        """Resolve explicit ``anchors:`` frontmatter into DOCUMENTS edges after batch upsert.

        Anchors may cross project boundaries (uid/project-prefixed/absolute
        path forms), so resolution runs against a cross-project lookup
        rather than one project's own entities. Never multi-links: an
        ambiguous or missing target is recorded on the note's
        ``unresolved_anchors`` instead of guessing. ``anchor_hash`` captures
        the target's content_hash at link time — ``invalidate_stale_anchors``
        later compares against it to detect drift.
        """
        if not anchor_rels:
            return
        if lookup is None:
            lookup = await self.build_anchor_lookup()

        resolved: list[dict[str, str]] = []
        unresolved_by_note: dict[str, list[str]] = {}
        uid_form: list[ParsedRelationship] = []

        for rel in anchor_rels:
            if rel.properties.get("anchor_form", "") == "uid":
                uid_form.append(rel)
                continue

            target = _resolve_one_path_anchor(rel, lookup)
            if target is None:
                raw = rel.properties.get("anchor_raw", rel.to_name)
                unresolved_by_note.setdefault(rel.from_qualified_name, []).append(raw)
                continue

            file_uid, file_hash = target
            resolved.append({"from_uid": rel.from_qualified_name, "to_uid": file_uid, "to_hash": file_hash})

        if uid_form:
            records = await self.execute(
                f"UNWIND $uids AS uid MATCH (b:{NodeLabel.ENTITY} {{uid: uid}}) "
                "RETURN b.uid AS uid, b.content_hash AS hash",
                {"uids": list({r.to_name for r in uid_form})},
            )
            hash_by_uid = {r["uid"]: r["hash"] or "" for r in records}
            translated = await self._overlay_anchor_uids(uid_form, hash_by_uid, lookup) if lookup.overlay_notes else {}
            for rel in uid_form:
                to_uid = translated.get((rel.from_qualified_name, rel.to_name), rel.to_name)
                found = hash_by_uid.get(to_uid)
                if found is None:
                    raw = rel.properties.get("anchor_raw", rel.to_name)
                    unresolved_by_note.setdefault(rel.from_qualified_name, []).append(raw)
                else:
                    resolved.append({"from_uid": rel.from_qualified_name, "to_uid": to_uid, "to_hash": found})

        resolved_count = len(resolved)
        overlay_resolved = [
            {**r, "view": view, "base": lookup.overlays[view][0]}
            for r in resolved
            if (view := lookup.overlay_notes.get(r["from_uid"])) is not None
        ]
        if overlay_resolved:
            # An overlay note's anchor into its base (ADR-0057, plan PR8b) is the overlay's
            # OVL_DOCUMENTS; one into its own nodes, or any other project's, stays plain.
            resolved = [r for r in resolved if r["from_uid"] not in lookup.overlay_notes]
            for compare, rel, view in (
                ("=", overlay_type(RelType.DOCUMENTS), ", view: r.view"),
                ("<>", RelType.DOCUMENTS, ""),
            ):
                await self.execute_write(
                    f"UNWIND $rels AS r "
                    f"MATCH (a:{NodeLabel.NOTE} {{uid: r.from_uid}}) "
                    f"MATCH (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
                    f"WHERE b.project_name {compare} r.base "
                    f"MERGE (a)-[e:{rel} {{link_type: 'anchor'{view}}}]->(b) "
                    f"SET e.confidence = 1.0, e.anchor_hash = r.to_hash, e.stale = false",
                    {"rels": overlay_resolved},
                )

        if resolved:
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.NOTE} {{uid: r.from_uid}}) "
                f"MATCH (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
                f"MERGE (a)-[e:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(b) "
                f"SET e.confidence = 1.0, e.anchor_hash = r.to_hash, e.stale = false",
                {"rels": resolved},
            )

        # Every note with anchors this batch gets its unresolved list recomputed
        # from scratch — a note whose anchors now all resolve must be cleared,
        # not left with a stale failure list from a prior parse.
        all_notes = {rel.from_qualified_name for rel in anchor_rels}
        note_updates = [{"uid": note_uid, "unresolved": unresolved_by_note.get(note_uid, [])} for note_uid in all_notes]
        await self.execute_write(
            f"UNWIND $notes AS item MATCH (n:{NodeLabel.NOTE} {{uid: item.uid}}) "
            "SET n.unresolved_anchors = item.unresolved",
            {"notes": note_updates},
        )

        total_unresolved = sum(len(v) for v in unresolved_by_note.values())
        logger.debug("Resolved {} anchor edges ({} unresolved)", resolved_count, total_unresolved)

    async def _overlay_anchor_uids(
        self,
        uid_form: list[ParsedRelationship],
        hash_by_uid: dict[str, str],
        lookup: _AnchorLookup,
    ) -> dict[tuple[str, str], str]:
        """``(note uid, anchor uid) -> base uid`` for an overlay note's uid anchor that names a node
        of its own project only its base holds (ADR-0057, plan PR8b).

        The same translation ``_link_overlay_targets`` makes for a parser's target: ``W:<qn>``
        exists only when the overlay changed its file, otherwise ``B:<qn>`` outside the shadow
        set is the node a full copy would hold. Each base node found joins *hash_by_uid*.
        """
        wanted: dict[tuple[str, str], tuple[str, str]] = {}
        for rel in uid_form:
            project = lookup.overlay_notes.get(rel.from_qualified_name)
            prefix = f"{project}:"
            if project is None or rel.to_name in hash_by_uid or not rel.to_name.startswith(prefix):
                continue
            base_uid = f"{lookup.overlays[project][0]}:{rel.to_name.removeprefix(prefix)}"
            wanted[(rel.from_qualified_name, rel.to_name)] = (base_uid, project)
        if not wanted:
            return {}
        rows = await self.execute(
            f"UNWIND $uids AS uid MATCH (b:{NodeLabel.ENTITY} {{uid: uid}}) "
            "RETURN b.uid AS uid, b.content_hash AS hash, b.file_path AS fp",
            {"uids": sorted({base_uid for base_uid, _ in wanted.values()})},
        )
        by_uid = {r["uid"]: r for r in rows}
        out: dict[tuple[str, str], str] = {}
        for key, (base_uid, project) in wanted.items():
            row = by_uid.get(base_uid)
            if row is None or row["fp"] in lookup.overlays[project][1]:
                continue
            hash_by_uid[base_uid] = row["hash"] or ""
            out[key] = base_uid
        return out

    async def invalidate_stale_anchors(self, changed_uids: set[str]) -> int:
        """Mark anchor DOCUMENTS edges stale whose target's content_hash has drifted.

        Runs after every upsert batch (not gated by significance) — the
        moment an anchored function's content changes, the note documenting
        it is flagged stale in retrieval within seconds.
        """
        if not changed_uids:
            return 0
        # Chunked: a full re-index hands over every uid at once, and the one-shot
        # UNWIND over ~8k of them blew the 10s query timeout — which then took the
        # whole close-out down with it. Each chunk stays well under the limit.
        count = 0
        uids = sorted(changed_uids)
        for start in range(0, len(uids), 500):
            records = await self.execute(
                f"UNWIND $uids AS uid "
                # `(e:Entity {uid})` rather than `(e {uid})`: unlabelled, Memgraph can
                # index neither end, so it planned ScanAll(n) -> Filter(n :Note) -> Expand
                # and re-scanned all ~66k nodes once per uid in the chunk. Driving from
                # the indexed uid and filtering :Note on the far side is the same rows --
                # measured 441x on this project's graph (500 uids: 4,855ms -> 11ms).
                f"MATCH (n:{NodeLabel.NOTE})-[r:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->"
                f"(e:{NodeLabel.ENTITY} {{uid: uid}}) "
                "WHERE r.anchor_hash <> e.content_hash "
                "SET r.stale = true "
                "RETURN count(r) AS cnt",
                {"uids": uids[start : start + 500]},
            )
            count += records[0]["cnt"] if records else 0
            if self._overlays:
                # An overlay's anchor edge into one of its own nodes (ADR-0057, plan PR8b):
                # only ever a base note's anchor retargeted onto the overlay's twin, and only
                # the overlay's own flush changes that twin. An OVL_ anchor into a BASE node
                # is never flagged here: when the base changes that node, the overlay's copy
                # of the file did not change -- it becomes a shadowed path whose twin holds
                # the overlay's content, and the base never writes the overlay's edges.
                records = await self.execute(
                    f"UNWIND $uids AS uid "
                    f"MATCH (n:{NodeLabel.NOTE})-[r:{overlay_type(RelType.DOCUMENTS)} {{link_type: 'anchor'}}]->"
                    f"(e:{NodeLabel.ENTITY} {{uid: uid}}) "
                    "WHERE r.view = e.project_name AND r.anchor_hash <> e.content_hash "
                    "SET r.stale = true "
                    "RETURN count(r) AS cnt",
                    {"uids": uids[start : start + 500]},
                )
                count += records[0]["cnt"] if records else 0
        if count:
            logger.debug("Marked {} anchor edge(s) stale", count)
        return count

    async def build_citation_lookup(self, project_name: str) -> _CitationLookup:
        """Build *project_name*'s canonical-key → document-node index for citation resolution.

        An overlay's index holds its own documents and its base's outside the shadow set, the
        documents a full copy would hold (ADR-0057, plan PR8b); the base's are ``base_uids``.
        """
        query = (
            f"MATCH (n {{project_name: $p}}) "
            f"WHERE n:{NodeLabel.DOC_FILE} OR n:{NodeLabel.DOC_SECTION} OR n:{NodeLabel.NOTE} "
            f"RETURN {primary_label_expr('n')} AS label, n.uid AS uid, n.name AS name, n.file_path AS fp, "
            "n.header_level AS lvl"
        )
        records = await self.execute(query, {"p": project_name})
        base_uids: set[str] = set()
        if (overlay := await self._overlay_candidates(project_name)) is not None:
            in_base = [r for r in await self.execute(query, {"p": overlay[0].base}) if r["fp"] not in overlay[1]]
            records = [*records, *in_base]
            base_uids = {r["uid"] for r in in_base}
        by_key: dict[tuple[str, int], list[tuple[int, str]]] = {}
        uid_label: dict[str, str] = {}
        for r in records:
            keys = _document_citation_keys(r["label"] or "", r["name"] or "", r["fp"] or "", r["lvl"])
            uid_label[r["uid"]] = r["label"] or ""
            for key, rank in keys:
                by_key.setdefault(key, []).append((rank, r["uid"]))
        return _CitationLookup(by_key=by_key, uid_label=uid_label, base_uids=frozenset(base_uids))

    async def stamp_note_relations(self, note_uids: list[str]) -> int:
        """Recompute ``superseded_by``/``contradicts_with`` for notes touched by a batch.

        Ranking stays property-only: the search channels return node properties, so a
        per-result edge subquery in three channels would be new per-query cost for a
        fact that only changes at index time. Stamp it once here instead.

        **The affected set is wider than the batch**, and that is the whole difficulty.
        Adding a `supersedes:` entry stamps a note the batch does contain a link to.
        *Removing* one has to un-stamp a note the batch may not mention at all — the
        edit was to the superseding note, and its target is elsewhere. So the set is:

        1. notes the batch's notes point at now (stamp them), and
        2. notes currently stamped as superseded/contradicted *by* one of the batch's
           notes (recompute them, which clears the ones whose edge is gone).

        Without (2) a removed `supersedes:` line leaves its target demoted forever, and
        nothing would ever say why.

        Scoped to those uids, never a project-wide sweep inside the batch loop: a
        whole-project pass is erased by the next batch, the same way batch-local call
        resolution was (ADR-0026).
        """
        if not note_uids:
            return 0

        # Two statements, not one WITH chain. A hard MATCH after a WITH drops the row
        # entirely when it finds nothing -- so on the first ever run, where no note
        # carries a stamp yet, a combined query returns zero rows and stamps nothing.
        # Same row-loss family as the UNWIND/MATCH ordering trap.
        affected = set(note_uids)

        targets = await self.execute(
            f"UNWIND $uids AS u "
            f"MATCH (b:{NodeLabel.NOTE} {{uid: u}})-[:{RelType.SUPERSEDES}|{RelType.CONTRADICTS}]->"
            f"(t:{NodeLabel.NOTE}) "
            "RETURN DISTINCT t.uid AS uid",
            {"uids": note_uids},
        )
        affected.update(r["uid"] for r in targets if r["uid"])

        stamped = await self.execute(
            f"MATCH (s:{NodeLabel.NOTE}) "
            "WHERE s.superseded_by IN $uids OR any(c IN coalesce(s.contradicts_with, []) WHERE c IN $uids) "
            "RETURN s.uid AS uid",
            {"uids": note_uids},
        )
        affected.update(r["uid"] for r in stamped if r["uid"])

        # Clear then stamp, in one statement per property, over the affected set only.
        # REMOVE before SET so a note that lost its last incoming edge ends up clean
        # rather than keeping a stamp nothing points at any more.
        #
        # With an overlay registered (ADR-0057, plan PR8b) a note's own OVL_ edges count
        # too -- those of the view that owns the note, so only an overlay's note ever reads
        # them: an overlay note contradicting a base note carries the base note in its own
        # `contradicts_with`. Never the other way round: the targets gathered above follow
        # plain edges only, so a base note an overlay note supersedes is never stamped -- that
        # would be the overlay writing the base (G5, deferred to a query-time answer).
        if self._overlays:
            newer = (
                f"OPTIONAL MATCH (newer:{NodeLabel.NOTE})"
                f"-[s:{RelType.SUPERSEDES}|{overlay_type(RelType.SUPERSEDES)}]->(n) "
                "WHERE NOT type(s) STARTS WITH 'OVL_' OR s.view = n.project_name "
            )
            other = (
                f"OPTIONAL MATCH (n)-[c:{RelType.CONTRADICTS}|{overlay_type(RelType.CONTRADICTS)}]"
                f"-(other:{NodeLabel.NOTE}) "
                "WHERE NOT type(c) STARTS WITH 'OVL_' OR c.view = n.project_name "
            )
        else:
            newer = f"OPTIONAL MATCH (newer:{NodeLabel.NOTE})-[:{RelType.SUPERSEDES}]->(n) "
            other = f"OPTIONAL MATCH (n)-[:{RelType.CONTRADICTS}]-(other:{NodeLabel.NOTE}) "
        result = await self.execute(
            f"UNWIND $uids AS u "
            f"MATCH (n:{NodeLabel.NOTE} {{uid: u}}) "
            "REMOVE n.superseded_by, n.contradicts_with "
            f"WITH n "
            f"{newer}"
            f"{other}"
            "WITH n, collect(DISTINCT newer.uid) AS newers, collect(DISTINCT other.uid) AS others "
            "SET n.superseded_by = head([x IN newers WHERE x IS NOT NULL]) "
            "SET n.contradicts_with = [x IN others WHERE x IS NOT NULL] "
            "RETURN count(n) AS c",
            {"uids": sorted(affected)},
        )
        return result[0]["c"] if result else 0

    async def resolve_citations(
        self,
        project_name: str,
        citations_by_uid: dict[str, list[str]],
        *,
        file_paths: Collection[str] | None = None,
        lookup: _CitationLookup | None = None,
        retry_unresolved: bool = False,
    ) -> None:
        """Turn recorded ``citations`` strings into DOCUMENTS edges after batch upsert.

        *citations_by_uid* maps a citing entity's uid to the raw citation
        strings ``extract_rationale`` found in its comments. Each resolves to
        at most one document node in the same project via the canonical
        ``(scheme, number)`` key (see ``_citation_key``), producing

            (document) -[:DOCUMENTS {link_type: 'citation'}]-> (citing entity)

        — doc → code, like every other DOCUMENTS edge (see the DIRECTION note
        in this module's citation section). ``link_type`` distinguishes these
        from ``'anchor'`` edges and from the heuristic ``'explicit'``/
        ``'symbol_mention'``/``'file_ref'`` links ``resolve_doc_links`` emits,
        and ``confidence`` reflects how the document was identified — 1.0 only
        for a numbered file in a scheme-named directory.

        The edge is written from the document's node but *owned* by the citing
        file's parse, which is why ``_recreate_batch_relationships`` and
        ``_recreate_file_relationships`` exclude it from the delete phase (the
        same carve-out cross-file DEFINES gets): re-parsing the ADR must not
        drop the citations pointing out of it, because nothing in that parse
        could put them back.

        *file_paths* is the other half of that ownership: the citing files this
        call is (re)parsing. Their INBOUND citation edges are deleted before the
        MERGE below, which is what gives citations the delete-then-recreate
        lifecycle every other parsed relationship has. Those two ``_recreate_*``
        delete phases only ever sweep edges *leaving* the file being parsed, so
        they structurally cannot reach an inbound citation — without this pass a
        citation whose comment was deleted would survive forever. The scope is
        file paths rather than uids precisely so the removal case works: a file
        whose last citation is gone contributes no entry to *citations_by_uid*
        at all, and it stays bounded by the batch's file count either way.

        Omit *file_paths* (``None``) for any pass that resolves without
        reparsing the citing side — above all a ``retry_unresolved`` sweep,
        which is project-wide and must never delete.

        Resolution is project-scoped: every repo has an ADR-0001, so a
        cross-project lookup (what anchors do, because anchors carry explicit
        project/uid forms) would collide by construction.

        Anything that does not resolve — a typo'd ADR number, an ADR not
        indexed yet, or an inherently external scheme like RFC, which has no
        local document by definition — is recorded on the citing node's
        ``unresolved_citations``, never silently dropped. The list is
        recomputed from scratch for every uid passed in, so a citation that
        starts resolving clears itself.

        *retry_unresolved* additionally re-attempts entities already carrying a
        non-empty ``unresolved_citations``, re-reading their ``citations``
        property as the source of truth. Without it a first full index leaves
        every ADR reference broken: code files are almost always published
        before the ``wiki/``/``docs/`` tree, so the document node does not
        exist yet when the citing file's batch resolves. Callers run it
        whenever a batch adds or changes document nodes, and once more at the
        end of a run (see ``ASTConsumer._flush_deferred_resolution``).
        """
        if not citations_by_uid and not retry_unresolved and not file_paths:
            return

        if file_paths:
            # Revoke phase, scoped to the citing files being reparsed. Runs
            # before the MERGE below (and before the early return for an empty
            # payload) so a file whose last citation was deleted still clears.
            # An OVL_DOCUMENTS citation goes only when it is this project's own
            # (ADR-0057, plan D6): a base revoke never touches a worktree's citation.
            await self.execute_write(
                f"MATCH (entity {{project_name: $p}})<-[r:{RelType.DOCUMENTS}|OVL_{RelType.DOCUMENTS} "
                "{link_type: 'citation'}]-() "
                f"WHERE entity.file_path IN $fps AND (type(r) = '{RelType.DOCUMENTS}' OR r.view = $p) DELETE r",
                {"p": project_name, "fps": list(file_paths)},
            )

        pending: dict[str, list[str]] = {uid: list(raws) for uid, raws in citations_by_uid.items()}
        # uid -> label for the citing side. Only the retry sweep can supply it —
        # a batch's own citations arrive from the parser with no label — and the
        # retry sweep is precisely the project-wide one whose row count grows
        # with the codebase. Anything missing here falls back to the unlabelled
        # match for its group alone, so a gap costs speed, never an edge.
        entity_label: dict[str, str] = {}
        if retry_unresolved:
            records = await self.execute(
                "MATCH (n {project_name: $p}) "
                "WHERE n.unresolved_citations IS NOT NULL AND size(n.unresolved_citations) > 0 "
                f"RETURN n.uid AS uid, n.citations AS citations, {primary_label_expr('n')} AS lbl",
                {"p": project_name},
            )
            for r in records:
                entity_label[r["uid"]] = r["lbl"] or ""
                # ``citations`` is the evidence; ``unresolved_citations`` is
                # only bookkeeping. Re-reading the former means an entity whose
                # citation comment was deleted gets its stale bookkeeping
                # cleared here rather than lingering forever.
                pending.setdefault(r["uid"], list(r["citations"] or []))

        if not pending:
            return
        if lookup is None:
            lookup = await self.build_citation_lookup(project_name)

        resolved: list[dict[str, Any]] = []
        unresolved_by_uid: dict[str, list[str]] = {}
        for entity_uid, raws in pending.items():
            for raw in raws:
                key = _citation_key(raw)
                target = _pick_citation_target(key, lookup) if key is not None else None
                if key is None or target is None or target[0] == entity_uid:
                    unresolved_by_uid.setdefault(entity_uid, []).append(raw)
                    continue
                doc_uid, confidence = target
                resolved.append(
                    {
                        "doc_uid": doc_uid,
                        "entity_uid": entity_uid,
                        "citation": _render_citation_key(key),
                        "confidence": confidence,
                    }
                )

        into_base = [r for r in resolved if r["doc_uid"] in lookup.base_uids]
        if into_base:
            # A citation of an unchanged base document, from the overlay's own entity: written
            # out of the base node but owned by the overlay, so a base re-parse of the
            # document never deletes it (ADR-0057, plan D6/PR8b).
            resolved = [r for r in resolved if r["doc_uid"] not in lookup.base_uids]
            await self._write_labelled_edges(
                into_base,
                {**lookup.uid_label, **entity_label},
                lambda a, b: (
                    f"UNWIND $rels AS r "
                    f"MATCH (doc{a} {{uid: r.doc_uid}}) "
                    f"MATCH (entity{b} {{uid: r.entity_uid}}) "
                    f"MERGE (doc)-[e:{overlay_type(RelType.DOCUMENTS)} {{link_type: 'citation', view: $v}}]->(entity) "
                    f"SET e.confidence = r.confidence, e.citation = r.citation"
                ),
                from_key="doc_uid",
                to_key="entity_uid",
                params={"v": project_name},
            )
        if resolved:
            await self._write_labelled_edges(
                resolved,
                {**lookup.uid_label, **entity_label},
                lambda a, b: (
                    f"UNWIND $rels AS r "
                    f"MATCH (doc{a} {{uid: r.doc_uid}}) "
                    f"MATCH (entity{b} {{uid: r.entity_uid}}) "
                    f"MERGE (doc)-[e:{RelType.DOCUMENTS} {{link_type: 'citation'}}]->(entity) "
                    f"SET e.confidence = r.confidence, e.citation = r.citation"
                ),
                from_key="doc_uid",
                to_key="entity_uid",
            )

        entity_updates = [{"uid": uid, "unresolved": unresolved_by_uid.get(uid, [])} for uid in pending]
        await self.execute_write(
            # Marker, for the same reason as invalidate_stale_anchors: unlabelled this
            # was a full graph scan per uid. Measured 530x (50 uids: 1,592ms -> 3ms).
            f"UNWIND $items AS item MATCH (n:{NodeLabel.ENTITY} {{uid: item.uid}}) "
            f"SET n.unresolved_citations = item.unresolved",
            {"items": entity_updates},
        )

        total_unresolved = sum(len(v) for v in unresolved_by_uid.values())
        logger.debug(
            "Resolved {} citation edge(s) for project {} ({} unresolved)",
            len(resolved),
            project_name,
            total_unresolved,
        )

    async def resolve_inherits(self, project_name: str, inherit_rels: list[ParsedRelationship]) -> None:
        """Link a class to its base, whether that base is in this project or imported.

        Runs post-batch rather than at create time because most bases are external. The
        parser has always emitted ``INHERITS -> StrEnum`` / ``-> ABC`` / ``-> Protocol``;
        the write path required the target to be an in-project ``TypeDef``, so the MATCH
        returned nothing and the edge was discarded without an error. Measured before this
        ran: 43 of 45 classes with a base had no inheritance edge.

        An in-project ``TypeDef`` wins over an ``ExternalSymbol`` of the same name — a
        local class shadowing an imported one is the class the code actually subclasses.
        A base that is neither (a builtin like ``Exception``, which is never imported and
        so has no node) stays unresolved rather than inventing a target.
        """
        if not inherit_rels:
            return

        params = [
            {"from_uid": r.from_qualified_name, "to_name": r.to_name, "project": project_name} for r in inherit_rels
        ]
        if (overlay := await self._overlay_candidates(project_name)) is not None:
            await self._resolve_overlay_inherits(project_name, overlay, params)
            return
        # Two passes rather than one OR-matched query: an OR over two labels makes
        # Memgraph scan both and would fan out to BOTH when a name exists in each.
        await self.execute_write(
            f"UNWIND $rels AS r "
            f"MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}), "
            f"(b:{NodeLabel.TYPE_DEF} {{project_name: r.project, name: r.to_name}}) "
            f"MERGE (a)-[:{RelType.INHERITS}]->(b)",
            {"rels": params},
        )
        await self.execute_write(
            f"UNWIND $rels AS r "
            f"MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}) "
            f"WHERE NOT (a)-[:{RelType.INHERITS}]->(:{NodeLabel.TYPE_DEF} {{name: r.to_name}}) "
            f"MATCH (b:{NodeLabel.EXTERNAL_SYMBOL} {{project_name: r.project, name: r.to_name}}) "
            f"MERGE (a)-[:{RelType.INHERITS}]->(b)",
            {"rels": params},
        )

        # Builtin bases have no node to point at because they are never imported —
        # `class StorageError(Exception)` names something that appears in no import
        # statement anywhere. So "show me every exception type" answered nothing while
        # StrEnum and ABC answered fine. The node is created here rather than at parse
        # time, and only for names Python actually defines, so a typo or a generic
        # (`Generic[T]`) still resolves to nothing instead of minting a node for itself.
        builtin_params = [p for p in params if hasattr(builtins, p["to_name"])]
        if builtin_params:
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}) "
                f"WHERE NOT (a)-[:{RelType.INHERITS}]->({{name: r.to_name}}) "
                f"MERGE (b:{NodeLabel.EXTERNAL_SYMBOL}:{NodeLabel.ENTITY} "
                f"{{uid: r.project + ':{external_qualified_name(ECOSYSTEM_PYPI, 'builtins.')}' + r.to_name}}) "
                f"ON CREATE SET b.project_name = r.project, b.name = r.to_name, "
                f"b.qualified_name = '{external_qualified_name(ECOSYSTEM_PYPI, 'builtins.')}' + r.to_name, "
                f"b.ecosystem = '{ECOSYSTEM_PYPI}' "
                f"MERGE (a)-[:{RelType.INHERITS}]->(b)",
                {"rels": builtin_params},
            )

    async def _resolve_overlay_inherits(
        self,
        project_name: str,
        overlay: tuple[OverlayContext, Mapping[str, bool]],
        params: list[dict[str, Any]],
    ) -> None:
        """``resolve_inherits`` for an overlay (ADR-0057, plan PR8a): the same ladder over the
        overlay's own candidates and its base's unshadowed ones.

        A base found in the overlay is linked by plain INHERITS, one found in the base -- a
        TypeDef outside the shadow set, or an ExternalSymbol stub, the builtins stub included
        -- by ``OVL_INHERITS {view}``. Every "already linked" guard reads both types, so the
        ladder's precedence holds across the boundary. A builtins stub is minted in the
        overlay only when its base holds none.
        """
        ctx, shadow = overlay
        names = sorted({p["to_name"] for p in params})
        base_targets: dict[NodeLabel, dict[str, list[str]]] = {}
        for label in (NodeLabel.TYPE_DEF, NodeLabel.EXTERNAL_SYMBOL):
            found: dict[str, list[str]] = {}
            for r in await self.execute(
                f"UNWIND $names AS nm MATCH (b:{label} {{project_name: $b, name: nm}}) "
                "RETURN nm AS name, b.uid AS uid, b.file_path AS fp",
                {"names": names, "b": ctx.base},
            ):
                if r["fp"] not in shadow:
                    found.setdefault(r["name"], []).append(r["uid"])
            base_targets[label] = found

        ovl = overlay_type(RelType.INHERITS)
        both = f"{RelType.INHERITS}|{ovl}"

        async def link_base(label: NodeLabel, guard: str) -> None:
            rows = [{**p, "to_uid": uid} for p in params for uid in base_targets[label].get(p["to_name"], ())]
            if rows:
                await self.execute_write(
                    f"UNWIND $rels AS r MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}) {guard}"
                    f"MATCH (b:{label} {{uid: r.to_uid}}) "
                    f"MERGE (a)-[:{ovl} {{view: $v}}]->(b)",
                    {"rels": rows, "v": project_name},
                )

        no_typedef_base = f"WHERE NOT (a)-[:{both}]->(:{NodeLabel.TYPE_DEF} {{name: r.to_name}}) "
        await self.execute_write(
            f"UNWIND $rels AS r "
            f"MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}), "
            f"(b:{NodeLabel.TYPE_DEF} {{project_name: r.project, name: r.to_name}}) "
            f"MERGE (a)-[:{RelType.INHERITS}]->(b)",
            {"rels": params},
        )
        await link_base(NodeLabel.TYPE_DEF, "")
        await self.execute_write(
            f"UNWIND $rels AS r "
            f"MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}) {no_typedef_base}"
            f"MATCH (b:{NodeLabel.EXTERNAL_SYMBOL} {{project_name: r.project, name: r.to_name}}) "
            f"MERGE (a)-[:{RelType.INHERITS}]->(b)",
            {"rels": params},
        )
        await link_base(NodeLabel.EXTERNAL_SYMBOL, no_typedef_base)

        builtin_params = [p for p in params if hasattr(builtins, p["to_name"])]
        if builtin_params:
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}) "
                f"WHERE NOT (a)-[:{both}]->({{name: r.to_name}}) "
                f"MERGE (b:{NodeLabel.EXTERNAL_SYMBOL}:{NodeLabel.ENTITY} "
                f"{{uid: r.project + ':{external_qualified_name(ECOSYSTEM_PYPI, 'builtins.')}' + r.to_name}}) "
                f"ON CREATE SET b.project_name = r.project, b.name = r.to_name, "
                f"b.qualified_name = '{external_qualified_name(ECOSYSTEM_PYPI, 'builtins.')}' + r.to_name, "
                f"b.ecosystem = '{ECOSYSTEM_PYPI}' "
                f"MERGE (a)-[:{RelType.INHERITS}]->(b)",
                {"rels": builtin_params},
            )

    async def resolve_value_references(self, project_name: str, ref_rels: list[ParsedRelationship]) -> None:
        """Link a callable named as a value to the callable it names.

        Import-scope and same-file only, deliberately. A project-wide bare-name match is
        exactly what ADR-0022 removed from call resolution: `foo(bar)` where `bar` is a
        local variable that happens to share a name with some function elsewhere would
        manufacture an edge, and a wrong REFERENCES edge is worse than none because
        find_dead_code now treats it as proof of life.

        Only Callables are linked. Most identifier arguments are ordinary values and
        resolve to nothing, which is the correct outcome rather than a miss.
        """
        if not ref_rels:
            return

        # Keyed by (rel type, target label). A dispatch table is a Value, not a Callable,
        # so `_HANDLERS[name](...)` needs a different target than everything else here.
        by_type: dict[tuple[str, NodeLabel], list[dict[str, str]]] = {}
        for r in ref_rels:
            if r.properties.get("via") in {"table", "const"}:
                label = NodeLabel.VALUE
            elif r.rel_type == RelType.USES_TYPE:
                label = NodeLabel.TYPE_DEF
            else:
                label = NodeLabel.CALLABLE
            by_type.setdefault((str(r.rel_type), label), []).append(
                {"from_uid": r.from_qualified_name, "to_name": r.to_name, "project": project_name}
            )
        overlay = await self._overlay_candidates(project_name)
        for (rel_type, target), params in by_type.items():
            if rel_type == RelType.EXPORTS:
                # A re-export resolves through the module's own IMPORTS edge, which is
                # proof it can see the name — no label constraint, since __all__ lists
                # functions, classes and constants alike.
                await self.execute_write(
                    f"UNWIND $rels AS r "
                    f"MATCH (m:{NodeLabel.ENTITY} {{uid: r.from_uid}})-[:{RelType.IMPORTS}]->(t {{name: r.to_name}}) "
                    f"MERGE (m)-[:{RelType.EXPORTS}]->(t)",
                    {"rels": params},
                )
                if overlay is not None:
                    # An overlay's import of a base target is its OVL_IMPORTS, so re-exporting
                    # that name is an OVL_EXPORTS of its view (ADR-0057, plan PR8b).
                    await self.execute_write(
                        f"UNWIND $rels AS r "
                        f"MATCH (m:{NodeLabel.ENTITY} {{uid: r.from_uid}})"
                        f"-[:{overlay_type(RelType.IMPORTS)} {{view: $v}}]->(t {{name: r.to_name}}) "
                        f"MERGE (m)-[:{overlay_type(RelType.EXPORTS)} {{view: $v}}]->(t)",
                        {"rels": params, "v": project_name},
                    )
                continue
            await self._link_named_callable(rel_type, params, target, overlay=overlay)

    async def _link_named_callable(
        self,
        rel_type: str,
        params: list[dict[str, str]],
        target: NodeLabel = NodeLabel.CALLABLE,
        *,
        overlay: tuple[OverlayContext, Mapping[str, bool]] | None = None,
    ) -> None:
        """Link a bare name to an entity, in the referrer's file or its import scope.

        Shared by REFERENCES, REGISTERED_BY and Value-scoped USES_TYPE: all three name their
        target rather than uid it, and all must resolve in a scope the name provably
        reaches. A project-wide match is what ADR-0022 removed from call resolution.

        Both passes stamp the same quality vocabulary ``resolve_type_refs`` uses. Neither is
        a guess — same-file and import scope are the two rungs that ADR-0022's test passes —
        but saying so is what lets a path scorer tell them from an edge that never recorded
        anything. Left bare, these 326 USES_TYPE and 278 REFERENCES edges read to
        ``blast_radius``/``trace_path`` exactly like an unmarked one.

        With *overlay* (an overlay project, ADR-0057 plan PR8b) the import rung also follows the
        module's ``OVL_IMPORTS {view}`` into its base, to a target outside the shadow set, and
        writes ``OVL_<rel_type> {view}``. The same-file rung needs nothing: the referrer's file
        is the overlay's own, so is everything in it.
        """
        for strategy in ("same_file", "import"):
            confidence, weight = _TYPE_REF_FACTS[strategy]
            if strategy == "same_file":
                match = (
                    f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}), "
                    f"(b:{target} {{project_name: r.project, name: r.to_name}}) "
                    "WHERE b.file_path = a.file_path AND b.uid <> a.uid "
                )
            else:
                # Driven from the importing module's IMPORTS edges, NOT from the name.
                #
                # The name-first form -- match every (project_name, name) twin, then ask
                # EXISTS { module imports this one } per candidate -- is index-backed and
                # still quadratic in practice, because (project_name, name) is not
                # selective. Measured on the production graph: `main` resolves to 381
                # Callables and `OUT` to 174 Values in one project, and each candidate
                # re-resolved the module by (file_path, project_name) and then scanned its
                # IMPORTS. That cost 5.3s for ONE ref, 27s for five, and passed 90s at
                # twenty -- per resolution flush, forever.
                #
                # A module imports tens of names, not thousands, so expanding its edges and
                # filtering by name inverts the fan-out. Same answer, verified pair-for-pair
                # against the old form over 60 real refs: 0.48s -> 0.08s there, ~300x on the
                # pathological name. Same bug class as the DOCUMENTS scan fixed in v0.10.1,
                # in a query that fix did not touch.
                match = (
                    f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}) "
                    f"MATCH (m:{NodeLabel.MODULE} {{project_name: r.project, file_path: a.file_path}})"
                    f"-[:{RelType.IMPORTS}]->(b:{target} {{name: r.to_name}}) "
                    # Kept from the name-first form: an IMPORTS edge can land on another
                    # project's node after cross-project resolution rewires a stub, and this
                    # pass has always been project-local.
                    f"WHERE b.project_name = r.project AND b.uid <> a.uid "
                    f"AND NOT (a)-[:{rel_type}]->(b) "
                )
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"{match}"
                f"MERGE (a)-[e:{rel_type}]->(b) "
                f"SET e.strategy = '{strategy}', e.confidence = '{confidence}', e.weight = {weight}",
                {"rels": params},
            )
            if strategy == "import" and overlay is not None:
                ovl = overlay_type(rel_type)
                await self.execute_write(
                    f"UNWIND $rels AS r "
                    f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}) "
                    f"MATCH (m:{NodeLabel.MODULE} {{project_name: r.project, file_path: a.file_path}})"
                    f"-[:{overlay_type(RelType.IMPORTS)} {{view: $v}}]->(b:{target} {{name: r.to_name}}) "
                    f"WHERE b.project_name = $b AND NOT b.file_path IN $shadow AND b.uid <> a.uid "
                    f"AND NOT (a)-[:{rel_type}|{ovl}]->(b) "
                    f"MERGE (a)-[e:{ovl} {{view: $v}}]->(b) "
                    f"SET e.strategy = '{strategy}', e.confidence = '{confidence}', e.weight = {weight}",
                    {"rels": params, "v": params[0]["project"], "b": overlay[0].base, "shadow": list(overlay[1])},
                )

    async def resolve_protocol_conformance(self, project_name: str) -> int:
        """Link a class to every self-declared Protocol whose method set it satisfies.

        Python Protocol conformance is structural — `GraphClient` and `SqliteGraphClient`
        both satisfy `GraphBackend` and neither names it — so the graph held nothing
        implementing this codebase's central abstraction. 88 of its 102 `...`-bodied stub
        methods had no inbound edge at all.

        ADR-0023 rejected method-set containment and this is deliberately NOT that. There,
        containment had to INFER which class in a candidate set was the interface, and it
        elected small test doubles (`RecordingBus`, `FakeDrainBus`) for having the fewest
        methods. Here the interface identifies itself by inheriting `Protocol`; containment
        only answers "does this class satisfy it". Measured on this repo, that difference
        is 90/98 precision versus 20 of 20.

        Guards, each earning its place:
        - The Protocol must declare at least one non-dunder method. A zero-method Protocol
          is satisfied by everything.
        - A Protocol is never recorded as an implementation of another Protocol. Two such
          pairs showed up here (GraphBackend satisfies SearchGraph and GraphExecutor);
          true, but not what "implements" should return.
        - `inferred: true` on the edge, so a consumer can tell a structural match from a
          declared one. `_fetch_community_inputs` reads CALLS only, so this stays out of
          the Leiden weight space without needing a decision.

        An overlay project takes :meth:`_resolve_overlay_conformance`.
        """
        if (overlay := await self._overlay_candidates(project_name)) is not None:
            return await self._resolve_overlay_conformance(project_name, overlay)
        rows = await self.execute(
            f"MATCH (p:{NodeLabel.TYPE_DEF} {{project_name: $project}})"
            f"-[:{RelType.INHERITS}]->({{name: 'Protocol'}}) "
            f"MATCH (p)-[:{RelType.DEFINES}]->(pm:{NodeLabel.CALLABLE}) "
            "WHERE NOT pm.name STARTS WITH '__' "
            "WITH p, collect(DISTINCT pm.name) AS pms "
            "WHERE size(pms) > 0 "
            f"MATCH (c:{NodeLabel.TYPE_DEF} {{project_name: $project}}) "
            "WHERE c.kind = 'class' AND c.uid <> p.uid "
            f"AND NOT (c)-[:{RelType.INHERITS}]->({{name: 'Protocol'}}) "
            f"MATCH (c)-[:{RelType.DEFINES}]->(cm:{NodeLabel.CALLABLE}) "
            "WITH p, pms, c, collect(DISTINCT cm.name) AS cms "
            "WHERE all(x IN pms WHERE x IN cms) "
            f"MERGE (c)-[e:{RelType.IMPLEMENTS}]->(p) "
            f"SET e.inferred = true, e.confidence = 'inferred', e.weight = {_INFERRED_IMPLEMENTS_WEIGHT} "
            "RETURN count(e) AS c",
            {"project": project_name},
        )

        # Method level, derived from the class level rather than matched independently:
        # once LogNotifier is known to satisfy Notifier, its `notify` is the thing that
        # satisfies `Notifier.notify`. Deriving it means the two answers can never
        # disagree, and "which methods implement this stub?" stops being unanswerable for
        # the 88 GraphBackend methods that had no inbound edge at all.
        await self.execute_write(
            f"MATCH (c:{NodeLabel.TYPE_DEF})-[:{RelType.IMPLEMENTS}]->(p:{NodeLabel.TYPE_DEF}) "
            "WHERE c.project_name = $project "
            f"MATCH (p)-[:{RelType.DEFINES}]->(pm:{NodeLabel.CALLABLE}) "
            f"MATCH (c)-[:{RelType.DEFINES}]->(cm:{NodeLabel.CALLABLE}) "
            "WHERE cm.name = pm.name AND NOT pm.name STARTS WITH '__' "
            f"MERGE (cm)-[e:{RelType.IMPLEMENTS}]->(pm) "
            f"SET e.inferred = true, e.confidence = 'inferred', e.weight = {_INFERRED_IMPLEMENTS_WEIGHT}",
            {"project": project_name},
        )
        return rows[0]["c"] if rows else 0

    async def _resolve_overlay_conformance(
        self, project_name: str, overlay: tuple[OverlayContext, Mapping[str, bool]]
    ) -> int:
        """``resolve_protocol_conformance`` for an overlay (ADR-0057, plan PR8b).

        The Protocols are the overlay's own and its base's outside the shadow set; the classes
        are the overlay's own only -- an unchanged base class's conformance to a Protocol the
        overlay changed is the ADR's Phase-2 gap, not this pass's. Every edge read is either
        plain or an ``OVL_`` edge of this overlay's view. An IMPLEMENTS with an endpoint in the
        base is ``OVL_IMPLEMENTS {view}``; the rest are plain, with the same facts.
        """
        ctx, shadow = overlay
        params = {"project": project_name, "b": ctx.base, "shadow": list(shadow)}
        visible = "NOT ({0}.project_name = $b AND {0}.file_path IN $shadow)"
        inherits = f"{RelType.INHERITS}|{overlay_type(RelType.INHERITS)}"
        defines = f"{RelType.DEFINES}|{overlay_type(RelType.DEFINES)}"
        own_view = "(NOT type({0}) STARTS WITH 'OVL_' OR {0}.view = $project)"
        facts = f"SET e.inferred = true, e.confidence = 'inferred', e.weight = {_INFERRED_IMPLEMENTS_WEIGHT}"

        pairs = await self.execute(
            f"MATCH (p:{NodeLabel.TYPE_DEF}) WHERE p.project_name IN [$project, $b] AND {visible.format('p')} "
            f"MATCH (p)-[i:{inherits}]->({{name: 'Protocol'}}) WHERE {own_view.format('i')} "
            f"MATCH (p)-[d:{defines}]->(pm:{NodeLabel.CALLABLE}) "
            f"WHERE {own_view.format('d')} AND NOT pm.name STARTS WITH '__' AND {visible.format('pm')} "
            "WITH p, collect(DISTINCT pm.name) AS pms "
            "WHERE size(pms) > 0 "
            f"MATCH (c:{NodeLabel.TYPE_DEF} {{project_name: $project}}) "
            "WHERE c.kind = 'class' AND c.uid <> p.uid "
            f"AND NOT (c)-[:{inherits}]->({{name: 'Protocol'}}) "
            f"MATCH (c)-[cd:{defines}]->(cm:{NodeLabel.CALLABLE}) WHERE {own_view.format('cd')} "
            "WITH p, pms, c, collect(DISTINCT cm.name) AS cms "
            "WHERE all(x IN pms WHERE x IN cms) "
            "RETURN DISTINCT c.uid AS f, p.uid AS t, p.project_name = $b AS into_base",
            params,
        )
        await self._write_conformance(project_name, pairs, NodeLabel.TYPE_DEF, facts)

        # Method level, derived from the class level exactly as in the full pass -- every
        # class-level IMPLEMENTS out of the overlay's classes, declared ones included.
        methods = await self.execute(
            f"MATCH (c:{NodeLabel.TYPE_DEF} {{project_name: $project}})"
            f"-[:{RelType.IMPLEMENTS}|{overlay_type(RelType.IMPLEMENTS)}]->(p:{NodeLabel.TYPE_DEF}) "
            f"WHERE {visible.format('p')} "
            f"MATCH (p)-[d:{defines}]->(pm:{NodeLabel.CALLABLE}) "
            f"WHERE {own_view.format('d')} AND {visible.format('pm')} "
            f"MATCH (c)-[cd:{defines}]->(cm:{NodeLabel.CALLABLE}) "
            f"WHERE {own_view.format('cd')} AND cm.name = pm.name AND NOT pm.name STARTS WITH '__' "
            "RETURN DISTINCT cm.uid AS f, pm.uid AS t, (cm.project_name = $b OR pm.project_name = $b) AS into_base",
            params,
        )
        await self._write_conformance(project_name, methods, NodeLabel.CALLABLE, facts)
        return len(pairs)

    async def _write_conformance(
        self, project_name: str, rows: list[dict[str, Any]], label: NodeLabel, facts: str
    ) -> None:
        """Write inferred IMPLEMENTS rows ``{f, t, into_base}``: plain, or ``OVL_IMPLEMENTS {view}``."""
        for into_base, rel in ((False, f"{RelType.IMPLEMENTS}"), (True, f"{overlay_type(RelType.IMPLEMENTS)}")):
            group = [{"f": r["f"], "t": r["t"]} for r in rows if bool(r["into_base"]) is into_base]
            if not group:
                continue
            view = " {view: $v}" if into_base else ""
            await self.execute_write(
                f"UNWIND $rels AS r MATCH (a:{label} {{uid: r.f}}), (b:{label} {{uid: r.t}}) "
                f"MERGE (a)-[e:{rel}{view}]->(b) {facts}",
                {"rels": group, "v": project_name} if into_base else {"rels": group},
            )

    async def resolve_type_refs(  # noqa: PLR0912, PLR0915
        self,
        project_name: str,
        type_rels: list[ParsedRelationship],
        *,
        lookup: _CallLookup | None = None,
        name_to_typedefs: dict[str, list[tuple[str, str]]] | None = None,
    ) -> ReplayableRels:
        """Resolve USES_TYPE relationships after all files in a batch have been upserted.

        Each type rel has a bare name (e.g. ``"MyClass"``) as ``to_name``.
        Resolution strategy:
        1. **Import match** — caller's module imports something with that name.
        2. **Same-file TypeDef** — a TypeDef with that name in the same file.
        3. **Project-wide TypeDef** — any TypeDef with that name (unique only).
        4. **Unresolved** — no match at all.

        Which rung fired is recorded on the edge as ``strategy``/``confidence``/
        ``weight`` (see ``_TYPE_REF_FACTS``): rung 3 is a guess and used to be
        written indistinguishable from rung 1.

        Returns every rel that strategy 2 did not settle, for the caller to
        replay once later batches have upserted more of the project.
        """
        if not type_rels:
            return ReplayableRels()

        lookup, name_to_typedefs = await self._resolution_inputs(project_name, lookup, name_to_typedefs)

        edges: dict[tuple[str, str], str] = {}
        replay = ReplayableRels()
        resolved = 0
        for rel in type_rels:
            from_uid = rel.from_qualified_name
            type_name = rel.to_name

            # Derive caller's file_path for same-file matching
            caller_info = lookup.uid_to_info.get(from_uid)
            caller_fp = caller_info[1] if caller_info else ""

            # Derive module uid for import matching
            caller_qn = from_uid.split(":", 1)[1] if ":" in from_uid else from_uid
            parts = caller_qn.split(".")
            module_uid: str | None = None
            # Same rule as _resolve_one_call: a source that is not a Callable is the module
            # itself, so its own uid is the import scope rather than one segment up.
            for i in range(len(parts) if from_uid not in lookup.uid_to_info else len(parts) - 1, 0, -1):
                candidate = f"{project_name}:{'.'.join(parts[:i])}"
                if candidate in lookup.import_map:
                    module_uid = candidate
                    break

            target_uid: str | None = None
            strategy = ""

            # Strategy 1: Import match
            if module_uid and type_name in lookup.import_map.get(module_uid, {}):
                target_uid = lookup.import_map[module_uid][type_name]
                strategy = "import"

            # Strategy 2: Same-file TypeDef
            if target_uid is None and caller_fp:
                for uid, fp in name_to_typedefs.get(type_name, []):
                    if fp == caller_fp:
                        target_uid = uid
                        strategy = "same_file"
                        break

            # Strategy 3: Project-wide unique TypeDef
            if target_uid is None:
                candidates = name_to_typedefs.get(type_name, [])
                if len(candidates) == 1:
                    target_uid = candidates[0][0]
                    strategy = "project_unique"

            if target_uid is None or target_uid in lookup.pending_uids:
                # Nothing, or an overlay's base candidate this run is about to replace (C28 ii).
                replay.unresolved.append(rel)
            else:
                key = (from_uid, target_uid)
                prior = edges.get(key)
                if prior is None or _TYPE_REF_RANK.index(strategy) < _TYPE_REF_RANK.index(prior):
                    edges[key] = strategy
                resolved += 1
                if strategy != "same_file":
                    # Same reasoning as resolve_calls: only the same-file match is
                    # settled by the caller's own batch. The import map is repaired
                    # by a later resolve_imports, and "project-wide *unique*" stops
                    # being unique the moment a second definition is upserted.
                    replay.stale_candidates.append(rel)

        if edges:
            edge_params = [
                {"f": f, "t": t, "strategy": st, "confidence": _TYPE_REF_FACTS[st][0], "weight": _TYPE_REF_FACTS[st][1]}
                for (f, t), st in edges.items()
            ]
            into_base = [p for p in edge_params if p["t"] in lookup.base_uids]
            if into_base:
                # An overlay's type reference into its base (ADR-0057, plan PR8a).
                edge_params = [p for p in edge_params if p["t"] not in lookup.base_uids]
                await self.execute_write(
                    f"UNWIND $rels AS r "
                    f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.f}}), (b:{NodeLabel.TYPE_DEF} {{uid: r.t}}) "
                    f"MERGE (a)-[e:{overlay_type(RelType.USES_TYPE)} {{view: $v}}]->(b) "
                    f"SET e.strategy = r.strategy, e.confidence = r.confidence, e.weight = r.weight",
                    {"rels": into_base, "v": project_name},
                )
            if edge_params:
                await self.execute_write(
                    f"UNWIND $rels AS r "
                    f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.f}}), (b:{NodeLabel.TYPE_DEF} {{uid: r.t}}) "
                    f"MERGE (a)-[e:{RelType.USES_TYPE}]->(b) "
                    f"SET e.strategy = r.strategy, e.confidence = r.confidence, e.weight = r.weight",
                    {"rels": edge_params},
                )

        logger.debug("Resolved {} USES_TYPE edges ({} unresolved)", resolved, len(replay.unresolved))
        return replay

    async def resolve_member_defines(
        self,
        project_name: str,
        member_rels: list[ParsedRelationship],
        *,
        lookup: _CallLookup | None = None,
        name_to_typedefs: dict[str, list[tuple[str, str]]] | None = None,
    ) -> None:
        """Resolve DEFINES edges from a parent TYPE NAME to a member Callable.

        Emitted by parsers for members whose parent type may live in another
        file (Go methods on package types, C++ out-of-line definitions).  Each
        rel carries the member uid in ``to_name``, the declaring module uid in
        ``from_qualified_name`` (fallback parent), and the parent type's bare
        name in ``properties["parent_type_name"]``.  ``parent_scope="package"``
        restricts matching to the member's directory (Go package rule).

        Ladder (first non-empty rung wins; >1 candidates in a rung => module
        fallback — never guess, no false edges):
        1. TypeDef with that name in the member's file.
        2. TypeDef with that name in the member's directory.
        3. Project-wide unique TypeDef (skipped when parent_scope="package").
        4. Fallback: DEFINES from the member's own Module.
        """
        if not member_rels:
            return
        lookup, name_to_typedefs = await self._resolution_inputs(project_name, lookup, name_to_typedefs)

        type_edges: set[tuple[str, str]] = set()
        module_edges: set[tuple[str, str]] = set()
        for rel in member_rels:
            member_uid = rel.to_name
            type_name = rel.properties.get("parent_type_name", "")
            member_info = lookup.uid_to_info.get(member_uid)
            member_fp = member_info[1] if member_info else ""
            member_dir = member_fp.rsplit("/", 1)[0] if "/" in member_fp else ""

            candidates = name_to_typedefs.get(type_name, []) if type_name else []
            same_file = [uid for uid, fp in candidates if fp == member_fp]
            same_dir = [uid for uid, fp in candidates if (fp.rsplit("/", 1)[0] if "/" in fp else "") == member_dir]

            target_uid: str | None = None
            if len(same_file) == 1:
                target_uid = same_file[0]
            elif not same_file and len(same_dir) == 1:
                target_uid = same_dir[0]
            elif (
                not same_file
                and not same_dir
                and rel.properties.get("parent_scope") != "package"
                and len(candidates) == 1
            ):
                target_uid = candidates[0][0]

            if target_uid is not None:
                type_edges.add((target_uid, member_uid))
            else:
                module_edges.add((rel.from_qualified_name, member_uid))

        # Re-resolution is authoritative: drop previously-resolved parent edges
        # for these members first. The file-scoped rel delete preserves
        # cross-file DEFINES edges (see _recreate_file_relationships), so a
        # stale type edge would otherwise linger next to the new resolution.
        # An OVL_DEFINES goes only when it is this project's own (ADR-0057, plan D6): a
        # base re-resolving its member leaves a worktree TypeDef's edge into it alone.
        await self.execute_write(
            f"UNWIND $uids AS uid MATCH (a)-[r:{RelType.DEFINES}|OVL_{RelType.DEFINES}]->"
            f"(b:{NodeLabel.ENTITY} {{uid: uid}}) "
            f"WHERE (a:{NodeLabel.TYPE_DEF} OR a:{NodeLabel.MODULE}) "
            f"AND (type(r) = '{RelType.DEFINES}' OR r.view = $p) DELETE r",
            {"uids": sorted({rel.to_name for rel in member_rels}), "p": project_name},
        )

        base_edges = {(f, t) for f, t in type_edges if f in lookup.base_uids}
        if base_edges:
            # An overlay's member of a base TypeDef (ADR-0057, plan PR8a).
            type_edges -= base_edges
            await self.execute_write(
                f"UNWIND $rels AS r MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.f}}), (b:{NodeLabel.ENTITY} {{uid: r.t}}) "
                f"MERGE (a)-[:{overlay_type(RelType.DEFINES)} {{view: $v}}]->(b)",
                {"rels": [{"f": f, "t": t} for f, t in base_edges], "v": project_name},
            )
        if type_edges:
            await self.execute_write(
                f"UNWIND $rels AS r MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.f}}), (b:{NodeLabel.ENTITY} {{uid: r.t}}) "
                f"MERGE (a)-[:{RelType.DEFINES}]->(b)",
                {"rels": [{"f": f, "t": t} for f, t in type_edges]},
            )
        if module_edges:
            await self.execute_write(
                f"UNWIND $rels AS r MATCH (a:{NodeLabel.MODULE} {{uid: r.f}}), (b:{NodeLabel.ENTITY} {{uid: r.t}}) "
                f"MERGE (a)-[:{RelType.DEFINES}]->(b)",
                {"rels": [{"f": f, "t": t} for f, t in module_edges]},
            )
        logger.debug("Resolved {} member DEFINES edges ({} fell back to module)", len(type_edges), len(module_edges))

    async def _build_call_lookup(
        self, project_name: str, overlay: tuple[OverlayContext, Mapping[str, bool]] | None
    ) -> _CallLookup:
        """Build lookup tables needed for CALLS resolution.

        *overlay* is :meth:`_overlay_candidates`' answer, read once by the caller so the
        lookup and the TypeDef index it pairs with see one shadow set. With one, every table
        is the union of the overlay's rows and its base's unshadowed rows (plan PR8a).
        """
        # name → [(uid, file_path, visibility)]
        name_records = await self.execute(
            f"MATCH (n:{NodeLabel.CALLABLE} {{project_name: $p}}) "
            "RETURN n.name AS name, n.uid AS uid, n.file_path AS fp, n.visibility AS vis",
            {"p": project_name},
        )
        name_to_callables: dict[str, list[tuple[str, str, str]]] = {}
        uid_to_info: dict[str, tuple[str, str]] = {}
        for r in name_records:
            name_to_callables.setdefault(r["name"], []).append((r["uid"], r["fp"] or "", r["vis"] or "public"))
            uid_to_info[r["uid"]] = (r["name"], r["fp"] or "")

        # module/package uid → {imported_name: target_uid}
        import_map: dict[str, dict[str, str]] = {}
        for lbl in (NodeLabel.MODULE, NodeLabel.PACKAGE):
            import_records = await self.execute(
                f"MATCH (m:{lbl} {{project_name: $p}})-[:{RelType.IMPORTS}]->(t) "
                "RETURN m.uid AS mod_uid, t.name AS name, t.uid AS uid",
                {"p": project_name},
            )
            for r in import_records:
                import_map.setdefault(r["mod_uid"], {})[r["name"]] = r["uid"]

        # caller_uid → parent TypeDef uid, parent → children
        parent_records = await self.execute(
            f"MATCH (td:{NodeLabel.TYPE_DEF} {{project_name: $p}})-[:{RelType.DEFINES}]->(c:{NodeLabel.CALLABLE}) "
            "RETURN td.uid AS td_uid, td.name AS td_name, c.uid AS c_uid, c.is_stub AS c_stub",
            {"p": project_name},
        )
        caller_to_parent: dict[str, str] = {}
        parent_children: dict[str, list[str]] = {}
        stub_callables: set[str] = set()
        for r in parent_records:
            caller_to_parent[r["c_uid"]] = r["td_uid"]
            parent_children.setdefault(r["td_uid"], []).append(r["c_uid"])
            if r["c_stub"]:
                stub_callables.add(r["c_uid"])

        # Its own query, not the td_name column of the DEFINES join above. Sourced from
        # the join, a class that defines no Callable never contributed a name -- a
        # fields-only dataclass, a TypedDict, a plain enum, a Go struct whose methods
        # are outside the indexed set. Measured on this repo: 691 distinct TypeDef
        # names, 514 reachable through that join; 177 (26%) were missing, and the
        # receiver gate reads absence as "this receiver leaves the project" and drops
        # the call outright. The field's contract is every TypeDef name; this is it.
        typedef_records = await self.execute(
            f"MATCH (n:{NodeLabel.TYPE_DEF} {{project_name: $p}}) RETURN DISTINCT n.name AS name",
            {"p": project_name},
        )
        typedef_names = {r["name"] for r in typedef_records if r["name"]}

        base_uids: set[str] = set()
        uid_fp: dict[str, str] = {}
        if overlay is not None:
            await self._union_base_call_lookup(
                project_name,
                overlay,
                name_to_callables=name_to_callables,
                uid_to_info=uid_to_info,
                import_map=import_map,
                caller_to_parent=caller_to_parent,
                parent_children=parent_children,
                stub_callables=stub_callables,
                typedef_names=typedef_names,
                base_uids=base_uids,
                base_fps=uid_fp,
            )
        pending = overlay[0].pending if overlay is not None else frozenset()

        return _CallLookup(
            name_to_callables=name_to_callables,
            import_map=import_map,
            caller_to_parent=caller_to_parent,
            parent_children=parent_children,
            uid_to_info=uid_to_info,
            stub_callables=frozenset(stub_callables),
            typedef_names=frozenset(typedef_names),
            base_uids=frozenset(base_uids),
            pending_uids=frozenset(u for u in base_uids if uid_fp.get(u) in pending) if pending else frozenset(),
        )

    async def _union_base_call_lookup(
        self,
        project_name: str,
        overlay: tuple[OverlayContext, Mapping[str, bool]],
        *,
        name_to_callables: dict[str, list[tuple[str, str, str]]],
        uid_to_info: dict[str, tuple[str, str]],
        import_map: dict[str, dict[str, str]],
        caller_to_parent: dict[str, str],
        parent_children: dict[str, list[str]],
        stub_callables: set[str],
        typedef_names: set[str],
        base_uids: set[str],
        base_fps: dict[str, str],
    ) -> None:
        """Add an overlay's base rows to its call lookup, in place (ADR-0057, plan PR8a).

        The overlay's own rows are already in the tables; the base's follow, outside the
        shadow set, and every uid taken from the base joins *base_uids*:

        - the base's Callables and TypeDefs (their names too, for the receiver gate);
        - the base's own DEFINES between unshadowed TypeDefs and Callables, so a sibling or
          constructor lookup through a base class sees its members;
        - the overlay's ``OVL_DEFINES`` from a base TypeDef onto its own member, and its
          ``OVL_IMPORTS`` into the base, both of its own view -- an import the overlay
          resolved into the base is exactly as much an import as a plain one.
        """
        ctx, shadow = overlay
        base = {"p": ctx.base}
        own_view = {"p": project_name}
        for r in await self.execute(
            f"MATCH (n:{NodeLabel.CALLABLE} {{project_name: $p}}) "
            "RETURN n.name AS name, n.uid AS uid, n.file_path AS fp, n.visibility AS vis",
            base,
        ):
            if r["fp"] in shadow or r["uid"] in uid_to_info:
                continue
            name_to_callables.setdefault(r["name"], []).append((r["uid"], r["fp"] or "", r["vis"] or "public"))
            uid_to_info[r["uid"]] = (r["name"], r["fp"] or "")
            base_uids.add(r["uid"])
            base_fps[r["uid"]] = r["fp"] or ""

        for r in await self.execute(
            f"MATCH (n:{NodeLabel.TYPE_DEF} {{project_name: $p}}) "
            "RETURN n.name AS name, n.uid AS uid, n.file_path AS fp",
            base,
        ):
            if r["fp"] in shadow:
                continue
            if r["name"]:
                typedef_names.add(r["name"])
            base_uids.add(r["uid"])
            base_fps[r["uid"]] = r["fp"] or ""

        ovl_imports = overlay_type(RelType.IMPORTS)
        for lbl in (NodeLabel.MODULE, NodeLabel.PACKAGE):
            for r in await self.execute(
                f"MATCH (m:{lbl} {{project_name: $p}})-[:{ovl_imports} {{view: $p}}]->(t) "
                "RETURN m.uid AS mod_uid, t.name AS name, t.uid AS uid",
                own_view,
            ):
                names = import_map.setdefault(r["mod_uid"], {})
                if r["name"] not in names:
                    names[r["name"]] = r["uid"]
                    base_uids.add(r["uid"])

        parent_rows = [
            r
            for r in await self.execute(
                f"MATCH (td:{NodeLabel.TYPE_DEF} {{project_name: $p}})-[:{RelType.DEFINES}]->"
                f"(c:{NodeLabel.CALLABLE}) "
                "RETURN td.uid AS td_uid, c.uid AS c_uid, c.is_stub AS c_stub, "
                "td.file_path AS td_fp, c.file_path AS c_fp",
                base,
            )
            if r["td_fp"] not in shadow and r["c_fp"] not in shadow
        ]
        parent_rows += [
            r
            for r in await self.execute(
                f"MATCH (c:{NodeLabel.CALLABLE} {{project_name: $p}})"
                f"<-[:{overlay_type(RelType.DEFINES)} {{view: $p}}]-(td:{NodeLabel.TYPE_DEF}) "
                "RETURN td.uid AS td_uid, c.uid AS c_uid, c.is_stub AS c_stub, td.file_path AS td_fp",
                own_view,
            )
            if r["td_fp"] not in shadow
        ]
        for r in parent_rows:
            if r["c_uid"] in caller_to_parent:
                continue
            caller_to_parent[r["c_uid"]] = r["td_uid"]
            parent_children.setdefault(r["td_uid"], []).append(r["c_uid"])
            if r["c_stub"]:
                stub_callables.add(r["c_uid"])

    async def _typedefs_by_name(
        self, project_name: str, overlay: tuple[OverlayContext, Mapping[str, bool]] | None
    ) -> dict[str, list[tuple[str, str]]]:
        """``name -> [(uid, file_path)]`` for the project's TypeDefs, the overlay's own first and
        then its base's unshadowed ones (plan PR8a). The base's uids are the ones
        :meth:`_build_call_lookup` puts in ``base_uids`` for the same *overlay*."""
        td_records = await self.execute(
            f"MATCH (n:{NodeLabel.TYPE_DEF} {{project_name: $p}}) "
            "RETURN n.name AS name, n.uid AS uid, n.file_path AS fp",
            {"p": project_name},
        )
        if overlay is not None:
            td_records += [
                r
                for r in await self.execute(
                    f"MATCH (n:{NodeLabel.TYPE_DEF} {{project_name: $p}}) "
                    "RETURN n.name AS name, n.uid AS uid, n.file_path AS fp",
                    {"p": overlay[0].base},
                )
                if r["fp"] not in overlay[1]
            ]
        name_to_typedefs: dict[str, list[tuple[str, str]]] = {}
        for r in td_records:
            name_to_typedefs.setdefault(r["name"], []).append((r["uid"], r["fp"] or ""))
        return name_to_typedefs

    async def _resolution_inputs(
        self,
        project_name: str,
        lookup: _CallLookup | None,
        name_to_typedefs: dict[str, list[tuple[str, str]]] | None,
    ) -> tuple[_CallLookup, dict[str, list[tuple[str, str]]]]:
        """The lookup and TypeDef index a resolver was handed, building whichever is missing
        against one read of the overlay state."""
        if lookup is not None and name_to_typedefs is not None:
            return lookup, name_to_typedefs
        overlay = await self._overlay_candidates(project_name)
        if lookup is None:
            lookup = await self._build_call_lookup(project_name, overlay)
        if name_to_typedefs is None:
            name_to_typedefs = await self._typedefs_by_name(project_name, overlay)
        return lookup, name_to_typedefs

    async def build_resolution_lookup(self, project_name: str) -> tuple[_CallLookup, dict[str, list[tuple[str, str]]]]:
        """Build shared lookup tables for both CALLS and USES_TYPE resolution.

        Returns ``(call_lookup, name_to_typedefs)`` where *name_to_typedefs*
        maps ``name → [(uid, file_path)]`` for TypeDef nodes.  Building both
        in a single call saves 3 redundant graph queries vs. calling
        ``_build_call_lookup`` twice.
        """
        return await self._resolution_inputs(project_name, None, None)

    async def update_external_package_versions(
        self,
        project_name: str,
        versions: dict[str, str],
    ) -> None:
        """Restate this project's manifest as ``Project -[DEPENDS_ON {version}]-> ExternalPackage``.

        The version lives on the edge, not on the node (v18): it is one project's
        statement about a package, not a fact about the package. As a node property two
        projects pinning different versions of the same distribution overwrote each other
        last-writer-wins — survivable only while the node stays ``{project}:ext/{name}``,
        and the single thing blocking globalizing it (ATL-088).

        Both endpoints are labelled deliberately. An unlabelled ``{uid: ...}`` match can
        use no label-property index and Memgraph then scans every node once per row —
        measured at 2.809s against 0.048s for 200 lookups on a 26k-node graph (see
        _write_call_edges). The Project node's uid *is* the bare project name
        (merge_project_node), so no extra lookup is needed to reach it.

        The ExternalPackage is MATCHed and never MERGEd: a manifest key that matches no
        node is a deliberate no-op, not a miss. go.mod, pom.xml, build.gradle and
        composer.json emit distribution coordinates that cannot be mapped to an import
        root from the manifest alone (see indexing/orchestrator.py's manifest-parsing
        header), so MERGE here would mint an ExternalPackage — and now a dependency edge —
        for every declared-but-unimported coordinate in every Go/Java/PHP project.

        The pre-delete makes this a replace rather than an accumulate. A stale node
        property was inert; a stale *edge* is an assertion that the project still depends
        on a package its manifest no longer names, and it is visible to traversal. Scoping
        the delete to ``:ExternalPackage`` targets is load-bearing: a bare
        ``(p)-[r:DEPENDS_ON]->()`` would also erase the project-to-project edges
        create_depends_on_edges writes, and nothing but that label keeps the two producers
        disjoint.

        An empty *versions* still returns early, so a project whose manifest lost every
        dependency — or whose manifest failed to parse — keeps its edges rather than
        having them wiped by what may be a read failure. Only a full reindex
        (delete_project_data) clears those.
        """
        if not versions:
            return
        await self.execute_write(
            f"MATCH (p:{NodeLabel.PROJECT} {{uid: $project}})-[r:{RelType.DEPENDS_ON}]->"
            f"(:{NodeLabel.EXTERNAL_PACKAGE}) DELETE r",
            {"project": project_name},
        )
        params = [{"uid": f"{project_name}:ext/{pkg}", "version": ver} for pkg, ver in versions.items()]
        if (ctx := self._overlays.get(project_name)) is not None:
            params = await self._overlay_package_versions(project_name, ctx, versions, params)
        await self.execute_write(
            f"UNWIND $items AS item "
            f"MATCH (p:{NodeLabel.PROJECT} {{uid: $project}}), "
            f"(ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: item.uid}}) "
            f"MERGE (p)-[d:{RelType.DEPENDS_ON}]->(ep) "
            "SET d.version = item.version",
            {"project": project_name, "items": params},
        )

    async def _overlay_package_versions(
        self,
        project_name: str,
        ctx: OverlayContext,
        versions: dict[str, str],
        params: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """An overlay's manifest against its base's packages (ADR-0057, plan PR8a, G6).

        The overlay mints an ExternalPackage only for an import its base never made
        (``_reuse_base_stubs``), so most of its declared packages are the base's. Each is
        restated as ``OVL_DEPENDS_ON {view, version}`` from the overlay's Project node, after
        dropping the previous set of its own view -- a replace, like the plain edges. Returns
        the rows left for the plain write: the packages the overlay holds itself.
        """
        ovl = overlay_type(RelType.DEPENDS_ON)
        await self.execute_write(
            f"MATCH (p:{NodeLabel.PROJECT} {{uid: $project}})-[r:{ovl} {{view: $project}}]->"
            f"(:{NodeLabel.EXTERNAL_PACKAGE}) DELETE r",
            {"project": project_name},
        )
        in_base = [{"uid": f"{ctx.base}:ext/{pkg}", "version": ver} for pkg, ver in versions.items()]
        rows = await self.execute(
            f"UNWIND $uids AS u MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: u}}) RETURN ep.uid AS uid",
            {"uids": [p["uid"] for p in (*params, *in_base)]},
        )
        found = {r["uid"] for r in rows}
        base_rows = [b for own, b in zip(params, in_base, strict=True) if own["uid"] not in found and b["uid"] in found]
        if base_rows:
            await self.execute_write(
                f"UNWIND $items AS item "
                f"MATCH (p:{NodeLabel.PROJECT} {{uid: $project}}), "
                f"(ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: item.uid}}) "
                f"MERGE (p)-[d:{ovl} {{view: $project}}]->(ep) "
                "SET d.version = item.version",
                {"project": project_name, "items": base_rows},
            )
        return [own for own in params if own["uid"] in found]

    async def upsert_external_stubs(
        self,
        project_name: str,
        package: str,
        symbols: list[dict[str, Any]],
        *,
        version: str = "",
        source: str = "",
    ) -> int:
        """Attach a package's public entrypoints to its ExternalPackage. Returns rows written.

        The stub is **not a new node type** -- it is a signature on the `ExternalSymbol`
        the resolver already mints for an imported name, plus a node for each entrypoint
        nothing has imported yet. That is what makes "what can I call on this" answerable
        without a second model to keep in sync, and it means a symbol the project actually
        imports and one it merely could both answer a search the same way.

        `MERGE` rather than `CREATE`: `resolve_imports` has usually created the node for an
        imported name already, and the stub pass is filling it in. Properties are SET
        unconditionally so a re-read after a dependency upgrade replaces a stale signature
        rather than accumulating beside it.

        `stub_version` on the package is the invalidation key. The source is in
        site-packages, not the repo, so no `file_hash` gate covers it -- without this a stub
        parsed from numpy 2.4 would persist silently across an upgrade to 2.5. `stub_source`
        records which shape was read (`bundled-pyi`, `source`, ...) so a graph can be asked
        what its coverage actually rests on.
        """
        if not symbols:
            return 0
        # *package* arrives ecosystem-qualified (`pypi/httpx`) because that is what
        # addresses the node. The `package` PROPERTY stays the bare import name, which is
        # what `resolve_imports` writes and what every symbol-to-package read matches on.
        pkg_uid = f"{project_name}:ext/{package}"
        bare = package.partition("/")[2] or package
        await self.execute_write(
            f"UNWIND $symbols AS sym "
            f"MERGE (n:{NodeLabel.EXTERNAL_SYMBOL}:{NodeLabel.ENTITY} {{uid: sym.uid}}) "
            f"ON CREATE SET n.project_name = $proj, n.qualified_name = sym.qualified_name, "
            f"n.name = sym.name, n.package = $pkg "
            f"SET n.kind = sym.kind, n.signature = sym.signature, n.docstring = sym.docstring, "
            f"n.stub = true "
            f"WITH n "
            f"MATCH (p:{NodeLabel.EXTERNAL_PACKAGE} {{uid: $pkg_uid}}) "
            f"MERGE (p)-[:{RelType.CONTAINS}]->(n)",
            {"symbols": symbols, "proj": project_name, "pkg": bare, "pkg_uid": pkg_uid},
        )
        await self.execute_write(
            f"MATCH (p:{NodeLabel.EXTERNAL_PACKAGE} {{uid: $pkg_uid}}) "
            "SET p.stub_version = $version, p.stub_source = $source, p.stub_symbols = $count",
            {"pkg_uid": pkg_uid, "version": version, "source": source, "count": len(symbols)},
        )
        return len(symbols)

    async def get_stubbed_package_versions(self, project_name: str) -> dict[str, str]:
        """``{ecosystem}/{name}`` -> the distribution version its stub was read from.

        Keyed by the qualified name's tail rather than the bare name (ATL-194), so it
        addresses the same node the caller writes with ``{project}:ext/{key}`` and two
        ecosystems sharing a name cannot mark each other as already read.

        The caller skips a package whose installed version still matches, which is what
        keeps the stub pass off the critical path of an ordinary re-index: reading 30
        packages costs ~6s, and almost none of them changed.
        """
        records = await self.execute(
            f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{project_name: $proj}}) "
            "WHERE ep.stub_version IS NOT NULL "
            "RETURN ep.qualified_name AS qn, ep.stub_version AS version",
            {"proj": project_name},
        )
        return {r["qn"].removeprefix("ext/"): r["version"] for r in records}

    async def classify_external_package_provenance(self, project_name: str) -> dict[str, int]:
        """Stamp ``provenance`` on every ExternalPackage in *project_name*. Returns the tally.

        Run after ``update_external_package_versions``, because "declared" means the
        DEPENDS_ON edge that call writes -- classifying first would mark every package
        transitive and then never revisit it.

        One statement rather than three: the classification is a CASE over data already on
        the node and its edges, so there is nothing to fetch and nothing to decide in
        Python. Re-running is idempotent -- SET replaces, and a package whose manifest
        entry disappeared is re-stamped rather than keeping a stale `declared`.
        """
        await self.execute_write(
            f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{project_name: $p}}) "
            f"OPTIONAL MATCH (:{NodeLabel.PROJECT} {{uid: $p}})-[d:{RelType.DEPENDS_ON}]->(ep) "
            "SET ep.provenance = CASE "
            f"  WHEN d IS NOT NULL THEN '{PROVENANCE_DECLARED}' "
            f"  WHEN ep.name IN $stdlib THEN '{PROVENANCE_STDLIB}' "
            f"  ELSE '{PROVENANCE_UNDECLARED}' END",
            {"p": project_name, "stdlib": sorted(STDLIB_MODULE_NAMES)},
        )
        records = await self.execute(
            f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{project_name: $p}}) "
            "RETURN ep.provenance AS provenance, count(ep) AS n",
            {"p": project_name},
        )
        return {r["provenance"]: r["n"] for r in records if r["provenance"]}

    async def get_package_dependents(
        self,
        name: str = "",
        *,
        min_projects: int = 1,
        exclude_stdlib: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Which indexed projects depend on an external package, and at which version.

        The cross-repo question ATL-088 exists to answer -- "who depends on numpy across
        all my repos" -- without globalizing the node. Each project owns its own
        ``ExternalPackage`` node, so the answer is a group-by on ``ep.name``, which is an
        indexed seek when a name is given (764 nodes on the reference graph, ~4ms).

        ``import_sites`` counts distinct importers, and must span BOTH shapes an import
        takes: ``import pathlib`` attaches an IMPORTS edge to the package, while
        ``from pathlib import Path`` attaches it to an ExternalSymbol the package
        CONTAINS. Counting only the first reported **0 importers for pathlib in a project
        with 65** -- the node exists solely because something imported out of it. The two
        sets are unioned by uid rather than summed, because a module doing both is one
        importer.

        Two things are deliberately separate in the output. ``version`` comes from the
        ``Project -[DEPENDS_ON]-> ExternalPackage`` edge and is what the project's
        *manifest* pins; it is ``None`` for the large majority of packages, which have no
        manifest entry at all -- every Go/Java/PHP coordinate, the whole standard library,
        and anything imported but undeclared. ``import_sites`` counts what actually
        imports it. A package with a version and no imports is declared and unused; one
        with imports and no version is used and undeclared, or is stdlib.

        Both OPTIONAL for that reason: a plain MATCH would silently shrink the answer to
        the packages someone happened to pin, which is the trap ``get_structure_data``
        already records for the same edge.

        ``stdlib`` marks a name that ships with Python. It is reported rather than
        filtered here, because "outside this project" and "not a dependency" are different
        claims and the caller decides which it wants -- but it is reported on every row,
        because a report whose five most shared entries are ``json``, ``pathlib``,
        ``time``, ``collections`` and ``datetime`` is answering a question nobody asked.
        Python-shaped; see :data:`~code_atlas.schema.STDLIB_MODULE_NAMES`.

        ``exclude_stdlib`` is applied **here rather than by the caller**, because the limit
        has to count rows somebody asked for. Filtering afterwards silently returns fewer:
        measured, ``--no-stdlib --limit 6`` gave one package, because six of the seven
        rows fetched were stdlib and the cut had already happened.
        """
        name_clause = " WHERE ep.name = $name" if name else ""
        records = await self.execute(
            f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE}){name_clause} "
            f"OPTIONAL MATCH (ep)<-[:{RelType.IMPORTS}]-(direct) "
            "WITH ep, collect(DISTINCT direct.uid) AS directs "
            f"OPTIONAL MATCH (ep)-[:{RelType.CONTAINS}]->(:{NodeLabel.EXTERNAL_SYMBOL})"
            f"<-[:{RelType.IMPORTS}]-(via) "
            "WITH ep, directs, collect(DISTINCT via.uid) AS vias "
            f"OPTIONAL MATCH (:{NodeLabel.PROJECT} {{uid: ep.project_name}})-[dep:{RelType.DEPENDS_ON}]->(ep) "
            "WITH ep.name AS package, ep.ecosystem AS ecosystem, ep.project_name AS project, dep.version AS version, "
            "size(directs + [u IN vias WHERE NOT u IN directs]) AS import_sites "
            # Grouped by (name, ecosystem) since ATL-194 -- see the SQLite mirror's comment.
            "WITH package, ecosystem, "
            "collect({project: project, version: version, import_sites: import_sites}) AS projects "
            "WHERE size(projects) >= $min_projects AND NOT package IN $stdlib "
            "RETURN package, ecosystem, projects, size(projects) AS project_count "
            "ORDER BY project_count DESC, package ASC, ecosystem ASC "
            "LIMIT $limit",
            {
                "name": name,
                "min_projects": min_projects,
                # An empty list filters nothing, so the query needs no branch.
                "stdlib": sorted(STDLIB_MODULE_NAMES) if exclude_stdlib else [],
                "limit": limit,
            },
        )
        return [
            {
                "package": r["package"],
                "ecosystem": r["ecosystem"] or "",
                "stdlib": r["package"] in STDLIB_MODULE_NAMES,
                "project_count": r["project_count"],
                "projects": sorted(
                    ({**p} for p in r["projects"]),
                    key=lambda p: (-(p.get("import_sites") or 0), p.get("project") or ""),
                ),
            }
            for r in records
        ]

    # -- Cross-project import resolution helpers --------------------------------

    async def _resolve_cross_project_read_phase(
        self,
        project_names: list[str],
        pkg_to_project: dict[str, str],
    ) -> tuple[list[dict[str, str]], dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
        """Batch-read stubs and resolve real entities for cross-project imports.

        Returns ``(matched_eps, sym_to_real, ep_to_real_pkg)`` where *matched_eps* are the
        ExternalPackage stubs that matched a sibling package, *sym_to_real* maps
        ExternalSymbol uid → ``(real entity uid, owning project)``, and *ep_to_real_pkg*
        maps ExternalPackage uid → ``(real Package uid, owning project)``.

        The owning project rides along because the rewrite below needs it to scope which
        importers it may re-point. It is available here for free -- every stub was read
        with its ``project_name`` -- and deriving it later by splitting the uid on ``":"``
        would make the rewrite depend on the uid *shape*, which is exactly the dependency
        ATL-088 exists to remove.
        """
        # Fetch ALL ExternalPackage stubs across all projects in one query
        all_ext_pkgs = await self.execute(
            f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE}) "
            "WHERE ep.project_name IN $projects "
            "RETURN ep.name AS name, ep.uid AS uid, ep.project_name AS proj",
            {"projects": project_names},
        )

        # Filter to those matching a sibling package (not self)
        matched_eps: list[dict[str, str]] = [
            {"name": ep["name"], "uid": ep["uid"], "proj": ep["proj"], "target": target}
            for ep in all_ext_pkgs
            if (target := pkg_to_project.get(ep["name"])) is not None and target != ep["proj"]
        ]
        if not matched_eps:
            return [], {}, {}

        # Build fast lookup: (proj, pkg_name) → target_project
        ep_target_map: dict[tuple[str, str], str] = {(ep["proj"], ep["name"]): ep["target"] for ep in matched_eps}

        # Fetch ALL ExternalSymbol stubs for matched packages in one query
        ep_keys = [{"proj": ep["proj"], "pkg": ep["name"]} for ep in matched_eps]
        all_ext_syms = await self.execute(
            f"UNWIND $keys AS k "
            f"MATCH (es:{NodeLabel.EXTERNAL_SYMBOL} {{project_name: k.proj, package: k.pkg}}) "
            "RETURN es.name AS name, es.uid AS uid, "
            "es.project_name AS proj, es.package AS pkg",
            {"keys": ep_keys},
        )

        # Build lookup pairs for bulk entity resolution
        lookup_pairs = [
            {"name": es["name"], "target_project": target, "es_uid": es["uid"], "proj": es["proj"]}
            for es in all_ext_syms
            if (target := ep_target_map.get((es["proj"], es["pkg"])))
        ]

        pkg_rewire = [
            {"ep_uid": ep["uid"], "pkg_name": ep["name"], "target_project": ep["target"], "proj": ep["proj"]}
            for ep in matched_eps
        ]

        # Bulk-resolve real entities for ExternalSymbols.  No LIMIT — Cypher
        # LIMIT is global (one row for the whole UNWIND, not per pair); the
        # dict comprehension dedups multiple name matches per stub instead.
        sym_to_real: dict[str, tuple[str, str]] = {}
        if lookup_pairs:
            real_matches = await self.execute(
                "UNWIND $pairs AS p "
                f"MATCH (n:{NodeLabel.ENTITY} {{project_name: p.target_project, name: p.name}}) "
                f"WHERE NOT n:{NodeLabel.EXTERNAL_PACKAGE} AND NOT n:{NodeLabel.EXTERNAL_SYMBOL} "
                f"AND NOT n:{NodeLabel.RESOURCE_FILE} AND NOT n:{NodeLabel.ENV_VAR} "
                f"AND NOT n:{NodeLabel.PROJECT} AND NOT n:{NodeLabel.SCHEMA_VERSION} "
                "RETURN p.es_uid AS es_uid, n.uid AS real_uid, p.proj AS proj",
                {"pairs": lookup_pairs},
            )
            sym_to_real = {m["es_uid"]: (m["real_uid"], m["proj"]) for m in real_matches}

        # Bulk-resolve real Package nodes for bare package imports
        ep_to_real_pkg: dict[str, tuple[str, str]] = {}
        if pkg_rewire:
            real_pkgs = await self.execute(
                "UNWIND $pairs AS p "
                f"MATCH (pkg:{NodeLabel.PACKAGE} {{project_name: p.target_project, name: p.pkg_name}}) "
                "RETURN p.ep_uid AS ep_uid, pkg.uid AS real_uid, p.proj AS proj",
                {"pairs": pkg_rewire},
            )
            ep_to_real_pkg = {m["ep_uid"]: (m["real_uid"], m["proj"]) for m in real_pkgs}

        return matched_eps, sym_to_real, ep_to_real_pkg

    async def resolve_cross_project_imports(self, project_names: list[str]) -> int:
        """Rewire ExternalPackage/ExternalSymbol stubs that match real entities in sibling projects.

        For each project, finds ExternalPackage stubs whose name matches a Package
        in a sibling project, then rewires IMPORTS edges from ExternalSymbol stubs
        to the real entity. Orphaned stubs (no remaining inbound edges) are deleted.

        Returns a **debug figure, not a contract**: this backend counts one per resolved
        symbol *candidate*, while SQLite counts one per importer edge it actually
        rewrote. They disagree whenever a candidate has no importer -- a stub minted by
        `from pkg import x` has no edge to the package itself, so the package rewrite
        matches nothing and still had a candidate. Counting real rewrites here would need
        `execute_write` to return a row count, or a pre-count query per candidate in a
        pass that already does one write each; neither is worth it for a `logger.debug`
        line, which is its only consumer (`orchestrator.py`). The conformance suite
        therefore compares the resulting *graph*, not this number.
        """
        if len(project_names) < 2:
            return 0

        if overlays := await self._monorepo_overlays(project_names):
            sweeps, rewired = await self._rewire_overlay_cross_project_imports(project_names, overlays)
        else:
            # Build map: package_name → project_name for all projects
            records = await self.execute(
                f"MATCH (pkg:{NodeLabel.PACKAGE}) "
                "WHERE pkg.project_name IN $projects "
                "RETURN pkg.name AS name, pkg.project_name AS project, pkg.qualified_name AS qn",
                {"projects": project_names},
            )
            pkg_to_project: dict[str, str] = {}
            for r in records:
                top_name = r["qn"].split(".")[0] if r["qn"] else r["name"]
                if top_name not in pkg_to_project:
                    pkg_to_project[top_name] = r["project"]

            if not pkg_to_project:
                return 0

            # Batch-read stubs and resolve real entities
            matched_eps, sym_to_real, ep_to_real_pkg = await self._resolve_cross_project_read_phase(
                project_names, pkg_to_project
            )
            if not matched_eps:
                return 0

            # Writes — per-stub for correctness.
            #
            # MERGE, not CREATE. A post-batch resolver has to be idempotent on its own: it
            # runs on every flush, and the rewired edge points at the real entity, so the
            # importer's own per-file rewrite is what used to sweep it. ATL-151 made that
            # rewrite conditional, and an edge nothing deletes plus a CREATE that cannot see
            # it is one extra parallel edge per re-index, forever. Exactly the shape measured
            # in resolve_doc_links (DOCUMENTS 213 -> 432 over three no-op runs); the SQLite
            # port already used INSERT OR IGNORE, so this was also a silent backend divergence.
            # `src.project_name = $proj` scopes each rewrite to the project whose stub this
            # is. Without it the statement re-points EVERY module importing that uid, in any
            # project -- and it was correct only because the uid is `{project}:ext/{name}`, so
            # no other project's module could be holding an edge to it. That is a property of
            # the naming convention, not of this query, and ATL-088 proposes to remove it:
            # under a global `ext/{name}` uid the unscoped form silently re-points sibling
            # repos' imports onto one project's package. Stated here rather than left resting
            # on the uid shape, so the resolver stays correct whichever way that lands.
            rewired = 0
            for es_uid, (real_uid, proj) in sym_to_real.items():
                await self.execute_write(
                    f"MATCH (src:{NodeLabel.MODULE} {{project_name: $proj}})-[r:{RelType.IMPORTS}]->"
                    f"(es:{NodeLabel.EXTERNAL_SYMBOL} {{uid: $es_uid}}) "
                    f"MATCH (real:{NodeLabel.ENTITY} {{uid: $real_uid}}) "
                    f"MERGE (src)-[:{RelType.IMPORTS}]->(real) "
                    "DELETE r",
                    {"es_uid": es_uid, "real_uid": real_uid, "proj": proj},
                )
                rewired += 1

            for ep_uid, (real_uid, proj) in ep_to_real_pkg.items():
                await self.execute_write(
                    f"MATCH (src:{NodeLabel.MODULE} {{project_name: $proj}})-[r:{RelType.IMPORTS}]->"
                    f"(ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: $ep_uid}}) "
                    f"MATCH (real:{NodeLabel.ENTITY} {{uid: $real_uid}}) "
                    f"MERGE (src)-[:{RelType.IMPORTS}]->(real) "
                    "DELETE r",
                    {"ep_uid": ep_uid, "real_uid": real_uid, "proj": proj},
                )
            sweeps = [(ep["proj"], ep["name"], ep["uid"]) for ep in matched_eps]

        # Delete orphaned stubs. An OVL_ edge is a reference too (ADR-0057, plan C14): a base
        # stub an overlay still imports, or a base package an overlay minted a symbol under,
        # stays alive rather than taking the overlay's edge with it. An overlay sweeps only
        # its own stubs (``uid`` None: the matched package was its base's).
        imports = f"{RelType.IMPORTS}|{overlay_type(RelType.IMPORTS)}"
        contains = f"{RelType.CONTAINS}|{overlay_type(RelType.CONTAINS)}"
        for proj, pkg, ep_uid in sweeps:
            await self.execute_write(
                f"MATCH (es:{NodeLabel.EXTERNAL_SYMBOL} {{project_name: $proj, package: $pkg}}) "
                f"WHERE NOT ()-[:{imports}]->(es) "
                "DETACH DELETE es",
                {"proj": proj, "pkg": pkg},
            )
            if ep_uid is None:
                continue
            await self.execute_write(
                f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE} {{uid: $uid}}) "
                f"WHERE NOT ()-[:{imports}]->(ep) AND NOT (ep)-[:{contains}]->() "
                "DETACH DELETE ep",
                {"uid": ep_uid},
            )

        logger.debug(
            "Cross-project import resolution: {} imports rewired across {} projects", rewired, len(project_names)
        )
        return rewired

    async def _monorepo_overlays(self, project_names: list[str]) -> dict[str, tuple[str, frozenset[str]]]:
        """``{overlay: (base, shadow set)}`` for the monorepo projects that are overlays -- a worktree's
        root and sub-projects, each paired with its base's by path (``Eligibility.base_subs``).

        Empty, at no cost, for a full checkout: the monorepo passes then send what they always did.
        """
        out: dict[str, tuple[str, frozenset[str]]] = {}
        for project in project_names:
            if project in self._overlays and (overlay := await self._overlay_candidates(project)) is not None:
                out[project] = (overlay[0].base, frozenset(overlay[1]))
        return out

    async def _rewire_overlay_cross_project_imports(
        self, project_names: list[str], overlays: Mapping[str, tuple[str, frozenset[str]]]
    ) -> tuple[list[tuple[str, str, str | None]], int]:
        """``resolve_cross_project_imports`` for a worktree's monorepo (ADR-0057, plan PR8b).

        A sub-project's package is its overlay's own Package or, outside the shadow set, its
        base sub's -- a sibling whose files are unchanged holds no Package of its own. The
        stubs to rewire are the ones an overlay module imports: its own (plain IMPORTS) and its
        base's, which it reached by ``OVL_IMPORTS`` of its view. Each resolves to the target
        sub's own entity first, else to its base sub's outside the shadow set, and the
        rewired edge is plain IMPORTS to an overlay node and ``OVL_IMPORTS {view}`` to a base
        node. A sub-project never resolves into its own base: that is not a sibling.

        Returns the orphan sweeps to run, ``(project, package, own package uid | None)`` --
        never a base stub -- and the number of symbol imports rewired.
        """
        owner = {base: project for project, (base, _) in overlays.items()}

        def hidden(project: str, fp: str | None) -> bool:
            """A base sub's row in a file its overlay shadows."""
            return project in owner and fp in overlays[owner[project]][1]

        pkg_to_project: dict[str, str] = {}
        for projects in (project_names, sorted(owner)):
            for r in await self.execute(
                f"MATCH (pkg:{NodeLabel.PACKAGE}) "
                "WHERE pkg.project_name IN $projects "
                "RETURN pkg.name AS name, pkg.project_name AS project, pkg.qualified_name AS qn, pkg.file_path AS fp",
                {"projects": projects},
            ):
                if hidden(r["project"], r["fp"]):
                    continue
                top_name = r["qn"].split(".")[0] if r["qn"] else r["name"]
                pkg_to_project.setdefault(top_name, owner.get(r["project"], r["project"]))
        if not pkg_to_project:
            return [], 0

        ovl_imports = overlay_type(RelType.IMPORTS)
        stubs: list[dict[str, Any]] = []
        for label, pkg_key in ((NodeLabel.EXTERNAL_SYMBOL, "s.package"), (NodeLabel.EXTERNAL_PACKAGE, "s.name")):
            for r in await self.execute(
                f"MATCH (src:{NodeLabel.MODULE})-[r:{RelType.IMPORTS}|{ovl_imports}]->(s:{label}) "
                "WHERE src.project_name IN $projects AND (NOT type(r) STARTS WITH 'OVL_' OR r.view = src.project_name) "
                f"RETURN DISTINCT src.project_name AS proj, type(r) AS rt, s.uid AS uid, s.name AS name, "
                f"{pkg_key} AS pkg, s.project_name AS owner",
                {"projects": project_names},
            ):
                target = pkg_to_project.get(r["pkg"])
                if target is not None and target != r["proj"]:
                    stubs.append({**r, "label": label, "target": target})

        found = await self._overlay_sibling_entities(stubs, overlays)
        rewired = 0
        for s in stubs:
            real = found.get((s["label"].value, s["target"], s["name"]))
            if real is None:
                continue
            real_uid, into_base = real
            view_filter = "WHERE r.view = $proj " if s["rt"] == ovl_imports else ""
            rel = f"{ovl_imports} {{view: $proj}}" if into_base else f"{RelType.IMPORTS}"
            await self.execute_write(
                f"MATCH (src:{NodeLabel.MODULE} {{project_name: $proj}})-[r:{s['rt']}]->"
                f"(s:{s['label']} {{uid: $stub_uid}}) {view_filter}"
                f"MATCH (real:{NodeLabel.ENTITY} {{uid: $real_uid}}) "
                f"MERGE (src)-[:{rel}]->(real) "
                "DELETE r",
                {"stub_uid": s["uid"], "real_uid": real_uid, "proj": s["proj"]},
            )
            if s["label"] == NodeLabel.EXTERNAL_SYMBOL:
                rewired += 1

        # Every package stub of the overlays' own that names a sibling, imported or not (as the
        # full pass sweeps every matched one), and for a base stub only the overlay's own
        # symbols under that package name.
        sweeps: set[tuple[str, str, str | None]] = {(s["proj"], s["pkg"], None) for s in stubs}
        for r in await self.execute(
            f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE}) "
            "WHERE ep.project_name IN $projects "
            "RETURN ep.name AS name, ep.uid AS uid, ep.project_name AS proj",
            {"projects": project_names},
        ):
            if pkg_to_project.get(r["name"]) not in (None, r["proj"]):
                sweeps.discard((r["proj"], r["name"], None))
                sweeps.add((r["proj"], r["name"], r["uid"]))
        return sorted(sweeps, key=lambda t: (t[0], t[1], t[2] or "")), rewired

    async def _overlay_sibling_entities(
        self, stubs: list[dict[str, Any]], overlays: Mapping[str, tuple[str, frozenset[str]]]
    ) -> dict[tuple[str, str, str], tuple[str, bool]]:
        """``(stub label, target sub, name) -> (real uid, in base)`` for the stubs of
        :meth:`_rewire_overlay_cross_project_imports`: an ExternalSymbol's entity, an
        ExternalPackage's Package -- the target sub's own first, then its base sub's outside
        the shadow set. The entity read is the full pass's (``_resolve_cross_project_read_phase``)."""
        entity = (
            f"MATCH (n:{NodeLabel.ENTITY} {{project_name: p.project, name: p.name}}) "
            f"WHERE NOT n:{NodeLabel.EXTERNAL_PACKAGE} AND NOT n:{NodeLabel.EXTERNAL_SYMBOL} "
            f"AND NOT n:{NodeLabel.RESOURCE_FILE} AND NOT n:{NodeLabel.ENV_VAR} "
            f"AND NOT n:{NodeLabel.PROJECT} AND NOT n:{NodeLabel.SCHEMA_VERSION} "
        )
        package = f"MATCH (n:{NodeLabel.PACKAGE} {{project_name: p.project, name: p.name}}) "
        found: dict[tuple[str, str, str], tuple[str, bool]] = {}
        for label, match in ((NodeLabel.EXTERNAL_SYMBOL, entity), (NodeLabel.EXTERNAL_PACKAGE, package)):
            pairs: list[dict[str, Any]] = []
            for target, name in sorted({(s["target"], s["name"]) for s in stubs if s["label"] == label}):
                pairs.append({"project": target, "name": name, "target": target, "in_base": False})
                if target in overlays:
                    pairs.append({"project": overlays[target][0], "name": name, "target": target, "in_base": True})
            if not pairs:
                continue
            rows = await self.execute(
                f"UNWIND $pairs AS p {match}"
                "RETURN p.target AS target, p.name AS name, p.in_base AS in_base, n.uid AS uid, n.file_path AS fp",
                {"pairs": pairs},
            )
            for r in sorted(rows, key=lambda r: bool(r["in_base"])):  # the overlay's own rows win
                key = (label.value, r["target"], r["name"])
                if key in found or (r["in_base"] and r["fp"] in overlays[r["target"]][1]):
                    continue
                found[key] = (r["uid"], bool(r["in_base"]))
        return found

    async def resolve_warehouse_objects(self, project_names: list[str]) -> int:  # noqa: PLR0912
        """Rewire warehouse-object stubs onto the pipeline models that produce them.

        A BI table names the warehouse object it loads from, and a dbt model names the
        object it produces, and nothing in either file mentions the other. This is the
        pass that joins them -- and it has to run at monorepo level, because the two live
        in different sub-projects and every per-project resolver is scoped to one.

        The join is a case fold, and that is not a shortcut: warehouse identifiers are
        conventionally upper case and dbt model names lower case, so the same object is
        written two ways by two tools. *Conventionally* -- there is no rule -- which is why
        an ambiguous match is graded rather than picked, and an unmatched one is left
        standing.

        Three outcomes, and the two that are not a match matter as much as the one that is:

        * **One producer.** ``dbt_model -FEEDS-> table``, the stub's IMPORTS edge deleted,
          and the stub itself removed once nothing else points at it.
        * **Several.** No edge. The stub survives carrying ``confidence: "ambiguous"``, so
          the collision is a queryable fact instead of a coin flip. Two sub-projects owning
          a model of the same name is a real thing in a monorepo.
        * **None.** The stub survives, and that is the feature: a BI table reading an
          object no model produces is hand-built or is drift, and either way somebody
          wants to know.

        Returns the number of FEEDS edges written.
        """
        if not project_names:
            return 0

        # A worktree's monorepo (ADR-0057, plan PR8b): its tables reach a base stub by their
        # OVL_IMPORTS, the producers are its own and its base subs' outside the shadow set,
        # and a FEEDS from a base model is OVL_FEEDS of the table's project. Empty for a full
        # checkout, which sends exactly the statements it always did.
        overlays = await self._monorepo_overlays(project_names)
        ovl_imports = overlay_type(RelType.IMPORTS)
        if overlays:
            stubs = await self.execute(
                f"MATCH (t:{NodeLabel.ENTITY})-[r:{RelType.IMPORTS}|{ovl_imports}]->(es:{NodeLabel.EXTERNAL_SYMBOL}) "
                "WHERE t.project_name IN $projects AND es.qualified_name STARTS WITH $prefix "
                "AND (NOT type(r) STARTS WITH 'OVL_' OR r.view = t.project_name) "
                "RETURN t.uid AS table_uid, es.uid AS stub_uid, es.qualified_name AS qn, "
                "type(r) AS rt, t.project_name AS view",
                {"projects": project_names, "prefix": _WAREHOUSE_PREFIX},
            )
        else:
            stubs = await self.execute(
                f"MATCH (t:{NodeLabel.ENTITY})-[r:{RelType.IMPORTS}]->(es:{NodeLabel.EXTERNAL_SYMBOL}) "
                "WHERE t.project_name IN $projects AND es.qualified_name STARTS WITH $prefix "
                "RETURN t.uid AS table_uid, es.uid AS stub_uid, es.qualified_name AS qn",
                {"projects": project_names, "prefix": _WAREHOUSE_PREFIX},
            )
        if not stubs:
            return 0

        producers = await self.execute(
            f"MATCH (m:{NodeLabel.TYPE_DEF}) WHERE m.project_name IN $projects AND m.kind IN $kinds "
            "RETURN m.name AS name, m.uid AS uid",
            {"projects": project_names, "kinds": list(_WAREHOUSE_PRODUCER_KINDS)},
        )
        base_models: set[str] = set()
        if overlays:
            owner = {base: project for project, (base, _) in overlays.items()}
            in_base = [
                row
                for row in await self.execute(
                    f"MATCH (m:{NodeLabel.TYPE_DEF}) WHERE m.project_name IN $projects AND m.kind IN $kinds "
                    "RETURN m.name AS name, m.uid AS uid, m.project_name AS project, m.file_path AS fp",
                    {"projects": sorted(owner), "kinds": list(_WAREHOUSE_PRODUCER_KINDS)},
                )
                if row["fp"] not in overlays[owner[row["project"]]][1]
            ]
            producers = [*producers, *in_base]
            base_models = {row["uid"] for row in in_base}
        by_name: dict[str, set[str]] = defaultdict(set)
        for row in producers:
            if row["name"]:
                by_name[row["name"].strip().lower()].add(row["uid"])

        written = 0
        ambiguous: list[dict[str, str]] = []
        ambiguous_ovl: list[dict[str, str]] = []
        for stub in stubs:
            obj = stub["qn"][len(_WAREHOUSE_PREFIX) :].strip().lower()
            candidates = by_name.get(obj, set())
            via_ovl = stub.get("rt") == ovl_imports
            if len(candidates) != 1:
                if candidates:
                    (ambiguous_ovl if via_ovl else ambiguous).append(
                        {"stub_uid": stub["stub_uid"], "table_uid": stub["table_uid"]}
                    )
                continue
            model_uid = next(iter(candidates))
            feeds = f"{overlay_type(RelType.FEEDS)} {{view: $v}}" if model_uid in base_models else f"{RelType.FEEDS}"
            imports = f"{ovl_imports} {{view: $v}}" if via_ovl else f"{RelType.IMPORTS}"
            params = {"model_uid": model_uid, "table_uid": stub["table_uid"], "stub_uid": stub["stub_uid"]}
            # MERGE, not CREATE: this runs on every flush and nothing else sweeps the
            # edge, so a CREATE would add one parallel edge per re-index, forever.
            await self.execute_write(
                f"MATCH (m:{NodeLabel.ENTITY} {{uid: $model_uid}}), (t:{NodeLabel.ENTITY} {{uid: $table_uid}}) "
                f"MERGE (m)-[:{feeds}]->(t) "
                f"WITH t MATCH (t)-[r:{imports}]->(es {{uid: $stub_uid}}) DELETE r",
                {**params, "v": stub["view"]} if overlays else params,
            )
            written += 1

        for rows, rel in ((ambiguous, RelType.IMPORTS.value), (ambiguous_ovl, ovl_imports)):
            if rows:
                await self.execute_write(
                    f"UNWIND $rows AS row MATCH (t:{NodeLabel.ENTITY} {{uid: row.table_uid}})-[r:{rel}]->"
                    f"(es {{uid: row.stub_uid}}) SET r.confidence = 'ambiguous'",
                    {"rows": rows},
                )

        # Only stubs nothing points at any more. A warehouse object read by two tables
        # where only one resolved must keep its stub for the other -- an overlay's table
        # included: its OVL_IMPORTS is a reference too (plan C14). An overlay sweeps only its
        # own projects' stubs; it never deletes a base node.
        imports_any = f"{RelType.IMPORTS}|{ovl_imports}"
        if overlays:
            await self.execute_write(
                f"MATCH (es:{NodeLabel.EXTERNAL_SYMBOL}) WHERE es.project_name IN $projects "
                "AND es.qualified_name STARTS WITH $prefix "
                f"AND NOT ()-[:{imports_any}]->(es) DETACH DELETE es",
                {"projects": project_names, "prefix": _WAREHOUSE_PREFIX},
            )
        else:
            await self.execute_write(
                f"MATCH (es:{NodeLabel.EXTERNAL_SYMBOL}) WHERE es.qualified_name STARTS WITH $prefix "
                f"AND NOT ()-[:{imports_any}]->(es) DETACH DELETE es",
                {"prefix": _WAREHOUSE_PREFIX},
            )
        logger.debug(
            "Warehouse resolution: {} FEEDS edge(s) written, {} ambiguous, {} stub(s) seen",
            written,
            len(ambiguous),
            len(stubs),
        )
        return written

    async def create_depends_on_edges(self, project_names: list[str]) -> int:
        """Create DEPENDS_ON edges between Project nodes based on cross-project IMPORTS.

        Queries all IMPORTS edges where source and target have different project_names,
        then creates DEPENDS_ON between the corresponding Project nodes.

        Returns the count of DEPENDS_ON edges created.
        """
        if len(project_names) < 2:
            return 0
        if overlays := await self._monorepo_overlays(project_names):
            return await self._overlay_depends_on_edges(project_names, overlays)

        # Delete existing DEPENDS_ON edges between these projects. Both endpoints are
        # label-constrained, which is what keeps this disjoint from the Project ->
        # ExternalPackage version edges that share the type (v18): relax either label
        # and every monorepo index silently wipes the manifest versions.
        await self.execute_write(
            f"MATCH (a:{NodeLabel.PROJECT})-[r:{RelType.DEPENDS_ON}]->(b:{NodeLabel.PROJECT}) "
            "WHERE a.name IN $projects AND b.name IN $projects "
            "DELETE r",
            {"projects": project_names},
        )

        # Find all cross-project import pairs
        records = await self.execute(
            f"MATCH (src)-[:{RelType.IMPORTS}]->(tgt) "
            "WHERE src.project_name IN $projects AND tgt.project_name IN $projects "
            "AND src.project_name <> tgt.project_name "
            "RETURN DISTINCT src.project_name AS from_proj, tgt.project_name AS to_proj",
            {"projects": project_names},
        )

        if not records:
            return 0

        # Create DEPENDS_ON edges
        edges = [{"from_proj": r["from_proj"], "to_proj": r["to_proj"]} for r in records]
        await self.execute_write(
            f"UNWIND $edges AS e "
            f"MATCH (a:{NodeLabel.PROJECT} {{name: e.from_proj}}), "
            f"(b:{NodeLabel.PROJECT} {{name: e.to_proj}}) "
            f"CREATE (a)-[:{RelType.DEPENDS_ON}]->(b)",
            {"edges": edges},
        )

        logger.debug("Created {} DEPENDS_ON edge(s) between projects", len(edges))
        return len(edges)

    async def _overlay_depends_on_edges(
        self, project_names: list[str], overlays: Mapping[str, tuple[str, frozenset[str]]]
    ) -> int:
        """``create_depends_on_edges`` for a worktree's monorepo (ADR-0057, plan PR8b, G7).

        An overlay sub-project imports a sibling either in the sibling's own overlay (plain
        IMPORTS) or in the sibling's base (its ``OVL_IMPORTS``), so both are read, each of the
        importer's own view. A dependency on a sibling overlay is plain DEPENDS_ON; one on a
        base sub's Project is ``OVL_DEPENDS_ON {view: importer}``. A sub-project's imports of
        its own base are not a dependency. Both sets are replaced, as the full pass replaces
        its plain one.
        """
        owner = {base: project for project, (base, _) in overlays.items()}
        ovl = overlay_type(RelType.DEPENDS_ON)
        await self.execute_write(
            f"MATCH (a:{NodeLabel.PROJECT})-[r:{RelType.DEPENDS_ON}]->(b:{NodeLabel.PROJECT}) "
            "WHERE a.name IN $projects AND b.name IN $projects "
            "DELETE r",
            {"projects": project_names},
        )
        await self.execute_write(
            f"MATCH (a:{NodeLabel.PROJECT})-[r:{ovl}]->(b:{NodeLabel.PROJECT}) "
            "WHERE a.name IN $projects AND r.view = a.name "
            "DELETE r",
            {"projects": project_names},
        )
        records = await self.execute(
            f"MATCH (src)-[r:{RelType.IMPORTS}|{overlay_type(RelType.IMPORTS)}]->(tgt) "
            "WHERE src.project_name IN $projects AND tgt.project_name IN $targets "
            "AND src.project_name <> tgt.project_name "
            "AND (NOT type(r) STARTS WITH 'OVL_' OR r.view = src.project_name) "
            "RETURN DISTINCT src.project_name AS from_proj, tgt.project_name AS to_proj",
            {"projects": project_names, "targets": sorted({*project_names, *owner})},
        )
        edges = [
            {"from_proj": r["from_proj"], "to_proj": r["to_proj"]}
            for r in records
            if owner.get(r["to_proj"], r["to_proj"]) != r["from_proj"]
        ]
        for into_base, rel, view in ((False, RelType.DEPENDS_ON.value, ""), (True, ovl, " {view: e.from_proj}")):
            group = [e for e in edges if (e["to_proj"] in owner) is into_base]
            if group:
                await self.execute_write(
                    f"UNWIND $edges AS e "
                    f"MATCH (a:{NodeLabel.PROJECT} {{name: e.from_proj}}), "
                    f"(b:{NodeLabel.PROJECT} {{name: e.to_proj}}) "
                    f"MERGE (a)-[:{rel}{view}]->(b)",
                    {"edges": group},
                )
        logger.debug("Created {} DEPENDS_ON edge(s) between overlay projects", len(edges))
        return len(edges)

    # -- Detector enrichment helpers -------------------------------------------

    async def apply_property_enrichments(self, enrichments: list[PropertyEnrichment]) -> None:
        """Apply property enrichments from detectors to existing entity nodes.

        Batches all enrichments into a single UNWIND query.
        Uses ``+=`` (map merge) so existing properties are preserved.
        """
        items = [{"uid": e.qualified_name, "props": e.properties} for e in enrichments if e.properties]
        if items:
            await self.execute_write(
                f"UNWIND $items AS item MATCH (n:{NodeLabel.ENTITY} {{uid: item.uid}}) SET n += item.props",
                {"items": items},
            )

    # -- Detector lookups (parsing/languages/*.py) -----------------------------

    async def find_entity_uids(self, project_name: str, wanted: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
        """Exact ``(label, name)`` -> uid lookups, one round-trip per distinct label.

        Used by parsing/languages detectors (test_mapping, di_injection) to
        cross-reference entities by name during indexing — plain point lookups,
        distinct from ``get_node_exact_matches`` (which also matches by uid and searches
        every label for the interactive ``get_node`` tool).

        Batched because the singular version it replaces was the **largest single cost
        on this backend**: a full-repo benchmark measured 3,975 of them, 70% of every
        round-trip the run made, and `detectors` was consequently the largest AST phase
        at 27.7s. Each one is a network hop, and the detector already knows every name
        it wants before it asks for the first.

        Invisible on the SQLite backend, where the same 3,975 calls are local lookups
        costing microseconds — which is why this shape survived: the benchmark that could
        see it had only ever been run against SQLite.

        ``collect(...)[0]`` rather than ``LIMIT 1`` because the LIMIT would apply to the
        whole UNWIND rather than per name. Ambiguity between two same-named entities is
        resolved arbitrarily, exactly as the singular version's LIMIT 1 did.

        For an overlay a name its own rows lack is looked up in its base, outside the shadow
        set (ADR-0057, plan PR8b); the edge a detector builds on that uid is written
        ``OVL_<T>`` by ``_create_relationships``.
        """
        if not wanted:
            return {}
        by_label: dict[str, set[str]] = defaultdict(set)
        for label, name in wanted:
            by_label[label].add(name)

        overlay = await self._overlay_candidates(project_name)
        out: dict[tuple[str, str], str] = {}
        for label, names in by_label.items():
            records = await self.execute(
                f"UNWIND $names AS nm MATCH (n:{label} {{project_name: $p, name: nm}}) "
                "WITH nm, collect(n.uid) AS uids RETURN nm AS name, uids[0] AS uid",
                {"p": project_name, "names": sorted(names)},
            )
            for rec in records:
                if rec["uid"]:
                    out[(label, rec["name"])] = rec["uid"]
            missing = sorted(n for n in names if (label, n) not in out)
            if overlay is not None and missing:
                for rec in await self.execute(
                    f"UNWIND $names AS nm MATCH (n:{label} {{project_name: $p, name: nm}}) "
                    "RETURN nm AS name, n.uid AS uid, n.file_path AS fp",
                    {"p": overlay[0].base, "names": missing},
                ):
                    if rec["uid"] and rec["fp"] not in overlay[1]:
                        out.setdefault((label, rec["name"]), rec["uid"])
        return out

    async def find_overridden_method(
        self, project_name: str, bases: list[str], method_name: str
    ) -> tuple[str, list[str]] | None:
        """First same-named method defined on any of *bases* — parsing/languages/
        python.py's ``ClassOverridesDetector`` (OVERRIDES/IMPLEMENTS detection).

        Returns ``(uid, tags)``; *tags* carries decorator info (e.g.
        ``decorator:abstractmethod``) the detector uses to distinguish
        IMPLEMENTS from OVERRIDES.

        An overlay falls back to its base's unshadowed TypeDefs when its own define none such
        method (ADR-0057, plan PR8b): their plain members outside the shadow set, and the
        members the overlay itself added to them by ``OVL_DEFINES`` of its view.
        """
        records = await self.execute(
            "MATCH (base:TypeDef {project_name: $p})-[:DEFINES]->(m:Callable) "
            "WHERE base.name IN $bases AND m.name = $method "
            "RETURN m.uid AS uid, m.tags AS tags LIMIT 1",
            {"p": project_name, "bases": bases, "method": method_name},
        )
        if not records and (overlay := await self._overlay_candidates(project_name)) is not None:
            ctx, shadow = overlay
            records = [
                r
                for r in await self.execute(
                    f"MATCH (base:{NodeLabel.TYPE_DEF} {{project_name: $b}})"
                    f"-[d:{RelType.DEFINES}|{overlay_type(RelType.DEFINES)}]->(m:{NodeLabel.CALLABLE}) "
                    "WHERE base.name IN $bases AND m.name = $method "
                    f"AND (type(d) = '{RelType.DEFINES}' OR d.view = $p) "
                    "RETURN m.uid AS uid, m.tags AS tags, base.file_path AS base_fp, "
                    "m.file_path AS m_fp, m.project_name = $b AS m_in_base",
                    {"p": project_name, "b": ctx.base, "bases": bases, "method": method_name},
                )
                if r["base_fp"] not in shadow and not (r["m_in_base"] and r["m_fp"] in shadow)
            ][:1]
        if not records:
            return None
        return records[0]["uid"], records[0].get("tags") or []

    # -- Embedding helpers -----------------------------------------------------

    async def get_embedding_config(self) -> tuple[str, int] | None:
        """Read embedding model and dimension from the SchemaVersion node.

        Returns ``(model, dimension)`` or ``None`` if not yet configured.
        Deterministic against duplicate SchemaVersion nodes (pre-fix damage):
        reads the canonical node — highest version, config-bearing preferred —
        never an arbitrary duplicate.
        """
        records = await self.execute(
            f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) "
            f"RETURN sv.embedding_model AS model, sv.embedding_dimension AS dim {_CANONICAL_SCHEMA_VERSION}"
        )
        if not records or records[0]["model"] is None:
            return None
        return (records[0]["model"], records[0]["dim"])

    async def set_embedding_config(self, model: str, dimension: int) -> None:
        """Write embedding model and dimension to the SchemaVersion node.

        The *dimension* half is the authority: vector indices are one per label for
        the whole database and carry a single dimension, so every project must agree
        on it. The *model* half is only the database default, shown by ``status`` and
        ``health_check`` — what a given project actually embedded with lives on its
        own Project node. See ``get_project_embedding_model``.
        """
        await self.execute_write(
            f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.embedding_model = $model, sv.embedding_dimension = $dim",
            {"model": model, "dim": dimension},
        )

    async def get_project_embedding_model(self, project: str) -> str | None:
        """Return the embedding model *project* last indexed under, or ``None``.

        Per project, because the model is per project. One shared Memgraph holds
        several, and a global lock made them mutually exclusive: whichever project
        wrote the lock last locked every other one out, with no remedy that did not
        destroy someone else's vectors (ATL-135).
        """
        records = await self.execute(
            f"MATCH (p:{NodeLabel.PROJECT} {{name: $project}}) RETURN p.embedding_model AS model LIMIT 1",
            {"project": project},
        )
        return records[0]["model"] if records else None

    async def set_project_embedding_model(self, project: str, model: str) -> None:
        """Record the embedding model *project* is indexed under."""
        await self.execute_write(
            f"MATCH (p:{NodeLabel.PROJECT} {{name: $project}}) SET p.embedding_model = $model",
            {"project": project, "model": model},
        )

    async def get_embedding_models_by_project(self) -> dict[str, str]:
        """Return ``{project_name: model}`` for every project that has recorded one.

        Used to name the conflicting projects in a lock error. A message saying only
        "model changed from X to Y" cannot be acted on when the cause is another
        project the reader was not thinking about.
        """
        records = await self.execute(
            f"MATCH (p:{NodeLabel.PROJECT}) WHERE p.embedding_model IS NOT NULL "
            "RETURN p.name AS name, p.embedding_model AS model"
        )
        return {r["name"]: r["model"] for r in records if r["name"]}

    async def read_entity_texts(
        self,
        uids: list[str],
        *,
        labels: list[str] | None = None,
        chunk_size: int = 200,
    ) -> list[dict[str, Any]]:
        """Batch-read entity properties needed for embedding.

        ``uids`` must be full uid strings (``project:qualified_name``).
        If *labels* is provided (parallel to *uids*), entities are grouped
        by label so each query uses a label-constrained MATCH, hitting the
        per-label property index on ``uid`` instead of scanning all nodes.

        Queries are chunked to *chunk_size* uids per round-trip to avoid
        query timeouts on large batches.

        Returns list of dicts with keys: ``uid``, ``qualified_name``, ``name``,
        ``signature``, ``docstring``, ``source``, ``tags``, ``kind``, ``_label``,
        ``embed_hash``, ``has_embedding``, ``line_start``, ``file_path``.
        """
        ret = (
            "RETURN n.uid AS uid, n.qualified_name AS qualified_name, n.name AS name, "
            "n.signature AS signature, n.docstring AS docstring, "
            "n.source AS source, n.tags AS tags, "
            f"n.kind AS kind, {primary_label_expr('n')} AS _label, "
            "n.embed_hash AS embed_hash, n.embedding IS NOT NULL AS has_embedding, "
            # For the chunk line span (ATL-138): one more projected property on a query
            # that already runs, rather than a second read.
            "n.line_start AS line_start, "
            # Likewise for the embedding policy's path axis (ATL-166) — the embed stage
            # is the second gate, and it cannot apply a path rule it cannot see.
            "n.file_path AS file_path"
        )

        if labels is None or len(labels) != len(uids):
            # Fallback: the :Entity marker's uid index, chunked
            results: list[dict[str, Any]] = []
            for i in range(0, len(uids), chunk_size):
                chunk = uids[i : i + chunk_size]
                rows = await self.execute(
                    f"UNWIND $uids AS u MATCH (n:{NodeLabel.ENTITY}) WHERE n.uid = u {ret}",
                    {"uids": chunk},
                )
                results.extend(rows)
            return results

        # Group uids by label → one indexed query per label, chunked
        by_label: dict[str, list[str]] = defaultdict(list)
        for uid, lbl in zip(uids, labels, strict=True):
            by_label[lbl].append(uid)

        async def _read_label(lbl: str, group_uids: list[str]) -> list[dict[str, Any]]:
            _assert_valid_label(lbl)
            rows: list[dict[str, Any]] = []
            for i in range(0, len(group_uids), chunk_size):
                chunk = group_uids[i : i + chunk_size]
                rows.extend(
                    await self.execute(
                        f"UNWIND $uids AS u MATCH (n:{lbl}) WHERE n.uid = u {ret}",
                        {"uids": chunk},
                    )
                )
            return rows

        label_results = await asyncio.gather(*[_read_label(lbl, guids) for lbl, guids in by_label.items()])
        return [row for rows in label_results for row in rows]

    async def read_embed_hashes(
        self,
        uids: list[str],
        *,
        labels: list[str] | None = None,
    ) -> dict[str, tuple[str | None, bool]]:
        """Batch-read embed_hash and embedding existence for entities.

        Returns ``{uid: (embed_hash, has_embedding)}`` for each matched node.
        Uses concurrent per-label reads when *labels* is provided.
        """
        ret = "RETURN n.uid AS uid, n.embed_hash AS embed_hash, n.embedding IS NOT NULL AS has_embedding"

        if labels is None or len(labels) != len(uids):
            rows = await self.execute(
                f"UNWIND $uids AS u MATCH (n:{NodeLabel.ENTITY}) WHERE n.uid = u {ret}",
                {"uids": uids},
            )
            return {r["uid"]: (r["embed_hash"], r["has_embedding"]) for r in rows}

        by_label: dict[str, list[str]] = defaultdict(list)
        for uid, lbl in zip(uids, labels, strict=True):
            by_label[lbl].append(uid)

        async def _read_label(lbl: str, group_uids: list[str]) -> list[dict[str, Any]]:
            _assert_valid_label(lbl)
            return await self.execute(
                f"UNWIND $uids AS u MATCH (n:{lbl}) WHERE n.uid = u {ret}",
                {"uids": group_uids},
            )

        label_results = await asyncio.gather(*[_read_label(lbl, guids) for lbl, guids in by_label.items()])
        result: dict[str, tuple[str | None, bool]] = {}
        for rows in label_results:
            for r in rows:
                result[r["uid"]] = (r["embed_hash"], r["has_embedding"])
        return result

    async def find_unembedded_entities(
        self, project_name: str, *, limit: int = 5000, exclude_kinds: Collection[str] = ()
    ) -> list[tuple[str, str, str, str]]:
        """``(uid, label, kind, file_path)`` for entities that should carry a vector but do not.

        Only :data:`~code_atlas.schema._EMBEDDABLE_LABELS` are considered, because that is
        exactly the set the vector indices serve. ``DocFile``/``Package`` do get embedded by
        the AST stage but have no vector index, so re-embedding them would cost API calls
        for a vector nothing can search.

        *exclude_kinds* drops kinds in the query rather than after it, so the ``limit``
        below is spent on entities that actually need a vector. It matters: on a repo where
        the embedding policy excludes two thousand config nodes, an unfiltered page would be
        mostly those, the caller would re-queue them, the embed stage would drop them again,
        and the reconcile loop would report no progress on every single index (ATL-166).
        Nodes with no ``kind`` at all are kept -- the filter names what to skip, and an
        absent value is not one of those names.
        """
        labels = "|".join(sorted(lbl.value for lbl in _EMBEDDABLE_LABELS))
        skip = list(exclude_kinds)
        kind_clause = "AND (n.kind IS NULL OR NOT n.kind IN $skip_kinds) " if skip else ""
        rows = await self.execute(
            f"MATCH (n:{labels}) WHERE n.project_name = $project AND n.embedding IS NULL AND n.uid IS NOT NULL "
            f"{kind_clause}"
            f"RETURN n.uid AS uid, {primary_label_expr('n')} AS label, n.kind AS kind, "
            "n.file_path AS file_path LIMIT $limit",
            {"project": project_name, "limit": limit, "skip_kinds": skip},
        )
        return [(r["uid"], r["label"], r["kind"] or "", r["file_path"] or "") for r in rows]

    async def find_embedded_entities(
        self, project_name: str, *, kinds: Collection[str] = ()
    ) -> list[tuple[str, str, str]]:
        """``(uid, kind, file_path)`` for every node in *project_name* that holds a vector.

        Narrowed to *kinds* when given. Unlike :meth:`find_unembedded_entities` this is not
        restricted to the labels a vector index serves: ``DocFile`` and ``Package`` are
        embedded by the AST stage and have no index, so their vectors are exactly the kind
        of paid-for-and-unsearchable that a reclaim sweep exists to find.

        Uncapped on purpose. A ``LIMIT`` here would make the sweep silently partial, and a
        partial reclaim looks identical to a complete one from the outside.

        Matched on the primary labels rather than on the ``:Entity`` marker, even though the
        marker would be shorter. The marker is indexed on ``uid`` and ``embed_hash`` only
        (``_MARKER_INDEX_PROPERTIES``), so a ``project_name`` predicate under it is a scan of
        every node in the graph — and this runs at the end of *every* index, not on the rare
        destructive path ``clear_embeddings`` serves. Each primary label indexes
        ``project_name`` and ``kind``.

        One statement per label, never ``(n:A|B|...)``. With ``n.kind IN $kinds`` the
        multi-label form plans a union whose every branch scans under a chain of
        ``Unwind`` steps over the list, so its cost explodes with the list's length:
        measured on trading-bot (70k vectors), 1 kind 0.5 s, 3 kinds 12 s, 4 kinds past
        30 s. One label at a time is a plain index scan, 0.06 s for all 13.
        """
        kind_clause = "AND n.kind IN $kinds " if kinds else ""
        found: dict[str, tuple[str, str, str]] = {}
        for label in sorted(lbl.value for lbl in _ENTITY_LABELS):
            rows = await self.execute(
                f"MATCH (n:{label}) WHERE n.project_name = $project AND n.embedding IS NOT NULL "
                f"{kind_clause}"
                "RETURN n.uid AS uid, n.kind AS kind, n.file_path AS file_path",
                {"project": project_name, "kinds": list(kinds)},
            )
            found.update((r["uid"], (r["uid"], r["kind"] or "", r["file_path"] or "")) for r in rows)
        return list(found.values())

    async def clear_embeddings_for_uids(self, uids: list[str]) -> int:
        """Strip the vector, hash and model stamp from *uids*, and delete their chunks.

        The uid-scoped counterpart of :meth:`clear_embeddings`, for the embedding policy's
        reclaim sweep (ATL-166): a node the policy now excludes should stop competing in
        the vector channel without ``--reset-embeddings``, which would re-bill every vector
        in the database for a dimension change nobody made.

        Chunks are deleted rather than stripped, for the same reason ``clear_embeddings``
        gives: a chunk's entire content is its vector.

        Matched on the ``:Entity`` marker: unlabelled, Memgraph scans every node in the
        graph *per uid* -- measured at 0.83 s each on a 131k-node graph, so reclaiming a
        17k-entity ``.archive`` tree would have run for hours and timed out instead.
        """
        if not uids:
            return 0
        unique = list(dict.fromkeys(uids))
        rows = await self.execute(
            f"UNWIND $uids AS u MATCH (n:{NodeLabel.ENTITY}) WHERE n.uid = u AND "
            "(n.embedding IS NOT NULL OR n.embed_hash IS NOT NULL) "
            "REMOVE n.embedding, n.embed_hash, n.embed_model RETURN count(n) AS c",
            {"uids": unique},
        )
        await self.delete_embed_chunks(unique)
        return rows[0]["c"] if rows else 0

    async def write_embeddings(
        self,
        items: list[tuple[str, list[float]]],
        chunk_size: int = 50,
        *,
        labels: list[str] | None = None,
    ) -> None:
        """Batch-write embedding vectors to nodes by uid.

        If *labels* is provided (parallel to *items*), writes are grouped by
        label for index-backed matching.
        """
        if not items:
            return

        if labels is not None and len(labels) == len(items):
            by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for (uid, vec), lbl in zip(items, labels, strict=True):
                by_label[lbl].append({"uid": uid, "vector": vec})
            for lbl, group in by_label.items():
                _assert_valid_label(lbl)
                for i in range(0, len(group), chunk_size):
                    chunk = group[i : i + chunk_size]
                    await self.execute_write(
                        f"UNWIND $items AS item MATCH (n:{lbl}) WHERE n.uid = item.uid SET n.embedding = item.vector",
                        {"items": chunk},
                    )
        else:
            for i in range(0, len(items), chunk_size):
                chunk_items = items[i : i + chunk_size]
                params = [{"uid": uid, "vector": vec} for uid, vec in chunk_items]
                await self.execute_write(
                    f"UNWIND $items AS item MATCH (n:{NodeLabel.ENTITY}) WHERE n.uid = item.uid "
                    "SET n.embedding = item.vector",
                    {"items": params},
                )

    async def write_embed_hashes(self, items: list[tuple[str, str]], *, labels: list[str] | None = None) -> None:
        """Batch-write embed_hash values to nodes by uid.

        If *labels* is provided (parallel to *items*), writes are grouped by
        label for index-backed matching.
        """
        if not items:
            return

        if labels is not None and len(labels) == len(items):
            by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for (uid, h), lbl in zip(items, labels, strict=True):
                by_label[lbl].append({"uid": uid, "hash": h})
            for lbl, group in by_label.items():
                _assert_valid_label(lbl)
                await self.execute_write(
                    f"UNWIND $items AS item MATCH (n:{lbl}) WHERE n.uid = item.uid SET n.embed_hash = item.hash",
                    {"items": group},
                )
        else:
            params = [{"uid": uid, "hash": h} for uid, h in items]
            await self.execute_write(
                f"UNWIND $items AS item MATCH (n:{NodeLabel.ENTITY}) WHERE n.uid = item.uid "
                "SET n.embed_hash = item.hash",
                {"items": params},
            )

    async def read_embed_lines(self, uids: list[str], *, labels: list[str] | None = None) -> dict[str, list[str]]:
        """``{uid: embed_lines}`` -- the line fingerprint of the text last queued for embedding.

        Absent for a node embedded before fingerprints existed; a caller treats that as
        "no baseline", never as "nothing changed".
        """
        if not uids:
            return {}
        ret = "RETURN n.uid AS uid, n.embed_lines AS lines"
        if labels is None or len(labels) != len(uids):
            rows = await self.execute(
                f"UNWIND $uids AS u MATCH (n:{NodeLabel.ENTITY}) WHERE n.uid = u {ret}", {"uids": uids}
            )
        else:
            by_label: dict[str, list[str]] = defaultdict(list)
            for uid, lbl in zip(uids, labels, strict=True):
                by_label[lbl].append(uid)
            rows = []
            for lbl, group in by_label.items():
                _assert_valid_label(lbl)
                rows += await self.execute(f"UNWIND $uids AS u MATCH (n:{lbl}) WHERE n.uid = u {ret}", {"uids": group})
        return {r["uid"]: list(r["lines"]) for r in rows if r["lines"] is not None}

    async def write_embed_lines(self, items: list[tuple[str, list[str]]], *, labels: list[str] | None = None) -> None:
        """Record the line fingerprint of the text each node was just queued to embed."""
        if not items:
            return
        query = "UNWIND $items AS item MATCH (n{label}) WHERE n.uid = item.uid SET n.embed_lines = item.lines"
        if labels is not None and len(labels) == len(items):
            by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for (uid, lines), lbl in zip(items, labels, strict=True):
                by_label[lbl].append({"uid": uid, "lines": lines})
            for lbl, group in by_label.items():
                _assert_valid_label(lbl)
                await self.execute_write(query.format(label=f":{lbl}"), {"items": group})
        else:
            params = [{"uid": uid, "lines": lines} for uid, lines in items]
            await self.execute_write(query.format(label=f":{NodeLabel.ENTITY}"), {"items": params})

    async def _refuse_unfitting_vectors(self, vectors: Iterable[list[float]]) -> None:
        """Raise when the graph records another vector size than these have.

        Another process may have switched the database to another model while this one kept
        embedding with the old. The vector indices refuse such a vector themselves, so this only
        looks while one is missing, as during the switch: reading the config scans the graph.
        """
        present = {row["index_name"] for row in await self.get_vector_index_info()}
        if present.issuperset(spec.name for spec in build_vector_index_specs(self._dimension)):
            return
        stored = await self.get_embedding_config()
        if stored is None:
            return
        if other := {len(v) for v in vectors} - {stored[1]}:
            msg = (
                f"This graph holds {stored[1]}-dimension vectors, not {min(other)}. Another project switched it "
                "to a new embedding model: set the same [embeddings] dimension here and restart."
            )
            raise RuntimeError(msg)

    async def write_embeddings_and_hashes(
        self,
        items: list[tuple[str, list[float], str]],
        *,
        labels: list[str] | None = None,
        model: str = "",
    ) -> None:
        """Batch-write embedding vectors **and** embed_hashes in a single UNWIND.

        Each *item* is ``(uid, vector, embed_hash)``.  When *labels* is
        provided (parallel to *items*), writes are grouped by label so the
        ``MATCH`` can use label-scoped uid indices.

        *model* stamps ``embed_model`` alongside the vector. A vector only means
        anything inside the space its model defines, and one database holds several:
        two models were measured coexisting here at the same 1536 dimensions, which
        no dimension check can tell apart (ATL-135). Left empty, the stamp is skipped.
        """
        if not items:
            return
        await self._refuse_unfitting_vectors(vec for _uid, vec, _hash in items)

        stamp = ", n.embed_model = $model" if model else ""
        if labels is not None:
            by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for (uid, vec, h), lbl in zip(items, labels, strict=True):
                by_label[lbl].append({"uid": uid, "vector": vec, "hash": h})
            for lbl, group in by_label.items():
                _assert_valid_label(lbl)
                await self.execute_write(
                    f"UNWIND $items AS item "
                    f"MATCH (n:{lbl}) WHERE n.uid = item.uid "
                    f"SET n.embedding = item.vector, n.embed_hash = item.hash{stamp}",
                    {"items": group, "model": model},
                )
        else:
            params = [{"uid": uid, "vector": vec, "hash": h} for uid, vec, h in items]
            await self.execute_write(
                "UNWIND $items AS item "
                f"MATCH (n:{NodeLabel.ENTITY}) WHERE n.uid = item.uid "
                f"SET n.embedding = item.vector, n.embed_hash = item.hash{stamp}",
                {"items": params},
            )

    async def write_embed_chunks(self, items: list[EmbedChunkWrite], *, model: str = "") -> None:
        """Create or update the overflow vectors of nodes whose text did not fit.

        Chunk 1 lives on the node itself, so a node that fits its model's input cap
        writes none of these -- which is all but a fraction of a percent of them.

        MERGE on uid rather than CREATE: a re-embed of the same node writes the same
        chunk uids, and the delete in :meth:`delete_embed_chunks` only runs for nodes
        whose text actually changed.
        """
        if not items:
            return
        await self._refuse_unfitting_vectors(it.vector for it in items)
        stamp = ", c.embed_model = $model" if model else ""
        await self.execute_write(
            f"UNWIND $items AS item "
            f"MERGE (c:{NodeLabel.EMBED_CHUNK} {{uid: item.uid}}) "
            "SET c.parent_uid = item.parent_uid, c.project_name = item.project_name, "
            "c.chunk_index = item.chunk_index, c.embedding = item.vector, c.embed_hash = item.hash, "
            f"c.snippet = item.snippet, c.line_start = item.line_start, c.line_end = item.line_end{stamp}",
            {
                "items": [
                    {
                        "uid": it.uid,
                        "parent_uid": it.parent_uid,
                        "project_name": it.project_name,
                        "chunk_index": it.chunk_index,
                        "vector": it.vector,
                        "hash": it.embed_hash,
                        "snippet": it.snippet,
                        "line_start": it.line_start,
                        "line_end": it.line_end,
                    }
                    for it in items
                ],
                "model": model,
            },
        )

    async def delete_embed_chunks(self, parent_uids: list[str]) -> None:
        """Drop every overflow vector belonging to *parent_uids*.

        Called before re-embedding, so a node whose text shrank back under the cap --
        or simply produced fewer chunks -- does not leave vectors of text it no longer
        contains sitting in the index, answering searches for content that is gone.

        A plain DELETE, not DETACH: a chunk has no edges by design (the link to its
        parent is the ``parent_uid`` property, which is what makes an orphan cheap to
        find and a parent's DETACH DELETE unable to take its chunks with it).
        """
        if not parent_uids:
            return
        await self.execute_write(
            f"UNWIND $uids AS u MATCH (c:{NodeLabel.EMBED_CHUNK} {{parent_uid: u}}) DELETE c",
            {"uids": list(dict.fromkeys(parent_uids))},
        )

    async def gc_orphaned_embed_chunks(self, project_name: str = "") -> int:
        """Delete chunks whose parent no longer exists. Returns the number removed.

        A chunk is not reachable from its parent by an edge, so deleting the parent --
        a file removed, an entity renamed -- leaves its chunks behind, still indexed
        and still answering vector searches with text nothing in the graph contains.
        """
        scope = "WHERE c.project_name = $p " if project_name else ""
        # Read first, delete second. `... DELETE d RETURN count(d)` returns 0 -- the
        # rows are gone by the time the aggregate runs -- which reads as "nothing was
        # orphaned" rather than "everything was", and there is no error either way.
        rows = await self.execute(
            f"MATCH (c:{NodeLabel.EMBED_CHUNK}) {scope}"
            f"OPTIONAL MATCH (parent:{NodeLabel.ENTITY} {{uid: c.parent_uid}}) "
            "WITH c, parent WHERE parent IS NULL "
            "RETURN c.uid AS uid",
            {"p": project_name} if project_name else None,
        )
        dead = [r["uid"] for r in rows if r.get("uid")]
        if not dead:
            return 0
        await self.execute_write(
            f"UNWIND $uids AS u MATCH (c:{NodeLabel.EMBED_CHUNK} {{uid: u}}) DELETE c", {"uids": dead}
        )
        return len(dead)

    async def run_in_write_transaction(self, fn: Callable[[], Awaitable[_T]]) -> _T:
        """Run *fn* inside a managed write transaction (single session, auto-retry)."""

        async def _tx(tx: Any) -> _T:
            token = _active_tx_var.set(tx)
            try:
                return await fn()
            finally:
                _active_tx_var.reset(token)

        async with self._driver.session() as session:
            return await session.execute_write(_tx)

    async def find_embeddings_by_hash(self, hashes: list[str], model: str) -> dict[str, list[float]]:
        """Return ``{embed_hash: vector}`` for texts something already has a vector for.

        The graph is the dedup layer (ADR-0036). The same text produces the same vector
        whichever project it lives in, so one exemplar per hash — from any project, any
        label — is a correct answer, and that is what makes a file rename, a worktree
        copy or a second checkout free instead of re-billed.

        **Filtered on the model.** Two models can produce same-dimension vectors in one
        database — measured here, 25,305 at 1536d under one and 6,691 under another
        (ADR-0035) — so copying without the predicate would mix embedding spaces with
        no dimension error to catch it. Vectors written before the stamp existed carry
        no ``embed_model`` and are deliberately invisible here: dedup copies data, so it
        gets the strict half of the asymmetry.

        Reads through the ``:Entity(embed_hash)`` index. Unindexed this is one full scan
        *per hash* — measured at a 10s timeout for 3,000 hashes over 66k nodes.
        """
        if not hashes:
            return {}
        rows = await self.execute(
            # Label inline on the pattern, not a trailing WHERE: `UNWIND ... MATCH (n {..})
            # WHERE n:Label` is order-sensitive in Memgraph and silently drops rows.
            f"UNWIND $hashes AS h "
            f"MATCH (n:{NodeLabel.ENTITY} {{embed_hash: h}}) "
            "WHERE n.embedding IS NOT NULL AND n.embed_model = $model "
            "WITH h AS h, collect(n.embedding)[0] AS vec "
            "RETURN h AS h, vec AS vec",
            {"hashes": list(dict.fromkeys(hashes)), "model": model},
        )
        found = {r["h"]: r["vec"] for r in rows if r["vec"]}

        # Overflow chunks too. They are not :Entity -- deliberately, so nothing that
        # asks about code can reach one -- which put them outside this lookup and made
        # every chunk of a re-embedded node a fresh provider call, even the ones whose
        # text had not changed. The splitter cuts at blank lines and re-anchors there,
        # so a one-line edit to a 298-chunk file leaves all but one chunk byte-identical
        # (measured); without this those 297 were re-billed anyway.
        #
        # Second statement rather than one pattern: the label is inline for the same
        # Memgraph ordering reason as above, and the two labels share no index to seek
        # through. Entity wins on a collision, though it cannot differ -- equal hash
        # means equal text means equal vector under one model.
        missing = [h for h in dict.fromkeys(hashes) if h not in found]
        if missing:
            chunk_rows = await self.execute(
                f"UNWIND $hashes AS h "
                f"MATCH (c:{NodeLabel.EMBED_CHUNK} {{embed_hash: h}}) "
                "WHERE c.embedding IS NOT NULL AND c.embed_model = $model "
                "WITH h AS h, collect(c.embedding)[0] AS vec "
                "RETURN h AS h, vec AS vec",
                {"hashes": missing, "model": model},
            )
            found.update({r["h"]: r["vec"] for r in chunk_rows if r["vec"]})
        return found

    async def clear_embeddings(self, project: str | None = None) -> int:
        """Remove vectors and embed hashes, for one project or the whole database.

        Returns the number of nodes stripped. ``project=None`` is database-wide and
        is only correct for a *dimension* change, where the shared vector indices have
        to be rebuilt anyway. A model change affects one project, and clearing every
        project for it destroyed other projects' embeddings silently (ATL-135).
        """
        if project is None:
            rows = await self.execute(
                "MATCH (n) WHERE n.embedding IS NOT NULL OR n.embed_hash IS NOT NULL "
                "REMOVE n.embedding, n.embed_hash, n.embed_model RETURN count(n) AS c"
            )
        else:
            # Sub-projects of a monorepo are stored as "{root}/{sub}", and a model
            # belongs to the tree, not the root alone -- clearing only the exact name
            # would leave every sub-project's vectors under the old model.
            rows = await self.execute(
                f"MATCH (n:{NodeLabel.ENTITY}) "
                "WHERE (n.project_name = $project OR n.project_name STARTS WITH $prefix) "
                "AND (n.embedding IS NOT NULL OR n.embed_hash IS NOT NULL) "
                "REMOVE n.embedding, n.embed_hash, n.embed_model RETURN count(n) AS c",
                {"project": project, "prefix": f"{project}/"},
            )
        # Deleted, not stripped. A chunk's entire content is its vector — without one it
        # is an unreachable node the next embed pass would have to recognise and reuse,
        # which is more machinery than re-creating it costs.
        if project is None:
            await self.execute_write(f"MATCH (c:{NodeLabel.EMBED_CHUNK}) DELETE c")
        else:
            await self.execute_write(
                f"MATCH (c:{NodeLabel.EMBED_CHUNK}) "
                "WHERE c.project_name = $project OR c.project_name STARTS WITH $prefix DELETE c",
                {"project": project, "prefix": f"{project}/"},
            )
        return rows[0]["c"] if rows else 0

    async def count_embeddings_by_project(self) -> dict[str, int]:
        """Return ``{project_name: vector_count}``.

        So a destructive clear can say what it is about to destroy, before it does it.
        """
        rows = await self.execute(
            f"MATCH (n:{NodeLabel.ENTITY}) WHERE n.embedding IS NOT NULL RETURN n.project_name AS name, count(n) AS c"
        )
        return {r["name"]: r["c"] for r in rows if r["name"]}

    async def rebuild_vector_indices(self, dimension: int) -> None:
        """Drop and recreate vector indices at the specified dimension."""
        self._dimension = dimension
        # Recorded first. Every process creates indices at the recorded size, so one that starts
        # meanwhile helps instead of putting the old ones back, and a later start can finish an
        # interrupted rebuild. Writers of the old size stop too (`_refuse_unfitting_vectors`).
        stored = await self.get_embedding_config()
        if stored is not None:
            await self.set_embedding_config(stored[0], dimension)
        for stmt in generate_drop_vector_index_ddl():
            await self._exec_ddl(stmt)
        if self._embeddings_enabled:
            await self._create_vector_indices(rebuilding=True)

    async def get_vector_index_info(self) -> list[dict[str, Any]]:
        """Query Memgraph for vector index metadata.

        Returns a list of dicts with keys like ``index_name``, ``label``,
        ``property``, ``dimension``, ``size``, etc.
        """
        try:
            return await self.execute("CALL vector_search.show_index_info() YIELD * RETURN *")
        except Exception as exc:
            logger.debug("Could not fetch vector index info: {}", exc)
            return []

    async def _check_vector_dimension(self, vector: list[float], indices: list[str]) -> None:
        """Refuse a query vector of the wrong size before Memgraph sees it (see VectorDimensionError).

        Checked against each index's own dimension, not the configured one: a process
        started with the wrong ``[embeddings] dimension`` agrees with itself, and that is
        exactly the process that would send the short vector. The recorded dimension is
        the fallback only when the index listing itself cannot be read.
        """
        sizes = {r["index_name"]: r["dimension"] for r in await self.get_vector_index_info()}
        if not sizes:
            expected = await self._recorded_dimension()
            if len(vector) != expected:
                raise VectorDimensionError(len(vector), "this graph", expected)
            return
        for idx in indices:
            expected = sizes.get(idx)
            if expected is not None and len(vector) != expected:
                raise VectorDimensionError(len(vector), idx, expected)

    # -- Text (BM25) search helpers -------------------------------------------

    async def text_search(
        self,
        query: str,
        label: str = "",
        limit: int = 20,
        project: str = "",
        projects: list[str] | None = None,
        *,
        view: View,
    ) -> list[dict[str, Any]]:
        """BM25 text search across text indices.

        Queries one or all text indices, optionally post-filters by project(s) and by
        *view*, and fuses per-index result lists by reciprocal rank — raw BM25 scores
        are not comparable across indices with different corpus statistics.
        """
        with _tracer.start_as_current_span("graph.text_search", attributes={"query": query[:100], "limit": limit}):
            # Backward compat: single project → projects list
            filter_projects = projects if projects is not None else ([project] if project else None)

            indices = (
                [f"text_{label.lower()}"] if label else [f"text_{lbl.value.lower()}" for lbl in _TEXT_SEARCHABLE_LABELS]
            )
            fetch_limit = limit * 3 if filter_projects else limit
            safe_query = _sanitize_bm25_query(query)

            async def _ts_one(idx: str, page: int) -> list[dict[str, Any]]:
                # Memgraph 3.11 changed the third parameter from a bare integer limit to a
                # config MAP; passing the old form is a hard ClientError, not a warning.
                # `text_search.search` is still broken (Tantivy "Unable to create search
                # query"), so search_all remains the only working entry point.
                cypher = (
                    f"CALL text_search.search_all('{idx}', $query, {{limit: {page}}}) "
                    "YIELD node, score "
                    "RETURN node, score "
                    f"ORDER BY score DESC LIMIT {page}"
                )
                try:
                    return await self.execute(cypher, {"query": safe_query})
                except Exception as exc:
                    logger.warning("Text search on {} failed: {}", idx, exc)
                    return []

            def _in_scope(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
                # Post-filter by project scope. GLOBAL_PROJECT always passes: a
                # shared node (EnvVar) belongs to every project, so scoping a
                # search to one repo must not hide the env vars that repo reads.
                if filter_projects:
                    project_set = {*filter_projects, GLOBAL_PROJECT}
                    records = [r for r in records if _node_project_name(r) in project_set]
                if not view.is_plain:
                    records = [r for r in records if _row_visible(r, view)]
                return records

            # Rows the view hides still take index slots: a worktree's shadowed base rows can
            # fill a page. So a filtering view re-asks with a bigger page, as vector search
            # does, until `limit` rows survive, every index came back short, or the cap.
            page = fetch_limit
            for escalation in range(_VECTOR_PAGE_ESCALATIONS + 1):
                results_per_index = await asyncio.gather(*(_ts_one(idx, page) for idx in indices))
                all_results = _in_scope(_fuse_bm25_results(results_per_index))
                if (
                    view.is_plain
                    or len(all_results) >= limit
                    or all(len(rows) < page for rows in results_per_index)
                    or page >= _VECTOR_PAGE_MAX
                    or escalation == _VECTOR_PAGE_ESCALATIONS
                ):
                    break
                page = min(page * _VECTOR_PAGE_GROWTH, _VECTOR_PAGE_MAX)

            return all_results[:limit]

    async def get_text_index_info(self) -> list[dict[str, Any]]:
        """Query Memgraph for text index metadata via SHOW INDEX INFO (Memgraph 3.7+ DDL).

        Filters the generic index listing to text indices (type starts with 'label_text').
        Returns a list of dicts with index_type, label, and name keys.
        """
        try:
            rows = await self.execute("SHOW INDEX INFO")
            return [
                {
                    "index_type": r["index type"],
                    "label": r["label"],
                    "name": r["index type"].split("name: ")[-1].rstrip(")") if "name:" in r["index type"] else "",
                }
                for r in rows
                if str(r.get("index type", "")).startswith("label_text")
            ]
        except Exception as exc:
            logger.debug("Could not fetch text index info: {}", exc)
            return []

    # -- Vector search helpers -------------------------------------------------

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
    ) -> list[dict[str, Any]]:
        """Semantic similarity search using pre-computed vector.

        Queries one or all vector indices, optionally post-filters by project(s)
        and similarity threshold, and returns results sorted by similarity
        descending.  Returns ``[{"node": Node, "similarity": float}, ...]``.
        """
        with _tracer.start_as_current_span("graph.vector_search", attributes={"limit": limit}):
            filter_projects = projects if projects is not None else ([project] if project else None)

            chunk_index = f"vec_{NodeLabel.EMBED_CHUNK.value.lower()}"
            # A label-scoped search still asks the chunk index. A long Callable's chunks
            # 2..N are the parts of it that did not fit, and they are as much that
            # Callable as chunk 1 is -- excluding them would make label="Callable" find
            # only the head of every long function. The chunk carries no label of its
            # own, so the scope is applied after resolution instead, on the parent.
            indices = (
                [f"vec_{label.lower()}", chunk_index]
                if label
                else [f"vec_{lbl.value.lower()}" for lbl in _EMBEDDABLE_LABELS]
            )
            await self._check_vector_dimension(vector, indices)
            # Unconditional over-fetch. Even with no filter set, several rows can
            # collapse onto one node -- a long entity is in the index once per chunk plus
            # once on itself -- so a page of exactly `limit` rows can yield far fewer.
            fetch_limit = limit * 3

            async def _vs_page(idx: str, page: int) -> tuple[list[dict[str, Any]], int]:
                # Memgraph 3.12's vector index is not purged synchronously on delete, so a
                # search can hand back nodes that are already gone. Touching one is fatal to
                # the whole query — `node.uid` raises "Trying to get a property from a
                # deleted object", and `node:Label` raises the same for labels — which after
                # a full re-index would take out semantic search entirely rather than drop a
                # row. id() is the one thing still legal to read off a dead node, so the
                # OPTIONAL MATCH is the guard: a dead entry comes back as a null `node`.
                #
                # OPTIONAL rather than a plain MATCH so the caller can still see how many
                # rows the index returned. Filtering them away inside the query hid the one
                # fact needed to tell "the index only holds 3 things" from "the page was
                # entirely dead entries", and the second case has more results waiting.
                cypher = (
                    f"CALL vector_search.search('{idx}', {page}, $vector) "
                    "YIELD node, similarity "
                    "WITH node, similarity "
                    "OPTIONAL MATCH (live) WHERE id(live) = id(node) "
                    "RETURN live AS node, similarity "
                    f"ORDER BY similarity DESC LIMIT {page}"
                )
                try:
                    rows = await self.execute(cypher, {"vector": vector})
                except Exception as exc:
                    logger.warning("Vector search on {} failed: {}", idx, exc)
                    return [], 0
                live = [r for r in rows if r.get("node") is not None]
                if not view.is_plain:
                    # Rows the view hides crowd a page exactly as dead entries do, so they are
                    # dropped before the escalation counts -- after chunk resolution, because a
                    # chunk carries neither its parent's project nor its file.
                    live = [r for r in await self._resolve_embed_chunks(live) if _row_visible(r, view)]
                return live, len(rows)

            async def _vs_one(idx: str) -> list[dict[str, Any]]:
                # A polluted index crowds live results out of the page: the dead entries are
                # still ranked, so they consume the budget and the guard then drops them,
                # leaving fewer rows than asked for. Silently under-returning is the failure
                # this escalation removes — re-ask for a bigger page, but only when the page
                # came back FULL, since a short page means the index simply holds no more.
                page = fetch_limit
                for _ in range(_VECTOR_PAGE_ESCALATIONS):
                    live, raw = await _vs_page(idx, page)
                    if len(live) >= fetch_limit or raw < page:
                        return live
                    page = min(page * _VECTOR_PAGE_GROWTH, _VECTOR_PAGE_MAX)
                    if page == _VECTOR_PAGE_MAX:
                        break
                live, _raw = await _vs_page(idx, page)
                return live

            results_per_index = await asyncio.gather(*(_vs_one(idx) for idx in indices))
            all_results: list[dict[str, Any]] = [r for batch in results_per_index for r in batch]

            if threshold > 0.0:
                all_results = [r for r in all_results if r.get("similarity", 0) >= threshold]
            # Before the label scope, the project filter and the uid collapse: a chunk
            # carries none of its parent's properties and none of its labels, so every
            # one of those three would read the wrong node.
            all_results = await self._resolve_embed_chunks(all_results)
            if label:
                all_results = [r for r in all_results if _node_has_label(r, label)]
            all_results = _best_similarity_per_uid(all_results)
            if filter_projects:
                # GLOBAL_PROJECT always passes, as in text and graph search (R15).
                project_set = {*filter_projects, GLOBAL_PROJECT}
                all_results = [r for r in all_results if _node_project_name(r) in project_set]

            all_results.sort(key=lambda rec: rec.get("similarity", 0), reverse=True)
            return all_results[:limit]

    async def _resolve_embed_chunks(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Swap every EmbedChunk hit for the node it is a chunk of.

        A chunk is a second vector for a node, not a result in its own right, so it
        stands in for its parent at the similarity the chunk itself scored. Chunks
        whose parent is gone are dropped rather than returned as holes -- the vector
        index outlives a delete (see the guard in ``_vs_page``), and so does a chunk
        whose parent was removed before ``gc_orphaned_embed_chunks`` next ran.
        """
        chunk_rows = [r for r in records if _is_embed_chunk(r)]
        if not chunk_rows:
            return records

        parent_uids = {uid for r in chunk_rows if (uid := _chunk_parent_uid(r))}
        rows = await self.execute(
            f"UNWIND $uids AS u MATCH (n:{NodeLabel.ENTITY} {{uid: u}}) RETURN n AS node",
            {"uids": sorted(parent_uids)},
        )
        parents = {uid: r["node"] for r in rows if (uid := _record_uid(r))}

        out: list[dict[str, Any]] = []
        for record in records:
            if not _is_embed_chunk(record):
                out.append(record)
                continue
            parent = parents.get(_chunk_parent_uid(record) or "")
            if parent is not None:
                # The parent replaces the chunk as the result, but the chunk's own facts
                # travel with it: which part matched, what it said, and where it was.
                # Dropping them here is what made a Module hit a 200 that is really a 404.
                out.append({**record, "node": parent, "matched_chunk": _chunk_facts(record)})
        return out

    # -- Graph (name-based) search helpers ------------------------------------

    async def graph_search(
        self,
        query: str,
        label: str = "",
        limit: int = 20,
        project: str = "",
        projects: list[str] | None = None,
        *,
        view: View,
    ) -> list[dict[str, Any]]:
        """Name-based graph search with scored matching.

        Three-stage matching with decreasing scores:
        - Exact name match: score 3.0
        - Suffix match (qualified_name ends with .query): score 2.0
        - Contains match (name or qualified_name contains query): score 1.0

        Deduplicates by uid, keeping highest score.
        Returns ``[{"node": Node, "score": float}, ...]``.
        """
        with _tracer.start_as_current_span("graph.graph_search", attributes={"query": query[:100], "limit": limit}):
            return await self._graph_search_inner(
                query, label=label, limit=limit, project=project, projects=projects, view=view
            )

    async def _graph_search_inner(
        self,
        query: str,
        label: str = "",
        limit: int = 20,
        project: str = "",
        projects: list[str] | None = None,
        *,
        view: View,
    ) -> list[dict[str, Any]]:
        """Inner implementation of graph_search.

        Uses a single UNION ALL query (one round-trip) instead of 3
        sequential execute() calls.
        """
        filter_projects = projects if projects is not None else ([project] if project else None)

        # GLOBAL_PROJECT rides along in the scope list — see text_search.
        project_clause = " AND n.project_name IN $projects" if filter_projects else ""
        params: dict[str, Any] = {
            "query": query,
            "suffix": f".{query}",
            "projects": [*filter_projects, GLOBAL_PROJECT] if filter_projects else [],
            **_view_params(view),
        }
        fetch_limit = limit * 3

        query_str = _build_graph_search_query(label, project_clause, fetch_limit, view)
        records = await self.execute(query_str, params)

        # Deduplicate by uid, keeping highest score
        scored: dict[str, tuple[Any, float]] = {}
        for r in records:
            node = r["node"]
            score: float = r["score"]
            uid = node.get("uid", "") if hasattr(node, "get") else ""
            if uid and (uid not in scored or scored[uid][1] < score):
                scored[uid] = (node, score)

        # Build result list sorted by score descending
        results = [{"node": node, "score": score} for node, score in scored.values()]
        results.sort(key=lambda rec: rec["score"], reverse=True)
        return results[:limit]

    async def batch_call_stats(self, uids: list[str], *, top_n: int = 5, view: View) -> dict[str, CallStats]:
        """Return caller/callee counts and top-N names per uid in a single round-trip."""
        with _tracer.start_as_current_span("graph.batch_call_stats", attributes={"count": len(uids)}):
            if not uids:
                return {}
            calls = view_types([RelType.CALLS], view)
            if view.is_plain:
                query = (
                    "UNWIND $uids AS uid "
                    f"MATCH (n:{NodeLabel.ENTITY} {{uid: uid}}) "
                    f"OPTIONAL MATCH (caller)-[:{calls}]->(n) "
                    "WITH uid, n, count(DISTINCT caller) AS cc, collect(DISTINCT caller.name)[0..$top_n] AS cn "
                    f"OPTIONAL MATCH (n)-[:{calls}]->(callee) "
                    "RETURN uid, cc, cn, count(DISTINCT callee) AS ec, collect(DISTINCT callee.name)[0..$top_n] AS en"
                )
            else:
                # Each side counts in its own subquery: the bound maps cannot ride through an
                # aggregation's grouping keys into the second OPTIONAL MATCH.
                query = (
                    f"{_VIEW_PRELUDE} UNWIND $uids AS uid "
                    f"MATCH (n:{NodeLabel.ENTITY} {{uid: uid}}) "
                    "CALL { WITH n, m, h, v "
                    f"OPTIONAL MATCH (caller)-[r:{calls}]->(n) WHERE {_edge_ok('r')} AND {_node_ok('caller')} "
                    "RETURN count(DISTINCT caller) AS cc, collect(DISTINCT caller.name)[0..$top_n] AS cn } "
                    "CALL { WITH n, m, h, v "
                    f"OPTIONAL MATCH (n)-[r:{calls}]->(callee) WHERE {_edge_ok('r')} AND {_node_ok('callee')} "
                    "RETURN count(DISTINCT callee) AS ec, collect(DISTINCT callee.name)[0..$top_n] AS en } "
                    "RETURN uid, cc, cn, ec, en"
                )
            records = await self.execute(query, {"uids": uids, "top_n": top_n, **_view_params(view)})
            return {
                r["uid"]: CallStats(
                    caller_count=r["cc"],
                    callee_count=r["ec"],
                    caller_names=r["cn"] or [],
                    callee_names=r["en"] or [],
                )
                for r in records
            }

    # -- Analysis / diagram queries (server/analysis.py) ----------------------
    #
    # Query construction for analyze_repo's sub-analyses, generate_diagram's
    # diagram types, and trace_path/blast_radius — moved here from
    # server/analysis.py so callers never build Cypher directly (see
    # GraphBackend in graph/protocol.py). Each method returns plain dicts;
    # the Python-side shaping/aggregation stays in analysis.py, unchanged.

    async def node_exists(self, uid: str, *, view: View) -> bool:
        """Single-node existence check, used by ``server.analysis.blast_radius``: whether *uid*
        exists in *view*. A plain view answers whether it exists at all."""
        where = "" if view.is_plain else f"WHERE {_node_ok('n')} "
        prelude = "" if view.is_plain else f"{_VIEW_PRELUDE} "
        exist_raw = await self.execute(
            f"{prelude}OPTIONAL MATCH (n:{NodeLabel.ENTITY} {{uid: $uid}}) {where}RETURN n IS NOT NULL AS exists",
            {"uid": uid, **_view_params(view)},
        )
        return bool(exist_raw and exist_raw[0]["exists"])

    async def trace_path_between(
        self,
        from_uid: str,
        to_uid: str,
        max_depth: int,
        edge_types: tuple[str, ...],
        *,
        view: View,
    ) -> dict[str, Any]:
        """Existence check + shortest-path traversal for ``server.analysis.trace_path``.

        Returns ``from_exists``/``to_exists`` booleans plus (when both exist
        and a path is found) the shortest path's ``hop_count``, its
        ``path_weight``, and formatted ``hops`` (endpoint uid/name, edge type,
        and CALLS confidence/strategy/weight/from_test when present — ADR-0014
        and its weighting amendment).

        Shortest-path-first semantics are unchanged; among paths of *equal* hop
        count the one with the highest product of edge weights wins, so an
        all-resolved production path beats an equally short path through
        ambiguous or test-provenance edges. Edges with no ``weight`` property
        (IMPORTS, USES_TYPE, CALLS written before the amendment) count as
        ``_DEFAULT_EDGE_WEIGHT``, i.e. they neither help nor hurt.

        Two native expansions instead of enumerating every path: ``*BFS`` finds the
        hop count ``h``, then ``*WSHORTEST h`` over ``-log(weight)`` picks the
        best-weight path. Bounding the weighted search by ``h`` is what makes it
        the tie-break rather than a different question -- no path is shorter than
        ``h``, so every path it may consider has exactly ``h`` hops. Weights are
        strictly positive (``_MIN_CALL_WEIGHT``), so the logarithm is defined.
        """
        plain = view.is_plain
        params: dict[str, Any] = {"from_uid": from_uid, "to_uid": to_uid, **_view_params(view)}
        # An overlay view (ADR-0057 Decision 2): the bound names ahead of the first MATCH, the
        # node and edge predicates on both endpoints and inside every expansion's filter lambda
        # -- for *WSHORTEST, the lambda after the cost lambda and its total -- and each type
        # beside its OVL_ twin. A plain view sends today's text.
        prelude = "" if plain else f"{_VIEW_PRELUDE} "
        flt = "" if plain else f" (r, n | {_edge_ok('r')} AND {_node_ok('n')})"
        a_ok, b_ok = ("", "") if plain else (f"WHERE {_node_ok('a')} ", f"WHERE {_node_ok('b')} ")
        exist_raw = await self.execute(
            f"{prelude}OPTIONAL MATCH (a:{NodeLabel.ENTITY} {{uid: $from_uid}}) {a_ok}"
            f"OPTIONAL MATCH (b:{NodeLabel.ENTITY} {{uid: $to_uid}}) {b_ok}"
            "RETURN a IS NOT NULL AS from_exists, b IS NOT NULL AS to_exists",
            params,
        )
        exists = exist_raw[0] if exist_raw else {"from_exists": False, "to_exists": False}
        if not exists["from_exists"] or not exists["to_exists"]:
            return {
                "from_exists": exists["from_exists"],
                "to_exists": exists["to_exists"],
                "found": False,
                "hop_count": None,
                "hops": [],
                "path_weight": None,
            }

        rel_pattern = view_types(edge_types, view)
        weight_expr = f"reduce(w = 1.0, r IN rels | w * coalesce(r.weight, {_DEFAULT_EDGE_WEIGHT}))"
        cost = _WEIGHT_COST_LAMBDA
        if from_uid != to_uid:
            # `h` is the hidden map in an overlay view, so the hop count is `k` there.
            hc, carry = ("h", "") if plain else ("k", ", m, h, v")
            query = (
                f"{prelude}MATCH (a:{NodeLabel.ENTITY} {{uid: $from_uid}}), (b:{NodeLabel.ENTITY} {{uid: $to_uid}}) "
                f"MATCH hop=(a)-[:{rel_pattern} *BFS ..{max_depth}{flt}]->(b) "
                f"WITH a, b, size(relationships(hop)) AS {hc}{carry} "
                f"MATCH p=(a)-[:{rel_pattern} *WSHORTEST {hc} {cost} total{flt}]->(b) "
                "WITH nodes(p) AS path_nodes, relationships(p) AS rels "
                f"RETURN path_nodes, rels AS path_rels, size(rels) AS hops, {weight_expr} AS path_weight "
                "ORDER BY hops, path_weight DESC LIMIT 1"
            )
        else:
            # A path from a node to itself is a cycle, and neither expansion returns its
            # own start. So: every first hop `a -> x`, the shortest way back from x, and
            # the best-weight return of exactly that length.
            first_ok = "" if plain else f"WHERE {_edge_ok('first')} AND {_node_ok('x')} "
            # The aggregation below drops the bound names (a map is no grouping key), so the
            # tail binds them again -- outside any lambda, once per row.
            rebind = "" if plain else ", $atlas_shadow_map AS m, $atlas_hidden_map AS h, $atlas_view AS v"
            back = (
                f"OPTIONAL MATCH ret=(x)-[:{rel_pattern} *BFS ..{max_depth - 1}{flt}]->(a) "
                "WITH a, first, x, CASE WHEN x = a THEN 0 WHEN ret IS NULL THEN null "
                "ELSE size(relationships(ret)) END AS rest "
                if max_depth > 1
                else "WITH a, first, x, CASE WHEN x = a THEN 0 END AS rest "
            )
            query = (
                f"{prelude}MATCH (a:{NodeLabel.ENTITY} {{uid: $from_uid}})-[first:{rel_pattern}]->(x) {first_ok}"
                f"{back}"
                "WITH a, first, x, rest WHERE rest IS NOT NULL "
                "WITH a, collect({first: first, x: x, rest: rest}) AS firsts, min(rest) AS shortest "
                "UNWIND [f IN firsts WHERE f.rest = shortest] AS f "
                "WITH a, f.first AS first, f.x AS x, f.rest AS rest, "
                f"CASE WHEN f.rest = 0 THEN 1 ELSE f.rest END AS bound{rebind} "
                f"OPTIONAL MATCH tail=(x)-[:{rel_pattern} *WSHORTEST bound {cost} total{flt}]->(a) "
                "WITH a, first, rest, tail WHERE rest = 0 OR tail IS NOT NULL "
                "WITH CASE WHEN rest = 0 THEN [a, a] ELSE [a] + nodes(tail) END AS path_nodes, "
                "CASE WHEN rest = 0 THEN [first] ELSE [first] + relationships(tail) END AS rels "
                f"RETURN path_nodes, rels AS path_rels, size(rels) AS hops, {weight_expr} AS path_weight "
                "ORDER BY hops, path_weight DESC LIMIT 1"
            )
        records = await self.execute(query, params)
        if not records:
            return {
                "from_exists": True,
                "to_exists": True,
                "found": False,
                "hop_count": None,
                "hops": [],
                "path_weight": None,
            }

        record = records[0]
        return {
            "from_exists": True,
            "to_exists": True,
            "found": True,
            "hop_count": record["hops"],
            "hops": _format_path_hops(record["path_nodes"], record["path_rels"]),
            "path_weight": record["path_weight"],
        }

    async def compute_blast_radius(
        self,
        uid: str,
        direction_kind: str,
        edge_types: tuple[str, ...],
        max_depth: int,
        *,
        view: View,
    ) -> list[dict[str, Any]]:
        """One directional (``"out"``/``"in"``) traversal for ``server.analysis.blast_radius``.

        Returns affected-entity dicts with:

        - ``min_depth`` — shortest hop count to *uid*.
        - ``ambiguous_only`` — True unless some path made entirely of
          ``confidence: "resolved"`` edges reaches the entity (ADR-0014).
        - ``confidence_score`` — the *best* path's product of edge ``weight``
          properties. A product (rather than the minimum hop weight) because
          each hop's weight reads as an independent "is this edge real"
          factor, so uncertainty compounds along a chain the way it does in
          practice: two ambiguous hops are a weaker claim than one. Missing
          weights count as ``_DEFAULT_EDGE_WEIGHT``, so an all-resolved
          production chain scores 1.0 at any depth and ranking stays driven by
          evidence quality rather than distance (``min_depth`` already carries
          distance). Note the best-scoring path need not be the shortest one.
        - ``test_only`` — True when *no* path free of ``from_test`` edges
          reaches the entity, i.e. only test code gets there. Computed by the
          same second-traversal pattern as ``ambiguous_only`` rather than from
          the entity's own file path, so it reflects how the entity is reached
          rather than where it happens to live.
        - ``via`` — every edge type the dependency lands on *uid* through: the type
          of the hop incident to *uid* on any path of at most *max_depth* hops.
        - ``at_lines`` (direct dependents only) — see ``_direct_call_lines``.

        One round trip of native expansions, never an enumeration of paths (which grew
        as fan-out ** depth): ``*BFS`` for reachability and ``min_depth``, ``*BFS`` with a
        filter lambda for the two flags, ``*WSHORTEST max_depth`` over ``-log(weight)``
        for the best product within the hop budget, and for ``via`` one ``*BFS`` per edge
        type whose path lambda pins the first hop's type (plus the shortest way back to
        *uid*, for paths that leave it again). Each answers exactly what the all-paths
        aggregates did, because every stored weight is in (0, 1]: a cycle never raises a
        product, so the best path, like the shortest, is a simple one. ``tests/integration/graph/
        test_traversal_equivalence.py`` holds the all-paths queries as the reference.
        """
        rel = view_types(edge_types, view)
        out = direction_kind == "out"
        plain = view.is_plain
        # An overlay view (ADR-0057 Decision 2): each sub-pattern imports the bound names, and
        # every expansion's filter lambda -- for *WSHORTEST, the one after the cost lambda and
        # its total -- carries the edge and node predicates. A plain view sends today's text.
        imports = "start" if plain else "start, m, h, v"

        def lam(body: str = "", args: str = "r, n") -> str:
            """A filter lambda over *body* (none, when a plain view has none), view-checked."""
            if plain:
                return f" ({args} | {body})" if body else ""
            own = f"({body}) AND " if body else ""
            return f" ({args} | {own}{_edge_ok('r')} AND {_node_ok('n')})"

        def expand(spec: str) -> str:
            return f"-[:{rel} {spec}]->" if out else f"<-[:{rel} {spec}]-"

        def against(spec: str) -> str:
            return f"<-[:{rel} {spec}]-" if out else f"-[:{rel} {spec}]->"

        first_hop = f"-[e:{rel}]->" if out else f"<-[e:{rel}]-"
        weight = f"coalesce(r.weight, {_DEFAULT_EDGE_WEIGHT})"
        # coalesce, because an absent confidence means STRUCTURAL (ADR-0028): DEFINES and
        # IMPORTS are facts, not guesses, so a bare edge counts as resolved.
        resolved = "coalesce(r.confidence, 'resolved') = 'resolved'"
        # The plain view's text has no lambda on these two, and a plain body has no parentheses.
        reach, typed_body = lam(), f"size(relationships(p)) > 1 OR {view_type_is('r', 't', view)}"
        closing = "" if plain else f"WHERE {_edge_ok('e')} "
        direct_ok = "" if plain else f"WHERE {_edge_ok('e')} AND {_node_ok('a')} "
        # A path back to `start` and out again is a path too, and its first hop counts for
        # `via`. A breadth-first expansion never revisits its own start, so those are found
        # separately: the shortest way back through each first-hop type (the reverse
        # expansion below, then the closing edge), plus the target's own min_depth.
        returns = (
            f"CALL {{ WITH {imports} "
            f"MATCH q=(start){against(f'*BFS ..{max_depth - 1}{reach}')}(y) MATCH (start){first_hop}(y) {closing}"
            "RETURN collect([type(e), size(relationships(q)) + 1]) AS returns } "
            if max_depth > 1
            else "WITH *, [] AS returns "
        )
        prelude = "" if plain else f"{_VIEW_PRELUDE} "
        records = await self.execute(
            f"{prelude}MATCH (start:{NodeLabel.ENTITY} {{uid: $uid}}) "
            f"CALL {{ WITH {imports} "
            f"MATCH p=(start){expand(f'*BFS ..{max_depth}{reach}')}(a) WHERE a <> start "
            "RETURN collect({uid: a.uid, name: a.name, qn: a.qualified_name, "
            f"label: {primary_label_expr('a')}, file_path: a.file_path, kind: a.kind, "
            "min_depth: size(relationships(p))}) AS reached } "
            f"CALL {{ WITH {imports} "
            f"MATCH (start){expand(f'*BFS ..{max_depth}{lam(resolved)}')}(a) "
            "WHERE a <> start RETURN collect(a.uid) AS resolved } "
            f"CALL {{ WITH {imports} "
            f"MATCH (start){expand(f'*BFS ..{max_depth}{lam("NOT coalesce(r.from_test, false)")}')}(a) "
            "WHERE a <> start RETURN collect(a.uid) AS production } "
            f"CALL {{ WITH {imports} "
            f"MATCH p=(start){expand(f'*WSHORTEST {max_depth} {_WEIGHT_COST_LAMBDA} cost{reach}')}(a) "
            "WHERE a <> start "
            f"RETURN collect([a.uid, reduce(w = 1.0, r IN relationships(p) | w * {weight})]) AS scores }} "
            # One expansion per edge TYPE, not per first-hop edge: the lambda pins the first
            # relationship's type, so a node is reached iff some path starting with that type
            # reaches it. The cost is bounded by len(edge_types), not by start's degree.
            f"CALL {{ WITH {imports} UNWIND $types AS t "
            f"MATCH (start){expand(f'*BFS ..{max_depth}{lam(typed_body, "r, n, p")}')}(a) "
            "WHERE a <> start RETURN collect([a.uid, t]) AS typed } "
            f"CALL {{ WITH {imports} MATCH (start){first_hop}(a) {direct_ok}"
            "RETURN collect([a.uid, type(e), e.line]) AS direct } "
            f"{returns}"
            "RETURN reached, resolved, production, scores, typed, direct, returns",
            {"uid": uid, "types": list(edge_types), **_view_params(view)},
        )
        if not records:
            return []
        record = records[0]
        resolved_uids = set(record["resolved"])
        production_uids = set(record["production"])
        scores = dict(record["scores"])
        via: dict[str, set[str]] = defaultdict(set)
        for a_uid, rel_type in record["typed"]:
            via[a_uid].add(rel_type)
        # Only the edges joining `start` and the dependent directly -- see _direct_call_lines.
        # Overlay edges report their base type, as `typed` does (its `t` is a base type).
        direct_lines: dict[str, list[Any]] = defaultdict(list)
        shortest_return: dict[str, int] = {}
        for a_uid, rel_type, line in record["direct"]:
            if a_uid == uid:
                shortest_return[base_type(rel_type)] = 1  # a self-loop is a return of length one
            else:
                direct_lines[a_uid].append(line)
        for rel_type, length in record["returns"]:
            plain_type = base_type(rel_type)
            shortest_return[plain_type] = min(length, shortest_return.get(plain_type, length))
        results: list[dict[str, Any]] = []
        for r in record["reached"]:
            min_depth = r["min_depth"]
            types = via[r["uid"]] | {t for t, length in shortest_return.items() if length + min_depth <= max_depth}
            results.append(
                {
                    "uid": r["uid"],
                    "name": r["name"],
                    "qualified_name": r["qn"],
                    "label": r["label"],
                    "file_path": r["file_path"],
                    # Ranking needs it: `blast_radius` demotes grant-only kinds so a
                    # permission set cannot fill a limited answer ahead of code.
                    "kind": r["kind"],
                    "min_depth": min_depth,
                    "direction": direction_kind,
                    "via": sorted(types),
                    "ambiguous_only": r["uid"] not in resolved_uids,
                    "confidence_score": scores[r["uid"]],
                    "test_only": r["uid"] not in production_uids,
                    **_direct_call_lines({"min_depth": min_depth, "via_lines": direct_lines[r["uid"]]}),
                }
            )
        return results

    async def get_structure_overview(
        self,
        project: str,
        path: str,
        limit: int,
        *,
        view: View,
    ) -> dict[str, list[dict[str, Any]]]:
        """Entity counts, package breakdown, largest modules, external deps —
        ``analyze_repo(analysis="structure")``.
        """
        contains = view_types([RelType.CONTAINS], view)
        defines = view_types([RelType.DEFINES], view)
        imports = view_types([RelType.IMPORTS], view)
        depends = view_types([RelType.DEPENDS_ON], view)
        params: dict[str, Any] = {"project": project, "path": path}
        pa = " AND n.file_path STARTS WITH $path" if path else ""
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            pa_n = f" AND {s.at('n')} STARTS WITH $path" if path else ""
            pa_mo = f" AND {s.at('mo')} STARTS WITH $path" if path else ""
            pa_src = f" AND {s.at('src')} STARTS WITH $path" if path else ""
            scoped = s.params(params)
            return {
                "counts": await self.execute(
                    f"{s.pre}MATCH (n:{NodeLabel.ENTITY} {{project_name: cp}}) WHERE NOT n:Project{pa_n}{s.node('n')} "
                    f"RETURN {primary_label_expr('n')} AS label, n.kind AS kind, count(n) AS cnt ORDER BY cnt DESC",
                    scoped,
                ),
                "packages": await self.execute(
                    f"{s.pre}MATCH (pkg:Package {{project_name: cp}})-[r:{contains}]->(mo:Module) "
                    f"WHERE true{pa_mo}{s.node('pkg', 'mo')}{s.edge('r')} "
                    "RETURN pkg.name AS package, pkg.qualified_name AS qn, count(mo) AS modules "
                    f"ORDER BY modules DESC LIMIT {limit}",
                    scoped,
                ),
                "largest_modules": await self.execute(
                    f"{s.pre}MATCH (mo:Module {{project_name: cp}})-[r:{defines}]->(e) "
                    f"WHERE true{pa_mo}{s.node('mo', 'e')}{s.edge('r')} "
                    f"RETURN mo.name AS module, mo.qualified_name AS qn, {s.at('mo')} AS file_path, "
                    f"count(e) AS entities ORDER BY entities DESC LIMIT {limit}",
                    scoped,
                ),
                # A package's version is the asking checkout's own statement when it makes one
                # (an overlay that restated its manifest), else the statement of the project
                # owning the package node. A Project node has no file_path, so the shadow set
                # cannot decide this (plan G6/G17).
                "external_deps": await self.execute(
                    f"{s.pre}MATCH (ep:ExternalPackage {{project_name: cp}}) WHERE true{s.node('ep')} "
                    f"OPTIONAL MATCH (ep)<-[r:{imports}]-(src) WHERE true{pa_src}{s.node('src')}{s.edge('r')} "
                    f"WITH ep, count(src) AS imported_by{s.carry} "
                    f"OPTIONAL MATCH (:Project {{uid: $project}})-[od:{depends}]->(ep) WHERE true{s.edge('od')} "
                    f"OPTIONAL MATCH (owner:Project)-[bd:{depends}]->(ep) "
                    f"WHERE owner.uid = ep.project_name{s.edge('bd')} "
                    "RETURN ep.name AS package, ep.ecosystem AS ecosystem, "
                    "coalesce(od.version, bd.version) AS version, imported_by "
                    f"ORDER BY imported_by DESC LIMIT {limit}",
                    scoped,
                ),
            }
        counts_raw = await self.execute(
            # :Entity, not a bare match: what follows is a blocklist, and an EmbedChunk
            # passes every clause of it. The marker sits on exactly the nodes that are
            # things in the codebase, which is the question both this and the leaf query
            # below are asking. SchemaVersion drops out of it too.
            f"MATCH (n:{NodeLabel.ENTITY} {{project_name: $project}}) "
            f"WHERE NOT n:Project{pa} "
            f"RETURN {primary_label_expr('n')} AS label, n.kind AS kind, count(n) AS cnt "
            "ORDER BY cnt DESC",
            params,
        )
        pa_m = " WHERE m.file_path STARTS WITH $path" if path else ""
        pkg_raw = await self.execute(
            f"MATCH (pkg:Package {{project_name: $project}})-[:{contains}]->(m:Module)"
            f"{pa_m} "
            "RETURN pkg.name AS package, pkg.qualified_name AS qn, count(m) AS modules "
            f"ORDER BY modules DESC LIMIT {limit}",
            params,
        )
        lm_w = " WHERE m.file_path STARTS WITH $path" if path else ""
        largest_raw = await self.execute(
            f"MATCH (m:Module {{project_name: $project}})-[:{defines}]->(e)"
            f"{lm_w} "
            "RETURN m.name AS module, m.qualified_name AS qn, m.file_path AS file_path, "
            f"count(e) AS entities ORDER BY entities DESC LIMIT {limit}",
            params,
        )
        ext_w = " WHERE src IS NULL OR src.file_path STARTS WITH $path" if path else ""
        ext_raw = await self.execute(
            "MATCH (ep:ExternalPackage {project_name: $project}) "
            f"OPTIONAL MATCH (ep)<-[:{imports}]-(src) "
            f"{ext_w} "
            # The version moved onto the dependency edge in v18. OPTIONAL, and appended
            # after the importer filter rather than replacing it: most ExternalPackages
            # have no manifest entry at all (every Go/Java/PHP coordinate, plus anything
            # imported but undeclared), and a plain MATCH would silently shrink the
            # report to only the packages someone pinned. A missing edge yields a null
            # version, which is exactly what a missing ep.version yielded before.
            f"OPTIONAL MATCH (:Project {{uid: $project}})-[dep:{depends}]->(ep) "
            "RETURN ep.name AS package, ep.ecosystem AS ecosystem, dep.version AS version, count(src) AS imported_by "
            f"ORDER BY imported_by DESC LIMIT {limit}",
            params,
        )
        return {"counts": counts_raw, "packages": pkg_raw, "largest_modules": largest_raw, "external_deps": ext_raw}

    async def get_centrality_data(
        self,
        project: str,
        path: str,
        limit: int,
        *,
        view: View,
    ) -> dict[str, list[dict[str, Any]]]:
        """Hub entities, hub modules, and leaf entities — ``analyze_repo(analysis="centrality")``.
        In an overlay view an ``OVL_`` edge counts as the edge it overlays."""
        refs = view_types([RelType.IMPORTS, RelType.INHERITS, RelType.CALLS], view)
        imports = view_types([RelType.IMPORTS], view)
        # `type(r) = 'IMPORTS'` in a plain view, so its text stays today's.
        sums = ", ".join(
            f"sum(CASE WHEN {view_type_is('r', repr(rel.value), view)} THEN 1 ELSE 0 END) AS {column}"
            for rel, column in (
                (RelType.IMPORTS, "imported_by"),
                (RelType.INHERITS, "inherited_by"),
                (RelType.CALLS, "called_by"),
            )
        )
        params: dict[str, Any] = {"project": project, "path": path}
        s = None if reads_one_project(project, view) else AnalysisScope(view, project)
        n_path = s.at("n") if s else "n.file_path"
        pa = f" AND {n_path} STARTS WITH $path" if path else ""
        hub_columns = (
            f"RETURN n.name AS name, n.qualified_name AS qn, {primary_label_expr('n')} AS label, "
            f"n.kind AS kind, {n_path} AS file_path, "
            f"count(r) AS in_degree, {sums} "
            f"ORDER BY in_degree DESC LIMIT {limit}"
        )
        # EnvVar/ResourceFile can never receive IMPORTS/INHERITS/CALLS, so
        # a label-only filter would report every one of them as a leaf.
        leaf_labels = (
            "WHERE NOT n:Project AND NOT n:Package "
            f"AND NOT n:ExternalPackage AND NOT n:ExternalSymbol{pa} "
            "AND NOT n:EnvVar AND NOT n:ResourceFile "
        )
        leaf_columns = (
            f"RETURN n.name AS name, n.qualified_name AS qn, {primary_label_expr('n')} AS label, "
            f"n.kind AS kind, {n_path} AS file_path LIMIT {limit}"
        )
        if s is not None:
            pa_mo = f" AND {s.at('mo')} STARTS WITH $path" if path else ""
            scoped = s.params(params)
            return {
                "hubs": await self.execute(
                    f"{s.pre}MATCH (n {{project_name: cp}})<-[r:{refs}]-(src) "
                    f"WHERE NOT n:ExternalPackage AND NOT n:ExternalSymbol{pa}{s.node('n', 'src')}{s.edge('r')} "
                    f"{hub_columns}",
                    scoped,
                ),
                "hub_modules": await self.execute(
                    f"{s.pre}MATCH (mo:Module {{project_name: cp}})<-[r:{imports}]-(src) "
                    f"WHERE true{pa_mo}{s.node('mo', 'src')}{s.edge('r')} "
                    f"RETURN mo.name AS name, mo.qualified_name AS qn, {s.at('mo')} AS file_path, "
                    f"count(src) AS imported_by ORDER BY imported_by DESC LIMIT {limit}",
                    scoped,
                ),
                # A leaf in the view: no in-edge the view shows, from a node it shows.
                "leaves": await self.execute(
                    f"{s.pre}MATCH (n:{NodeLabel.ENTITY} {{project_name: cp}}) {leaf_labels}"
                    f"AND NOT EXISTS {{ MATCH (n)<-[r:{refs}]-(src) WHERE true{s.node('src')}{s.edge('r')} }}"
                    f"{s.node('n')} {leaf_columns}",
                    scoped,
                ),
            }
        hubs_raw = await self.execute(
            f"MATCH (n {{project_name: $project}})<-[r:{refs}]-(src) "
            f"WHERE NOT n:ExternalPackage AND NOT n:ExternalSymbol{pa} {hub_columns}",
            params,
        )
        pa_m = " AND m.file_path STARTS WITH $path" if path else ""
        hub_modules_raw = await self.execute(
            f"MATCH (m:Module {{project_name: $project}})<-[:{imports}]-(src) "
            f"WHERE true{pa_m} "
            "RETURN m.name AS name, m.qualified_name AS qn, m.file_path AS file_path, "
            f"count(src) AS imported_by ORDER BY imported_by DESC LIMIT {limit}",
            params,
        )
        leaf_raw = await self.execute(
            f"MATCH (n:{NodeLabel.ENTITY} {{project_name: $project}}) {leaf_labels}"
            f"AND NOT ()-[:{refs}]->(n) {leaf_columns}",
            params,
        )
        return {"hubs": hubs_raw, "hub_modules": hub_modules_raw, "leaves": leaf_raw}

    async def get_module_import_edges(self, project: str, path: str, *, view: View) -> dict[str, list[dict[str, Any]]]:
        """Direct module-to-module and entity-level import edges.

        Shared by ``analyze_repo(analysis="dependencies")`` and
        ``generate_diagram(diagram_type="imports")`` — identical query, only
        the downstream aggregation/rendering differs.
        """
        imports = view_types([RelType.IMPORTS], view)
        defines = view_types([RelType.DEFINES], view)
        params: dict[str, Any] = {"project": project, "path": path}
        s = None if reads_one_project(project, view) else AnalysisScope(view, project)
        m1_path, m2_path = (s.at("m1"), s.at("m2")) if s else ("m1.file_path", "m2.file_path")
        pa_m1 = f" AND {m1_path} STARTS WITH $path" if path else ""
        # Under several checkouts a row names its modules' projects: the module graph keys a
        # module by project and path (``server.analysis.build_module_graph``).
        owners = f"{s.project_of('m1', 'from_project')}{s.project_of('m2', 'to_project')}" if s else ""
        columns = (
            "RETURN m1.qualified_name AS from_mod, m2.qualified_name AS to_mod, "
            f"{m1_path} AS from_path, {m2_path} AS to_path{owners}"
        )
        if s is not None:
            scoped = s.params(params)
            return {
                "direct": await self.execute(
                    f"{s.pre}MATCH (m1:Module {{project_name: cp}})-[r:{imports}]->(m2:Module) "
                    f"WHERE m2.project_name IN cps AND m1 <> m2{pa_m1}{s.node('m1', 'm2')}{s.edge('r')} {columns}",
                    scoped,
                ),
                "indirect": await self.execute(
                    f"{s.pre}MATCH (m1:Module {{project_name: cp}})-[r:{imports}]->(e)<-[d:{defines}]-(m2:Module) "
                    f"WHERE m2.project_name IN cps AND m1 <> m2 AND NOT e:Module{pa_m1}"
                    f"{s.node('m1', 'e', 'm2')}{s.edge('r', 'd')} {columns}",
                    scoped,
                ),
            }
        direct_raw = await self.execute(
            f"MATCH (m1:Module {{project_name: $project}})-[:{imports}]->"
            "(m2:Module {project_name: $project}) "
            f"WHERE m1 <> m2{pa_m1} {columns}",
            params,
        )
        indirect_raw = await self.execute(
            f"MATCH (m1:Module {{project_name: $project}})-[:{imports}]->(e)"
            f"<-[:{defines}]-(m2:Module {{project_name: $project}}) "
            f"WHERE m1 <> m2 AND NOT e:Module{pa_m1} {columns}",
            params,
        )
        return {"direct": direct_raw, "indirect": indirect_raw}

    async def get_dependency_external_counts(
        self,
        project: str,
        path: str,
        *,
        view: View,
    ) -> dict[str, list[dict[str, Any]]]:
        """External package/symbol import counts — ``analyze_repo(analysis="dependencies")``."""
        imports = view_types([RelType.IMPORTS], view)
        params: dict[str, Any] = {"project": project, "path": path}
        pa_src = " AND src.file_path STARTS WITH $path" if path else ""
        pkg_columns = "RETURN ep.name AS package, ep.ecosystem AS ecosystem, count(src) AS cnt"
        sym_columns = "RETURN es.package AS package, es.ecosystem AS ecosystem, count(src) AS cnt"
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            pa_src = f" AND {s.at('src')} STARTS WITH $path" if path else ""
            scoped = s.params(params)
            return {
                "ext_packages": await self.execute(
                    f"{s.pre}MATCH (src {{project_name: cp}})-[r:{imports}]->(ep:ExternalPackage) "
                    f"WHERE true{pa_src}{s.node('src', 'ep')}{s.edge('r')} {pkg_columns}",
                    scoped,
                ),
                "ext_symbols": await self.execute(
                    f"{s.pre}MATCH (src {{project_name: cp}})-[r:{imports}]->(es:ExternalSymbol) "
                    f"WHERE true{pa_src}{s.node('src', 'es')}{s.edge('r')} {sym_columns}",
                    scoped,
                ),
            }
        ext_pkg_raw = await self.execute(
            f"MATCH (src {{project_name: $project}})-[:{imports}]->(ep:ExternalPackage) "
            f"WHERE true{pa_src} {pkg_columns}",
            params,
        )
        ext_sym_raw = await self.execute(
            f"MATCH (src {{project_name: $project}})-[:{imports}]->(es:ExternalSymbol) "
            f"WHERE true{pa_src} {sym_columns}",
            params,
        )
        return {"ext_packages": ext_pkg_raw, "ext_symbols": ext_sym_raw}

    async def get_quality_data(self, project: str, path: str, *, view: View) -> dict[str, list[dict[str, Any]]]:
        """Per-module entity counts and fan-in-inclusive import edges —
        ``analyze_repo(analysis="quality")``.
        """
        imports = view_types([RelType.IMPORTS], view)
        defines = view_types([RelType.DEFINES], view)
        params: dict[str, Any] = {"project": project, "path": path}
        pa_m = " AND m.file_path STARTS WITH $path" if path else ""
        # Match on either side so a scoped module's fan-in from out-of-scope
        # importers (and fan-out to out-of-scope targets) are both captured —
        # see server.analysis._analyze_quality's docstring-level comment.
        pa_edge = " AND (m1.file_path STARTS WITH $path OR m2.file_path STARTS WITH $path)" if path else ""
        edge_columns = "RETURN m1.qualified_name AS from_mod, m2.qualified_name AS to_mod"
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            pa_mo = f" AND {s.at('mo')} STARTS WITH $path" if path else ""
            pa_edge = f" AND ({s.at('m1')} STARTS WITH $path OR {s.at('m2')} STARTS WITH $path)" if path else ""
            scoped = s.params(params)
            return {
                "entities": await self.execute(
                    f"{s.pre}MATCH (mo:Module {{project_name: cp}})-[r:{defines}]->(e) "
                    f"WHERE NOT e:Module{pa_mo}{s.node('mo', 'e')}{s.edge('r')} "
                    f"RETURN mo.qualified_name AS module, {s.at('mo')} AS file_path, count(e) AS entity_count "
                    "ORDER BY entity_count DESC",
                    scoped,
                ),
                "direct": await self.execute(
                    f"{s.pre}MATCH (m1:Module {{project_name: cp}})-[r:{imports}]->(m2:Module) "
                    f"WHERE m2.project_name IN cps AND m1 <> m2{pa_edge}{s.node('m1', 'm2')}{s.edge('r')} "
                    f"{edge_columns}",
                    scoped,
                ),
                "indirect": await self.execute(
                    f"{s.pre}MATCH (m1:Module {{project_name: cp}})-[r:{imports}]->(e)<-[d:{defines}]-(m2:Module) "
                    f"WHERE m2.project_name IN cps AND m1 <> m2 AND NOT e:Module{pa_edge}"
                    f"{s.node('m1', 'e', 'm2')}{s.edge('r', 'd')} {edge_columns}",
                    scoped,
                ),
            }
        entity_raw = await self.execute(
            f"MATCH (m:Module {{project_name: $project}})-[:{defines}]->(e) "
            f"WHERE NOT e:Module{pa_m} "
            "RETURN m.qualified_name AS module, m.file_path AS file_path, count(e) AS entity_count "
            "ORDER BY entity_count DESC",
            params,
        )
        direct_raw = await self.execute(
            f"MATCH (m1:Module {{project_name: $project}})-[:{imports}]->"
            "(m2:Module {project_name: $project}) "
            f"WHERE m1 <> m2{pa_edge} "
            "RETURN m1.qualified_name AS from_mod, m2.qualified_name AS to_mod",
            params,
        )
        indirect_raw = await self.execute(
            f"MATCH (m1:Module {{project_name: $project}})-[:{imports}]->(e)"
            f"<-[:{defines}]-(m2:Module {{project_name: $project}}) "
            f"WHERE m1 <> m2 AND NOT e:Module{pa_edge} "
            "RETURN m1.qualified_name AS from_mod, m2.qualified_name AS to_mod",
            params,
        )
        return {"entities": entity_raw, "direct": direct_raw, "indirect": indirect_raw}

    async def get_patterns_data(
        self,
        project: str,
        path: str,
        limit: int,
        *,
        view: View,
    ) -> dict[str, list[dict[str, Any]]]:
        """Inheritance, enums, visibility distribution, docstring coverage, and
        detected patterns — ``analyze_repo(analysis="patterns")``.
        """
        inherits = view_types([RelType.INHERITS], view)
        defines = view_types([RelType.DEFINES], view)
        handles = view_types([RelType.HANDLES_COMMAND, RelType.HANDLES_ROUTE, RelType.HANDLES_EVENT], view)
        params: dict[str, Any] = {"project": project, "path": path}
        pa = " AND child.file_path STARTS WITH $path" if path else ""
        pa_n = " AND n.file_path STARTS WITH $path" if path else ""
        inherit_columns = (
            "RETURN child.name AS child, child.qualified_name AS child_qn, "
            f"parent.name AS parent, parent.qualified_name AS parent_qn LIMIT {limit}"
        )
        doc_columns = (
            "WITH count(n) AS total, "
            "sum(CASE WHEN n.docstring IS NOT NULL AND n.docstring <> '' THEN 1 ELSE 0 END) AS documented "
            "RETURN total, documented"
        )
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            pa = f" AND {s.at('child')} STARTS WITH $path" if path else ""
            pa_n = f" AND {s.at('n')} STARTS WITH $path" if path else ""
            scoped = s.params(params)
            return {
                "inheritance": await self.execute(
                    f"{s.pre}MATCH (child:TypeDef {{project_name: cp}})-[r:{inherits}]->(parent) "
                    f"WHERE true{pa}{s.node('child', 'parent')}{s.edge('r')} {inherit_columns}",
                    scoped,
                ),
                "enums": await self.execute(
                    f"{s.pre}MATCH (n:TypeDef {{project_name: cp, kind: 'enum'}}) WHERE true{pa_n}{s.node('n')} "
                    f"OPTIONAL MATCH (n)-[d:{defines}]->(val:Value) WHERE true{s.node('val')}{s.edge('d')} "
                    f"RETURN n.name AS name, n.qualified_name AS qn, {s.at('n')} AS file_path, "
                    f"count(val) AS members ORDER BY name LIMIT {limit}",
                    scoped,
                ),
                "visibility": await self.execute(
                    f"{s.pre}MATCH (n {{project_name: cp}}) WHERE n.visibility IS NOT NULL{pa_n}{s.node('n')} "
                    "RETURN n.visibility AS visibility, count(n) AS cnt ORDER BY cnt DESC",
                    scoped,
                ),
                "docstring": await self.execute(
                    f"{s.pre_any}MATCH (n) WHERE n.project_name IN cps "
                    f"AND (n:Callable OR n:TypeDef OR n:Value){pa_n}{s.node('n')} {doc_columns}",
                    scoped,
                ),
                "detected_patterns": await self.execute(
                    f"{s.pre}MATCH (n {{project_name: cp}})-[r:{handles}]->(target) "
                    f"WHERE true{pa_n}{s.node('n', 'target')}{s.edge('r')} "
                    f"RETURN {base_type_of('r', view)} AS pattern_type, n.name AS name, n.qualified_name AS qn, "
                    f"target.name AS target_name ORDER BY pattern_type, name LIMIT {limit}",
                    scoped,
                ),
            }
        inherit_raw = await self.execute(
            f"MATCH (child:TypeDef {{project_name: $project}})-[:{inherits}]->(parent) "
            f"WHERE true{pa} {inherit_columns}",
            params,
        )
        enum_raw = await self.execute(
            "MATCH (n:TypeDef {project_name: $project, kind: 'enum'})"
            f" WHERE true{pa_n} "
            f"OPTIONAL MATCH (n)-[:{defines}]->(m:Value) "
            "RETURN n.name AS name, n.qualified_name AS qn, n.file_path AS file_path, "
            f"count(m) AS members ORDER BY name LIMIT {limit}",
            params,
        )
        vis_raw = await self.execute(
            "MATCH (n {project_name: $project}) "
            f"WHERE n.visibility IS NOT NULL{pa_n} "
            "RETURN n.visibility AS visibility, count(n) AS cnt "
            "ORDER BY cnt DESC",
            params,
        )
        doc_raw = await self.execute(
            f"MATCH (n {{project_name: $project}}) WHERE (n:Callable OR n:TypeDef OR n:Value){pa_n} {doc_columns}",
            params,
        )
        pattern_raw = await self.execute(
            f"MATCH (n {{project_name: $project}})-[r:{handles}]->(target) "
            f"WHERE true{pa_n} "
            "RETURN type(r) AS pattern_type, n.name AS name, n.qualified_name AS qn, "
            f"target.name AS target_name ORDER BY pattern_type, name LIMIT {limit}",
            params,
        )
        return {
            "inheritance": inherit_raw,
            "enums": enum_raw,
            "visibility": vis_raw,
            "docstring": doc_raw,
            "detected_patterns": pattern_raw,
        }

    async def get_dead_code_candidates(self, project: str, path: str, *, view: View) -> list[dict[str, Any]]:
        """Invocable Callables/TypeDefs nothing references — ``analyze_repo(analysis="dead_code")``.

        Restricted to ``_CODE_ENTITY_KINDS`` so that config/infra declarations
        (Terraform resources, k8s objects, SQL tables, Dockerfile stages, CI
        jobs, ...) do not swamp the result: they carry the same Callable/TypeDef
        labels as real code but can never receive a CALLS edge, so a label-only
        filter reports every one of them as dead.

        In an overlay view "nothing references" means nothing the view shows: a base
        function called only from the worktree (over its ``OVL_CALLS``) is alive there and
        dead in main, and one whose only caller file the worktree replaced is dead there.
        """
        params: dict[str, Any] = {
            "project": project,
            "path": path,
            "code_kinds": sorted(_CODE_ENTITY_KINDS),
            "hook_decorators": sorted(_FRAMEWORK_HOOK_DECORATORS),
            "grant_kinds": sorted(_GRANT_ONLY_KINDS),
        }
        # One statement per label. `(n {project_name}) WHERE (n:Callable OR n:TypeDef) AND
        # n.kind IN $code_kinds` planned a union of lookups on the database-wide kind index
        # under nested Unwinds over the 20-kind list, and timed out at 10 s on a 131k-node
        # graph for a 12k-node project. Labelled, each is one project_name index scan.
        rows: list[dict[str, Any]] = []
        for label in (NodeLabel.CALLABLE, NodeLabel.TYPE_DEF):
            rows += await self._dead_code_candidates_for(label, project, path, params, view=view)
        return sorted(
            rows,
            key=lambda r: (r["file_path"] is None, r["file_path"] or "", r["line_start"] is None, r["line_start"] or 0),
        )

    async def _dead_code_candidates_for(
        self, label: NodeLabel, project: str, path: str, params: dict[str, Any], *, view: View
    ) -> list[dict[str, Any]]:
        n_path = "n.file_path"
        # "Unused" cannot mean "no CALLS edge". A class is used by being annotated,
        # subclassed or imported, and instantiating it calls its __init__ rather than the
        # class — so a CALLS-only test called 29 of 30 live entities in one package dead,
        # while the graph itself held the disproof (AppContext: 34 incoming edges,
        # including USES_TYPE). Acting on that output deletes working code, which makes a
        # false positive here far more expensive than a miss.
        refs = view_types(
            [
                *(RelType.CALLS, RelType.USES_TYPE, RelType.IMPORTS),
                *(RelType.INHERITS, RelType.IMPLEMENTS, RelType.OVERRIDES),
                # Handed to a registry or a callback slot counts as used, even though the
                # call that eventually runs it is a framework's, not this codebase's.
                RelType.REFERENCES,
            ],
            view,
        )
        defines = view_types([RelType.DEFINES], view)
        calls = view_types([RelType.CALLS], view)
        registered = view_types([RelType.REGISTERED_BY], view)
        overrides = view_types([RelType.OVERRIDES], view)
        implements = view_types([RelType.IMPLEMENTS], view)
        if reads_one_project(project, view):
            anchor = f"MATCH (n:{label} {{project_name: $project}}) "
            node_n = ""
            inbound = (
                f"AND NOT EXISTS {{ MATCH (n)<-[:{refs}]-(src) WHERE NOT coalesce(src.kind, '') IN $grant_kinds }} "
            )
            member_call = f"AND NOT (n)-[:{defines}]->()<-[:{calls}]-() "
            nested = f"AND NOT (:{NodeLabel.CALLABLE})-[:{defines}]->(n) "
            registered_by = f"AND NOT (n)-[:{registered}]->() "
            overrides_base = f"AND NOT (n)-[:{overrides}]->() "
            implements_stub = f"AND NOT (n)-[:{implements}]->() "
        else:
            # Every edge and the node at its far end must be in the view: a base edge from a
            # caller file the overlay shadows keeps nothing alive there.
            s = AnalysisScope(view, project)
            params = s.params(params)
            anchor = f"{s.pre}MATCH (n:{label} {{project_name: cp}}) "
            n_path = s.at("n")
            node_n = s.node("n")
            inbound = (
                f"AND NOT EXISTS {{ MATCH (n)<-[r:{refs}]-(src) "
                f"WHERE NOT coalesce(src.kind, '') IN $grant_kinds{s.edge('r')}{s.node('src')} }} "
            )
            member_call = (
                f"AND NOT EXISTS {{ MATCH (n)-[d:{defines}]->(k)<-[c:{calls}]-(x) "
                f"WHERE true{s.edge('d', 'c')}{s.node('k', 'x')} }} "
            )
            nested = (
                f"AND NOT EXISTS {{ MATCH (o:{NodeLabel.CALLABLE})-[d:{defines}]->(n) "
                f"WHERE true{s.edge('d')}{s.node('o')} }} "
            )
            target_ok = f"WHERE true{s.edge('r')}{s.node('y')} }} "
            registered_by = f"AND NOT EXISTS {{ MATCH (n)-[r:{registered}]->(y) {target_ok}"
            overrides_base = f"AND NOT EXISTS {{ MATCH (n)-[r:{overrides}]->(y) {target_ok}"
            implements_stub = f"AND NOT EXISTS {{ MATCH (n)-[r:{implements}]->(y) {target_ok}"
        pa = f" AND {n_path} STARTS WITH $path" if path else ""
        return await self.execute(
            f"{anchor}"
            f"WHERE n.kind IN $code_kinds "
            f"AND NOT n.name STARTS WITH '__'{pa}{node_n} "
            # The inbound test names its source so grants can be excluded from it. A
            # permission set gives every Apex class it grants an inbound IMPORTS, which
            # made `NOT ()-[...]->(n)` false for all of them the moment permission sets
            # were indexed: the analysis returned zero dead Apex in any org where most
            # classes are granted somewhere, which is every org. Being *visible to* a
            # profile is not being *used by* anything.
            # Written from `n`, never from `src`: Memgraph plans an EXISTS subquery from its
            # first node, and `(src)-[...]->(n)` became a scan of the whole database per
            # candidate -- past 30 s for 7.7k candidates, against 0.02 s anchored on `n`.
            f"{inbound}"
            # Constructing a class produces an edge to its __init__, not to the class.
            f"{member_call}"
            # A function defined INSIDE another function is reached through its enclosing
            # scope, not by name: a decorator registers it, a closure returns it, a
            # callback receives it. Nothing calls it directly and nothing ever will, so a
            # by-name test reports every one of them dead. Indexing nested functions added
            # 39 such false positives here in one commit — 20 of them the @mcp.tool()
            # handlers that ARE this server's public surface. Its liveness is the
            # enclosing function's liveness, which this predicate already judges separately.
            f"{nested}"
            # A registered handler is reached by whatever owns the registry. The edge runs
            # FROM the handler ("registered by"), so liveness is an outbound test here.
            f"{registered_by}"
            # An override is reached through its base. The graph already HELD this fact and
            # the predicate discarded it: EmbedConsumer._pre_run overrides
            # TierConsumer._pre_run, which TierConsumer.run calls. The template-method hook
            # was 100% false-positive.
            f"{overrides_base}"
            # A decorator with a registration argument IS the inbound edge, whoever owns the
            # registry. `@app.command("mine-git-history")` reduces to the bare attribute
            # `command`, which names no project callable, so REGISTERED_BY is dropped and
            # every Typer command and @mcp.tool() handler looked dead — while the node
            # carried the proof as a property the predicate never read.
            # decorator_NAME, not decorator_arg: `@app.command()` with bare parens has no
            # string, and testing the argument left `status`/`health`/`doctor`/`watch`
            # listed while the three renamed commands were excluded. The name is set for
            # any CALLED decorator, which is exactly the registration signal.
            "AND n.decorator_name IS NULL "
            # A framework calls these by convention, never by name.
            "AND NOT coalesce(n.decorator_name, '') IN $hook_decorators "
            # A property is READ (`obj.ok`), and an attribute read is not a call, so zero
            # inbound edges is the expected state for one rather than evidence about it.
            "AND n.kind <> 'property' "
            # Same shape for a Protocol implementation: SqliteGraphClient's methods are
            # called through GraphBackend, never by name, and the IMPLEMENTS edge runs FROM
            # the concrete method TO the stub. Sampling the output found the top 10 hits
            # were all this one class — 16 of 77 — reachable and reported dead.
            f"{implements_stub}"
            f"RETURN n.name AS name, n.qualified_name AS qn, {primary_label_expr('n')} AS label, "
            f"n.kind AS kind, {n_path} AS file_path, n.line_start AS line_start "
            f"ORDER BY {'n.file_path' if n_path == 'n.file_path' else 'file_path'}, n.line_start",
            params,
        )

    async def get_complexity_hotspots(self, project: str, path: str, limit: int, *, view: View) -> list[dict[str, Any]]:
        """Top-N Callables by LOC span — ``analyze_repo(analysis="complexity")``."""
        params: dict[str, Any] = {"project": project, "path": path}
        n_path = "n.file_path"
        anchor = "MATCH (n:Callable {project_name: $project}) "
        node_n = ""
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            params = s.params(params)
            anchor = f"{s.pre}MATCH (n:Callable {{project_name: cp}}) "
            n_path = s.at("n")
            node_n = s.node("n")
        pa = f" AND {n_path} STARTS WITH $path" if path else ""
        return await self.execute(
            f"{anchor}"
            f"WHERE n.line_start IS NOT NULL AND n.line_end IS NOT NULL{pa}{node_n} "
            f"RETURN n.name AS name, n.qualified_name AS qn, n.kind AS kind, {n_path} AS file_path, "
            "n.line_start AS line_start, n.line_end AS line_end, (n.line_end - n.line_start) AS loc_span "
            f"ORDER BY loc_span DESC LIMIT {limit}",
            params,
        )

    async def get_git_signals_data(
        self,
        project: str,
        path: str,
        limit: int,
        bus_factor_threshold: int,
        *,
        view: View,
    ) -> dict[str, list[dict[str, Any]]]:
        """Commit-count hotspots, bus-factor risks, and co-change pairs —
        ``analyze_repo(analysis="git_signals")``.

        In an overlay view (plan D13) a file the worktree changed answers with the worktree's
        own mined properties and every other file with its base's -- main's history, not the
        branch's -- marked ``history_source: "base"``. The exact per-file branch history is
        Phase 2.
        """
        co_changes = view_types([RelType.CO_CHANGES_WITH], view)
        params: dict[str, Any] = {"project": project, "path": path, "max_authors": bus_factor_threshold}
        pa = " AND n.file_path STARTS WITH $path" if path else ""
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            scoped = s.params(params)
            source = "CASE WHEN {var}.project_name IN $atlas_bases THEN 'base' END" if view.is_overlay else "null"
            pa = f" AND {s.at('n')} STARTS WITH $path" if path else ""
            pa_edge = f" AND ({s.at('a')} STARTS WITH $path OR {s.at('b')} STARTS WITH $path)" if path else ""
            return {
                "hotspots": await self.execute(
                    f"{s.pre}MATCH (n {{project_name: cp}}) WHERE n.git_commit_count IS NOT NULL{pa}{s.node('n')} "
                    f"RETURN n.name AS name, n.qualified_name AS qn, {s.at('n')} AS file_path, "
                    "n.git_commit_count AS commit_count, n.git_author_count AS author_count, "
                    "n.git_days_since_last_commit AS days_since_last_commit, "
                    f"{source.format(var='n')} AS history_source "
                    f"ORDER BY commit_count DESC LIMIT {limit}",
                    scoped,
                ),
                "bus_factor": await self.execute(
                    f"{s.pre}MATCH (n {{project_name: cp}}) "
                    f"WHERE n.git_commit_count IS NOT NULL AND n.git_author_count <= $max_authors{pa}{s.node('n')} "
                    f"RETURN n.name AS name, n.qualified_name AS qn, {s.at('n')} AS file_path, "
                    "n.git_commit_count AS commit_count, n.git_author_count AS author_count, "
                    f"{source.format(var='n')} AS history_source "
                    f"ORDER BY commit_count DESC LIMIT {limit}",
                    scoped,
                ),
                # CO_CHANGES_WITH is out-of-band and an overlay never writes an OVL_ one: a pair
                # of base files reports main's co-change history.
                "co_change": await self.execute(
                    f"{s.pre}MATCH (a {{project_name: cp}})-[r:{co_changes}]->(b) "
                    f"WHERE b.project_name IN cps{pa_edge}{s.node('a', 'b')}{s.edge('r')} "
                    f"RETURN a.qualified_name AS a_qn, {s.at('a')} AS a_path, "
                    f"b.qualified_name AS b_qn, {s.at('b')} AS b_path, r.count AS count, "
                    f"{source.format(var='a')} AS history_source "
                    f"ORDER BY count DESC LIMIT {limit}",
                    scoped,
                ),
            }
        hotspots_raw = await self.execute(
            "MATCH (n {project_name: $project}) "
            f"WHERE n.git_commit_count IS NOT NULL{pa} "
            "RETURN n.name AS name, n.qualified_name AS qn, n.file_path AS file_path, "
            "n.git_commit_count AS commit_count, n.git_author_count AS author_count, "
            "n.git_days_since_last_commit AS days_since_last_commit "
            f"ORDER BY commit_count DESC LIMIT {limit}",
            params,
        )
        bus_factor_raw = await self.execute(
            "MATCH (n {project_name: $project}) "
            f"WHERE n.git_commit_count IS NOT NULL AND n.git_author_count <= $max_authors{pa} "
            "RETURN n.name AS name, n.qualified_name AS qn, n.file_path AS file_path, "
            "n.git_commit_count AS commit_count, n.git_author_count AS author_count "
            f"ORDER BY commit_count DESC LIMIT {limit}",
            params,
        )
        pa_edge = " AND (a.file_path STARTS WITH $path OR b.file_path STARTS WITH $path)" if path else ""
        co_change_raw = await self.execute(
            f"MATCH (a {{project_name: $project}})-[r:{co_changes}]->(b {{project_name: $project}}) "
            f"WHERE true{pa_edge} "
            "RETURN a.qualified_name AS a_qn, a.file_path AS a_path, "
            "b.qualified_name AS b_qn, b.file_path AS b_path, r.count AS count "
            f"ORDER BY count DESC LIMIT {limit}",
            params,
        )
        return {"hotspots": hotspots_raw, "bus_factor": bus_factor_raw, "co_change": co_change_raw}

    async def get_diagram_packages(
        self,
        project: str,
        path: str,
        max_nodes: int,
        *,
        view: View,
    ) -> list[dict[str, Any]]:
        """Package→child (Package|Module) CONTAINS edges — ``generate_diagram(diagram_type="packages")``.
        In an overlay view a worktree Package that replaced its ``__init__.py`` reaches the base
        children it left alone over its ``OVL_CONTAINS`` edges (plan C1)."""
        contains = view_types([RelType.CONTAINS], view)
        params: dict[str, Any] = {"project": project, "path": path, "limit": max_nodes}
        pa = " AND child.file_path STARTS WITH $path" if path else ""
        columns = (
            "RETURN pkg.qualified_name AS parent_qn, pkg.name AS parent_name, "
            f"{primary_label_expr('child')} AS child_label, child.qualified_name AS child_qn, child.name AS child_name "
            "ORDER BY parent_qn, child_qn LIMIT $limit"
        )
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            pa = f" AND {s.at('child')} STARTS WITH $path" if path else ""
            return await self.execute(
                # `pre_any`, not `pre`: the far end is a label disjunction (AnalysisScope.pre_any).
                f"{s.pre_any}MATCH (pkg:Package)-[r:{contains}]->(child) WHERE pkg.project_name IN cps "
                f"AND (child:Package OR child:Module){pa}{s.node('pkg', 'child')}{s.edge('r')} {columns}",
                s.params(params),
            )
        return await self.execute(
            f"MATCH (pkg:Package {{project_name: $project}})-[:{contains}]->(child) "
            f"WHERE (child:Package OR child:Module){pa} {columns}",
            params,
        )

    async def get_diagram_inheritance(
        self,
        project: str,
        path: str,
        max_nodes: int,
        *,
        view: View,
    ) -> list[dict[str, Any]]:
        """Child→parent TypeDef INHERITS edges — ``generate_diagram(diagram_type="inheritance")``."""
        inherits = view_types([RelType.INHERITS], view)
        params: dict[str, Any] = {"project": project, "path": path, "limit": max_nodes}
        pa = " AND child.file_path STARTS WITH $path" if path else ""
        columns = (
            "RETURN child.name AS child_name, child.qualified_name AS child_qn, "
            "child.kind AS child_kind, "
            "parent.name AS parent_name, parent.qualified_name AS parent_qn "
            "ORDER BY parent_qn, child_qn LIMIT $limit"
        )
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            pa = f" AND {s.at('child')} STARTS WITH $path" if path else ""
            return await self.execute(
                f"{s.pre}MATCH (child:TypeDef {{project_name: cp}})-[r:{inherits}]->(parent) "
                f"WHERE true{pa}{s.node('child', 'parent')}{s.edge('r')} {columns}",
                s.params(params),
            )
        return await self.execute(
            f"MATCH (child:TypeDef {{project_name: $project}})-[:{inherits}]->(parent) WHERE true{pa} {columns}",
            params,
        )

    async def get_diagram_module_detail(
        self,
        project: str,
        path: str,
        max_nodes: int,
        *,
        view: View,
    ) -> dict[str, Any] | None:
        """Module lookup + its top-level entities/methods/inheritance —
        ``generate_diagram(diagram_type="module_detail")``. Returns ``None``
        when no module matches *path*.
        """
        defines = view_types([RelType.DEFINES], view)
        inherits = view_types([RelType.INHERITS], view)
        params: dict[str, Any] = {"project": project, "path": path}
        if not reads_one_project(project, view):
            s = AnalysisScope(view, project)
            # The node predicate decides the lookup: a path the worktree changed must find
            # its own module, never the shadowed base one ahead of it in the order.
            modules = await self.execute(
                f"{s.pre}MATCH (mo:Module {{project_name: cp}}) WHERE {s.at('mo')} STARTS WITH $path{s.node('mo')} "
                "RETURN mo.name AS name, mo.qualified_name AS qn, mo.uid AS uid "
                "ORDER BY mo.qualified_name LIMIT 1",
                s.params(params),
            )
            if not modules:
                return None
            mod = modules[0]
            uid_params = {"uid": mod["uid"], **_view_params(view)}
            return {
                "module": mod,
                "entities": await self.execute(
                    f"{s.pre_uid}MATCH (mo:{NodeLabel.ENTITY} {{uid: $uid}})-[r:{defines}]->(e) "
                    f"WHERE true{s.node('e')}{s.edge('r')} "
                    f"RETURN e.name AS name, e.qualified_name AS qn, {primary_label_expr('e')} AS label, "
                    f"e.kind AS kind, e.visibility AS vis, e.signature AS sig ORDER BY e.line_start LIMIT {max_nodes}",
                    uid_params,
                ),
                "methods": await self.execute(
                    f"{s.pre_uid}MATCH (mo:{NodeLabel.ENTITY} {{uid: $uid}})-[r1:{defines}]->(td:TypeDef)"
                    f"-[r2:{defines}]->(method:Callable) WHERE true{s.node('td', 'method')}{s.edge('r1', 'r2')} "
                    "RETURN td.qualified_name AS class_qn, td.name AS class_name, "
                    "method.name AS name, method.visibility AS vis, method.kind AS kind "
                    f"ORDER BY td.name, method.line_start LIMIT {max_nodes}",
                    uid_params,
                ),
                "inherits": await self.execute(
                    f"{s.pre_uid}MATCH (mo:{NodeLabel.ENTITY} {{uid: $uid}})-[r1:{defines}]->(td:TypeDef)"
                    f"-[r2:{inherits}]->(parent) WHERE true{s.node('td', 'parent')}{s.edge('r1', 'r2')} "
                    "RETURN td.qualified_name AS child_qn, td.name AS child_name, "
                    "parent.qualified_name AS parent_qn, parent.name AS parent_name "
                    f"LIMIT {max_nodes}",
                    uid_params,
                ),
            }
        modules = await self.execute(
            "MATCH (m:Module {project_name: $project}) "
            "WHERE m.file_path STARTS WITH $path "
            "RETURN m.name AS name, m.qualified_name AS qn, m.uid AS uid "
            "ORDER BY m.qualified_name LIMIT 1",
            params,
        )
        if not modules:
            return None
        mod = modules[0]
        entities = await self.execute(
            f"MATCH (m:{NodeLabel.ENTITY} {{uid: $uid}})-[:{defines}]->(e) "
            f"RETURN e.name AS name, e.qualified_name AS qn, {primary_label_expr('e')} AS label, "
            f"e.kind AS kind, e.visibility AS vis, e.signature AS sig ORDER BY e.line_start LIMIT {max_nodes}",
            {"uid": mod["uid"]},
        )
        methods = await self.execute(
            f"MATCH (m:{NodeLabel.ENTITY} {{uid: $uid}})-[:{defines}]->(td:TypeDef)-[:{defines}]->(method:Callable) "
            "RETURN td.qualified_name AS class_qn, td.name AS class_name, "
            "method.name AS name, method.visibility AS vis, method.kind AS kind "
            f"ORDER BY td.name, method.line_start LIMIT {max_nodes}",
            {"uid": mod["uid"]},
        )
        inherits = await self.execute(
            f"MATCH (m:{NodeLabel.ENTITY} {{uid: $uid}})-[:{defines}]->(td:TypeDef)-[:{inherits}]->(parent) "
            "RETURN td.qualified_name AS child_qn, td.name AS child_name, "
            "parent.qualified_name AS parent_qn, parent.name AS parent_name "
            f"LIMIT {max_nodes}",
            {"uid": mod["uid"]},
        )
        return {"module": mod, "entities": entities, "methods": methods, "inherits": inherits}

    async def get_module_summary(
        self,
        project: str,
        path: str,
        limit: int,
        edge_limit: int,
        *,
        view: View,
    ) -> dict[str, list[dict[str, Any]]]:
        """Whole-scope skeleton + boundary — ``analyze_repo(analysis="module_summary")``.

        *path* is a file or directory prefix; every Module/TypeDef/Callable/Value
        whose ``file_path`` starts with it is "in scope". Six record lists come
        back: ``modules`` and ``entities`` (the skeleton — signature, docstring,
        visibility, line span, DEFINES parent), ``internal_edges`` (both endpoints
        in scope), ``fan_in``/``fan_out`` (exactly one endpoint in scope — the
        boundary an agent needs to judge whether a change is safe), and ``docs``
        (inbound DOCUMENTS links).

        Edge rows return ``properties(r)`` wholesale rather than named
        confidence/strategy columns so any relationship property that exists
        (ADR-0014's ``confidence``/``strategy`` plus later additions) reaches
        the formatter without another query change.

        In an overlay view a scope mixes the worktree's changed files with its base's
        unchanged ones; an ``OVL_`` edge reports its base type, and its ``view`` key is dropped.
        """
        params: dict[str, Any] = {"project": project, "path": path, "limit": limit, "edge_limit": edge_limit}
        if not reads_one_project(project, view):
            return await self._scoped_module_summary(project, params, view=view)
        defines = view_types([RelType.DEFINES], view)
        documents = view_types([RelType.DOCUMENTS], view)
        structural_types = [RelType.CALLS, RelType.INHERITS, RelType.IMPLEMENTS, RelType.USES_TYPE, RelType.OVERRIDES]
        structural = view_types(structural_types, view)
        boundary = view_types([*structural_types, RelType.IMPORTS], view)
        modules = await self.execute(
            f"MATCH (m:{NodeLabel.MODULE} {{project_name: $project}}) WHERE m.file_path STARTS WITH $path "
            "RETURN m.qualified_name AS qn, m.name AS name, m.file_path AS file_path, "
            "m.docstring AS docstring ORDER BY m.file_path LIMIT $limit",
            params,
        )
        entities = await self.execute(
            "MATCH (e {project_name: $project}) "
            f"WHERE (e:{NodeLabel.TYPE_DEF} OR e:{NodeLabel.CALLABLE} OR e:{NodeLabel.VALUE}) "
            "AND e.file_path STARTS WITH $path "
            f"OPTIONAL MATCH (p)-[:{defines}]->(e) "
            f"RETURN e.uid AS uid, e.name AS name, e.qualified_name AS qn, {primary_label_expr('e')} AS label, "
            "e.kind AS kind, e.visibility AS vis, e.signature AS sig, e.docstring AS docstring, "
            "e.line_start AS line_start, e.line_end AS line_end, e.file_path AS file_path, "
            "p.qualified_name AS parent_qn ORDER BY e.file_path, e.line_start LIMIT $limit",
            params,
        )
        internal_edges = await self.execute(
            f"MATCH (a {{project_name: $project}})-[r:{structural}]->(b {{project_name: $project}}) "
            "WHERE a.file_path STARTS WITH $path AND b.file_path STARTS WITH $path AND a.uid <> b.uid "
            "RETURN a.qualified_name AS from_qn, b.qualified_name AS to_qn, type(r) AS rel_type, "
            "properties(r) AS props ORDER BY rel_type, from_qn, to_qn LIMIT $edge_limit",
            params,
        )
        fan_in = await self.execute(
            f"MATCH (a {{project_name: $project}})-[r:{boundary}]->(b {{project_name: $project}}) "
            "WHERE b.file_path STARTS WITH $path "
            "AND (a.file_path IS NULL OR NOT a.file_path STARTS WITH $path) "
            "RETURN a.qualified_name AS from_qn, a.name AS from_name, a.file_path AS from_path, "
            f"{primary_label_expr('a')} AS from_label, b.qualified_name AS to_qn, type(r) AS rel_type, "
            "properties(r) AS props ORDER BY rel_type, to_qn, from_qn LIMIT $edge_limit",
            params,
        )
        fan_out = await self.execute(
            f"MATCH (a {{project_name: $project}})-[r:{boundary}]->(b {{project_name: $project}}) "
            "WHERE a.file_path STARTS WITH $path "
            "AND (b.file_path IS NULL OR NOT b.file_path STARTS WITH $path) "
            "RETURN a.qualified_name AS from_qn, b.qualified_name AS to_qn, b.name AS to_name, "
            f"b.file_path AS to_path, {primary_label_expr('b')} AS to_label, type(r) AS rel_type, "
            "properties(r) AS props ORDER BY rel_type, from_qn, to_qn LIMIT $edge_limit",
            params,
        )
        docs = await self.execute(
            f"MATCH (d)-[r:{documents}]->(e {{project_name: $project}}) "
            "WHERE e.file_path STARTS WITH $path "
            f"RETURN d.qualified_name AS doc_qn, d.name AS doc_name, {primary_label_expr('d')} AS doc_label, "
            "e.qualified_name AS to_qn, r.link_type AS link_type ORDER BY to_qn, doc_qn LIMIT $limit",
            params,
        )
        return {
            "modules": modules,
            "entities": entities,
            "internal_edges": internal_edges,
            "fan_in": fan_in,
            "fan_out": fan_out,
            "docs": docs,
        }

    async def _scoped_module_summary(
        self, project: str, params: dict[str, Any], *, view: View
    ) -> dict[str, list[dict[str, Any]]]:
        """``get_module_summary`` over ``View.code_projects``, through the view (``AnalysisScope``)."""
        defines = view_types([RelType.DEFINES], view)
        documents = view_types([RelType.DOCUMENTS], view)
        structural_types = [RelType.CALLS, RelType.INHERITS, RelType.IMPLEMENTS, RelType.USES_TYPE, RelType.OVERRIDES]
        structural = view_types(structural_types, view)
        boundary = view_types([*structural_types, RelType.IMPORTS], view)
        s = AnalysisScope(view, project)
        scoped = s.params(params)
        rel_type = base_type_of("r", view)
        # Every path is matched and shown through `at`; with directories a row orders by the
        # shown path, its `file_path` column.
        mo_path, e_path, a_path, b_path = s.at("mo"), s.at("e"), s.at("a"), s.at("b")
        mo_order, e_order = ("file_path", "file_path") if s.dirs else ("mo.file_path", "e.file_path")
        modules = await self.execute(
            f"{s.pre}MATCH (mo:{NodeLabel.MODULE} {{project_name: cp}}) "
            f"WHERE {mo_path} STARTS WITH $path{s.node('mo')} "
            f"RETURN mo.qualified_name AS qn, mo.name AS name, {mo_path} AS file_path, "
            f"mo.docstring AS docstring ORDER BY {mo_order} LIMIT $limit",
            scoped,
        )
        entities = await self.execute(
            f"{s.pre_any}MATCH (e) WHERE e.project_name IN cps "
            f"AND (e:{NodeLabel.TYPE_DEF} OR e:{NodeLabel.CALLABLE} OR e:{NodeLabel.VALUE}) "
            f"AND {e_path} STARTS WITH $path{s.node('e')} "
            f"OPTIONAL MATCH (p)-[d:{defines}]->(e) WHERE true{s.node('p')}{s.edge('d')} "
            f"RETURN e.uid AS uid, e.name AS name, e.qualified_name AS qn, {primary_label_expr('e')} AS label, "
            "e.kind AS kind, e.visibility AS vis, e.signature AS sig, e.docstring AS docstring, "
            f"e.line_start AS line_start, e.line_end AS line_end, {e_path} AS file_path, "
            f"p.qualified_name AS parent_qn ORDER BY {e_order}, e.line_start LIMIT $limit",
            scoped,
        )
        internal_edges = await self.execute(
            f"{s.pre}MATCH (a {{project_name: cp}})-[r:{structural}]->(b) "
            f"WHERE b.project_name IN cps AND {a_path} STARTS WITH $path AND {b_path} STARTS WITH $path "
            f"AND a.uid <> b.uid{s.node('a', 'b')}{s.edge('r')} "
            f"RETURN a.qualified_name AS from_qn, b.qualified_name AS to_qn, {rel_type} AS rel_type, "
            "properties(r) AS props ORDER BY rel_type, from_qn, to_qn LIMIT $edge_limit",
            scoped,
        )
        fan_in = await self.execute(
            f"{s.pre}MATCH (a {{project_name: cp}})-[r:{boundary}]->(b) "
            f"WHERE b.project_name IN cps AND {b_path} STARTS WITH $path "
            f"AND (a.file_path IS NULL OR NOT {a_path} STARTS WITH $path){s.node('a', 'b')}{s.edge('r')} "
            f"RETURN a.qualified_name AS from_qn, a.name AS from_name, {a_path} AS from_path, "
            f"{primary_label_expr('a')} AS from_label, b.qualified_name AS to_qn, {rel_type} AS rel_type, "
            "properties(r) AS props ORDER BY rel_type, to_qn, from_qn LIMIT $edge_limit",
            scoped,
        )
        fan_out = await self.execute(
            f"{s.pre}MATCH (a {{project_name: cp}})-[r:{boundary}]->(b) "
            f"WHERE b.project_name IN cps AND {a_path} STARTS WITH $path "
            f"AND (b.file_path IS NULL OR NOT {b_path} STARTS WITH $path){s.node('a', 'b')}{s.edge('r')} "
            "RETURN a.qualified_name AS from_qn, b.qualified_name AS to_qn, b.name AS to_name, "
            f"{b_path} AS to_path, {primary_label_expr('b')} AS to_label, {rel_type} AS rel_type, "
            "properties(r) AS props ORDER BY rel_type, from_qn, to_qn LIMIT $edge_limit",
            scoped,
        )
        docs = await self.execute(
            f"{s.pre}MATCH (d)-[r:{documents}]->(e {{project_name: cp}}) "
            f"WHERE {e_path} STARTS WITH $path{s.node('d', 'e')}{s.edge('r')} "
            f"RETURN d.qualified_name AS doc_qn, d.name AS doc_name, {primary_label_expr('d')} AS doc_label, "
            "e.qualified_name AS to_qn, r.link_type AS link_type ORDER BY to_qn, doc_qn LIMIT $limit",
            scoped,
        )
        for row in (*internal_edges, *fan_in, *fan_out):
            if isinstance(row.get("props"), dict):
                row["props"] = {k: v for k, v in row["props"].items() if k != "view"}
        return {
            "modules": modules,
            "entities": entities,
            "internal_edges": internal_edges,
            "fan_in": fan_in,
            "fan_out": fan_out,
            "docs": docs,
        }

    # -- Context expansion / navigation (search/engine.py's expand_context) ---

    # In a view that filters, every node a context read returns besides the anchor -- and
    # the anchor itself in get_entity_by_uid -- passes the view's node predicate, and every
    # edge it crosses the edge predicate. A shadowed Package hides like any other node.

    async def get_entity_by_uid(self, uid: str, label: str = "", *, view: View) -> dict[str, Any] | None:
        """Single node fetch by uid (optionally label-scoped) — ``expand_context``'s target lookup.
        None for a node *view* does not show."""
        label_clause = f":{label}" if label else f":{NodeLabel.ENTITY}"
        if view.is_plain:
            query = f"MATCH (n{label_clause} {{uid: $uid}}) RETURN n"
        else:
            query = f"{_VIEW_PRELUDE} MATCH (n{label_clause} {{uid: $uid}}) WHERE {_node_ok('n')} RETURN n"
        records = await self.execute(query, {"uid": uid, **_view_params(view)})
        return records[0].get("n") if records else None

    async def get_defining_parent(self, uid: str, *, view: View) -> dict[str, Any] | None:
        """The entity that DEFINES *uid* (its enclosing class/module) — ``expand_context``'s parent."""
        defines = view_types([RelType.DEFINES], view)
        if view.is_plain:
            query = f"MATCH (p)-[:{defines}]->(n:{NodeLabel.ENTITY} {{uid: $uid}}) RETURN p AS n LIMIT 1"
        else:
            query = (
                f"{_VIEW_PRELUDE} MATCH (p)-[r:{defines}]->(n:{NodeLabel.ENTITY} {{uid: $uid}}) "
                f"WHERE {_edge_ok('r')} AND {_node_ok('p')} RETURN p AS n LIMIT 1"
            )
        records = await self.execute(query, {"uid": uid, **_view_params(view)})
        return records[0].get("n") if records else None

    async def get_sibling_entities(self, uid: str, limit: int, *, view: View) -> list[dict[str, Any]]:
        """Other entities DEFINEd by *uid*'s same parent — ``expand_context``'s siblings."""
        defines = view_types([RelType.DEFINES], view)
        if view.is_plain:
            query = (
                f"MATCH (p)-[:{defines}]->(n:{NodeLabel.ENTITY} {{uid: $uid}}), (p)-[:{defines}]->(s) "
                f"WHERE s.uid <> $uid RETURN s AS n LIMIT {limit}"
            )
        else:
            query = (
                f"{_VIEW_PRELUDE} MATCH (p)-[r:{defines}]->(n:{NodeLabel.ENTITY} {{uid: $uid}}), "
                f"(p)-[rs:{defines}]->(s) WHERE s.uid <> $uid AND {_edge_ok('r')} AND {_edge_ok('rs')} "
                f"AND {_node_ok('p')} AND {_node_ok('s')} RETURN s AS n LIMIT {limit}"
            )
        records = await self.execute(query, {"uid": uid, **_view_params(view)})
        return [r["n"] for r in records]

    async def get_package_docstring(self, uid: str, *, view: View) -> str | None:
        """Docstring of the nearest enclosing Module (1-3 DEFINES hops) — ``expand_context``'s package context."""
        defines = view_types([RelType.DEFINES], view)
        if view.is_plain:
            query = (
                f"MATCH (pkg:{NodeLabel.MODULE})-[:{defines}*1..3]->(target:{NodeLabel.ENTITY} {{uid: $uid}}) "
                "RETURN pkg.docstring AS docstring LIMIT 1"
            )
        else:
            query = (
                f"{_VIEW_PRELUDE} MATCH (pkg:{NodeLabel.MODULE})"
                f"-[:{defines} *1..3 (e, x | {_edge_ok('e')} AND {_node_ok('x')})]->"
                f"(target:{NodeLabel.ENTITY} {{uid: $uid}}) WHERE {_node_ok('pkg')} "
                "RETURN pkg.docstring AS docstring LIMIT 1"
            )
        records = await self.execute(query, {"uid": uid, **_view_params(view)})
        return records[0].get("docstring") if records else None

    async def get_callers(
        self,
        uid: str,
        label: str,
        call_depth: int,
        limit: int,
        *,
        view: View,
    ) -> list[dict[str, Any]]:
        """Callables reaching *uid* via 1..call_depth CALLS hops — ``expand_context``'s callers."""
        return await self._call_neighbours(uid, label, call_depth, limit, callers=True, view=view)

    async def get_callees(
        self,
        uid: str,
        label: str,
        call_depth: int,
        limit: int,
        *,
        view: View,
    ) -> list[dict[str, Any]]:
        """Callables reached from *uid* via 1..call_depth CALLS hops — ``expand_context``'s callees."""
        return await self._call_neighbours(uid, label, call_depth, limit, callers=False, view=view)

    async def _call_neighbours(
        self, uid: str, label: str, call_depth: int, limit: int, *, callers: bool, view: View
    ) -> list[dict[str, Any]]:
        """One ``*BFS`` from *uid*, so each reachable node is expanded once instead of once per path.

        A breadth-first expansion never returns its own start, but *uid* is its own caller
        (callee) when a cycle of at most *call_depth* hops runs through it: an edge out of
        (into) *uid* landing on a node the expansion reached in fewer than *call_depth*
        hops, or on *uid* itself.
        """
        label_clause = f":{label}" if label else f":{NodeLabel.ENTITY}"
        calls = view_types([RelType.CALLS], view)
        # A map, not the node: the node carries its embedding, ~10 KB of floats per
        # row that no consumer reads, and decoding it was ~90% of this query's time.
        # `embedding: null` overrides the key inside the server, so the vector is never
        # sent. The shape matches SQLite's `_row_to_node` (properties plus `_labels`).
        tail = (
            "WITH m AS n WHERE n:Callable "
            f"WITH n {_LIMITED_QUERY_ORDER} LIMIT {limit} "
            "RETURN n {.*, embedding: null, _labels: labels(n)} AS n"
        )
        if view.is_plain:
            if callers:
                expand, close = f"<-[:{calls} *BFS ..{call_depth}]-", f"-[:{calls}]->"
            else:
                expand, close = f"-[:{calls} *BFS ..{call_depth}]->", f"<-[:{calls}]-"
            query = (
                f"MATCH (n{label_clause} {{uid: $uid}}) "
                f"OPTIONAL MATCH p=(n){expand}(m) "
                "WITH n, collect(m) AS reached, "
                f"collect(CASE WHEN size(relationships(p)) < {call_depth} THEN m END) AS near "
                f"OPTIONAL MATCH (n){close}(x) WHERE x = n OR x IN near "
                "WITH n, reached, count(x) > 0 AS cyclic "
                "UNWIND reached + CASE WHEN cyclic THEN [n] ELSE [] END AS m "
                f"{tail}"
            )
        else:
            # `m` is the bound shadow map here, so the reached nodes are `y` until the bound
            # names are no longer needed. The closing hop's far end is the anchor or a node
            # the filtered expansion already reached, so only its edge needs the predicate.
            hop = f"(e, z | {_edge_ok('e')} AND {_node_ok('z')})"
            if callers:
                expand, close = f"<-[:{calls} *BFS ..{call_depth} {hop}]-", f"-[c:{calls}]->"
            else:
                expand, close = f"-[:{calls} *BFS ..{call_depth} {hop}]->", f"<-[c:{calls}]-"
            query = (
                f"{_VIEW_PRELUDE} MATCH (n{label_clause} {{uid: $uid}}) "
                f"OPTIONAL MATCH p=(n){expand}(y) "
                "WITH n, v, collect(y) AS reached, "
                f"collect(CASE WHEN size(relationships(p)) < {call_depth} THEN y END) AS near "
                f"OPTIONAL MATCH (n){close}(x) WHERE (x = n OR x IN near) AND {_edge_ok('c')} "
                "WITH n, reached, count(x) > 0 AS cyclic "
                "UNWIND reached + CASE WHEN cyclic THEN [n] ELSE [] END AS m "
                f"{tail}"
            )
        records = await self.execute(query, {"uid": uid, **_view_params(view)})
        return [_without_embedding(r["n"]) for r in records]

    async def get_linked_docs(self, uid: str, label: str, limit: int, *, view: View) -> list[dict[str, Any]]:
        """DocFile/DocSection/Note entities documenting *uid* — ``expand_context``'s docs.

        Each item is ``{"node": ..., "link_type": ..., "stale": ..., "anchor_hash": ...}``;
        ``stale``/``anchor_hash`` are only populated for explicit ``anchors:`` links (§3.6).

        DocFile is in the doc-side filter for citations: ``resolve_citations``
        resolves ``see ADR-14`` to the whole document, so the cited node is a
        DocFile far more often than a section. No other DOCUMENTS route can
        originate from one, so admitting the label adds nothing else.
        """
        label_clause = f":{label}" if label else f":{NodeLabel.ENTITY}"
        documents = view_types([RelType.DOCUMENTS], view)
        doc_labels = f"doc:{NodeLabel.DOC_SECTION} OR doc:{NodeLabel.NOTE} OR doc:{NodeLabel.DOC_FILE}"
        prelude = "" if view.is_plain else f"{_VIEW_PRELUDE} "
        where = doc_labels if view.is_plain else f"({doc_labels}) AND {_edge_ok('r')} AND {_node_ok('doc')}"
        records = await self.execute(
            f"{prelude}MATCH (doc)-[r:{documents}]->(n{label_clause} {{uid: $uid}}) "
            f"WHERE {where} "
            "RETURN doc AS n, r.link_type AS link_type, r.stale AS stale, r.anchor_hash AS anchor_hash "
            f"LIMIT {limit}",
            {"uid": uid, **_view_params(view)},
        )
        return [
            {
                "node": r["n"],
                "link_type": r.get("link_type"),
                "stale": r.get("stale"),
                "anchor_hash": r.get("anchor_hash"),
            }
            for r in records
        ]

    # -- get_node cascade / status queries (server/mcp.py, cli.py) ------------

    async def get_node_exact_matches(self, name: str, label: str, limit: int, *, view: View) -> list[dict[str, Any]]:
        """Exact match cascade (uid + exact name) — ``get_node`` stage A.

        Only the second branch is ordered. The first matches on ``uid``, which carries a
        unique constraint, so at most one row exists and its LIMIT can never cut anything;
        ordering it would be noise that reads as though it mattered. With no label it
        matches on the ``:Entity`` marker, whose ``uid`` index an unlabelled match cannot
        use.

        Breadth across repositories is kept (R2); a filtering view drops what it hides in
        each branch, ahead of the branch's LIMIT.
        """
        label_filter = f":{label}" if label else ""
        prelude = "" if view.is_plain else f"{_VIEW_PRELUDE} "
        uid_where = "" if view.is_plain else f"WHERE {_node_ok('n')} "
        ok = "" if view.is_plain else f" AND {_node_ok('n')}"
        uid_label = label_filter or f":{NodeLabel.ENTITY}"
        return await self.execute(
            f"{prelude}MATCH (n{uid_label} {{uid: $name}}) {uid_where}RETURN n LIMIT {limit} "
            f"UNION ALL "
            f"{prelude}MATCH (n{label_filter}) WHERE n.name = $name{ok} "
            f"RETURN n {_LIMITED_QUERY_ORDER} LIMIT {limit}",
            {"name": name, **_view_params(view)},
        )

    async def get_node_partial_matches(self, name: str, label: str, limit: int, *, view: View) -> list[dict[str, Any]]:
        """Partial match cascade (suffix > prefix > contains) — ``get_node`` stage B.

        ``_match_score`` ranks the three branches against each other; the ORDER BY ranks
        *within* one, which is what the per-branch LIMIT actually cuts on.
        """
        label_filter = f":{label}" if label else ""
        prelude = "" if view.is_plain else f"{_VIEW_PRELUDE} "
        contains = "n.qualified_name CONTAINS $name OR n.name CONTAINS $name"
        if view.is_plain:
            ok = ""
        else:
            ok = f" AND {_node_ok('n')}"
            contains = f"({contains})"
        return await self.execute(
            f"{prelude}MATCH (n{label_filter}) WHERE n.qualified_name ENDS WITH $suffix{ok} "
            f"RETURN n, 3 AS _match_score {_LIMITED_QUERY_ORDER} LIMIT {limit} "
            f"UNION ALL "
            f"{prelude}MATCH (n{label_filter}) WHERE n.qualified_name STARTS WITH $prefix{ok} "
            f"RETURN n, 2 AS _match_score {_LIMITED_QUERY_ORDER} LIMIT {limit} "
            f"UNION ALL "
            f"{prelude}MATCH (n{label_filter}) WHERE {contains}{ok} "
            f"RETURN n, 1 AS _match_score {_LIMITED_QUERY_ORDER} LIMIT {limit}",
            {"name": name, "suffix": f".{name}", "prefix": f"{name}.", **_view_params(view)},
        )

    async def get_label_counts(self) -> dict[str, int]:
        """Per-label node counts across the whole graph — ``index_status``."""
        records = await self.execute(
            f"MATCH (n) RETURN {primary_label_expr('n')} AS label, count(n) AS count ORDER BY count DESC"
        )
        return {r["label"]: r["count"] for r in records}

    async def get_project_dependency_edges(self) -> list[dict[str, Any]]:
        """Project-to-project DEPENDS_ON edges — ``atlas status`` and ``list_projects``.

        The ``:Project`` label on BOTH endpoints is the filter, not decoration: since v18
        DEPENDS_ON also runs Project -> ExternalPackage with a manifest version, and
        dropping the target label would list every external package as a sibling project.
        """
        return await self.execute(
            f"MATCH (a:{NodeLabel.PROJECT})-[:{RelType.DEPENDS_ON}]->(b:{NodeLabel.PROJECT}) "
            "RETURN a.name AS from_proj, b.name AS to_proj"
        )

    # -- Dream-mode lint queries (dream.py) ------------------------------------
    #
    # Global reads: every project's notes, not a scope. A plain view sends exactly today's
    # text; any other base view sends it with the row's project and drops the hidden
    # worktrees' rows in Python (plan C10); an overlay view filters in the query, through the
    # view's predicates, behind a WITH so no predicate sits on the anchor's index seek.

    async def get_existing_uids(self, uids: list[str], *, view: View) -> set[str]:
        """Which of *uids* exist in the view — dream-mode dangling-link check.

        In an overlay view a uid of the overlay's own (``W:note:x``) also exists when the
        overlay never re-indexed that note and its base twin (``B:note:x``) is in the view,
        i.e. outside the shadow set: an unchanged file is read from the base."""
        if not uids:
            return set()
        anchor = f"UNWIND $uids AS uid MATCH (n:{NodeLabel.ENTITY} {{uid: uid}}) "
        if view.is_plain:
            records = await self.execute(f"{anchor}RETURN uid", {"uids": uids})
            return {r["uid"] for r in records}
        if not view.is_overlay:
            records = await self.execute(f"{anchor}RETURN uid, n.project_name AS project_name", {"uids": uids})
            return {r["uid"] for r in records if r["project_name"] not in view.hidden}
        base_of = {uid: _base_twin_uids(view, uid) for uid in uids}
        asked = sorted({*uids, *(b for twins in base_of.values() for b in twins)})
        records = await self.execute(
            f"{_VIEW_PRELUDE} {anchor}WITH uid, n, m, h WHERE {_node_ok('n')} RETURN uid",
            {"uids": asked, **view.params()},
        )
        found = {r["uid"] for r in records}
        return {uid for uid in uids if uid in found or not found.isdisjoint(base_of[uid])}

    async def get_orphan_notes(self, *, view: View) -> list[dict[str, Any]]:
        """Notes with no LINKS_TO edges in or out — dream-mode orphan check. In an overlay
        view a link counts when the view has both its edge (``OVL_LINKS_TO`` of this view
        included) and its other end."""
        links = view_types([RelType.LINKS_TO], view)
        columns = "n.uid AS uid, n.name AS name, n.project_name AS project_name, n.file_path AS file_path"
        if not view.is_overlay:
            rows = await self.execute(f"MATCH (n:{NodeLabel.NOTE}) WHERE NOT (n)-[:{links}]-() RETURN {columns}")
            return _drop_hidden(rows, view)
        return await self.execute(
            f"{_VIEW_PRELUDE} MATCH (n:{NodeLabel.NOTE}) WITH n, m, h, v WHERE {_node_ok('n')} "
            f"OPTIONAL MATCH (n)-[r:{links}]-(o) WHERE {_edge_ok('r')} AND {_node_ok('o')} "
            f"WITH n, count(o) AS linked WHERE linked = 0 RETURN {columns}",
            view.params(),
        )

    async def get_broken_anchor_notes(self, *, view: View) -> list[dict[str, Any]]:
        """Notes with broken/unresolved explicit ``anchors:`` — dream-mode lint check."""
        broken = (
            "n.has_broken_anchors = true "
            "OR (n.unresolved_anchors IS NOT NULL AND size(n.unresolved_anchors) > 0) "
            "RETURN n.uid AS uid, n.name AS name, n.project_name AS project_name, n.file_path AS file_path, "
            "n.unresolved_anchors AS unresolved_anchors"
        )
        if not view.is_overlay:
            return _drop_hidden(await self.execute(f"MATCH (n:{NodeLabel.NOTE}) WHERE {broken}"), view)
        condition, returns = broken.split(" RETURN ")
        return await self.execute(
            f"{_VIEW_PRELUDE} MATCH (n:{NodeLabel.NOTE}) WITH n, m, h WHERE {_node_ok('n')} "
            f"AND ({condition}) RETURN {returns}",
            view.params(),
        )

    async def get_inbox_note_paths(self, *, view: View) -> list[str]:
        """Draft/inbox-path Note file paths, sorted — dream-mode inbox digest."""
        inbox = f"MATCH (n:{NodeLabel.NOTE}) WHERE n.kind = $draft OR n.file_path CONTAINS '/inbox/' "
        params = {"draft": NoteKind.DRAFT.value}
        if view.is_plain:
            records = await self.execute(f"{inbox}RETURN n.file_path AS file_path ORDER BY file_path", params)
            return [r["file_path"] for r in records]
        if not view.is_overlay:
            records = await self.execute(
                f"{inbox}RETURN n.file_path AS file_path, n.project_name AS project_name ORDER BY file_path", params
            )
            return [r["file_path"] for r in _drop_hidden(records, view)]
        records = await self.execute(
            f"{_VIEW_PRELUDE} MATCH (n:{NodeLabel.NOTE}) WITH n, m, h WHERE {_node_ok('n')} "
            "AND (n.kind = $draft OR n.file_path CONTAINS '/inbox/') "
            "RETURN n.file_path AS file_path ORDER BY file_path",
            {**params, **view.params()},
        )
        return [r["file_path"] for r in records]

    async def get_notes_for_dedup(self, *, view: View) -> list[dict[str, Any]]:
        """Every Note in the view, with its name and its vector if it has one — dream-mode dedup scan.

        Deliberately **not** filtered to notes that have an embedding. A note without a
        vector was invisible to the old similarity scan entirely, and the embed pipeline
        drops embeds often enough that this is common rather than exotic — so the exact
        case where two notes share a title and one was never embedded, which is the
        parallel-worktree duplicate, could not be detected at all. Title blocking needs
        every note; the similarity pass skips the ones whose ``embedding`` is null.

        In an overlay view a base note whose file the overlay replaced is not returned: it
        is the overlay's own copy under the base's uid, not a second note.
        """
        columns = "n.uid AS uid, n.project_name AS project_name, n.name AS name, n.embedding AS embedding"
        if not view.is_overlay:
            return _drop_hidden(await self.execute(f"MATCH (n:{NodeLabel.NOTE}) RETURN {columns}"), view)
        return await self.execute(
            f"{_VIEW_PRELUDE} MATCH (n:{NodeLabel.NOTE}) WITH n, m, h WHERE {_node_ok('n')} RETURN {columns}",
            view.params(),
        )

    async def write_git_file_signals(self, project_name: str, label: str, items: list[dict[str, Any]]) -> int:
        """Write commit-count/author-count/days-since-last-commit onto Module/DocFile nodes.

        Matched per-label (inline on the node pattern), not via a post-MATCH
        ``WHERE n:Module OR n:DocFile`` filter: Memgraph 3.7.2's planner
        mishandles ``UNWIND ... MATCH (n {prop: unwind_var}) WHERE ...`` once
        an earlier UNWIND row fails to match anything. Matching the label
        inline avoids the bug. ``atlas mine-git-history``.
        """
        if not items:
            return 0
        await self.execute_write(
            "UNWIND $items AS item "
            f"MATCH (n:{label} {{project_name: $p, file_path: item.fp}}) "
            "SET n.git_commit_count = item.cc, n.git_author_count = item.ac, "
            "n.git_days_since_last_commit = item.days",
            {"p": project_name, "items": items},
        )
        matched_rows = await self.execute(
            "UNWIND $items AS item "
            f"MATCH (n:{label} {{project_name: $p, file_path: item.fp}}) "
            "RETURN count(n) AS matched",
            {"p": project_name, "items": items},
        )
        return matched_rows[0]["matched"] if matched_rows else 0

    async def write_co_change_edges(self, project_name: str, pairs: list[dict[str, Any]]) -> int:
        """Create/update CO_CHANGES_WITH edges between co-changed Module files.

        ``file_a < file_b`` always (the caller sorts before pairing) — a
        single directed edge per pair is enough; readers treat it as
        symmetric. ``atlas mine-git-history``.
        """
        if not pairs:
            return 0
        await self.execute_write(
            "UNWIND $pairs AS pair "
            f"MATCH (a:{NodeLabel.MODULE} {{project_name: $p, file_path: pair.a}}) "
            f"MATCH (b:{NodeLabel.MODULE} {{project_name: $p, file_path: pair.b}}) "
            f"MERGE (a)-[r:{RelType.CO_CHANGES_WITH}]->(b) SET r.count = pair.cnt",
            {"p": project_name, "pairs": pairs},
        )
        edge_rows = await self.execute(
            "UNWIND $pairs AS pair "
            f"MATCH (a:{NodeLabel.MODULE} {{project_name: $p, file_path: pair.a}})"
            f"-[r:{RelType.CO_CHANGES_WITH}]->(b:{NodeLabel.MODULE} {{project_name: $p, file_path: pair.b}}) "
            "RETURN count(r) AS created",
            {"p": project_name, "pairs": pairs},
        )
        return edge_rows[0]["created"] if edge_rows else 0

    async def close(self) -> None:
        """Close the driver and release connections."""
        await self._driver.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close on the way out, including on an exception.

        The point is that closing stops being something each caller has to remember at
        every exit path. It was forgotten on four of them at once -- all four infra
        fixtures called `pytest.skip()` between constructing a client and closing it, so
        every skipped run abandoned a live connection and the resulting ResourceWarning
        was blamed on whichever unrelated test the GC happened to interrupt.
        """
        await self.close()

    # -- Private helpers -----------------------------------------------------

    async def _batch_create_entities(self, project_name: str, entities: list[ParsedEntity]) -> None:
        """Batch-create entity nodes grouped by label."""
        sorted_entities = sorted(entities, key=attrgetter("label"))
        for label, group in groupby(sorted_entities, key=attrgetter("label")):
            entity_list = list(group)
            params = [
                {
                    "uid": e.qualified_name,
                    "project_name": project_name,
                    "name": e.name,
                    "qualified_name": (
                        e.qualified_name.split(":", 1)[1] if ":" in e.qualified_name else e.qualified_name
                    ),
                    "file_path": e.file_path,
                    "kind": e.kind,
                    "line_start": e.line_start,
                    "line_end": e.line_end,
                    "visibility": e.visibility,
                    "docstring": e.docstring,
                    "signature": e.signature,
                    "source": e.source,
                    "tags": e.tags,
                    "header_path": e.header_path,
                    "header_level": e.header_level,
                    "content_hash": e.content_hash,
                    "rationale": e.rationale,
                    # Empty -> null so the property is absent rather than an empty
                    # list on every node in the graph.
                    "citations": e.citations or None,
                    "extra_properties": e.extra_properties,
                }
                for e in entity_list
            ]
            query = (
                f"UNWIND $entities AS e "
                f"MERGE (n:{label.value}:{NodeLabel.ENTITY} {{uid: e.uid}}) "
                f"ON CREATE SET "
                f"n.project_name = e.project_name, n.name = e.name, "
                f"n.qualified_name = e.qualified_name, n.file_path = e.file_path, "
                f"n.kind = e.kind, n.line_start = e.line_start, n.line_end = e.line_end, "
                f"n.visibility = e.visibility, n.docstring = e.docstring, "
                f"n.signature = e.signature, n.source = e.source, n.tags = e.tags, "
                f"n.header_path = e.header_path, n.header_level = e.header_level, "
                f"n.rationale = e.rationale, n.citations = e.citations, "
                f"n.content_hash = e.content_hash "
                f"ON MATCH SET "
                f"n.project_name = e.project_name, n.name = e.name, "
                f"n.qualified_name = e.qualified_name, n.file_path = e.file_path, "
                f"n.kind = e.kind, n.line_start = e.line_start, n.line_end = e.line_end, "
                f"n.visibility = e.visibility, n.docstring = e.docstring, "
                f"n.signature = e.signature, n.source = e.source, n.tags = e.tags, "
                f"n.header_path = e.header_path, n.header_level = e.header_level, "
                f"n.rationale = e.rationale, n.citations = e.citations, "
                f"n.content_hash = e.content_hash "
                f"SET n += e.extra_properties"
            )
            await self.execute_write(query, {"entities": params})

    async def _batch_update_entities(self, entities: list[ParsedEntity]) -> None:
        """Batch-update modified entity nodes by uid, grouped by label."""
        sorted_entities = sorted(entities, key=attrgetter("label"))
        for label, group in groupby(sorted_entities, key=attrgetter("label")):
            params = [
                {
                    "uid": e.qualified_name,
                    "name": e.name,
                    "kind": e.kind,
                    "line_start": e.line_start,
                    "line_end": e.line_end,
                    "visibility": e.visibility,
                    "docstring": e.docstring,
                    "signature": e.signature,
                    "source": e.source,
                    "tags": e.tags,
                    "header_path": e.header_path,
                    "header_level": e.header_level,
                    "content_hash": e.content_hash,
                    "rationale": e.rationale,
                    "citations": e.citations or None,
                    "extra_properties": e.extra_properties,
                }
                for e in group
            ]
            await self.execute_write(
                f"UNWIND $entities AS e "
                f"MATCH (n:{label.value} {{uid: e.uid}}) "
                "SET n.name = e.name, n.kind = e.kind, "
                "n.line_start = e.line_start, n.line_end = e.line_end, "
                "n.visibility = e.visibility, n.docstring = e.docstring, "
                "n.signature = e.signature, n.source = e.source, n.tags = e.tags, "
                "n.header_path = e.header_path, n.header_level = e.header_level, "
                "n.rationale = e.rationale, n.citations = e.citations, "
                "n.content_hash = e.content_hash, "
                "n += e.extra_properties",
                {"entities": params},
            )

    async def _batch_update_positions(self, entities: list[ParsedEntity]) -> None:
        """Update only line_start/line_end for entities whose content didn't change."""
        sorted_entities = sorted(entities, key=attrgetter("label"))
        for label, group in groupby(sorted_entities, key=attrgetter("label")):
            params = [{"uid": e.qualified_name, "ls": e.line_start, "le": e.line_end} for e in group]
            await self.execute_write(
                f"UNWIND $entities AS e MATCH (n:{label.value} {{uid: e.uid}}) "
                "SET n.line_start = e.ls, n.line_end = e.le",
                {"entities": params},
            )

    async def _batch_delete_entities(self, uids_by_label: dict[str, list[str]]) -> None:
        """Delete entity nodes by uid, grouped by label for index-backed matching.

        A node that still has inbound edges from a DIFFERENT file is preserved
        (only its own outgoing edges are stripped) instead of being fully
        DETACH DELETEd — those cross-file edges (e.g. CALLS/INHERITS/DOCUMENTS)
        come from files that aren't being re-parsed right now, so nothing could
        recreate them if the entity reappears later (e.g. a brief comment-out
        edit). Nodes with no such foreign inbound edges are fully removed,
        matching prior behavior.

        Cross-file DEFINES edges are excluded from this check: they are
        (re-)created by resolve_member_defines keyed off the MEMBER's own
        file (Go receiver methods, C++ out-of-line methods — see S5), so they
        are always re-resolved whenever the member's file is reprocessed,
        including on reappearance. Treating them as "foreign" here would make
        a genuinely deleted cross-file member an undeletable zombie.

        Anchor- and citation-type DOCUMENTS edges are also excluded: unlike
        CALLS/INHERITS/heuristic-DOCUMENTS edges (which preserve the zombie
        because nothing could recreate them), an explicit anchors: reference is
        meant to go stale/broken and be surfaced to the user (§3.6), not keep
        an otherwise-dead entity alive forever. Deletion proceeds normally, and
        the affected Note's ``has_broken_anchors`` is set in the same
        statement as the DETACH DELETE below. Citations are excluded for the
        same reason plus a stronger one: they *are* recreatable — the citing
        file's next parse re-runs ``resolve_citations`` — so an inbound
        citation from some ADR must not keep a genuinely deleted function
        alive as a zombie.

        Overlay edges (``OVL_*``, ADR-0057) keep nothing alive, in either
        direction: a base function a worktree still calls is deleted, not left
        as a zombie in main's view, and a worktree twin reached only by a
        retarget goes too (plan D7). A preserved node loses only the outgoing
        edges its own project owns -- every plain one, and an ``OVL_`` one only
        when its ``view`` is that project -- so a base deletion never strips a
        worktree's retarget out of a base caller (plan D6).
        """
        # Pass 1: read which uids have a foreign inbound edge, across all
        # labels, before any writes — so an earlier label's delete in this
        # same call can't affect a later label's read. Referrers that are
        # themselves being deleted in this same call don't count: whether they
        # end up DETACH DELETEd or edge-stripped, their edge to `n` is gone by
        # the time this call completes either way — so if that's `n`'s only
        # foreign referrer, `n` must be fully removed too, not preserved as an
        # edge-stripped zombie node still visible to direct uid/search lookups.
        all_uids = [uid for uids in uids_by_label.values() for uid in uids]
        preserve_by_label: dict[str, list[str]] = {}
        remove_by_label: dict[str, list[str]] = {}
        for label, uids in uids_by_label.items():
            if not uids:
                continue
            if label:
                _assert_valid_label(label)
            match_n = f"MATCH (n:{label} {{uid: uid}})" if label else f"MATCH (n:{NodeLabel.ENTITY} {{uid: uid}})"
            referenced = await self.execute(
                f"UNWIND $uids AS uid {match_n} "
                "MATCH (other)-[r]->(n) WHERE (other.file_path IS NULL OR other.file_path <> n.file_path) "
                f"AND NOT type(r) = '{RelType.DEFINES}' "
                f"AND NOT (type(r) = '{RelType.DOCUMENTS}' AND r.link_type IN ['anchor', 'citation']) "
                "AND NOT type(r) STARTS WITH 'OVL_' "
                "AND NOT other.uid IN $all_uids "
                "RETURN DISTINCT uid",
                {"uids": uids, "all_uids": all_uids},
            )
            referenced_uids = {r["uid"] for r in referenced}
            preserve_by_label[label] = [u for u in uids if u in referenced_uids]
            remove_by_label[label] = [u for u in uids if u not in referenced_uids]

        # Pass 2: apply deletes/strips.
        for label, uids in remove_by_label.items():
            if not uids:
                continue
            match_n = f"MATCH (n:{label} {{uid: uid}})" if label else f"MATCH (n:{NodeLabel.ENTITY} {{uid: uid}})"
            # Deletion marking is folded into the same statement as the DETACH
            # DELETE: a node about to be removed may be an explicit anchor
            # target, so any Note anchoring into it gets has_broken_anchors
            # set before the node (and its inbound DOCUMENTS edge) disappears.
            await self.execute_write(
                f"UNWIND $uids AS uid {match_n} "
                f"OPTIONAL MATCH (note:{NodeLabel.NOTE})-[:{RelType.DOCUMENTS} {{link_type: 'anchor'}}]->(n) "
                "FOREACH (_ IN CASE WHEN note IS NOT NULL THEN [1] ELSE [] END | SET note.has_broken_anchors = true) "
                "WITH DISTINCT n "
                "DETACH DELETE n",
                {"uids": uids},
            )
        for label, uids in preserve_by_label.items():
            if not uids:
                continue
            match_n = f"MATCH (n:{label} {{uid: uid}})" if label else f"MATCH (n:{NodeLabel.ENTITY} {{uid: uid}})"
            await self.execute_write(
                f"UNWIND $uids AS uid {match_n} OPTIONAL MATCH (n)-[out]->() "
                "WHERE NOT type(out) STARTS WITH 'OVL_' OR out.view = n.project_name DELETE out",
                {"uids": uids},
            )

    async def _recreate_batch_relationships(
        self,
        project_name: str,
        file_rels: dict[str, list[ParsedRelationship]],
        new_file_paths: set[str],
    ) -> None:
        """Delete then recreate relationships for multiple files in batched queries.

        *new_file_paths* are files with no prior data — their old rels are skipped
        in the delete phase.  All rels across files are pooled for creation.
        """
        # --- Delete phase: single label-free query for all file entities ---
        # Cross-file DEFINES edges are preserved: they are created by
        # resolve_member_defines from the MEMBER file's parse, so this file's
        # recreation would never restore them. Citation DOCUMENTS edges are
        # preserved for the same reason: they leave the cited document's node
        # but are created by resolve_citations from the CITING file's parse —
        # which is also what deletes them, in its own file_paths-scoped revoke
        # pass, since they are inbound to the citing file and this query only
        # ever sweeps outbound edges.
        # Overlay edges (ADR-0057) are rewritten only by the project whose view they are:
        # a base re-parse never deletes a worktree's edge out of a base node (plan D6), and
        # a worktree's own rewrite keeps its OVL_ twins of both carve-outs (C22).
        delete_fps = [fp for fp in file_rels if fp not in new_file_paths]
        if delete_fps:
            await self.execute_write(
                f"MATCH (n {{project_name: $p}})-[r]->(m) "
                f"WHERE n.file_path IN $fps AND NOT n:{NodeLabel.PACKAGE} AND NOT n:{NodeLabel.PROJECT} "
                "AND (NOT type(r) STARTS WITH 'OVL_' OR r.view = $p) "
                f"AND NOT (type(r) IN ['{RelType.DEFINES}', 'OVL_{RelType.DEFINES}'] "
                "AND coalesce(m.file_path, n.file_path) <> n.file_path) "
                f"AND NOT (type(r) IN ['{RelType.DOCUMENTS}', 'OVL_{RelType.DOCUMENTS}'] AND r.link_type = 'citation') "
                f"DELETE r",
                {"p": project_name, "fps": delete_fps},
            )

        # --- Create phase: pool all rels across files ---
        all_rels: list[ParsedRelationship] = []
        for rels in file_rels.values():
            all_rels.extend(rels)

        await self._create_relationships(project_name, all_rels)

    async def _recreate_file_relationships(
        self,
        project_name: str,
        file_path: str,
        relationships: list[ParsedRelationship],
        *,
        skip_delete: bool = False,
    ) -> None:
        """Delete all relationships originating from this file's entities, then recreate them.

        Cross-file DEFINES edges (resolve_member_defines output, owned by the
        member file's parse) and citation DOCUMENTS edges (resolve_citations
        output, owned by the citing file's parse) are preserved — recreation
        would never restore them. Citations are revoked instead by
        ``resolve_citations``'s own ``file_paths``-scoped pass, which is the
        only phase that can see them: they run INTO the citing file's entities,
        and this query only deletes edges running out of them.

        An ``OVL_`` edge is deleted only by the project whose view it is, with the
        same two carve-outs for its ``OVL_DEFINES``/``OVL_DOCUMENTS`` forms (ADR-0057,
        plan D6/C22), exactly as ``_recreate_batch_relationships``.
        """
        if not skip_delete:
            await self.execute_write(
                f"MATCH (n {{project_name: $p, file_path: $f}})-[r]->(m) "
                f"WHERE NOT n:{NodeLabel.PACKAGE} AND NOT n:{NodeLabel.PROJECT} "
                "AND (NOT type(r) STARTS WITH 'OVL_' OR r.view = $p) "
                f"AND NOT (type(r) IN ['{RelType.DEFINES}', 'OVL_{RelType.DEFINES}'] "
                "AND coalesce(m.file_path, $f) <> $f) "
                f"AND NOT (type(r) IN ['{RelType.DOCUMENTS}', 'OVL_{RelType.DOCUMENTS}'] AND r.link_type = 'citation') "
                "DELETE r",
                {"p": project_name, "f": file_path},
            )
        await self._create_relationships(project_name, relationships)

    async def _create_relationships(
        self,
        project_name: str,
        relationships: list[ParsedRelationship],
    ) -> None:
        """Create relationships from a flat list of ParsedRelationship.

        Shared by both single-file and batched upsert paths.
        IMPORTS, CALLS, and USES_TYPE are excluded — they're resolved post-batch.
        DEFINES rels carrying a ``parent_type_name`` property are also excluded —
        resolved post-batch via ``resolve_member_defines``.
        IMPLEMENTS arrives in two shapes: detector-emitted target uids (always
        contain ``:``) follow the uid path; parser-emitted bare type names
        (TS/Java/C#/PHP/Rust) resolve by name like INHERITS.
        """
        # IMPLEMENTS arrives in two shapes: detector-emitted target uids
        # (always contain ':') and parser-emitted bare type names
        # (TS/Java/C#/PHP/Rust) — bare names resolve like INHERITS.
        uid_rels: list[ParsedRelationship] = []
        other_rels: list[ParsedRelationship] = []
        for r in relationships:
            if r.rel_type == RelType.IMPLEMENTS:
                (uid_rels if ":" in r.to_name else other_rels).append(r)
            elif r.rel_type in _UID_ROUTED_REL_TYPES:
                if "parent_type_name" not in r.properties:
                    uid_rels.append(r)
            else:
                other_rels.append(r)

        overlay = await self._overlay_candidates(project_name)
        if overlay is not None:
            uid_rels = await self._link_overlay_targets(project_name, overlay, uid_rels)

        # uid-based rels: one UNWIND per rel_type
        for rel_type, group in groupby(sorted(uid_rels, key=attrgetter("rel_type")), key=attrgetter("rel_type")):
            rel_params = [
                {"from_uid": r.from_qualified_name, "to_uid": r.to_name, "props": r.properties or {}} for r in group
            ]
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}), (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
                f"MERGE (a)-[e:{rel_type}]->(b) SET e += r.props",
                {"rels": rel_params},
            )

        # Name-matched rels. INHERITS and DOCUMENTS are deliberately absent — see
        # _POST_BATCH_REL_TYPES.
        implements_rels = [r for r in other_rels if r.rel_type == RelType.IMPLEMENTS]

        for name_rel_type, name_rels in ((RelType.IMPLEMENTS, implements_rels),):
            if not name_rels:
                continue
            params = [
                {"from_uid": r.from_qualified_name, "project": project_name, "to_name": r.to_name} for r in name_rels
            ]
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}), "
                f"(b:{NodeLabel.TYPE_DEF} {{project_name: r.project, name: r.to_name}}) "
                f"CREATE (a)-[:{name_rel_type}]->(b)",
                {"rels": params},
            )
            if overlay is not None:
                await self._implement_overlay_bases(project_name, overlay, params)

    async def _link_overlay_targets(
        self,
        project_name: str,
        overlay: tuple[OverlayContext, Mapping[str, bool]],
        uid_rels: list[ParsedRelationship],
    ) -> list[ParsedRelationship]:
        """Write an overlay's uid-routed rels whose target only its base holds; return the rest.

        A parser addresses a target in its own project (``W:<qn>``): a wikilink, a note's
        SUPERSEDES/CONTRADICTS/DERIVED_FROM, a detector's TESTS or OVERRIDES. That node exists
        only when the overlay changed the file holding it. When it does not, and the base's
        ``B:<qn>`` exists outside the shadow set, the rel is the base's to receive: it is
        written ``OVL_<T> {view}`` -- never a plain edge, which would put an overlay edge into
        the base's own view -- and a target in a shadowed (changed or deleted) file has nothing
        to link to. One read answers both existence questions (ADR-0057, plan PR8a, C27).

        A detector instead names a real uid it looked up through the base (plan PR8b):
        ``find_entity_uids`` / ``find_overridden_method`` fall back to the base, so a TESTS or
        OVERRIDES target, or an INJECTED_INTO *source*, can be a base node. Every endpoint not
        addressed in the overlay's own project is read with the rest, and one whose
        ``project_name`` is the base's makes the rel ``OVL_<T> {view}`` -- or drops it, when
        its file is in the shadow set.
        """
        ctx, shadow = overlay
        prefix = f"{project_name}:"
        in_base = {
            r.to_name: f"{ctx.base}:{r.to_name.removeprefix(prefix)}" for r in uid_rels if r.to_name.startswith(prefix)
        }
        foreign = {u for r in uid_rels for u in (r.from_qualified_name, r.to_name) if not u.startswith(prefix)}
        if not in_base and not foreign:
            return uid_rels
        rows = await self.execute(
            f"UNWIND $uids AS u MATCH (n:{NodeLabel.ENTITY} {{uid: u}}) "
            "RETURN n.uid AS uid, n.file_path AS fp, n.project_name AS project",
            {"uids": sorted({*in_base, *in_base.values(), *foreign})},
        )
        found = {r["uid"]: r["fp"] for r in rows}
        base_nodes = {r["uid"] for r in rows if r["uid"] in foreign and r["project"] == ctx.base}
        base_uids = {
            base_uid
            for own_uid, base_uid in in_base.items()
            if own_uid not in found and base_uid in found and found[base_uid] not in shadow
        }

        into_base: list[dict[str, Any]] = []
        rest: list[ParsedRelationship] = []
        for r in uid_rels:
            to_uid = in_base[r.to_name] if in_base.get(r.to_name) in base_uids else r.to_name
            ends = [u for u in (r.from_qualified_name, r.to_name) if u in base_nodes]
            if any(found[u] in shadow for u in ends):
                continue  # a base node the overlay changed or deleted: nothing to link
            if to_uid != r.to_name or ends:
                into_base.append(
                    {"t": r.rel_type, "from_uid": r.from_qualified_name, "to_uid": to_uid, "props": r.properties or {}}
                )
            else:
                rest.append(r)
        for rel_type, group in groupby(sorted(into_base, key=itemgetter("t")), key=itemgetter("t")):
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}), (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
                f"MERGE (a)-[e:{overlay_type(rel_type)} {{view: $v}}]->(b) SET e += r.props",
                {
                    "rels": [{k: e[k] for k in ("from_uid", "to_uid", "props")} for e in group],
                    "v": project_name,
                },
            )
        return rest

    async def _implement_overlay_bases(
        self,
        project_name: str,
        overlay: tuple[OverlayContext, Mapping[str, bool]],
        params: list[dict[str, Any]],
    ) -> None:
        """The IMPLEMENTS name route's base half: a named interface found among the base's
        unshadowed TypeDefs is linked by ``OVL_IMPLEMENTS {view}`` (plan PR8a), beside the
        plain edges the overlay's own TypeDefs of that name already took."""
        ctx, shadow = overlay
        rows = await self.execute(
            f"UNWIND $names AS nm MATCH (b:{NodeLabel.TYPE_DEF} {{project_name: $b, name: nm}}) "
            "RETURN nm AS name, b.uid AS uid, b.file_path AS fp",
            {"names": sorted({p["to_name"] for p in params}), "b": ctx.base},
        )
        targets: dict[str, list[str]] = {}
        for r in rows:
            if r["fp"] not in shadow:
                targets.setdefault(r["name"], []).append(r["uid"])
        edges = [{"from_uid": p["from_uid"], "to_uid": uid} for p in params for uid in targets.get(p["to_name"], ())]
        if edges:
            await self.execute_write(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.TYPE_DEF} {{uid: r.from_uid}}), (b:{NodeLabel.TYPE_DEF} {{uid: r.to_uid}}) "
                f"MERGE (a)-[:{overlay_type(RelType.IMPLEMENTS)} {{view: $v}}]->(b)",
                {"rels": edges, "v": project_name},
            )

    async def resolve_doc_links(self, project_name: str, doc_rels: list[ParsedRelationship]) -> None:
        """Create DOCUMENTS edges via batched name/path matching.

        Runs in the deferred resolution flush, not per file — see
        ``_POST_BATCH_REL_TYPES``. Pooling matters most for the file-path
        branch, whose match cannot use an index at all (below).

        Two batched queries: one for symbol-based links (exact name match),
        one for file-path-based links (suffix match on file_path). The
        from-side may be a DocSection (heading-level docs) or a Note
        (frontmatter-triggered vault/memory files) — both emit heuristic
        DOCUMENTS refs the same way. The to-side excludes Note/DocSection
        (heuristic mentions should only land on genuine code/doc-file
        entities, not other notes or subsections) and never multi-links —
        an ambiguous match (more than one candidate) is left unresolved
        rather than fanning out one edge per candidate.
        """
        symbol_params = []
        file_params = []
        for rel in doc_rels:
            props = rel.properties
            entry = {
                "from_uid": rel.from_qualified_name,
                "to_name": rel.to_name,
                "link_type": props.get("link_type", ""),
                "confidence": props.get("confidence", 0.0),
            }
            if props.get("is_file_ref"):
                file_params.append(entry)
            else:
                symbol_params.append(entry)

        created = 0
        if (overlay := await self._overlay_candidates(project_name)) is not None:
            created = await self._resolve_overlay_doc_links(project_name, overlay, symbol_params, file_params)
            symbol_params, file_params = [], []
        if symbol_params:
            records = await self.execute(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}) "
                f"WHERE a:{NodeLabel.DOC_SECTION} OR a:{NodeLabel.NOTE} "
                # :Entity gives this the marker's (project_name, name) composite --
                # the one index v14 kept. Unlabelled it was a whole-graph ScanAll per
                # batch. One query still, so the never-multi-link `size(candidates) = 1`
                # rule below still collects across every label and refuses ambiguity
                # exactly as before; a per-label split would collect per label and turn
                # a correctly-refused ambiguous link into two confident wrong ones.
                f"MATCH (b:{NodeLabel.ENTITY} {{project_name: $project, name: r.to_name}}) "
                f"WHERE NOT b:{NodeLabel.NOTE} AND NOT b:{NodeLabel.DOC_SECTION} "
                f"WITH r, a, collect(b) AS candidates WHERE size(candidates) = 1 "
                f"WITH r, a, candidates[0] AS b "
                # MERGE, not CREATE. This was the only post-batch resolver that relied on
                # TX2's per-file delete for idempotence, and ATL-151 made that delete
                # conditional: on a no-op `--full` the file skips its rewrite, the doc
                # rels are still buffered (the ADR-0026 replay buffer is deliberately
                # kept), and every heuristic DOCUMENTS edge was created a second time.
                # Measured on this repo before the fix: 213 -> 432 over three re-checks,
                # unbounded. The SQLite port already used INSERT OR IGNORE, so this also
                # ends a silent divergence between the two backends.
                f"MERGE (a)-[e:{RelType.DOCUMENTS} {{link_type: r.link_type, confidence: r.confidence}}]->(b) "
                f"RETURN count(e) AS cnt",
                {"rels": symbol_params, "project": project_name},
            )
            created += records[0]["cnt"] if records else 0

        if file_params:
            created += await self._create_file_ref_links(project_name, file_params)

        attempted = len(doc_rels)
        if created < attempted:
            logger.debug(
                "DOCUMENTS links: {}/{} resolved for project {}",
                created,
                attempted,
                project_name,
            )

    async def _create_file_ref_links(self, project_name: str, file_params: list[dict[str, Any]]) -> int:
        """Resolve file-path DOCUMENTS refs against ONE grouped scan of the project.

        ``ENDS WITH`` cannot use an index, and the original inline form matched an
        unlabelled ``(b {project_name: ...})``, which cannot use one either — so it
        scanned every node in the graph, not just the project's. Measured at ~57ms
        against 78k nodes, once per doc file written; trading-bot has 2,651 of them.
        The scan itself is unavoidable while the predicate is a suffix test. Doing it
        once per flush rather than once per file is the whole optimisation.

        One row per distinct ``file_path`` (thousands) instead of one per node (tens
        of thousands). The ambiguity rule counts NODES, not paths, so each path
        carries its node count and the counts are summed across every path a ref
        matches — two entities in one file and one entity in each of two files are
        both ambiguous, and both stay unresolved, exactly as ``size(candidates) = 1``
        decided before.

        Suffix matching moves to Python, where ``str.endswith`` reproduces Cypher's
        ``ENDS WITH`` exactly — including matches that do not land on a path
        separator (``a/xbar.py`` ENDS WITH ``bar.py``), which the graph-side form
        also accepted. Narrowing that to segment-aligned matches would be a
        behaviour change, not a translation, so it is deliberately not done here.
        """
        rows = await self.execute(
            f"MATCH (b:{NodeLabel.ENTITY} {{project_name: $project}}) "
            f"WHERE b.file_path IS NOT NULL "
            f"AND NOT b:{NodeLabel.NOTE} AND NOT b:{NodeLabel.DOC_SECTION} "
            f"RETURN b.file_path AS fp, count(b) AS n, collect(b.uid)[0] AS uid",
            {"project": project_name},
        )
        if not rows:
            return 0
        paths = [(r["fp"], r["n"], r["uid"]) for r in rows]

        pairs: list[dict[str, Any]] = []
        for entry in file_params:
            to_name = entry["to_name"]
            matched = [(n, uid) for fp, n, uid in paths if fp.endswith(to_name)]
            if sum(n for n, _ in matched) != 1:
                continue
            pairs.append(
                {
                    "from_uid": entry["from_uid"],
                    "to_uid": matched[0][1],
                    "link_type": entry["link_type"],
                    "confidence": entry["confidence"],
                }
            )
        if not pairs:
            return 0

        # Both endpoints are now uid seeks, so the write no longer scans at all.
        records = await self.execute(
            f"UNWIND $rels AS r "
            f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}) "
            f"WHERE a:{NodeLabel.DOC_SECTION} OR a:{NodeLabel.NOTE} "
            f"MATCH (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
            # MERGE for the same reason as the symbol branch above.
            f"MERGE (a)-[e:{RelType.DOCUMENTS} {{link_type: r.link_type, confidence: r.confidence}}]->(b) "
            f"RETURN count(e) AS cnt",
            {"rels": pairs},
        )
        return records[0]["cnt"] if records else 0

    async def _resolve_overlay_doc_links(
        self,
        project_name: str,
        overlay: tuple[OverlayContext, Mapping[str, bool]],
        symbol_params: list[dict[str, Any]],
        file_params: list[dict[str, Any]],
    ) -> int:
        """``resolve_doc_links`` for an overlay (ADR-0057, plan PR8b).

        The candidates are the overlay's own and its base's outside the shadow set -- exactly
        the entities a full copy of the checkout would hold -- and the never-multi-link rule
        counts that union, so a name the overlay and an unchanged base file both define stays
        unresolved just as it would in a full copy. A link to a base candidate is
        ``OVL_DOCUMENTS {link_type, confidence, view}``.
        """
        ctx, shadow = overlay
        base_uids: set[str] = set()
        pairs: list[dict[str, Any]] = []

        async def union(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            """*query*'s rows for the overlay, then for its base outside the shadow set."""
            rows = await self.execute(query, {**params, "p": project_name})
            in_base = [r for r in await self.execute(query, {**params, "p": ctx.base}) if r["fp"] not in shadow]
            base_uids.update(r["uid"] for r in in_base)
            return [*rows, *in_base]

        if symbol_params:
            by_name: dict[str, list[str]] = {}
            for r in await union(
                f"UNWIND $names AS nm MATCH (b:{NodeLabel.ENTITY} {{project_name: $p, name: nm}}) "
                f"WHERE NOT b:{NodeLabel.NOTE} AND NOT b:{NodeLabel.DOC_SECTION} "
                "RETURN nm AS name, b.uid AS uid, b.file_path AS fp",
                {"names": sorted({e["to_name"] for e in symbol_params})},
            ):
                by_name.setdefault(r["name"], []).append(r["uid"])
            for entry in symbol_params:
                candidates = by_name.get(entry["to_name"], [])
                if len(candidates) == 1:
                    pairs.append({**entry, "to_uid": candidates[0]})

        if file_params:
            paths = await union(
                f"MATCH (b:{NodeLabel.ENTITY} {{project_name: $p}}) "
                f"WHERE b.file_path IS NOT NULL "
                f"AND NOT b:{NodeLabel.NOTE} AND NOT b:{NodeLabel.DOC_SECTION} "
                f"RETURN b.file_path AS fp, count(b) AS n, collect(b.uid)[0] AS uid",
                {},
            )
            for entry in file_params:
                matched = [(r["n"], r["uid"]) for r in paths if r["fp"].endswith(entry["to_name"])]
                if sum(n for n, _ in matched) == 1:
                    pairs.append({**entry, "to_uid": matched[0][1]})

        created = 0
        for into_base in (False, True):
            group = [
                {k: p[k] for k in ("from_uid", "to_uid", "link_type", "confidence")}
                for p in pairs
                if (p["to_uid"] in base_uids) is into_base
            ]
            if not group:
                continue
            rel = overlay_type(RelType.DOCUMENTS) if into_base else RelType.DOCUMENTS
            view = ", view: $v" if into_base else ""
            # The label test sits behind a WITH: Memgraph 3.15 plans `UNWIND .. MATCH (a {uid:
            # r.x}) WHERE a:A OR a:B` so that it returns one row per distinct `a`, dropping
            # every further row of a section that links two targets (measured: 1 of 2).
            records = await self.execute(
                f"UNWIND $rels AS r "
                f"MATCH (a:{NodeLabel.ENTITY} {{uid: r.from_uid}}) "
                f"WITH r, a WHERE a:{NodeLabel.DOC_SECTION} OR a:{NodeLabel.NOTE} "
                f"MATCH (b:{NodeLabel.ENTITY} {{uid: r.to_uid}}) "
                f"MERGE (a)-[e:{rel} {{link_type: r.link_type, confidence: r.confidence{view}}}]->(b) "
                f"RETURN count(e) AS cnt",
                {"rels": group, "v": project_name},
            )
            created += records[0]["cnt"] if records else 0
        return created

    async def _apply_full_schema(self) -> None:
        """Apply all constraints, indices, vector indices, and text indices.

        On a fresh database (no SchemaVersion node), vector/text indices from
        a previous session may still exist with stale internal state.  Drop
        them first so they are cleanly recreated at the current dimension.
        """
        # Drop stale search indices left over from a wiped database
        await self._drop_all_vector_indices()
        for stmt in generate_drop_text_index_ddl():
            await self._exec_ddl(stmt)

        for stmt in generate_unique_constraint_ddl():
            await self._exec_ddl(stmt)
        for stmt in generate_existence_constraint_ddl():
            await self._exec_ddl(stmt)
        for stmt in generate_index_ddl():
            await self._exec_ddl(stmt)
        for stmt in generate_composite_index_ddl():
            await self._exec_ddl(stmt)
        if self._embeddings_enabled:
            await self._create_vector_indices()
        for stmt in generate_text_index_ddl():
            await self._exec_ddl(stmt)

    async def _migrate_v8_drop_unverified_calls(self) -> None:
        """v8: ``project_unique`` no longer resolves an attribute call on a receiver
        whose type is unknown.

        Those edges are the one class this migration must remove rather than leave to be
        overwritten. They were written as ``confidence: "resolved"`` with full weight, so
        nothing downstream distrusts them — ``ambiguous_only`` cannot flag them and the
        outline's annotation renders nothing, every property being at its neutral value.
        Re-parsing alone would not clear a stale one whose call site has since gone.

        Only ``project_unique`` edges are dropped. The other four strategies are
        lexically grounded (an import, a class sibling, the same file, a constructor) and
        are unaffected by the change, so purging them would cost a rebuild for nothing.
        """
        await self.execute_write(f"MATCH ()-[r:{RelType.CALLS}]->() WHERE r.strategy = 'project_unique' DELETE r")
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info(
            "Schema v8: dropped project_unique CALLS edges and cleared the git_hash — "
            "run 'atlas index' to re-resolve them against the call's receiver"
        )

    async def _migrate_v9_clear_for_abstract_bases(self) -> None:
        """v9: TypeDefs gained ``is_abstract``, and CALLS resolution now uses it.

        Only the parser can produce the flag and nothing in the graph can be used to
        derive it, so every file has to go through the parser again — the same reasoning
        as v7, and without the git_hash clear below no run would even enumerate them.

        Ambiguous CALLS edges are dropped because their candidate sets were computed
        without the flag: a set that included a Protocol stub was resolved across it, and
        re-parsing alone would leave the stale edge alongside the corrected one. Resolved
        edges from the lexically-grounded strategies are unaffected and are left in place
        rather than rebuilt for nothing.
        """
        await self.execute_write(f"MATCH ()-[r:{RelType.CALLS}]->() WHERE r.confidence = 'ambiguous' DELETE r")
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info(
            "Schema v9: cleared ambiguous CALLS edges and the git_hash — run 'atlas index' "
            "to re-resolve them against Protocol/ABC declarations"
        )

    async def _migrate_v10_stub_flag_moved_to_methods(self) -> None:
        """v10: "is this a stub" is now asked of the method, not of its class.

        v9 flagged the CLASS via its bases, which conflated Protocol (all stubs) with ABC
        (one abstractmethod among many real methods). That deleted true callees from
        candidate sets and left same-named siblings to be promoted to resolved edges.
        Every resolved CALLS edge decided under that rule has to be re-derived, and the
        stale class-level flag has to go so nothing reads it again.
        """
        await self.execute_write(f"MATCH (t:{NodeLabel.TYPE_DEF}) WHERE t.is_abstract IS NOT NULL REMOVE t.is_abstract")
        await self.execute_write(f"MATCH ()-[r:{RelType.CALLS}]->() DELETE r")
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info("Schema v10: cleared CALLS edges and the class-level is_abstract flag — run 'atlas index'")

    async def _reconcile_search_indices(self) -> None:
        """Recreate vector/text indices that have gone missing at the current version.

        The version check answers "is the schema shape current?", not "do the indices
        still exist?" — and those come apart. An index can vanish while the version
        node still reads current: a restore from a snapshot predating it, a manual
        drop, a CREATE that failed after the version was written. Every subsequent
        startup then takes the no-op branch, so nothing ever puts it back.

        The failure is silent, which is what makes it worth a startup check. Node
        embeddings keep being written, ``health_check`` keeps reporting the embedding
        provider healthy, and ``hybrid_search`` keeps returning results — just BM25
        ones, with the vector channel contributing nothing. Observed in the field:
        a graph with 5481 embedded Callables and zero vector indices.

        A vector index of another size than the graph records counts as missing: it refuses
        every vector the graph should hold. The others are left alone.
        """
        try:
            rows = await self.execute("SHOW INDEX INFO")
        except Exception as exc:  # pragma: no cover - catalogue unavailable
            logger.debug("Could not read index catalogue to reconcile: {}", exc)
            return

        # Memgraph 3.12 reports vector-index labels as ":Callable"; 3.7 reported "Callable",
        # and label+property/label_text rows still do. Without the strip this set never
        # intersects the expected one, so every ensure_schema believes all six vector
        # indices are missing. The re-CREATE is harmless — a duplicate CREATE VECTOR INDEX
        # is a verified no-op that preserves the populated index — but it warns on every
        # startup and permanently blinds the detector to an index that is genuinely gone,
        # which is the exact failure this reconciliation was added to catch.
        # removeprefix, not lstrip: lstrip(":") would also eat the ":" in a ":A|:B" filter.
        present_vector = {
            str(r.get("label")).removeprefix(":") for r in rows if "vector" in str(r.get("index type", "")).lower()
        }
        present_text = {
            str(r["index type"]).split("name: ")[-1].rstrip(")")
            for r in rows
            if str(r.get("index type", "")).startswith("label_text")
        }

        expected_vector = {lbl.value for lbl in _EMBEDDABLE_LABELS} if self._embeddings_enabled else set()
        if expected_vector:
            recorded = await self._recorded_dimension()
            sizes = {r["index_name"]: r["dimension"] for r in await self.get_vector_index_info()}
            present_vector -= {
                spec.label.value
                for spec in build_vector_index_specs(recorded)
                if sizes.get(spec.name, recorded) != recorded
            }
        expected_text = {f"text_{lbl.value.lower()}" for lbl in _TEXT_SEARCHABLE_LABELS}

        missing_vector = expected_vector - present_vector
        missing_text = expected_text - present_text
        if not missing_vector and not missing_text:
            return

        logger.warning(
            "Schema v{} is current but search indices are missing or of the wrong size (vector: {}, text: {}) — "
            "recreating. Semantic search returns nothing without them.",
            SCHEMA_VERSION,
            sorted(missing_vector) or "none",
            sorted(missing_text) or "none",
        )
        if missing_vector:
            # Every MCP server and daemon start awaits this, so a busy graph must not hold it up.
            await self._create_vector_indices(patient=False)
        if missing_text:
            for stmt in generate_text_index_ddl():
                await self._exec_ddl(stmt)

    async def count_embedded_nodes(self) -> int:
        """Number of nodes that currently carry a vector.

        Seeded by the ``:Entity(embed_hash)`` marker index -- the one index that spans
        every embeddable label -- then filtered on ``embedding`` itself, because a hash
        can outlive its vector (a write that failed between the two).
        """
        rows = await self.execute(
            f"MATCH (n:{NodeLabel.ENTITY}) WHERE n.embed_hash IS NOT NULL AND n.embedding IS NOT NULL "
            "RETURN count(n) AS c"
        )
        return int(rows[0]["c"]) if rows and rows[0].get("c") is not None else 0

    async def _guard_embedding_drop(self, *, force: bool) -> None:
        """Refuse a migration that would drop vector indices this graph still needs.

        See :class:`EmbeddingsPresentError`. A failure to *count* is not a failure to
        migrate -- an unreadable catalogue should not wedge the schema -- so the guard
        degrades to a warning rather than blocking on its own error.
        """
        if self._embeddings_enabled:
            return
        try:
            embedded = await self.count_embedded_nodes()
        except Exception as exc:
            logger.warning("Could not count stored embeddings before dropping vector indices: {}", exc)
            return
        if not embedded:
            return
        if not force:
            raise EmbeddingsPresentError(embedded)
        logger.warning(
            "--force-drop-embeddings: dropping vector indices for {:,} embedded node(s). "
            "The vectors survive; re-run with embeddings enabled to rebuild the indices.",
            embedded,
        )

    async def _migrate_indices(self) -> None:
        """Drop and recreate vector/text indices (dimension may have changed).

        Also applies property and composite indices (idempotent via _exec_ddl).
        """
        for stmt in generate_index_ddl():
            await self._exec_ddl(stmt)
        for stmt in generate_composite_index_ddl():
            await self._exec_ddl(stmt)
        await self._drop_all_vector_indices()
        for stmt in generate_drop_text_index_ddl():
            await self._exec_ddl(stmt)
        if self._embeddings_enabled:
            await self._create_vector_indices()
        for stmt in generate_text_index_ddl():
            await self._exec_ddl(stmt)

    async def _migrate_v3_clear_freshness_markers(self) -> None:
        """v3: content_hash now covers entity source. Clear git_hash so the next index
        run enumerates every file and heals entities whose body-only edits were invisible
        under the v2 hash formula.

        The per-file re-parse comes from the extraction epoch rather than from a hash
        clear — see _run_data_migrations.
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info("Schema v3: cleared the stored git_hash — run 'atlas index' to refresh entities indexed before v3")

    async def _migrate_v4_clear_freshness_markers(self) -> None:
        """v4: content_hash now folds in extra_properties (frontmatter), changing every entity's
        hash value even though most entities' extra_properties is empty (the extra empty list
        element still shifts the \\0-joined hash input). Clear git_hash so the next index run
        enumerates every file — cheap, since AST diffing then finds no real content changes for
        anything but the new Note entities.
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info("Schema v4: cleared the stored git_hash — run 'atlas index' to refresh entities indexed before v4")

    async def _migrate_v5_clear_freshness_markers(self) -> None:
        """v5: markdown.py now excludes ``anchors`` from Note.extra_properties and instead
        emits DOCUMENTS(link_type='anchor') relationships, changing content_hash for any note
        with an ``anchors:`` key even though the file's bytes are unchanged. Clear git_hash
        so the next index run enumerates every file and resolves those anchors.
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info("Schema v5: cleared the stored git_hash — run 'atlas index' to refresh entities indexed before v5")

    async def _migrate_v6_clear_freshness_markers(self) -> None:
        """v6: CALLS edges gained numeric ``weight``/``candidate_count``/``from_test``, and
        entities gained ``rationale``/``citations``. Both are produced during indexing, so an
        existing graph keeps neither until its files are re-parsed — and the file-hash gate
        skips unchanged files, so nothing would ever re-run. Clear git_hash to enumerate every
        file, and drop the pre-v6 CALLS edges so they are rebuilt with weights rather than
        surviving unweighted (a missing weight silently reads as 1.0 in MAGE's Leiden).
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        await self.execute_write(f"MATCH ()-[r:{RelType.CALLS}]->() WHERE r.weight IS NULL DELETE r")
        logger.info(
            "Schema v6: cleared the stored git_hash and unweighted CALLS edges — "
            "run 'atlas index' to rebuild with edge weights and rationale"
        )

    async def _migrate_v7_clear_freshness_markers(self) -> None:
        """v7: EnvVar/ResourceFile nodes and their READS_ENV/REFERENCES_FILE edges.

        A full re-parse *is* required here, and not by analogy with v3-v6 — this
        one has its own reason. Unlike those migrations, no existing entity's
        ``content_hash`` changes: the new data is a whole class of node that
        only the parser can produce, and it is produced from source text nobody
        has ever looked at before. There is nothing in the graph to derive it
        from, so every file has to go through the parser again — which clearing
        git_hash and the extraction epoch arrange between them, and without which
        the two new labels stay permanently empty on any pre-v7 index.

        Nothing is deleted, unlike v6's unweighted-CALLS purge: there are no
        pre-v7 EnvVar/ResourceFile nodes to be stale.
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info(
            "Schema v7: cleared the stored git_hash — run 'atlas index' to extract "
            "environment-variable and referenced-file nodes"
        )

    async def _run_data_migrations(self, stored: int) -> None:
        """Apply every data migration newer than *stored*, oldest first.

        A table rather than a chain of ``if`` statements: the ladder only ever grows, and
        inlined it pushed ``ensure_schema`` past the branch limit for what is really one
        loop. Order is significant — each entry assumes its predecessors have run.

        **How a migration forces a re-parse, since ATL-152.** Most entries below exist
        because their new data can only come from re-reading the source, and two gates
        stand in front of that. Twelve of them used to open the second one by hand with
        ``generate_clear_file_hashes_ddl`` — the same admission written twelve times, and
        one a thirteenth written from an older one's template would silently forget. That
        half is automatic now: ``schema.EXTRACTION_EPOCH`` is folded into the gate's key,
        so bumping it invalidates every stored ``file_hash`` by changing the key rather
        than by deleting the values.

        The ``REMOVE p.git_hash`` beside each one is **not** subsumed by that and stays.
        The epoch invalidates gate 2 (``file_hash``, per file); gate 1 is enumeration, and
        in delta mode ``_publish_events`` emits events only for the files git reports as
        changed — so on a project sitting at its stored HEAD an epoch bump alone would
        reach no file at all. Clearing ``git_hash`` is what makes the run enumerate
        everything and lets the gate decide, per file, whether extraction actually moved.
        """
        migrations: tuple[tuple[int, Callable[[], Awaitable[None]]], ...] = (
            (3, self._migrate_v3_clear_freshness_markers),
            (4, self._migrate_v4_clear_freshness_markers),
            (5, self._migrate_v5_clear_freshness_markers),
            (6, self._migrate_v6_clear_freshness_markers),
            (7, self._migrate_v7_clear_freshness_markers),
            (8, self._migrate_v8_drop_unverified_calls),
            (9, self._migrate_v9_clear_for_abstract_bases),
            (10, self._migrate_v10_stub_flag_moved_to_methods),
            (11, self._migrate_v11_clear_for_call_site_lines),
            (12, self._migrate_v12_clear_for_uid_discriminators),
            (13, self._migrate_v13_add_entity_label),
            (14, self._migrate_v14_trim_marker_indices),
            (16, self._migrate_v16_clear_for_nested_frontmatter),
            (17, self._migrate_v17_clear_for_doc_section_splitting),
            (18, self._migrate_v18_versions_moved_to_dependency_edge),
            (20, self._migrate_v20_drop_external_nodes),
        )
        for threshold, migrate in migrations:
            if stored < threshold:
                await migrate()

    async def _migrate_v11_clear_for_call_site_lines(self) -> None:
        """v11: CALLS edges gained ``line`` (where the call happens) and ``site_count``.

        Same reason as v7, not an analogy with it: the line number exists only in the
        source text, so nothing already in the graph can derive it. A pre-v11 index has
        CALLS edges whose ``line`` is permanently null, and without the git_hash clear
        below nothing would enumerate those files, so the property would never appear.

        Nothing is deleted. Unlike v8's purge, a lineless CALLS edge is not WRONG — it is
        the same edge missing one property, and consumers already treat a null ``line`` as
        "not recorded" (`_format_path_hops` omits the key, `_direct_call_lines` returns
        nothing). Re-parsing fills it in; deleting first would lose real edges for a
        cosmetic gain.
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info(
            "Schema v11: cleared the stored git_hash — run 'atlas index' so CALLS edges "
            "record the line the call is written on"
        )

    async def _migrate_v12_clear_for_uid_discriminators(self) -> None:
        """v12: some Callables changed uid, and some stopped being entities (ADR-0032).

        A C++ overload set now carries a parameter-type suffix and a Ruby singleton
        method a ``self`` segment, so `file::dup2` becomes two nodes and
        `Base.settings` splits from `Base.self.settings`. Separately, a binding local
        to an anonymous callback no longer produces an entity at all.

        A re-read, not a purge — and the distinction was checked rather than assumed.
        ``_classify_file`` compares a re-parse against the uids the graph already holds
        for that file and emits the difference as deletions, so the old node disappears
        the moment the file is read again. Clearing git_hash is what forces that read;
        deleting here as well would only race the re-parse to the same result.

        This is why it cannot be skipped: nothing would enumerate an unchanged file, the
        split would never happen, and the graph would keep serving one node for two
        functions indefinitely.

        Only projects containing C++, Ruby or TypeScript are materially affected. The
        clear is repo-wide because it is cheap and a per-language one would need to know
        which files a project holds before reading them.
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info(
            "Schema v12: cleared the stored git_hash — run 'atlas index' so overloaded "
            "C++ functions and Ruby singleton methods stop sharing one node"
        )

    async def _migrate_v17_clear_for_doc_section_splitting(self) -> None:
        """v17: oversized doc sections became several nodes, and oversized code entities
        gained overflow embedding chunks.

        Same reason as v7, v11 and v16: both depend on re-reading the file. The parts of
        a split section exist only in the source bytes, and nothing would otherwise
        enumerate an unchanged file, so a header-less document already in the graph would
        stay one oversized node no matter how many times ``atlas index`` ran.

        Nothing is deleted here. The old single node keeps the qualified_name that part 1
        will claim, so the re-parse updates it in place and the AST diff adds the rest;
        and a node still holding a truncated vector is not wrong, only incomplete, which
        re-embedding fixes.
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info(
            "Schema v17: cleared the stored git_hash — run 'atlas index' so oversized doc "
            "sections split into parts and oversized entities get their overflow vectors"
        )

    async def _migrate_v20_drop_external_nodes(self) -> None:
        """v20: every external node's uid gained its ecosystem (ATL-194).

        ``ext/redis`` became ``ext/pypi/redis`` or ``ext/docker/redis``, and which one it
        is cannot be worked out from the graph. The ecosystem is a *parser*-side fact --
        the language that emitted the import -- and by the time a node exists, that is
        gone: an ``ExternalPackage`` records a name, not who named it.

        So this **deletes rather than rewrites**, which is safe for exactly one reason:
        every external node is derived. ``resolve_imports`` mints them from parsed
        relationships on every index, ``update_external_package_versions`` rewrites the
        DEPENDS_ON edges from the manifests, and the stub pass re-reads its entrypoints.
        Nothing here is a source of truth, so dropping it costs one re-parse and no facts.

        A rewrite was the plan and was wrong. Inferring the ecosystem in Cypher would mean
        guessing from importer file extensions -- and a guess that lands in a *uid* is
        permanent, silently splitting or merging nodes with nothing to notice.

        The ``EXTRACTION_EPOCH`` bump beside this is what makes it work rather than what
        makes it tidy. Deleting the nodes is useless on its own: the file-hash gate would
        find every file unchanged and re-parse nothing, so the imports would never be
        replayed and the packages would simply be gone. The epoch invalidates that gate;
        the ``git_hash`` clear makes the run enumerate the files in the first place.
        """
        deleted = await self.execute(
            f"MATCH (n) WHERE n:{NodeLabel.EXTERNAL_PACKAGE} OR n:{NodeLabel.EXTERNAL_SYMBOL} "
            "WITH n, count(n) AS _ DETACH DELETE n RETURN count(_) AS n"
        )
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info(
            "Schema v20: dropped {} external node(s) so they can be re-minted under their "
            "ecosystem — run 'atlas index' to rebuild them",
            deleted[0]["n"] if deleted else 0,
        )

    async def _migrate_v18_versions_moved_to_dependency_edge(self) -> None:
        """v18: an ExternalPackage's ``version`` moved onto ``Project -[DEPENDS_ON]->``.

        This is a MOVE, not the clear-the-hashes-and-re-parse shape v7/v11/v16/v17 use,
        and deliberately so. Those migrations re-derive from source text, which the file
        gate makes cheap and certain. A version does not come from source text: it comes
        from a manifest read by ``_parse_dependency_versions``, which only runs during an
        actual ``atlas index``. Nothing guarantees an index happens before someone calls
        ``analyze_repo(analysis="structure")``, so dropping the property and waiting for a
        re-index would report every dependency as unversioned for an unbounded window —
        with no error to explain it. The precedent to follow is
        _migrate_v10_stub_flag_moved_to_methods: write the new home, then REMOVE the old
        property so nothing reads it again.

        The two statements must stay in this order and stay two, because the REMOVE is
        gated on the value having actually landed. An ExternalPackage whose Project node
        is gone (an orphan left by a deleted project) gets no edge, and an unconditional
        REMOVE would turn "moved" into "dropped" for exactly the rows nobody would think
        to check. Those keep their node property; the reader returns null for them either
        way, and a re-index of that project would recreate the Project node and the edge.

        ``ep.project_name = p.uid`` is the join: merge_project_node writes the Project
        node's uid as the bare project name. The predicate lives in a WHERE rather than in
        a property map so it is plain, unambiguous Cypher — a migration that throws breaks
        startup for everyone, and Projects number in the single digits, so the label scan
        costs nothing.
        """
        await self.execute_write(
            f"MATCH (p:{NodeLabel.PROJECT}) "
            f"MATCH (ep:{NodeLabel.EXTERNAL_PACKAGE}) "
            "WHERE ep.version IS NOT NULL AND ep.project_name = p.uid "
            f"MERGE (p)-[d:{RelType.DEPENDS_ON}]->(ep) "
            "SET d.version = ep.version"
        )
        await self.execute_write(
            f"MATCH (:{NodeLabel.PROJECT})-[d:{RelType.DEPENDS_ON}]->(ep:{NodeLabel.EXTERNAL_PACKAGE}) "
            "WHERE ep.version IS NOT NULL AND d.version IS NOT NULL "
            "REMOVE ep.version"
        )
        logger.info(
            "Schema v18: moved ExternalPackage versions onto Project -[DEPENDS_ON]-> edges "
            "so two projects can pin different versions of the same package"
        )

    async def _reconcile_marker_labels(self) -> int:
        """Stamp :Entity onto any entity node missing it. Returns the number healed.

        This is a *reconcile*, not a migration, because the invariant it restores can be
        broken after the migration has already run. A writer executing code older than
        the marker -- a daemon or ``atlas mcp`` process started before the deploy, which
        keeps its modules in memory and keeps indexing -- creates nodes with no marker
        against a database already at the current version. Nothing raises: the node is
        written, and only the queries that match on :Entity quietly stop seeing it.

        That is not hypothetical. It was found in this project's own production graph:
        157 unmarked Callable/TypeDef/Value/Module/DocSection nodes at schema v14, whose
        names were symbols added minutes earlier, written by an ``atlas mcp`` process
        started the previous day. A one-shot migration cannot fix that, because by the
        time the stale writer produces the node the migration has long since run.

        One MATCH per label rather than a single ``WHERE any(...)`` pass: each label has
        its own index, so the sweep is per-label rather than a scan of the whole graph.
        Idempotent and cheap when there is no drift, which is the normal case.
        """
        healed = 0
        for label in sorted(_ENTITY_LABELS, key=lambda lbl: lbl.value):
            rows = await self.execute(
                f"MATCH (n:{label}) WHERE NOT n:{NodeLabel.ENTITY} SET n:{NodeLabel.ENTITY} RETURN count(n) AS c"
            )
            healed += rows[0]["c"] if rows else 0
        if healed:
            logger.warning(
                "Healed {} node(s) missing the :{} marker. This means something wrote to this graph "
                "with code older than schema v13 -- check for a daemon or 'atlas mcp' process started "
                "before the last deploy, and restart it; until then it keeps producing them.",
                healed,
                NodeLabel.ENTITY,
            )
        return healed

    async def _migrate_v13_add_entity_label(self) -> None:
        """v13: stamp :Entity onto every existing node in _ENTITY_LABELS.

        Several hot-path queries (relationship linking, package-hierarchy CONTAINS
        edges, cross-project import resolution) match a node by uid alone, not
        knowing which of the 12 entity labels it carries. Memgraph has no
        label-free index, so that MATCH was an unindexed ScanAll over the entire
        graph -- measured at ~66k nodes, several seconds per batch, on every
        single AST-tier write. :Entity is one shared label every entity label
        also carries (see NodeLabel.ENTITY), letting those queries use one
        index (:Entity(uid), applied by _apply_full_schema/_migrate_indices)
        instead of scanning the whole graph.

        One MATCH per label rather than a single `WHERE any(...)` pass: each
        already has its own per-label index, so labelling is itself indexed
        instead of being the second full scan this migration would otherwise
        need to fix the first one.
        """
        healed = await self._reconcile_marker_labels()
        logger.info(
            "Schema v13: stamped :Entity on {} existing entity node(s) so uid-only "
            "lookups can use an index instead of a full graph scan",
            healed,
        )

    async def _migrate_v14_trim_marker_indices(self) -> None:
        """v14: drop the :Entity indices and constraints v13 created that nothing queries.

        v13 made the marker a member of _ENTITY_LABELS, so it inherited the full
        entity index and constraint set -- nine index structures and three
        constraint checks on a label carried by every node in the graph, which is
        write cost on every write for a label that exists to reduce write cost.
        Only :Entity(uid) and :Entity(project_name, name) are ever queried; see
        generate_drop_redundant_marker_ddl for what goes and why.
        """
        for stmt in generate_drop_redundant_marker_ddl():
            await self._exec_ddl(stmt)
        logger.info(
            "Schema v14: dropped the :Entity indices and constraints nothing queries, "
            "leaving the two the marker exists for"
        )

    async def _migrate_v16_clear_for_nested_frontmatter(self) -> None:
        """v16: markdown frontmatter moved from flattened node properties into one
        ``frontmatter`` map, and ordinary (non-Note) docs started keeping theirs at all.

        Same reason as v7 and v11: the map exists only in the file's bytes, and nothing
        would otherwise enumerate an unchanged file, so no existing note or doc would ever
        grow one. Clearing git_hash forces the re-parse that builds it.

        The re-parse also *repairs* a corruption. Flattened keys were applied with
        ``SET n += extra_properties`` after the schema fields were written, so a
        frontmatter key sharing a name with one of them overwrote it -- every Claude Code
        memory note had its ``name`` replaced by its own slug. With the keys nested, the
        ``ON MATCH SET n.name = e.name`` above the ``+=`` wins and the title comes back.

        What this does NOT do is delete the pre-v16 flattened keys. Removing "every
        property that is not a schema property" is one incomplete whitelist away from
        deleting ``embedding`` and taking semantic search down silently -- the exact
        failure this codebase has already had once. The leftovers are inert: nothing reads
        an unknown property, and ``atlas project rm`` followed by a re-index clears them
        for anyone who wants them gone.
        """
        await self.execute_write(f"MATCH (p:{NodeLabel.PROJECT}) REMOVE p.git_hash")
        logger.info(
            "Schema v16: cleared the stored git_hash — run 'atlas index' so markdown "
            "frontmatter is stored as a queryable n.frontmatter map"
        )

    async def _set_schema_version(self, version: int) -> None:
        """Create or update the SchemaVersion singleton node.

        Collapses duplicate SchemaVersion nodes (left behind by the pre-fix
        migration MERGE) into one canonical node first: the highest-version
        node wins, back-filling missing embedding-config fields from the
        duplicates being removed so ``get_embedding_config`` never loses the
        stored config to the collapse.
        """
        await self.execute_write(
            f"MATCH (sv:{NodeLabel.SCHEMA_VERSION}) "
            "WITH sv ORDER BY coalesce(sv.version, -1) DESC, "
            "(CASE WHEN sv.embedding_model IS NULL THEN 0 ELSE 1 END) DESC "
            "WITH collect(sv) AS nodes WHERE size(nodes) > 1 "
            "WITH head(nodes) AS keep, tail(nodes) AS dupes "
            "SET keep.embedding_model = coalesce(keep.embedding_model, "
            "        head([d IN dupes WHERE d.embedding_model IS NOT NULL | d.embedding_model])), "
            "    keep.embedding_dimension = coalesce(keep.embedding_dimension, "
            "        head([d IN dupes WHERE d.embedding_dimension IS NOT NULL | d.embedding_dimension])) "
            "WITH dupes UNWIND dupes AS d DETACH DELETE d"
        )
        await self.execute_write(
            f"MERGE (sv:{NodeLabel.SCHEMA_VERSION}) SET sv.version = $version",
            {"version": version},
        )

    @retry(
        retry=retry_if_exception_type((TransientError, QueryTimeoutError)),
        stop=stop_after_attempt(20),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=15),
        before_sleep=lambda rs: logger.warning(
            "Schema write blocked by concurrent storage access, retrying in {:.1f}s (attempt {}): {}",
            rs.next_action.sleep,  # ty: ignore[unresolved-attribute]  # tenacity's RetryCallState is loosely typed in its stubs
            rs.attempt_number,
            rs.outcome.exception(),  # ty: ignore[unresolved-attribute]  # tenacity's RetryCallState is loosely typed in its stubs
        ),
        reraise=True,
    )
    async def _execute_write_patient(self, stmt: str, params: dict[str, Any] | None = None) -> None:
        """Like ``execute_write``, but for one-time schema operations (DDL, data
        migrations) that need far more patience than a regular write.

        DDL and migrations can need exclusive-ish storage access, which a concurrent
        writer -- another session's daemon mid-index, most likely -- can hold for
        minutes, not the sub-second MVCC conflicts _execute_write_with_retry's
        4-attempt/2s-max backoff is tuned for. Reproduced directly: a schema
        migration run against a database another process was actively indexing
        failed with "Cannot get read-only access to the storage" after those 4
        attempts, in both a plain DDL statement and a migration's own data write.
        Both run once per version bump, never in a hot loop, so trading a slower
        worst case for not hard-failing the whole migration is the right side of
        that tradeoff.

        Two reasons this calls ``_execute_write_inner`` rather than ``execute_write``,
        both of which defeated the patience above while it looked correct:

        1. ``execute_write`` bounds every call with ``asyncio.wait_for(write_timeout_s)``
           and converts the expiry into ``QueryTimeoutError``. A write that *blocks* --
           which is exactly what a concurrent writer holding storage produces, as
           opposed to one that errors fast -- therefore surfaced as a timeout, and
           neither retry predicate caught it. The 20 attempts never ran: it failed once,
           after 60s. QueryTimeoutError is now retryable here, and each attempt keeps
           its own 60s bound, so the patience is real (up to ~20 blocked minutes) while
           a genuinely wedged server still surfaces rather than hanging forever.
        2. It also nested retries -- 20 outer x 4 inner = up to 80 round trips, with the
           inner 2s-max schedule burning first, so the effective backoff was not the one
           written here.

        Inside a managed transaction the transaction owns retries, so this defers to
        ``execute_write`` unchanged.
        """
        if _active_tx_var.get() is not None:
            await self.execute_write(stmt, params)
            return
        with _tracer.start_as_current_span("graph.execute_write_patient", attributes={"db.statement": stmt[:200]}):
            try:
                await asyncio.wait_for(self._execute_write_inner(stmt, params), timeout=self._write_timeout_s)
            except TimeoutError:
                raise QueryTimeoutError(self._write_timeout_s, stmt[:120]) from None

    async def _exec_ddl(self, stmt: str) -> None:
        """Execute a DDL statement, ignoring 'already exists' / 'doesn't exist' errors."""
        try:
            await self._execute_write_patient(stmt)
        except Exception as exc:
            msg = str(exc).lower()
            # Memgraph raises errors for duplicate constraints/indices and missing drops
            if "already exists" in msg or "doesn't exist" in msg or "not found" in msg:
                logger.debug("DDL skipped (idempotent): {}", stmt.rstrip(";"))
            else:
                raise

    async def _drop_all_vector_indices(self) -> None:
        """Drop every vector index, waiting until Memgraph confirms removal.

        Polls the catalogue with short delays and drops again whatever is still listed.
        """
        for drop_stmt in generate_drop_vector_index_ddl():
            try:
                await self.execute_write(drop_stmt)
                logger.debug("Dropped: {}", drop_stmt.rstrip(";"))
            except Exception as exc:
                logger.debug("Drop skipped ({}): {}", exc, drop_stmt.rstrip(";"))

        # Poll the catalogue until all vector indices are gone
        max_attempts = 10
        for attempt in range(max_attempts):
            try:
                rows = await self.execute("CALL vector_search.show_index_info() YIELD index_name RETURN index_name")
            except Exception:
                # If the procedure itself fails, assume no indices
                break

            if not rows:
                break

            names = [r["index_name"] for r in rows if r.get("index_name")]
            logger.debug(
                "Vector indices still in catalogue (attempt {}/{}): {}",
                attempt + 1,
                max_attempts,
                names,
            )

            # Try dropping each remaining index
            for name in names:
                with contextlib.suppress(Exception):
                    await self.execute_write(f"DROP VECTOR INDEX {name};")

            await asyncio.sleep(0.3)

    async def _recorded_dimension(self) -> int:
        """The vector size this graph holds. The configured one only until it records its own."""
        stored = await self.get_embedding_config()
        return self._dimension if stored is None else stored[1]

    async def _refuse_vectors_of_another_size(self) -> None:
        """Raise if any node holds a vector the configured indices could not."""
        for label in sorted(lbl.value for lbl in _EMBEDDABLE_LABELS):
            rows = await self.execute(
                f"MATCH (n:{label}) WHERE n.embedding IS NOT NULL AND NOT size(n.embedding) IN [0, $dim] "
                "RETURN count(n) AS c",
                {"dim": self._dimension},
            )
            if rows[0]["c"]:
                msg = (
                    f"{rows[0]['c']:,} {label} node(s) hold a vector that is not {self._dimension}-dimensional. "
                    "Vector indices were not created, and no vector was changed. Set [embeddings] dimension to "
                    "the size this graph was embedded at, or run 'atlas index --reset-embeddings' to switch."
                )
                raise RuntimeError(msg)

    async def _discard_unindexable_vectors(
        self, write: Callable[..., Awaitable[None]], label: str, dimension: int
    ) -> None:
        """Strip vectors an index of *dimension* cannot hold, so the missing-embedding sweep re-queues them.

        A refused ``CREATE VECTOR INDEX`` destroys one vector. Touching that node raises until a
        later CREATE succeeds, and rolls back the statement for every other node in it. So the
        strip narrows down on such nodes and leaves only them, which no longer block a CREATE.

        Each statement checks the recorded size itself: a process that stalled while another one
        switched the graph would otherwise strip the new vectors.
        """
        # A chunk is nothing but its vector; its parent was embedded with it and is stripped too.
        strip = (
            "DETACH DELETE n" if label == NodeLabel.EMBED_CHUNK else "REMOVE n.embedding, n.embed_hash, n.embed_model"
        )
        still_ours = (
            f"OPTIONAL MATCH (sv:{NodeLabel.SCHEMA_VERSION}) WITH sv {_CANONICAL_SCHEMA_VERSION} "
            "WITH CASE WHEN sv.embedding_model IS NULL THEN $dim ELSE sv.embedding_dimension END AS recorded "
            "WHERE recorded = $dim "
        )
        unindexable = f"n.embedding IS NOT NULL AND size(n.embedding) <> $dim {strip}"
        try:
            await write(f"{still_ours} MATCH (n:{label}) WHERE {unindexable}", {"dim": dimension})
        except ClientError as exc:
            if not _touches_destroyed_vector(exc):
                raise
        else:
            return
        pending = [[r["i"] for r in await self.execute(f"MATCH (n:{label}) RETURN id(n) AS i")]]
        while pending:
            ids = pending.pop()
            try:
                await write(
                    f"{still_ours} UNWIND $ids AS i MATCH (n:{label}) WHERE id(n) = i AND {unindexable}",
                    {"ids": ids, "dim": dimension},
                )
            except ClientError as exc:
                if not _touches_destroyed_vector(exc):
                    raise
                if len(ids) > 1:
                    half = len(ids) // 2
                    pending += [ids[:half], ids[half:]]

    async def _create_vector_indices(self, *, rebuilding: bool = False, patient: bool = True) -> None:
        """Create all vector indices at the size the graph records, whatever this process is configured for.

        Memgraph keeps deleted nodes until its garbage collector runs, and ``CREATE VECTOR
        INDEX`` still checks their vectors: one left over at another size fails it with a
        'dimensions' error. ``FREE MEMORY`` collects them now. It cannot collect what an
        open transaction may still read, so each label is also retried with backoff.

        Vectors of another size on live nodes are discarded. A graph that records no size yet
        gets the configured one, which may be wrong: unless *rebuilding*, vectors of another
        size then raise and stay as they are.

        One label at a time: a batch of old-size vectors that another process had in flight can
        land between the discard and the CREATE, and the shorter that gap, the less gets in.

        Not *patient*, a busy graph fails this within seconds rather than minutes.
        """
        write = self._execute_write_patient if patient else self.execute_write
        if not rebuilding and await self.get_embedding_config() is None:
            await self._refuse_vectors_of_another_size()
        for position, spec in enumerate(build_vector_index_specs(self._dimension)):
            await self._create_vector_index(write, position, spec)

    async def _create_vector_index(
        self, write: Callable[..., Awaitable[None]], position: int, spec: VectorIndexSpec
    ) -> None:
        max_attempts = 11
        for attempt in range(1, max_attempts + 1):
            # Read again each time: another process may be switching the graph right now.
            dimension = await self._recorded_dimension()
            await self._discard_unindexable_vectors(write, spec.label.value, dimension)
            await write("FREE MEMORY")
            try:
                await write(generate_vector_index_ddl(dimension)[position])
            except Exception as exc:
                msg = str(exc).lower()
                if "already exists" not in msg and ("dimensions" not in msg or attempt == max_attempts):
                    raise
                refused = "already exists" not in msg
            else:
                refused = False
            if not refused:
                # A duplicate CREATE changes nothing, also when the index there has another size.
                sizes = {r["index_name"]: r["dimension"] for r in await self.get_vector_index_info()}
                dimension = await self._recorded_dimension()
                if sizes.get(spec.name) == dimension:
                    break
            logger.debug(
                "{} blocked by a vector or an index of another dimension (attempt {}/{}), waiting…",
                spec.name,
                attempt,
                max_attempts,
            )
            # The refused CREATE left its index name registered.
            with contextlib.suppress(ClientError):
                await write(f"DROP VECTOR INDEX {spec.name};")
            await asyncio.sleep(0.5 * attempt)
        else:
            msg = f"Could not create {spec.name} at {dimension} dimensions: other processes keep changing it."
            raise RuntimeError(msg)
        # A vector destroyed by a refused CREATE, of this process or an earlier one, is an empty
        # list by now. That is not NULL, so nothing would ever embed the node again.
        await self._discard_unindexable_vectors(write, spec.label.value, dimension)
