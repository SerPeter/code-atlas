"""Unit tests for graph schema definitions and DDL generation.

No infrastructure required — these test pure functions and data structures.
"""

from __future__ import annotations

from collections.abc import Hashable
from types import MappingProxyType

import pytest

from code_atlas.graph.protocol import View
from code_atlas.schema import (
    _CODE_LABELS,
    _DOC_LABELS,
    _EMBED_CHUNK_LABELS,
    _EMBEDDABLE_LABELS,
    _ENTITY_LABELS,
    _EXTERNAL_LABELS,
    _MARKER_LABELS,
    _TEXT_SEARCHABLE_LABELS,
    COMPOSITE_INDICES,
    EXISTENCE_CONSTRAINTS,
    LABEL_PROPERTY_INDICES,
    SCHEMA_VERSION,
    TEXT_INDICES,
    UNIQUE_CONSTRAINTS,
    NodeLabel,
    base_type,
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
    split_image_reference,
    view_type_list,
    view_types,
)


class TestLabelCompleteness:
    """Every NodeLabel must be accounted for in registries and groupings."""

    def test_unique_constraints_cover_all_labels(self):
        # Markers are exempt: a marker is stamped onto a node that already carries
        # a primary label enforcing uid uniqueness, so constraining it again would
        # re-check every write for nothing.
        unique_labels = {spec.label for spec in UNIQUE_CONSTRAINTS}
        assert unique_labels == set(NodeLabel) - _MARKER_LABELS

    def test_existence_constraints_cover_all_labels(self):
        existence_labels = {spec.label for spec in EXISTENCE_CONSTRAINTS}
        assert existence_labels == set(NodeLabel) - _MARKER_LABELS

    def test_label_sets_cover_all(self):
        grouped = (
            _CODE_LABELS
            | _DOC_LABELS
            | _EXTERNAL_LABELS
            | _MARKER_LABELS
            | _EMBED_CHUNK_LABELS
            | {NodeLabel.SCHEMA_VERSION}
        )
        assert grouped == set(NodeLabel)

    def test_entity_labels_exclude_meta(self):
        assert NodeLabel.SCHEMA_VERSION not in _ENTITY_LABELS

    def test_entity_label_is_marker_not_entity_label(self):
        """NodeLabel.ENTITY is a marker stamped alongside a primary label, not a
        label in its own right.

        It must stay out of _ENTITY_LABELS: that set drives the constraint and index
        registries, and a marker sits on every node in the graph, so each registry it
        joins costs every write (see GraphClient._migrate_v14_trim_marker_indices).
        """
        assert {NodeLabel.ENTITY} == _MARKER_LABELS
        assert NodeLabel.ENTITY not in _ENTITY_LABELS

    def test_index_registry_covers_entity_and_marker_labels(self):
        index_labels = {spec.label for spec in LABEL_PROPERTY_INDICES}
        assert index_labels == _ENTITY_LABELS | _MARKER_LABELS | _EMBED_CHUNK_LABELS

    def test_embed_chunk_is_embeddable_without_being_an_entity(self):
        """It is a second vector for a node, not a thing in the codebase.

        In _ENTITY_LABELS it would acquire the :Entity marker, and with it every
        uid-only lookup, relationship link and marker sweep in the graph.
        """
        assert NodeLabel.EMBED_CHUNK in _EMBEDDABLE_LABELS
        assert NodeLabel.EMBED_CHUNK not in _ENTITY_LABELS
        assert NodeLabel.EMBED_CHUNK not in _TEXT_SEARCHABLE_LABELS

    def test_marker_label_indexed_only_on_what_is_queried(self):
        """The marker carries exactly the indices whose lookups are genuinely its own.

        - ``uid`` -- the uid-only MATCHes the marker exists to index.
        - ``(project_name, name)`` -- cross-project import resolution.
        - ``embed_hash`` -- the embedding dedup lookup (ATL-127), which asks "does ANY
          node, any label, any project, already carry a vector for this text?" There is
          no primary label to reach that through, and unindexed it is one full scan per
          hash -- measured at a 10s timeout for 3,000 hashes over 66k nodes.

        Anything else is reached through a primary label that has its own index, so
        indexing it here would buy no query anything and cost every node write -- which
        is what v13 did and v14 undid. Adding to this list needs the same argument
        embed_hash makes: a real lookup that no primary-label index can serve.
        """
        assert {s.property for s in LABEL_PROPERTY_INDICES if s.label is NodeLabel.ENTITY} == {"uid", "embed_hash"}
        assert {s.properties for s in COMPOSITE_INDICES if s.label is NodeLabel.ENTITY} == {("project_name", "name")}


class TestPrimaryLabelExpr:
    """A node's own label must survive the marker every node also carries."""

    def test_filters_every_marker_label(self):
        expr = primary_label_expr("n")
        assert expr.startswith("[")
        assert expr.endswith("][0]")
        for lbl in _MARKER_LABELS:
            assert f"'{lbl.value}'" in expr

    def test_binds_the_requested_variable(self):
        assert "labels(affected)" in primary_label_expr("affected")
        assert "labels(n)" in primary_label_expr()

    def test_does_not_index_position_zero(self):
        """Memgraph returns labels in write order, so labels(n)[0] is a convention
        the write sites happen to keep rather than something the database promises.
        A node written ':Entity:Callable' would report its type as 'Entity'."""
        assert "labels(n)[0]" not in primary_label_expr("n")


class TestMarkerDropDDL:
    """v14 drops what v13 created on the marker and nothing queries."""

    def test_drops_every_unqueried_index_and_constraint(self):
        stmts = generate_drop_redundant_marker_ddl()
        joined = " ".join(stmts)
        for prop in ("qualified_name", "file_path", "name", "project_name", "kind", "content_hash"):
            assert f"DROP INDEX ON :Entity({prop});" in stmts
        assert "DROP INDEX ON :Entity(project_name, file_path);" in stmts
        assert "DROP CONSTRAINT ON (n:Entity) ASSERT n.uid IS UNIQUE;" in stmts
        assert "EXISTS (n.uid)" in joined
        assert "EXISTS (n.project_name)" in joined

    def test_keeps_the_two_indices_the_marker_exists_for(self):
        stmts = generate_drop_redundant_marker_ddl()
        assert "DROP INDEX ON :Entity(uid);" not in stmts
        assert "DROP INDEX ON :Entity(project_name, name);" not in stmts


class TestDDLGeneration:
    """DDL generators produce valid Cypher syntax with correct counts."""

    def test_unique_constraint_ddl_syntax(self):
        stmts = generate_unique_constraint_ddl()
        assert len(stmts) == len(UNIQUE_CONSTRAINTS)
        for stmt in stmts:
            assert stmt.startswith("CREATE CONSTRAINT ON")
            assert "IS UNIQUE" in stmt
            assert stmt.endswith(";")

    def test_existence_constraint_ddl_syntax(self):
        stmts = generate_existence_constraint_ddl()
        assert len(stmts) == len(EXISTENCE_CONSTRAINTS)
        for stmt in stmts:
            assert stmt.startswith("CREATE CONSTRAINT ON")
            assert "EXISTS" in stmt
            assert stmt.endswith(";")

    def test_index_ddl_has_expected_properties(self):
        stmts = generate_index_ddl()
        all_text = " ".join(stmts)
        for prop in ("uid", "qualified_name", "file_path", "name", "kind", "content_hash"):
            assert prop in all_text, f"Missing index for property: {prop}"

    def test_index_ddl_syntax(self):
        stmts = generate_index_ddl()
        assert len(stmts) == len(LABEL_PROPERTY_INDICES)
        for stmt in stmts:
            assert stmt.startswith("CREATE INDEX ON :")
            assert stmt.endswith(";")

    def test_vector_index_ddl_dimension_parameterized(self):
        stmts_768 = generate_vector_index_ddl(768)
        stmts_384 = generate_vector_index_ddl(384)
        # One vector index per EMBEDDABLE label. This used to be spelled
        # len(_TEXT_SEARCHABLE_LABELS) ("same count as embeddable") — the two
        # sets diverged in v7, when EnvVar/ResourceFile became text-searchable
        # but deliberately not embeddable.
        assert len(stmts_768) == len(_EMBEDDABLE_LABELS)
        for stmt in stmts_768:
            assert "768" in stmt
            assert stmt.startswith("CREATE VECTOR INDEX")
        for stmt in stmts_384:
            assert "384" in stmt

    def test_vector_index_ddl_includes_cos_metric(self):
        stmts = generate_vector_index_ddl(768)
        for stmt in stmts:
            assert '"cos"' in stmt

    def test_vector_index_ddl_declarative_syntax(self):
        stmts = generate_vector_index_ddl(768)
        for stmt in stmts:
            assert "ON :" in stmt
            assert "WITH CONFIG" in stmt
            assert "(embedding)" in stmt
            assert stmt.endswith(";")

    def test_drop_vector_index_ddl_syntax(self):
        stmts = generate_drop_vector_index_ddl()
        assert len(stmts) == len(_EMBEDDABLE_LABELS)
        for stmt in stmts:
            assert stmt.startswith("DROP VECTOR INDEX")
            assert stmt.endswith(";")
            assert "CALL" not in stmt

    def test_text_index_ddl_one_per_searchable_label(self):
        stmts = generate_text_index_ddl()
        assert len(stmts) == len(TEXT_INDICES)
        for stmt in stmts:
            assert stmt.startswith("CREATE TEXT INDEX")
            assert "ON :" in stmt
            assert stmt.endswith(";")

    def test_text_index_ddl_covers_searchable_labels(self):
        stmts = generate_text_index_ddl()
        all_text = " ".join(stmts)
        for lbl in _TEXT_SEARCHABLE_LABELS:
            assert lbl.value in all_text, f"Missing text index for label: {lbl.value}"

    def test_drop_text_index_ddl_syntax(self):
        stmts = generate_drop_text_index_ddl()
        assert len(stmts) == len(TEXT_INDICES)
        for stmt in stmts:
            assert stmt.startswith("DROP TEXT INDEX")
            assert stmt.endswith(";")
            assert "CALL" not in stmt


class TestCompositeIndexDDL:
    """Composite index DDL generators produce valid Cypher syntax."""

    def test_composite_index_ddl_syntax(self):
        stmts = generate_composite_index_ddl()
        assert len(stmts) == len(COMPOSITE_INDICES)
        for stmt in stmts:
            assert stmt.startswith("CREATE INDEX ON :")
            assert ", " in stmt  # composite has multiple properties
            assert stmt.endswith(";")

    def test_composite_index_covers_entity_labels(self):
        index_labels = {spec.label for spec in COMPOSITE_INDICES}
        assert index_labels == _ENTITY_LABELS | _MARKER_LABELS

    def test_composite_index_has_expected_property_combos(self):
        stmts = generate_composite_index_ddl()
        all_text = " ".join(stmts)
        assert "project_name, file_path" in all_text
        assert "project_name, name" in all_text


class TestSchemaVersion:
    def test_schema_version_positive(self):
        assert SCHEMA_VERSION >= 1

    def test_schema_version_is_int(self):
        assert isinstance(SCHEMA_VERSION, int)


class TestImageReferences:
    """`split_image_reference` is the join between an ExternalPackage name and its version.

    The parsers (Dockerfile, compose, k8s) take the repository half as the node name; the
    manifest parsers in `indexing/orchestrator.py` take the version half and MATCH on the
    first. So a disagreement of one character between two implementations of this rule
    would not raise anything -- it would quietly stop writing dependency edges for every
    container image, which is how they all read `undeclared` before ATL-191 P2.
    """

    @pytest.mark.parametrize(
        ("reference", "expected"),
        [
            ("python:3.14-slim", ("python", "3.14-slim")),
            ("nginx", ("nginx", "")),
            ("memgraph/memgraph-mage:3.12.0", ("memgraph/memgraph-mage", "3.12.0")),
            # The defect this exists for: a registry hostname is not a module path.
            (
                "ghcr.io/huggingface/text-embeddings-inference:cpu-1.8",
                ("ghcr.io/huggingface/text-embeddings-inference", "cpu-1.8"),
            ),
            # A colon *before* the last slash is a port, not a tag.
            ("localhost:5000/internal/app:2.1", ("localhost:5000/internal/app", "2.1")),
            ("localhost:5000/internal/app", ("localhost:5000/internal/app", "")),
            # A digest is the stronger pin, and wins over a tag stated alongside it.
            ("redis@sha256:abc123", ("redis", "sha256:abc123")),
            ("redis:7@sha256:abc123", ("redis", "sha256:abc123")),
            ("  alpine:3.20  ", ("alpine", "3.20")),
        ],
    )
    def test_a_reference_splits_into_a_name_and_a_version(self, reference, expected):
        assert split_image_reference(reference) == expected

    @pytest.mark.parametrize(
        "reference",
        ["", "   ", "$BASE_IMAGE", "${REGISTRY}/app:1.0", "{{ .Values.image }}", ":3.14"],
    )
    def test_an_unresolvable_reference_names_nothing(self, reference):
        """An ExternalPackage called `$BASE_IMAGE` is worse than no edge at all -- it is a
        node nobody can ever join to, in a tier that reads as a real dependency."""
        assert split_image_reference(reference) is None

    def test_an_untagged_image_yields_an_empty_version_not_latest(self):
        """`latest` is a real tag with real semantics. The file did not say it, and a
        DEPENDS_ON edge with no version still records the declaration."""
        assert split_image_reference("nginx") == ("nginx", "")


class TestOverlayRelTypes:
    """ADR-0057: overlay edges carry the base type under ``OVL_``, and a plain view never names them."""

    def test_overlay_and_base_type_round_trip(self):
        assert overlay_type("CALLS") == "OVL_CALLS"
        assert base_type("OVL_CALLS") == "CALLS"
        assert base_type("CALLS") == "CALLS"

    def test_an_overlay_type_cannot_be_prefixed_twice(self):
        """``OVL_OVL_CALLS`` would match nothing, silently."""
        with pytest.raises(ValueError, match="already an overlay type"):
            overlay_type("OVL_CALLS")

    def test_a_plain_view_emits_todays_types(self):
        view = View.base(["p"])
        assert view_types(["CALLS", "IMPORTS"], view) == "CALLS|IMPORTS"
        assert view_type_list(["CALLS", "IMPORTS"], view) == "['CALLS', 'IMPORTS']"

    def test_an_overlay_view_adds_each_twin_after_its_base(self):
        view = View(view="repo@br")
        assert view_types(("CALLS", "IMPORTS"), view) == "CALLS|OVL_CALLS|IMPORTS|OVL_IMPORTS"
        assert view_type_list(("CALLS",), view) == "['CALLS', 'OVL_CALLS']"


class TestView:
    def test_a_base_view_is_plain(self):
        view = View.base(["repo", "repo/sub", "_global"], code_projects=["repo"])
        assert view.projects == ("repo", "repo/sub", "_global")
        assert view.code_projects == ("repo",)
        assert view.is_plain
        assert not view.is_overlay

    def test_code_projects_default_to_projects(self):
        assert View.base(["a", "b"]).code_projects == ("a", "b")

    @pytest.mark.parametrize(
        "view",
        [View(view="repo@br"), View(hidden={"repo@other": True}), View(shadow={"repo|a.py": True})],
    )
    def test_anything_to_filter_makes_a_view_not_plain(self, view):
        assert not view.is_plain

    def test_params_use_the_one_set_of_names_as_plain_values(self):
        view = View(
            view="repo@br",
            projects=("repo@br", "repo"),
            bases=("repo",),
            shadow={"repo|a.py": True},
            hidden={"repo@other": True},
        )
        assert view.params() == {
            "atlas_projects": ["repo@br", "repo"],
            "atlas_bases": ["repo"],
            "atlas_shadow_map": {"repo|a.py": True},
            "atlas_hidden_map": {"repo@other": True},
            # The views map, so one edge predicate serves one overlay and a union alike (C26).
            "atlas_view": {"repo@br": True},
        }
        # The driver gets plain containers, never the read-only proxies.
        assert type(view.params()["atlas_shadow_map"]) is dict
        assert type(view.params()["atlas_view"]) is dict
        assert View.base(["repo"], hidden=["repo@br"]).params()["atlas_view"] == {}

    def test_visible_mirrors_the_cypher_map_lookups(self):
        view = View(view="repo@br", shadow={"repo|a.py": True}, hidden={"repo@other": True})
        assert not view.visible("repo", "a.py")
        assert view.visible("repo", "b.py")
        assert view.visible("repo@br", "a.py")
        assert not view.visible("repo@other", "b.py")
        # A null file_path makes a null map key, and a null key is never shadowed.
        assert view.visible("repo", None)

    def test_a_null_file_path_is_never_shadowed_but_can_be_hidden(self):
        """T13 at the View level: a base Package/Project (no file_path) stays visible under a
        non-empty shadow -- even one holding the key a naive ``f"{project}|{None}"`` would
        build -- while a hidden project hides it regardless."""
        view = View(view="repo@br", shadow={"repo|a.py": True, "repo|None": True}, hidden={"repo@other": True})
        assert view.visible("repo", None)
        assert not view.visible("repo@other", None)

    def test_the_mappings_are_read_only_copies(self):
        shadow = {"repo|a.py": True}
        view = View(shadow=shadow)
        shadow["repo|b.py"] = True
        assert "repo|b.py" not in view.shadow
        with pytest.raises(TypeError):
            view.shadow["repo|c.py"] = True  # ty: ignore[invalid-assignment]

    def test_a_read_only_mapping_passed_in_is_copied_too(self):
        """A proxy still fronts its caller's dict; keeping it would let the view change after construction."""
        hidden = {"repo@other": True}
        view = View(hidden=MappingProxyType(hidden))
        hidden.clear()
        assert not view.is_plain

    def test_a_reference_node_is_never_shadowed(self):
        """D4: an EnvVar/ResourceFile's file_path names the file referencing it."""
        view = View(view="repo@br", shadow={"repo|a.py": True})
        assert view.visible("repo", "a.py", ["ResourceFile", "Entity"])
        assert not view.visible("repo", "a.py", ["Callable", "Entity"])

    def test_an_overlay_view_pairs_each_base_with_its_twin(self):
        view = View.overlay(
            own=["repo@br", "repo@br/sub"],
            twins={"repo": "repo@br", "repo/sub": "repo@br/sub"},
            shadow_paths={"repo": ["a.py"], "repo/sub": ["b.py"]},
            extra=["vault", "repo"],
            hidden=["repo@other"],
        )
        assert view.view == "repo@br"
        assert view.projects == ("repo@br", "repo@br/sub", "repo", "repo/sub", "vault")
        # Every own project and every base: an analysis then narrows it to one directory.
        assert view.code_projects == ("repo@br", "repo@br/sub", "repo", "repo/sub")
        assert view.bases == ("repo", "repo/sub")
        assert dict(view.shadow) == {"repo|a.py": True, "repo/sub|b.py": True}
        assert dict(view.hidden) == {"repo@other": True}

    def test_twin_uids_take_the_longest_base_and_leaves_others_alone(self):
        view = View.overlay(
            own=["repo@br", "repo@br/sub"],
            twins={"repo": "repo@br", "repo/sub": "repo@br/sub"},
            shadow_paths={},
        )
        assert view.twin_uids("repo:pkg.fn") == ["repo@br:pkg.fn"]
        assert view.twin_uids("repo/sub:pkg.fn") == ["repo@br/sub:pkg.fn"]
        assert view.twin_uids("repository:pkg.fn") == []
        assert view.twin_uids("repo@br:pkg.fn") == []
        assert View.base(["repo"]).twin_uids("repo:pkg.fn") == []

    def test_a_union_view_lists_every_twin_and_admits_every_overlay(self):
        view = View.union(
            own=["repo@a", "repo@b"],
            overlays=["repo@a", "repo@b"],
            twins={"repo": ["repo@a", "repo@b"]},
            shadow=["repo|a.py"],
            bases=["repo"],
            checkouts=["repo@a", "repo@b"],
        )
        assert view.view == "repo@a"
        assert view.twin_uids("repo:pkg.fn") == ["repo@a:pkg.fn", "repo@b:pkg.fn"]
        assert view.params()["atlas_view"] == {"repo@a": True, "repo@b": True}
        assert view.projects == ("repo@a", "repo@b", "repo")
        assert view.checkouts == ("repo@a", "repo@b")

    def test_a_base_view_with_hidden_overlays_is_not_plain(self):
        view = View.base(["repo"], hidden=["repo@br"])
        assert not view.is_overlay
        assert not view.is_plain
        assert dict(view.hidden) == {"repo@br": True}

    def test_a_view_refuses_hashing_up_front(self):
        assert not isinstance(View(), Hashable)
        with pytest.raises(TypeError, match="View"):
            hash(View())
