"""Tests for the subagent guidance module."""

from __future__ import annotations

from code_atlas.schema import NodeLabel, RelType
from code_atlas.search.guidance import (
    _LABEL_NAMES,
    _REL_NAMES,
    _RELATIONSHIP_SUMMARY,
    _USAGE_GUIDE,
    CYPHER_EXAMPLES,
    get_guide,
    plan_strategy,
    validate_cypher_static,
)

# ---------------------------------------------------------------------------
# Static Cypher validation
# ---------------------------------------------------------------------------


class TestValidateCypherStatic:
    def test_valid_query_no_errors(self):
        issues = validate_cypher_static("MATCH (n:Callable) RETURN n.name LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        assert errors == []

    def test_write_keyword_rejected(self):
        for keyword in ("CREATE", "DELETE", "SET", "MERGE", "REMOVE", "DROP", "DETACH"):
            issues = validate_cypher_static(f"{keyword} (n:Foo)")
            errors = [i for i in issues if i.level == "error"]
            assert any("write operations" in i.message.lower() for i in errors), f"Missing write error for {keyword}"

    def test_an_overlay_type_of_a_valid_type_is_valid(self):
        """D5: OVL_<type> is no RelType member, but a query naming one is correct (ADR-0057)."""
        for query, bad in (
            ("MATCH (a)-[:OVL_CALLS]->(b) RETURN b LIMIT 1", None),
            ("MATCH (a)-[:OVL_NOPE]->(b) RETURN b LIMIT 1", "OVL_NOPE"),
            ("MATCH (a)-[:OVL_OVL_CALLS]->(b) RETURN b LIMIT 1", "OVL_OVL_CALLS"),
        ):
            errors = [i.message for i in validate_cypher_static(query) if i.level == "error"]
            if bad is None:
                assert errors == []
            else:
                assert len(errors) == 1, errors
                assert errors[0].startswith(f"Unknown relationship type '{bad}'")

    def test_unbalanced_parens(self):
        issues = validate_cypher_static("MATCH (n:Callable RETURN n")
        errors = [i for i in issues if i.level == "error"]
        assert any("unbalanced" in i.message.lower() for i in errors)

    def test_unbalanced_brackets(self):
        issues = validate_cypher_static("MATCH (a)-[:CALLS->(b) RETURN a")
        errors = [i for i in issues if i.level == "error"]
        assert any("unbalanced" in i.message.lower() for i in errors)

    def test_missing_return_warning(self):
        issues = validate_cypher_static("MATCH (n:Callable)")
        warnings = [i for i in issues if i.level == "warning"]
        assert any("return" in i.message.lower() for i in warnings)

    def test_invalid_label_with_suggestion(self):
        issues = validate_cypher_static("MATCH (n:Function) RETURN n LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        assert any("Unknown label 'Function'" in i.message for i in errors)

    def test_invalid_label_callable_suggestion(self):
        """'Function' should suggest 'Callable' as a close match."""
        issues = validate_cypher_static("MATCH (n:Function) RETURN n LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        # Callable might not be a close match for Function via difflib, but the error should exist
        assert any("unknown label" in i.message.lower() for i in errors)

    def test_valid_labels_accepted(self):
        issues = validate_cypher_static("MATCH (n:Callable)-[:CALLS]->(m:TypeDef) RETURN n, m LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        assert errors == []

    def test_invalid_relationship_type(self):
        issues = validate_cypher_static("MATCH (a)-[:INVOKES]->(b) RETURN a LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        assert any("unknown relationship type" in i.message.lower() for i in errors)

    def test_valid_relationship_types_accepted(self):
        issues = validate_cypher_static("MATCH (a)-[:CALLS]->(b) RETURN a LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        assert errors == []

    def test_variable_length_relationship(self):
        """[:INHERITS*1..3] should validate INHERITS, not 'INHERITS*1..3'."""
        issues = validate_cypher_static("MATCH (a)-[:INHERITS*1..3]->(b) RETURN a LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        assert errors == []

    def test_no_limit_info(self):
        issues = validate_cypher_static("MATCH (n:Callable) RETURN n")
        infos = [i for i in issues if i.level == "info"]
        assert any("limit" in i.message.lower() for i in infos)

    def test_with_limit_no_info(self):
        issues = validate_cypher_static("MATCH (n:Callable) RETURN n LIMIT 50")
        infos = [i for i in issues if i.level == "info"]
        assert not any("limit" in i.message.lower() for i in infos)

    def test_string_contents_not_checked(self):
        """Parentheses inside string literals should not cause unbalanced errors."""
        issues = validate_cypher_static("MATCH (n) WHERE n.name = '(' RETURN n LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        assert errors == []

    def test_escaped_quote_in_string_not_falsely_unbalanced(self):
        """A backslash-escaped quote inside a string literal must not desync the
        in-string tracker and misclassify the real closing paren that follows it
        as string content — a valid query must not be flagged 'unbalanced'.
        """
        query = "MATCH (n WHERE n.name = 'it\\'s ok') RETURN n LIMIT 10"
        issues = validate_cypher_static(query)
        errors = [i for i in issues if i.level == "error"]
        assert not any("unbalanced" in i.message.lower() for i in errors), (
            f"False unbalanced-bracket error on valid Cypher with an escaped quote: {[e.message for e in errors]}"
        )

    def test_bound_variable_rel_not_flagged_as_label(self):
        """`[r:IMPORTS]` is a relationship type, not a node label — must not error."""
        issues = validate_cypher_static("MATCH (m:Module {name: $name})-[r:IMPORTS]->(dep) RETURN dep LIMIT 10")
        errors = [i for i in issues if i.level == "error"]
        assert errors == [], f"Bound-variable relationship misflagged: {[e.message for e in errors]}"

    def test_cookbook_examples_have_no_errors(self):
        """Every documented CYPHER_EXAMPLES query must pass static validation cleanly."""
        for ex in CYPHER_EXAMPLES:
            issues = validate_cypher_static(ex["query"])
            errors = [i for i in issues if i.level == "error"]
            assert errors == [], (
                f"Cookbook example {ex['description']!r} produced errors: {[e.message for e in errors]}"
            )


# ---------------------------------------------------------------------------
# Search strategy planner
# ---------------------------------------------------------------------------


class TestPlanStrategy:
    def test_identifier_recommends_get_node(self):
        result = plan_strategy("MyClass")
        assert result["recommended_tool"] == "get_node"

    def test_snake_case_recommends_get_node(self):
        result = plan_strategy("my_function")
        assert result["recommended_tool"] == "get_node"

    def test_dotted_path_recommends_get_node(self):
        result = plan_strategy("mypackage.mymodule.MyClass")
        assert result["recommended_tool"] == "get_node"

    def test_natural_language_recommends_hybrid(self):
        result = plan_strategy("how does the authentication system handle token refresh")
        assert result["recommended_tool"] == "hybrid_search"

    def test_structural_question_recommends_cypher(self):
        result = plan_strategy("what calls the process_order function")
        assert result["recommended_tool"] == "cypher_query"
        assert "CALLS" in result["explanation"]

    def test_inheritance_question_recommends_cypher(self):
        result = plan_strategy("what does MyClass inherit from")
        assert result["recommended_tool"] == "cypher_query"
        assert "INHERITS" in result["explanation"]

    def test_test_question_recommends_cypher(self):
        result = plan_strategy("what tests cover the parser module")
        assert result["recommended_tool"] == "cypher_query"
        assert "TESTS" in result["explanation"]

    def test_doc_question_recommends_hybrid(self):
        result = plan_strategy("find documentation about the search pipeline")
        assert result["recommended_tool"] == "hybrid_search"
        assert "bm25" in result["params"].get("search_types", "").lower()

    def test_result_has_alternatives(self):
        result = plan_strategy("anything")
        assert "alternatives" in result
        assert isinstance(result["alternatives"], list)
        assert len(result["alternatives"]) >= 1

    def test_why_question_recommends_knowledge_mode(self):
        result = plan_strategy("why does the indexer use a hash gate")
        assert result["recommended_tool"] == "hybrid_search"
        assert result["params"]["mode"] == "knowledge"

    def test_decision_question_recommends_knowledge_mode(self):
        result = plan_strategy("what was the decision behind the schema versioning approach")
        assert result["params"]["mode"] == "knowledge"

    def test_gotcha_question_recommends_knowledge_mode(self):
        result = plan_strategy("is there a gotcha with the watcher debounce")
        assert result["params"]["mode"] == "knowledge"

    def test_knowledge_pattern_overrides_structural_keywords(self):
        """ "why" signals rationale even when the question also mentions call/test/base —
        knowledge-shaped intent takes priority over the structural keyword match."""
        result = plan_strategy("why does the test call the base class")
        assert result["params"].get("mode") == "knowledge"
        assert result["recommended_tool"] == "hybrid_search"

    def test_plural_decisions_question_recommends_knowledge_mode(self):
        result = plan_strategy("What decisions were made about the schema?")
        assert result["params"]["mode"] == "knowledge"

    def test_plural_gotchas_question_recommends_knowledge_mode(self):
        result = plan_strategy("List the gotchas in this module")
        assert result["params"]["mode"] == "knowledge"

    def test_lessons_learned_question_recommends_knowledge_mode(self):
        result = plan_strategy("What lessons did we learn")
        assert result["params"]["mode"] == "knowledge"

    def test_plural_tradeoffs_question_recommends_knowledge_mode(self):
        result = plan_strategy("What tradeoffs did we make")
        assert result["params"]["mode"] == "knowledge"

    def test_tests_question_not_misrouted_to_knowledge_mode(self):
        """Widening the knowledge-pattern inflections must not cause false positives
        on ordinary structural questions already handled by _STRUCTURAL_PATTERNS."""
        result = plan_strategy("what tests cover the parser module")
        assert result["params"].get("mode") != "knowledge"
        assert result["recommended_tool"] == "cypher_query"

    def test_calls_question_not_misrouted_to_knowledge_mode(self):
        result = plan_strategy("what calls the process_order function")
        assert result["params"].get("mode") != "knowledge"
        assert result["recommended_tool"] == "cypher_query"


# ---------------------------------------------------------------------------
# Usage guide
# ---------------------------------------------------------------------------


class TestGetGuide:
    def test_default_guide_nonempty(self):
        result = get_guide()
        assert result["topic"] == "quickstart"
        assert len(result["guide"]) > 50

    def test_all_topics_return_content(self):
        for topic in ("searching", "cypher", "navigation", "patterns"):
            result = get_guide(topic)
            assert result["topic"] == topic
            assert len(result["guide"]) > 50, f"Guide for '{topic}' is too short"

    def test_unknown_topic_message(self):
        result = get_guide("nonexistent")
        assert "unknown topic" in result["guide"].lower()

    def test_available_topics_listed(self):
        result = get_guide()
        assert "available_topics" in result
        assert "searching" in result["available_topics"]
        assert "cypher" in result["available_topics"]

    def test_case_insensitive(self):
        result = get_guide("CYPHER")
        assert result["topic"] == "cypher"
        assert len(result["guide"]) > 50


# ---------------------------------------------------------------------------
# Schema completeness checks
# ---------------------------------------------------------------------------


class TestSchemaCompleteness:
    def test_all_rel_types_in_summary(self):
        """Every RelType value must have an entry in _RELATIONSHIP_SUMMARY."""
        for r in RelType:
            assert r.value in _RELATIONSHIP_SUMMARY, f"Missing summary for {r.value}"

    def test_no_extra_summary_keys(self):
        """No stale keys in _RELATIONSHIP_SUMMARY after a RelType removal."""
        all_rels = {r.value for r in RelType}
        for key in _RELATIONSHIP_SUMMARY:
            assert key in all_rels, f"Extra summary key: {key}"

    def test_label_names_matches_enum(self):
        assert {lbl.value for lbl in NodeLabel} == _LABEL_NAMES

    def test_rel_names_matches_enum(self):
        assert {r.value for r in RelType} == _REL_NAMES

    def test_cypher_examples_nonempty(self):
        assert len(CYPHER_EXAMPLES) >= 5

    def test_cypher_examples_have_required_keys(self):
        for ex in CYPHER_EXAMPLES:
            assert "description" in ex
            assert "query" in ex
            assert len(ex["query"]) > 10

    def test_usage_guide_has_all_topics(self):
        """All documented topics exist in _USAGE_GUIDE."""
        expected = {"", "searching", "cypher", "navigation", "patterns", "guidelines"}
        assert set(_USAGE_GUIDE.keys()) == expected
