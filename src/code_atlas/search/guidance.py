"""Subagent guidance tools for Code Atlas.

Provides Cypher validation, search strategy advice, and usage guides
for AI coding agents consuming the MCP interface.  All functions are
deterministic — no LLM calls, no external API calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any

from code_atlas.schema import NodeLabel, RelType, base_type, primary_label_expr
from code_atlas.search.engine import analyze_query

if TYPE_CHECKING:
    from code_atlas.graph.client import GraphClient

# ---------------------------------------------------------------------------
# Schema-derived constants
# ---------------------------------------------------------------------------

_LABEL_NAMES: frozenset[str] = frozenset(lbl.value for lbl in NodeLabel)
_REL_NAMES: frozenset[str] = frozenset(r.value for r in RelType)

# ---------------------------------------------------------------------------
# Relationship summary (one-line per RelType)
# ---------------------------------------------------------------------------

_RELATIONSHIP_SUMMARY: dict[str, str] = {
    RelType.CONTAINS: "Parent -> child structural nesting (Project->Package->Module)",
    RelType.DEFINES: "Type/module -> method/field/value it defines",
    RelType.INHERITS: "Subclass -> base class",
    RelType.IMPLEMENTS: "Class -> interface/protocol it implements",
    RelType.CALLS: "Caller -> callee function/method invocation",
    RelType.REFERENCES: (
        "Referrer -> callable named as a VALUE, not invoked (passed as an argument, held in a "
        "dispatch table, handed to a decorator). Use it to find who registers a handler; do NOT "
        "read it as execution the way CALLS is read."
    ),
    RelType.IMPORTS: "Module/entity -> imported dependency (has optional type_only=true for TYPE_CHECKING/import type)",
    RelType.USES_TYPE: "Callable -> type referenced in parameter/return annotations (auto-extracted from signatures)",
    RelType.OVERRIDES: "Method -> parent method it overrides",
    RelType.READS_ENV: "Entity -> EnvVar it reads (EnvVar is GLOBAL: uid 'env/NAME', project_name '_global')",
    RelType.REFERENCES_FILE: "Entity -> ResourceFile it reads/writes (project-scoped, uid '{project}:res/{path}')",
    RelType.FEEDS: (
        "Pipeline model -> BI table it produces the data for (dbt model -> Power BI table). "
        "The one edge that crosses the warehouse boundary, so blast_radius on a dbt model "
        "reaches the reports built on it. Written at monorepo level by matching a table's "
        "warehouse object against a model's name, case-folded; an ambiguous match writes no "
        "edge and leaves an ExternalSymbol stub with confidence 'ambiguous' instead."
    ),
    RelType.DEPENDS_ON: (
        "Project -> project dependency (monorepo), OR Project -> ExternalPackage carrying the "
        "manifest-declared version (edge property 'version'; absent when the manifest does not "
        "name that package). Match the target label — the two shapes share the type."
    ),
    RelType.DOCUMENTS: "Doc section/Note -> code entity it documents (or Note anchor)",
    RelType.SIMILAR_TO: "Entity -> semantically similar entity (embedding cosine)",
    RelType.HANDLES_ROUTE: (
        "RESERVED, never written. Use the decorator_name/decorator_arg properties instead: "
        "a route handler is a Callable whose decorator_name ends in .get/.post/.route and "
        "whose decorator_arg is the path."
    ),
    RelType.HANDLES_EVENT: "RESERVED, never written. See HANDLES_ROUTE — same decorator_arg approach.",
    RelType.REGISTERED_BY: "Entity -> factory/registry that registers it (pattern-detected)",
    RelType.INJECTED_INTO: (
        "RESERVED, never written. Constructor injection is modelled as a field: "
        "(class)-[:DEFINES]->(field)-[:USES_TYPE]->(dependency)."
    ),
    RelType.TESTS: "Test function -> entity it tests (pattern-detected)",
    RelType.HANDLES_COMMAND: (
        "RESERVED, never written. A CLI handler is a Callable whose decorator_name ends in "
        ".command and whose decorator_arg is the command name."
    ),
    RelType.EXPORTS: "Module -> entity listed in __all__ (pattern-detected)",
    RelType.LINKS_TO: "Note -> Note/DocSection it [[wikilinks]] to",
    RelType.DERIVED_FROM: "Note -> Note it was merged/promoted/summarized from (dream-mode provenance)",
    RelType.SUPERSEDES: "Note -> Note it replaces (dream-mode contradiction resolution)",
    RelType.CONTRADICTS: "Note <-> Note it disagrees with, unresolved (symmetric, from frontmatter)",
    RelType.CO_CHANGES_WITH: "Module -> Module frequently committed together (git history, `count` property)",
}

# ---------------------------------------------------------------------------
# Cypher examples (cookbook for agents)
# ---------------------------------------------------------------------------

CYPHER_EXAMPLES: list[dict[str, str]] = [
    {
        "description": "Find all methods defined by a class",
        "query": "MATCH (c:TypeDef {name: $name})-[:DEFINES]->(m:Callable) RETURN m.name, m.signature, m.kind",
    },
    {
        "description": "Find callers of a function",
        "query": (
            "MATCH (caller)-[:CALLS]->(f:Callable {name: $name}) "
            "RETURN caller.name, caller.qualified_name, caller.file_path"
        ),
    },
    {
        "description": "Callers including a worktree overlay's edges (OVL_ types carry the overlay in r.view)",
        "query": (
            "MATCH (caller)-[r:CALLS|OVL_CALLS]->(f:Callable {name: $name}) "
            "RETURN caller.uid, type(r) AS rel, r.view AS overlay"
        ),
    },
    {
        "description": "Class inheritance chain (ancestors)",
        "query": "MATCH (c:TypeDef {name: $name})-[:INHERITS*]->(base:TypeDef) RETURN base.name, base.qualified_name",
    },
    {
        "description": "Module imports (internal and external)",
        "query": (
            "MATCH (m:Module {name: $name})-[:IMPORTS]->(dep) "
            f"RETURN dep.name, dep.qualified_name, {primary_label_expr('dep')} AS type"
        ),
    },
    {
        "description": "Tests covering an entity",
        "query": "MATCH (t)-[:TESTS]->(target {name: $name}) RETURN t.name, t.qualified_name, t.file_path",
    },
    {
        "description": "All entities in a file",
        "query": (
            "MATCH (n) WHERE n.file_path = $path "
            f"RETURN n.name, n.qualified_name, {primary_label_expr('n')} AS label, n.kind ORDER BY n.line_start"
        ),
    },
    {
        "description": "Find type-only (TYPE_CHECKING) imports for a module",
        "query": (
            "MATCH (m:Module {name: $name})-[r:IMPORTS]->(dep) "
            "WHERE r.type_only = true "
            f"RETURN dep.name, dep.qualified_name, {primary_label_expr('dep')} AS type"
        ),
    },
    {
        "description": "Find types used by a function (annotation references)",
        "query": (
            f"MATCH (f:Callable {{name: $name}})-[:USES_TYPE]->(t) "
            f"RETURN t.name, t.qualified_name, {primary_label_expr('t')} AS label"
        ),
    },
    {
        "description": "Runtime-only imports (exclude type-only)",
        "query": (
            "MATCH (m:Module {name: $name})-[r:IMPORTS]->(dep) "
            "WHERE r.type_only IS NULL "
            "RETURN dep.name, dep.qualified_name"
        ),
    },
]

# ---------------------------------------------------------------------------
# Usage guide content
# ---------------------------------------------------------------------------

_USAGE_GUIDE: dict[str, str] = {
    "": (
        "# Code Atlas Quick Start\n"
        "\n"
        "**Find by name:** `get_node(name)` -> `get_context(uid)` to expand.\n"
        "**Search by meaning:** `hybrid_search(query)` — fuses graph, BM25, and vector.\n"
        "**Custom traversal:** `schema_info` for schema + examples -> "
        "`validate_cypher(query)` to check -> `cypher_query(query)` to run.\n"
        "**Explore project:** `index_status` for entity counts, `list_projects` for dependencies.\n"
        "\n"
        "hybrid_search is the default — it auto-adjusts weights based on query shape. "
        "Use get_node when you know an exact entity name. "
        "Use cypher_query for structural traversals (callers, inheritance, imports). "
        "Always call validate_cypher before cypher_query to catch errors early."
    ),
    "searching": (
        "# Search Strategy\n"
        "\n"
        "**hybrid_search** (default): Fuses graph name-matching, BM25 keyword, and vector "
        "semantic search via RRF. Auto-boosts channels by query shape.\n"
        "**text_search**: BM25 only. Use for exact keyword/phrase matching. "
        "Supports field-specific queries (name:Foo, docstring:auth).\n"
        "**vector_search**: Semantic only. Use when looking for conceptually similar code "
        "without knowing exact names.\n"
        "\n"
        "Scope filtering: pass `scope='project-name'` to restrict to one project. "
        "Label filtering: pass `label='Callable'` to text/vector search.\n"
        "Weight overrides: `weights='{\"vector\": 2.0}'` in hybrid_search.\n"
        "Exclude toggles: hybrid_search excludes tests/stubs/generated by default. "
        "Set `exclude_tests=false` to include test entities (needed to find tests for a function).\n"
        "Detail parameter: all search tools accept `detail='full'` to include source code, "
        "full docstrings, and caller/callee counts in results — avoids a separate get_context call."
    ),
    "cypher": (
        "# Cypher Query Guide\n"
        "\n"
        "**UID format:** `{project_name}:{qualified_name}` — qualified_name mirrors the "
        "source tree path (e.g., `myproj:src.mypackage.module.MyClass`). "
        "Use get_node to discover actual UIDs before writing Cypher with uid filters.\n"
        "**Labels:** Project, Package, Module, TypeDef, Callable, Value, DocFile, DocSection, Note, "
        "ExternalPackage, ExternalSymbol. Common mistakes: Function→Callable, Class→TypeDef.\n"
        "**Note vault:** frontmatter-triggered vault/memory files — uid `{project}:note:{slug}`, "
        "`kind` in draft|note|decision. Wikilinks/derived_from/supersedes resolve to LINKS_TO/DERIVED_FROM/"
        "SUPERSEDES edges; explicit `anchors:` resolve to DOCUMENTS edges onto code entities.\n"
        "**Frontmatter:** stored as one map property, not flattened keys — match nested keys directly, "
        "e.g. `MATCH (n:Note) WHERE n.frontmatter.metadata.type = 'feedback'` or "
        "`WHERE 'sre' IN n.frontmatter.audience`. Present on Note, DocFile and DocSection. Keys a Note "
        "consumes (id, kind, tags, derived_from, supersedes, contradicts, anchors) are NOT in the map — "
        "use n.kind / n.tags / the edges instead.\n"
        "**dbt:** models/snapshots are TypeDef `kind` in dbt_model|dbt_snapshot, uid "
        "`{project}:dbt.model.{name}`; sources are TypeDef `dbt_source` named `{source}.{table}`; "
        "macros are Callable `dbt_macro` at `{project}:dbt.macro.{name}`. `ref()`/`source()` become "
        "USES_TYPE, macro calls become CALLS, and a schema.yml `description:` is a DocSection "
        "linked by DOCUMENTS rather than a property on the model.\n"
        "**Relationships:** Always directed. Check schema_info for full list.\n"
        "**Common patterns:**\n"
        "- `MATCH (n:Callable {name: $name})` — find by name\n"
        "- `MATCH (a)-[:CALLS]->(b)` — call graph traversal\n"
        "- `MATCH path = (a)-[:INHERITS*]->(b)` — variable-length for hierarchies\n"
        "\n"
        "**Worktrees:** a linked worktree may be indexed as an *overlay* on its main checkout — its "
        "project holds only the files it changed, and edges it adds onto main's nodes are typed "
        "`OVL_<type>` (`OVL_CALLS`, ...) with a `view` property. cypher_query reads the physical graph: "
        "rows this session's checkout does not see come back marked `_atlas_hidden`, and aggregates count "
        "every copy. To answer for this checkout only, write `CALLS|OVL_CALLS` and filter with the "
        "`overlay.where_idiom` from schema_info (the `$atlas_*` parameters are always bound).\n"
        "\n"
        "LIMIT is auto-appended (default 20, max 100). Write ops are rejected. "
        "Use $params for values — don't interpolate strings into Cypher."
    ),
    "navigation": (
        "# Navigation Guide\n"
        "\n"
        "**get_node** cascade: exact uid -> exact name -> suffix (.Name) -> prefix (Name.) "
        "-> contains. First match wins. Pass `label` to filter by type.\n"
        "**get_context** expands a uid into: parent, siblings, callers, callees, docs. "
        "Toggle sections with `include_hierarchy`, `include_calls`, `include_docs`. "
        "`call_depth` (1-3) controls CALLS traversal hops.\n"
        "\n"
        "Workflow: get_node to find -> pick uid from results -> get_context to explore.\n"
        "\n"
        "**Mixed uids in a worktree:** in a session on a worktree indexed as an overlay, results mix "
        "`{worktree}:...` uids (files it changed) with `{main}:...` uids (files it left alone). Both are "
        "valid inputs to every tool; a main uid of a file the worktree changed answers as the worktree's "
        "copy (`translated_from` says so). Every answer's `checkout` names what it answered for."
    ),
    "patterns": (
        "# Pattern-Detected Relationships\n"
        "\n"
        "Code Atlas detects cross-cutting patterns and creates typed edges:\n"
        "- **TESTS**: test function -> entity under test (pytest naming conventions)\n"
        "- **HANDLES_ROUTE**: handler -> HTTP route (Flask/FastAPI/Django decorators)\n"
        "- **HANDLES_EVENT**: handler -> event type (event-driven frameworks)\n"
        "- **HANDLES_COMMAND**: handler -> CLI/bot command\n"
        "- **INJECTED_INTO**: dependency -> class it's injected into (DI frameworks)\n"
        "- **REGISTERED_BY**: entity -> factory/registry that registers it\n"
        "\n"
        "Query these like any relationship: "
        "`MATCH (t)-[:TESTS]->(target {name: 'MyClass'}) RETURN t`"
    ),
    "guidelines": (
        "# Repository Guidelines\n"
        "\n"
        "For best results when your codebase is indexed by Code Atlas:\n"
        "- **First-line doc comments** on public functions/classes — embedded for vector search\n"
        "- **Type annotations** on signatures — create USES_TYPE edges, improve search quality\n"
        "- **Named imports** (not wildcards) — each creates an IMPORTS edge for graph analysis\n"
        "- **Focused modules** (one concept per file) — clean graph neighborhoods, efficient delta detection\n"
        "- **Descriptive names** consistently — graph and BM25 search tokenize on name boundaries\n"
        "- **Standard decorators** for routes, commands, tests — pattern detectors create typed edges\n"
        "- **Explicit inheritance** (`class Foo(Bar)`) — parser extracts INHERITS edges\n"
        "- **`.atlasignore`** to exclude generated/vendored code — reduces graph noise\n"
        "- **File-level doc comments** at file top — embedded for module-level vector search\n"
        "- **Small functions** — each is a separately searchable, delta-tracked entity\n"
        "- **Test naming** mirrors source (`test_graph_search_*` → `graph_search`) — enables TESTS edges\n"
        "\n"
        "Full reference with code examples: wiki/guides/repo-guidelines.md"
    ),
}

# ---------------------------------------------------------------------------
# Validation types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationIssue:
    level: str  # "error" | "warning" | "info"
    message: str


# ---------------------------------------------------------------------------
# Static Cypher validation
# ---------------------------------------------------------------------------

_WRITE_KEYWORDS = re.compile(
    r"\b(CREATE|DELETE|SET|MERGE|REMOVE|DROP|DETACH)\b",
    re.IGNORECASE,
)

# Everything whose contents are not code. One alternation, so whichever opens first wins:
# a quote inside a comment opens no string, and "//" inside a string opens no comment.
# Adjacent backticked parts are one name to Memgraph.
_NON_CODE_RE = re.compile(
    r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|(?P<ident>(?:`[^`]*`)+)|/\*.*?\*/|//[^\r\n]*""",
    re.DOTALL,
)
_UNTERMINATED_RE = re.compile(r"""['"`]|/\*""")
_BARE_CR_RE = re.compile(r"\r(?!\n)")
# "5SET" is two tokens to Cypher but one word to \b.
_NUMBER_THEN_WORD_RE = re.compile(r"(?<!\w)(0x[0-9a-f]+|\d+(?:e[+-]?\d+)?)(?=[a-z_])", re.IGNORECASE)

_READ_CLAUSE_RE = re.compile(r"\s*(MATCH|OPTIONAL|UNWIND|WITH|RETURN|CALL|USING|SHOW|EXPLAIN|PROFILE)\b", re.IGNORECASE)
_LOAD_RE = re.compile(r"\bLOAD\s+(CSV|JSONL|PARQUET)\b", re.IGNORECASE)
# Every query-module procedure and function is called as a dotted name and "(".
_MODULE_CALL_RE = re.compile(r"(\w+(?:\s*\.\s*\w+)+)\s*\(")
# CALL `mg.load_all`() works too: one quoted name with the dot inside, blanked to "_".
_QUOTED_CALL_RE = re.compile(r"\bCALL\s+_\s*\(", re.IGNORECASE)

# An allowlist because query modules have side effects without any write keyword:
# mg.create_module_file puts code on the server, and the functions xml_module.parse and
# llm.complete read server files and call URLs from a plain RETURN.
# vector_search.search is deliberately absent: Memgraph 3.15 segfaults on a query vector
# shorter than the index, and a literal here cannot be checked first. The vector_search
# tool checks it (VectorDimensionError) and is the way in.
_READ_PROCEDURES = frozenset(
    {
        "betweenness_centrality.get",
        "community_detection.get",
        "leiden_community_detection.get",
        "mg.functions",
        "mg.procedures",
        "pagerank.get",
        "text_search.aggregate",
        "text_search.regex_search",
        "text_search.search",
        "text_search.search_all",
        "vector_search.show_index_info",
        "weakly_connected_components.get",
    }
)
_READ_FUNCTIONS = frozenset(
    {
        "collections.avg",
        "collections.contains",
        "collections.contains_all",
        "collections.flatten",
        "collections.frequencies_as_map",
        "collections.intersection",
        "collections.max",
        "collections.min",
        "collections.pairs",
        "collections.sort",
        "collections.sum",
        "collections.to_set",
        "collections.union",
        "label.exists",
        "map.from_lists",
        "map.from_pairs",
        "node.degree_in",
        "node.degree_out",
        "path.elements",
        "point.distance",
        "point.withinbbox",
        "text.distance",
        "text.indexof",
        "text.replace",
        "vector_search.cosine_similarity",
    }
)


def find_write_operation(query: str) -> str | None:  # noqa: PLR0911
    """Why *query* is not a plain read, or ``None`` if it is one.

    The only thing between an agent's Cypher and a read-write session, so anything it
    does not recognise is refused. Memgraph does not enforce the driver's read access mode.
    """
    # To Memgraph a "//" line ending in a bare CR is not a comment, so its text is live code;
    # some such queries crash 3.12.0 outright.
    if _BARE_CR_RE.search(query):
        return "A carriage return must be followed by a newline."
    code = _NON_CODE_RE.sub(lambda m: " _ " if m["ident"] else " ", query)
    if _UNTERMINATED_RE.search(code):
        return "Unterminated string, quoted identifier or comment."
    # Memgraph's whitespace and letters are not Python's: U+180E separates tokens there, not in \s.
    if not code.isascii():
        return "Non-ASCII characters are only allowed in strings, comments and `quoted` names."
    code = _NUMBER_THEN_WORD_RE.sub(r"\1 ", code)

    if _WRITE_KEYWORDS.search(code):
        return "Write operations (CREATE/DELETE/SET/MERGE/REMOVE/DROP/DETACH) are not allowed via MCP."
    if _LOAD_RE.search(code):
        return "LOAD is not allowed via MCP: it reads files and URLs from the database server."
    if not _READ_CLAUSE_RE.match(code):
        return "Only read queries are allowed via MCP; start with MATCH, OPTIONAL MATCH, UNWIND, WITH, RETURN or CALL."
    if _QUOTED_CALL_RE.search(code):
        return "Procedure names must not be quoted."
    for match in _MODULE_CALL_RE.finditer(code):
        name = "".join(match[1].split())
        if name.lower() not in _READ_PROCEDURES | _READ_FUNCTIONS:
            return (
                f"'{name}' is not on the list of read-only procedures and functions allowed via MCP. "
                f"Procedures: {', '.join(sorted(_READ_PROCEDURES))}."
            )
    return None


_RETURN_RE = re.compile(r"\bRETURN\b", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\bLIMIT\s+\d+", re.IGNORECASE)

# Common label mistakes → correct label (supplements fuzzy matching)
_LABEL_ALIASES: dict[str, str] = {
    "Function": "Callable",
    "Method": "Callable",
    "Class": "TypeDef",
    "Interface": "TypeDef",
    "Enum": "TypeDef",
    "Constant": "Value",
    "Variable": "Value",
    "File": "Module",
    "Doc": "DocSection",
    "Dependency": "ExternalPackage",
}

# Relationship refs live inside [...] (e.g. the bound-variable form [r:IMPORTS])
# and must not be mistaken for node labels. Strip bracketed segments before
# scanning for :Label node labels.
_BRACKET_RE = re.compile(r"\[[^\]]*\]")
# Regex to extract node labels from :Label patterns in Cypher
_LABEL_REF_RE = re.compile(r":([A-Z][A-Za-z_]+)")

# Regex to extract relationship types from [:REL_TYPE] patterns
_REL_REF_RE = re.compile(r"\[:([A-Z_]+(?:\*[0-9.]*)?)\]")


def _extract_rel_type(match_str: str) -> str:
    """Strip variable-length suffixes like *1..3 from relationship type."""
    return match_str.split("*", maxsplit=1)[0]


def _check_balanced_brackets(query: str) -> list[ValidationIssue]:
    """Check that parentheses, brackets, and braces are balanced (ignoring strings)."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    issues: list[ValidationIssue] = []
    stack: list[str] = []
    in_string = False
    string_char = ""
    escape_next = False
    for char in query:
        if in_string:
            if escape_next:
                escape_next = False
            elif char == "\\":
                escape_next = True
            elif char == string_char:
                in_string = False
            continue
        if char in ("'", '"'):
            in_string = True
            string_char = char
            continue
        if char in pairs:
            stack.append(pairs[char])
        elif char in pairs.values():
            if not stack or stack[-1] != char:
                issues.append(ValidationIssue("error", f"Unbalanced '{char}' in query."))
                return issues
            stack.pop()
    if stack:
        expected = stack[-1]
        issues.append(ValidationIssue("error", f"Unbalanced brackets — expected closing '{expected}'."))
    return issues


def validate_cypher_static(query: str) -> list[ValidationIssue]:
    """Validate a Cypher query statically without database access.

    Checks:
    - Anything cypher_query would refuse as not a plain read
    - Balanced parentheses, brackets, braces
    - RETURN clause present
    - Labels vs NodeLabel enum (with close-match suggestions)
    - Relationship types vs RelType enum
    - LIMIT clause present
    """
    issues: list[ValidationIssue] = []

    if reason := find_write_operation(query):
        issues.append(ValidationIssue("error", reason))

    issues.extend(_check_balanced_brackets(query))

    if not _RETURN_RE.search(query):
        issues.append(ValidationIssue("warning", "Query has no RETURN clause — results may be empty."))

    label_scan = _BRACKET_RE.sub(" ", query)
    for match in _LABEL_REF_RE.finditer(label_scan):
        label = match.group(1)
        if label not in _LABEL_NAMES:
            # Check explicit aliases first, then fuzzy match
            alias = _LABEL_ALIASES.get(label)
            if alias:
                suggestion = f" Did you mean '{alias}'?"
            else:
                close = get_close_matches(label, list(_LABEL_NAMES), n=1, cutoff=0.6)
                suggestion = f" Did you mean '{close[0]}'?" if close else ""
            issues.append(ValidationIssue("error", f"Unknown label '{label}'.{suggestion}"))

    for match in _REL_REF_RE.finditer(query):
        rel_raw = _extract_rel_type(match.group(1))
        # A worktree overlay's edge keeps its base type under the OVL_ prefix (ADR-0057).
        if rel_raw and base_type(rel_raw) not in _REL_NAMES:
            close = get_close_matches(rel_raw, list(_REL_NAMES), n=1, cutoff=0.6)
            suggestion = f" Did you mean '{close[0]}'?" if close else ""
            issues.append(ValidationIssue("error", f"Unknown relationship type '{rel_raw}'.{suggestion}"))

    if not _LIMIT_RE.search(query):
        issues.append(ValidationIssue("info", "No LIMIT clause — the server will auto-append LIMIT 20."))

    return issues


# ---------------------------------------------------------------------------
# EXPLAIN-based validation (requires DB)
# ---------------------------------------------------------------------------


async def validate_cypher_explain(
    graph: GraphClient, query: str, params: dict[str, Any] | None = None
) -> ValidationIssue | None:
    """Run EXPLAIN on a query to catch syntax errors the static check misses.

    Returns a ValidationIssue on failure, or None if the query is valid.
    Gracefully returns None if the DB is unreachable, and never sends a query
    ``validate_cypher_static`` refuses: parsing alone can crash Memgraph.
    *params* are the ones ``cypher_query`` would bind (the view's ``$atlas_*``).
    """
    if find_write_operation(query):
        return None
    try:
        await graph.execute(f"EXPLAIN {query}", params)
    except Exception as exc:
        msg = str(exc)
        # Filter out connection errors — those aren't query problems
        if "connection" in msg.lower() or "refused" in msg.lower():
            return None
        return ValidationIssue("error", f"EXPLAIN failed: {msg}")
    return None


# ---------------------------------------------------------------------------
# Search strategy planner
# ---------------------------------------------------------------------------

# Patterns for identifying structural / relationship questions
_STRUCTURAL_PATTERNS = re.compile(
    r"\b(call(?:s|ed|er|ing)|inherit|base|parent|child|import|depend|override|implement|test(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)

_DOC_PATTERNS = re.compile(
    r"\b(doc(?:s|umentation|string)?|readme|adr|explained|description)\b",
    re.IGNORECASE,
)

# Why/decision/gotcha-shaped questions — rationale and context, not structure
# or plain docs. Checked before _STRUCTURAL_PATTERNS: "why does the test call
# the base class" is asking for rationale, not a CALLS/INHERITS traversal,
# even though it contains structural keywords too.
_KNOWLEDGE_PATTERNS = re.compile(
    r"\b(why|decisions?|gotchas?|rationale|trade-?offs?|motivation|learn(?:s|ed|t|ing)?|lessons?)\b",
    re.IGNORECASE,
)


def plan_strategy(question: str) -> dict[str, Any]:
    """Analyze a question and recommend which search tool to use.

    Returns a dict with recommended_tool, params, explanation, and alternatives.
    """
    stripped = question.strip()
    weights = analyze_query(stripped)

    # Check for why/decision/gotcha-shaped questions first (see _KNOWLEDGE_PATTERNS)
    if _KNOWLEDGE_PATTERNS.search(stripped):
        return {
            "recommended_tool": "hybrid_search",
            "params": {
                "mode": "knowledge",
            },
            "explanation": "Why/decision/gotcha-shaped question — knowledge-vault search "
            "(notes, ADRs, gotchas) ranked above code.",
            "alternatives": [
                "hybrid_search with mode='blended' — if you also want code ranked equally",
                "cypher_query — for structural traversals (callers, inheritance)",
            ],
        }

    # Check if it's a structural/relationship question
    if _STRUCTURAL_PATTERNS.search(stripped):
        # Identify the relevant relationship type
        rel_hint = ""
        lower = stripped.lower()
        if "call" in lower:
            rel_hint = "CALLS"
        elif "inherit" in lower or "base" in lower or "parent" in lower:
            rel_hint = "INHERITS"
        elif "import" in lower:
            rel_hint = "IMPORTS"
        elif "depend" in lower:
            rel_hint = "DEPENDS_ON"
        elif "override" in lower:
            rel_hint = "OVERRIDES"
        elif "implement" in lower:
            rel_hint = "IMPLEMENTS"
        elif "test" in lower:
            rel_hint = "TESTS"

        explanation = "Structural/relationship question — Cypher traversal is most precise."
        if rel_hint:
            explanation += f" Relevant relationship: {rel_hint}."

        return {
            "recommended_tool": "cypher_query",
            "params": {},
            "explanation": explanation,
            "alternatives": [
                "hybrid_search — if you don't know exact names yet",
                "get_context — if you have a uid and want callers/callees",
            ],
        }

    # Check for documentation questions
    if _DOC_PATTERNS.search(stripped):
        return {
            "recommended_tool": "hybrid_search",
            "params": {
                "search_types": "bm25,vector",
                "weights": '{"bm25": 1.5, "vector": 2.0}',
            },
            "explanation": "Documentation question — vector + BM25 search across doc entities.",
            "alternatives": [
                "text_search with label='DocSection' — for exact keyword matching in docs",
            ],
        }

    # Identifier-like queries → get_node
    is_identifier = weights.get("graph", 0) >= 2.0

    if is_identifier:
        return {
            "recommended_tool": "get_node",
            "params": {},
            "explanation": "Identifier-like query — direct name lookup is fastest.",
            "alternatives": [
                "hybrid_search — if get_node returns too many or zero results",
            ],
        }

    # Fall through to hybrid_search
    weight_json = "{" + ", ".join(f'"{k}": {v}' for k, v in sorted(weights.items())) + "}"
    return {
        "recommended_tool": "hybrid_search",
        "params": {
            "weights": weight_json,
        },
        "explanation": "Natural language query — hybrid search with auto-adjusted weights.",
        "alternatives": [
            "get_node — if you know an exact entity name",
            "cypher_query — for structural traversals (callers, inheritance)",
        ],
    }


# ---------------------------------------------------------------------------
# Usage guide accessor
# ---------------------------------------------------------------------------


def get_guide(topic: str = "") -> dict[str, Any]:
    """Return a usage guide for the given topic.

    Valid topics: '', 'searching', 'cypher', 'navigation', 'patterns'.
    Returns ``{"topic": ..., "guide": ..., "available_topics": [...]}``
    """
    key = topic.strip().lower()
    available = sorted(t for t in _USAGE_GUIDE if t)

    if key not in _USAGE_GUIDE:
        return {
            "topic": key,
            "guide": f"Unknown topic '{key}'. Available topics: {', '.join(available)}",
            "available_topics": available,
        }

    return {
        "topic": key or "quickstart",
        "guide": _USAGE_GUIDE[key],
        "available_topics": available,
    }


# ---------------------------------------------------------------------------
# Import-time validation — ensure schema enums are fully covered
# ---------------------------------------------------------------------------


def _validate_subagent_completeness() -> None:
    """Verify all RelType values have entries in _RELATIONSHIP_SUMMARY."""
    all_rels = {r.value for r in RelType}
    summary_rels = set(_RELATIONSHIP_SUMMARY.keys())
    missing = all_rels - summary_rels
    if missing:
        raise RuntimeError(f"RelType values missing from _RELATIONSHIP_SUMMARY: {missing}")
    extra = summary_rels - all_rels
    if extra:
        raise RuntimeError(f"Extra keys in _RELATIONSHIP_SUMMARY not in RelType: {extra}")


_validate_subagent_completeness()
