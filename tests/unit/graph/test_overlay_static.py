"""Static guards for the overlay query form (ADR-0057 Decision 2, tests T9 and T14).

Layer A reads the source: every relationship pattern the Cypher-building modules write is
found, classified as typed or untyped, and checked against ``overlay_patterns.toml``.
Layer B renders the queries: every view-taking ``GraphBackend`` read is called against a
recording ``execute`` and the text it would send is checked.

Both layers carry the same ratchet, ``[[not_yet_view_aware]]``: a function on it has a
``view`` parameter but does not yet build its query from the view, so the view rules skip
it. Converting a read means taking it off the list; an empty list is the end state.
"""

from __future__ import annotations

import ast
import functools
import inspect
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import code_atlas
from code_atlas.graph.client import _VIEW_PRELUDE, GraphClient
from code_atlas.graph.protocol import View
from code_atlas.settings import AtlasSettings

SRC = Path(code_atlas.__file__).parent
ALLOWLIST = tomllib.loads((Path(__file__).parent / "overlay_patterns.toml").read_text(encoding="utf-8"))

# The modules that build Memgraph Cypher by hand, plus dream.py, whose reads take a view
# (plan PR5): it must reach the graph only through GraphBackend methods, and a pattern
# written there would be found. search/guidance.py holds examples for agents,
# backends/sqlite_graph.py is SQL, and indexing/ is the write side.
SCANNED = ("graph/client.py", "server/analysis.py", "server/mcp.py", "hooks.py", "dream.py")

# ---------------------------------------------------------------------------
# Layer A: the source scan
# ---------------------------------------------------------------------------

# A placeholder is rendered as \x00<index>\x01 while scanning, so brackets inside an
# interpolated expression (``{x[0]}``) never unbalance the bracket counter.
_OPEN, _CLOSE = "\x00", "\x01"
_PLACEHOLDER = re.compile(f"{_OPEN}(\\d+){_CLOSE}")
_BARE_ARROW = re.compile(r"\)\s*(<--|-->|--)\s*\(")
_TYPE_TEST = re.compile(r"type\(\s*\w+\s*\)\s*(?:=|<>|IN\b|STARTS\s+WITH\b)", re.IGNORECASE)
_TYPED_BODY = re.compile(r"^\s*[A-Za-z_]?\w*\s*:")
_VIEW_HELPERS = ("view_types(", "view_type_list(")


@dataclass(frozen=True)
class Site:
    file: str
    function: str
    kind: str  # "untyped", "typed" or "type_test"
    pattern: str  # whitespace-normalised, placeholders rendered as {expr}
    via_view: bool  # the type text comes from view_types()/view_type_list()
    # The whole string the pattern was found in, whitespace-normalised: what a `requires`
    # clause is checked against. Not part of the site's identity.
    query: str = field(default="", compare=False)


@dataclass(frozen=True)
class _Text:
    text: str
    exprs: tuple[str, ...]
    function: str  # the outermost enclosing def, "Class.method" or "function"; "" at module level


def _render(node: ast.Constant | ast.JoinedStr) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, ast.Constant):
        return str(node.value), ()
    parts: list[str] = []
    exprs: list[str] = []
    for value in node.values:
        if isinstance(value, ast.Constant):
            parts.append(str(value.value))
        else:
            assert isinstance(value, ast.FormattedValue)
            parts.append(f"{_OPEN}{len(exprs)}{_CLOSE}")
            exprs.append(ast.unparse(value.value))
    return "".join(parts), tuple(exprs)


_LOG_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical"})


def _prose(tree: ast.Module) -> set[int]:
    """Strings that are never sent to the database: docstrings and log-call arguments."""
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _LOG_METHODS
            and ast.unparse(node.func.value) in {"logger", "log", "logging"}
        ):
            ids.update(id(arg) for arg in node.args)
    return ids


def _texts(tree: ast.Module) -> list[_Text]:
    """Every string in the module with its outermost enclosing function. A JoinedStr is one
    text; its literal parts are not visited again, but strings nested inside its
    interpolated expressions are (``{expand(f'*BFS ..{n}')}``)."""
    skip = _prose(tree)
    out: list[_Text] = []

    def visit(node: ast.AST, scope: str, cls: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not scope:
            scope = f"{cls}.{node.name}" if cls else node.name
        elif isinstance(node, ast.ClassDef) and not scope:
            cls = node.name
        if isinstance(node, ast.JoinedStr) or (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            if id(node) not in skip:
                text, exprs = _render(node)
                out.append(_Text(text, exprs, scope))
            if isinstance(node, ast.JoinedStr):
                for value in node.values:
                    if isinstance(value, ast.FormattedValue):
                        visit(value.value, scope, cls)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, scope, cls)

    visit(tree, "", "")
    return out


def _balanced(text: str, start: int, open_: str, close: str) -> int:
    """Index just past the bracket closing the one at *start*, or -1."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_:
            depth += 1
        elif text[i] == close:
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _node_before(text: str, end: int) -> str:
    """The ``(...)`` node pattern ending at *end* (exclusive), or "" when there is none."""
    i = end - 1
    while i >= 0 and text[i].isspace():
        i -= 1
    if i < 0 or text[i] != ")":
        return ""
    depth = 0
    for j in range(i, -1, -1):
        if text[j] == ")":
            depth += 1
        elif text[j] == "(":
            depth -= 1
            if depth == 0:
                return text[j : i + 1]
    return ""


def _node_after(text: str, start: int) -> str:
    i = start
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or text[i] != "(":
        return ""
    end = _balanced(text, i, "(", ")")
    return text[i:end] if end > 0 else ""


def _show(fragment: str, exprs: tuple[str, ...]) -> str:
    shown = _PLACEHOLDER.sub(lambda m: "{" + exprs[int(m.group(1))] + "}", fragment)
    return " ".join(shown.split())


# The overlay-aware type tests that need no helper: the ADR's edge predicate, and its
# per-type lambda form ``type(r) IN [t, 'OVL_' + t]``.
_OVERLAY_TYPE_TEST = re.compile(r"^\s*(?:'OVL_'|\[\s*(\w+)\s*,\s*'OVL_'\s*\+\s*\1\s*\])")


def _view_routed(type_expr: str, exprs: tuple[str, ...], view_locals: set[str]) -> bool:
    """True when the type expression is interpolations only, each from a view helper (or a
    local assigned from one) -- so it names no type of its own beside them."""
    found = [exprs[int(m.group(1))] for m in _PLACEHOLDER.finditer(type_expr)]
    own = re.sub(r"[\s|]", "", _PLACEHOLDER.sub("", type_expr))
    return bool(found) and not own and all(e.startswith(_VIEW_HELPERS) or e in view_locals for e in found)


def _relationships(t: _Text, view_locals: set[str]) -> list[tuple[str, str, bool]]:
    """``(kind, pattern, via_view)`` for every relationship pattern and type test in *t*."""
    text, found = t.text, []
    for m in re.finditer(r"<?-\[", text):
        bracket = m.end() - 1
        close = _balanced(text, bracket, "[", "]")
        if close < 0:
            # The pattern is split across concatenated strings, so its type cannot be read here.
            found.append(("untyped", _show(_node_before(text, m.start()) + text[m.start() :], t.exprs), False))
            continue
        if not text.startswith("-", close):
            continue
        right = close + (2 if text.startswith("->", close) else 1)
        body = text[bracket + 1 : close - 1]
        pattern = _show(_node_before(text, m.start()) + text[m.start() : right] + _node_after(text, right), t.exprs)
        if not _TYPED_BODY.match(body):
            found.append(("untyped", pattern, False))
            continue
        # The type expression runs to the first space, quantifier or property map: `:A|B *..3 {x: 1}`.
        type_expr = re.split(r"[\s*{]", body.split(":", 1)[1].lstrip(), maxsplit=1)[0]
        found.append(("typed", pattern, _view_routed(type_expr, t.exprs, view_locals)))
    for m in _BARE_ARROW.finditer(text):
        pattern = _node_before(text, m.start() + 1) + m.group(1) + _node_after(text, m.end() - 1)
        found.append(("untyped", _show(pattern, t.exprs), False))
    for m in _TYPE_TEST.finditer(text):
        operand = text[m.end() :].split("\n", 1)[0][:200]
        first = operand.split(maxsplit=1)[0] if operand.strip() else ""
        routed = bool(_OVERLAY_TYPE_TEST.match(operand)) or _view_routed(first, t.exprs, view_locals)
        found.append(("type_test", _show(m.group(0) + operand, t.exprs), routed))
    return found


def _view_aware_functions(tree: ast.Module) -> dict[str, set[str]]:
    """Outermost functions taking a ``view`` parameter -> names their body assigns from a view helper."""
    out: dict[str, set[str]] = {}

    def defs(body: list[ast.stmt], cls: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef) and not cls:
                defs(node.body, node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = node.args
                if any(p.arg == "view" for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)):
                    out[f"{cls}.{node.name}" if cls else node.name] = {
                        target.id
                        for sub in ast.walk(node)
                        if isinstance(sub, ast.Assign) and ast.unparse(sub.value).startswith(_VIEW_HELPERS)
                        for target in sub.targets
                        if isinstance(target, ast.Name)
                    }

    defs(tree.body, "")
    return out


@functools.cache
def _parse(rel: str) -> ast.Module:
    return ast.parse((SRC / rel).read_text(encoding="utf-8"))


@functools.cache
def scan_sites() -> tuple[list[Site], dict[tuple[str, str], int]]:
    """Every relationship site in the scanned modules, and ``DETACH DELETE`` counts per function."""
    sites: list[Site] = []
    detach: dict[tuple[str, str], int] = {}
    for rel in SCANNED:
        tree = _parse(rel)
        view_locals = _view_aware_functions(tree)
        for t in _texts(tree):
            locals_ = view_locals.get(t.function, set())
            query = _show(t.text, t.exprs)
            sites.extend(Site(rel, t.function, k, p, v, query) for k, p, v in _relationships(t, locals_))
            n = len(re.findall(r"\bDETACH\s+DELETE\b", t.text))
            if n:
                detach[rel, t.function] = detach.get((rel, t.function), 0) + n
    return sites, detach


def requires_clauses(entry: dict[str, Any]) -> list[str]:
    clauses = entry.get("requires", [])
    return [clauses] if isinstance(clauses, str) else list(clauses)


def unmet_requirements(entries: list[dict[str, Any]], sites: list[Site]) -> list[tuple[str, str, str, str]]:
    """``(file, function, pattern, clause)`` for every ``requires`` clause of an allowlist entry
    missing from a string its pattern is found in. ``requires`` is one clause or a list;
    whitespace is normalised on both sides. An entry matching no site is the stale check's."""
    unmet = []
    for e in entries:
        for clause in requires_clauses(e):
            wanted = " ".join(clause.split())
            unmet.extend(
                (s.file, s.function, s.pattern, clause)
                for s in sites
                if (s.file, s.function, s.pattern) == (e["file"], e["function"], e["pattern"]) and wanted not in s.query
            )
    return unmet


def view_aware() -> dict[tuple[str, str], set[str]]:
    return {(rel, fn): names for rel in SCANNED for fn, names in _view_aware_functions(_parse(rel)).items()}


# Absent once every read is converted (TOML has no empty array of tables).
RATCHET = {(e["file"], fn) for e in ALLOWLIST.get("not_yet_view_aware", []) for fn in e["functions"]}
FILTERED_IN_PYTHON = {e["method"] for e in ALLOWLIST["filtered_in_python"]}


# ---------------------------------------------------------------------------
# Layer B: rendered queries
# ---------------------------------------------------------------------------


def _protocol_methods() -> dict[str, ast.AsyncFunctionDef]:
    """``GraphBackend``'s methods, read from the source: the Protocol exists only under
    TYPE_CHECKING, so there is no runtime class to introspect."""
    tree = _parse("graph/protocol.py")
    (proto,) = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "GraphBackend"]
    return {n.name: n for n in proto.body if isinstance(n, ast.AsyncFunctionDef)}


def _takes_view(fn: ast.AsyncFunctionDef) -> bool:
    a = fn.args
    return any(p.arg == "view" for p in (*a.posonlyargs, *a.args, *a.kwonlyargs))


VIEW_READS = sorted(name for name, fn in _protocol_methods().items() if _takes_view(fn))

# Minimal arguments by parameter name. A new read with a parameter not named here fails
# loudly in _call_args rather than being skipped.
_ARGS: dict[str, Any] = {
    "uid": "p:mod.fn",
    "from_uid": "p:mod.a",
    "to_uid": "p:mod.b",
    "uids": ["p:mod.fn"],
    "project": "p",
    "path": "",
    "name": "fn",
    "query": "fn",
    "label": "",
    "vector": [0.1, 0.2, 0.3],
    "direction_kind": "out",
    "edge_types": ("CALLS", "IMPORTS"),
    "limit": 5,
    "max_depth": 3,
    "max_nodes": 5,
    "edge_limit": 5,
    "call_depth": 2,
    "bus_factor_threshold": 2,
}


def _call_args(method: str) -> dict[str, Any]:
    params = list(inspect.signature(getattr(GraphClient, method)).parameters.values())[1:]
    missing = [p.name for p in params if p.name != "view" and p.default is p.empty and p.name not in _ARGS]
    assert not missing, f"{method}: add a minimal value for {missing} to _ARGS"
    return {p.name: _ARGS[p.name] for p in params if p.name in _ARGS}


class _Recorder:
    """Stands in for ``GraphClient.execute``/``execute_write``: records every query and
    answers with ``rows`` (an empty result unless a test says otherwise)."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self.rows = rows or []

    async def __call__(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self.queries.append((query, dict(params or {})))
        return self.rows


def _recording_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows=None) -> tuple[GraphClient, _Recorder]:
    client = GraphClient(AtlasSettings(project_root=tmp_path), driver=MagicMock())
    recorder = _Recorder(rows)
    monkeypatch.setattr(client, "execute", recorder)
    monkeypatch.setattr(client, "execute_write", recorder)
    # The vector-size guard reads the index listing first; these tests check the rendered read.
    monkeypatch.setattr(client, "_check_vector_dimension", AsyncMock())
    return client, recorder


# The query-read sections of GraphBackend, by their section comments.
_READ_SECTIONS = ("# -- Search", "# -- Dream-mode")


def _query_reads_without_view() -> set[str]:
    lines = (SRC / "graph/protocol.py").read_text(encoding="utf-8").splitlines()
    first, last = (next(i for i, line in enumerate(lines, 1) if line.strip().startswith(m)) for m in _READ_SECTIONS)
    return {name for name, fn in _protocol_methods().items() if first < fn.lineno < last and not _takes_view(fn)}


# --- Layer A tests -----------------------------------------------------------------------


class TestAllowlist:
    def test_every_entry_has_a_reason(self):
        entries = [
            *ALLOWLIST["untyped"],
            *ALLOWLIST["physical"],
            *ALLOWLIST.get("not_yet_view_aware", []),
            *ALLOWLIST["filtered_in_python"],
        ]
        entries.append(ALLOWLIST["detach_delete"])
        assert all(str(e.get("reason", "")).strip() for e in entries)


class TestUntypedPatterns:
    """An untyped pattern matches OVL_ edges as well, so each one is a reviewed decision."""

    @staticmethod
    def _found() -> set[tuple[str, str, str]]:
        return {(s.file, s.function, s.pattern) for s in scan_sites()[0] if s.kind == "untyped"}

    @staticmethod
    def _listed() -> set[tuple[str, str, str]]:
        return {(e["file"], e["function"], e["pattern"]) for e in ALLOWLIST["untyped"]}

    def test_every_untyped_pattern_is_allowlisted(self):
        unlisted = self._found() - self._listed()
        assert not unlisted, f"untyped relationship patterns missing from overlay_patterns.toml: {sorted(unlisted)}"

    def test_no_allowlist_entry_is_stale(self):
        stale = self._listed() - self._found()
        assert not stale, f"[[untyped]] entries matching no site any more: {sorted(stale)}"

    def test_every_requires_clause_is_in_its_query(self):
        """A ``requires`` entry is an enforced fix, not a waiver (map_untyped §5)."""
        unmet = unmet_requirements(ALLOWLIST["untyped"], scan_sites()[0])
        assert not unmet, f"[[untyped]] sites missing their required clause: {unmet}"

    def test_the_overlay_delete_and_rewrite_sites_are_enforced(self):
        """The base delete and rewrite sites carry the OVL_ exclusion as a clause, not a reason
        (plan PR7, D6/D7): dropping their ``requires`` would turn a fix back into a waiver."""
        enforced = {
            (e["function"], e["pattern"]) for e in ALLOWLIST["untyped"] if any("OVL_" in c for c in requires_clauses(e))
        }
        assert enforced >= {
            ("GraphClient._batch_delete_entities", "(other)-[r]->(n)"),
            ("GraphClient._batch_delete_entities", "(n)-[out]->()"),
            ("GraphClient._recreate_batch_relationships", "(n {project_name: $p})-[r]->(m)"),
            ("GraphClient._recreate_file_relationships", "(n {project_name: $p, file_path: $f})-[r]->(m)"),
        }

    def test_detach_delete_sites_are_the_listed_ones(self):
        # The list names GraphClient methods; a site in another module shows up as unlisted "file:function".
        found = {fn if rel == "graph/client.py" else f"{rel}:{fn}" for rel, fn in scan_sites()[1]}
        listed = set(ALLOWLIST["detach_delete"]["functions"])
        assert found == listed, f"unlisted: {sorted(found - listed)}, stale: {sorted(listed - found)}"


class TestViewAwareReads:
    """In a function that takes a ``view``, relationship types come from ``view_types`` /
    ``view_type_list``. The ratchet exempts reads not converted yet."""

    def test_the_ratchet_names_only_existing_view_aware_functions(self):
        stale = RATCHET - view_aware().keys()
        assert not stale, f"[[not_yet_view_aware]] names functions without a view parameter: {sorted(stale)}"

    def test_the_ratchet_is_empty(self):
        """PR5 converted the last reads: every view-taking read builds its query from the view,
        and a new one starts that way rather than on the ratchet (plan PR1b, PR5)."""
        assert "not_yet_view_aware" not in ALLOWLIST, ALLOWLIST.get("not_yet_view_aware")
        assert not RATCHET

    def test_the_scan_reaches_every_view_taking_module(self):
        """hooks.py and dream.py are scanned (plan PR5), and the scan finds their functions."""
        scanned = {rel for rel, _ in view_aware()}
        assert {"graph/client.py", "server/analysis.py", "server/mcp.py", "dream.py"} <= scanned
        assert "hooks.py" in SCANNED

    def test_typed_patterns_go_through_the_view_helpers(self):
        checked = view_aware().keys() - RATCHET
        raw = [
            (s.file, s.function, s.pattern)
            for s in scan_sites()[0]
            if (s.file, s.function) in checked and s.kind != "untyped" and not s.via_view
        ]
        assert not raw, f"view-aware functions naming relationship types without view_types(): {raw}"


class TestPhysicalReads:
    """A query read that takes no view is a declared physical/global read (plan C17)."""

    def test_query_reads_without_a_view_are_listed(self):
        listed = {e["method"] for e in ALLOWLIST["physical"]}
        unlisted = _query_reads_without_view() - listed
        assert not unlisted, f"query reads without a view parameter, not in [[physical]]: {sorted(unlisted)}"

    def test_no_physical_entry_is_stale(self):
        methods = _protocol_methods()
        stale = [
            e["method"]
            for e in ALLOWLIST["physical"]
            if e["method"] not in methods or _takes_view(methods[e["method"]])
        ]
        assert not stale, f"[[physical]] entries that are not view-less GraphBackend methods: {stale}"


class TestScanner:
    """The scanner itself, on hand-written source: a guard that finds nothing proves nothing."""

    @staticmethod
    def _scan(source: str) -> list[tuple[str, str, bool]]:
        tree = ast.parse(source)
        view_locals = _view_aware_functions(tree)
        return [r for t in _texts(tree) for r in _relationships(t, view_locals.get(t.function, set()))]

    SOURCE = """
def f(view):
    rel = view_types(["CALLS"], view)
    a = f"MATCH (a)-[:{RelType.CALLS}]->(b)"
    b = "MATCH (a)<-[r:IMPORTS *1..2]-(b)"
    c = f"MATCH (a)-[:{rel}]->(b)"
    d = f"MATCH (a)-[:{view_types(['CALLS'], view)} *BFS ..3]->(b)"
    e = f"MATCH (a)-[:CALLS|{rel}]->(b)"
    g = "MATCH (a)-[r]->(b) WHERE NOT ()-->(a)"
    h = f"{expand(f'*BFS ..3 (r, n | type(r) = t)')}"
    i = f"WHERE type(r) IN {view_type_list(['CALLS'], view)} AND type(r) IN ['CALLS']"
    j = "WHERE type(r) IN [t, 'OVL_' + t] OR NOT type(r) STARTS WITH 'OVL_'"
    k = "MATCH (a)-[" + rel + "]->(b)"
"""

    def test_it_classifies_each_rendering_style(self):
        assert self._scan(self.SOURCE) == [
            ("typed", "(a)-[:{RelType.CALLS}]->(b)", False),
            ("typed", "(a)<-[r:IMPORTS *1..2]-(b)", False),
            ("typed", "(a)-[:{rel}]->(b)", True),
            ("typed", "(a)-[:{view_types(['CALLS'], view)} *BFS ..3]->(b)", True),
            ("typed", "(a)-[:CALLS|{rel}]->(b)", False),  # a helper beside a type of its own
            ("untyped", "(a)-[r]->(b)", False),
            ("untyped", "()-->(a)", False),
            ("type_test", "type(r) = t)", False),
            ("type_test", "type(r) IN {view_type_list(['CALLS'], view)} AND type(r) IN ['CALLS']", True),
            ("type_test", "type(r) IN ['CALLS']", False),
            ("type_test", "type(r) IN [t, 'OVL_' + t] OR NOT type(r) STARTS WITH 'OVL_'", True),
            ("type_test", "type(r) STARTS WITH 'OVL_'", True),
            ("untyped", "(a)-[", False),  # split by concatenation: unreadable, so never passed
        ]

    def test_a_requires_clause_is_checked_against_the_query_it_sits_in(self):
        tree = ast.parse("def f():\n    a = \"MATCH (a)-[r]->(b) WHERE NOT  type(r) STARTS WITH 'OVL_'\"\n")
        sites = [
            Site("m.py", t.function, k, p, v, _show(t.text, t.exprs))
            for t in _texts(tree)
            for k, p, v in _relationships(t, set())
        ]
        entry = {"file": "m.py", "function": "f", "pattern": "(a)-[r]->(b)"}
        held = {**entry, "requires": "NOT type(r) STARTS WITH 'OVL_'"}
        missing = {**entry, "requires": ["NOT type(r) STARTS WITH 'OVL_'", "r.view = $p"]}
        assert unmet_requirements([held], sites) == []
        assert unmet_requirements([missing], sites) == [("m.py", "f", "(a)-[r]->(b)", "r.view = $p")]

    def test_docstrings_and_log_messages_are_not_queries(self):
        assert not self._scan('def f():\n    """(a)-[r]->(b)"""\n    logger.info("(a)-[r]->(b)")\n')


# --- Layer B: query-form checks ----------------------------------------------------------

# A Memgraph filter lambda opens as ``(r, n | ...)`` or ``(r, n, p | ...)``.
_LAMBDA_OPEN = re.compile(r"\(\s*\w+\s*,\s*\w+\s*(?:,\s*\w+\s*)?\|")
_PRELUDE = re.compile(
    r"WITH\s+\$atlas_shadow_map\s+AS\s+m\s*,\s*\$atlas_projects\s+AS\s+ps\s*,\s*\$atlas_view\s+AS\s+v\b"
)


def atlas_params_in_lambdas(query: str) -> list[str]:
    """Lambda bodies that read an ``$atlas_*`` parameter directly. Inside a lambda that
    form is evaluated per expanded edge -- 10-1300x slower, and still correct, so nothing
    else would notice (ADR-0057 Decision 2, T14). Parentheses are counted rather than
    matched by regex, because the bodies nest (``coalesce(...)``)."""
    bodies = []
    for m in _LAMBDA_OPEN.finditer(query):
        end = _balanced(query, m.start(), "(", ")")
        body = query[m.start() : end if end > 0 else len(query)]
        if "$atlas_" in body:
            bodies.append(body)
    return bodies


def prelude_precedes_first_match(query: str) -> bool:
    """The view parameters are WITH-bound to ``m``, ``ps``, ``v`` before the first MATCH."""
    first_match = re.search(r"\bMATCH\b", query)
    prelude = _PRELUDE.search(query)
    return prelude is not None and (first_match is None or prelude.start() < first_match.start())


_EXPANSION = re.compile(r"\*(BFS|WSHORTEST)\b")
# A filter lambda that applies the view reads a bound name: a map lookup, the edge predicate's
# `.view = v`, or the positive membership `IN ps`.
_READS_VIEW = re.compile(r"\b[mh]\[|\.view\s*=\s*v\b|\bIN\s+ps\b")


def _expansion_lambdas(query: str, start: int) -> list[str]:
    """The top-level lambdas of the expansion whose quantifier ends at *start*, up to the ``]``
    closing its relationship pattern. Brackets inside a string literal do not count: the cost
    lambda's assert message is ``'edge weight outside (0, 1]'``."""
    lambdas, depth, i, opened, quote = [], 0, start, -1, ""
    while i < len(query):
        c = query[i]
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c == "]" and depth == 0:
            break
        elif c == "(":
            if depth == 0 and _LAMBDA_OPEN.match(query, i):
                opened = i
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0 and opened >= 0:
                lambdas.append(query[opened : i + 1])
                opened = -1
        i += 1
    return lambdas


def expansion_violations(query: str) -> list[str]:
    """Every ``*BFS`` / ``*WSHORTEST`` carries a filter lambda that reads the view. For
    ``*WSHORTEST`` that is the *second* lambda, after the cost lambda and its total: the reverse
    order is a parse error, and a cost lambda alone filters nothing (Phase 0, check 3)."""
    problems = []
    for m in _EXPANSION.finditer(query):
        lambdas = _expansion_lambdas(query, m.end())
        need = 2 if m.group(1) == "WSHORTEST" else 1
        context = query[m.start() : m.start() + 80]
        if len(lambdas) < need:
            problems.append(f"*{m.group(1)} without a filter lambda: {context}")
        elif not _READS_VIEW.search(lambdas[need - 1]):
            problems.append(f"*{m.group(1)} filter lambda does not apply the view: {lambdas[need - 1]}")
    return problems


def overlay_form_violations(query: str) -> list[str]:
    if "$atlas_" not in query:
        return []
    problems = [f"$atlas_ inside a lambda: {body}" for body in atlas_params_in_lambdas(query)]
    if not prelude_precedes_first_match(query):
        problems.append(
            "no 'WITH $atlas_shadow_map AS m, $atlas_projects AS ps, $atlas_view AS v' before the first MATCH"
        )
    problems.extend(expansion_violations(query))
    return problems


class TestQueryFormChecks:
    """The Layer B checks on hand-written Cypher, so they are known to bite before any read
    is converted and the overlay half of Layer B starts applying them."""

    GOOD = (
        "WITH $atlas_shadow_map AS m, $atlas_projects AS ps, $atlas_view AS v "
        "MATCH (s {uid: $uid}) CALL { WITH s, m, ps, v "
        "MATCH (s)-[:CALLS|OVL_CALLS *BFS ..3 (r, n | n.project_name IN ps "
        "AND m[coalesce(n.project_name, '') + '|' + n.file_path] IS NULL)]->(a) RETURN a } RETURN a"
    )

    def test_the_mandatory_form_passes(self):
        assert overlay_form_violations(self.GOOD) == []

    def test_a_parameter_inside_a_lambda_is_found_through_nested_parentheses(self):
        query = self.GOOD.replace("n.project_name IN ps", "coalesce(n.project_name, '') IN $atlas_projects")
        (body,) = atlas_params_in_lambdas(query)
        assert body.startswith("(r, n |")
        assert body.endswith("IS NULL)")

    def test_a_parameter_outside_any_lambda_is_not_flagged(self):
        query = self.GOOD.replace("RETURN a } RETURN a", "RETURN a } WHERE a.project_name IN $atlas_projects RETURN a")
        assert atlas_params_in_lambdas(query) == []

    def test_a_prelude_after_the_first_match_is_found(self):
        query = "MATCH (s {uid: $uid}) WITH $atlas_shadow_map AS m, $atlas_projects AS ps, $atlas_view AS v, s RETURN s"
        assert not prelude_precedes_first_match(query)
        assert overlay_form_violations(query)

    def test_a_query_that_never_reads_the_view_needs_no_prelude(self):
        assert overlay_form_violations("MATCH (n {uid: $uid}) RETURN n") == []

    COST = "(r, n | -log(coalesce(r.weight, 1.0)))"
    FILTER = "(r, n | h[n.project_name] IS NULL AND (NOT type(r) STARTS WITH 'OVL_' OR r.view = v))"

    def _q(self, expansion: str) -> str:
        return f"{_VIEW_PRELUDE} MATCH p=(a)-[:CALLS|OVL_CALLS {expansion}]->(b) RETURN p"

    def test_an_expansion_with_its_filter_lambda_passes(self):
        assert overlay_form_violations(self._q(f"*BFS ..3 {self.FILTER}")) == []
        assert overlay_form_violations(self._q(f"*WSHORTEST 3 {self.COST} total {self.FILTER}")) == []

    def test_an_expansion_without_a_filter_lambda_is_found(self):
        (bfs,) = overlay_form_violations(self._q("*BFS ..3"))
        assert bfs.startswith("*BFS without a filter lambda")
        # The cost lambda alone is not a filter.
        (ws,) = overlay_form_violations(self._q(f"*WSHORTEST 3 {self.COST} total"))
        assert ws.startswith("*WSHORTEST without a filter lambda")

    def test_a_filter_lambda_that_ignores_the_view_is_found(self):
        (bfs,) = overlay_form_violations(self._q("*BFS ..3 (r, n | coalesce(r.from_test, false))"))
        assert "does not apply the view" in bfs
        # The view lambda in front of the cost lambda: the order Memgraph refuses to parse.
        (ws,) = overlay_form_violations(self._q(f"*WSHORTEST 3 {self.FILTER} total {self.COST}"))
        assert "does not apply the view" in ws


# --- Layer B tests -----------------------------------------------------------------------

# Rows for reads that return early on an empty first result; everything else gets [].
_ROWS: dict[str, list[dict[str, Any]]] = {
    "get_diagram_module_detail": [{"name": "mod", "qn": "mod", "uid": "p:mod"}],
    # Both endpoints exist, so the traversal is sent too; the same row then reads as a path.
    "trace_path_between": [
        {"from_exists": True, "to_exists": True, "hops": 0, "path_nodes": [], "path_rels": [], "path_weight": 1.0}
    ],
}

_OVERLAY = View(
    view="p@br",
    projects=("p@br", "p", "_global"),
    code_projects=("p@br", "p"),
    bases=("p",),
    shadow={"p|mod.py": True},
    hidden={"p@other": True},
)


async def _record(
    method: str, view: View, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, dict[str, Any]]]:
    client, recorder = _recording_client(tmp_path, monkeypatch, _ROWS.get(method))
    await getattr(client, method)(**_call_args(method), view=view)
    assert recorder.queries, f"{method} sent no query, so there is nothing to check"
    return recorder.queries


class _Node(dict):
    """A result node as the driver hands it over: properties by ``get``, plus ``labels``."""

    labels = frozenset({"Callable"})


# A row on a path _OVERLAY shadows ("p|mod.py"), shaped for both search procedures.
_SHADOWED_ROW = {"node": _Node(uid="p:mod.fn", project_name="p", file_path="mod.py"), "score": 1.0, "similarity": 0.9}


class TestRenderedQueries:
    """Every view-taking GraphBackend read, enumerated from the Protocol so a new read is
    covered without editing this test, called against a recording ``execute``."""

    def test_every_view_read_is_enumerated(self):
        # PR1a threaded `view` through 29 reads; fewer means the enumeration broke.
        assert len(VIEW_READS) >= 29

    def test_filtered_in_python_names_converted_view_reads(self):
        stale = [
            m for m in FILTERED_IN_PYTHON if m not in VIEW_READS or ("graph/client.py", f"GraphClient.{m}") in RATCHET
        ]
        assert not stale, f"[[filtered_in_python]] entries that are not converted view reads: {stale}"

    @pytest.mark.parametrize("method", sorted(FILTERED_IN_PYTHON))
    async def test_a_python_filtered_read_drops_what_the_view_hides(self, method, tmp_path, monkeypatch):
        """The stand-in for "the overlay view changes what is sent": the same rows, and only
        the overlay view drops the shadowed one."""
        answers = {}
        for name, view in (("base", View.base(["p"])), ("overlay", _OVERLAY)):
            client, recorder = _recording_client(tmp_path, monkeypatch, [_SHADOWED_ROW])
            answers[name] = await getattr(client, method)(**_call_args(method), view=view)
            assert not [p for q, _ in recorder.queries for p in overlay_form_violations(q)]
        assert [r["node"]["uid"] for r in answers["base"]] == ["p:mod.fn"]
        assert answers["overlay"] == []

    @pytest.mark.parametrize("view", [View(), View.base(["p", "p/sub"])], ids=["empty", "base"])
    @pytest.mark.parametrize("method", VIEW_READS)
    async def test_a_base_view_sends_todays_query(self, method, view, tmp_path, monkeypatch):
        """T3, statically: a base view's query carries nothing of the overlay machinery."""
        for query, _ in await _record(method, view, tmp_path, monkeypatch):
            assert "OVL_" not in query, f"{method}: {query}"
            assert "$atlas_" not in query, f"{method}: {query}"

    @pytest.mark.parametrize("method", VIEW_READS)
    async def test_an_overlay_view_uses_the_mandatory_form(self, method, tmp_path, monkeypatch):
        if ("graph/client.py", f"GraphClient.{method}") in RATCHET:
            pytest.skip("on the [[not_yet_view_aware]] ratchet")
        if method in FILTERED_IN_PYTHON:
            pytest.skip("[[filtered_in_python]]: held to its result instead")
        overlay = await _record(method, _OVERLAY, tmp_path, monkeypatch)
        # Off the ratchet means converted: the overlay view must change what is sent.
        assert overlay != await _record(method, View.base(["p"]), tmp_path, monkeypatch), (
            f"{method} is off the ratchet but sends the same queries in an overlay view"
        )
        problems = [p for q, _ in overlay for p in overlay_form_violations(q)]
        assert not problems, f"{method}: {problems}"


class TestDirectoryScope:
    """An analysis over a monorepo root and its sub-projects (``AnalysisScope.dirs``) matches and
    shows every path under its project's directory prefix; any other view binds none."""

    # The root `p` and its sub `p/sub` at `sub/`, as narrow_for_analysis leaves them.
    DIRS = View.base(["p", "p/sub"], dirs={"p": "", "p/sub": "sub"})

    @staticmethod
    async def _record_at(method, view, tmp_path, monkeypatch):
        client, recorder = _recording_client(tmp_path, monkeypatch, _ROWS.get(method))
        args = _call_args(method)
        if "path" in args:
            args["path"] = "pkg"
        await getattr(client, method)(**args, view=view)
        return recorder.queries

    @pytest.mark.parametrize(
        "view",
        [View.base(["p"]), View.base(["p", "p/sub"], dirs={"p": "", "p/sub": ""}), _OVERLAY],
        ids=["plain", "one-directory", "overlay"],
    )
    @pytest.mark.parametrize("method", VIEW_READS)
    async def test_a_view_without_directories_binds_none(self, method, view, tmp_path, monkeypatch):
        for query, params in await self._record_at(method, view, tmp_path, monkeypatch):
            assert "$code_dirs" not in query, f"{method}: {query}"
            assert "pd[" not in query, f"{method}: {query}"
            assert "code_dirs" not in params, method

    @pytest.mark.parametrize("method", VIEW_READS)
    async def test_a_directory_view_reads_every_path_under_its_prefix(self, method, tmp_path, monkeypatch):
        for query, params in await self._record_at(method, self.DIRS, tmp_path, monkeypatch):
            if "$code_projects" not in query:
                continue
            assert not re.search(r"\b\w+\.file_path STARTS WITH \$path", query), f"{method}: {query}"
            if "pd[" in query:
                assert "$code_dirs AS pd" in query, f"{method}: {query}"
                assert params["code_dirs"] == {"p/sub": "sub/"}, method
            # The Memgraph 3.15 planner rule: no label disjunction under an UNWIND.
            if "UNWIND cps AS cp" in query:
                assert not re.search(r"\(\w+:\w+\s*(?:OR\s+\w+:\w+|\|)", query), f"{method}: {query}"


class TestTraversalShapes:
    """T14 Layer B for the traversal shapes the enumeration's arguments do not reach: the
    cycle branch of ``trace_path_between``, an inbound blast radius, and depth 1."""

    CASES = (
        ("trace_path_between", {"from_uid": "p:mod.a", "to_uid": "p:mod.a", "max_depth": 3}),
        ("trace_path_between", {"from_uid": "p:mod.a", "to_uid": "p:mod.a", "max_depth": 1}),
        ("trace_path_between", {"from_uid": "p:mod.a", "to_uid": "p:mod.b", "max_depth": 1}),
        ("compute_blast_radius", {"uid": "p:mod.fn", "direction_kind": "in", "max_depth": 3}),
        ("compute_blast_radius", {"uid": "p:mod.fn", "direction_kind": "out", "max_depth": 1}),
    )

    @pytest.mark.parametrize(("method", "kwargs"), CASES, ids=lambda c: c if isinstance(c, str) else str(c))
    async def test_every_expansion_applies_the_view(self, method, kwargs, tmp_path, monkeypatch):
        sent = {}
        for name, view in (("base", View.base(["p"])), ("overlay", _OVERLAY)):
            client, recorder = _recording_client(tmp_path, monkeypatch, _ROWS.get(method))
            await getattr(client, method)(**kwargs, edge_types=("CALLS",), view=view)
            sent[name] = [q for q, _ in recorder.queries]
        traversals = [q for q in sent["overlay"] if _EXPANSION.search(q)]
        assert traversals, f"{method} sent no expansion to check"
        assert all("CALLS|OVL_CALLS" in q for q in traversals)
        assert not [p for q in sent["overlay"] for p in overlay_form_violations(q)]
        assert not [q for q in sent["base"] if "OVL_" in q or "$atlas_" in q]
