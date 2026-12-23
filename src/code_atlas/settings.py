"""Configuration management for Code Atlas."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    PyprojectTomlConfigSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

# The module, not the name: ``extraction_key`` reads EXTRACTION_EPOCH at call time so a
# test can move it, which is what makes "a bumped epoch re-parses" provable rather than
# asserted. ``schema`` imports nothing project-local, so this cannot cycle.
from code_atlas import schema

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def find_git_root(start: Path | None = None) -> Path | None:
    """Walk up from *start* (default: cwd) looking for a ``.git`` directory.

    Returns the containing directory or ``None`` if no ``.git`` is found.
    """
    current = (start or Path.cwd()).resolve()
    while True:
        if (current / ".git").exists():
            return current
        parent = current.parent
        if parent == current:
            return None
        current = parent


def resolve_git_dir(project_root: Path) -> Path | None:
    """Resolve the actual git directory for *project_root*.

    - If ``.git`` is a directory → return it (normal repo / main worktree).
    - If ``.git`` is a file → parse ``gitdir: <path>``, resolve relative
      paths against *project_root*, return the target directory.
    - Otherwise → ``None``.
    """
    dot_git = project_root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        try:
            content = dot_git.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if content.startswith("gitdir:"):
            raw = content[len("gitdir:") :].strip()
            resolved = Path(raw) if Path(raw).is_absolute() else (project_root / raw).resolve()
            return resolved if resolved.is_dir() else None
    return None


_COMMIT_RE = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")


def get_worktree_branch(project_root: Path) -> str | None:
    """Return the branch name if *project_root* is a linked git worktree.

    Returns ``None`` for the main worktree or non-git directories.

    A rebase or bisect detaches HEAD until it is done. The worktree still belongs to the branch
    it started on: the project is named after it, and one that is renamed for the length of a
    conflict has its index deleted and bought again, twice.
    """
    dot_git = project_root / ".git"
    if not dot_git.is_file():
        return None  # main worktree or non-git

    git_dir = resolve_git_dir(project_root)
    if git_dir is None:
        return None

    head_file = git_dir / "HEAD"
    try:
        head_content = head_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None

    if head_content.startswith("ref: refs/heads/"):
        return head_content[len("ref: refs/heads/") :]

    for record in ("rebase-merge/head-name", "rebase-apply/head-name", "BISECT_START"):
        try:
            started_on = (git_dir / record).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        # Started on a detached HEAD, git writes "detached HEAD" or the commit.
        if started_on and started_on != "detached HEAD" and not _COMMIT_RE.fullmatch(started_on):
            return started_on.removeprefix("refs/heads/")

    # Detached HEAD fallback — use the worktree directory name
    # (git stores linked worktrees under `.git/worktrees/<name>`)
    return git_dir.name


def _explicit_project_name(project_root: Path) -> str | None:
    """Read an explicit ``[project] name`` override from atlas.toml, if set.

    Reads the file directly (rather than going through :class:`AtlasSettings`)
    because callers of :func:`derive_project_name` only have a bare *project_root*
    path, not a settings instance.
    """
    match = _find_atlas_toml(project_root)
    if match is None:
        return None
    if match.table_header:
        # GAP: match is a pyproject.toml [tool.atlas] fallback. Its own top-level
        # [project] table is PEP 621 package metadata (name/version/...), not an
        # atlas override — reading it here would silently pick up the wrong name.
        # A [tool.atlas] project-name override isn't read from this fallback yet;
        # left out of scope for this change.
        return None
    try:
        with match.path.open("rb") as fh:
            data = tomllib.load(fh)
    except OSError, tomllib.TOMLDecodeError:
        return None
    project_section = data.get("project")
    if not isinstance(project_section, dict):
        return None
    name = project_section.get("name")
    return name if isinstance(name, str) and name.strip() else None


def derive_project_name(project_root: Path) -> str:
    """Derive the canonical project name for *project_root*.

    - Base name = explicit ``[project] name`` override from atlas.toml if set,
      otherwise the resolved directory basename. Two unrelated repositories
      checked out under different paths but sharing a folder name (e.g. two
      "backend" checkouts) will otherwise collide in the graph and event
      streams — set ``[project] name`` in atlas.toml to disambiguate. This is
      opt-in by design: auto-hashing names would churn uids for every existing
      single-project user.
    - If *project_root* is a linked worktree → ``base@branch``.
    """
    root = project_root.resolve()
    base = _explicit_project_name(root) or root.name
    branch = get_worktree_branch(project_root)
    if branch is not None:
        return f"{base}@{branch}"
    return base


def _default_project_root() -> Path:
    """Git root if found, otherwise the current directory.

    This used to raise, and the raise was both redundant and actively harmful. The
    commands that genuinely need a repository — ``index``, ``watch``,
    ``mine-git-history`` — enforce it themselves through ``_resolve_project_root``, each
    with a ``--no-git-check`` escape hatch. Raising here only reached the commands that
    do NOT need one.

    The cost was concrete: the README's own quickstart has you `curl` a compose file into
    a fresh directory and then run ``atlas status``, which exited 1 with "Run from inside
    a git repo or pass an explicit path" — advice no user could follow, because ``status``
    accepts no path. ``atlas mcp`` failed the same way, and an MCP client launches it from
    whatever directory it likes, so a globally-registered server simply would not start.

    Falling back to the working directory is what the caller meant in every one of those
    cases: operate on wherever I am.
    """
    return find_git_root() or Path.cwd()


@dataclass(frozen=True)
class _ConfigFileMatch:
    """The config file :func:`_find_atlas_toml` discovered, and where AtlasSettings'
    table lives within it.

    ``table_header`` is empty for a standalone ``atlas.toml`` (settings live at the
    file's root, matching today's behavior) and ``("tool", "atlas")`` for a
    ``pyproject.toml`` ``[tool.atlas]`` fallback match.
    """

    path: Path
    table_header: tuple[str, ...] = ()


def _has_tool_atlas_table(pyproject_path: Path) -> bool:
    """Check whether *pyproject_path* has a ``[tool.atlas]`` table."""
    try:
        with pyproject_path.open("rb") as fh:
            data = tomllib.load(fh)
    except OSError, tomllib.TOMLDecodeError:
        return False
    tool_section = data.get("tool")
    return isinstance(tool_section, dict) and isinstance(tool_section.get("atlas"), dict)


_LOCAL_CONFIG_NAME = "atlas.local.toml"
"""Gitignored per-developer override, layered over the shared config (ATL-157).

Named here rather than inline because ``.gitignore`` has carried this filename under
"Local config overrides" since before anything read it — a developer could create the
file, watch git ignore it, and reasonably conclude it worked.
"""


def _find_atlas_toml(start: Path | None = None) -> _ConfigFileMatch | None:
    """Walk up from *start* (default: cwd) looking for Atlas config.

    Ruff-style dual-file discovery: at each directory level, a standalone
    ``atlas.toml`` always wins. Only when absent is ``pyproject.toml`` considered,
    and only if it has a ``[tool.atlas]`` table — a ``pyproject.toml`` without one
    is transparent to the search and the walk continues past it. The first
    directory level where either resolves wins; there is no cross-directory
    merging.

    ``atlas.local.toml`` is not part of that rule and does not break it: it is layered
    over whatever this function returns, from the *same* directory level, by
    ``AtlasSettings.settings_customise_sources`` (ATL-157). The no-merging rule is about
    directory levels, and it still holds.

    Callers pass the project root, not the cwd — see ``settings_customise_sources`` for
    why the difference is load-bearing (ATL-156).
    """
    current = (start or Path.cwd()).resolve()
    while True:
        atlas_candidate = current / "atlas.toml"
        if atlas_candidate.is_file():
            return _ConfigFileMatch(path=atlas_candidate)

        pyproject_candidate = current / "pyproject.toml"
        if pyproject_candidate.is_file() and _has_tool_atlas_table(pyproject_candidate):
            return _ConfigFileMatch(path=pyproject_candidate, table_header=("tool", "atlas"))

        parent = current.parent
        if parent == current:
            return None
        current = parent


class StrictSection(BaseModel):
    """Base for every ``atlas.toml`` section: an unknown key is an error, not a no-op.

    The root settings model has always been ``extra="forbid"``, but a nested
    ``BaseModel`` defaults to ``ignore`` — so a typo *inside* a section vanished
    without a word. Measured before the fix::

        ScopeSettings(include_paths=[...], exclude_patterns=[...])
        -> {'paths': [], 'include': None, 'exclude': None}

    Both values silently dropped; the real fields are ``paths``/``include``/``exclude``.
    Someone scoping indexing to three services would have indexed the whole monorepo and
    been told nothing (ATL-111).

    Inherited rather than repeated on seventeen classes, so a section added later is
    strict by default instead of strict only if its author remembered.
    """

    model_config = ConfigDict(extra="forbid")


class ScopeSettings(StrictSection):
    """File scope and ignore settings (ruff-style include/exclude semantics)."""

    paths: list[str] = Field(
        default_factory=list,
        description="Restrict indexing to these directory paths (monorepo scoping).",
    )
    include: list[str] | None = Field(
        default=None,
        description="File patterns to index. Overrides default language-based patterns when set.",
    )
    extend_include: list[str] = Field(
        default_factory=list,
        description="Additional file patterns to index, appended to defaults.",
    )
    exclude: list[str] | None = Field(
        default=None,
        description="Patterns to exclude from indexing. Overrides defaults when set.",
    )
    extend_exclude: list[str] = Field(
        default_factory=list,
        description="Additional patterns to exclude, appended to defaults.",
    )


class LibrarySettings(StrictSection):
    """How much of an installed external package to index (ATL-191).

    An `ExternalPackage` is otherwise a bare name: `from pathlib import Path` mints a node
    called `Path` that says nothing about what `Path` is. Stub indexing reads the package's
    *public entrypoints* -- the names its top-level module exports, with signatures where
    they can be read -- so an agent can see what a library offers without the graph
    absorbing the library itself.

    Only packages installed in **atlas's own environment** can be stubbed at all. Indexing
    somebody else's repo, most imports resolve to nothing and simply keep the provenance
    weight they already had (ADR-0054). That is a coverage gap, not an error.
    """

    stubs: bool = Field(
        default=True,
        description="Read the public entrypoints of installed external packages. Off leaves every "
        "ExternalPackage a bare name.",
    )
    stub_index: list[str] = Field(
        default_factory=list,
        description="Restrict stub indexing to these import names. Empty (the default) means every "
        "package that resolves.",
    )
    full_index: list[str] = Field(
        default_factory=list,
        description="Import names whose whole module tree is read rather than just the entrypoint — for "
        "libraries where the internals matter, typically an in-house one. Expensive: the entrypoint of "
        "every package here is ~1 KB, its tree can be 25 MB.",
    )
    embed_stubs: bool = Field(
        default=True,
        description="Give stub symbols vectors. Costs more upfront, but a library's public API changes "
        "far less often than the code that calls it, so the vectors are re-bought rarely.",
    )
    introspect: bool = Field(
        default=False,
        description="Import each package and read signatures with inspect. Reaches compiled extensions "
        "and runtime-generated APIs that no static read can see — and runs that package's import-time "
        "code inside the indexer. Off by default for that reason.",
    )


class MonorepoSettings(StrictSection):
    """Monorepo detection and scoping settings."""

    auto_detect: bool = Field(default=True, description="Auto-detect sub-projects by project markers.")
    projects: list[dict[str, str]] = Field(
        default_factory=list,
        description='Explicit sub-project definitions: [{"path": "services/auth", "name": "auth"}].',
    )
    always_include: list[str] = Field(
        default_factory=list, description="Project names always included when scoping queries (e.g., shared libs)."
    )
    markers: list[str] = Field(
        default_factory=lambda: [
            "pyproject.toml",
            "setup.py",
            "package.json",
            "Cargo.toml",
            "go.mod",
            "pom.xml",
            "build.gradle",
            # A dbt project is a project: its own models, its own name, and a DAG that
            # does not cross into the service that happens to contain it. Adding this
            # is a behaviour change for existing indexes -- a `dbt/` directory inside a
            # service repo becomes its own sub-project on the next re-index.
            "dbt_project.yml",
        ],
        description="Files that indicate a directory is a sub-project root.",
    )


# ``rpm``/``tpm`` of 0 mean unlimited. That is the last-resort default on purpose:
# litellm's registry publishes rate limits for 4 of its 134 embedding models, so a
# non-zero guess here would throttle the overwhelming majority of users based on
# nothing. Unlimited is not unbounded -- max_concurrency still caps calls in flight,
# and the AIMD backoff reacts to a real 429 whatever the configured limits are.
_PROVIDER_DEFAULTS: dict[str, dict[str, int]] = {
    "tei": {"batch_size": 32, "max_concurrency": 4, "rpm": 0, "tpm": 0},
    "ollama": {"batch_size": 32, "max_concurrency": 2, "rpm": 0, "tpm": 0},
    "litellm": {"batch_size": 128, "max_concurrency": 8, "rpm": 0, "tpm": 0},
}


class EmbeddingSettings(StrictSection):
    """Embedding settings — routes through litellm for any provider."""

    enabled: bool = Field(
        default=True, description="Enable embedding pipeline and vector search. False for lightweight mode."
    )

    # Which entities get a vector — a policy of its own, because indexing a file and
    # embedding its entities are two decisions (ATL-166). Two axes: the kind axis carries
    # the shipped default and the path axis is the user's instrument. `[scope]`'s gitignore
    # dialect, and its replace semantics on the one field that has a default to replace.
    #
    # There is no `extend_exclude` here, unlike `[scope]`. The path default is empty, so it
    # would do exactly what `exclude` does under a second name.
    exclude: list[str] = Field(
        default_factory=list,
        description="Path patterns whose entities are not embedded. Empty by default.",
    )
    include: list[str] = Field(
        default_factory=list,
        description="Path patterns to embed even when an exclude rule matches. Beats both exclude axes.",
    )
    exclude_kinds: list[str] | None = Field(
        default=None,
        description=(
            "Entity kinds not to embed. Replaces the default when set. Defaults to the generic "
            "structural fallback kinds ('config_setting', 'config_section') — data no dialect could "
            "make sense of, which is a name and a value and never a semantic neighbour of anything."
        ),
    )
    body_change_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "Share of an entity's embed-text lines that must differ from the version last embedded "
            "before a body-only change is re-embedded. Signature and docstring changes always are. "
            "The graph node is updated either way; only the vector waits. 0 re-embeds every change."
        ),
    )

    provider: str = Field(default="tei", description="Embedding provider: 'tei', 'litellm', or 'ollama'.")
    model: str = Field(default="nomic-ai/nomic-embed-code", description="Embedding model name.")
    base_url: str = Field(default="http://localhost:8080", description="OpenAI-compatible embedding endpoint URL.")
    dimension: int | None = Field(default=None, description="Embedding vector dimension. Auto-detected when None.")
    batch_size: int | None = Field(default=None, description="Max texts per embedding API call. Auto from provider.")
    max_concurrency: int | None = Field(
        default=None, description="Max concurrent embedding API calls / embed consumers. Auto from provider."
    )
    rpm: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Provider requests-per-minute budget, shared across processes via Valkey. "
            "None resolves from litellm's model registry, then the provider default. 0 means unlimited."
        ),
    )
    tpm: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Provider tokens-per-minute budget, shared across processes via Valkey. "
            "None resolves from litellm's model registry, then the provider default. 0 means unlimited."
        ),
    )
    timeout_s: float = Field(default=30.0, description="Timeout in seconds for embedding API calls.")
    truncate_ratio: float = Field(
        default=0.9, gt=0, le=1, description="Fraction of max input tokens to use as truncation limit."
    )
    max_input_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Hard input-token cap for the model. None asks litellm's model registry. "
            "Set it when the registry does not know the model — an OpenRouter- or TEI-prefixed "
            "name is not in the registry, so the cap resolves to 'unknown', no chunking or "
            "truncation happens, and one over-length node fails the whole provider call it "
            "travelled in. gemini-embedding-001 is 2048; text-embedding-3-small is 8191."
        ),
    )
    max_chunks: int = Field(
        default=8,
        ge=1,
        description=(
            "Max embedding chunks per node when its text exceeds the input cap. Bounds what a "
            "single pathological node costs in provider calls and vector-index entries; content "
            "past the last chunk is not embedded."
        ),
    )
    query_cache_size: int = Field(default=128, description="Max cached query embeddings (LRU eviction).")

    @model_validator(mode="after")
    def _apply_provider_defaults(self) -> EmbeddingSettings:
        defaults = _PROVIDER_DEFAULTS.get(self.provider, _PROVIDER_DEFAULTS["tei"])
        if self.batch_size is None:
            self.batch_size = defaults["batch_size"]
        if self.max_concurrency is None:
            self.max_concurrency = defaults["max_concurrency"]
        # rpm/tpm are deliberately NOT resolved here. The registry is keyed by the
        # litellm model string, which EmbeddingClient builds (it prefixes "openai/"
        # for TEI), so only the client can look them up. None survives to there and
        # means "not configured"; the provider default below is the floor of that
        # lookup, applied by EmbeddingClient._resolve_rate_limit.
        return self


class SqliteBackendSettings(StrictSection):
    """The embedded backend, selected by declaring this section and nothing else.

    Deliberately empty. Its one setting -- where the files live -- is
    ``[backend] sqlite_data_dir``, shared by the graph, the queue and the rate limiter,
    because all three write into one directory and a per-axis path would let them drift
    apart for no reason anybody wants.
    """


class MemgraphSettings(StrictSection):
    """Memgraph connection settings."""

    host: str = Field(default="localhost", description="Memgraph host.")
    port: int = Field(default=7687, description="Memgraph Bolt port.")
    username: str = Field(default="", description="Memgraph username.")
    password: str = Field(default="", description="Memgraph password.")
    query_timeout_s: float = Field(default=10.0, description="Timeout in seconds for read queries.")
    write_timeout_s: float = Field(default=60.0, description="Timeout in seconds for write queries.")
    liveness_check_timeout_s: float = Field(
        default=30.0,
        description=(
            "Recheck a pooled Bolt connection idle longer than this before reusing it. "
            "0 disables the check (the driver's own default)."
        ),
    )


class ImportancePathRule(StrictSection):
    """A multiplicative ranking factor applied to results whose file path matches *glob*."""

    glob: str = Field(
        description="gitignore-style pattern matched against the repo-relative, forward-slashed "
        "file path (same dialect as [scope] and .atlasignore): 'src/**', 'wiki/decisions/', '*.md'."
    )
    factor: float = Field(
        gt=0.0, description="Multiplied into the result's rank score. >1 promotes, <1 demotes, 1.0 is a no-op."
    )


class ImportanceFrontmatterRule(StrictSection):
    """A multiplicative ranking factor applied to results whose frontmatter matches *key*/*value*."""

    key: str = Field(
        description="Frontmatter key, dot-separated for nesting ('metadata.type'). Resolved against the "
        "node's `frontmatter` map, falling back to a top-level node property — so keys promoted out of "
        "the map ('kind', 'tags') stay addressable by their frontmatter name."
    )
    value: str | None = Field(
        default=None,
        description="Value to match. A list-valued key matches on membership, a scalar on equality; "
        "string comparison is case-insensitive. Omit to match whenever the key is present and truthy.",
    )
    factor: float = Field(
        gt=0.0, description="Multiplied into the result's rank score. >1 promotes, <1 demotes, 1.0 is a no-op."
    )


# A product of user-supplied factors is unbounded, and the failure is silent: one
# mistyped `factor = 100` outranks every genuine signal in the fusion, and the result
# reads as a broken ranker rather than as bad config. Clamping keeps a typo survivable.
IMPORTANCE_FACTOR_MIN: float = 0.01
IMPORTANCE_FACTOR_MAX: float = 100.0


class ImportanceSettings(StrictSection):
    """Optional per-result ranking adjustments, applied as multipliers after RRF fusion.

    Every rule that matches contributes its factor, and the factors multiply -- two
    1.5x rules on one result give 2.25x, not 1.5x. Empty (the default) is a no-op:
    no rule lists means no matching work and byte-identical ranking.
    """

    paths: list[ImportancePathRule] = Field(default_factory=list)
    frontmatter: list[ImportanceFrontmatterRule] = Field(default_factory=list)

    def is_empty(self) -> bool:
        """True when no rules are configured -- lets the ranker skip matching entirely."""
        return not self.paths and not self.frontmatter


def matches_test_pattern(file_path: str, name: str, patterns: list[str]) -> bool:
    """Return True if *file_path*/*name* matches configured test file/entity patterns.

    Primitive-typed so callers that don't have a full ``SearchResult`` (e.g. raw
    graph.text_search()/vector_search() records) can reuse the same rule. It lives here,
    beside the patterns it reads, because the graph clients need it too: importing it from
    ``search.engine`` made ``import code_atlas.search`` a circular import.
    """
    fp = file_path.replace("\\", "/").lower()
    basename = fp.rsplit("/", 1)[-1] if "/" in fp else fp

    for pat in patterns:
        pat_lower = pat.lower()
        if pat_lower.endswith("/"):
            # Directory pattern — check if any path segment matches
            if f"/{pat_lower}" in f"/{fp}/" or fp.startswith(pat_lower):
                return True
        elif fnmatch.fnmatch(basename, pat_lower):
            return True

    # Also check entity name for test_* / *_test patterns
    name_lower = name.lower()
    return name_lower.startswith("test_") or name_lower.endswith("_test")


class SearchSettings(StrictSection):
    """Search and retrieval settings."""

    default_token_budget: int = Field(default=8000, description="Default token budget for context assembly.")
    max_token_budget: int = Field(default=32000, description="Maximum allowed token budget for context assembly.")
    tokenizer: str = Field(default="cl100k_base", description="Tiktoken encoding name for token counting.")
    test_filter: bool = Field(default=True, description="Exclude test files from results by default.")
    stub_filter: bool = Field(default=True, description="Exclude .pyi type stubs from results by default.")
    generated_filter: bool = Field(default=True, description="Exclude generated code patterns from results by default.")
    test_patterns: list[str] = Field(
        default_factory=lambda: ["test_*", "*_test.py", "tests/", "__tests__/"],
        description="Glob patterns matching test file paths.",
    )
    generated_patterns: list[str] = Field(
        default_factory=lambda: ["*_pb2.py", "*_pb2_grpc.py", "*.generated.*"],
        description="Glob patterns matching generated code file paths.",
    )
    max_caller_depth: int = Field(default=1, description="Default hop depth for caller/callee expansion.")
    max_callers: int = Field(default=10, description="Max callers to return before ranking/filtering.")
    max_siblings: int = Field(default=5, description="Max sibling entities in context expansion.")
    rrf_k: int = Field(default=60, description="RRF k parameter (higher = more weight to lower-ranked results).")
    default_weights: dict[str, float] = Field(
        default_factory=lambda: {"graph": 1.0, "vector": 1.0, "bm25": 1.0},
        description="Default per-channel weights for hybrid search RRF fusion.",
    )
    importance: ImportanceSettings = Field(
        default_factory=ImportanceSettings,
        description="Optional path- and frontmatter-based ranking multipliers.",
    )


class DetectorSettings(StrictSection):
    """Pattern detector settings."""

    enabled: list[str] = Field(
        default_factory=lambda: [
            "test_mapping",
            "class_overrides",
            "di_injection",
            # Emits EXPORTS (Module -> the Callable/TypeDef named in __all__). Registered
            # since it was written but never enabled, so the public-API surface every
            # __all__ already declares was captured as a property and never as an edge.
            "module_exports",
        ],
        description="Enabled pattern detectors.",
    )


class RationaleSettings(StrictSection):
    """Extraction of intent-bearing comments (``# NOTE:``, ``# WHY:``, ``# HACK:``).

    Matched comments are attached to the smallest enclosing entity as the
    ``rationale`` node property, and ADR/RFC references as ``citations``.
    Marker matching is case-sensitive and uppercase-only — ``Note:`` in
    ordinary prose is not a marker.

    Defaults mirror ``parsing.ast.DEFAULT_RATIONALE_MARKERS`` /
    ``DEFAULT_TASK_MARKERS`` / ``DEFAULT_CITATION_SCHEMES``, which are what a
    caller that passes no settings object gets.
    """

    enabled: bool = Field(default=True, description="Master switch for rationale extraction.")
    markers: list[str] = Field(
        default_factory=lambda: ["NOTE", "WHY", "HACK"],
        description="Uppercase comment markers treated as rationale.",
    )
    tasks: bool = Field(
        default=False,
        description="Also extract work-tracking markers (TODO/FIXME). Off by default — high volume, short lived.",
    )
    task_markers: list[str] = Field(
        default_factory=lambda: ["TODO", "FIXME"],
        description="Work-tracking markers, extracted only when 'tasks' is true.",
    )
    citations: bool = Field(default=True, description="Record ADR/RFC style references found in comments.")
    citation_schemes: list[str] = Field(
        default_factory=lambda: ["ADR", "RFC"],
        description="Reference schemes to record, e.g. 'ADR-0014' from 'see ADR 14'.",
    )


class IndexSettings(StrictSection):
    """Indexing delta settings."""

    delta_threshold: float = Field(
        default=0.3, description="If more than this fraction of files changed, fall back to full re-index."
    )
    git_signals_max_commits: int = Field(
        default=25,
        ge=0,
        description="How many commits back `--with-git-signals` mines. Each commit costs one `git diff` "
        "subprocess, so an unbounded walk grows with the repo forever. The mined counts describe this "
        "window, not all of history. 0 mines everything.",
    )
    stale_mode: Literal["warn", "lock", "ignore"] = Field(
        default="warn",
        description="Stale index behavior: 'warn' (annotate), 'lock' (refuse), 'ignore' (skip).",
    )
    max_source_chars: int = Field(
        default=48_000,
        description=(
            "Max characters for entity source text (0 to disable). Truncation happens in the "
            "post-parse pass, before the entity is stored, so this is also the ceiling on what "
            "an embedding can ever see: at the old 2000 it was ~500 tokens against a 2048-token "
            "model, no code entity could exceed the cap, and the EmbedChunk overflow path "
            "(ADR-0040) was unreachable. Measured across 33,654 embedded entities, 48,000 chars "
            "captures every one of them whole (~12,000 tokens, inside the 8-chunk budget even "
            "for a 2048-token model) and costs only 22% more than a 8,000 cap that would leave "
            "7% of them truncated. Raising this makes an unresolved [embeddings] max_input_tokens "
            "much more dangerous -- see that field. Mirrors parsing.ast.DEFAULT_MAX_SOURCE_CHARS "
            "(asserted by a unit test)."
        ),
    )
    max_doc_section_chars: int = Field(
        default=6000,
        ge=0,
        description=(
            "Body size past which a doc section is split into consecutive nodes (0 to disable). "
            "Headings are markdown's natural borders; a file without them yields one node holding "
            "the whole document, which is both over the embedding input cap and too coarse to "
            "return usefully."
        ),
    )
    max_parse_bytes: int = Field(
        default=1_048_576,
        description="Skip files larger than this many bytes instead of parsing them (0 disables the ceiling). "
        "Tree-sitter error recovery is superlinear, so one committed dump can stall indexing: an unparseable "
        "T-SQL dump measured 5s at 1 MiB, 45s at 2 MiB and 4min at 4 MiB. Must stay in sync with "
        "parsing.ast.DEFAULT_MAX_PARSE_BYTES (asserted by a unit test).",
    )
    file_hash_gate: bool = Field(default=True, description="Skip files whose content hash hasn't changed.")
    strip_whitespace: bool = Field(
        default=True, description="Normalize whitespace before hashing (ignores formatting-only changes)."
    )
    lease_wait_s: float = Field(
        default=600.0,
        description="Max seconds to wait for the indexer lease before standing down. "
        "Giving up immediately assumes whoever holds the lease will do the work, and that "
        "breaks precisely when it matters -- a holder that is killed mid-run leaves the lease "
        "to expire with the work undone and nothing to re-trigger it. A dead holder frees the "
        "lease within its 60s TTL, so this only has to outlast that plus an ordinary delta "
        "pass; a live holder genuinely covers the same work, which is why standing down after "
        "the wait is still correct. 0 restores fail-fast.",
    )
    drain_timeout_s: float = Field(
        default=600.0,
        description="Max seconds to wait for the AST/embed pipeline to drain after publishing. "
        "git_hash (the delta checkpoint) only advances on a full drain, so a run that times out "
        "here republishes the ENTIRE file set on the next invocation -- on top of whatever the "
        "timed-out run left undrained. A workload that structurally cannot drain within this "
        "window can never converge; raise it rather than retrying the default indefinitely.",
    )


class WorktreeSettings(StrictSection):
    """How linked git worktrees are indexed, and how many projects they may create.

    Each worktree indexes as its own ``<dir>@<branch>`` project: by default a full copy of the
    graph and its vectors, with ``overlay`` only what differs from the main checkout. Thirty
    full copies accumulated unnoticed and put Memgraph out of memory.
    """

    overlay: bool = Field(
        default=False,
        description="Experimental: store only the files that differ from the main checkout and read the "
        "rest through its index, instead of keeping a full copy per worktree (ADR-0057). Needs Memgraph and "
        "an indexed main checkout with the same extraction and embedding settings; otherwise the worktree "
        "falls back to a full copy. Known gaps: callers the worktree did not change are not re-pointed at "
        "functions it did, and a worktree does not follow the main checkout when that moves on. Read from "
        "the worktree's own configuration, so set it in the committed atlas.toml or as "
        "ATLAS_WORKTREES__OVERLAY; a gitignored atlas.local.toml does not reach new worktrees.",
    )
    max_projects: int = Field(
        default=8,
        ge=1,
        description="How many worktree projects one repository may hold. A new worktree's first index "
        "first removes what is safe to remove (checkout gone, switched to another branch, idle past "
        "idle_days), then applies on_limit if the repository is still at the cap.",
    )
    idle_days: float = Field(
        default=7.0,
        gt=0,
        description="Remove a worktree project nothing has indexed or watched for this long. An indexing "
        "session stamps its project hourly, so this only reaches checkouts nobody has open. Rebuilding "
        "one costs a full index but no embedding calls: vectors are copied from the main checkout.",
    )
    on_limit: Literal["error", "evict"] = Field(
        default="error",
        description="At the cap: 'error' refuses to index the new worktree and names what to remove; "
        "'evict' removes the least recently used worktree project instead, which that worktree pays "
        "for with a full rebuild the next time it is opened.",
    )


class ObservabilitySettings(StrictSection):
    """OpenTelemetry observability settings (requires ``[otel]`` extra)."""

    enabled: bool = Field(default=False, description="Enable OpenTelemetry tracing and metrics.")
    exporter: str = Field(default="otlp", description="Exporter type: 'otlp', 'console', or 'none'.")
    endpoint: str = Field(default="http://localhost:4317", description="OTLP collector endpoint.")
    service_name: str = Field(default="code-atlas", description="OTel service.name resource attribute.")
    sample_rate: float = Field(default=1.0, description="Trace sample rate (1.0 = all, 0.1 = 10%).")
    export_logs: bool = Field(
        default=True,
        description="Ship log records over OTLP alongside traces and metrics. Each record carries the "
        "active span's trace_id, so a log line and the span it happened inside are joined without a "
        "correlation id of our own. Only takes effect when `enabled` is true.",
    )
    log_level: str = Field(
        default="INFO",
        description="Minimum level for OTLP log export, separate from the console sink's level. "
        "DEBUG is useful locally and ruinous as remote volume -- a 60k-file index emits a line per file.",
    )


class WatcherSettings(StrictSection):
    """File watcher debounce settings.

    Sized for an agent editing every few seconds, not for a human saving once a minute. At
    5s / 30s / 10s each edit reset the debounce before it fired, so nothing was published
    until the agent paused: a function written at the start of a burst of edits 3s apart
    was not findable for 23s. At 1s / 5s / 2s every edit in that burst is findable in ~2.2s
    (watcher + parse + graph write, embedded SQLite). Embedding cost does not move with
    these: the embed stage keeps its own 10s window and coalesces repeated edits of one
    entity there, and an unchanged text is never re-embedded.
    """

    debounce_s: float = Field(default=1.0, description="Debounce timer in seconds (resets per change).")
    max_wait_s: float = Field(default=5.0, description="Max-wait ceiling in seconds (per batch).")
    cooldown_s: float = Field(default=2.0, description="Per-file cooldown after processing (seconds). 0 disables.")


class HealthSettings(StrictSection):
    """How long a health check waits before calling something down.

    Used by ``atlas health`` / ``atlas doctor``, the MCP ``health_check`` tool and the Claude Code
    session-start hook. Per machine -- whether a backend is local is not a fact about the
    codebase -- so it belongs in ``atlas.local.toml`` or ``ATLAS_HEALTH__*``.
    """

    connect_timeout_s: float = Field(
        default=1.0,
        gt=0.0,
        le=30.0,
        description="How long to wait for Memgraph or Valkey to answer before reporting it unreachable. "
        "The session-start hook pays this per connection attempt (a host that resolves to IPv6 and IPv4 "
        "gets two) before the first reply, whenever a backend is down. 1.0 suits backends on this machine; "
        "raise it (e.g. 5) for a remote backend that would otherwise be reported down while merely slow.",
    )
    check_timeout_s: float = Field(
        default=3.0,
        gt=0.0,
        le=120.0,
        description="How long `atlas health` waits for each remaining check once a backend answers: schema "
        "and project-status queries, the staleness check, and the embedding provider's round trip.",
    )


class McpSettings(StrictSection):
    """MCP server settings."""

    host: str = Field(default="127.0.0.1", description="Bind address for HTTP transports (ignored for stdio).")
    port: int = Field(default=8000, description="Bind port for HTTP transports (ignored for stdio).")
    transport: str = Field(default="stdio", description="Transport protocol: 'stdio' or 'streamable-http'.")
    strict: bool = Field(default=False, description="Refuse to start if embedding model mismatch.")
    auto_index: bool = Field(
        default=True,
        description="Let this MCP server index the checkout. Several sessions can leave it on: "
        "only the one holding the checkout's indexer lease runs the watcher, pipeline and catch-up, "
        "and the others stand by and take over if it exits. Set false (or pass --no-index) for a "
        "server that must never index -- something else then has to, a daemon or `atlas index "
        "--watch`, or nothing will index that checkout at all.",
    )


class RedisSettings(StrictSection):
    """Redis/Valkey connection settings for event bus."""

    host: str = Field(default="localhost", description="Redis/Valkey host.")
    port: int = Field(default=6379, description="Redis/Valkey port.")
    db: int = Field(default=0, description="Redis database number.")
    password: str = Field(default="", description="Redis/Valkey password.")
    stream_prefix: str = Field(default="atlas", description="Prefix for Redis Stream keys.")
    stream_maxlen: int = Field(
        default=100_000,
        description="Max entries per Redis Stream (XADD maxlen, approximate). Acked entries are "
        "deleted on ack, so this bounds only work not yet processed: a backstop against one project "
        "flooding the shared bus, not the steady-state size. Must exceed the largest expected publish "
        "backlog, because anything trimmed past it was never indexed. An entry costs ~227 bytes, so at "
        "100k a backlogged stream tops out near 23MB. 0 disables trimming.",
    )


class PostgresSettings(StrictSection):
    """Postgres connection settings for the queue backend (ADR-0056).

    One database serves every project: rows are keyed by project, the way Valkey keys
    are prefixed by it. The tables live in their own ``atlas_queue`` schema.
    """

    host: str = Field(default="localhost", description="Postgres host.")
    port: int = Field(default=5432, description="Postgres port.")
    user: str = Field(default="atlas", description="Postgres user.")
    password: SecretStr = Field(default=SecretStr(""), description="Postgres password.")
    database: str = Field(default="atlas", description="Postgres database name.")


def _one_of(configured: dict[str, object], axis: str, example: str) -> None:
    """Reject two backends on one axis, rather than inventing a precedence rule.

    A precedence rule is the failure this whole shape exists to remove: it would let a
    file say two things and quietly honour one.
    """
    named = sorted(k for k, v in configured.items() if v is not None)
    if len(named) > 1:
        listed = ", ".join(f"[backend.{axis}.{k}]" for k in named)
        msg = (
            f"{len(named)} {axis} backends are configured ({listed}); exactly one may be. "
            f"Delete all but the one you want, e.g. keep [backend.{axis}.{example}]. "
            f"Omit the section entirely to probe {example} and fall back to SQLite when unreachable."
        )
        raise ValueError(msg)


class GraphBackendSettings(StrictSection):
    """Which graph backend, and its connection settings, in one place.

    Declaring a section IS selecting it. The previous shape had
    ``backend.graph = "memgraph"`` decide the backend while a separate top-level
    ``[memgraph]`` held its settings -- so a fully configured Memgraph (host, port, tuned
    timeouts) was read and then not used, because the selector still said ``"auto"``.
    That is not hypothetical: it fell back to an empty embedded graph while Memgraph was
    running, rebuilt 214 MB of index and re-bought every vector, announced by one warning
    line.
    """

    @model_validator(mode="before")
    @classmethod
    def _false_means_undeclared(cls, data: Any) -> Any:
        """``memgraph = false`` un-declares a backend that a lower-precedence file declared.

        ``atlas.local.toml`` merges *per key* over ``atlas.toml``, so a machine that wants
        the embedded backend cannot simply declare it -- the committed section is still
        there and both would be set, which is the error above. TOML has no null, so
        ``false`` is the way to say "not this one" without editing a shared, committed
        file. ``true`` is meaningless here and rejected rather than read as "defaults".
        """
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for key, value in data.items():
            if value is False:
                out[key] = None
            elif value is True:
                msg = (
                    f"`{key} = true` is not a backend; write [backend.<axis>.{key}] to configure it, "
                    "or `false` to disable one a shared file declared."
                )
                raise ValueError(msg)
        return out

    memgraph: MemgraphSettings | None = Field(default=None, description="Use Memgraph, with these settings.")
    sqlite: SqliteBackendSettings | None = Field(default=None, description="Use the embedded SQLite graph.")

    @model_validator(mode="after")
    def _reject_two_backends(self) -> GraphBackendSettings:
        _one_of({"memgraph": self.memgraph, "sqlite": self.sqlite}, "graph", "memgraph")
        return self


class QueueBackendSettings(StrictSection):
    """Which event queue, and its connection settings. See :class:`GraphBackendSettings`."""

    @model_validator(mode="before")
    @classmethod
    def _false_means_undeclared(cls, data: Any) -> Any:
        """``memgraph = false`` un-declares a backend that a lower-precedence file declared.

        ``atlas.local.toml`` merges *per key* over ``atlas.toml``, so a machine that wants
        the embedded backend cannot simply declare it -- the committed section is still
        there and both would be set, which is the error above. TOML has no null, so
        ``false`` is the way to say "not this one" without editing a shared, committed
        file. ``true`` is meaningless here and rejected rather than read as "defaults".
        """
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for key, value in data.items():
            if value is False:
                out[key] = None
            elif value is True:
                msg = (
                    f"`{key} = true` is not a backend; write [backend.<axis>.{key}] to configure it, "
                    "or `false` to disable one a shared file declared."
                )
                raise ValueError(msg)
        return out

    valkey: RedisSettings | None = Field(default=None, description="Use Valkey/Redis, with these settings.")
    sqlite: SqliteBackendSettings | None = Field(default=None, description="Use the embedded SQLite queue.")
    postgres: PostgresSettings | None = Field(default=None, description="Use Postgres, with these settings.")

    @model_validator(mode="after")
    def _reject_two_backends(self) -> QueueBackendSettings:
        _one_of({"valkey": self.valkey, "sqlite": self.sqlite, "postgres": self.postgres}, "queue", "valkey")
        return self


class BackendSettings(StrictSection):
    """Backend selection for the graph store and event queue.

    Three states per axis, and the middle one is the point:

    * **no section** -- ``"auto"``. Probe the network backend (``GraphClient.ping()`` /
      ``EventBus.ping()``) and fall back to embedded SQLite when unreachable. The
      zero-config path, and the only one that can fall back.
    * **one section** -- that backend, and an unreachable one is an error. Nothing is
      rebuilt into ``.atlas/`` behind your back.
    * **two sections** -- a configuration error, not a precedence rule.
    """

    graph: GraphBackendSettings = Field(default_factory=GraphBackendSettings)
    queue: QueueBackendSettings = Field(default_factory=QueueBackendSettings)
    sqlite_data_dir: Path = Field(
        default=Path(".atlas"),
        description="Directory (relative to project_root) holding graph.sqlite3, queue.sqlite3 and ratelimit.sqlite3.",
    )

    @property
    def graph_choice(self) -> Literal["memgraph", "sqlite", "auto"]:
        """Which graph backend to build. ``"auto"`` means probe-then-fall-back."""
        if self.graph.memgraph is not None:
            return "memgraph"
        if self.graph.sqlite is not None:
            return "sqlite"
        return "auto"

    @property
    def queue_choice(self) -> Literal["valkey", "sqlite", "postgres", "auto"]:
        """Which event queue to build. ``"auto"`` means probe-then-fall-back.

        ``"auto"`` never probes Postgres: it is selected only by declaring it.
        """
        if self.queue.valkey is not None:
            return "valkey"
        if self.queue.sqlite is not None:
            return "sqlite"
        if self.queue.postgres is not None:
            return "postgres"
        return "auto"


class ProjectSettings(StrictSection):
    """Project identity overrides."""

    name: str | None = Field(
        default=None,
        description="Explicit project name override (see derive_project_name). Set this to "
        "disambiguate two checkouts that share a directory basename — otherwise they collide "
        "in the graph and event streams.",
    )


class ExtraVaultSettings(StrictSection):
    """A knowledge vault indexed as a sibling project alongside this repo's own vault.

    Used for the overspanning (cross-project) vault and the Claude Code
    harness memory directory — both are ordinary projects in the same graph,
    just rooted outside this repo.
    """

    path: str = Field(description="Filesystem path to the vault root (absolute, or ~-expanded).")
    project_name: str = Field(description="Project name this vault indexes under (see derive_project_name).")


class KnowledgeSettings(StrictSection):
    """Knowledge vault settings — the Obsidian-compatible note vault living alongside code."""

    vault_path: str = Field(
        default="wiki",
        description="Repo-relative path to this project's knowledge vault. This directory IS the "
        "vault — frontmatter-triggered note mode lets ordinary docs and vault notes coexist in the same tree.",
    )
    extra_vaults: list[ExtraVaultSettings] = Field(
        default_factory=list,
        description="Additional vaults (global overspanning vault, harness memory dir) indexed as "
        "sibling projects in the same graph. Always included in query scope alongside the current project. "
        "Each gets its own live FileWatcher instance (multi-root watching) plus a one-time startup "
        "catch-up scan — see DaemonManager.start().",
    )

    @model_validator(mode="after")
    def _validate_extra_vaults_unique(self) -> KnowledgeSettings:
        seen_names: set[str] = set()
        seen_paths: set[Path] = set()
        for vault in self.extra_vaults:
            if vault.project_name in seen_names:
                msg = f"Duplicate [knowledge] extra_vaults project_name: '{vault.project_name}'"
                raise ValueError(msg)
            seen_names.add(vault.project_name)

            resolved_path = Path(vault.path).expanduser().resolve()
            if resolved_path in seen_paths:
                msg = f"Duplicate [knowledge] extra_vaults path (resolves to {resolved_path}): '{vault.path}'"
                raise ValueError(msg)
            seen_paths.add(resolved_path)
        return self


class AtlasSettings(BaseSettings):
    """Root configuration for Code Atlas."""

    model_config = SettingsConfigDict(
        # No `toml_file` here on purpose. Discovery is dynamic -- settings_customise_sources
        # below finds the file relative to the *target* project_root and constructs each
        # source with an explicit path -- so a static default would be dead config that
        # reads as if the cwd's atlas.toml were loaded. pydantic-settings warned about it
        # for exactly that reason: it could see the key and no matching source.
        #
        # `pyproject_toml_table_header` stays because it is genuinely read --
        # PyprojectTomlConfigSettingsSource drills into model_config for it. That one's
        # warning is a false positive (the source is added conditionally, so pydantic
        # cannot see it) and is filtered in pyproject.toml.
        pyproject_toml_table_header=("tool", "atlas"),
        env_prefix="ATLAS_",
        env_nested_delimiter="__",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,  # noqa: ARG003
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Discover atlas.toml (or a pyproject.toml [tool.atlas] fallback) relative to the
        # target project_root when one is explicitly passed (`atlas index <other-path>`),
        # and otherwise relative to the project root this process would resolve anyway --
        # never the process cwd (ATL-156).
        #
        # cwd was the old fallback, and it split identity from configuration: project
        # identity has always come from the git root (`_default_project_root`, and
        # `_explicit_project_name` discovering from that root), while config came from
        # wherever the process happened to start. So `atlas mcp` run in `apps/web` of a
        # monorepo got the SAME project name, graph and indexer lease as one run at the
        # root, with different settings -- two writers addressing the same nodes, and
        # whichever ran last decided what the graph held. Worse than two separate
        # projects, which at least show up as two rows in `atlas status`.
        init_kwargs = getattr(init_settings, "init_kwargs", {})
        target_root = init_kwargs.get("project_root")
        search_root = Path(target_root) if target_root else _default_project_root()
        config_match = _find_atlas_toml(search_root)
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]

        # `atlas.local.toml`, ahead of the shared file so it wins per key (ATL-157).
        # Repo-specific settings (scope, detectors, monorepo layout) belong in the
        # committed file; infrastructure that differs per machine ([redis], [memgraph],
        # [embeddings], [backend]) belongs here or in ATLAS_* variables, which outrank
        # both. Beside the file discovery settled on -- never searched for on its own up
        # the tree, which would reintroduce the ambiguity above.
        local_path = (config_match.path.parent if config_match is not None else search_root) / _LOCAL_CONFIG_NAME
        if local_path.is_file():
            sources.append(TomlConfigSettingsSource(settings_cls, toml_file=local_path))

        if config_match is not None:
            if config_match.table_header:
                # pyproject.toml [tool.atlas] fallback — PyprojectTomlConfigSettingsSource
                # drills into model_config's pyproject_toml_table_header before matching
                # fields, unlike plain TomlConfigSettingsSource which has no table-header
                # concept at all (root-level keys only).
                sources.append(PyprojectTomlConfigSettingsSource(settings_cls, toml_file=config_match.path))
            else:
                sources.append(TomlConfigSettingsSource(settings_cls, toml_file=config_match.path))
        sources.append(file_secret_settings)
        return tuple(sources)

    project_root: Path = Field(default_factory=_default_project_root, description="Project root path.")
    project: ProjectSettings = Field(default_factory=ProjectSettings)
    scope: ScopeSettings = Field(default_factory=ScopeSettings)
    libraries: LibrarySettings = Field(default_factory=LibrarySettings)
    monorepo: MonorepoSettings = Field(default_factory=MonorepoSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    backend: BackendSettings = Field(default_factory=BackendSettings)
    index: IndexSettings = Field(default_factory=IndexSettings)
    worktrees: WorktreeSettings = Field(default_factory=WorktreeSettings)
    rationale: RationaleSettings = Field(default_factory=RationaleSettings)
    watcher: WatcherSettings = Field(default_factory=WatcherSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    knowledge: KnowledgeSettings = Field(default_factory=KnowledgeSettings)
    detectors: DetectorSettings = Field(default_factory=DetectorSettings)
    mcp: McpSettings = Field(default_factory=McpSettings)
    health: HealthSettings = Field(default_factory=HealthSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    @cached_property
    def memgraph(self) -> MemgraphSettings:
        """The Memgraph connection settings in effect.

        Defaults when no ``[backend.graph.memgraph]`` is declared, because ``"auto"`` still
        has to *probe* Memgraph before falling back -- it needs an address for a backend it
        may not end up using. Readers are unchanged by the move; only the file shape and
        the selection did.
        """
        return self.backend.graph.memgraph or MemgraphSettings()

    @cached_property
    def redis(self) -> RedisSettings:
        """The Valkey/Redis connection settings in effect. See :attr:`memgraph`."""
        return self.backend.queue.valkey or RedisSettings()

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_backend_sections(cls, data: Any) -> Any:
        """Say what to write instead, rather than "extra inputs are not permitted".

        ``StrictSection`` would reject a top-level ``[memgraph]``/``[redis]`` anyway, and
        that is the right failure -- loud, never a silent fallback. But the generic message
        names the key and not the rewrite, and a user with one config per project in a
        monorepo would have to work it out six times.
        """
        if not isinstance(data, dict):
            return data
        legacy = {axis: data[axis] for axis in ("memgraph", "redis") if axis in data}
        if not legacy:
            return data
        raise ValueError(_legacy_backend_message(legacy))


_LEGACY_BACKEND_AXIS = {"memgraph": ("graph", "memgraph"), "redis": ("queue", "valkey")}


def _legacy_backend_message(legacy: dict[str, Any]) -> str:
    """Render the user's own values in the shape that replaced them."""
    lines = [
        "Top-level [memgraph] / [redis] sections were replaced by [backend.<axis>.<name>],",
        "so that configuring a backend is the same act as selecting it. Previously these",
        "sections were read while `backend.graph`/`backend.queue` still decided, and a",
        "fully configured Memgraph could be parsed and then not used.",
        "",
        "Rewrite in atlas.toml (or atlas.local.toml):",
        "",
    ]
    for key, values in legacy.items():
        axis, name = _LEGACY_BACKEND_AXIS[key]
        lines.append(f"    [backend.{axis}.{name}]")
        if isinstance(values, dict):
            for field, value in values.items():
                rendered = (
                    f'"{value}"' if isinstance(value, str) else str(value).lower() if isinstance(value, bool) else value
                )
                lines.append(f"    {field} = {rendered}")
        lines.append("")
    lines += [
        "Declaring the section selects that backend, and an unreachable one now fails",
        "instead of rebuilding the graph into .atlas/ and re-buying every embedding.",
        "Omit the section entirely to keep the old probe-then-fall-back behaviour.",
        "",
        "Environment variables move the same way:",
        "    ATLAS_MEMGRAPH__HOST      ->  ATLAS_BACKEND__GRAPH__MEMGRAPH__HOST",
        "    ATLAS_REDIS__HOST         ->  ATLAS_BACKEND__QUEUE__VALKEY__HOST",
    ]
    return "\n".join(lines)


def extraction_key(settings: AtlasSettings) -> str:
    """Short digest of everything that decides what a parse produces for identical bytes.

    Folded into the file-hash gate's key by ``indexing.consumers._compute_file_hash`` and
    stored on the ``Project`` node so ``_decide_delta_mode`` can open enumeration when it
    moves. That is the whole mechanism of ADR-0042 decision 5: the gate invalidates itself
    when extraction changes, instead of a migration clearing 845 stored hashes by hand.

    Membership below is a decision, not a sweep. A key that covers *some*
    extraction-affecting configuration is worse than one that covers none, because it
    looks complete -- so both lists are exhaustive as of this writing, and adding a
    setting means deciding which list it joins.

    **IN** -- every input ``parse_file`` reads, plus the detector pass that only runs for
    a file the gate let through:

    - ``index.max_source_chars``, ``index.max_doc_section_chars``, ``index.max_parse_bytes``
      -- the three caps threaded into ``parse_file``. The first is the 2026-08-31 incident
      that motivated this story; the second changes how many nodes a document becomes; the
      third decides whether a file is parsed at all.
    - ``detectors.enabled`` -- decides which TESTS / OVERRIDES / EXPORTS / INJECTED_INTO
      edges a parsed file contributes. Keyed on the *configured names*, so a detector whose
      registry entry fails to import is not covered (``get_enabled_detectors`` skips
      unknown names silently); that is a code change, and code changes are the epoch's job.
    - every ``rationale.*`` field -- ``_resolve_rationale_markers`` reads all six, and what
      it returns changes each entity's ``rationale``/``citations`` and therefore its
      ``content_hash``. The raw six rather than the resolved pair: resolving them lives in
      ``parsing.ast``, which imports tree-sitter, and this module must not (pinned by
      ``tests/unit/search/test_embeddings.py``). So editing ``task_markers`` while
      ``tasks`` is false re-parses for nothing -- deliberate, because over-covering costs
      one spurious re-parse and under-covering leaves the graph silently wrong.

    **OUT**, and none of these is an oversight:

    - ``index.strip_whitespace`` -- it changes what is *hashed*, not what is parsed.
      ``_compute_file_hash`` already normalizes on it, so every stored hash moves when it
      flips; folding it in here would double-count. ``parse_file`` receives the raw bytes
      and never sees the flag.
    - ``knowledge.vault_path`` -- never reaches the parser. Note mode is triggered by a
      file's frontmatter, not by its directory, so this only names roots for dream mode
      and the vault watcher. Including it would re-parse every project when someone renames
      their vault directory, for zero extraction change.
    - ``scope.*``, ``monorepo.*``, ``project.name``, ``project_root`` -- enumeration and
      project identity. The gate is keyed ``(project_name, file_path)`` and self-heals: a
      newly in-scope or newly renamed file has no stored hash under that key, so it parses.
    - ``embeddings.*``, ``search.*`` -- downstream of extraction. Embedding inputs are
      gated by ``embed_hash`` (ADR-0042's layer 3) and ranking is applied at query time.
    - ``index.file_hash_gate``, ``delta_threshold``, ``stale_mode``, ``lease_wait_s``,
      ``drain_timeout_s``, ``backend.*``, ``memgraph.*``, ``redis.*``, ``watcher.*``,
      ``mcp.*``, ``observability.*``, ``libraries.*`` -- pipeline control and transport.

    Everything about extraction that no setting can express -- a language handler, a new
    grammar, the uid scheme, ``_compute_content_hash``'s formula, a detector's
    implementation -- is covered by ``schema.EXTRACTION_EPOCH``, which is the primary half
    of this key rather than a backstop for the config half.

    The value must be **stable across runs and processes** for identical configuration, or
    the daemon re-parses the whole project forever at watcher cadence and it reads as a
    performance regression rather than a key that moved. So: lists are sorted (extraction
    reads markers as a ``frozenset`` and merely iterates the detector list, so their order
    is not output-bearing, while an ``atlas.toml`` reorder must not re-parse the world),
    the payload is rendered with ``sort_keys=True``, and the digest is ``hashlib`` and
    never ``hash()``, which is salted per process.
    """
    payload = {
        "epoch": schema.EXTRACTION_EPOCH,
        "detectors.enabled": sorted(settings.detectors.enabled),
        "index.max_doc_section_chars": settings.index.max_doc_section_chars,
        "index.max_parse_bytes": settings.index.max_parse_bytes,
        "index.max_source_chars": settings.index.max_source_chars,
        "rationale.citation_schemes": sorted(settings.rationale.citation_schemes),
        "rationale.citations": settings.rationale.citations,
        "rationale.enabled": settings.rationale.enabled,
        "rationale.markers": sorted(settings.rationale.markers),
        "rationale.task_markers": sorted(settings.rationale.task_markers),
        "rationale.tasks": settings.rationale.tasks,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


_DATA_DIR_GITIGNORE = """# The embedded backend's databases: a local index of this checkout, rebuilt by
# `atlas index`. Machine-specific and often gigabytes, so it is never shared.
#
# Written by Code Atlas the first time the directory is created. Delete it if your
# team decides to commit the index; nothing recreates it once the directory exists.
*
"""


def ensure_sqlite_data_dir(settings: AtlasSettings) -> Path:
    """Create the embedded backend's data directory, ignoring it from git on first use.

    `.atlas/` holds a rebuildable, machine-specific index — a different embedding model,
    a different absolute path, a different checkout all produce a different database, and
    it is measured in hundreds of megabytes. It is the same class of thing as `.venv`,
    and the repo's own `.gitignore` is the wrong place to say so: that file is the team's,
    and whether a *user* runs the embedded backend at all is not a team decision.

    So the directory ignores itself. `*` rather than naming the files, because the set
    grows (graph, queue, ratelimit, and whatever a future backend adds) and a list that
    has to be maintained is a list that will miss one.

    Written only when the directory does not yet exist. A `.gitignore` a user edited --
    or deleted, having decided to commit the index -- must not come back on the next run.
    """
    data_dir = settings.project_root / settings.backend.sqlite_data_dir
    if data_dir.exists():
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        (data_dir / ".gitignore").write_text(_DATA_DIR_GITIGNORE, encoding="utf-8")
    except OSError as exc:  # a read-only or exotic filesystem must not fail indexing
        logger.debug("Could not write {}/.gitignore: {}", data_dir, exc)
    return data_dir
