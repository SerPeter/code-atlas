"""Python indexer — scans files and drives the event pipeline for atlas index."""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import functools
import json
import os
import re
import subprocess
import time
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from importlib.metadata import distributions, packages_distributions
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

import pathspec
import yaml
from loguru import logger

from code_atlas.backends import use_queue
from code_atlas.backends.sqlite_graph import SqliteGraphClient
from code_atlas.backends.sqlite_queue import SqliteEventBus
from code_atlas.events import (
    EmbedDirty,
    EntityRef,
    Event,
    EventBus,
    FileChanged,
    IndexerBusyError,
    Significance,
    Topic,
    hold_indexer_lease,
)
from code_atlas.graph.protocol import OverlayContext
from code_atlas.hooks import main_checkout
from code_atlas.indexing.consumers import (
    RAW_HASH_EPOCH,
    ASTConsumer,
    BatchPolicy,
    EmbedConsumer,
    _compute_raw_hash,
    within,
)
from code_atlas.indexing.stubs import read_package_stubs
from code_atlas.parsing.ast import get_language_for_file
from code_atlas.parsing.languages.python import module_qualified_name
from code_atlas.schema import (
    ECOSYSTEM_DOCKER,
    ECOSYSTEM_PYPI,
    external_qualified_name,
    split_image_reference,
)
from code_atlas.search.embeddings import EmbedClient, EmbeddingError, EmbedPolicy
from code_atlas.settings import (
    AtlasSettings,
    EmbeddingSettings,
    derive_project_name,
    extraction_key,
    find_git_root,
    get_worktree_branch,
    resolve_git_dir,
)
from code_atlas.telemetry import get_metrics, get_tracer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Iterable, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager
    from typing import Literal, Protocol

    from code_atlas.graph.protocol import GraphBackend

    class _HasProgress(Protocol):
        """Anything teardown can ask "are you still working?".

        Structural on purpose: only the heartbeat is read, so the waiter does not
        need to import a concrete consumer, and a test double is a legitimate
        implementation rather than something to cast around.
        """

        @property
        def progress_at(self) -> float: ...

    from code_atlas.graph.client import GraphClient
    from code_atlas.search.ratelimit import Limiter
    from code_atlas.settings import MonorepoSettings

    type ManifestParser = Callable[[str], dict[str, str]]
    """Parses dependency-manifest text into import-space name → version constraint."""

    type OpenBus = Callable[[str], AbstractAsyncContextManager[Any]]
    """Opens the queue bus bound to a project, given its name: whose lease and streams to use."""

    # A judge, handed the graph's Project records as they are now, says why a group may still
    # go ("" keeps it) and which projects it consists of at this moment.
    type _Judge = Callable[[list[dict[str, Any]]], Awaitable[tuple[str, tuple[str, ...]]]]

_tracer = get_tracer(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectedProject:
    """A detected sub-project within a monorepo."""

    name: str  # project_name for the graph
    path: str  # relative POSIX path from monorepo root
    root: Path  # absolute path
    marker: str  # which marker file (or "explicit")


_DEFAULT_EXCLUDE: list[str] = [
    # Version control
    ".git/",
    ".hg/",
    ".svn/",
    ".bzr/",
    ".fossil/",
    # IDE / editor
    ".idea/",
    ".vscode/",
    ".vs/",
    ".eclipse/",
    # Python
    "__pycache__/",
    ".venv/",
    "venv/",
    ".eggs/",
    "*.pyc",
    "*.pyo",
    ".mypy_cache/",
    ".ruff_cache/",
    ".pytest_cache/",
    ".pytype/",
    ".tox/",
    ".nox/",
    "site-packages/",
    "__pypackages__/",
    ".pdm-build/",
    # JavaScript / TypeScript
    "node_modules/",
    "bower_components/",
    ".next/",
    ".nuxt/",
    ".svelte-kit/",
    # Rust
    "target/",
    # Java / JVM
    ".gradle/",
    # General build / dist
    "build/",
    "dist/",
    "out/",
    "vendor/",
    # Environment / config
    ".env/",
    ".direnv/",
    # Caches
    ".cache/",
    ".parcel-cache/",
    ".turbo/",
    # AI agents
    ".claude/",
    ".cursor/",
    ".copilot/",
    # Generated HTML reports. Reachable only now that *.html is indexable, and
    # each is hundreds of machine-written files with no architectural signal.
    "htmlcov/",
    "coverage-html/",
    # Salesforce static resources: vendored third-party bundles, often minified,
    # the SFDX equivalent of node_modules.
    "staticresources/",
    # Code Atlas
    ".atlas/",
    # Terraform provider cache — the .tf equivalent of node_modules, and now
    # reachable because *.tf/*.hcl are indexable.
    ".terraform/",
    # Lock / generated manifests. Machine-written, enormous, and semantically
    # empty; they exist here rather than being left to .gitignore because
    # lockfiles are deliberately *committed*, so .gitignore never covers them.
    # Only the ones whose suffix is now indexable can actually reach the
    # scanner (package-lock.json, pnpm-lock.yaml, .terraform.lock.hcl); the
    # rest are listed defensively so a future *.lock include cannot regress.
    "package-lock.json",
    "npm-shrinkwrap.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "Cargo.lock",
    "composer.lock",
    "Gemfile.lock",
    ".terraform.lock.hcl",
    "*.min.json",
    # Secret-bearing files. This deny-list is a HARD BACKSTOP, not a convenience:
    # widening the include list to *.yaml/*.json/*.toml/*.tfvars made files like
    # secrets.yaml and gcp-key.json reachable by the scanner for the first time,
    # and an indexed entity is also an *embedded* one — its content leaves the
    # machine for the embedding API. Verified before this list existed:
    # secrets.yaml, gcp-key.json, service-account.json, local.settings.json,
    # terraform.tfvars and credentials.toml all passed is_included().
    #
    # .gitignore is NOT an adequate substitute. It is the usual place these are
    # hidden, but atlas never reads .git/info/exclude or core.excludesFile, drops
    # the repo-root .gitignore entirely when a monorepo sub-project is rooted in a
    # subdirectory, and matches case-sensitively where git on Windows does not —
    # so any of those alone re-exposes the file. Deny by name here regardless.
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.keystore",
    "*.jks",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    ".npmrc",
    ".netrc",
    ".pypirc",
    "credentials",
    "credentials.*",
    "secrets.*",
    "secret.*",
    "*-secrets.*",
    "*.secrets.*",
    "service-account*.json",
    "*-key.json",
    "*.tfvars",
    "*.tfvars.json",
    "local.settings.json",
    ".ssh/",
    ".aws/",
    ".gnupg/",
]

_DEFAULT_INCLUDE: list[str] = [
    # Python
    "*.py",
    "*.pyi",
    # TypeScript / JavaScript
    "*.ts",
    "*.tsx",
    "*.js",
    "*.jsx",
    "*.mjs",
    "*.cjs",
    # Go
    "*.go",
    # Rust
    "*.rs",
    # C / C++
    "*.c",
    "*.h",
    "*.cpp",
    "*.cc",
    "*.cxx",
    "*.hpp",
    "*.hxx",
    "*.hh",
    # Java
    "*.java",
    # C#
    "*.cs",
    # Ruby
    "*.rb",
    "*.rake",
    "*.gemspec",
    # PHP
    "*.php",
    # Markdown (documentation indexing)
    "*.md",
    # Terraform / HCL
    "*.tf",
    "*.tfvars",
    "*.hcl",
    # Shell
    "*.sh",
    "*.bash",
    "*.zsh",
    # Container builds. Extensionless variants are dispatched by
    # LanguageConfig.filenames, not by suffix — both casings are listed because
    # pathspec matching is case-sensitive while filename dispatch lowercases
    # the basename, so the registry key is always the lowercase form.
    "*.dockerfile",
    "*.containerfile",
    "Dockerfile",
    "dockerfile",
    "Containerfile",
    "containerfile",
    # SQL
    "*.sql",
    # Power BI semantic model (TMDL)
    "*.tmdl",
    # Structured config / data. Deliberately broad — see the volume note below.
    "*.yaml",
    "*.yml",
    "*.json",
    "*.toml",
    "*.xml",
    # Salesforce Apex. Registered ahead of the parser module so the scope
    # plumbing lands once; until an apex language module exists these files
    # pass is_included() but are dropped by scan()'s language-support gate.
    "*.cls",
    "*.trigger",
    # Markup. Included globally rather than only under `lwc/` because an
    # extension is matched by suffix, and a template that fell outside the
    # allowlist would never reach the watcher either. `markup.py` is what keeps
    # this cheap: a page that is not an LWC template mints exactly one node.
    "*.html",
    "*.htm",
    # Aura bundles and Visualforce, parsed by the same grammar as an LWC template.
    # `.app` is two formats: `aura/<B>/<B>.app` is markup while
    # `applications/<N>.app` is XML metadata, and `markup.py` tells them apart by
    # the directory rather than by the suffix.
    "*.cmp",
    "*.app",
    "*.evt",
    "*.intf",
    "*.page",
    "*.component",
]

# NOTE: the config/data globs above (*.yaml, *.yml, *.json, *.toml, *.xml) put
# every committed config file in every repo into indexing scope by default. That
# is a deliberate trade: those files carry real architectural signal (CI
# pipelines, k8s manifests, compose topologies) that the graph cannot see
# otherwise. The cost is bounded by three things and no more:
#   1. .gitignore is always applied (_build_exclude_spec), so build output and
#      test artefacts — the bulk of generated config noise — are already gone.
#   2. Committed lockfiles, which .gitignore by definition does not cover, are
#      excluded explicitly in _DEFAULT_EXCLUDE above.
#   3. A parser that recognises no dialect in a file returns an empty
#      ParsedFile, which creates no nodes and therefore no embeddings.
# What remains is per-file scan + hash + one tree-sitter parse on first index
# (amortised to a hash check afterwards), plus a larger denominator in the
# delta_threshold ratio that decides full-vs-incremental reindex. Users who do
# not want config indexed at all should set `[scope] include` in atlas.toml.

# Directories to always skip during sub-project detection walk
_DETECT_PRUNE_DIRS = frozenset(d.rstrip("/") for d in _DEFAULT_EXCLUDE if d.endswith("/"))


# ---------------------------------------------------------------------------
# Monorepo sub-project detection
# ---------------------------------------------------------------------------


def _resolve_project_name(
    proj: DetectedProject,
    path: str,
    name_counts: dict[str, list[str]],
) -> DetectedProject:
    """Resolve a DetectedProject's name, handling collisions."""
    if proj.name:
        return proj
    base = path.rsplit("/", 1)[-1]
    resolved = path.replace("/", "-") if len(name_counts.get(base, [])) > 1 else base
    return DetectedProject(name=resolved, path=proj.path, root=proj.root, marker=proj.marker)


def detect_sub_projects(
    project_root: Path,
    monorepo_settings: MonorepoSettings,
) -> list[DetectedProject]:
    """Detect sub-projects within a monorepo root.

    1. Start with explicit ``monorepo_settings.projects`` entries.
    2. If ``auto_detect`` is True, walk the tree looking for marker files.
    3. Skip the root directory itself (root = the monorepo, not a sub-project).
    4. Prune default-excluded directories during the walk.
    5. Explicit entries override auto-detected at the same path.
    6. Naming: basename of path. On collision, use ``path.replace("/", "-")``.
    7. Sort by path depth (shallow first).
    """
    root = project_root.resolve()

    # 1. Explicit projects
    explicit_by_path: dict[str, DetectedProject] = {}
    for entry in monorepo_settings.projects:
        raw_path = entry.get("path", "").replace("\\", "/").strip("/")
        if not raw_path:
            continue
        name = entry.get("name", "") or raw_path.replace("/", "-")
        explicit_by_path[raw_path] = DetectedProject(
            name=name,
            path=raw_path,
            root=root / raw_path.replace("/", os.sep),
            marker="explicit",
        )

    # 2. Auto-detect
    auto_by_path: dict[str, DetectedProject] = {}
    if monorepo_settings.auto_detect:
        markers = set(monorepo_settings.markers)
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = Path(dirpath).relative_to(root).as_posix()
            if rel_dir == ".":
                # Skip root — prune excluded dirs
                dirnames[:] = [d for d in dirnames if d not in _DETECT_PRUNE_DIRS]
                continue

            # Prune excluded dirs
            dirnames[:] = [d for d in dirnames if d not in _DETECT_PRUNE_DIRS]

            # Check for marker files
            matched_markers = markers & set(filenames)
            if matched_markers:
                marker = min(matched_markers)  # deterministic
                if rel_dir not in explicit_by_path:
                    auto_by_path[rel_dir] = DetectedProject(
                        name="",  # placeholder — resolved below
                        path=rel_dir,
                        root=root / rel_dir.replace("/", os.sep),
                        marker=marker,
                    )

    # 3. Merge: explicit overrides auto-detected at same path
    all_paths: dict[str, DetectedProject] = {**auto_by_path, **explicit_by_path}

    # 4. Resolve names (basename, with collision fallback to full-path-dashed)
    name_counts: dict[str, list[str]] = {}
    for path, proj in all_paths.items():
        base = proj.name or path.rsplit("/", 1)[-1]
        name_counts.setdefault(base, []).append(path)

    result: list[DetectedProject] = []
    for path, proj in all_paths.items():
        result.append(_resolve_project_name(proj, path, name_counts))

    # 5. Sort by path depth (shallow first), then alphabetically
    result.sort(key=lambda dp: (dp.path.count("/"), dp.path))
    return result


def classify_file_project(rel_path: str, sub_projects: list[DetectedProject]) -> DetectedProject | None:
    """Return the most specific (longest path prefix) sub-project owning *rel_path*.

    Returns ``None`` if the file doesn't belong to any sub-project.
    """
    best: DetectedProject | None = None
    best_len = -1
    for proj in sub_projects:
        prefix = proj.path
        if (rel_path == prefix or rel_path.startswith(prefix + "/")) and len(prefix) > best_len:
            best_len = len(prefix)
            best = proj
    return best


@dataclass(frozen=True)
class DeltaStats:
    """File- and entity-level delta statistics for an indexing run."""

    files_added: int = 0
    files_modified: int = 0
    files_deleted: int = 0
    entities_added: int = 0
    entities_modified: int = 0
    entities_deleted: int = 0
    entities_unchanged: int = 0


@dataclass(frozen=True)
class IndexResult:
    """Summary of an indexing run."""

    files_scanned: int
    files_published: int
    entities_total: int
    duration_s: float
    mode: str = "full"  # "full" | "delta"
    delta_stats: DeltaStats | None = None
    drained: bool = True  # False when the pipeline drain timed out; git_hash was NOT advanced
    # extension -> count of files the scope wanted but no installed grammar could read.
    # Empty on a complete install; non-empty means the index is partial BY INSTALL, which
    # the caller must say out loud rather than reporting a clean run (ATL-110).
    skipped_no_grammar: dict[str, int] = field(default_factory=dict)


async def _record_architecture_snapshot(
    graph: GraphBackend, project_name: str, git_hash: str, skipped_no_grammar: dict[str, int]
) -> None:
    """Capture the architecture-health numbers for this index run.

    On the index path, not the view path. Computing these when someone opens a page would
    make the history a record of who looked at it rather than of how the code changed.

    Every failure is swallowed: this is telemetry about the run, and it must not be able
    to fail the run. The snapshot carries the module count and any language whose grammar
    was missing, because a propagation cost that rose when C++ extraction improved is not
    a codebase that decayed — without the coverage the two are indistinguishable.

    An overlay worktree records none: its numbers would be its base's plus a diff, read
    physically, and a history in the overlay's own view is deferred (plan G11).
    """
    try:
        inputs = await graph.get_view_inputs(project_name)
        if inputs and inputs.get("mode") == "overlay":
            return
        from code_atlas.graph.protocol import View  # noqa: PLC0415
        from code_atlas.server.analysis import fetch_architecture_pairs  # noqa: PLC0415
        from code_atlas.server.architecture import analyse  # noqa: PLC0415
        from code_atlas.server.architecture_history import record, snapshot_from_metrics  # noqa: PLC0415

        # Same edge source and defaults as the architecture page (production
        # modules, structural+resolved evidence) — the history used to record the
        # near-empty direct Module->Module import edges, so its numbers were not
        # comparable to anything the page showed. The trend view's own guard
        # marks the definition switch "unclear" once, since the module count jumps.
        source = await fetch_architecture_pairs(graph, project_name, view=View.base([project_name]))
        edges = sorted(source.pairs)
        if not edges:
            return
        nodes = sorted({n for edge in edges for n in edge})
        snapshot = snapshot_from_metrics(
            analyse(nodes, edges),
            commit=git_hash,
            skipped_languages=tuple(sorted(skipped_no_grammar)),
        )
        await record(graph, project_name, snapshot)
    except Exception as exc:  # telemetry may never break indexing
        logger.debug("Skipped architecture snapshot for {}: {}", project_name, exc)


# ---------------------------------------------------------------------------
# File scope filter (cached, reusable)
# ---------------------------------------------------------------------------


class FileScope:
    """Cached, reusable file scope filter.

    Compiles ignore patterns once on construction and supports nested
    ``.gitignore`` files discovered during :meth:`scan`.  The
    :meth:`is_included` method can be called independently (e.g. by a
    file watcher) without re-reading ignore files.

    Uses ruff-style include/exclude semantics:
      - ``exclude`` replaces ``_DEFAULT_EXCLUDE``; ``extend_exclude`` appends.
      - ``include`` replaces ``_DEFAULT_INCLUDE``; ``extend_include`` appends.
      - ``.gitignore`` and ``.atlasignore`` always apply regardless of ``exclude``.
    """

    def __init__(
        self,
        project_root: str | Path,
        settings: AtlasSettings,
        scope_paths: list[str] | None = None,
    ) -> None:
        self._root = Path(project_root).resolve()
        self._exclude_spec = self._build_exclude_spec(settings)
        self._include_spec = self._build_include_spec(settings)
        self._include_prefixes = self._build_include_prefixes(scope_paths, settings)
        # Nested gitignore specs, discovered lazily (see _check_nested_gitignore)
        self._nested_specs: dict[str, pathspec.PathSpec] = {}
        self._nested_checked: set[str] = set()
        # extension -> files the scope wanted but no installed grammar could read.
        # Populated by scan(); read by the caller to tell "no code here" apart from
        # "you did not install the extra" (ATL-110).
        self.skipped_no_grammar: Counter[str] = Counter()

    # -- public API ----------------------------------------------------------

    def scan(self) -> list[str]:
        """Walk the project tree and return sorted relative POSIX paths.

        Files are filtered through the global ignore spec, nested
        ``.gitignore`` files, include-path prefixes, and language support.

        Also refreshes :attr:`skipped_no_grammar`, so a caller can report a partial
        index rather than a clean one. Reset per call — a scope is reusable, and a
        stale count would outlive the scan it describes.
        """
        self.skipped_no_grammar.clear()
        result: list[str] = []

        for dirpath, dirnames, filenames in os.walk(self._root):
            rel_dir = Path(dirpath).relative_to(self._root).as_posix()
            if rel_dir == ".":
                rel_dir = ""

            # Discover nested .gitignore (non-root directories only)
            if rel_dir:
                self._check_nested_gitignore(rel_dir)

            # Prune excluded and symlinked directories (modify dirnames in-place)
            dirnames[:] = [
                d
                for d in dirnames
                if not self.is_dir_excluded(f"{rel_dir}/{d}" if rel_dir else d) and not Path(dirpath, d).is_symlink()
            ]

            for fname in filenames:
                # Skip broken symlinks
                fpath = Path(dirpath, fname)
                if fpath.is_symlink() and not fpath.exists():
                    logger.debug("Skipping broken symlink: {}", f"{rel_dir}/{fname}" if rel_dir else fname)
                    continue
                rel_path = f"{rel_dir}/{fname}" if rel_dir else fname
                if not self.is_included(rel_path):
                    continue
                # Language support check (not in is_included — watcher may skip this).
                # resolve_content=False: this asks whether the file is indexable AT ALL,
                # and every dialect of a suffix answers that the same way. Without it the
                # lookup reads the file from disk to pick between them — one full read per
                # `.h`, and per `.json` once that became a conditioned route (ATL-167).
                if get_language_for_file(rel_path, resolve_content=False) is None:
                    # Recorded, not merely skipped. A file the scope WANTED and no
                    # grammar could read is the difference between "this repo has no
                    # code" and "you did not install the extra" (ATL-110).
                    self.skipped_no_grammar[PurePosixPath(rel_path).suffix.lower()] += 1
                    continue
                result.append(rel_path)

        result.sort()
        return result

    def is_included(self, rel_path: str) -> bool:
        """Check whether *rel_path* passes all scope filters.

        Does **not** check language support — callers handle that separately.
        """
        # 1. Exclude spec (defaults or custom + .gitignore + .atlasignore)
        if self._exclude_spec.match_file(rel_path):
            logger.trace("EXCLUDE {}: matched exclude pattern", rel_path)
            return False

        # 2. Nested gitignore exclude
        parts = rel_path.split("/")
        for depth in range(1, len(parts)):
            ancestor = "/".join(parts[:depth])
            self._check_nested_gitignore(ancestor)
            spec = self._nested_specs.get(ancestor)
            if spec is not None:
                # Match relative to the ancestor directory
                sub_path = "/".join(parts[depth:])
                if spec.match_file(sub_path):
                    logger.trace("EXCLUDE {}: matched nested .gitignore in {}/", rel_path, ancestor)
                    return False

        # 3. Include spec (file-extension filter)
        if self._include_spec is not None and not self._include_spec.match_file(rel_path):
            logger.trace("EXCLUDE {}: not matched by include patterns", rel_path)
            return False

        # 4. Include-path prefix filter (monorepo scoping)
        if self._include_prefixes and not _matches_any_prefix(rel_path, self._include_prefixes):
            logger.trace("EXCLUDE {}: not under any scope path", rel_path)
            return False

        logger.trace("INCLUDE {}", rel_path)
        return True

    # -- private helpers -----------------------------------------------------

    def _build_exclude_spec(self, settings: AtlasSettings) -> pathspec.PathSpec:
        """Compile the exclude spec from defaults (or override), ignore files, and settings."""
        base = list(settings.scope.exclude) if settings.scope.exclude is not None else list(_DEFAULT_EXCLUDE)
        base.extend(settings.scope.extend_exclude)

        # .gitignore and .atlasignore always applied regardless of exclude override
        gitignore = self._root / ".gitignore"
        if gitignore.is_file():
            gi_patterns = _read_ignore_file(gitignore)
            base.extend(gi_patterns)
            logger.debug("Loaded {} patterns from {}", len(gi_patterns), gitignore)

        atlasignore = self._root / ".atlasignore"
        if atlasignore.is_file():
            ai_patterns = _read_ignore_file(atlasignore)
            base.extend(ai_patterns)
            logger.debug("Loaded {} patterns from {}", len(ai_patterns), atlasignore)

        return pathspec.PathSpec.from_lines("gitignore", base)

    def _build_include_spec(self, settings: AtlasSettings) -> pathspec.PathSpec | None:
        """Compile include patterns into a PathSpec for file-extension filtering."""
        base = list(settings.scope.include) if settings.scope.include is not None else list(_DEFAULT_INCLUDE)
        base.extend(settings.scope.extend_include)
        return pathspec.PathSpec.from_lines("gitignore", base) if base else None

    def _build_include_prefixes(self, scope_paths: list[str] | None, settings: AtlasSettings) -> list[str]:
        """Normalise scope paths to POSIX form.

        ``scope_paths is None`` means "not overridden by the caller" -- fall back to
        ``settings.scope.paths``. An explicit ``[]`` must survive as-is (unrestricted),
        not fall back too: the monorepo indexer passes exactly that for a sub-project
        an ancestor scope path already covers in full (see ``_sub_project_scope_paths``)
        -- an ``or`` chain here would silently replace it with the un-translated,
        repo-root-relative global list, which matches nothing under a sub-project's
        own root and is how every scoped monorepo sub-project indexed zero files.
        """
        paths = settings.scope.paths if scope_paths is None else scope_paths
        return [p.replace("\\", "/").rstrip("/") for p in paths]

    def is_dir_excluded(self, rel_dir: str) -> bool:
        """Check whether a directory should be pruned from the walk."""
        dir_pattern = f"{rel_dir}/"
        if self._exclude_spec.match_file(dir_pattern):
            return True

        # Check nested gitignore specs
        parts = rel_dir.split("/")
        for depth in range(1, len(parts)):
            ancestor = "/".join(parts[:depth])
            self._check_nested_gitignore(ancestor)
            spec = self._nested_specs.get(ancestor)
            if spec is not None:
                sub_path = "/".join(parts[depth:]) + "/"
                if spec.match_file(sub_path):
                    return True

        return False

    def is_watch_root(self, name: str) -> bool:
        """Whether top-level directory *name* can hold anything in scope, so the watcher must watch it.

        The watcher's recursive OS watch covers only these directories: anything under one
        that fails is never seen at all, rather than reported file by file and then rejected
        by :meth:`is_included`. Same pruning as :meth:`scan` -- excluded or symlinked -- plus
        the scope paths, since a directory no scope path reaches into can include nothing.
        """
        if self.is_dir_excluded(name) or (self._root / name).is_symlink():
            return False
        return not self._include_prefixes or any(p == name or p.startswith(name + "/") for p in self._include_prefixes)

    def _check_nested_gitignore(self, rel_dir: str) -> None:
        """Discover and cache *rel_dir*'s own ``.gitignore``, if not already checked.

        Populated lazily on first access (from ``scan()``'s walk, or directly
        from ``is_included()``/``is_dir_excluded()``) so callers that never
        call ``scan()`` — e.g. the file watcher, which queries ``is_included()``
        one path at a time — still see nested ``.gitignore`` exclusions.
        """
        if rel_dir in self._nested_checked:
            return
        self._nested_checked.add(rel_dir)
        nested_gi = self._root / rel_dir.replace("/", os.sep) / ".gitignore"
        if nested_gi.is_file():
            patterns = _read_ignore_file(nested_gi)
            if patterns:
                self._nested_specs[rel_dir] = pathspec.PathSpec.from_lines("gitignore", patterns)
                logger.debug("Loaded {} patterns from {}", len(patterns), nested_gi)


# ---------------------------------------------------------------------------
# File scanner (thin wrapper for backward compatibility)
# ---------------------------------------------------------------------------


def scan_files(
    project_root: str | Path,
    settings: AtlasSettings,
    scope_paths: list[str] | None = None,
) -> list[str]:
    """Discover indexable files under *project_root*.

    Returns a sorted list of **relative POSIX paths** (forward slashes,
    relative to *project_root*).  Delegates to :class:`FileScope`.

    Use :func:`scan_files_reporting_gaps` where the caller needs to know what was
    skipped for want of a grammar; this signature stays list-only because 27 of its
    28 call sites want exactly that and should not pay for the one that does not.
    """
    return FileScope(project_root, settings, scope_paths).scan()


def scan_files_reporting_gaps(
    project_root: str | Path,
    settings: AtlasSettings,
    scope_paths: list[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """:func:`scan_files`, plus the extensions no installed grammar could read.

    The second element is empty on a complete install. Non-empty means the index is
    partial **by install choice**, which is a different thing from an empty repository
    and has to be said out loud -- see :class:`IndexResult.skipped_no_grammar`.
    """
    scope = FileScope(project_root, settings, scope_paths)
    files = scope.scan()
    return files, dict(scope.skipped_no_grammar)


def _read_ignore_file(path: Path) -> list[str]:
    """Read a .gitignore-style file, stripping comments and blank lines."""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        stripped = raw.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    return lines


def _matches_any_prefix(rel_path: str, prefixes: list[str]) -> bool:
    """Check if a relative path starts with any of the given prefixes."""
    return any(rel_path == prefix or rel_path.startswith(prefix + "/") for prefix in prefixes)


def _sub_project_in_scope(global_paths: list[str], sub_path: str) -> bool:
    """Whether a monorepo sub-project overlaps ``settings.scope.paths`` at all.

    Both directions count as overlap: an ancestor global path covering the whole
    sub-project, or a global path nested inside it. A sub-project with neither is
    entirely outside the configured scope and must not be indexed at all -- not
    indexed-with-zero-files, which is indistinguishable from "nothing changed".
    """
    for raw in global_paths:
        p = raw.rstrip("/")
        if p == sub_path or sub_path == p or sub_path.startswith(p + "/") or p.startswith(sub_path + "/"):
            return True
    return False


def _sub_project_scope_paths(global_paths: list[str], sub_path: str) -> list[str]:
    """Translate repo-root-relative ``scope.paths`` into *sub_path*-relative include
    prefixes for one monorepo sub-project's own :class:`FileScope`.

    Only called for a sub-project ``_sub_project_in_scope`` already confirmed
    overlaps -- a sub-project with zero overlap is dropped before reaching here, so
    this never needs to represent "nothing in scope" (which an empty list cannot:
    ``FileScope`` treats ``[]`` as unrestricted, not as "match nothing").

    Returns ``[]`` (unrestricted) when an ancestor or exact-match global path covers
    the whole sub-project; otherwise the non-empty list of paths nested under it,
    each relative to the sub-project's own root rather than the repo root.
    """
    translated: list[str] = []
    for raw in global_paths:
        p = raw.rstrip("/")
        if p == sub_path or sub_path == p or sub_path.startswith(p + "/"):
            return []  # an ancestor (or exact match) covers the whole sub-project
        if p.startswith(sub_path + "/"):
            translated.append(p[len(sub_path) + 1 :])
    return translated


def select_sub_projects(
    sub_projects: list[DetectedProject],
    settings: AtlasSettings,
    scope_projects: list[str] | None,
) -> list[DetectedProject]:
    """The sub-projects a monorepo run will actually visit, after --project and scope.paths.

    Pure, and shared with the CLI's destructive preflight rather than reimplemented
    there: a ``--reset`` has to name the projects it is about to delete, and a monorepo
    reaches them by calling ``delete_project_data`` once per *detected* sub-project --
    not by a prefix match. Deriving the list from the graph's ``{root}/`` prefix instead
    names siblings the run never visits, which is the over-report ADR-0042 decision 2
    forbids just as firmly as an under-report.
    """
    selected = sub_projects
    if scope_projects:
        selected = [
            sp for sp in selected if any(sp.name == pat or fnmatch.fnmatch(sp.name, pat) for pat in scope_projects)
        ]
    if settings.scope.paths:
        selected = [sp for sp in selected if _sub_project_in_scope(settings.scope.paths, sp.path)]
    return selected


# ---------------------------------------------------------------------------
# Package detection
# ---------------------------------------------------------------------------


def _detect_packages(project_root: Path, *, exclude_dirs: list[str] | None = None) -> list[tuple[str, str]]:
    """Find Python packages (dirs with __init__.py).

    Returns list of ``(qualified_name, relative_posix_path)`` sorted by depth.
    Prunes directories in ``_DETECT_PRUNE_DIRS`` (e.g. .venv, node_modules) and,
    if given, *exclude_dirs* (relative POSIX paths owned by sub-projects — keeps
    a monorepo root's package hierarchy from reaching into sub-project trees).
    """
    root = project_root.resolve()
    packages: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir

        # Prune symlinked, excluded, and sub-project directories
        dirnames[:] = [
            d
            for d in dirnames
            if not Path(dirpath, d).is_symlink()
            and d not in _DETECT_PRUNE_DIRS
            and not (exclude_dirs and _matches_any_prefix(f"{rel_dir}/{d}" if rel_dir else d, exclude_dirs))
        ]

        if "__init__.py" in filenames and rel_dir:
            # Shared parser derivation so Package uids converge with parsed
            # __init__.py entities (strips source roots like 'src/')
            qn = module_qualified_name(f"{rel_dir}/__init__.py")
            packages.append((qn, rel_dir))
    packages.sort(key=lambda t: t[0].count("."))
    return packages


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def _get_git_hash(project_root: Path) -> str | None:
    """Get the current git HEAD full hash, or None if not a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except FileNotFoundError, subprocess.TimeoutExpired:
        pass
    return None


def _git_tracked_files(project_root: Path) -> list[str] | None:
    """Return git's tracked (index) file list for *project_root*, or None if unavailable.

    Reads from git's index, independent of the atlas scope/.atlasignore filters
    and of the working tree's current contents — used to corroborate a
    zero-file scan before trusting it as a genuine full deletion.
    ``None`` means "no independent signal" (not a git repo, git failed, or
    *project_root* itself is inaccessible) — callers must NOT treat that as
    confirmation of anything.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode != 0:
            return None
    except OSError, subprocess.TimeoutExpired:
        return None
    return [line for line in result.stdout.splitlines() if line.strip()]


_GIT_HEX_RE = re.compile(r"^[0-9a-f]{40}$")

_GIT_STATUS_MAP = {"A": "created", "M": "modified", "D": "deleted"}


def _git_changed_files(project_root: Path, from_hash: str) -> list[tuple[str, str]] | None:
    """Return files changed between *from_hash* and HEAD as ``[(path, change_type), ...]``.

    Uses ``git diff --name-status --no-renames`` so renames appear as delete+add.
    Paths are relative to *project_root* (POSIX separators), matching
    ``scan_files()`` output — required for monorepo sub-projects and any
    project_root below the git top-level.
    Returns ``None`` if git fails (invalid hash, not a repo, etc.) — caller
    falls back to full mode.
    """
    try:
        result = subprocess.run(
            ["git", "diff", "--name-status", "--no-renames", "--relative", from_hash, "--", "."],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            logger.warning("git diff failed (rc={}): {}", result.returncode, result.stderr.strip())
            return None
    except FileNotFoundError, subprocess.TimeoutExpired:
        return None

    changes: list[tuple[str, str]] = []
    for line in result.stdout.strip().splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        status_code, file_path = parts
        change_type = _GIT_STATUS_MAP.get(status_code, "modified")
        # Normalise to forward slashes
        changes.append((file_path.replace("\\", "/"), change_type))
    return changes


# ---------------------------------------------------------------------------
# Pure-Python HEAD reader (no subprocess)
# ---------------------------------------------------------------------------


def _read_git_head(project_root: Path) -> str | None:  # noqa: PLR0911
    """Read the current git HEAD hash without spawning a subprocess.

    - If ``.git/HEAD`` contains ``ref: refs/heads/...``, read the ref file.
    - If the ref file is missing, fall back to ``.git/packed-refs``.
    - If HEAD is a detached 40-char hex hash, return directly.
    - Returns ``None`` for non-git directories or on any read error.

    Supports linked worktrees (where ``.git`` is a file pointing to the
    real git directory).
    """
    git_dir = resolve_git_dir(project_root)
    if git_dir is None:
        return None
    try:
        head_content = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None

    # Detached HEAD — raw 40-char hex
    if _GIT_HEX_RE.match(head_content):
        return head_content

    # Symbolic ref: "ref: refs/heads/main"
    if not head_content.startswith("ref: "):
        return None

    ref_path = head_content[5:].strip()
    ref_file = git_dir / ref_path.replace("/", os.sep)

    # Try loose ref file first
    try:
        return ref_file.read_text(encoding="utf-8").strip()
    except OSError:
        pass

    # Fall back to packed-refs
    packed_refs = git_dir / "packed-refs"
    try:
        for raw_line in packed_refs.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped.startswith(("#", "^")):
                continue
            parts = stripped.split(" ", 1)
            if len(parts) == 2 and parts[1] == ref_path:
                return parts[0]
    except OSError:
        pass

    return None


# ---------------------------------------------------------------------------
# Staleness detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StalenessInfo:
    """Result of a staleness check."""

    stale: bool
    last_indexed_commit: str | None = None
    current_commit: str | None = None
    changed_files: list[str] = field(default_factory=list)


class StalenessChecker:
    """Mtime-cached staleness checker for a git project.

    ``current_head()`` reads ``.git/HEAD`` via :func:`_read_git_head`,
    caching the result until the HEAD or ref file mtime changes.
    ``check()`` compares the current HEAD against the stored ``git_hash``
    on the Project node and optionally lists changed files.
    """

    def __init__(self, project_root: Path, *, project_name: str | None = None) -> None:
        self._root = project_root.resolve()
        self._project_name = project_name or derive_project_name(self._root)
        self._cached_hash: str | None = None
        self._cached_head_mtime: float | None = None
        self._cached_ref_mtime: float | None = None
        self._cached_ref_path: Path | None = None

    @property
    def project_name(self) -> str:
        return self._project_name

    def current_head(self) -> str | None:
        """Return the current HEAD hash, cached by file mtime."""
        git_dir = resolve_git_dir(self._root)
        if git_dir is None:
            self._cached_hash = None
            return None
        head_file = git_dir / "HEAD"

        try:
            head_mtime = head_file.stat().st_mtime
        except OSError:
            self._cached_hash = None
            return None

        # Determine ref file path for mtime tracking
        ref_path: Path | None = None
        try:
            head_content = head_file.read_text(encoding="utf-8").strip()
            if head_content.startswith("ref: "):
                ref_rel = head_content[5:].strip()
                ref_path = git_dir / ref_rel.replace("/", os.sep)
        except OSError:
            pass

        ref_mtime: float | None = None
        if ref_path is not None:
            with contextlib.suppress(OSError):
                ref_mtime = ref_path.stat().st_mtime

        # Check cache validity
        if (
            self._cached_hash is not None
            and head_mtime == self._cached_head_mtime
            and ref_path == self._cached_ref_path
            and ref_mtime == self._cached_ref_mtime
        ):
            return self._cached_hash

        # Cache miss — re-read
        result = _read_git_head(self._root)
        self._cached_hash = result
        self._cached_head_mtime = head_mtime
        self._cached_ref_path = ref_path
        self._cached_ref_mtime = ref_mtime
        return result

    async def check(self, graph: GraphClient, *, include_changed: bool = True) -> StalenessInfo:
        """Compare current HEAD against the stored git_hash on the Project node."""
        current = self.current_head()
        stored = await graph.get_project_git_hash(self.project_name)

        # Non-git directory — not stale by definition
        if current is None:
            return StalenessInfo(stale=False)

        # Never indexed — stale
        if stored is None:
            return StalenessInfo(stale=True, current_commit=current)

        # Hashes match — not stale
        if current == stored:
            return StalenessInfo(stale=False, last_indexed_commit=stored, current_commit=current)

        # Stale — optionally list changed files
        changed: list[str] = []
        if include_changed:
            raw = await asyncio.to_thread(_git_changed_files, self._root, stored)
            if raw is not None:
                changed = [path for path, _ in raw]

        return StalenessInfo(
            stale=True,
            last_indexed_commit=stored,
            current_commit=current,
            changed_files=changed,
        )


# ---------------------------------------------------------------------------
# Embedding model lock
# ---------------------------------------------------------------------------


async def _resolve_dimension(embed: EmbedClient, configured: int | None) -> int:
    """Return the embedding dimension, verified against the service that will produce it.

    A configured dimension used to be returned on faith, never probed. That is how the
    shipped defaults could disagree with each other and nothing noticed: ``atlas.toml``
    hardcodes ``dimension = 768``, ``settings.embeddings.model`` defaults to
    ``nomic-ai/nomic-embed-code``, and the bundled TEI container serves
    ``Qwen/Qwen3-Embedding-0.6B`` — three values, no two of which have to agree, and TEI
    ignores the requested model name entirely so nothing downstream could tell (ATL-111).

    The consequence was not a bad number in a report. A dimension that disagrees with the
    vector index fails every embed batch, which the consumer retries five times and then
    parks as poison — while indexing reports success.

    So: always probe, and treat a disagreement as fatal. The service is the authority on
    what it emits; the config is a claim about it. When the probe itself fails the claim
    cannot be checked, which is a reason to warn and continue rather than to stop —
    embeddings may simply be unreachable right now, and that is already handled downstream.
    """
    try:
        detected = await embed.detect_dimension()
    except EmbeddingError as exc:
        if configured is None:
            raise
        logger.warning(
            "Could not verify embedding dimension against the service ({}); trusting the configured {}",
            exc,
            configured,
        )
        return configured

    if configured is None:
        logger.info("Auto-detected embedding dimension: {}", detected)
        return detected

    if configured != detected:
        msg = (
            f"Configured embedding dimension {configured} does not match the {detected} "
            f"the service actually returns. Every embed batch would fail and be parked as "
            f"poison while indexing reported success. Either unset [embeddings] dimension "
            f"to auto-detect, or point the service at a model that emits {configured}."
        )
        raise RuntimeError(msg)
    return configured


class EmbeddingDimensionMismatchError(RuntimeError):
    """The graph's stored vector dimension is not the configured one (ATL-150)."""


async def assert_embedding_dimension_matches(graph: GraphBackend, settings: AtlasSettings) -> None:
    """Refuse to apply the schema while the graph's vector dimension is not the configured one.

    ``ensure_schema`` once recreated every vector index at the *configured* dimension. So a
    768-configured run against the 1536 production graph rebuilt every index at the wrong
    width, orphaning 59,864 vectors, and *then* raised an accurate error from
    :func:`_check_model_lock` that arrived too late to matter. It keeps the recorded size now,
    but this process would still embed, and search, at another one than the graph holds.

    The comparison belongs to the caller — ensure_schema is reached with four different
    intents and its job is to apply the schema, not to second-guess it — but all four
    callers want the same answer, so it lives here rather than in any one of them.
    Callers that mean to change the dimension (``--reset-embeddings``) skip it.
    """
    if not settings.embeddings.enabled or settings.embeddings.dimension is None:
        return
    stored = await graph.get_embedding_config()
    if stored is None or stored[1] == settings.embeddings.dimension:
        return
    counts = await graph.count_embeddings_by_project()
    affected = ", ".join(f"{p} ({c:,} vectors)" for p, c in sorted(counts.items()))
    msg = (
        f"Embedding dimension changed from {stored[1]} to {settings.embeddings.dimension}. The vector "
        "indices are shared by every project in this database, so applying the schema would rebuild all "
        "of them and orphan every stored vector. This run made no schema change."
        + (f" Affected: {affected}." if affected else "")
        + f" Re-run 'atlas index --reset-embeddings' to clear the vectors and rebuild at "
        f"{settings.embeddings.dimension}."
    )
    raise EmbeddingDimensionMismatchError(msg)


def _describe_other_projects(models: dict[str, str], project: str) -> str:
    """Render the other projects' models for a lock error message."""
    others = sorted((p, m) for p, m in models.items() if p != project)
    if not others:
        return ""
    listed = ", ".join(f"{p}='{m}'" for p, m in others)
    return f" Other projects in this database: {listed}."


async def _check_model_lock(
    graph: GraphClient,
    model: str,
    dimension: int,
    *,
    project: str,
    reindex: bool,
) -> bool:
    """Enforce the embedding locks: dimension database-wide, model per project.

    *reindex* is the caller's opt-in to destroying vectors — ``--reset`` or
    ``--reset-embeddings``, never ``--full`` (ADR-0042). Returns whether this call
    cleared any embeddings, so a ``--reset-embeddings`` whose config did *not* move
    knows it still has its own clearing to do, without re-deriving the scoping rule
    below at the call site.

    The split is not a preference, it is what the storage is. Vector indices are one
    per label for the whole database and carry a single dimension, so **dimension has
    to be global** — a change rebuilds indices everyone shares. A **model is per
    project**: it decides which space a vector lives in, and nothing about it is
    shared.

    Both were global before ATL-135, and that made two projects on one Memgraph
    mutually exclusive. Whichever indexed last owned the lock; every other project
    got ``Embedding model changed from X to Y`` on every run, with `--full` as the
    only offered remedy — and `--full` cleared embeddings database-wide, silently
    destroying the other projects' vectors. Measured here: 25,305 vectors under one
    model and 6,691 under another, coexisting at the same 1536 dimensions.
    """
    stored = await graph.get_embedding_config()

    # -- First run against this store ---------------------------------------- #
    if stored is None:
        await graph.set_embedding_config(model, dimension)
        await graph.set_project_embedding_model(project, model)
        return False

    _stored_model, stored_dim = stored

    # -- Dimension: global, because the vector indices are ------------------- #
    if stored_dim != dimension:
        counts = await graph.count_embeddings_by_project()
        if not reindex:
            affected = ", ".join(f"{p} ({c:,} vectors)" for p, c in sorted(counts.items()))
            msg = (
                f"Embedding dimension changed from {stored_dim} to {dimension}. "
                "Vector indices are shared by every project in this database, so this "
                "rebuilds all of them. Run 'atlas index --reset-embeddings' to proceed."
                + (f" This will re-embed: {affected}." if affected else "")
            )
            raise RuntimeError(msg)
        if counts:
            logger.warning(
                "Dimension {} → {}: clearing embeddings for EVERY project in this database "
                "({}). Vector indices are shared and cannot be rebuilt per project.",
                stored_dim,
                dimension,
                ", ".join(f"{p}={c:,}" for p, c in sorted(counts.items())),
            )
        cleared = await graph.clear_embeddings(None)
        # The rebuild records the new size itself, partway through. A run that dies after that
        # looks finished to the next one, which would keep the old model's name for good.
        await graph.set_embedding_config(model, stored_dim)
        await graph.rebuild_vector_indices(dimension)
        await graph.set_embedding_config(model, dimension)
        await graph.set_project_embedding_model(project, model)
        logger.info("Cleared {:,} vectors for the dimension change", cleared)
        return True

    # -- Model: per project -------------------------------------------------- #
    project_model = await graph.get_project_embedding_model(project)
    if project_model == model:
        return False

    if project_model is None:
        # A project indexed before the per-project lock existed. Its vectors were
        # written by runs using its own configuration, so the configured model is
        # the right thing to record — but say so, because the one case this gets
        # wrong is a model changed while indexing was already failing.
        existing = (await graph.count_embeddings_by_project()).get(project, 0)
        await graph.set_project_embedding_model(project, model)
        if existing:
            logger.warning(
                "Project '{}' has {:,} vectors but no recorded embedding model; adopting the "
                "configured '{}'. If you changed the model while indexing was failing, those "
                "vectors are from the old one — run 'atlas index --reset-embeddings' to re-embed.",
                project,
                existing,
                model,
            )
        return False

    if not reindex:
        models = await graph.get_embedding_models_by_project()
        msg = (
            f"Embedding model for project '{project}' changed from '{project_model}' to "
            f"'{model}'. Run 'atlas index --reset-embeddings' to re-embed this project — other projects "
            "in this database are unaffected." + _describe_other_projects(models, project)
        )
        raise RuntimeError(msg)

    cleared = await graph.clear_embeddings(project)
    await graph.set_project_embedding_model(project, model)
    logger.info(
        "Model '{}' → '{}' for project '{}': cleared {:,} vectors, other projects untouched",
        project_model,
        model,
        project,
        cleared,
    )
    return True


# ---------------------------------------------------------------------------
# Dependency manifest parsing
# ---------------------------------------------------------------------------
#
# Manifests declare *distribution* names; source code imports *module* names.
# ``update_external_package_versions`` joins on ``{project}:ext/{key}``, where
# ``key`` is what ``GraphClient.resolve_imports`` derives from an import
# statement (``to_name.split(".")[0]``). The join now decides whether a
# ``Project -[DEPENDS_ON {version}]-> ExternalPackage`` edge is created at all,
# not merely whether a property is set on an existing node. Every parser below
# therefore returns keys in *import* space, using the deterministic rule for its
# ecosystem:
#
#   pyproject.toml    distribution name lowered, ``-`` → ``_`` (pre-existing)
#   package.json      verbatim — an npm name *is* the specifier root, scope
#                     included (``@scope/pkg``)
#   Cargo.toml        table key with ``-`` → ``_`` (cargo's default lib-target
#                     name; the key is already the name code writes, even for
#                     renamed ``{ package = "..." }`` dependencies)
#   Gemfile           verbatim — a gem name is the usual ``require`` path
#   Dockerfile        the image repository, tag and digest stripped
#   compose.yaml      the image repository, tag and digest stripped
#
# The two container manifests are the one case where the manifest and the code
# agree on a name by construction rather than by convention: the same
# ``schema.split_image_reference`` produces the ExternalPackage name (from the
# Dockerfile/compose/k8s *parsers*) and the version (from the manifest parsers
# here). They are also the reason ``IMPORT_ATOMIC_NAME`` exists — a registry
# hostname is not a module path, so the dot split that serves Python must not
# run on ``ghcr.io/acme/api``.
#
# For go.mod, pom.xml, build.gradle(.kts) and composer.json the two namespaces
# CANNOT be reconciled from the manifest alone: the import root is a hosting
# domain (``github``), a TLD segment (``com``/``org``) or a PSR-4 namespace
# that only the dependency's own metadata declares. Collapsing a coordinate
# onto such a token would claim a version for an aggregate node shared by
# unrelated packages, so those parsers emit the declared coordinate verbatim
# (``github.com/spf13/cobra``, ``org.slf4j:slf4j-api``, ``monolog/monolog``).
# Those keys match no ExternalPackage under today's uid scheme — no dependency
# edge is written for them, a deliberate no-op rather than a wrong mapping.

_PEP508_RE = re.compile(r"^([A-Za-z0-9][\w.-]*)\s*(.*)")
_GRADLE_COORD_RE = re.compile(
    r"""['"]([A-Za-z0-9_.\-]+):([A-Za-z0-9_.\-]+):([A-Za-z0-9_.\-+]+)(?::[A-Za-z0-9_.\-]+)?(?:@[A-Za-z0-9]+)?['"]"""
)
_GRADLE_MAP_RE = re.compile(
    r"""group\s*:\s*['"]([^'"]+)['"]\s*,\s*name\s*:\s*['"]([^'"]+)['"]\s*,\s*version\s*:\s*['"]([^'"]+)['"]"""
)
_GEM_RE = re.compile(r"""^\s*gem\s+['"]([^'"]+)['"](.*)$""")
_GEM_CONSTRAINT_RE = re.compile(r"""\s*,\s*['"]([^'"]+)['"]""")
_POM_PROPERTY_RE = re.compile(r"\$\{([^}]+)\}")
_COMPOSER_PLATFORM_RE = re.compile(r"^(php|hhvm|composer|(ext|lib)-.+|(php|composer)-.+)$")


def _record_version(versions: dict[str, str], collapsed: set[str], name: str, constraint: str) -> None:
    """Merge one ``name -> constraint`` claim, treating an empty constraint as no opinion.

    A declaration with no version (``dependencies = ["loguru"]``, ``FROM nginx``) is still
    a declaration: it is what makes ``provenance`` read ``declared`` rather than
    ``undeclared``, and ``atlas deps`` renders the empty version as ``-``. Before ATL-191
    P2 those were dropped entirely, so a dependency the project names in plain sight
    ranked as though nobody had asked for it.

    Which also means an empty constraint must not *conflict* with a real one — it carries
    no claim to disagree with. Two non-empty constraints that differ still collapse the
    name, because there is one node and picking a winner would be a coin flip.
    """
    existing = versions.get(name)
    if existing is None or (not existing and constraint):
        versions[name] = constraint
    elif constraint and existing != constraint:
        collapsed.add(name)


@functools.cache
def _installed_distributions() -> frozenset[str]:
    """Normalised names of every distribution installed in *atlas's own* environment.

    Used only to decide whether an extra or a dependency-group counts as declared. See
    :func:`_optional_declarations` for why that gate switches itself off when the
    environment plainly is not the indexed project's.
    """
    installed: set[str] = set()
    for dist in distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if name:
            installed.add(_normalise_distribution(name))
    return frozenset(installed)


def _nested_table(data: Any, *keys: str) -> dict[Any, Any]:
    """Return a nested TOML/JSON table, or an empty dict if any level is missing or not a table."""
    node: Any = data
    for key in keys:
        if not isinstance(node, dict):
            return {}
        node = node.get(key)
    return node if isinstance(node, dict) else {}


@functools.cache
def _distribution_import_names() -> dict[str, str]:
    """Normalised distribution name -> its import name, for distributions where they differ.

    `ExternalPackage` nodes are keyed by the **import** name -- `resolve_imports` mints
    them from `to_name.split(".")[0]` -- while a manifest declares the **distribution**
    name. For most packages those are the same string and nothing is needed. For the rest
    (`pyyaml` imports as `yaml`, `gitpython` as `git`, `python-dotenv` as `dotenv`) the
    manifest key matched no node, so the pinned version was silently dropped: measured on
    this repo, 3 of 23 declared dependencies.

    Derived from installed package metadata rather than a hand-written table. A table of
    every divergent distribution on PyPI is one that will always be missing an entry, and
    the heuristics that look plausible are actively dangerous -- "strip a leading py"
    turns `pytest` into `test`, which is a real and different distribution, so a wrong
    version would land on a node that exists.

    Three rules keep it from ever guessing:

    * **Only divergent distributions.** If the distribution name is itself one of its
      import names, it is absent here and the caller's own value stands.
    * **Only unambiguous ones.** `pywin32` ships 30-odd top-level modules and is skipped
      entirely rather than having one picked. Private (`_`-prefixed) names are ignored
      first, which is what makes `pyyaml -> yaml` unambiguous despite `_yaml`.
    * **Only what is installed.** An uninstalled distribution is simply absent, and the
      caller degrades to the behaviour it had before this existed -- a miss, never a
      wrong edge. This does mean two machines can write different DEPENDS_ON edges for
      the same repo; that is a gap in coverage, not a disagreement about a fact.
    """
    by_distribution: dict[str, set[str]] = {}
    for import_name, providers in packages_distributions().items():
        for distribution in providers:
            by_distribution.setdefault(_normalise_distribution(distribution), set()).add(import_name)
    resolved: dict[str, str] = {}
    for distribution, import_names in by_distribution.items():
        if distribution in {_normalise_distribution(n) for n in import_names}:
            continue  # not divergent
        public = sorted(n for n in import_names if not n.startswith("_"))
        if len(public) == 1:
            resolved[distribution] = public[0]
    return resolved


def _normalise_distribution(name: str) -> str:
    """PEP 503-ish fold: distribution names are case- and separator-insensitive."""
    return name.lower().replace("-", "_").replace(".", "_")


def _optional_declarations(data: dict[Any, Any]) -> list[str]:
    """Every ``[project.optional-dependencies]`` and ``[dependency-groups]`` entry that counts.

    "Counts" means the distribution is installed (ATL-191 P2): an extra nobody selected is
    a version this project *would* pin, not one it depends on.

    The gate switches itself off when **none** of the core ``[project].dependencies`` are
    installed either. "Installed" can only ever mean *in atlas's own environment*, and
    when atlas indexes somebody else's repo that environment is not the project's — the
    gate would then have no evidence at all and would demote every extra on a fact about
    the wrong machine. A gate with no evidence must not filter. The same reasoning is
    already written down for :func:`_distribution_import_names`: a miss, never a wrong
    edge.

    ``{include-group = "..."}`` entries are skipped rather than followed: the group they
    name is in this same table and is already being read, so following it would double
    every entry and recurse on a cyclic file.
    """
    core = [d for d in _nested_table(data, "project").get("dependencies", []) if isinstance(d, str)]
    optional: list[str] = []
    for extra in _nested_table(data, "project", "optional-dependencies").values():
        optional += [d for d in extra if isinstance(d, str)] if isinstance(extra, list) else []
    for group in _nested_table(data, "dependency-groups").values():
        optional += [d for d in group if isinstance(d, str)] if isinstance(group, list) else []

    installed = _installed_distributions()

    def _name(declaration: str) -> str:
        match = _PEP508_RE.match(declaration.strip())
        return _normalise_distribution(match.group(1)) if match else ""

    if core and not any(_name(d) in installed for d in core):
        logger.debug("Extras gate off: none of this project's {} core dependencies are installed here", len(core))
        return optional
    return [d for d in optional if _name(d) in installed]


def _parse_pyproject_deps(text: str) -> dict[str, str]:
    """PEP 621 dependencies → import name → PEP 508 constraint.

    Reads ``[project].dependencies`` unconditionally, plus the
    ``[project.optional-dependencies]`` and ``[dependency-groups]`` entries
    :func:`_optional_declarations` admits.

    The key really is the import name, which the declaration is not: see
    :func:`_distribution_import_names`. Two distributions that resolve to the same import
    name (the nine ``opentelemetry-*`` packages all import as ``opentelemetry``) are
    dropped unless they agree on the constraint — the same rule
    :func:`_parse_dependency_versions` applies across manifests, for the same reason.
    There is one node per name, so picking a winner would be a coin flip.

    A project's own name is skipped. ``all-languages = ["code-atlas-mcp[go,rust,...]"]``
    is an extra recursively selecting its siblings, not a dependency on anything external,
    and its "constraint" is the extras list.
    """
    data = tomllib.loads(text)
    own_name = _nested_table(data, "project").get("name")
    own = _normalise_distribution(own_name) if isinstance(own_name, str) else ""
    core = [d for d in _nested_table(data, "project").get("dependencies", []) if isinstance(d, str)]
    aliases = _distribution_import_names()
    versions: dict[str, str] = {}
    collapsed: set[str] = set()
    for dep in core + _optional_declarations(data):
        match = _PEP508_RE.match(dep.strip())
        if match is None:
            continue
        distribution = _normalise_distribution(match.group(1))
        if distribution == own:
            continue
        pkg_name = aliases.get(distribution, distribution)
        _record_version(versions, collapsed, pkg_name, match.group(2).strip().rstrip(";").strip())
    for name in collapsed:
        del versions[name]
    if collapsed:
        logger.debug("Dropped {} dependency name(s) whose distributions disagree on a constraint", len(collapsed))
    return versions


def _parse_package_json_deps(text: str) -> dict[str, str]:
    """npm/pnpm/yarn ``package.json`` → specifier root → semver range."""
    data = json.loads(text)
    versions: dict[str, str] = {}
    # Priority order: a runtime dependency's range wins over a dev/peer echo of it.
    for section in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
        for name, constraint in _nested_table(data, section).items():
            if isinstance(constraint, str) and constraint.strip():
                versions.setdefault(name, constraint.strip())
    return versions


def _parse_cargo_toml_deps(text: str) -> dict[str, str]:
    """Cargo ``[dependencies]`` (plus dev/build/workspace) → crate name → version req."""
    data = tomllib.loads(text)
    versions: dict[str, str] = {}
    tables = (
        _nested_table(data, "dependencies"),
        _nested_table(data, "dev-dependencies"),
        _nested_table(data, "build-dependencies"),
        _nested_table(data, "workspace", "dependencies"),
    )
    for table in tables:
        for name, spec in table.items():
            constraint = spec if isinstance(spec, str) else spec.get("version") if isinstance(spec, dict) else None
            # Path/git/workspace-inherited deps carry no version requirement.
            if isinstance(constraint, str) and constraint.strip():
                versions.setdefault(name.replace("-", "_"), constraint.strip())
    return versions


def _parse_go_mod_deps(text: str) -> dict[str, str]:
    """``go.mod`` require directives → module path (verbatim) → version.

    Both the single-line (``require path v1.2.3``) and block forms are read;
    ``// indirect`` requirements count too. ``replace``/``exclude`` blocks are
    skipped — their contents are not dependency declarations.
    """
    versions: dict[str, str] = {}
    in_block = False
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if in_block:
            if line == ")":
                in_block = False
                continue
            entry = line
        elif line == "require" or line.startswith(("require(", "require (")):
            in_block = line.endswith("(")
            continue
        elif line.startswith("require "):
            entry = line[len("require ") :].strip()
        else:
            continue
        parts = entry.split()
        if len(parts) >= 2 and parts[1].startswith("v"):
            versions.setdefault(parts[0], parts[1])
    return versions


def _pom_child_text(element: ET.Element, tag: str) -> str:
    """Return the text of a namespace-agnostic direct child, or an empty string."""
    child = element.find(f"./{{*}}{tag}")
    return (child.text or "").strip() if child is not None else ""


def _parse_pom_xml_deps(text: str) -> dict[str, str]:
    """Maven ``pom.xml`` → ``groupId:artifactId`` (verbatim) → version.

    ``${...}`` placeholders are resolved against ``<properties>``; entries whose
    version stays unresolved (inherited from a parent pom or dependency
    management we cannot see) are skipped rather than recorded as a literal.
    """
    root = ET.fromstring(text)
    properties = {prop.tag.rpartition("}")[2]: (prop.text or "").strip() for prop in root.iterfind("./{*}properties/*")}
    versions: dict[str, str] = {}
    for dep in root.iterfind(".//{*}dependency"):
        group = _pom_child_text(dep, "groupId")
        artifact = _pom_child_text(dep, "artifactId")
        version = _pom_child_text(dep, "version")
        if not (group and artifact and version):
            continue
        resolved = _POM_PROPERTY_RE.sub(lambda m: properties.get(m.group(1), m.group(0)), version)
        if "${" in resolved:
            continue
        versions.setdefault(f"{group}:{artifact}", resolved)
    return versions


def _parse_gradle_deps(text: str) -> dict[str, str]:
    """Gradle Groovy/Kotlin DSL → ``group:artifact`` (verbatim) → version.

    Both the string-coordinate form (``implementation "g:a:v"``) and the Groovy
    map form (``group: 'g', name: 'a', version: 'v'``) are read. Interpolated
    versions (``$ktorVersion``) do not match the coordinate pattern and are
    skipped — a variable name is not a version.
    """
    versions: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(("//", "*", "/*", "#")):
            continue
        for pattern in (_GRADLE_COORD_RE, _GRADLE_MAP_RE):
            for group, artifact, version in pattern.findall(line):
                versions.setdefault(f"{group}:{artifact}", version)
    return versions


def _parse_composer_json_deps(text: str) -> dict[str, str]:
    """Composer ``require``/``require-dev`` → ``vendor/package`` (verbatim) → constraint."""
    data = json.loads(text)
    versions: dict[str, str] = {}
    for section in ("require", "require-dev"):
        for name, constraint in _nested_table(data, section).items():
            # php, hhvm, ext-*, lib-* are platform requirements, not packages.
            if _COMPOSER_PLATFORM_RE.match(name):
                continue
            if isinstance(constraint, str) and constraint.strip():
                versions.setdefault(name, constraint.strip())
    return versions


def _parse_gemfile_deps(text: str) -> dict[str, str]:
    """Bundler ``Gemfile`` → gem name → joined version requirements.

    Only the ``gem "name", "req", ...`` form is read (the Gemfile is Ruby, not
    a declarative format). Options such as ``require:``/``git:``/``group:``
    terminate the requirement list, and gems declared without a requirement
    yield no entry.
    """
    versions: dict[str, str] = {}
    for raw in text.splitlines():
        match = _GEM_RE.match(raw.split("#", 1)[0])
        if match is None:
            continue
        rest = match.group(2)
        constraints: list[str] = []
        while (constraint := _GEM_CONSTRAINT_RE.match(rest)) is not None:
            constraints.append(constraint.group(1))
            rest = rest[constraint.end() :]
        if constraints:
            versions.setdefault(match.group(1), ", ".join(constraints))
    return versions


def _parse_dockerfile_deps(text: str) -> dict[str, str]:
    """``FROM`` instructions → image repository → tag or digest.

    A base image is a declaration with a pin, and until ATL-191 P2 it was the largest
    single reason the ``undeclared`` provenance tier looked wrong: the image node existed
    (the Dockerfile parser writes the IMPORTS edge) and nothing ever wrote the
    ``DEPENDS_ON`` edge that would have called it declared.

    Three things are not dependencies and are skipped. A reference to an **earlier
    stage** (``FROM builder``, by alias or by index) is internal to this file — the
    Dockerfile parser resolves it as an edge between two stages, and Docker only permits
    references to stages declared above, so the alias set only ever grows. **``scratch``**
    is the empty base, a keyword rather than an image. And a **templated** reference
    (``FROM $BASE``) names nothing resolvable; :func:`~code_atlas.schema.split_image_reference`
    rejects it.

    ``--platform=`` and any other flag between ``FROM`` and the reference are dropped,
    as is the ``AS <alias>`` tail.
    """
    versions: dict[str, str] = {}
    earlier_aliases: set[str] = set()
    stage_count = 0
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line.lower().startswith("from "):
            continue
        tokens = [t for t in line.split()[1:] if not t.startswith("--")]
        if not tokens:
            continue
        reference = tokens[0]
        # Checked against the stages *above* this one, before this stage's own alias
        # joins the set: `FROM x AS x` refers to the image, not to itself.
        is_earlier_stage = reference.lower() in earlier_aliases or (
            reference.isdigit() and int(reference) < stage_count
        )
        if len(tokens) >= 3 and tokens[1].lower() == "as":
            earlier_aliases.add(tokens[2].lower())
        stage_count += 1
        if is_earlier_stage or reference.lower() == "scratch":
            continue
        split = split_image_reference(reference)
        if split is not None:
            versions.setdefault(split[0], split[1])
    return versions


def _parse_compose_deps(text: str) -> dict[str, str]:
    """Compose ``services.*.image`` → image repository → tag or digest.

    A service with a ``build:`` block is included too. Its ``image:`` is the *output*
    tag rather than an input, but the compose parser mints the same ExternalPackage for
    it either way, and leaving it out would park a node this project demonstrably names
    in the ``undeclared`` tier. Excluding it would also make the manifest disagree with
    the parser about the same line.
    """
    data = yaml.safe_load(text)
    services = _nested_table(data, "services")
    versions: dict[str, str] = {}
    for spec in services.values():
        image = spec.get("image") if isinstance(spec, dict) else None
        if not isinstance(image, str):
            continue
        split = split_image_reference(image)
        if split is not None:
            versions.setdefault(split[0], split[1])
    return versions


# The dispatch table: adding an ecosystem is an entry here plus its parser.
_MANIFEST_PARSERS: dict[str, tuple[ManifestParser, str]] = {
    "pyproject.toml": (_parse_pyproject_deps, ECOSYSTEM_PYPI),
    "package.json": (_parse_package_json_deps, "npm"),
    "Cargo.toml": (_parse_cargo_toml_deps, "crates"),
    "go.mod": (_parse_go_mod_deps, "go"),
    "pom.xml": (_parse_pom_xml_deps, "maven"),
    "build.gradle": (_parse_gradle_deps, "maven"),
    "build.gradle.kts": (_parse_gradle_deps, "maven"),
    "composer.json": (_parse_composer_json_deps, "packagist"),
    "Gemfile": (_parse_gemfile_deps, "rubygems"),
    "Dockerfile": (_parse_dockerfile_deps, ECOSYSTEM_DOCKER),
    "docker-compose.yml": (_parse_compose_deps, ECOSYSTEM_DOCKER),
    "docker-compose.yaml": (_parse_compose_deps, ECOSYSTEM_DOCKER),
    "compose.yml": (_parse_compose_deps, ECOSYSTEM_DOCKER),
    "compose.yaml": (_parse_compose_deps, ECOSYSTEM_DOCKER),
}
"""Filename -> (parser, the ecosystem whose names it declares).

The ecosystem is the table's business, not each parser's: a `Gemfile` declares gems and
nothing else, and threading the constant through nine parsers would be nine chances to
pass the wrong one. Each parser still returns bare names; `_parse_dependency_versions`
qualifies them.
"""


def register_manifest_parser(filename: str, parser: ManifestParser, ecosystem: str) -> None:
    """Register a dependency-manifest parser under its exact filename.

    Extension point for ecosystems outside the built-in table; the parser takes the
    manifest text and returns import-space name → version constraint, and *ecosystem*
    says which registry those names live in (ATL-194) — it has to match what the language's
    parser stamps on an import, or the declaration joins to no node.
    """
    _MANIFEST_PARSERS[filename] = (parser, ecosystem)
    logger.debug("Registered manifest parser: {} ({})", filename, ecosystem)


def _parse_dependency_versions(project_root: Path) -> dict[str, str]:
    """Extract package name → version constraint from every known manifest in *project_root*.

    Keys are ``{ecosystem}/{name}`` (ATL-194), matching the tail of the node's
    ``qualified_name`` so a caller addresses it as ``{project}:ext/{key}``.

    Unknown filenames are simply never probed. A manifest that fails to parse is skipped,
    not fatal. A key claimed with different constraints by two manifests is still dropped
    — but that now means *the same ecosystem* claiming a name twice, which really is
    unanswerable. Two ecosystems naming the same package no longer collide at all.
    """
    versions: dict[str, str] = {}
    conflicting: set[str] = set()
    for filename, (parser, ecosystem) in _MANIFEST_PARSERS.items():
        manifest = project_root / filename
        if not manifest.is_file():
            continue
        try:
            parsed = parser(manifest.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Skipping unparsable manifest {}: {}", manifest, exc)
            continue
        for name, constraint in parsed.items():
            # Keyed `{ecosystem}/{name}`, which is exactly the tail of the node's
            # qualified_name -- so the caller's `{project}:ext/{key}` still addresses it
            # with no further work. It is also what makes the collapse below correct
            # rather than lossy: before ATL-194 a `redis` in pyproject and a `redis:7` in
            # a compose file were one key with two constraints, and BOTH were dropped.
            _record_version(versions, conflicting, f"{ecosystem}/{name}", constraint)
    for name in conflicting:
        del versions[name]
    if conflicting:
        logger.debug("Dropped {} dependency name(s) declared inconsistently across manifests", len(conflicting))
    return versions


# ---------------------------------------------------------------------------
# Main indexing orchestration
# ---------------------------------------------------------------------------


async def _create_package_hierarchy(
    graph: GraphClient,
    project_name: str,
    project_root: Path,
    *,
    exclude_dirs: list[str] | None = None,
    shadowed: Collection[str] | None = None,
) -> int:
    """Create Project + Package nodes and CONTAINS edges. Returns package count.

    *shadowed* is given for an overlay only (ADR-0057 Hook B): the paths it hides in its base,
    so its packages are minted only where they differ (``GraphClient.merge_package_batch``).
    """
    # root_path enables absolute-path anchor resolution for the knowledge vault
    # (a note's anchors: entry can point at a file by absolute path).
    paths = {"root_path": str(project_root.resolve()).replace("\\", "/")}
    # A worktree's name carries its own directory, not its repository's, so this is the
    # only link the worktree GC and budget have back to the main checkout once it is gone.
    if (main_root := main_checkout(project_root)) is not None:
        paths["main_root"] = str(main_root).replace("\\", "/")
    await graph.merge_project_node(project_name, **paths)
    packages = _detect_packages(project_root, exclude_dirs=exclude_dirs)
    batch = [(qn, qn.rsplit(".", 1)[-1], f"{rel_path}/__init__.py") for qn, rel_path in packages]
    if shadowed is None:
        await graph.merge_package_batch(project_name, batch)
    else:
        await graph.merge_package_batch(project_name, batch, shadowed=shadowed)
    return len(packages)


# How long a stopped consumer gets to finish before it is cancelled.
#
# The AST consumer's ``run()`` ends with ``_flush_deferred_resolution(final=True)``
# — the deferred CALLS/IMPORTS/USES_TYPE resolution, the withheld file-hash
# writes, and the end-of-run citation retry sweep that makes ADR references
# resolve at all on a cold index. This replaced a flat ``sleep(0.5)`` before an
# unconditional ``cancel()``, which was short enough that cancellation
# routinely landed *inside* that flush; ``contextlib.suppress(CancelledError)``
# then swallowed it, so the sweep silently never completed.
#
# How long a stopped consumer may go WITHOUT completing a step before teardown
# gives up on it. Not a budget for the whole final flush: that flush is unbounded
# work — since ADR-0026 it replays every rel a project-wide strategy resolved —
# so any fixed ceiling is wrong at some project size, and being wrong means the
# whole-project sweeps at the end of it are cancelled and silently skipped.
#
# That has now happened twice, both times invisibly. At 60s the cancel landed
# inside the flush, ``suppress(CancelledError)`` swallowed it, and the
# protocol-conformance sweep never ran: IMPLEMENTS 258 -> 11 and find_dead_code
# 15 -> 120, with nothing in the output saying so but one warning buried in the
# progress display. Raising the number only moves the cliff, so teardown now
# measures progress instead — a consumer that completed a resolver step or a
# batch inside this window is working, not wedged, and is left alone.
_CONSUMER_STALL_S = 120.0
# Absolute backstop so a consumer that heartbeats forever cannot wedge the CLI.
_CONSUMER_TEARDOWN_CAP_S = 3600.0
_TEARDOWN_POLL_S = 2.0

# Drain polling: start fast, back off while nothing is moving, snap back to fast the
# moment work appears. Named rather than left as locals so tests can shrink them -- as
# locals they were unpatchable, and three drain tests each paid ~1s of real sleeping.
_DRAIN_POLL_S = 0.5
_DRAIN_POLL_MAX_S = 2.0
# Floor for the settle-window clamp below, so the last poll before a drain is believed
# cannot become a busy-spin when only microseconds of the window remain.
_DRAIN_POLL_MIN_S = 0.05
# How long `lag == 0` must hold before a drain is believed. Costs more than it reads:
# the poll interval grows 1.5x per idle poll, so with the defaults the sleeps after the
# first idle poll are 0.75, 1.125 and 1.6875 and the `>= settle_s` check first passes at
# t=3.56s, not 2.0s. Named so the integration suite can shrink it -- it was five inline
# literals, and every real index in that suite paid the overshoot.
_DRAIN_SETTLE_S = 2.0


async def _stop_consumer_tasks(
    tasks: Sequence[asyncio.Task[None] | None],
    consumers: Sequence[_HasProgress | None] = (),
) -> bool:
    """Let already-stopped consumers finish their final flush, then cancel stragglers.

    Callers must have invoked ``stop()`` on every consumer first — this only
    waits. Exceptions propagate exactly as they did before (only
    ``CancelledError`` is suppressed).

    Returns True when every task finished on its own. False means at least one was
    cancelled mid-flush, so its end-of-run whole-project sweeps did not run and the
    graph is missing edges the next full index would restore — the caller is
    expected to say so out loud rather than let it pass as success.

    *consumers* is optional only so existing callers keep working; without it there
    is no heartbeat to read and the stall window becomes a flat timeout.
    """
    live = [t for t in tasks if t is not None]
    if not live:
        return True
    watched = [c for c in consumers if c is not None]

    loop = asyncio.get_event_loop()
    started = loop.time()
    last_progress = started
    while True:
        _done, still_running = await asyncio.wait(live, timeout=_TEARDOWN_POLL_S)
        if not still_running:
            return True
        # A heartbeat from ANY watched consumer counts: they are torn down together
        # and one still writing means the graph is still being completed.
        newest = max((c.progress_at for c in watched), default=0.0)
        last_progress = max(last_progress, newest)
        now = loop.time()
        stalled = now - last_progress
        if stalled < _CONSUMER_STALL_S and (now - started) < _CONSUMER_TEARDOWN_CAP_S:
            continue

        logger.warning(
            "{} consumer task(s) made no progress for {:.0f}s after stop() — cancelling. "
            "The final resolution flush is INCOMPLETE: the end-of-run protocol-conformance "
            "and citation sweeps did not run, so the graph is missing edges until the next "
            "full index.",
            len(still_running),
            stalled,
        )
        for task in still_running:
            task.cancel()
        for task in live:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        return False


async def _run_pipeline(
    bus: EventBus,
    graph: GraphClient,
    settings: AtlasSettings,
    embed: EmbedClient | None,
    drain_timeout_s: float,
    *,
    project_root: Path | None = None,
    project_filter: set[str] | None = None,
    reconcile_projects: set[str] | None = None,
    on_drain_progress: Callable[[int, int, int], None] | None = None,
    reindex_mode: bool = False,
    force_reparse: bool = False,
    replay_stale_candidates: bool = False,
) -> tuple[ASTConsumer, bool]:
    """Start inline consumers and wait for the pipeline to drain.

    Returns the AST consumer (so callers can read accumulated stats) and
    whether the pipeline fully drained before the timeout.
    When *reindex_mode* is True, reindex-tuned policies are used for
    faster polling. *force_reparse* is a different question and deliberately a
    different flag: reindex_mode is throughput tuning and is also true for a
    naturally escalated delta, while force_reparse tells the AST stage to distrust
    the ``file_hash`` gate (ADR-0042 axis B). *replay_stale_candidates* is an overlay run's
    (ADR-0057, plan PR9 §3.3): the AST stage replays its project-wide answers at the final flush.

    *reconcile_projects* defaults to *project_filter* and widens only the
    unembedded-entity sweep. ``clear_embeddings`` matches name-or-prefix, so a
    ``--reset-embeddings`` can strip vectors from sub-projects this run never
    publishes; reconciling only the published set would walk away from vectors the
    same command destroyed. ``EmbedDirty`` is exempt from the consumer's project
    filter, so widening the sweep needs no matching change there.
    """
    await bus.ensure_group(Topic.FILE_CHANGED, "ast")

    # Reindex-tuned policies: flush immediately, short blocking reads
    ast_policy = BatchPolicy(time_window_s=0, max_batch_size=30, block_ms=50) if reindex_mode else None
    embed_policy = (
        BatchPolicy(time_window_s=1.0, max_batch_size=embed.batch_size, block_ms=50)
        if reindex_mode and embed is not None
        else None
    )
    # Compiled once for the run: it holds pathspecs, and three sites below want it.
    embedding_policy = EmbedPolicy.from_settings(settings.embeddings)

    ast_consumer = ASTConsumer(
        bus,
        graph,
        settings,
        project_root=project_root,
        project_filter=project_filter,
        policy=ast_policy,
        force_reparse=force_reparse,
        replay_stale_candidates=replay_stale_candidates,
    )
    ast_task = asyncio.create_task(ast_consumer.run())

    embed_consumer: EmbedConsumer | None = None
    embed_task: asyncio.Task[None] | None = None
    if embed is not None:
        await bus.ensure_group(Topic.EMBED_DIRTY, "embed")
        embed_consumer = EmbedConsumer(
            bus,
            graph,
            embed,
            project_filter=project_filter,
            policy=embed_policy,
            embedding_policy=embedding_policy,
        )
        embed_task = asyncio.create_task(embed_consumer.run())

    try:
        drained = await _wait_for_drain(
            bus,
            drain_timeout_s,
            embed_enabled=embed is not None,
            on_drain_progress=on_drain_progress,
            settle_s=_DRAIN_SETTLE_S,
        )
        # Only worth reconciling once the run's own work has settled, and only while
        # these consumers are still alive to act on what it finds.
        sweep = reconcile_projects or project_filter
        if drained and embed is not None and sweep:
            # Reclaim before reconcile: strip what the policy excludes, then heal the
            # holes that are left. The other order would have the reconcile inspect
            # vectors this sweep is about to remove.
            await _reclaim_excluded_embeddings(graph, sweep, embedding_policy)
            drained = await _reconcile_until_embedded(
                graph,
                bus,
                sweep,
                lambda: _wait_for_drain(
                    bus,
                    drain_timeout_s,
                    embed_enabled=True,
                    on_drain_progress=on_drain_progress,
                    settle_s=_DRAIN_SETTLE_S,
                ),
                embedding_policy,
            )
    finally:
        ast_consumer.stop()
        if embed_consumer is not None:
            embed_consumer.stop()
        finished = await _stop_consumer_tasks([ast_task, embed_task], [ast_consumer, embed_consumer])
        if not finished:
            drained = False

    return ast_consumer, drained


async def _sweep_overlay(graph: GraphClient, project_name: str, *, siblings: Collection[str] = ()) -> None:
    """The end-of-run overlay sweep (ADR-0057, plan PR9 §1.5): drop the run's pending paths, move
    every own overlay edge still on a base copy the shadow set hides onto its twin (C28 i, the
    safety net -- it also covers the tombstones ``_prepare_overlay`` wrote outside any batch),
    then re-derive the retarget edges over the whole shadow set.

    Once per drained-or-not overlay run, published files or none: a base re-parse that dropped a
    call leaves a retarget only this sweep removes (C18). Last, after every pass that rewrites the
    overlay's edges, the monorepo's cross-project ones included (R12). *siblings* are the
    checkout's other overlays (a monorepo's root and sub-projects), whose edges into what
    *project_name* hides move onto its twins too.
    """
    ctx = graph.overlay_context(project_name)
    if ctx is None:
        return
    graph.set_overlay(project_name, OverlayContext(ctx.base))
    inputs = await graph.get_view_inputs(project_name)
    shadow = set((inputs or {}).get("shadow_paths") or ())
    if requeue := await graph.repoint_overlay_edges(project_name, entered=shadow, siblings=siblings):
        await graph.resolve_citations(project_name, requeue)
    await graph.retarget_overlay_edges(project_name)


@dataclass
class _DeltaDecision:
    """Result of the delta vs. full mode decision."""

    mode: str  # "full" | "delta"
    files_added: set[str]
    files_modified: set[str]
    files_deleted: set[str]


def _git_worktree_list(base_root: Path) -> list[Path] | None:
    """Return the list of worktree paths git knows about for the repo at *base_root*, or None if unavailable.

    Used to corroborate that a vanished ``base@branch`` project's checkout was
    actually removed (``git worktree remove`` drops it from this list) rather
    than merely being transiently unavailable — a directory that's still
    unmounted or otherwise inaccessible but was never properly removed still
    shows up here, often marked "prunable". ``None`` means "no independent
    signal" — callers must NOT treat that as confirmation of anything, same
    contract as _git_tracked_files.
    """
    try:
        result = subprocess.run(
            ["git", "worktree", "list", "--porcelain"],
            cwd=base_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode != 0:
            return None
    except OSError, subprocess.TimeoutExpired:
        return None
    return [
        Path(line[len("worktree ") :]).resolve() for line in result.stdout.splitlines() if line.startswith("worktree ")
    ]


async def _decide_empty_scan_deletion(graph: GraphClient, project_name: str, project_root: Path) -> _DeltaDecision:
    """Decide the delta outcome when a scan finds zero indexable files.

    Nothing left to scan could mean files were deleted/moved, a scope
    misconfiguration, or project_root being transiently unavailable —
    os.walk silently yields nothing rather than raising. Only trust this as
    a genuine deletion when git independently corroborates it: git's index
    (unaffected by atlas scope/.atlasignore) must also report zero tracked
    files. This is deliberately NOT gated by delta_threshold — an empty scan
    would compute ratio=1.0 regardless of threshold — but it must not be
    trusted blind, since destructively wiping the entire project's graph
    data is irreversible.
    """
    old_file_paths = await graph.get_project_file_paths(project_name)
    if not old_file_paths:
        return _DeltaDecision("full", set(), set(), set())

    tracked = await asyncio.to_thread(_git_tracked_files, project_root)
    if tracked is not None and not tracked:
        return _DeltaDecision("delta", set(), set(), old_file_paths)

    logger.warning(
        "Scan of '{}' found zero indexable files but the graph has {} indexed for "
        "'{}' — skipping deletion reconciliation this run (not corroborated by git; "
        "possible transient scan failure or scope misconfiguration)",
        project_root,
        len(old_file_paths),
        project_name,
    )
    return _DeltaDecision("full", set(), set(), set())


async def _raw_hash_recorded(graph: GraphClient, settings: AtlasSettings, project_name: str) -> bool:
    """Whether every file of *project_name* already carries a ``raw_hash`` under the current formula.

    Only a base needs one: the marker is read for a main checkout's projects and taken as
    given for a linked worktree's (plan C19), whose files are never another project's shadow
    key. The embedded backend never holds an overlay, so nothing there reads ``raw_hash``.
    """
    if isinstance(graph, SqliteGraphClient) or main_checkout(Path(settings.project_root).resolve()) is not None:
        return True
    records = await graph.get_project_status(project_name)
    return bool(records) and records[0]["n"].get("raw_hash_epoch") == RAW_HASH_EPOCH


async def _decide_delta_mode(  # noqa: PLR0911
    settings: AtlasSettings,
    graph: GraphClient,
    project_name: str,
    project_root: Path,
    current_file_set: set[str],
) -> _DeltaDecision:
    """Determine whether to use delta or full mode based on git diff and threshold."""
    if not current_file_set:
        return await _decide_empty_scan_deletion(graph, project_name, project_root)

    # Enumeration has to open when the EXTRACTION contract moves, not only when git does.
    # The epoch and the extraction-affecting settings live in the file_hash key (gate 2),
    # but gate 2 is only ever asked about a file this run published — and in delta mode
    # that is exactly the files git reports as changed. So on a project sitting at its
    # stored HEAD, an epoch bump alone would reach nothing at all. Comparing the key here
    # is what turns "extraction changed" into "enumerate everything and let the per-file
    # gate decide, one file at a time, whether anything actually moved".
    #
    # A project with no stored key reads as changed, which is the one-time full re-check
    # ATL-152 owes every graph indexed before the key existed.
    current_key = extraction_key(settings)
    stored_key = await graph.get_project_extraction_key(project_name)
    if stored_key != current_key:
        logger.info(
            "Extraction key changed ({} → {}) — enumerating every file so the hash gate can re-check each one",
            stored_key or "none",
            current_key,
        )
        return _DeltaDecision("full", set(), set(), set())

    # The same hole for raw_hash (ADR-0057): the hash pass stamps it on every file it is
    # handed, but a delta run hands it only what git changed, so most of a base project would
    # never get one and its first worktree would shadow -- copy -- every file. One enumeration
    # closes that; the hash gate still skips every unchanged file, so nothing is re-parsed.
    if not await _raw_hash_recorded(graph, settings, project_name):
        logger.info("Recording raw_hash for every file of '{}' — enumerating once, without a re-parse", project_name)
        return _DeltaDecision("full", set(), set(), set())

    stored_hash = await graph.get_project_git_hash(project_name)
    if stored_hash is None:
        return _DeltaDecision("full", set(), set(), set())

    git_changes = await asyncio.to_thread(_git_changed_files, project_root, stored_hash)
    if git_changes is None:
        return _DeltaDecision("full", set(), set(), set())

    old_file_paths = await graph.get_project_file_paths(project_name)
    git_changed_paths = {path for path, _ in git_changes}
    files_deleted = old_file_paths - current_file_set
    files_added = current_file_set - old_file_paths
    files_modified = (git_changed_paths & current_file_set) - files_added

    all_affected = files_added | files_modified | files_deleted
    ratio = len(all_affected) / len(current_file_set) if current_file_set else 1.0

    if ratio > settings.index.delta_threshold:
        logger.debug(
            "Delta ratio {:.0%} exceeds threshold {:.0%} — falling back to full mode",
            ratio,
            settings.index.delta_threshold,
        )
        return _DeltaDecision("full", set(), set(), set())

    if all_affected:
        logger.debug(
            "Delta mode: {} added, {} modified, {} deleted ({:.0%} of {} files)",
            len(files_added),
            len(files_modified),
            len(files_deleted),
            ratio,
            len(current_file_set),
        )
    else:
        logger.debug("Delta mode: no changes detected")

    return _DeltaDecision("delta", files_added, files_modified, files_deleted)


def _sort_files_for_indexing(files: list[str]) -> list[str]:
    """Sort files so deep modules come before shallow re-exporters.

    Ordering:
    1. Sort by depth descending (deeper files first).
    2. Within same depth: ``__init__.py`` files come LAST (they import from siblings).
    3. Stable sort preserves alphabetical order within same priority.
    """

    def _sort_key(path: str) -> tuple[int, int]:
        depth = path.count("/")
        is_init = 1 if path.endswith("__init__.py") else 0
        return (-depth, is_init)

    return sorted(files, key=_sort_key)


def _build_project_dep_graph(
    sub_projects: list[DetectedProject],
) -> dict[str, set[str]]:
    """Parse ``pyproject.toml`` ``[tool.uv.sources]`` for workspace deps.

    Returns ``{project_name: set of project_names it depends on}``.
    Handles patterns like::

        [tool.uv.sources]
        trading-core = { workspace = true }
    """
    # Build a map from normalised package name → DetectedProject.name
    pkg_to_project: dict[str, str] = {}
    for sp in sub_projects:
        # Try reading project name from pyproject.toml
        pyproject = sp.root / "pyproject.toml"
        if pyproject.is_file():
            try:
                data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
                pkg_name = data.get("project", {}).get("name", "")
                if pkg_name:
                    pkg_to_project[pkg_name.lower().replace("-", "_")] = sp.name
            except Exception:
                pass
        # Also map the directory basename
        pkg_to_project[sp.name.lower().replace("-", "_")] = sp.name

    dep_graph: dict[str, set[str]] = {sp.name: set() for sp in sub_projects}

    for sp in sub_projects:
        pyproject = sp.root / "pyproject.toml"
        if not pyproject.is_file():
            continue
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except Exception:
            continue

        uv_sources = data.get("tool", {}).get("uv", {}).get("sources", {})
        for pkg_name, source_spec in uv_sources.items():
            if isinstance(source_spec, dict) and source_spec.get("workspace"):
                normalised = pkg_name.lower().replace("-", "_")
                dep_name = pkg_to_project.get(normalised)
                if dep_name and dep_name != sp.name:
                    dep_graph[sp.name].add(dep_name)

    return dep_graph


def _topo_sort_projects(
    sub_projects: list[DetectedProject],
    dep_graph: dict[str, set[str]],
) -> list[DetectedProject]:
    """Topological sort: dependencies first, then dependents.

    Falls back to original order on cycles.
    """
    by_name = {sp.name: sp for sp in sub_projects}
    result: list[str] = []
    visited: set[str] = set()
    in_stack: set[str] = set()
    has_cycle = False

    def _visit(name: str) -> None:
        nonlocal has_cycle
        if name in in_stack:
            has_cycle = True
            return
        if name in visited:
            return
        in_stack.add(name)
        for dep in dep_graph.get(name, ()):
            if dep in by_name:
                _visit(dep)
        in_stack.discard(name)
        visited.add(name)
        result.append(name)

    for sp in sub_projects:
        _visit(sp.name)

    if has_cycle:
        logger.warning("Cycle detected in project dependency graph — using original order")
        return sub_projects

    return [by_name[name] for name in result if name in by_name]


async def _publish_events(
    bus: EventBus,
    mode: str,
    files: list[str],
    decision: _DeltaDecision,
    *,
    project_name: str = "",
    project_root: str = "",
) -> int:
    """Publish FileChanged events and return the count published."""
    if mode == "delta":
        events: list[Event] = []
        events.extend(
            FileChanged(path=fp, change_type="created", project_name=project_name, project_root=project_root)
            for fp in decision.files_added
        )
        events.extend(
            FileChanged(path=fp, change_type="modified", project_name=project_name, project_root=project_root)
            for fp in decision.files_modified
        )
        events.extend(
            FileChanged(path=fp, change_type="deleted", project_name=project_name, project_root=project_root)
            for fp in decision.files_deleted
        )
        if events:
            await bus.publish_many(Topic.FILE_CHANGED, events)
        logger.debug("Published {} FileChanged events (delta)", len(events))
        return len(events)

    full_events: list[Event] = [
        FileChanged(path=file_path, change_type="created", project_name=project_name, project_root=project_root)
        for file_path in files
    ]
    # A file deleted since the last index is not in *files*, so nothing else would ever
    # tell the AST stage about it — see _reconcile_full_deletions for why that used to be
    # covered and no longer is.
    full_events.extend(
        FileChanged(path=fp, change_type="deleted", project_name=project_name, project_root=project_root)
        for fp in decision.files_deleted
    )
    if full_events:
        await bus.publish_many(Topic.FILE_CHANGED, full_events)
    logger.debug("Published {} FileChanged events (full)", len(full_events))
    return len(full_events)


async def _reconcile_full_deletions(
    graph: GraphClient,
    project_name: str,
    files: Iterable[str],
    decision: _DeltaDecision,
    *,
    enabled: bool,
) -> _DeltaDecision:
    """Give an explicit ``--full`` the deleted-file set its delta sibling already computes.

    ``_publish_events``' full branch emits one ``created`` per file that exists on disk, so
    nothing tells the AST stage about a file deleted since the last index. Until ADR-0042
    split the flags, ``--full`` covered that by deleting the whole project first; now that it
    destroys nothing, a deleted or renamed file would keep its entities, edges and vectors
    forever, because the hash gate guarantees no later run revisits them.

    Keyed on the *flag*, never on ``decision.mode == "full"``. ``_decide_delta_mode`` returns
    a full decision with an empty ``files_deleted`` in several places where that emptiness is
    the point — most sharply ``_decide_empty_scan_deletion``, where a zero-file scan git does
    not corroborate (an unmounted path, an `rm -rf` mid-checkout) must leave the graph alone
    rather than read as "every file was deleted". Reconciling those would turn a transient
    misconfiguration into a wipe, which is the opposite of this epic.

    After ``--reset`` there is nothing left to reconcile against, so the caller passes False.
    """
    if not enabled or decision.mode != "full":
        return decision
    stale = await graph.get_project_file_paths(project_name) - set(files)
    if not stale:
        return decision
    logger.debug("Full index of '{}': reconciling {} file(s) deleted since the last run", project_name, len(stale))
    return _DeltaDecision("full", decision.files_added, decision.files_modified, stale)


@dataclass(frozen=True, slots=True)
class OverlayDiff:
    """A checkout's files against its base's (ADR-0057 §3.2), by content and never by git."""

    overlay: frozenset[str]  # differ from the base's copy, or the base has none: stored in the overlay
    tombstones: frozenset[str]  # the base's files this checkout lacks -- deleted, renamed away, or out of its scope
    unchanged: frozenset[str]  # equal to the base's copy: read from the base


async def classify_overlay(
    graph: GraphClient, base: str, project_root: Path, files: Collection[str], *, key: str
) -> OverlayDiff:
    """Diff *files* (under *project_root*) against *base* by ``raw_hash`` (ADR-0057 §3.2).

    One read of the base -- its every file's ``raw_hash``, which is also its path list -- and
    one pass over this checkout's bytes, which is I/O only. A rename is a tombstone plus an
    add, as ``--no-renames`` would show it. A file that cannot be read, or that the base holds
    without a ``raw_hash`` yet, counts as differing: the AST stage then defers or parses it,
    which can only store too much, never hide the base's copy behind nothing.
    """
    base_raw = await graph.get_base_raw_hashes(base)

    def _hash_files() -> dict[str, str]:
        hashes: dict[str, str] = {}
        for fp in files:
            try:
                hashes[fp] = _compute_raw_hash((project_root / fp).read_bytes(), key)
            except OSError:
                continue
        return hashes

    own = await asyncio.to_thread(_hash_files)
    unchanged = {fp for fp, raw in own.items() if base_raw.get(fp) == raw}
    return OverlayDiff(
        overlay=frozenset(set(files) - unchanged),
        tombstones=frozenset(base_raw.keys() - set(files)),
        unchanged=frozenset(unchanged),
    )


@dataclass(frozen=True, slots=True)
class _OverlayPlan:
    """What an overlay run publishes, and what it recorded before publishing."""

    decision: _DeltaDecision
    packages: int
    # The base's epochs this run diffed against, stored as ``base_epoch_seen`` /
    # ``base_generation_seen`` once the run drains (what ``_base_staleness`` compares).
    seen: dict[str, Any]


async def _prepare_overlay(
    settings: AtlasSettings,
    graph: GraphClient,
    project_name: str,
    project_root: Path,
    files: list[str],
    *,
    base: str,
    reason: str,
    exclude_package_dirs: list[str] | None = None,
    scope_paths: list[str] | None = None,
) -> _OverlayPlan:
    """Diff an overlay checkout against *base*, record its state, and decide what to publish.

    Replaces the delta decision and the package hierarchy for an overlay, and leaves both
    untouched for every full project (ADR-0057, plan PR7):

    - **What it holds.** The overlay's own copy of a path is held for every path in its shadow
      set or with its own nodes. A project indexed in full before becomes an overlay by being
      rebuilt (plan D19): a full copy of every unchanged file would duplicate the base's.
    - **What is published,** every run, by content: each differing file (the AST stage's gate
      skips one whose stored copy is current), each held file now equal to the base again (a
      revert, which the AST stage carries out), and each held file this checkout lost. A file
      equal to the base and not held is not published at all, which is what keeps a run small.
    - **The shadow set written now** keeps what is held (the AST stage removes a revert, in its
      required order) and adds every tombstone. Never a differing file: that enters the set
      only after the AST stage has upserted its nodes (a duplicate window, never a hole).
    - **An empty scan** that git does not corroborate publishes and records nothing, exactly as
      ``_decide_empty_scan_deletion`` refuses to read a transient scan failure as a wipe: here it
      would hide every base file in the overlay's view.
    - **A scoped run** (*scope_paths*: --scope or a configured ``[scope] paths``, relative to
      *project_root*) decides only inside its scope: a base file outside it is not a tombstone
      and a held file outside it is not lost, or one scoped run would hide most of the base
      behind nothing. Every caller whose scan is narrowed passes the paths it narrowed by.
    """
    graph.set_overlay(project_name, OverlayContext(base))
    inputs = await graph.get_view_inputs(project_name)
    held_paths = await graph.get_project_file_paths(project_name) if inputs is not None else set()
    if inputs is not None and inputs.get("mode") != "overlay" and held_paths:
        logger.warning(
            "'{}' was indexed in full; rebuilding it as an overlay on '{}' ({} file(s) held)",
            project_name,
            base,
            len(held_paths),
        )
        if scope_paths:
            logger.warning(
                "Scoped run on '{}': its full copy is removed but only {} is re-indexed; files outside it "
                "show base '{}' until an unscoped index run",
                project_name,
                ", ".join(scope_paths),
                base,
            )
        await graph.delete_project_data(project_name)
        inputs, held_paths = None, set()
    elif inputs is not None and overlay_behind(inputs):
        # The base moved since this overlay last reconciled (plan PR9 §7.1, §7.3): what its own
        # files resolved into the base may name what the base no longer has, or miss a closer
        # candidate it gained. Every held file re-parses and re-resolves; a new base generation
        # (a --reset base, whose rebuild DETACHed every overlay edge into it) is the same repair,
        # and keeps the overlay's vectors where a rebuild would buy them again.
        reconciled = inputs.get("base_epoch_seen") is not None or inputs.get("base_generation_seen") is not None
        if reconciled and inputs.get("base_generation") != inputs.get("base_generation_seen"):
            logger.warning(
                "Base '{}' was rebuilt since '{}' last reconciled; re-resolving its {} held file(s)",
                base,
                project_name,
                len(held_paths),
            )
        await graph.clear_overlay_gate_hashes(project_name)
    old_shadow = set(inputs["shadow_paths"]) if inputs is not None and inputs.get("mode") == "overlay" else set()

    if not files:
        tracked = await asyncio.to_thread(_git_tracked_files, project_root)
        if tracked is None or tracked:
            logger.warning(
                "Scan of '{}' found zero indexable files; not reading that as every file of base '{}' "
                "deleted in '{}' (not corroborated by git)",
                project_root,
                base,
                project_name,
            )
            packages = await _create_package_hierarchy(
                graph, project_name, project_root, exclude_dirs=exclude_package_dirs, shadowed=old_shadow
            )
            return _OverlayPlan(_DeltaDecision("delta", set(), set(), set()), packages, {})

    (base_node,) = [r["n"] for r in await graph.get_project_status(base)] or [{}]
    seen = {"base_epoch_seen": base_node.get("content_epoch"), "base_generation_seen": base_node.get("base_generation")}
    diff = await classify_overlay(graph, base, project_root, files, key=extraction_key(settings))
    # A --scope run scanned a subset, so a path outside it proves nothing: not lost by this
    # checkout (no tombstone, no deletion), and its shadow entry stays as it was.
    prefixes = [p.replace("\\", "/").rstrip("/") for p in scope_paths or ()]

    def in_run(path: str) -> bool:
        return not prefixes or _matches_any_prefix(path, prefixes)

    tombstones = {p for p in diff.tombstones if in_run(p)}
    held = old_shadow | held_paths
    on_disk = set(files)
    decision = _DeltaDecision(
        "delta",
        files_added=set(diff.overlay - held),
        files_modified=set(diff.overlay & held) | set(diff.unchanged & held),
        files_deleted={p for p in held_paths - on_disk if in_run(p)},
    )
    shadow = {p for p in old_shadow if p in on_disk or p in held_paths or not in_run(p)} | tombstones

    packages = await _create_package_hierarchy(
        graph,
        project_name,
        project_root,
        exclude_dirs=exclude_package_dirs,
        shadowed=diff.overlay | tombstones | {p for p in old_shadow if not in_run(p)},
    )
    # After the hierarchy, which creates the Project node this is written on, and before
    # anything is published: the AST stage reads the mode and the base from it (plan C5).
    await graph.set_overlay_state(
        project_name, mode="overlay", mode_reason=reason, base_project=base, shadow_paths=sorted(shadow)
    )
    # What this run will parse that the set does not hide yet: until each one's batch lands, a
    # resolver defers rather than link to the base copy it is about to hide (plan PR9, C28 ii).
    graph.set_overlay(project_name, OverlayContext(base, pending=frozenset(diff.overlay - shadow)))
    logger.debug(
        "Overlay '{}' on '{}': {} differing, {} tombstone(s), {} unchanged; publishing {}",
        project_name,
        base,
        len(diff.overlay),
        len(diff.tombstones),
        len(diff.unchanged),
        len(decision.files_added) + len(decision.files_modified) + len(decision.files_deleted),
    )
    return _OverlayPlan(decision, packages, seen)


async def _rebuild_former_overlay(graph: GraphClient, project_name: str, eligibility: Eligibility) -> bool:
    """Delete *project_name* when it was stored as an overlay and no longer indexes as one (the
    overlay -> full half of plan D19, PR9 §7.2); True when it did, so the run indexes it in full.

    An overlay holds only the files that differ from its base, so a delta run over it would
    leave a full project missing everything else -- and still carrying the overlay's edges and
    shadow set. Only a configuration difference gets here: a base that is gone or not yet
    re-indexed makes ``overlay_eligibility`` answer ``wait`` instead (R9).
    """
    if project_name not in eligibility.overlays_before:
        return False
    logger.warning("'{}' was an overlay; rebuilding it in full ({})", project_name, eligibility.reason)
    await graph.delete_project_data(project_name)
    return True


def _waiting(eligibility: Eligibility, project_name: str, files: int, started: float) -> IndexResult:
    """A run that indexes nothing because its base is being rebuilt (plan D12): the checkout
    stays as it was, and stale, until a run finds the base drained."""
    logger.info("Not indexing '{}' this run: {}", project_name, eligibility.reason)
    return IndexResult(
        files_scanned=files, files_published=0, entities_total=0, duration_s=time.monotonic() - started, mode="wait"
    )


def _record_index_metrics(span: Any, mode: str, files: int, entities: int, duration: float) -> None:
    """Record OTel span attributes and metrics for an indexing run."""
    if span is not None:
        span.set_attribute("mode", mode)
        span.set_attribute("files_scanned", files)
        span.set_attribute("entities_total", entities)
    m = get_metrics()
    m.index_files_total.add(files)
    m.index_entities_total.add(entities)
    m.index_duration.record(duration)


async def _index_external_stubs(settings: AtlasSettings, graph: GraphClient, project_name: str) -> int:
    """Give every resolvable ExternalPackage its public API surface (ATL-191 P3-P5).

    Runs after provenance so the whole external picture is settled in one place, and after
    the graph already holds the package nodes -- the stub pass fills nodes in, it never
    decides which packages exist. A name nothing imported is not stubbed, because there is
    nothing to hang it on.

    **Skipped when the installed version has not moved.** Reading 30 packages costs several
    seconds and almost none of them change between indexes; `stub_version` on the package
    node is what makes an ordinary re-index pay nothing. It also means a dependency upgrade
    *does* re-read, which is the case a `file_hash` gate cannot cover -- the source is in
    site-packages, not the repo.

    Failures are logged and swallowed. This is enrichment on top of a graph that is already
    complete and correct; a library whose entrypoint will not parse must not fail an index.
    """
    if not settings.libraries.stubs:
        return 0
    packages = await graph.get_package_dependents(limit=10_000)
    # Only the Python ecosystem can be stubbed from this process: `find_spec` searches
    # *this* interpreter's path, so a gem, a crate or an image resolves to nothing no
    # matter what. Before ATL-194 that was discovered one failed `find_spec` at a time;
    # the ecosystem makes it a filter (85 rubygems and 4 docker names skipped here).
    names = [p["package"] for p in packages if p["package"] and p.get("ecosystem") == ECOSYSTEM_PYPI]
    if not names:
        return 0

    # `known` is keyed `{ecosystem}/{name}`; the stub reader speaks bare import names.
    stubbed = await graph.get_stubbed_package_versions(project_name)
    prefix = f"{ECOSYSTEM_PYPI}/"
    known = {q.removeprefix(prefix): v for q, v in stubbed.items() if q.startswith(prefix)}
    results = read_package_stubs(names, settings.libraries, known)
    written = 0
    for name, result in results.items():
        qualified = external_qualified_name(ECOSYSTEM_PYPI, name).removeprefix("ext/")
        symbols = [
            {
                "uid": f"{project_name}:ext/{qualified}.{symbol.name}",
                "qualified_name": f"ext/{qualified}.{symbol.name}",
                "name": symbol.name,
                "kind": symbol.kind,
                "signature": symbol.signature,
                "docstring": symbol.docstring,
            }
            for symbol in result.symbols
        ]
        try:
            written += await graph.upsert_external_stubs(
                project_name, qualified, symbols, version=result.target.version, source=result.target.kind
            )
        except Exception as exc:
            logger.warning("Stub write failed for '{}': {}", name, exc)
    if written:
        logger.info(
            "Stub-indexed {} entrypoint(s) across {} external package(s) for '{}'",
            written,
            len(results),
            project_name,
        )
    return written


async def index_project(
    settings: AtlasSettings,
    graph: GraphClient,
    bus: EventBus,
    *,
    scope_paths: list[str] | None = None,
    full_reindex: bool = False,
    reset: bool = False,
    reset_embeddings: bool = False,
    drain_timeout_s: float = 600.0,
    project_name: str | None = None,
    project_root: Path | None = None,
    on_drain_progress: Callable[[int, int, int], None] | None = None,
    limiter: Limiter,
) -> IndexResult:
    """Run a full or delta index of the project through the event pipeline.

    Three independent axes, one flag each (ADR-0042): *full_reindex* enumerates every
    file and distrusts the ``file_hash`` gate and destroys nothing; *reset* deletes the
    project's data first; *reset_embeddings* drops its vectors and keeps the graph.

    1. Scan files
    2. Optionally wipe old data (reset)
    3. Decide full vs. delta mode (git diff, threshold check)
    4. Create Project + Package hierarchy in the graph
    5. Publish FileChanged events to Valkey (all or delta-only)
    6. Run inline AST + Embed consumers until the pipeline drains
    7. Update Project metadata (counts, git hash, delta stats)

    In monorepo mode, *project_name* and *project_root* override the
    settings-derived defaults so that each sub-project can be indexed
    with its own root while sharing infra config from the monorepo settings.

    On drain timeout the run returns ``drained=False`` and git_hash is not
    advanced, so the next run retries the delta.
    """
    project_name = project_name or derive_project_name(Path(settings.project_root))
    with _tracer.start_as_current_span("index_project", attributes={"project_name": project_name}) as idx_span:
        return await _index_project_inner(
            settings,
            graph,
            bus,
            scope_paths=scope_paths,
            full_reindex=full_reindex,
            reset=reset,
            reset_embeddings=reset_embeddings,
            drain_timeout_s=drain_timeout_s,
            project_name=project_name,
            project_root=project_root,
            span=idx_span,
            on_drain_progress=on_drain_progress,
            limiter=limiter,
        )


async def _index_project_inner(  # noqa: PLR0912, PLR0915
    settings: AtlasSettings,
    graph: GraphClient,
    bus: EventBus,
    *,
    scope_paths: list[str] | None = None,
    full_reindex: bool = False,
    reset: bool = False,
    reset_embeddings: bool = False,
    drain_timeout_s: float = 600.0,
    project_name: str,
    project_root: Path | None = None,
    span: Any = None,
    on_drain_progress: Callable[[int, int, int], None] | None = None,
    limiter: Limiter,
) -> IndexResult:
    """Inner implementation of index_project with active span."""
    start = time.monotonic()
    project_root = (project_root or Path(settings.project_root)).resolve()

    # 1. Scan files
    files, skipped_no_grammar = scan_files_reporting_gaps(project_root, settings, scope_paths)
    logger.debug("Scanned {} indexable files", len(files))
    # Deliberately no early return on `not files`: an empty scan (all source
    # files deleted/moved, or a scope misconfiguration) must still flow through
    # the delta decision below so stale entities are reconciled and Project
    # metadata is updated — matching the monorepo path (publish_project_changes),
    # which has no such early return.

    # 2. Embedding setup + model lock check (skipped in lightweight mode)
    embed: EmbedClient | None = None
    if settings.embeddings.enabled:
        embed = EmbedClient(settings.embeddings, limiter=limiter)

    if reset:
        # The flush is here and not under --full because the streams are shared: an
        # XTRIM discards a concurrent daemon's queued work for every project, not just
        # this one (ADR-0009). A --full deletes nothing, so it has nothing to flush.
        logger.debug("Reset: deleting existing data for '{}'", project_name)
        await bus.flush()
        await graph.delete_project_data(project_name)

    cleared_by_lock = False
    if settings.embeddings.enabled and embed is not None:
        dimension = await _resolve_dimension(embed, settings.embeddings.dimension)
        # The opt-in is destruction, never enumeration. --full authorising a
        # database-wide clear_embeddings is the coupling ADR-0042 exists to break.
        cleared_by_lock = await _check_model_lock(
            graph,
            settings.embeddings.model,
            dimension,
            project=project_name,
            reindex=reset or reset_embeddings,
        )
    if reset_embeddings and not cleared_by_lock:
        # The lock clears only when the model or dimension actually moved, so an
        # unchanged config -- or --no-embed, which skips the lock entirely -- would make
        # --reset-embeddings a confirmed no-op. Scoped to this project (name-or-prefix)
        # because nothing global changed: clearing every project for one project's
        # request is ATL-135.
        cleared = await graph.clear_embeddings(project_name)
        logger.info("Cleared {:,} vector(s) for project '{}'", cleared, project_name)

    # 3. Decide overlay vs. full (ADR-0057), then full vs. delta mode
    eligibility = await overlay_eligibility(graph, settings)
    if eligibility.mode == "wait":
        return _waiting(eligibility, project_name, len(files), start)
    overlay: _OverlayPlan | None = None
    if eligibility.mode == "overlay" and eligibility.base is not None:
        # An overlay decides by content against its base, and builds its own package
        # hierarchy (Hook B); steps 3 and 4 below are the full project's.
        overlay = await _prepare_overlay(
            settings,
            graph,
            project_name,
            project_root,
            files,
            base=eligibility.base,
            reason=eligibility.reason,
            # The scan above narrowed by these: --scope, else [scope] paths (FileScope's fallback).
            scope_paths=settings.scope.paths if scope_paths is None else scope_paths,
        )
        decision, pkg_count = overlay.decision, overlay.packages
    else:
        graph.set_overlay(project_name, None)
        rebuilt = await _rebuild_former_overlay(graph, project_name, eligibility)
        if full_reindex or reset or rebuilt:
            decision = _DeltaDecision("full", set(), set(), set())
        else:
            decision = await _decide_delta_mode(settings, graph, project_name, project_root, set(files))
        decision = await _reconcile_full_deletions(
            graph, project_name, files, decision, enabled=full_reindex and not reset
        )

        # 4. Create Project + Package hierarchy
        pkg_count = await _create_package_hierarchy(graph, project_name, project_root)
    logger.debug("Created {} package node(s)", pkg_count)

    # 5. Sort files for optimal resolution order (deep modules before __init__.py)
    files = _sort_files_for_indexing(files)

    # 6. Publish events
    published = await _publish_events(
        bus, decision.mode, files, decision, project_name=project_name, project_root=str(project_root)
    )

    # 7. Start inline consumers and wait for drain
    reindex_mode = full_reindex or reset or decision.mode == "full"
    ast_stats = None
    drained = True
    # --reset-embeddings publishes nothing on an unchanged tree, and the only pass that
    # re-queues vector-less entities (_reconcile_missing_embeddings) lives inside
    # _run_pipeline -- so without the second clause the flag clears every vector and
    # re-embeds none. The AST stage still receives no events, so nothing is re-parsed.
    if published > 0 or (reset_embeddings and embed is not None):
        ast_consumer, drained = await _run_pipeline(
            bus,
            graph,
            settings,
            embed,
            drain_timeout_s,
            project_root=project_root,
            project_filter={project_name},
            reconcile_projects=await _cleared_embedding_scope(
                graph, project_name, cleared=reset_embeddings or cleared_by_lock
            ),
            on_drain_progress=on_drain_progress,
            reindex_mode=reindex_mode,
            force_reparse=full_reindex or reset,
            replay_stale_candidates=overlay is not None,
        )
        ast_stats = ast_consumer.stats
    if overlay is not None:
        await _sweep_overlay(graph, project_name)

    # 7. Restate the manifest as Project -[DEPENDS_ON {version}]-> ExternalPackage edges
    dep_versions = _parse_dependency_versions(project_root)
    if dep_versions:
        await graph.update_external_package_versions(project_name, dep_versions)
    # After the versions, never before: "declared" IS the DEPENDS_ON edge written above,
    # so classifying first would mark everything transitive and never revisit it.
    provenance = await graph.classify_external_package_provenance(project_name)
    if provenance:
        logger.debug("External package provenance for {}: {}", project_name, provenance)

    # 7b. Read the public entrypoints of the external packages that resolve here. Not for an
    # overlay: its base already holds them, and the stub pass reads every project's packages.
    if overlay is None:
        await _index_external_stubs(settings, graph, project_name)

    # 8. Update Project metadata
    entity_count = await graph.count_entities(project_name)
    git_hash = _get_git_hash(project_root)
    metadata: dict[str, Any] = {
        "last_indexed_at": time.time(),
        "file_count": len(files),
        "entity_count": entity_count,
        "index_mode": decision.mode,
    }
    # Only advance git_hash when the pipeline drained: an un-advanced git_hash
    # makes the next delta run republish the missed files and drain the
    # leftover backlog (durability contract #5).
    if git_hash and drained:
        metadata["git_hash"] = git_hash
    # Gated on `drained` for the same reason as git_hash: the key is a checkpoint meaning
    # "every file in this project has been parsed under this extraction contract", and a
    # run that timed out has not earned it. Advancing it early would leave the next delta
    # run trusting stored file hashes the timed-out run never rewrote.
    if drained:
        metadata["extraction_key"] = extraction_key(settings)
    # A drained enumeration handed every file to the hash pass, which stamped its raw_hash. A
    # --scope run enumerates a subset only, so it proves nothing about the rest.
    if drained and decision.mode == "full" and not scope_paths:
        metadata["raw_hash_epoch"] = RAW_HASH_EPOCH
    # The base state a drained overlay run has reconciled against (ADR-0057 §4). Not a --scope
    # run's: it diffed a subset, so the rest may still be stale against that state.
    if drained and overlay is not None and not scope_paths:
        metadata.update(overlay.seen)
    if decision.mode == "delta":
        metadata["delta_files_added"] = len(decision.files_added)
        metadata["delta_files_modified"] = len(decision.files_modified)
        metadata["delta_files_deleted"] = len(decision.files_deleted)
    await graph.update_project_metadata(project_name, **metadata)
    await graph.set_overlay_state(
        project_name, mode=eligibility.mode, mode_reason=eligibility.reason, base_project=eligibility.base
    )

    # 9. Record the architecture snapshot (ATL-121)
    await _record_architecture_snapshot(graph, project_name, git_hash or "", skipped_no_grammar)

    duration = time.monotonic() - start
    delta_stats = _build_delta_stats(decision, ast_stats) if decision.mode == "delta" else None

    logger.debug(
        "Indexing complete ({}): {} files scanned, {} published, {} entities, {:.1f}s",
        decision.mode,
        len(files),
        published,
        entity_count,
        duration,
    )

    _record_index_metrics(span, decision.mode, len(files), entity_count, duration)

    return IndexResult(
        files_scanned=len(files),
        files_published=published,
        entities_total=entity_count,
        duration_s=duration,
        mode=decision.mode,
        delta_stats=delta_stats,
        drained=drained,
        skipped_no_grammar=skipped_no_grammar,
    )


async def index_monorepo(
    settings: AtlasSettings,
    graph: GraphClient,
    bus: EventBus,
    *,
    scope_projects: list[str] | None = None,
    full_reindex: bool = False,
    reset: bool = False,
    reset_embeddings: bool = False,
    drain_timeout_s: float = 600.0,
    on_progress: Callable[[str, int, int], None] | None = None,
    on_drain_progress: Callable[[int, int, int], None] | None = None,
    limiter: Limiter,
) -> list[IndexResult]:
    """Index a monorepo: detect sub-projects, index each, resolve cross-project imports.

    Flow:
    1. Detect sub-projects via markers and explicit config.
    2. Filter by *scope_projects* if specified (supports exact match + glob).
    3. Index each sub-project via ``index_project()`` with overridden root + name.
    4. Index root project (files not inside any sub-project).
    5. Resolve cross-project imports and create DEPENDS_ON edges.

    If *on_progress* is provided, it is called after each sub-project finishes
    with ``(project_name, current_1based, total)``.
    """
    with _tracer.start_as_current_span("index_monorepo"):
        return await _index_monorepo_inner(
            settings,
            graph,
            bus,
            scope_projects=scope_projects,
            full_reindex=full_reindex,
            reset=reset,
            reset_embeddings=reset_embeddings,
            drain_timeout_s=drain_timeout_s,
            on_progress=on_progress,
            on_drain_progress=on_drain_progress,
            limiter=limiter,
        )


@dataclass
class _ProjectPublishResult:
    """Result of the publish phase for a single project within a monorepo."""

    project_name: str
    project_root: Path
    files_scanned: int
    files_published: int
    mode: str  # "full" | "delta"
    decision: _DeltaDecision
    overlay: _OverlayPlan | None = None


async def publish_project_changes(
    settings: AtlasSettings,
    graph: GraphClient,
    bus: EventBus,
    project_name: str,
    project_root: Path,
    files: list[str],
    *,
    full_reindex: bool = False,
    reset: bool = False,
    exclude_package_dirs: list[str] | None = None,
    overlay_base: str | None = None,
    overlay_reason: str = "",
    scope_paths: list[str] | None = None,
    eligibility: Eligibility | None = None,
) -> _ProjectPublishResult:
    """Scan, decide delta/full, create packages, and publish events for one project.

    *exclude_package_dirs* (relative POSIX paths) are pruned from the package
    hierarchy walk — used by the monorepo root project so its Package nodes
    never reach into sub-project directories.

    *overlay_base* makes the project an overlay on that base project (ADR-0057), recorded
    with *overlay_reason*: its decision and packages come from :func:`_prepare_overlay`.
    *scope_paths* are the prefixes *files* was narrowed by, relative to *project_root*; an
    overlay decides nothing outside them. *eligibility* is the checkout's verdict, which names
    the projects stored as overlays before this run (plan PR9 §7.2).

    Does NOT create consumers or wait for drain — callers manage the shared pipeline.
    """
    if reset:
        # The monorepo's per-sub-project delete. delete_project_data is exact-match, so
        # this loop -- once per detected sub-project, with its own prefixed name -- is
        # how one --reset reaches N projects. The CLI preflight enumerates that same
        # list rather than a prefix match over the graph.
        logger.debug("Reset: deleting existing data for '{}'", project_name)
        await graph.delete_project_data(project_name)

    overlay: _OverlayPlan | None = None
    if overlay_base is not None:
        overlay = await _prepare_overlay(
            settings,
            graph,
            project_name,
            project_root,
            files,
            base=overlay_base,
            reason=overlay_reason,
            exclude_package_dirs=exclude_package_dirs,
            scope_paths=scope_paths,
        )
        decision, pkg_count = overlay.decision, overlay.packages
    else:
        graph.set_overlay(project_name, None)
        rebuilt = eligibility is not None and await _rebuild_former_overlay(graph, project_name, eligibility)
        # Decide full vs. delta mode
        if full_reindex or reset or rebuilt:
            decision = _DeltaDecision("full", set(), set(), set())
        else:
            decision = await _decide_delta_mode(settings, graph, project_name, project_root, set(files))
        decision = await _reconcile_full_deletions(
            graph, project_name, files, decision, enabled=full_reindex and not reset
        )

        # Create Project + Package hierarchy
        pkg_count = await _create_package_hierarchy(
            graph, project_name, project_root, exclude_dirs=exclude_package_dirs
        )
    logger.debug("'{}': {} package node(s)", project_name, pkg_count)

    # Sort files for optimal resolution order
    files = _sort_files_for_indexing(files)

    # Publish events
    published = await _publish_events(
        bus,
        decision.mode,
        files,
        decision,
        project_name=project_name,
        project_root=str(project_root),
    )

    return _ProjectPublishResult(
        project_name=project_name,
        project_root=project_root,
        files_scanned=len(files),
        files_published=published,
        mode=decision.mode,
        decision=decision,
        overlay=overlay,
    )


async def _index_monorepo_inner(  # noqa: PLR0912, PLR0915
    settings: AtlasSettings,
    graph: GraphClient,
    bus: EventBus,
    *,
    scope_projects: list[str] | None = None,
    full_reindex: bool = False,
    reset: bool = False,
    reset_embeddings: bool = False,
    drain_timeout_s: float = 600.0,
    on_progress: Callable[[str, int, int], None] | None = None,
    on_drain_progress: Callable[[int, int, int], None] | None = None,
    limiter: Limiter,
) -> list[IndexResult]:
    """Inner implementation of index_monorepo.

    Uses a shared consumer pipeline across all sub-projects: file discovery
    and publishing run per sub-project, but tier consumers run continuously
    with a single drain at the end.
    """
    project_root = Path(settings.project_root).resolve()
    sub_projects = detect_sub_projects(project_root, settings.monorepo)

    if not sub_projects:
        logger.info("No sub-projects detected — falling back to single-project index")
        result = await index_project(
            settings,
            graph,
            bus,
            full_reindex=full_reindex,
            reset=reset,
            reset_embeddings=reset_embeddings,
            drain_timeout_s=drain_timeout_s,
            limiter=limiter,
        )
        return [result]

    logger.info("Detected {} sub-project(s): {}", len(sub_projects), ", ".join(sp.name for sp in sub_projects))

    # Full set of sub-project paths, captured BEFORE scope filtering — files
    # under an excluded sub-project still belong to that sub-project, not the
    # root, and must stay excluded from both root_only_files and the root
    # project's package hierarchy.
    all_sub_paths = [sp.path for sp in sub_projects]

    # Filter by --project globs and by settings.scope.paths. Shared with the CLI's
    # destructive preflight, which has to name exactly the projects a --reset will
    # delete -- a sub-project with zero scope overlap is outside the configured scope
    # and must not be indexed at all. One that does overlap is scanned with a
    # translated, sub-relative prefix list (see _sub_project_scope_paths below).
    selected = select_sub_projects(sub_projects, settings, scope_projects)
    if len(selected) != len(sub_projects):
        dropped = sorted({sp.name for sp in sub_projects} - {sp.name for sp in selected})
        logger.info("Skipping sub-project(s) outside --project / scope.paths: {}", ", ".join(dropped))
    sub_projects = selected
    logger.info("Indexing {} sub-project(s): {}", len(sub_projects), ", ".join(sp.name for sp in sub_projects))

    # Topological sort: process dependency packages before dependents
    dep_graph = _build_project_dep_graph(sub_projects)
    sub_projects = _topo_sort_projects(sub_projects, dep_graph)

    # Compute the root name once — sub-projects are prefixed with it
    root_name = derive_project_name(project_root)

    # One verdict for the checkout (ADR-0057): its sub-projects pair with the base's by path.
    eligibility = await overlay_eligibility(
        graph, settings, sub_paths={f"{root_name}/{sp.name}": sp.path for sp in sub_projects}, rebuilding=reset
    )
    if eligibility.mode == "wait":
        return [_waiting(eligibility, root_name, 0, time.monotonic())]

    def overlay_base(name: str) -> str | None:
        """The base project *name* overlays: the base's root for the root, the paired base sub
        for a sub-project (by path, never by name -- ``Eligibility.base_subs``)."""
        if eligibility.mode != "overlay":
            return None
        return eligibility.base if name == root_name else eligibility.base_subs.get(name)

    # Pre-scan root files to determine if there's a root project (needed for total count)
    root_scope = FileScope(project_root, settings)
    root_files = root_scope.scan()
    root_only_files = [f for f in root_files if not any(f == sp or f.startswith(sp + "/") for sp in all_sub_paths)]
    has_root = bool(root_only_files)
    total = len(sub_projects) + (1 if has_root else 0)

    # --- Shared embedding resources (created once) ---
    embed: EmbedClient | None = None
    cleared_by_lock = False
    if settings.embeddings.enabled:
        embed = EmbedClient(settings.embeddings, limiter=limiter)
        dimension = await _resolve_dimension(embed, settings.embeddings.dimension)
        # Destruction is the opt-in, not enumeration -- see _index_project_inner.
        cleared_by_lock = await _check_model_lock(
            graph,
            settings.embeddings.model,
            dimension,
            project=root_name,
            reindex=reset or reset_embeddings,
        )
    if reset_embeddings and not cleared_by_lock:
        # Name-or-prefix, so one call reaches the root and every "{root}/" child.
        cleared = await graph.clear_embeddings(root_name)
        logger.info("Cleared {:,} vector(s) for '{}' and its sub-projects", cleared, root_name)

    if reset:
        await bus.flush()

    # --- Start shared consumers (once for entire monorepo) ---
    reindex_mode = full_reindex or reset

    await bus.ensure_group(Topic.FILE_CHANGED, "ast")

    ast_policy = BatchPolicy(time_window_s=0, max_batch_size=30, block_ms=50) if reindex_mode else None
    embed_policy = (
        BatchPolicy(time_window_s=1.0, max_batch_size=embed.batch_size, block_ms=50)
        if reindex_mode and embed is not None
        else None
    )
    embedding_policy = EmbedPolicy.from_settings(settings.embeddings)

    ast_consumer = ASTConsumer(
        bus,
        graph,
        settings,
        project_root=project_root,
        policy=ast_policy,
        force_reparse=full_reindex or reset,
        # One verdict for the checkout, known before any sub-project publishes (S1).
        replay_stale_candidates=eligibility.mode == "overlay",
    )

    consumer_tasks: list[asyncio.Task[None]] = []
    consumer_tasks.append(asyncio.create_task(ast_consumer.run()))

    embed_consumer: EmbedConsumer | None = None
    if embed is not None:
        await bus.ensure_group(Topic.EMBED_DIRTY, "embed")
        embed_consumer = EmbedConsumer(bus, graph, embed, policy=embed_policy, embedding_policy=embedding_policy)
        consumer_tasks.append(asyncio.create_task(embed_consumer.run()))

    start = time.monotonic()
    publish_results: list[_ProjectPublishResult] = []
    drained = False

    try:
        # --- Publish phase: scan + publish per sub-project (fast) ---
        for i, sub in enumerate(sub_projects, 1):
            prefixed_name = f"{root_name}/{sub.name}"
            logger.debug("Publishing sub-project '{}' at {}", prefixed_name, sub.path)
            if on_progress is not None:
                on_progress(prefixed_name, i - 1, total)

            sub_scope_paths = _sub_project_scope_paths(settings.scope.paths, sub.path) if settings.scope.paths else None
            sub_files = scan_files(sub.root, settings, sub_scope_paths)
            pr = await publish_project_changes(
                settings,
                graph,
                bus,
                prefixed_name,
                sub.root,
                sub_files,
                full_reindex=full_reindex,
                reset=reset,
                overlay_base=overlay_base(prefixed_name),
                overlay_reason=eligibility.reason,
                scope_paths=sub_scope_paths,
                eligibility=eligibility,
            )
            publish_results.append(pr)

            if on_progress is not None:
                on_progress(prefixed_name, i, total)

        # Publish root project files (outside any sub-project)
        root_pr: _ProjectPublishResult | None = None
        if root_only_files:
            logger.debug(
                "Publishing root project '{}' ({} file(s) outside sub-projects)", root_name, len(root_only_files)
            )
            if on_progress is not None:
                on_progress(root_name, total - 1, total)

            root_pr = await publish_project_changes(
                settings,
                graph,
                bus,
                root_name,
                project_root,
                root_only_files,
                full_reindex=full_reindex,
                reset=reset,
                exclude_package_dirs=all_sub_paths,
                overlay_base=overlay_base(root_name),
                overlay_reason=eligibility.reason,
                # root_scope narrowed by these; the root's paths are the repo's own.
                scope_paths=settings.scope.paths,
                eligibility=eligibility,
            )
            publish_results.append(root_pr)

            if on_progress is not None:
                on_progress(root_name, total, total)

        # --- Wait for ALL stages to drain (once) ---
        drained = await _wait_for_drain(
            bus,
            drain_timeout_s,
            embed_enabled=embed is not None,
            on_drain_progress=on_drain_progress,
            settle_s=_DRAIN_SETTLE_S,
        )
        if drained and embed is not None:
            names = {pr.project_name for pr in publish_results}
            # The clear reaches every "{root}/" child, including sub-projects a --project
            # scope kept this run from publishing. Sweeping only the published set is how
            # one flag destroys a sibling's vectors and then walks away from them.
            names |= (
                await _cleared_embedding_scope(graph, root_name, cleared=reset_embeddings or cleared_by_lock) or set()
            )
            await _reclaim_excluded_embeddings(graph, names, embedding_policy)
            drained = await _reconcile_until_embedded(
                graph,
                bus,
                names,
                lambda: _wait_for_drain(
                    bus,
                    drain_timeout_s,
                    embed_enabled=True,
                    on_drain_progress=on_drain_progress,
                    settle_s=_DRAIN_SETTLE_S,
                ),
                embedding_policy,
            )

    finally:
        # --- Tear down consumers (once) ---
        ast_consumer.stop()
        if embed_consumer is not None:
            embed_consumer.stop()
        await _stop_consumer_tasks(consumer_tasks, [ast_consumer, embed_consumer])

    # --- Update metadata + build results per project ---
    results: list[IndexResult] = []
    for pr in publish_results:
        # Restate the manifest as dependency edges (see step 7 of the single-project path)
        dep_versions = _parse_dependency_versions(pr.project_root)
        if dep_versions:
            await graph.update_external_package_versions(pr.project_name, dep_versions)

        entity_count = await graph.count_entities(pr.project_name)
        git_hash = _get_git_hash(pr.project_root)
        metadata: dict[str, Any] = {
            "last_indexed_at": time.time(),
            "file_count": pr.files_scanned,
            "entity_count": entity_count,
            "index_mode": pr.mode,
        }
        # Only advance git_hash when the shared pipeline drained (coarse per-run
        # gate): an un-advanced git_hash makes the next delta run republish the
        # missed files and drain the leftover backlog (durability contract #5).
        if git_hash and drained:
            metadata["git_hash"] = git_hash
        # Same gate, same reason as git_hash, and it must be written here as well as on
        # the single-project path: every sub-project has its own Project node, and one
        # that never stores the key reads as "extraction changed" on every single run.
        if drained:
            metadata["extraction_key"] = extraction_key(settings)
        if drained and pr.mode == "full":
            metadata["raw_hash_epoch"] = RAW_HASH_EPOCH
        if drained and pr.overlay is not None:
            metadata.update(pr.overlay.seen)
        if pr.mode == "delta":
            metadata["delta_files_added"] = len(pr.decision.files_added)
            metadata["delta_files_modified"] = len(pr.decision.files_modified)
            metadata["delta_files_deleted"] = len(pr.decision.files_deleted)
        await graph.update_project_metadata(pr.project_name, **metadata)
        await graph.set_overlay_state(
            pr.project_name,
            mode=eligibility.mode,
            mode_reason=eligibility.reason,
            base_project=eligibility.base
            if pr.project_name == root_name
            else eligibility.base_subs.get(pr.project_name),
        )

        # Use shared start time — in monorepo mode all projects share one pipeline,
        # so per-project publish timestamps don't reflect actual processing duration.
        duration = time.monotonic() - start
        delta_stats = _build_delta_stats(pr.decision, ast_consumer.stats) if pr.mode == "delta" else None
        results.append(
            IndexResult(
                files_scanned=pr.files_scanned,
                files_published=pr.files_published,
                entities_total=entity_count,
                duration_s=duration,
                mode=pr.mode,
                delta_stats=delta_stats,
                drained=drained,
            )
        )

    # Cross-project import resolution
    all_project_names = [f"{root_name}/{sp.name}" for sp in sub_projects]
    if root_only_files:
        all_project_names.append(root_name)

    if len(all_project_names) > 1:
        rewired = await graph.resolve_cross_project_imports(all_project_names)
        logger.debug("Cross-project import resolution: {} imports rewired", rewired)
        depends_count = await graph.create_depends_on_edges(all_project_names)
        logger.debug("Created {} DEPENDS_ON edge(s)", depends_count)
        # After the import rewire, so a warehouse stub that a sibling project turned out to
        # define is already gone rather than being matched twice.
        fed = await graph.resolve_warehouse_objects(all_project_names)
        logger.debug("Warehouse resolution: {} FEEDS edge(s)", fed)
    # After the cross-project passes, which rewrite the overlays' cross-project edges (R12).
    overlays = [pr.project_name for pr in publish_results if pr.overlay is not None]
    for name in overlays:
        await _sweep_overlay(graph, name, siblings=[o for o in overlays if o != name])

    logger.debug("Monorepo indexing completed in {:.1f}s", time.monotonic() - start)

    return results


def _build_delta_stats(decision: _DeltaDecision, ast_stats: Any) -> DeltaStats:
    """Build DeltaStats from the decision and AST consumer stats."""
    return DeltaStats(
        files_added=len(decision.files_added),
        files_modified=len(decision.files_modified),
        files_deleted=len(decision.files_deleted),
        entities_added=ast_stats.entities_added if ast_stats else 0,
        entities_modified=ast_stats.entities_modified if ast_stats else 0,
        entities_deleted=ast_stats.entities_deleted if ast_stats else 0,
        entities_unchanged=ast_stats.entities_unchanged if ast_stats else 0,
    )


async def _reclaim_excluded_embeddings(graph: GraphClient, project_names: Iterable[str], policy: EmbedPolicy) -> int:
    """Strip vectors from nodes the embedding policy now excludes. Returns how many.

    A policy applied only at write time leaves every vector bought under the old one in
    place, and on a project holding a large generated-config tree that can be most of the
    graph's vectors. This is what makes a policy change take effect on the next
    ``atlas index`` rather than on a ``--reset-embeddings``, which would re-bill every
    vector in the database for a dimension change nobody made.

    Pure graph work: no provider call, no re-embedding, nothing recomputed. And nothing
    is deleted but the vector — the node keeps its name, its edges and its FTS document,
    which is the whole claim that excluded is not invisible.
    """
    if policy.is_permissive:
        return 0
    # Same rule as the reconcile sweep: the kind axis can be pushed into the query unless
    # `include` re-admits by path, because that decision needs the path and kind together.
    kinds: Collection[str] = () if policy.include_paths is not None else policy.exclude_kinds
    if not kinds and policy.exclude_paths is None:
        return 0
    total = 0
    for project_name in project_names:
        rows = await graph.find_embedded_entities(project_name, kinds=kinds)
        doomed = [uid for uid, kind, file_path in rows if not policy.allows(kind, file_path)]
        if doomed:
            total += await graph.clear_embeddings_for_uids(doomed)
    if total:
        logger.info(
            "Reclaimed {} vector(s) from entities the embedding policy excludes — they stay "
            "indexed and searchable by name and by BM25",
            total,
        )
    return total


async def _reconcile_missing_embeddings(
    graph: GraphClient, bus: EventBus, project_names: Iterable[str], policy: EmbedPolicy
) -> set[str]:
    """Republish embed work for entities that hold no vector, and return their uids.

    The AST stage already refuses to re-embed an entity that has one
    (``has_embedding``, consumers.py) — but that check is downstream of two
    content-based skips, so it is unreachable for the entities that need it most.
    A file whose hash is unchanged is never parsed, and in delta mode (which is
    every daemon-driven index) it is never even published. So an ``EmbedDirty``
    lost to a poison-park or an abandoned PEL is lost for good: measured, 144
    entities across 4 files stayed unembedded through a subsequent *full* re-index.

    Fixing it at the gate cannot work, because in delta mode there is no gate —
    the file is not in the batch at all. Reconciling desired state against actual
    state is what makes the pipeline self-healing rather than merely retryable,
    and it catches every cause rather than the one that happened to be found.

    *policy* is what teaches it that "no vector" can be intentional (ATL-166). This is
    the gate site that bites: ungated, every entity the policy excludes is re-queued on
    every single run, the embed stage drops them all, the next pass finds exactly the
    same set, and :func:`_reconcile_until_embedded` gives up with a warning about lost
    work — permanently, on a graph where nothing is wrong.
    """
    refs: list[Event] = []
    queued: set[str] = set()
    # The kind axis goes into the query so the per-project cap is spent on real holes
    # rather than on excluded entities. It can only go there when nothing re-admits by
    # path, because `include` beats `exclude_kinds` and that decision needs both halves;
    # with an include list the query filters nothing and the policy is applied below.
    db_kinds: Collection[str] = () if policy.include_paths is not None else policy.exclude_kinds
    for project_name in project_names:
        for uid, label, kind, file_path in await graph.find_unembedded_entities(project_name, exclude_kinds=db_kinds):
            if not policy.allows(kind, file_path):
                continue
            # EntityRef.qualified_name carries the *uid* — the embed consumer feeds it
            # straight to read_entity_texts(uids=...), so a real qualified name silently
            # matches nothing and the batch completes having done no work.
            refs.append(
                EmbedDirty(
                    entity=EntityRef(qualified_name=uid, node_type=label, file_path=file_path),
                    significance=Significance.HIGH,
                )
            )
            queued.add(uid)
    if refs:
        logger.warning(
            "Re-queued {} entity(ies) that had no embedding — earlier embed work was lost, "
            "not skipped; re-embedding now",
            len(refs),
        )
        await bus.publish_many(Topic.EMBED_DIRTY, refs)
    return queued


async def _cleared_embedding_scope(graph: GraphClient, project_name: str, *, cleared: bool) -> set[str] | None:
    """Every project a ``clear_embeddings(project_name)`` reached, or None if none did.

    ``clear_embeddings`` matches name-or-prefix in one call, so it strips ``{root}/{sub}``
    even when the run was scoped to one sub-project or to the root alone. The sweep that
    re-embeds afterwards is driven by what this run *published*, which is the narrower set
    — so without this, a ``--reset-embeddings --project auth`` destroys ``myrepo/shared``'s
    vectors and never puts them back, and only a separate index of that sub-project would
    notice.
    """
    if not cleared:
        return None
    return {project_name, *(row["name"] for row in await graph.count_project_data(project_name))}


async def _reconcile_until_embedded(
    graph: GraphClient,
    bus: EventBus,
    project_names: Iterable[str],
    drain: Callable[[], Awaitable[bool]],
    policy: EmbedPolicy | None = None,
) -> bool:
    """Re-queue vector-less entities and drain, repeatedly, until none are left.

    ``find_unembedded_entities`` is capped at 5,000 per project, so one pass restores at
    most that many. That cap is invisible while the only caller is a delta run healing a
    handful of lost ``EmbedDirty`` events, and fatal for ``--reset-embeddings``, which
    deliberately empties the whole project: on the 35,104-entity project ADR-0042 cites,
    a single pass would re-embed 5,000, exit 0, and leave 30,104 entities unsearchable.
    A later ``atlas index`` cannot recover them either — on an unchanged tree it publishes
    nothing and never starts a pipeline for the reconcile to run in.

    Stops when a pass re-queues exactly what the one before it did. That means the embed
    stage is not making progress on those entities (an over-length node, a provider
    rejecting them), and another lap would only re-bill work that already failed.
    """
    names = list(project_names)
    drained = True
    previous: set[str] | None = None
    while True:
        queued = await _reconcile_missing_embeddings(
            graph, bus, names, policy or EmbedPolicy.from_settings(EmbeddingSettings())
        )
        if not queued:
            return drained
        if queued == previous:
            logger.warning(
                "{} entity(ies) still hold no embedding after a pass that re-queued the same work — "
                "stopping rather than paying for it again; check the embed stage logs",
                len(queued),
            )
            return drained
        previous = queued
        drained = await drain()
        if not drained:
            return False


async def _wait_for_drain(
    bus: EventBus,
    timeout_s: float,
    *,
    embed_enabled: bool = True,
    on_drain_progress: Callable[[int, int, int], None] | None = None,
    settle_s: float = _DRAIN_SETTLE_S,
) -> bool:
    """Poll stream groups until AST and (optionally) Embed consumers are drained.

    Returns ``True`` when every queried group has ``pending == 0`` and
    ``lag == 0`` sustained for *settle_s*, ``False`` on timeout.  A ``lag``
    of ``None`` means unknown (the stream was trimmed past the group's read
    position) and is treated as NOT drained.

    If *on_drain_progress* is provided, it is called each poll cycle with
    ``(t1_remaining, t2_remaining, t3_remaining)`` so callers can display
    pipeline progress to the user.  ``t1_remaining`` is always 0 (kept for
    callback signature compatibility).
    """
    deadline = time.monotonic() + timeout_s
    settled_since: float | None = None
    poll_interval = _DRAIN_POLL_S
    t2_remaining: int | None = -1
    t3_remaining: int | None = -1
    infos = []

    while time.monotonic() < deadline:
        queries: list[tuple[Topic, str]] = [(Topic.FILE_CHANGED, "ast")]
        if embed_enabled:
            queries.append((Topic.EMBED_DIRTY, "embed"))

        infos = await bus.stream_group_info_multi(queries)

        # Build topic→remaining maps so we don't need fragile index tracking.
        # lag=None → remaining unknown (not drained); display pending only.
        remaining: dict[Topic, int | None] = {}
        display: dict[Topic, int] = {}
        for (topic, _), info in zip(queries, infos, strict=True):
            pending, lag = info["pending"], info["lag"]
            remaining[topic] = None if lag is None else pending + lag
            display[topic] = pending if lag is None else pending + lag
        t2_remaining = remaining.get(Topic.FILE_CHANGED, 0)
        t3_remaining = remaining.get(Topic.EMBED_DIRTY, 0)

        if on_drain_progress is not None:
            on_drain_progress(0, display.get(Topic.FILE_CHANGED, 0), display.get(Topic.EMBED_DIRTY, 0))

        if t2_remaining == 0 and t3_remaining == 0:
            if settled_since is None:
                settled_since = time.monotonic()
            elif time.monotonic() - settled_since >= settle_s:
                logger.debug("Pipeline drained after {:.1f}s settling", time.monotonic() - settled_since)
                return True
            # Adaptive backoff: poll less frequently once idle
            poll_interval = min(_DRAIN_POLL_MAX_S, poll_interval * 1.5)
            # ...but never sleep past the end of the settle window. Without this the
            # backoff overshoots badly: from 0.5 the idle sleeps are 0.75, 1.125 and
            # 1.6875, so the `>= settle_s` check above first passes at t=3.56s for a
            # settle_s of 2.0 -- 78% more than the constant reads, on every drain.
            #
            # This shortens the *sleep*, never the window. The check is unchanged, so a
            # drain is still only believed after a full `settle_s` of observed quiet;
            # what changes is that the loop stops sleeping past the moment it could have
            # concluded. Same poll count, honest cost -- which matters because ADR-0043
            # reports production pacing constants rather than lowering them, and a
            # constant that charges 78% more than it says makes that report a lie.
            sleep_for = min(poll_interval, max(_DRAIN_POLL_MIN_S, settle_s - (time.monotonic() - settled_since)))
        else:
            settled_since = None
            poll_interval = _DRAIN_POLL_S  # reset to fast polling when work is happening
            sleep_for = poll_interval

        await asyncio.sleep(sleep_for)

    logger.error(
        "Pipeline drain timed out after {:.0f}s — t2={} t3={}; "
        "index metadata will NOT advance; re-run 'atlas index' to retry the missed files",
        timeout_s,
        t2_remaining,
        t3_remaining,
    )
    return False


# ---------------------------------------------------------------------------
# Worktree-project GC (§3.9)
# ---------------------------------------------------------------------------


class WorktreeBudgetError(RuntimeError):
    """A new worktree's first index would take its repository past ``[worktrees] max_projects``."""


@dataclass(frozen=True)
class _WorktreeCheckout:
    """One linked worktree's projects: its own, plus the monorepo sub-projects inside it."""

    name: str
    root_path: str
    members: tuple[str, ...]
    main_root: Path | None
    last_used: float | None
    # The linked worktree's own directory. Equal to root_path except for a monorepo
    # sub-project whose top project is no longer in the graph: its root is a directory
    # *inside* the worktree, which git never lists and which carries no ``.git`` of its own.
    checkout_root: str

    @property
    def orphaned_sub_project(self) -> bool:
        return self.checkout_root != self.root_path


def _claude_worktree_dir(root: PurePosixPath) -> PurePosixPath | None:
    """The nearest ``<main>/.claude/worktrees/<name>`` at or above *root*, or None."""
    for candidate in (root, *root.parents):
        if candidate.parent.name == "worktrees" and candidate.parent.parent.name == ".claude":
            return candidate
    return None


def _checkout_dir(root_path: str) -> str:
    """The worktree directory a project at *root_path* was indexed from.

    While the directory is there, the filesystem answers: the nearest ancestor holding a
    ``.git`` *file* -- what makes a directory a linked worktree. A main checkout's ``.git``
    directory ends the search: nothing there is a worktree's. The filesystem goes first
    because a linked worktree may itself sit inside a Claude worktree; read from the path,
    it would be judged as that worktree's sub-project and deleted as "switched".

    Only a checkout that no longer exists falls back to Claude Code's layout, read from the
    path alone at any depth.
    """
    root = Path(root_path)
    if root.is_dir():
        git_root = find_git_root(root)
        if git_root is None or git_root == root.resolve() or not (git_root / ".git").is_file():
            return root_path
        return git_root.as_posix()
    stored = PurePosixPath(root_path)
    if (claude := _claude_worktree_dir(stored)) is not None:
        return root_path if claude == stored else str(claude)
    return root_path


def _worktree_main_root(node: dict[str, Any], checkout_root: str, roots_by_name: dict[str, str]) -> Path | None:
    """The main checkout behind a worktree project, or None when nothing ties it to one.

    ``main_root`` is stamped by ``_create_package_hierarchy``; a checkout indexed before
    that falls back to asking git while it still exists, then to Claude Code's own
    ``<main>/.claude/worktrees/<name>`` layout, then to a main project the name's ``@``
    prefix happens to match. The name alone is not enough: a worktree is named after
    *its own* directory, so ``agent-1@agent-1`` names no project at all, which is how
    every Claude Code worktree used to be skipped by this sweep forever.

    Both lookups go through *checkout_root*, not the project's own root: a sub-project's
    root has no ``.git`` to ask, and its ``.claude/worktrees/<name>`` is an ancestor further
    up than the immediate parent. Missing that kept every orphaned sub-project forever.
    """
    stored = node.get("main_root")
    if stored:
        return Path(stored)
    root = Path(checkout_root)
    if root.is_dir():
        return main_checkout(root)
    if (claude := _claude_worktree_dir(PurePosixPath(checkout_root))) is not None:
        return Path(str(claude.parent.parent.parent))
    base_root = roots_by_name.get(node["project_name"].rpartition("@")[0])
    return Path(base_root) if base_root else None


def _worktree_checkouts(records: list[dict[str, Any]]) -> list[_WorktreeCheckout]:
    """Group the graph's worktree projects by the checkout they were indexed from.

    A monorepo worktree is several projects (``a@b`` and ``a@b/core``), and they live and
    die together. Membership needs both the name prefix and a root inside the checkout's
    root, because a branch name may contain ``/`` too.
    """
    nodes = [n for r in records if (n := r.get("n")) is not None and n.get("project_name") and n.get("root_path")]
    roots_by_name = {n["project_name"]: n["root_path"] for n in nodes}
    worktree = [n for n in nodes if "@" in n["project_name"]]

    def inside(child: dict[str, Any], parent: dict[str, Any]) -> bool:
        return child is not parent and (
            child["project_name"].startswith(parent["project_name"] + "/")
            and PurePosixPath(child["root_path"]).is_relative_to(PurePosixPath(parent["root_path"]))
        )

    checkouts = []
    for top in worktree:
        if any(inside(top, other) for other in worktree):
            continue
        members = [top, *(n for n in worktree if inside(n, top))]
        stamps = [s for m in members for s in (m.get("last_indexed_at"), m.get("last_used_at")) if s is not None]
        checkout_root = _checkout_dir(top["root_path"])
        checkouts.append(
            _WorktreeCheckout(
                name=top["project_name"],
                root_path=top["root_path"],
                members=tuple(m["project_name"] for m in members),
                main_root=_worktree_main_root(top, checkout_root, roots_by_name),
                last_used=max(stamps, default=None),
                checkout_root=checkout_root,
            )
        )
    return checkouts


def worktree_project_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """How many worktree projects each main checkout holds, keyed by its path (``atlas status``)."""
    counts: Counter[str] = Counter()
    for checkout in _worktree_checkouts(records):
        if checkout.main_root is not None:
            counts[str(checkout.main_root).replace("\\", "/")] += 1
    return dict(counts)


async def _checkout_removal_reason(checkout: _WorktreeCheckout, idle_days: float, now: float) -> str:
    """Why *checkout*'s projects can go, or ``""`` to keep them.

    Removal is irreversible, and this sweeps every project sharing the database, so
    each reason must be corroborated rather than inferred:

    - **Gone** only when the main checkout's ``git worktree list`` agrees: a drive that is
      merely unmounted still shows up there.
    - **Switched** only when the checkout's HEAD names another branch: the project's name
      carries its branch, so ``git switch`` inside a worktree starts a new project and
      leaves the old one behind on a directory that still exists.
    - **Idle** only from a stamp: a checkout with none is kept.

    A checkout no main checkout can be found for is never touched.

    An orphaned sub-project (its top project already gone from the graph) is judged by the
    worktree it sits in, never by its own root: that root is a subdirectory, which no
    ``git worktree list`` contains and whose derived name is not the project's, so asking
    about it directly would delete a live worktree's sub-project as removed or switched.
    The branch is checked against the ``<top>`` its name was built from instead.
    """
    if checkout.main_root is None:
        logger.warning("GC: no main checkout found for worktree project '{}' — keeping it", checkout.name)
        return ""
    checkout_dir = checkout.checkout_root
    root = Path(checkout_dir)
    if not root.is_dir():
        worktrees = (
            await asyncio.to_thread(_git_worktree_list, checkout.main_root) if checkout.main_root.is_dir() else None
        )
        if worktrees is None:
            logger.warning(
                "GC: worktree project '{}' checkout is unreachable ({}) and its main checkout {} cannot "
                "corroborate a removal — keeping it",
                checkout.name,
                checkout_dir,
                checkout.main_root,
            )
        elif root.resolve() not in worktrees:
            return f"its checkout {checkout_dir} was removed"
    elif get_worktree_branch(root) is not None:
        current = derive_project_name(root)
        same = checkout.name.startswith(current + "/") if checkout.orphaned_sub_project else checkout.name == current
        if not same:
            return f"its checkout {checkout_dir} is now '{current}'"
    if checkout.last_used is not None and now - checkout.last_used > idle_days * 86_400:
        return f"nothing has used it for {(now - checkout.last_used) / 86_400:.0f} days"
    return ""


def queue_opener(settings: AtlasSettings) -> OpenBus:
    """Open the configured queue backend bound to a given project, closing what it opened."""

    @contextlib.asynccontextmanager
    async def open_bus(project_name: str) -> AsyncGenerator[Any]:
        async with use_queue(settings, project_name=project_name) as (bus, _limiter):
            yield bus

    return open_bus


def _sub_project_owner_root(name: str, root_path: str) -> str | None:
    """The directory of the monorepo root that sub-project *name* at *root_path* was indexed from, or None.

    A sub-project is ``<root>/<sub>``. The root's name is its directory's (``dir`` or
    ``dir@branch``), so that directory is a proper ancestor of the sub-project's root.
    A worktree branch with a ``/`` in it (``base@feature/x``) normally has no such ancestor:
    its root *is* the ``base`` directory. It does when ``[project] name`` names the repo
    after its main checkout and the worktree sits inside that (``.claude/worktrees/``), so
    the walk stops at a checkout boundary: a monorepo root and its sub-projects are one
    checkout, and a directory at or below the root that is a checkout of its own -- a
    Claude worktree by its path, or anything holding ``.git`` on disk -- ends the search.
    """
    prefix, sep, _sub = name.rpartition("/")
    base = prefix.partition("@")[0]
    if not sep or not base:
        return None

    def is_checkout(d: PurePosixPath) -> bool:
        return _claude_worktree_dir(d) == d or (Path(str(d)) / ".git").exists()

    root = PurePosixPath(root_path.replace("\\", "/"))
    if is_checkout(root):
        return None
    for ancestor in root.parents:
        if ancestor.name == base:
            return str(ancestor)
        if is_checkout(ancestor):
            return None
    return None


def queue_owner(name: str, roots: Mapping[str, str | None]) -> str:
    """The project whose streams and indexer lease cover project *name*.

    A monorepo sub-project ``root/sub`` is indexed by its root's run, under the root's lease
    and into the root's streams -- also when the root holds no files of its own and so has
    no Project node. A worktree branch can contain ``/`` too (``base@feature/x``), so the
    prefix counts only when it is a project whose root contains this one, or, with no such
    project, when this root sits below a directory of that name.

    *roots* maps the graph's project names to their ``root_path`` (``None`` when unknown;
    an unknown root is trusted, as before roots were compared).
    """
    prefix, sep, _sub = name.rpartition("/")
    if not sep:
        return name
    own_root = roots.get(name)
    if prefix in roots:
        parent_root = roots[prefix]
        if own_root is None or parent_root is None:
            return prefix
        return prefix if PurePosixPath(own_root).is_relative_to(PurePosixPath(parent_root)) else name
    if own_root is not None and _sub_project_owner_root(name, own_root) is not None:
        return prefix
    return name


def project_roots(records: list[dict[str, Any]]) -> dict[str, str | None]:
    """``{project_name: root_path}`` for the graph's Project records."""
    return {n["project_name"]: n.get("root_path") for r in records if (n := r.get("n")) and n.get("project_name")}


@dataclass(frozen=True)
class GroupRemoval:
    """What :func:`remove_project_group` did to one group."""

    owner: str
    reason: str = ""
    removed: tuple[str, ...] = ()
    #: Entries deleted from the owner's queue; None when it was kept (still in use, or a
    #: backend with no per-project queue data).
    queue_removed: int | None = None
    #: Why nothing was removed, when nothing was.
    skipped: str = ""


async def remove_project_group(graph: GraphBackend, open_bus: OpenBus, owner: str, judge: _Judge) -> GroupRemoval:
    """Delete one group of projects under its queue owner's indexer lease, then the owner's queue.

    The one removal path for the worktree GC, the worktree budget and ``atlas project prune``.
    The lease is taken without waiting and without asking anyone to yield: a holder is an
    indexer at work, and its group is skipped, not interrupted. Inside the lease *judge*
    decides again from the graph as it is now -- what qualified when the plan was made may
    have been indexed or used since -- and names the members to delete. The owner's queue
    goes only once no project under that owner is left in the graph.

    An embedded SQLite queue holds one lease for the checkout it lives in, never the
    target's, so there is nothing to take there; the re-judgement is the only guard.
    """
    async with open_bus(owner) as bus:
        guard = (
            contextlib.nullcontext()
            if isinstance(bus, SqliteEventBus)
            else hold_indexer_lease(bus, wait_s=0, request_yield=False)
        )
        try:
            async with guard:
                reason, members = await judge(await graph.get_project_status())
                if not reason:
                    return GroupRemoval(owner, skipped="no longer qualifies")
                logger.info("Removing project(s) {} — {}", ", ".join(members), reason)
                for name in members:
                    await graph.delete_project_data(name)
                left = project_roots(await graph.get_project_status())
                queue_removed: int | None = None
                if not any(queue_owner(name, left) == owner for name in left):
                    queue_removed = await bus.delete_project_queue()
        except IndexerBusyError as exc:
            return GroupRemoval(owner, skipped=f"an indexer holds its lease: {exc.holder}")
    return GroupRemoval(owner, reason=reason, removed=members, queue_removed=queue_removed)


async def plan_worktree_gc(
    records: list[dict[str, Any]], *, idle_days: float, now: float
) -> list[tuple[_WorktreeCheckout, str]]:
    """The worktree checkouts that may go, each with why: gone, switched branch, or idle."""
    planned = []
    for checkout in _worktree_checkouts(records):
        reason = await _checkout_removal_reason(checkout, idle_days, now)
        if reason:
            planned.append((checkout, reason))
    return planned


def _checkout_judge(name: str, *, reason: str = "", idle_days: float = 0.0, now: float = 0.0) -> _Judge:
    """Re-find checkout *name* in fresh records; a fixed *reason* only needs it to still exist."""

    async def judge(records: list[dict[str, Any]]) -> tuple[str, tuple[str, ...]]:
        checkout = next((c for c in _worktree_checkouts(records) if c.name == name), None)
        if checkout is None:
            return "", ()
        return reason or await _checkout_removal_reason(checkout, idle_days, now), checkout.members

    return judge


async def _remove_checkout(
    graph: GraphBackend, open_bus: OpenBus, checkout: _WorktreeCheckout, records: list[dict[str, Any]], judge: _Judge
) -> list[str]:
    owner = queue_owner(checkout.name, project_roots(records))
    outcome = await remove_project_group(graph, open_bus, owner, judge)
    if outcome.skipped:
        logger.info("GC: kept worktree project '{}' — {}", checkout.name, outcome.skipped)
    return list(outcome.removed)


async def gc_worktree_projects(
    graph: GraphBackend, open_bus: OpenBus, *, idle_days: float, now: float | None = None
) -> list[str]:
    """Delete worktree projects whose checkout is gone, moved to another branch, or idle.

    Runs at the start of every indexing daemon and hourly while it holds its lease, for
    every project sharing the database, and before a new worktree's first index
    (:func:`check_worktree_budget`). Each checkout goes through :func:`remove_project_group`,
    so one an indexer is working in is skipped. Returns the project names removed.
    """
    now = time.time() if now is None else now
    records = await graph.get_project_status()
    removed: list[str] = []
    for checkout, _reason in await plan_worktree_gc(records, idle_days=idle_days, now=now):
        judge = _checkout_judge(checkout.name, idle_days=idle_days, now=now)
        removed += await _remove_checkout(graph, open_bus, checkout, records, judge)
    return removed


@dataclass(frozen=True, slots=True)
class Eligibility:
    """How a project indexes this run (ADR-0057): as an overlay on its main checkout's project, or not.

    ``wait`` means the base is being rebuilt right now: the worktree indexes nothing this run
    and stays stale, rather than turning into a full copy for the length of a ``--reset``.
    """

    mode: Literal["overlay", "wait", "full"]
    reason: str
    base: str | None = None
    base_subs: Mapping[str, str] = field(default_factory=dict)  # W/sub -> B/sub
    # This checkout's projects stored as overlays before this run (plan PR9 §7.2): one the
    # verdict no longer makes an overlay is rebuilt in full rather than kept half-built.
    overlays_before: frozenset[str] = frozenset()


def overlay_behind(inputs: Mapping[str, Any] | None) -> bool:
    """Whether an overlay's base moved since it last reconciled (ADR-0057 §4, plan D11/D18).

    *inputs* is ``get_view_inputs``'s row. Moved means the base's ``(content_epoch,
    base_generation)`` differs from the pair the overlay stored, a None on either side included:
    a base created before generations existed gains one at its first ``--reset``. False for
    anything that is not an overlay.
    """
    if not inputs or not inputs.get("base_project"):
        return False
    seen = (inputs.get("base_epoch_seen"), inputs.get("base_generation_seen"))
    current = (inputs.get("base_content_epoch"), inputs.get("base_generation"))
    return seen != current


async def overlay_pairs(graph: GraphBackend, project_root: Path) -> dict[str, str]:
    """``{overlay: base}`` for every project of the checkout at *project_root* stored as an
    overlay -- its root project and its sub-projects. Empty, with no query, outside a linked
    worktree: a main checkout never holds one. Not conditional on ``[worktrees] overlay``: what
    was stored while it was on is still there after it is turned off."""
    root = project_root.resolve()
    if main_checkout(root) is None:
        return {}
    return {
        n["project_name"]: n["base_project"]
        for r in await graph.get_project_status()
        if (n := r.get("n"))
        and n.get("mode") == "overlay"
        and n.get("base_project")
        and within(n.get("root_path") or "", root)
    }


async def overlay_eligibility(  # noqa: PLR0911, PLR0912 -- one return per check, in order
    graph: GraphBackend,
    settings: AtlasSettings,
    *,
    sub_paths: Mapping[str, str] | None = None,
    open_bus: OpenBus | None = None,
    rebuilding: bool = False,
) -> Eligibility:
    """Whether the checkout at ``settings.project_root`` indexes as an overlay.

    The only code that can answer ``overlay``; every check must pass, in this order:

    1. ``[worktrees] overlay`` is on;
    2. a Memgraph graph -- the embedded backend stores no overlays;
    3. a linked worktree, whose main checkout is indexed as a ``full`` project (the base);
    4. the same ``extraction_key``. A stored key that differs only because the base has not
       been re-indexed under the current code yet -- its own settings give W's key -- is
       ``wait``, as is a base that has never finished an index; either waits only while the
       base's indexer lease is held, because nothing else will ever finish it (plan C2, C11);
    5. the same embedding model, a missing one included (the dimension is enforced database-wide
       by ``assert_embedding_dimension_matches``), and the same ``search.test_patterns``, which
       steer resolution without being part of the extraction key;
    6. every sub-project in *sub_paths* (W's sub-project name -> its checkout-relative path)
       pairs with a ``full`` base project at the same path under the main checkout, matched
       by ``root_path`` and never by name.

    *open_bus* opens a project's queue to read its lease; it defaults to the configured queue.
    *rebuilding* says the caller deletes this checkout's projects before indexing (a monorepo
    ``--reset``), so none of them counts as an overlay already.
    """
    if not settings.worktrees.overlay:
        stored = {} if rebuilding else await overlay_pairs(graph, Path(settings.project_root))
        return Eligibility("full", "overlay indexing is off ([worktrees] overlay)", overlays_before=frozenset(stored))
    if isinstance(graph, SqliteGraphClient):
        return Eligibility("full", "the embedded SQLite backend stores no overlays")
    root = Path(settings.project_root).resolve()
    main_root = main_checkout(root)
    if main_root is None:
        return Eligibility("full", "not a linked worktree")

    nodes = [n for r in await graph.get_project_status() if (n := r.get("n")) and n.get("root_path")]

    def project_at(path: Path) -> dict[str, Any] | None:
        return next((n for n in nodes if _same_path(n["root_path"], str(path))), None)

    # Already overlays: a reason that only lasts until the base is back or re-indexed keeps them
    # waiting, never rebuilds them in full (plan PR9 R9, D17). Only a configuration difference
    # does, and then all of them (§7.2).
    before = frozenset(
        n["project_name"]
        for n in nodes
        if not rebuilding and n.get("mode") == "overlay" and within(n["root_path"], root)
    )
    own = project_at(root)
    held_base = own.get("base_project") if own is not None and own["project_name"] in before else None

    def full(reason: str) -> Eligibility:
        return Eligibility("full", reason, overlays_before=before)

    def transient(reason: str, base_name: str | None) -> Eligibility:
        if before:
            return Eligibility(
                "wait", f"{reason}; kept as an overlay until it is (--reset indexes it in full)", base=base_name
            )
        return full(reason)

    base = project_at(main_root)
    if base is None:
        if before:
            return transient(f"base '{held_base or main_root}' is gone", held_base)
        return full(f"its main checkout {main_root} is not indexed")
    b = base["project_name"]
    if (base.get("mode") or "full") != "full":
        return full(f"base '{b}' is not a full index")
    try:
        base_settings = AtlasSettings(project_root=main_root)
    except ValueError as exc:
        return transient(f"cannot read the settings of base '{b}': {exc}", b)

    own_key = extraction_key(settings)
    if base.get("extraction_key") != own_key:
        if extraction_key(base_settings) != own_key:
            return full(f"extraction settings differ from base '{b}'")
        pending = (
            f"base '{b}' has not finished an index"
            if base.get("extraction_key") is None
            else f"base '{b}' is not re-indexed under the current extraction contract yet"
        )
        holder = await _base_lease_holder(b, open_bus or queue_opener(settings))
        if holder is None:
            return transient(f"{pending}, and nothing is indexing it", b)
        return Eligibility("wait", f"{pending}; waiting while {holder} indexes it", base=b)

    own_model = settings.embeddings.model if settings.embeddings.enabled else None
    if own_model != base.get("embedding_model"):
        base_model = base.get("embedding_model") or "none"
        return full(f"embedding model {own_model or 'none'} differs from base '{b}' ({base_model})")
    if sorted(settings.search.test_patterns) != sorted(base_settings.search.test_patterns):
        return full(f"search.test_patterns differ from base '{b}'")

    base_subs: dict[str, str] = {}
    for sub_name, sub_path in (sub_paths or {}).items():
        sub = project_at(main_root / sub_path)
        if sub is None or (sub.get("mode") or "full") != "full":
            return full(f"base '{b}' has no full sub-project at {sub_path}")
        base_subs[sub_name] = sub["project_name"]
    return Eligibility("overlay", f"overlay on '{b}'", base=b, base_subs=base_subs, overlays_before=before)


async def _base_lease_holder(base: str, open_bus: OpenBus) -> str | None:
    """Who holds *base*'s indexer lease, or None. An embedded queue lives in its own checkout's
    ``.atlas/``, so another checkout's lease cannot be read from here: None."""
    async with open_bus(base) as bus:
        if isinstance(bus, SqliteEventBus):
            return None
        return await bus.read_indexer_lease()


async def check_worktree_budget(
    settings: AtlasSettings, graph: GraphBackend, *, open_bus: OpenBus | None = None, now: float | None = None
) -> None:
    """Make room for this worktree's first index under ``[worktrees] max_projects``, or refuse it.

    Only a *new* worktree project is gated: one that already exists is never refused,
    because refusing it would strand an index that is already paid for. Room comes from
    :func:`gc_worktree_projects` first; ``on_limit`` decides what happens after that.

    The budget counts full copies of the graph (ADR-0057): a new worktree that will index as an
    overlay (or wait for its base) is not gated, and a sibling recorded as an overlay does not
    count. A sibling with no recorded ``mode`` was indexed before modes existed, so it is full.

    Must run before anything writes the project. The daemon checks before it starts its
    watcher, not inside the catch-up, because a catch-up failure is logged and the live
    pipeline starts anyway -- and would build the refused project one file at a time.

    *open_bus* defaults to the queue *settings* configure.

    Raises :class:`WorktreeBudgetError` when ``on_limit = "error"`` and there is no room.
    """
    root = Path(settings.project_root).resolve()
    main_root = main_checkout(root)
    if main_root is None:
        return
    name = derive_project_name(root)
    if await graph.get_project_status(name):
        return
    budget = settings.worktrees
    open_bus = open_bus or queue_opener(settings)
    if (await overlay_eligibility(graph, settings, open_bus=open_bus)).mode != "full":
        return

    def siblings(records: list[dict[str, Any]]) -> list[_WorktreeCheckout]:
        overlays = {n["project_name"] for r in records if (n := r.get("n")) and n.get("mode") == "overlay"}
        return [
            c
            for c in _worktree_checkouts(records)
            if c.name != name
            and c.name not in overlays
            and c.main_root is not None
            and c.main_root.resolve() == main_root
        ]

    taken = siblings(await graph.get_project_status())
    if len(taken) < budget.max_projects:
        return
    await gc_worktree_projects(graph, open_bus, idle_days=budget.idle_days, now=now)
    records = await graph.get_project_status()
    taken = siblings(records)
    excess = len(taken) - budget.max_projects + 1
    if excess <= 0:
        return
    oldest_first = sorted(taken, key=lambda c: c.last_used or 0.0)
    if budget.on_limit == "evict":
        for checkout in oldest_first[:excess]:
            reason = f"least recently used, making room for '{name}'"
            await _remove_checkout(graph, open_bus, checkout, records, _checkout_judge(checkout.name, reason=reason))
        return
    listing = "\n".join(f"  atlas project rm {c.name}   # {c.root_path}" for c in oldest_first)
    raise WorktreeBudgetError(
        f"Not indexing '{name}': {main_root} already has {len(taken)} worktree project(s), and "
        f"[worktrees] max_projects is {budget.max_projects}. Each one is a full copy of the graph. "
        f"Remove some (least recently used first), then restart this session or run `atlas index`:\n{listing}\n"
        'Or raise max_projects, or set on_limit = "evict" to remove the oldest automatically.'
    )


# ---------------------------------------------------------------------------
# atlas project prune
# ---------------------------------------------------------------------------


def root_is_local(root_path: str, *, windows: bool | None = None) -> bool:
    """Whether *root_path* is written the way this machine writes its own paths.

    Projects from every machine sharing the database are in it. A WSL checkout's
    ``/home/...`` read on Windows, or a Windows ``D:/...`` read on Linux, does not exist
    *here* and says nothing about whether it exists *there*. On Windows only a
    drive-letter path is local (a UNC share is not); elsewhere only an absolute path that
    is not one.
    """
    windows = os.name == "nt" if windows is None else windows
    path = root_path.replace("\\", "/")
    has_drive = re.match(r"^[A-Za-z]:/", path) is not None
    return has_drive if windows else path.startswith("/") and not path.startswith("//")


def root_is_gone(root_path: str) -> bool:
    """The root no longer exists on this machine, in a directory that still does.

    The parent requirement is what tells a deleted checkout from an unmounted drive or
    share: there, the parent is missing too.
    """
    if not root_is_local(root_path):
        return False
    root = Path(root_path)
    return not root.exists() and root.parent.is_dir()


@dataclass(frozen=True)
class ProjectGroup:
    """The projects that live and die together: a queue owner and every project it indexes."""

    name: str
    root_path: str
    members: tuple[str, ...]
    last_used: float | None
    entities: int


def project_groups(records: list[dict[str, Any]]) -> list[ProjectGroup]:
    """Group the graph's projects by queue owner (:func:`queue_owner`): a monorepo is one group."""
    nodes = {n["project_name"]: n for r in records if (n := r.get("n")) and n.get("project_name")}
    roots = project_roots(records)
    by_owner: dict[str, list[dict[str, Any]]] = {}
    for name, node in nodes.items():
        by_owner.setdefault(queue_owner(name, roots), []).append(node)
    groups = []
    for owner, members in sorted(by_owner.items()):
        if owner in nodes:
            root = nodes[owner].get("root_path") or ""
        else:  # a monorepo root with no files of its own, so no Project node
            root = next((r for m in members if (r := _sub_project_owner_root(m["project_name"], m["root_path"]))), "")
        stamps = [s for m in members for s in (m.get("last_indexed_at"), m.get("last_used_at")) if s is not None]
        groups.append(
            ProjectGroup(
                name=owner,
                root_path=root,
                members=tuple(sorted(m["project_name"] for m in members)),
                last_used=max(stamps, default=None),
                entities=sum(int(m.get("entity_count") or 0) for m in members),
            )
        )
    return groups


@dataclass(frozen=True)
class PruneSelection:
    """What ``atlas project prune`` selects. Selectors add up; *older_than_s* only narrows them."""

    worktrees: bool = False
    gone: bool = False
    names: tuple[str, ...] = ()
    older_than_s: float | None = None
    idle_days: float = 7.0
    #: Groups never selected, by name or by root: the current checkout's and its main checkout's.
    protect_names: frozenset[str] = frozenset()
    protect_roots: frozenset[str] = frozenset()


def _same_path(a: str, b: str) -> bool:
    a, b = a.replace("\\", "/").rstrip("/"), b.replace("\\", "/").rstrip("/")
    return a.casefold() == b.casefold() if os.name == "nt" else a == b


async def _prune_reason(
    group: ProjectGroup, records: list[dict[str, Any]], selection: PruneSelection, now: float
) -> str:
    """Why *selection* selects *group*, or ``""``."""
    if group.name in selection.protect_names or any(_same_path(group.root_path, r) for r in selection.protect_roots):
        return ""
    if selection.older_than_s is not None and (
        group.last_used is None or now - group.last_used <= selection.older_than_s
    ):
        return ""
    reasons = []
    if selection.worktrees:
        roots = project_roots(records)
        mine = [c for c in _worktree_checkouts(records) if queue_owner(c.name, roots) == group.name]
        why = [await _checkout_removal_reason(c, selection.idle_days, now) for c in mine]
        if why and all(why):
            reasons.append(why[0])
    if selection.gone and group.root_path and root_is_gone(group.root_path):
        reasons.append(f"its root {group.root_path} no longer exists")
    if any(fnmatch.fnmatchcase(group.name, pattern) for pattern in selection.names):
        reasons.append("named")
    return "; ".join(reasons)


async def plan_prune(
    records: list[dict[str, Any]], selection: PruneSelection, *, now: float
) -> list[tuple[ProjectGroup, str]]:
    """The project groups *selection* selects, each with why."""
    planned = []
    for group in project_groups(records):
        reason = await _prune_reason(group, records, selection, now)
        if reason:
            planned.append((group, reason))
    return planned


def prune_judge(owner: str, selection: PruneSelection, *, now: float) -> _Judge:
    """Re-plan group *owner* from fresh records, for :func:`remove_project_group`."""

    async def judge(records: list[dict[str, Any]]) -> tuple[str, tuple[str, ...]]:
        group = next((g for g in project_groups(records) if g.name == owner), None)
        if group is None:
            return "", ()
        return await _prune_reason(group, records, selection, now), group.members

    return judge
