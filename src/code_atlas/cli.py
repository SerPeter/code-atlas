"""CLI entrypoint for Code Atlas."""

from __future__ import annotations

import asyncio
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from loguru import logger
from rich.console import Console

if TYPE_CHECKING:
    from collections.abc import Sequence

    from code_atlas.graph.protocol import GraphBackend, View
    from code_atlas.indexing.orchestrator import IndexResult
    from code_atlas.settings import AtlasSettings


app = typer.Typer(
    name="atlas",
    no_args_is_help=True,
)


# ---------------------------------------------------------------------------
# Output mode (global flags)
# ---------------------------------------------------------------------------


@dataclass
class OutputMode:
    quiet: bool = False
    json: bool = False
    verbose: int = 0  # 0=warning, 1=info, 2=debug, 3=trace
    no_color: bool = False


_output = OutputMode()

# Shared Rich console — used by both loguru sink and Progress bars so Rich can
# coordinate output (log lines render *above* any live progress bar).
_console = Console(stderr=True)


def _configure_logger() -> None:
    """Reconfigure loguru based on global output flags."""
    logger.remove()
    logger.configure(extra={"consumer": ""})

    if _output.json:
        # JSON mode: only errors on stderr, no formatting noise
        logger.add(sys.stderr, level="ERROR", colorize=False, format="{message}")
        return

    if _output.quiet:
        level = "ERROR"
    elif _output.verbose >= 3:
        level = "TRACE"
    elif _output.verbose >= 2:
        level = "DEBUG"
    elif _output.verbose >= 1:
        level = "INFO"
    else:
        level = "WARNING"

    if _output.verbose >= 2:
        fmt = (
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {extra[consumer]:<14} | {name}:{function}:{line} - {message}"
        )
    elif _output.verbose >= 1:
        fmt = "{time:HH:mm:ss.SSS} | {level:<8} | {message}"
    else:
        fmt = "{message}"

    # Route loguru through the shared Rich console so log lines render above
    # any active Progress bar instead of clobbering it.
    def _rich_sink(message: str) -> None:
        _console.print(message, end="", highlight=False, markup=False)

    logger.add(_rich_sink, level=level, colorize=not _output.no_color, format=fmt)


def _echo(msg: str) -> None:
    """Print a message to stderr (visible in default mode, suppressed by --json/--quiet)."""
    if not _output.json and not _output.quiet:
        typer.echo(msg, err=True)


def _is_interactive() -> bool:
    """Whether a human is actually present to answer a confirmation prompt.

    Its own function for two reasons. Click's CliRunner gives the command a stdin that
    is not a TTY while still feeding it input, so every confirmation test has to say
    otherwise. And `typer.confirm` on a real non-TTY aborts with "Aborted!", never the
    "--yes is required" message ADR-0042 decision 2 requires a non-interactive
    destructive run to print.
    """
    try:
        return sys.stdin.isatty()
    except AttributeError, ValueError:
        return False  # detached or closed stdin — nobody is there


def _warn_partial_index(result: IndexResult) -> None:
    """Say so when an index is partial, instead of reporting a clean run.

    Two distinct silences, both of which produced `Done - 4823 files, 0 entities`
    with exit 0 on a TypeScript repo (ATL-110):

    * files the scope wanted that no installed grammar could read -- a default install
      ships only the Python and Markdown grammars, and every other language sits behind
      an extra that is documented nowhere a user would look;
    * a scan that found files and produced nothing, which is either the above or a
      scope so narrow it matched no code. Either way it is not success.

    Written to stderr like the rest of the summary, so `--json` and `--quiet` still get
    a clean stream; the counts ride in the JSON payload instead.
    """
    # Local, matching this module's lazy-import style: the CLI keeps startup cheap by
    # importing the heavy packages only on the paths that need them.
    from code_atlas.parsing.languages import install_hint, missing_grammar_extras

    if result.skipped_no_grammar:
        total = sum(result.skipped_no_grammar.values())
        by_ext = ", ".join(
            f"{ext} x{count}" for ext, count in sorted(result.skipped_no_grammar.items(), key=lambda kv: -kv[1])
        )
        extras = missing_grammar_extras(result.skipped_no_grammar)
        _echo(f"  ! {total} file(s) skipped - no grammar installed: {by_ext}")
        if extras:
            _echo(f"    install with: pip install 'code-atlas-mcp[{install_hint(extras.values())}]'")

    if result.files_scanned > 0 and result.entities_total == 0:
        _echo("  ! Scanned files but produced no entities - the index is empty.")
        if not result.skipped_no_grammar:
            _echo("    Check the [scope] section of atlas.toml, or run 'atlas doctor'.")


def _json_output(payload: dict[str, Any]) -> None:
    """Write a JSON object to stdout."""
    import orjson

    print(orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS, default=str).decode())


@app.callback()
def main(
    quiet: bool = typer.Option(False, "--quiet", "-q", envvar="ATLAS_QUIET", help="Suppress info output (CI mode)."),
    json_flag: bool = typer.Option(False, "--json", envvar="ATLAS_JSON", help="Machine-readable JSON output."),
    verbose: int = typer.Option(
        0, "--verbose", "-v", count=True, help="Increase verbosity (-v info, -vv debug, -vvv trace)."
    ),
    no_color: bool = typer.Option(False, "--no-color", envvar="NO_COLOR", help="Disable colored output."),
) -> None:
    """Code Atlas — map your codebase, search it three ways, feed it to agents."""
    _output.quiet = quiet
    _output.json = json_flag
    _output.verbose = verbose
    _output.no_color = no_color
    if no_color:
        _console.no_color = True
    _configure_logger()


daemon_app = typer.Typer(name="daemon", help="Manage the Code Atlas indexing daemon.")
app.add_typer(daemon_app)

project_app = typer.Typer(name="project", help="Manage indexed projects.")
app.add_typer(project_app)

hooks_app = typer.Typer(name="hooks", help="Install Claude Code hooks that route code lookups to the graph.")
app.add_typer(hooks_app)


# ---------------------------------------------------------------------------
# Git root resolution
# ---------------------------------------------------------------------------


def _resolve_project_root(path: str, *, no_git_check: bool = False) -> tuple[Path, str | None]:
    """Resolve project root from a user-supplied path.

    Walks up to find the git root. If the target is a subdirectory of the repo,
    returns the git root as project root and the relative path as a scope prefix.

    Returns ``(project_root, scope_prefix)`` — *scope_prefix* is ``None`` when
    *path* IS the git root.
    """
    from code_atlas.settings import find_git_root

    target = Path(path).resolve()
    if no_git_check:
        return target, None

    git_root = find_git_root(target)
    if git_root is None:
        logger.error("No git repository found at or above {}", target)
        logger.error("Use --no-git-check to index a non-git directory")
        raise typer.Exit(code=1)

    if git_root == target:
        return git_root, None

    scope_prefix = target.relative_to(git_root).as_posix()
    logger.info("Git root: {} — auto-scoping to {}/", git_root, scope_prefix)
    return git_root, scope_prefix


def _warn_shadowed_config(project_root: Path) -> None:
    """Say so when a config file between cwd and the project root is being ignored.

    ATL-156 moved discovery to the project root, which is what makes one repository mean
    one configuration wherever you run from. The cost is that a config file in a
    sub-directory stops being read *and* stops being findable — discovery walks up from
    the root, so it never sees one below. Silence there is the same defect in a new
    place: someone edits a file and nothing happens.

    Walks cwd upward to the root rather than scanning the tree, so it costs a handful of
    stats and only reports a file the caller plausibly believed was in effect.
    """
    from code_atlas.settings import _LOCAL_CONFIG_NAME

    try:
        cwd = Path.cwd().resolve()
        root = project_root.resolve()
        if cwd == root or root not in cwd.parents:
            return
        current = cwd
        while current != root:
            for name in ("atlas.toml", _LOCAL_CONFIG_NAME):
                if (current / name).is_file():
                    logger.warning(
                        "Ignoring {} — config is read from the project root ({}), so one repository "
                        "means one configuration wherever you run from. Move these settings up, or use "
                        "ATLAS_* variables for machine-specific ones.",
                        current / name,
                        root,
                    )
            current = current.parent
    except OSError:
        return  # a diagnostic must never be the thing that fails the command


def _load_settings(**overrides: object) -> AtlasSettings:
    """Load ``AtlasSettings``, converting the git-root RuntimeError into a user-friendly exit."""
    from code_atlas.settings import AtlasSettings

    try:
        settings = AtlasSettings(**overrides)  # ty: ignore[invalid-argument-type]
    except RuntimeError as exc:
        logger.error("{}", exc)
        raise typer.Exit(code=1) from None
    _warn_shadowed_config(settings.project_root)
    return settings


@app.command()
def index(
    path: str = typer.Argument(".", help="Path to the project root to index."),
    scope: list[str] | None = typer.Option(None, help="Scope indexing to specific paths (repeatable)."),
    project: list[str] | None = typer.Option(
        None, "--project", "-p", help="Index specific sub-projects (repeatable, globs)."
    ),
    full_reindex: bool = typer.Option(
        False,
        "--full",
        help="Re-check every file: enumerate all of them and re-parse each one even if "
        "its bytes are unchanged. DESTROYS NOTHING — content and embedding hashes still "
        "decide what is rewritten and what is billed. Use this after a parser or config "
        "change.",
    ),
    reset: bool = typer.Option(
        False,
        "--reset",
        help="DESTRUCTIVE. Delete the project's graph data (nodes, relationships and "
        "embeddings) and rebuild it from scratch. On a monorepo this deletes every "
        "sub-project the run visits. Every vector removed has to be re-embedded, and "
        "therefore re-billed. Requires confirmation, or --yes.",
    ),
    reset_embeddings: bool = typer.Option(
        False,
        "--reset-embeddings",
        help="DESTRUCTIVE. Drop this project's vectors, embed hashes and EmbedChunk "
        "nodes, keeping the graph, so the next pass re-embeds without re-parsing. For a "
        "model or dimension switch; a dimension change clears every project in the "
        "database, because the vector indices are shared. Requires confirmation, or --yes.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip the confirmation prompt for a destructive run. Required for --reset "
        "or --reset-embeddings without a TTY. Implies nothing on its own.",
    ),
    no_embed: bool = typer.Option(False, "--no-embed", help="Disable embeddings (lightweight mode)."),
    no_git_check: bool = typer.Option(False, "--no-git-check", help="Allow indexing outside a git repository."),
    with_git_signals: bool = typer.Option(
        False, "--with-git-signals", help="Mine git history for hotspot/co-change signals after indexing."
    ),
    co_change_threshold: int = typer.Option(
        3,
        "--co-change-threshold",
        help="Minimum shared commits for a CO_CHANGES_WITH edge (used with --with-git-signals).",
    ),
    git_signals_max_commits: int = typer.Option(
        -1,
        "--git-signals-max-commits",
        min=-1,
        help="How many commits back to mine (used with --with-git-signals). 0 mines all of history; "
        "-1 uses [index] git_signals_max_commits, default 25.",
    ),
    watch: bool = typer.Option(
        False,
        "--watch",
        help="Stay running after the index and keep watching the files, holding the indexer "
        "lease. Lets a checkout have one persistent indexer that is not an MCP server; every "
        "'atlas mcp' there then stands by and only queries.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Take the indexer lease even if another process holds it, instead of waiting. "
        "For a lease left behind by a process that is gone; if that process is in fact alive, "
        "two indexers will write the same nodes.",
    ),
    force_drop_embeddings: bool = typer.Option(
        False,
        "--force-drop-embeddings",
        help="Allow a schema migration to drop the vector indices even though embeddings are "
        "disabled here and the graph holds vectors. Semantic search stays down until a run "
        "with embeddings enabled rebuilds the indices.",
    ),
) -> None:
    """Index a codebase into the graph."""
    # Mutually exclusive rather than a precedence rule: the three flags set three
    # different axes, and guessing which one a user meant is how "re-check everything"
    # became "destroy everything" in the first place (ADR-0042).
    chosen = [
        n for n, on in (("--full", full_reindex), ("--reset", reset), ("--reset-embeddings", reset_embeddings)) if on
    ]
    if len(chosen) > 1:
        raise typer.BadParameter(f"{' and '.join(chosen)} cannot be combined — they mean different things.")

    asyncio.run(
        _run_index(
            path,
            scope,
            full_reindex,
            reset=reset,
            reset_embeddings=reset_embeddings,
            skip_confirm=yes,
            projects=project,
            no_embed=no_embed,
            no_git_check=no_git_check,
            with_git_signals=with_git_signals,
            co_change_threshold=co_change_threshold,
            git_signals_max_commits=git_signals_max_commits,
            watch=watch,
            force=force,
            force_drop_embeddings=force_drop_embeddings,
        )
    )


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query (natural language, keyword, or identifier)."),
    type_: str = typer.Option("hybrid", "--type", "-t", help="Search type: hybrid, graph, vector, bm25."),
    scope: str | None = typer.Option(None, help="Scope search to a project name."),
    checkout: list[str] | None = typer.Option(
        None,
        "--checkout",
        help="Checkout(s) to answer for: a project name, branch or 'main', repeatable or comma-separated; "
        "'all' for every checkout. Copies are not merged: every entity of a file a worktree changed appears "
        "once per version, and a full worktree's whole copy appears beside main's, so lists and counts include each. "
        "Default: the checkout you are in.",
    ),
    limit: int = typer.Option(10, "--limit", "-n", help="Max results to return."),
    include_tests: bool = typer.Option(False, "--include-tests", help="Include test entities in results."),
    include_stubs: bool = typer.Option(False, "--include-stubs", help="Include .pyi type stubs in results."),
    include_generated: bool = typer.Option(False, "--include-generated", help="Include generated code in results."),
) -> None:
    """Search the code graph."""
    asyncio.run(
        _run_search(
            query,
            type_,
            scope,
            limit,
            checkout=checkout,
            exclude_tests=False if include_tests else None,
            exclude_stubs=False if include_stubs else None,
            exclude_generated=False if include_generated else None,
        )
    )


@app.command()
def deps(
    package: str = typer.Argument("", help="Package name; omit to list every package."),
    shared: bool = typer.Option(False, "--shared", help="Only packages used by 2+ projects."),
    no_stdlib: bool = typer.Option(False, "--no-stdlib", help="Hide names that ship with Python."),
    limit: int = typer.Option(50, min=1, max=1000, help="Max packages to show."),
) -> None:
    """Show which indexed projects depend on an external package."""
    asyncio.run(_run_deps(package, shared, limit, no_stdlib))


@app.command()
def status() -> None:
    """Show index status and health."""
    asyncio.run(_run_status())


@app.command()
def health() -> None:
    """Quick infrastructure health check (exit 0 = ok, 1 = any failed)."""
    asyncio.run(_run_health())


@app.command()
def doctor() -> None:
    """Detailed diagnostic report with fix suggestions."""
    asyncio.run(_run_doctor())


@app.command()
def watch(
    path: str = typer.Argument(".", help="Path to the project root to watch."),
    debounce: float | None = typer.Option(None, "--debounce", help="Debounce timer in seconds (default: 5)."),
    max_wait: float | None = typer.Option(None, "--max-wait", help="Max-wait ceiling in seconds (default: 30)."),
    no_git_check: bool = typer.Option(False, "--no-git-check", help="Allow watching outside a git repository."),
) -> None:
    """Watch a project for file changes and auto-index."""
    try:
        asyncio.run(_run_watch(path, debounce=debounce, max_wait=max_wait, no_git_check=no_git_check))
    except KeyboardInterrupt:
        logger.info("Interrupted — shutting down")


@app.command("mine-git-history")
def mine_git_history(
    path: str = typer.Argument(".", help="Path to the project root to mine git history for."),
    co_change_threshold: int = typer.Option(
        3, "--co-change-threshold", help="Minimum shared commits for a CO_CHANGES_WITH edge."
    ),
    max_commits: int = typer.Option(
        -1,
        "--max-commits",
        min=-1,
        help="How many commits back to mine. 0 mines all of history; -1 uses "
        "[index] git_signals_max_commits, default 25.",
    ),
    no_git_check: bool = typer.Option(False, "--no-git-check", help="Allow running outside a git repository."),
) -> None:
    """Mine git history for hotspot/bus-factor/co-change signals (see find_hotspots).

    One-shot batch job — not part of the continuous indexing pipeline. Re-run
    periodically (e.g. from CI) to refresh the mined signals; results are
    written onto existing Module/DocFile nodes, so index the project first.

    Mines the last 25 commits by default rather than all of history: each commit
    costs one `git diff` subprocess, so an unbounded walk grows with the repo
    forever. The counts therefore describe that window. `--max-commits 0`
    restores the full walk.
    """
    asyncio.run(_run_mine_git_history(path, co_change_threshold, max_commits, no_git_check=no_git_check))


@app.command()
def dream() -> None:
    """Deterministic dream-mode report: inbox, orphans, dangling links, duplicates, similarity.

    Scans this project's vault plus any configured extra vaults, refreshes
    HOME.md inside the vault, and prints the report (--json for machine-readable output).
    The disposition step (KEEP/MERGE/PROMOTE/DROP) is agent-side — see the
    dream-mode command.
    """
    asyncio.run(_run_dream())


@app.command()
def bench(
    path: str = typer.Argument(".", help="Repository to index. Defaults to the current project."),
    backend: str = typer.Option(
        "sqlite", "--backend", help="sqlite (a throwaway database) or memgraph (the configured one)."
    ),
    label: str = typer.Option("", "--label", help="Name this run in the report and in a stored baseline."),
    repo: str = typer.Option("", "--repo", help="Git URL to clone, pin and cache instead of a local path."),
    ref: str = typer.Option("", "--ref", help="Commit, tag or branch to pin --repo to. Defaults to HEAD."),
    require: list[str] | None = typer.Option(
        None,
        "--require",
        help="Node label the corpus must produce, or the run fails (repeatable). Default: DocSection.",
    ),
    record_baseline: bool = typer.Option(
        False,
        "--record-baseline",
        help="Overwrite the stored baseline with this run. Never automatic — a suite that "
        "rewrites its own baseline cannot detect slow drift.",
    ),
    baseline_dir: str = typer.Option(
        "tests/bench/baselines", "--baseline-dir", help="Where baselines are read and written."
    ),
    embed_transport: bool = typer.Option(
        False,
        "--embed-transport",
        help="Route embeddings over a local loopback endpoint with latency, jitter and a batch cap, "
        "to measure pacing and retry. Still offline and still free.",
    ),
) -> None:
    """Index a corpus and report where the time went, stage by stage.

    Separates three things a single wall-clock number blends: work, contention, and
    deliberate pacing. Production pacing constants are read and reported, never lowered
    — a benchmark that speeds them up is measuring a system nobody runs.

    Defaults to a throwaway SQLite database so a benchmark can never write into the
    index you actually use. ``--backend memgraph`` opts in to the configured one, under
    a ``bench-`` prefixed project name.
    """
    asyncio.run(
        _run_bench(
            path=path,
            backend=backend,
            label=label,
            repo=repo,
            ref=ref,
            require=require,
            embed_transport=embed_transport,
            record_baseline=record_baseline,
            baseline_dir=baseline_dir,
        )
    )


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address. Non-loopback exposes the whole graph."),
    port: int = typer.Option(
        8420, "--port", "-p", help="Preferred bind port. Moves to the next free one if it is taken."
    ),
    project: str = typer.Option("", "--project", help="Project to view. Empty = detect from the working directory."),
    reload: bool = typer.Option(False, "--reload", help="Enable debug mode and template auto-reload."),
    export: Path = typer.Option(
        None, "--export", help="Write a self-contained HTML snapshot to this path instead of serving."
    ),
) -> None:
    """Start the local web interface for exploring the graph."""
    if export is not None:
        asyncio.run(_run_export(path=export, project=project))
        return
    asyncio.run(_run_ui(host=host, port=port, project=project, debug=reload))


def _unreachable_backend(_label: str) -> typer.Exit:
    """What a CLI command does when the graph cannot be reached.

    `connected()` has already logged which backend and why; all that is left is the exit
    code. It lives here rather than in backends/ because nothing in that package should
    import typer.
    """
    return typer.Exit(code=1)


async def _run_export(*, path: Path, project: str) -> None:
    """Write a static snapshot instead of serving one.

    A second renderer over the same view services and template partials, not a second
    implementation — see `code_atlas.server.web.export`.
    """
    try:
        import jinja2  # noqa: F401  # presence check; the exporter imports what it needs
    except ImportError:
        logger.error("The HTML export needs the 'ui' extra. Install it with: pip install 'code-atlas-mcp[ui]'")
        raise typer.Exit(code=1) from None

    from code_atlas.backends import use_backends
    from code_atlas.settings import derive_project_name

    settings = _load_settings()
    project_name = project or derive_project_name(settings.project_root)
    async with use_backends(settings, with_bus=False) as backends:
        graph = backends.graph
        from code_atlas.server.web.export import ProjectNotIndexedError, export_project

        try:
            result = await export_project(graph, project_name, path)
        except ProjectNotIndexedError:
            # Same distinction the CLI draws everywhere else (ATL-110): "not indexed" is
            # not "empty", and writing a file of zeroes would erase the difference.
            logger.error("Project '{}' has no index. Run 'atlas index' first.", project_name)
            raise typer.Exit(code=1) from None

        _echo(f"Wrote {result.path} — {result.size_mb:.1f} MB, {result.node_count} modules.")
        if not result.map_available:
            _echo("  The map is not in this export: community detection needs the Memgraph backend.")
        _echo("  Self-contained: open it directly, no server and no network.")


async def _run_ui(*, host: str, port: int, project: str, debug: bool) -> None:
    """Serve the web UI against the configured backend.

    The `ui` extra is optional, so its absence is reported the way a missing grammar is
    (ATL-110): name the thing and the command that installs it, never fail obscurely on
    an ImportError traceback.
    """
    try:
        import uvicorn
    except ImportError:
        logger.error("The web UI needs the 'ui' extra. Install it with: pip install 'code-atlas-mcp[ui]'")
        raise typer.Exit(code=1) from None

    from code_atlas.backends import use_backends
    from code_atlas.server.web.instances import claim_port, live_instances, registered
    from code_atlas.settings import derive_project_name
    from code_atlas.telemetry import init_telemetry, shutdown_telemetry

    settings = _load_settings()
    project_name = project or derive_project_name(settings.project_root)
    # The UI was the one entry point that never initialised telemetry, so it produced
    # no signals at all even with everything else exporting.
    async with AsyncExitStack() as stack:
        init_telemetry(
            settings.observability,
            role="web",
            project=project_name,
            root=str(settings.project_root),
            indexing=False,
        )
        # Registered here rather than called at the end, where it almost never ran: the
        # normal way to stop a UI server is Ctrl-C, which unwinds out of serve() and
        # skipped it every time. The failed-port-claim exit skipped it too.
        stack.callback(shutdown_telemetry)
        backends = await stack.enter_async_context(use_backends(settings, with_bus=False))
        graph = backends.graph
        from code_atlas.server.web.app import create_app

        app_instance = create_app(graph, project_name, debug=debug)

        if host not in ("127.0.0.1", "localhost", "::1"):
            # The UI is unauthenticated and reaches the entire graph. Binding it
            # outward is a deliberate act and is worth saying out loud once.
            logger.warning("Binding {} — the UI has no authentication and exposes the whole graph.", host)

        # Several UIs at once is the normal case, not an error: one per worktree, and
        # sometimes two sessions in the same one. They all defaulted to 8420, so the
        # second invocation died on "address already in use". Bind here rather than
        # letting uvicorn do it, and hand the socket over: a check-then-bind would leave
        # two simultaneous invocations able to pick the same port and both think they won.
        peers = live_instances()
        try:
            sock, port = claim_port(host, port)
        except OSError as exc:
            logger.error("{}", exc)
            raise typer.Exit(code=1) from exc

        _echo(f"code-atlas UI for '{project_name}' — http://{host}:{port}")
        for peer in peers:
            if peer.port != port:
                _echo(f"  also serving: {peer.url} — {peer.project}")

        config = uvicorn.Config(app_instance, host=host, port=port, log_level="warning")
        with registered(host, port, project_name, str(settings.project_root)):
            await uvicorn.Server(config).serve(sockets=[sock])


@app.command()
def mcp(
    transport: str = typer.Option(None, "--transport", "-t", help="Transport: stdio, streamable-http."),
    host: str = typer.Option(None, "--host", help="Bind address for HTTP transports (ignored for stdio)."),
    port: int = typer.Option(None, "--port", "-p", help="Bind port for HTTP transports (ignored for stdio)."),
    strict: bool = typer.Option(None, "--strict", help="Refuse to start if embedding model mismatch."),
    index_: bool = typer.Option(
        None,
        "--index/--no-index",
        help="Whether this server also watches and indexes the checkout. Overrides "
        "mcp.auto_index; omit to use it. Not needed for extra sessions on one checkout: "
        "only the holder of its indexer lease indexes, and the rest stand by. --no-index "
        "is for a server that must never index (no watcher, no pipeline, no catch-up).",
    ),
) -> None:
    """Start the MCP server for AI agent connections."""
    from code_atlas.server.mcp import create_mcp_server
    from code_atlas.settings import derive_project_name
    from code_atlas.telemetry import init_telemetry, shutdown_telemetry

    settings = _load_settings()
    # CLI args override settings (None = use settings default)
    mcp_cfg = settings.mcp
    transport = transport or mcp_cfg.transport
    host = host or mcp_cfg.host
    port = port or mcp_cfg.port
    strict = strict if strict is not None else mcp_cfg.strict
    # Same precedence as --strict directly above: a flag on the command line is an
    # explicit act and wins over atlas.toml and the environment, in both directions.
    # Omitting it defers to the configured value.
    auto_index = index_ if index_ is not None else mcp_cfg.auto_index

    init_telemetry(
        settings.observability,
        role="mcp",
        project=derive_project_name(settings.project_root),
        root=str(settings.project_root),
        indexing=auto_index,
    )
    try:
        server = create_mcp_server(settings, strict=strict, auto_index=auto_index, shared=transport != "stdio")
        logger.info(
            "Starting MCP server (transport={}, host={}, port={}, indexing={})",
            transport,
            host,
            port,
            "on" if auto_index else "off",
        )
        if transport == "stdio":
            server.run(transport="stdio")
        else:
            # typer gives str, MCPServer expects Literal
            server.run(transport=transport, host=host, port=port)  # ty: ignore[no-matching-overload]
    finally:
        shutdown_telemetry()


# ---------------------------------------------------------------------------
# Index / Status async helpers
# ---------------------------------------------------------------------------


async def _confirm_destructive(
    graph: GraphBackend,
    project_names: Sequence[str],
    *,
    action: str,
    reaches_children: bool,
    skip_confirm: bool,
) -> None:
    """State what a destructive operation will remove, then require an explicit yes.

    ADR-0042 decision 2. The counts are their own read-only pass taken before anything
    is removed — `DETACH DELETE n RETURN count(n)` returns 0, so a count the deletion
    takes for itself cannot exist — and a run that cannot describe its own blast radius
    aborts rather than proceeding on an estimate. The failure this guards is
    unrecoverable and metered.

    *reaches_children* says whether each name also carries its ``{name}/`` children.
    ``clear_embeddings`` matches name-or-prefix in a single call, while
    ``delete_project_data`` is exact-match and a monorepo reaches its sub-projects only
    by being called once per sub-project the run visits. Printing the prefix set for
    both would name projects a single-project ``--reset`` never touches, which is as
    wrong as naming too few.

    Read without the indexer lease, which is taken further down. Deliberate: these
    counts are a statement of magnitude for a human to judge, not a transaction, and
    holding the lease across human latency blocks every other indexer on the database.
    """
    rows: dict[str, dict[str, Any]] = {}
    try:
        for name in project_names:
            for row in await graph.count_project_data(name):
                if reaches_children or row["name"] == name:
                    rows[row["name"]] = row
    except Exception as exc:
        logger.error("Cannot count what would be removed — refusing to proceed. {}", exc)
        raise typer.Exit(code=1) from exc

    _echo(f"{action}.")
    # Per row, never summed: `relationships` counts every edge with at least one
    # endpoint in that project — which is what DETACH DELETE removes — so an edge
    # between two listed projects is in both rows.
    for name in sorted(rows):
        row = rows[name]
        _echo(
            f"  {name}: {row['nodes']:,} nodes | {row['relationships']:,} relationships"
            f" | {row['embedded_nodes']:,} embedded nodes | {row['embed_chunks']:,} embed chunks"
        )
    vectors = sum(row["embedded_nodes"] + row["embed_chunks"] for row in rows.values())
    _echo(f"  Recovery cost: {vectors:,} vector(s) to re-embed, and therefore to re-bill.")

    if skip_confirm:
        return
    # No prompt that default-accepts and no timeout that proceeds: without a human
    # there is nobody to say yes, so the run refuses instead of assuming one.
    if _output.json or not _is_interactive():
        logger.error("{} — refusing without confirmation; pass --yes.", action)
        raise typer.Exit(code=1)
    if not typer.confirm(f"{action}?"):
        _echo("Aborted.")
        raise typer.Exit(code=1)


async def _run_index(  # noqa: PLR0912, PLR0915
    path: str,
    scope: list[str] | None,
    full_reindex: bool,
    *,
    projects: list[str] | None = None,
    no_embed: bool = False,
    no_git_check: bool = False,
    with_git_signals: bool = False,
    co_change_threshold: int = 3,
    git_signals_max_commits: int = -1,
    watch: bool = False,
    force: bool = False,
    force_drop_embeddings: bool = False,
    reset: bool = False,
    reset_embeddings: bool = False,
    skip_confirm: bool = False,
) -> None:
    """Async implementation of the ``atlas index`` command."""
    from code_atlas.backends import create_graph_client, graph_backend_label, queue_backend_label, use_queue
    from code_atlas.graph.client import EmbeddingsPresentError
    from code_atlas.indexing.orchestrator import (
        EmbeddingDimensionMismatchError,
        WorktreeBudgetError,
        assert_embedding_dimension_matches,
        check_worktree_budget,
        detect_sub_projects,
        select_sub_projects,
    )
    from code_atlas.settings import AtlasSettings, derive_project_name
    from code_atlas.telemetry import init_telemetry, shutdown_telemetry

    project_root, auto_scope = _resolve_project_root(path, no_git_check=no_git_check)
    if auto_scope:
        scope = [auto_scope, *(scope or [])]
    settings = AtlasSettings(project_root=project_root)
    if no_embed:
        settings.embeddings.enabled = False
    init_telemetry(
        settings.observability,
        role="watch" if watch else "index",
        project=derive_project_name(settings.project_root),
        root=str(settings.project_root),
        indexing=True,
    )

    project_name = derive_project_name(settings.project_root)

    # Connect to the event queue backend (Valkey or the SQLite fallback)
    # One stack, in acquisition order, because the order is load-bearing: the bus opens
    # first, the embedding dimension is probed, and only then is the graph built --
    # GraphClient reads settings.embeddings.dimension at construction to size its vector
    # indices, so building it earlier would size them from an unresolved value. That is
    # why this is an explicit stack and not use_backends(), which opens both at once.
    # Unwinding is reverse order -- lease, graph, bus -- and the lease release is a
    # compare-and-delete over the bus, so it has to go first.
    async with AsyncExitStack() as stack:
        # Registered first so it runs last. This used to sit after a `raise typer.Exit`
        # and never ran on any path.
        stack.callback(shutdown_telemetry)
        # The bus and the limiter over one connection: the dimension probe below is paced
        # by the same limiter the index then uses.
        queue_bus, limiter = await stack.enter_async_context(use_queue(settings))
        assert queue_bus is not None  # with_bus defaults to True
        bus = queue_bus
        try:
            await bus.ping()
        except Exception as exc:
            logger.error("Cannot reach {} — {}", queue_backend_label(bus, settings), exc)
            raise typer.Exit(code=1) from exc
        logger.info("Connected to {}", queue_backend_label(bus, settings))

        # Resolve embedding dimension before graph construction (vector indices need it)
        if settings.embeddings.enabled and settings.embeddings.dimension is None:
            from code_atlas.search.embeddings import EmbedClient as _EmbedClient

            _probe = _EmbedClient(settings.embeddings, limiter=limiter)
            try:
                resolved_dim = await _probe.detect_dimension()
            except Exception:
                logger.warning("Embedding service unreachable — running in lightweight mode. Vector search disabled.")
                settings.embeddings.enabled = False
                resolved_dim = None
            if resolved_dim is not None:
                settings.embeddings.dimension = resolved_dim
                logger.debug("Auto-detected embedding dimension: {}", resolved_dim)

        if not settings.embeddings.enabled:
            logger.info("Lightweight mode: embeddings disabled, using graph + BM25 only")

        # Connect to the graph backend (Memgraph or the SQLite fallback)
        graph = await create_graph_client(settings)
        await stack.enter_async_context(graph)
        try:
            await graph.ping()
        except Exception as exc:
            logger.error("Cannot reach {} — {}", graph_backend_label(graph, settings), exc)
            raise typer.Exit(code=1) from exc
        logger.info("Connected to {}", graph_backend_label(graph, settings))

        # Monorepo detection is resolved here, above ensure_schema, because the
        # destructive preflight below has to name the sub-projects a --reset will
        # actually visit. Pure — filesystem only, no graph, no lease.
        sub_projects = detect_sub_projects(project_root, settings.monorepo)
        is_monorepo = bool(sub_projects) or bool(projects)

        # A --scope path (explicit or auto-derived from a subdirectory target) must
        # not be silently discarded when monorepo mode kicks in — translate it into
        # the sub-project(s) it touches. If it touches none, it's entirely within
        # root-only territory, so fall back to a plain scoped single-project index
        # instead of indexing the whole monorepo.
        if is_monorepo and scope:
            normalized_scope = [s.replace("\\", "/").rstrip("/") for s in scope]
            matched = {
                sp.name
                for sp in sub_projects
                for s in normalized_scope
                if s == sp.path or s.startswith(sp.path + "/") or sp.path.startswith(s + "/")
            }
            if matched:
                projects = sorted(set(projects or []) | matched)
            else:
                is_monorepo = False

        # ATL-150 — the guard has to run before ensure_schema, not after. See
        # `assert_embedding_dimension_matches` for why, and note that changing the
        # dimension is exactly what --reset-embeddings is for, so it opts out.
        stored_dim: int | None = None
        if settings.embeddings.enabled and settings.embeddings.dimension is not None:
            stored_config = await graph.get_embedding_config()
            if stored_config is not None:
                stored_dim = stored_config[1]
        dimension_mismatch = stored_dim is not None and stored_dim != settings.embeddings.dimension
        if not (reset or reset_embeddings):
            try:
                await assert_embedding_dimension_matches(graph, settings)
            except EmbeddingDimensionMismatchError as exc:
                logger.error(str(exc))
                raise typer.Exit(code=1) from exc

        if reset or reset_embeddings:
            # A model change makes `_check_model_lock` clear embeddings name-or-prefix for
            # the whole tree, on top of whatever the flag itself removes. So --reset's
            # radius is wider than its own per-project deletes whenever the model moved,
            # and a preflight naming only the visited projects would understate it —
            # the one failure ADR-0042 decision 2 exists to prevent.
            model_mismatch = False
            if settings.embeddings.enabled:
                recorded = await graph.get_project_embedding_model(project_name)
                model_mismatch = recorded is not None and recorded != settings.embeddings.model
            if reset:
                # The monorepo path deletes once per sub-project it visits, so ask
                # `select_sub_projects` the same question the run will ask rather than
                # deriving the list from a prefix match over the graph.
                if is_monorepo:
                    names = [
                        f"{project_name}/{sp.name}" for sp in select_sub_projects(sub_projects, settings, projects)
                    ]
                    names.append(project_name)  # the root project's own files
                else:
                    names = [project_name]
                reaches_children = model_mismatch
                action = f"Delete all graph data for '{project_name}'"
                if model_mismatch:
                    action += ", and every sub-project's vectors for the model change"
            else:
                names = [project_name]
                reaches_children = True  # clear_embeddings matches name-or-prefix
                action = f"Clear all embeddings for '{project_name}'"
            if dimension_mismatch:
                # A dimension is global because the vector indices are, so this reaches
                # every project in the database. Said up front rather than logged after
                # the fact, which is how ATL-135 destroyed other projects' vectors.
                names = sorted(set(names) | set(await graph.count_embeddings_by_project()))
                action += (
                    f", and every project's vectors for the {stored_dim} → "
                    f"{settings.embeddings.dimension} dimension change"
                )
            await _confirm_destructive(
                graph, names, action=action, reaches_children=reaches_children, skip_confirm=skip_confirm
            )

            # ADR-0042 decision 3: check the lock, then clear, then ensure_schema. For an
            # opted-in dimension change the clear has to happen here — ensure_schema
            # would otherwise create indices at the new dimension over vectors still in
            # the old space, and a CREATE that fails on a dimension error registers the
            # index name anyway and poisons the label. `_check_model_lock` then finds
            # nothing left to clear and rebuilds the indices at the new dimension.
            if dimension_mismatch:
                cleared = await graph.clear_embeddings(None)
                logger.info(
                    "Dimension {} → {}: cleared {:,} vector(s) database-wide before rebuilding the shared indices.",
                    stored_dim,
                    settings.embeddings.dimension,
                    cleared,
                )

        try:
            await graph.ensure_schema(force_drop_embeddings=force_drop_embeddings)
        except EmbeddingsPresentError as exc:
            logger.error(str(exc))
            raise typer.Exit(code=1) from exc

        # Wait rather than index alongside another process. Two indexers writing the same
        # nodes is how one run got split across two code versions, and how Memgraph's MVCC
        # conflicts turned into dropped files. Waiting is visible (a log line names the
        # holder) and interruptible; refusing outright made a concurrent daemon catch-up
        # into an exit code 1 for a human who only had to wait. A session that indexes
        # this checkout holds the lease for its whole life, so it is asked to yield.
        from code_atlas.events import IndexerBusyError, hold_indexer_lease

        try:
            owner = await stack.enter_async_context(
                hold_indexer_lease(bus, wait_s=settings.index.lease_wait_s, force=force, request_yield=True)
            )
        except IndexerBusyError as exc:
            logger.error("{}", exc)
            raise typer.Exit(code=1) from exc
        logger.debug("Holding indexer lease ({})", owner)

        try:
            await check_worktree_budget(settings, graph)
        except WorktreeBudgetError as exc:
            logger.error("{}", exc)
            raise typer.Exit(code=1) from exc

        # An undrained pipeline means the graph does not reflect the working tree. Printing
        # "Done" and exiting 0 for that made two incomplete indexes read as successes, to a
        # human and to any CI step gating on the exit code.
        incomplete = False

        if is_monorepo:
            results = await _index_monorepo_with_progress(
                settings,
                graph,
                bus,
                limiter=limiter,
                projects=projects,
                full_reindex=full_reindex,
                reset=reset,
                reset_embeddings=reset_embeddings,
            )
            total_files = sum(r.files_scanned for r in results)
            total_entities = sum(r.entities_total for r in results)
            total_duration = max((r.duration_s for r in results), default=0.0)

            incomplete = any(not r.drained for r in results)

            git_signals_stats = (
                await _mine_and_write_git_signals(
                    project_root,
                    project_name,
                    graph,
                    co_change_threshold,
                    _git_signals_window(git_signals_max_commits, settings),
                )
                if with_git_signals
                else None
            )

            if _output.json:
                payload = {
                    "projects": [asdict(r) for r in results],
                    "total_files": total_files,
                    "total_entities": total_entities,
                    "total_duration_s": round(total_duration, 1),
                }
                if git_signals_stats is not None:
                    payload["git_signals"] = git_signals_stats
                _json_output(payload)
            else:
                _echo(
                    f"Done — {len(results)} projects, {total_files} files,"
                    f" {total_entities} entities in {total_duration:.1f}s"
                )
                if any(not r.drained for r in results):
                    _echo("WARNING: pipeline did not drain — index incomplete; re-run 'atlas index' to retry")
                if git_signals_stats is not None:
                    _echo(_git_signals_summary_line(git_signals_stats, co_change_threshold))
        else:
            result = await _index_single_with_spinner(
                settings,
                graph,
                bus,
                limiter=limiter,
                scope=scope,
                full_reindex=full_reindex,
                reset=reset,
                reset_embeddings=reset_embeddings,
            )
            incomplete = not result.drained

            git_signals_stats = (
                await _mine_and_write_git_signals(
                    project_root,
                    project_name,
                    graph,
                    co_change_threshold,
                    _git_signals_window(git_signals_max_commits, settings),
                )
                if with_git_signals
                else None
            )

            if _output.json:
                payload = asdict(result)
                if git_signals_stats is not None:
                    payload["git_signals"] = git_signals_stats
                _json_output(payload)
            else:
                _echo(
                    f"Done ({result.mode}) — {result.files_scanned} files,"
                    f" {result.entities_total} entities in {result.duration_s:.1f}s"
                )
                _warn_partial_index(result)
                if result.delta_stats is not None:
                    ds = result.delta_stats
                    _echo(
                        f"Delta: files +{ds.files_added} ~{ds.files_modified} -{ds.files_deleted}"
                        f" | entities +{ds.entities_added} ~{ds.entities_modified} -{ds.entities_deleted}"
                        f" ={ds.entities_unchanged} unchanged"
                    )
                if not result.drained:
                    _echo("WARNING: pipeline did not drain — index incomplete; re-run 'atlas index' to retry")
                if git_signals_stats is not None:
                    _echo(_git_signals_summary_line(git_signals_stats, co_change_threshold))
        if watch:
            # Inside the try, so the lease is still held: a persistent indexer that
            # released it would let every MCP server in the worktree start its own
            # catch-up against the same graph, which is the collision this whole
            # mechanism exists to prevent.
            await _watch_after_index(settings, graph, bus, limiter, owner)

    # An undrained pass is a hard failure for a one-shot run, and only a warning under
    # --watch: there the consumers stay up and keep draining, which is the entire
    # difference between the two modes.
    if incomplete and not watch:
        raise typer.Exit(code=1)


async def _index_monorepo_with_progress(
    settings: Any,
    graph: Any,
    bus: Any,
    *,
    limiter: Any,
    projects: list[str] | None,
    full_reindex: bool,
    reset: bool = False,
    reset_embeddings: bool = False,
) -> list[Any]:
    """Run monorepo indexing with a Rich progress bar (unless --json or --quiet)."""
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    from code_atlas.indexing.orchestrator import index_monorepo

    show_progress = not _output.json and not _output.quiet

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        disable=not show_progress,
        console=_console,
    ) as progress:
        task = progress.add_task("Indexing", total=None)

        def on_progress(name: str, current: int, total: int) -> None:
            progress.update(task, total=total, completed=current, description=name)

        drain_prev_remaining: int | None = None
        drain_processed = 0

        def on_drain(t1: int, t2: int, t3: int) -> None:
            nonlocal drain_prev_remaining, drain_processed
            remaining = t1 + t2 + t3
            if drain_prev_remaining is None:
                # First drain tick — switch from project-count to event-count bar
                drain_processed = 0
            else:
                consumed = drain_prev_remaining - remaining
                if consumed > 0:
                    drain_processed += consumed
            drain_prev_remaining = remaining
            total = drain_processed + remaining
            if remaining > 0:
                progress.update(task, total=total, completed=drain_processed, description="Processing events")
            else:
                progress.update(task, total=total, completed=total, description="Done")

        results: list[IndexResult] = await index_monorepo(
            settings,
            graph,
            bus,
            scope_projects=projects,
            full_reindex=full_reindex,
            reset=reset,
            reset_embeddings=reset_embeddings,
            drain_timeout_s=settings.index.drain_timeout_s,
            limiter=limiter,
            on_progress=on_progress,
            on_drain_progress=on_drain,
        )

    return results


async def _index_single_with_spinner(
    settings: Any,
    graph: Any,
    bus: Any,
    *,
    limiter: Any,
    scope: list[str] | None,
    full_reindex: bool,
    reset: bool = False,
    reset_embeddings: bool = False,
) -> Any:
    """Run single-project indexing with a Rich spinner (unless --json or --quiet)."""
    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    from code_atlas.indexing.orchestrator import index_project

    show_progress = not _output.json and not _output.quiet

    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        TimeElapsedColumn(),
        disable=not show_progress,
        console=_console,
    ) as progress:
        task = progress.add_task("Indexing...", total=None)

        def on_drain(t1: int, t2: int, t3: int) -> None:
            remaining = t1 + t2 + t3
            if remaining > 0:
                progress.update(task, description=f"Processing {remaining} event(s)...")
            else:
                progress.update(task, description="Finalizing...")

        result = await index_project(
            settings,
            graph,
            bus,
            scope_paths=scope or None,
            full_reindex=full_reindex,
            reset=reset,
            reset_embeddings=reset_embeddings,
            drain_timeout_s=settings.index.drain_timeout_s,
            limiter=limiter,
            on_drain_progress=on_drain,
        )

    return result  # noqa: RET504


async def _watch_after_index(settings: Any, graph: Any, bus: Any, limiter: Any, lease_owner: str) -> None:
    """Keep watching after the index pass, holding the lease, until interrupted.

    Exists so a checkout can have one persistent indexer that is not an MCP server.
    Every `atlas mcp` in that worktree then finds the lease held and stands by, querying
    only. It does not yield to a one-shot `atlas index`: it is a foreground run somebody
    started on purpose, and that index waits for it like any other.

    ``catchup=False`` because the pass that just ran *was* the catch-up, and it honoured
    --full/--reset/--reset-embeddings/--scope/--project, which the daemon's own generic
    pass would not.

    ``lease_owner`` is what makes this work at all: the daemon's consumers stand down
    for a foreign lease, and ours is not foreign.
    """
    from code_atlas.indexing.daemon import DaemonManager

    daemon = DaemonManager()
    started = await daemon.start(
        settings, graph, bus, limiter=limiter, include_watcher=True, catchup=False, lease_owner=lease_owner
    )
    if not started:
        logger.error("Cannot watch — the event queue backend is unreachable")
        raise typer.Exit(code=1)

    _echo(f"Watching {settings.project_root} — Ctrl+C to stop. Holding the indexer lease.")
    try:
        await daemon.wait()
    except asyncio.CancelledError:
        pass
    finally:
        await daemon.stop()


async def _search_view(
    graph: GraphBackend, settings: AtlasSettings, scope: str | None, checkout: list[str] | None
) -> tuple[View, str | None]:
    """The view ``atlas search`` reads in: the projects ``--scope`` names exactly as given, else
    the checkout you are in -- as an MCP session answers for it (ADR-0057, plan C26) -- or the
    ones ``--checkout`` names. Beside it, a warning when the checkout you are in is not
    indexed: its view then holds nothing, and an empty answer must not read as "no match"."""
    from code_atlas.graph.protocol import View
    from code_atlas.search.engine import UnknownCheckoutError, parse_checkout, resolve_view
    from code_atlas.settings import derive_project_name

    if scope and checkout:
        logger.error("Pass --scope or --checkout, not both: --checkout selects checkouts of this repository")
        raise typer.Exit(code=1)
    if scope:
        return View.base([p.strip() for p in scope.split(",") if p.strip()]), None
    project = derive_project_name(settings.project_root)
    try:
        names = parse_checkout(",".join(checkout or []))
        view = await resolve_view(
            graph,
            project,
            vaults=[v.project_name for v in settings.knowledge.extra_vaults],
            checkout=names,
        )
    except (UnknownCheckoutError, ValueError) as exc:
        logger.error("{}", exc)
        raise typer.Exit(code=1) from exc
    # Every --checkout name resolves within the repository of the checkout you are in, so an
    # unindexed one leaves "all" and "main" as empty as the default: only --scope reaches out.
    warning = None
    if not await graph.get_project_status(project):
        warning = f"{project} is not indexed; use --scope <project> (atlas status lists them)"
        logger.warning("{}", warning)  # stderr: a --json reader gets it in the payload
    return view, warning


async def _run_search(
    query: str,
    type_: str,
    scope: str | None,
    limit: int,
    *,
    checkout: list[str] | None = None,
    exclude_tests: bool | None = None,
    exclude_stubs: bool | None = None,
    exclude_generated: bool | None = None,
) -> None:
    """Async implementation of the ``atlas search`` command."""
    from code_atlas.backends import connected
    from code_atlas.indexing.orchestrator import StalenessChecker
    from code_atlas.search.embeddings import EmbedClient
    from code_atlas.search.engine import SearchType, hybrid_search
    from code_atlas.settings import derive_project_name
    from code_atlas.telemetry import init_telemetry, shutdown_telemetry

    settings = _load_settings()
    async with AsyncExitStack() as stack:
        init_telemetry(
            settings.observability,
            role="search",
            project=derive_project_name(settings.project_root),
            root=str(settings.project_root),
        )
        # Registered immediately after init, before anything that can raise, so it runs
        # last and on every path. It used to sit at the end of the function, which the
        # three `raise typer.Exit`s skipped -- and so did the two `return`s below, the
        # ordinary JSON-output and no-results cases. A search that found nothing
        # reported nothing.
        stack.callback(shutdown_telemetry)
        backends = await stack.enter_async_context(
            connected(settings, with_bus=False, on_unreachable=_unreachable_backend)
        )
        graph = backends.graph

        # Map CLI type names to SearchType lists
        type_map: dict[str, list[SearchType] | None] = {
            "hybrid": None,  # all channels
            "graph": [SearchType.GRAPH],
            "vector": [SearchType.VECTOR],
            "bm25": [SearchType.BM25],
        }
        search_types = type_map.get(type_)
        if type_ not in type_map:
            logger.error("Unknown search type '{}' — use hybrid, graph, vector, or bm25", type_)
            raise typer.Exit(code=1)
        view, not_indexed = await _search_view(graph, settings, scope, checkout)

        # Check embeddings disabled — error on explicit vector search
        if not settings.embeddings.enabled and search_types and SearchType.VECTOR in search_types:
            logger.error("Vector search unavailable — embeddings are disabled")
            raise typer.Exit(code=1)

        # Check model lock — warn and disable vector if mismatch
        embed: EmbedClient | None = None
        if settings.embeddings.enabled:
            # Per project: the database default belongs to whichever project indexed
            # last, and comparing against it disabled vector search for all the others
            # (ATL-135).
            from code_atlas.settings import derive_project_name

            stored_model = await graph.get_project_embedding_model(derive_project_name(settings.project_root))
            model_mismatch = stored_model is not None and stored_model != settings.embeddings.model
            if model_mismatch:
                if search_types and SearchType.VECTOR in search_types:
                    logger.error(
                        "Cannot use vector search: model mismatch "
                        "(stored='{}', current='{}'). Run 'atlas index --reset-embeddings'.",
                        stored_model,
                        settings.embeddings.model,
                    )
                    raise typer.Exit(code=1)
                logger.warning(
                    "Embedding model mismatch (stored='{}', current='{}') — vector search disabled",
                    stored_model,
                    settings.embeddings.model,
                )

            if not model_mismatch and (search_types is None or SearchType.VECTOR in search_types):
                embed = EmbedClient(settings.embeddings, limiter=backends.limiter)

        results = await hybrid_search(
            graph=graph,
            embed=embed,
            settings=settings.search,
            query=query,
            search_types=search_types,
            limit=limit,
            view=view,
            scope=scope or ",".join(view.projects),
            exclude_tests=exclude_tests,
            exclude_stubs=exclude_stubs,
            exclude_generated=exclude_generated,
        )

        # Staleness check (before output so JSON can include it)
        checker = StalenessChecker(settings.project_root)
        info = await checker.check(graph, include_changed=True)  # ty: ignore[invalid-argument-type]

        if _output.json:
            _json_output(
                {
                    "query": query,
                    "type": type_,
                    "checkout": list(view.checkouts),
                    "results": [asdict(r) for r in results],
                    "stale": info.stale if info else None,
                    **({"warning": not_indexed} if not_indexed else {}),
                }
            )
            return

        if not results:
            _echo(f"No results found for '{query}'")
            return
        for i, r in enumerate(results, 1):
            sources = ", ".join(f"{ch}#{rank}" for ch, rank in r.sources.items())
            loc = f"{r.file_path}:{r.line_start}" if r.file_path and r.line_start else ""
            kind = r.kind or ", ".join(r.labels)
            _echo(f"{i}. {r.qualified_name or r.name} ({kind}) — score={r.ranked_score:.4f} [{sources}] {loc}")

        if info.stale:
            commit_str = info.last_indexed_commit[:8] if info.last_indexed_commit else "never"
            logger.warning("Index is stale (last indexed: {})", commit_str)
            if info.changed_files:
                logger.warning("  {} file(s) changed since last index", len(info.changed_files))


async def _run_deps(package: str, shared: bool, limit: int, no_stdlib: bool) -> None:
    """Async implementation of the ``atlas deps`` command.

    Reads across every project in the graph, which on Memgraph spans every repo indexed
    into it and on the embedded backend spans only this checkout's projects -- one
    ``.atlas/graph.sqlite3`` per repo. Said out loud below rather than silently returning
    less, because "nothing else depends on this" and "nothing else is in this database"
    look identical in the output.
    """
    from code_atlas.backends import connected
    from code_atlas.backends.sqlite_graph import SqliteGraphClient

    settings = _load_settings()
    async with connected(settings, with_bus=False, on_unreachable=_unreachable_backend) as backends:
        embedded = isinstance(backends.graph, SqliteGraphClient)
        # limit+1 to detect truncation: printing a 50-row slice of 550 packages with
        # no notice reads as "these are all of them".
        rows = await backends.graph.get_package_dependents(
            package, min_projects=2 if shared else 1, exclude_stdlib=no_stdlib, limit=limit + 1
        )
        truncated = len(rows) > limit
        rows = rows[:limit]

        if _output.json:
            _json_output(
                {
                    "packages": rows,
                    "count": len(rows),
                    "truncated": truncated,
                    "scope": "checkout" if embedded else "all indexed projects",
                }
            )
            return

        if not rows:
            scope = "this checkout" if embedded else "any indexed project"
            what = f"'{package}'" if package else "any external package"
            # `--shared` is a FILTER, so an empty result under it is not a statement
            # about the graph: a package used by exactly one project is absent here
            # and present without the flag. "No dependency found" would be false.
            qualifier = " by 2 or more projects" if shared else ""
            typer.echo(f"No dependency on {what}{qualifier} found in {scope}.")
            return

        stdlib_shown = sum(1 for r in rows if r["stdlib"])
        for row in rows:
            marker = "  [stdlib]" if row["stdlib"] else ""
            # The ecosystem is printed because it is half the identity (ATL-194): without
            # it, `redis` the client and `redis` the image are two identical-looking rows.
            ecosystem = f" [{row['ecosystem']}]" if row.get("ecosystem") else ""
            typer.echo(f"{row['package']}{ecosystem}{marker}  ({row['project_count']} project(s))")
            for p in row["projects"]:
                version = p["version"] or "-"
                typer.echo(f"    {p['project']:<38} {version:<14} {p['import_sites']} import(s)")

        if truncated:
            typer.echo(f"\n... more packages not shown; raise --limit (currently {limit}).")
        if stdlib_shown:
            # Named rather than silently filtered: on this corpus 59 of 90 shared names are
            # stdlib, so a reader who does not know the flag exists reads the report as a
            # dependency list and it is mostly not one.
            typer.echo(f"\n{stdlib_shown} of {len(rows)} ship with Python; --no-stdlib hides them.")
        if embedded:
            typer.echo(
                "\nNote: the embedded backend holds one database per checkout, so this spans this repo's projects only."
            )


async def _run_status() -> None:
    """Async implementation of the ``atlas status`` command."""
    from code_atlas.backends import connected

    settings = _load_settings()
    async with connected(settings, with_bus=False, on_unreachable=_unreachable_backend) as backends:
        graph = backends.graph
        projects = await graph.get_project_status()

        import datetime

        # Collect DEPENDS_ON relationships
        depends_on = await graph.get_project_dependency_edges()
        deps_by_project: dict[str, list[str]] = {}
        for row in depends_on:
            deps_by_project.setdefault(row["from_proj"], []).append(row["to_proj"])

        if _output.json:
            _json_output(
                {
                    "projects": [
                        {
                            "name": row["n"].get("name"),
                            "last_indexed_at": (
                                datetime.datetime.fromtimestamp(
                                    row["n"]["last_indexed_at"], tz=datetime.UTC
                                ).isoformat()
                                if row["n"].get("last_indexed_at")
                                else None
                            ),
                            "file_count": row["n"].get("file_count"),
                            "entity_count": row["n"].get("entity_count"),
                            "git_hash": row["n"].get("git_hash"),
                            "depends_on": sorted(deps_by_project.get(row["n"].get("name", ""), [])),
                        }
                        for row in projects
                    ],
                }
            )
            return

        if not projects:
            _echo("No indexed projects found.")
            return

        for row in projects:
            node = row["n"]
            name = node.get("name", "?")
            last = node.get("last_indexed_at")
            files = node.get("file_count", "?")
            entities = node.get("entity_count", "?")
            git_hash = node.get("git_hash", "?")

            ts = datetime.datetime.fromtimestamp(last, tz=datetime.UTC).isoformat() if last else "never"
            deps = deps_by_project.get(name, [])
            deps_str = f" | depends_on: {', '.join(sorted(deps))}" if deps else ""
            _echo(
                f"Project: {name} | indexed: {ts} | files: {files} | entities: {entities} | git: {git_hash}{deps_str}"
            )

        from code_atlas.indexing.orchestrator import worktree_project_counts

        cap = settings.worktrees.max_projects
        for main_root, count in sorted(worktree_project_counts(projects).items()):
            if count >= cap:
                _echo(
                    f"Warning: {main_root} holds {count} worktree project(s), at [worktrees] max_projects "
                    f"({cap}) — a new worktree will not be indexed until some are removed (atlas project rm)."
                )


@project_app.command("rm")
def project_rm(
    name: str = typer.Argument(..., help="Project name to remove (as shown by 'atlas status')."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Delete a project's graph data (nodes, relationships, embeddings) and its queue data.

    Mainly for worktree-project cleanup: a linked worktree indexes as its own
    'dir@branch' project, and the daemon auto-GCs these once the checkout is
    gone, switched to another branch, or idle past [worktrees] idle_days — this
    command covers the manual case (immediate cleanup, or a non-worktree
    project you want to drop).
    """
    asyncio.run(_run_project_rm(name, skip_confirm=yes))


async def _queue_owner(graph: Any, name: str) -> str:
    """The project whose streams and indexer lease cover *name* (``orchestrator.queue_owner``)."""
    from code_atlas.indexing.orchestrator import queue_owner

    root, sep, _sub = name.rpartition("/")
    if not sep:
        return name
    roots: dict[str, str | None] = {}
    for candidate in (name, root):
        if rows := await graph.get_project_status(candidate):
            roots[candidate] = rows[0]["n"].get("root_path")
    return queue_owner(name, roots)


async def _run_project_rm(name: str, *, skip_confirm: bool) -> None:
    """Async implementation of the ``atlas project rm`` command."""
    from code_atlas.backends import connected, queue_backend_label, use_queue
    from code_atlas.events import IndexerBusyError, hold_indexer_lease

    settings = _load_settings()
    async with connected(settings, with_bus=False, on_unreachable=_unreachable_backend) as backends:
        graph = backends.graph
        rows = await graph.get_project_status(name)
        if not rows:
            logger.error("No project named '{}' found in the graph.", name)
            raise typer.Exit(code=1)

        # Exact-match, exactly like `delete_project_data` itself: `atlas project rm
        # trading-bot` does not reach `trading-bot/core`, and a preflight that said it
        # did would be the over-report ADR-0042 forbids as firmly as an under-report.
        await _confirm_destructive(
            graph,
            [name],
            action=f"Delete all graph data for '{name}'",
            reaches_children=False,
            skip_confirm=skip_confirm,
        )

        owner = await _queue_owner(graph, name)
        async with use_queue(settings, project_name=owner) as (bus, _limiter):
            assert bus is not None  # with_bus defaults to True
            # The same guard `atlas index` takes before it writes: an indexer holding this
            # project's lease would re-create what is being deleted, or write into a half-
            # removed project. Waiting is the index command's answer to a live holder too.
            try:
                async with hold_indexer_lease(bus, wait_s=settings.index.lease_wait_s, request_yield=True):
                    await graph.delete_project_data(name)
                    queue_removed = await bus.delete_project_queue() if owner == name else 0
            except IndexerBusyError as exc:
                logger.error("{} — nothing was removed", exc)
                raise typer.Exit(code=1) from exc
            queue_label = queue_backend_label(bus, settings)

        _echo(f"Removed project '{name}'.")
        if owner != name:
            _echo(f"  Queue data kept: '{name}' is indexed through '{owner}', whose streams it shares.")
        elif queue_removed is None:
            _echo(
                f"  Queue data kept: {queue_label} has no per-project data — every project indexed "
                "from this checkout shares it. Delete that file to drop it."
            )
        else:
            _echo(f"  Removed its queue data from {queue_label} ({queue_removed} item(s)).")
        if _output.json:
            _json_output({"removed": name, "queue_removed": queue_removed})


_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86_400, "w": 7 * 86_400}


def _parse_duration(text: str) -> float:
    """``30m``, ``12h``, ``7d``, ``2w`` as seconds."""
    import re

    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhdw])\s*", text)
    if match is None:
        msg = f"not a duration: {text!r} (use a number and one of s, m, h, d, w — e.g. 7d)"
        raise typer.BadParameter(msg)
    return float(match.group(1)) * _DURATION_UNITS[match.group(2)]


@project_app.command("prune")
def project_prune(
    worktrees: bool = typer.Option(
        False,
        "--worktrees",
        help="Worktree projects the GC would remove: checkout gone, switched branch, or idle past "
        "worktrees.idle_days (atlas.toml). The default when no selector is given.",
    ),
    gone: bool = typer.Option(
        False,
        "--gone",
        help="Projects whose root no longer exists on this machine (in a directory that still does). "
        "A root from another machine, such as a WSL /home/... path seen from Windows, is never gone.",
    ),
    name: list[str] = typer.Option(
        [], "--name", help="Projects whose name matches this glob (repeatable), e.g. --name 'fmt' --name 'bench-*'."
    ),
    older_than: str | None = typer.Option(
        None,
        "--older-than",
        help="Only what nothing has indexed or used for this long (30m, 12h, 7d, 2w). Narrows the "
        "selectors above; never selects on its own.",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Remove what is listed. Without it, only list it."),
) -> None:
    """List, or with --yes remove, projects nothing needs any more: their graph data and queue data.

    A monorepo (its root and every '<root>/<sub>') is removed as one unit. The current
    checkout's project and its main checkout's are never selected, and a project an
    indexer is working on is skipped and reported.
    """
    older_than_s = _parse_duration(older_than) if older_than is not None else None
    asyncio.run(_run_project_prune(worktrees=worktrees, gone=gone, names=name, older_than_s=older_than_s, apply=yes))


def _format_stamp(stamp: float | None) -> str:
    import datetime

    if stamp is None:
        return "never"
    return datetime.datetime.fromtimestamp(stamp, tz=datetime.UTC).strftime("%Y-%m-%d %H:%M")


async def _run_project_prune(
    *, worktrees: bool, gone: bool, names: Sequence[str], older_than_s: float | None, apply: bool
) -> None:
    """Async implementation of ``atlas project prune``."""
    import time

    from code_atlas.backends import connected
    from code_atlas.hooks import main_checkout
    from code_atlas.indexing.orchestrator import (
        PruneSelection,
        plan_prune,
        project_roots,
        prune_judge,
        queue_opener,
        queue_owner,
        remove_project_group,
    )
    from code_atlas.settings import derive_project_name

    if older_than_s is not None and not (worktrees or gone or names):
        logger.error("--older-than only narrows a selection — add --worktrees, --gone or --name. Nothing selected.")
        raise typer.Exit(code=1)
    settings = _load_settings()
    root = Path(settings.project_root).resolve()
    main_root = main_checkout(root)
    protected_roots = {root, *([main_root] if main_root is not None else [])}
    now = time.time()

    async with connected(settings, with_bus=False, on_unreachable=_unreachable_backend) as backends:
        graph = backends.graph
        records = await graph.get_project_status()
        roots = project_roots(records)
        selection = PruneSelection(
            worktrees=worktrees or not (gone or names),
            gone=gone,
            names=tuple(names),
            older_than_s=older_than_s,
            idle_days=settings.worktrees.idle_days,
            protect_names=frozenset(queue_owner(derive_project_name(r), roots) for r in protected_roots),
            protect_roots=frozenset(str(r).replace("\\", "/") for r in protected_roots),
        )
        planned = await plan_prune(records, selection, now=now)

        rows: list[dict[str, Any]] = [
            {
                "name": group.name,
                "members": list(group.members),
                "reason": reason,
                "root": group.root_path,
                "last_activity": group.last_used,
                "entities": group.entities,
            }
            for group, reason in planned
        ]
        if not planned:
            _echo("Nothing to prune.")
        for group, reason in planned:
            extra = f" (+{len(group.members) - 1} sub-project(s))" if len(group.members) > 1 else ""
            _echo(
                f"  {group.name}{extra} | {reason} | root: {group.root_path or '?'}"
                f" | last activity: {_format_stamp(group.last_used)} | {group.entities:,} entities"
            )
        if not apply:
            if planned:
                _echo(f"Dry run: {len(planned)} group(s) would be removed. Pass --yes to remove them.")
            if _output.json:
                _json_output({"applied": False, "groups": rows})
            return
        if not planned:
            if _output.json:
                _json_output({"applied": True, "groups": []})
            return

        await _confirm_destructive(
            graph,
            [member for group, _reason in planned for member in group.members],
            action=f"Prune {len(planned)} project group(s)",
            reaches_children=False,
            skip_confirm=True,
        )
        open_bus = queue_opener(settings)
        for row, (group, _reason) in zip(rows, planned, strict=True):
            outcome = await remove_project_group(
                graph, open_bus, group.name, prune_judge(group.name, selection, now=now)
            )
            row["removed"] = list(outcome.removed)
            row["queue_removed"] = outcome.queue_removed
            row["skipped"] = outcome.skipped
            if outcome.skipped:
                _echo(f"Skipped '{group.name}': {outcome.skipped}")
            else:
                queue = "" if outcome.queue_removed is None else f", {outcome.queue_removed} queue stream(s)"
                _echo(f"Removed '{group.name}': {len(outcome.removed)} project(s){queue}")
        if _output.json:
            _json_output({"applied": True, "groups": rows})


# ---------------------------------------------------------------------------
# Git signals mining async helper
# ---------------------------------------------------------------------------


def _git_signals_window(max_commits: int, settings: AtlasSettings) -> int:
    """Resolve the CLI's ``-1`` sentinel against ``[index] git_signals_max_commits``.

    ``-1`` rather than ``None`` because typer renders the default in ``--help``, and
    "-1 uses the config value" reads better there than an absent option. 0 is a real
    value meaning "all of history", so it cannot double as the sentinel.
    """
    return settings.index.git_signals_max_commits if max_commits < 0 else max_commits


async def _run_mine_git_history(path: str, co_change_threshold: int, max_commits: int, *, no_git_check: bool) -> None:
    """Async implementation of the ``atlas mine-git-history`` command."""
    from git.exc import InvalidGitRepositoryError, NoSuchPathError

    from code_atlas.backends import connected
    from code_atlas.indexing.git_signals import mine_git_signals, write_git_signals
    from code_atlas.settings import AtlasSettings, derive_project_name

    project_root, _auto_scope = _resolve_project_root(path, no_git_check=no_git_check)
    settings = AtlasSettings(project_root=project_root)
    project_name = derive_project_name(settings.project_root)

    async with connected(settings, with_bus=False, on_unreachable=_unreachable_backend) as backends:
        graph = backends.graph
        _echo(f"Mining git history for '{project_name}'...")
        try:
            result = mine_git_signals(
                project_root,
                co_change_threshold=co_change_threshold,
                max_commits=_git_signals_window(max_commits, settings),
            )
        except (InvalidGitRepositoryError, NoSuchPathError) as exc:
            logger.error("Not a git repository: {} — {}", project_root, exc)
            raise typer.Exit(code=1) from exc

        stats = await write_git_signals(graph, project_name, result)
        if _output.json:
            _json_output(stats)
        else:
            _echo(
                f"Scanned {stats['commits_scanned']} commits — "
                f"{stats['files_matched']}/{stats['files_mined']} files matched, "
                f"{stats['co_change_edges']} co-change edges ({stats['co_change_pairs_mined']} pairs mined, "
                f"threshold={co_change_threshold})"
            )


def _git_signals_summary_line(stats: dict[str, int], co_change_threshold: int) -> str:
    """Format the git-signals mining summary line for ``atlas index --with-git-signals``."""
    return (
        f"Scanned {stats['commits_scanned']} commits — "
        f"{stats['files_matched']}/{stats['files_mined']} files matched, "
        f"{stats['co_change_edges']} co-change edges ({stats['co_change_pairs_mined']} pairs mined, "
        f"threshold={co_change_threshold})"
    )


async def _mine_and_write_git_signals(
    project_root: Path, project_name: str, graph: GraphBackend, co_change_threshold: int, max_commits: int
) -> dict[str, int]:
    """Mine git history and write the resulting signals, for ``atlas index --with-git-signals``.

    Runs the same ``mine_git_signals``/``write_git_signals`` pair that ``atlas
    mine-git-history`` uses (see ``_run_mine_git_history``), invoked here after
    an ``atlas index`` pass completes so signals land on the just-indexed nodes.
    """
    from git.exc import InvalidGitRepositoryError, NoSuchPathError

    from code_atlas.indexing.git_signals import mine_git_signals, write_git_signals

    _echo(f"Mining git history for '{project_name}'...")
    try:
        result = mine_git_signals(project_root, co_change_threshold=co_change_threshold, max_commits=max_commits)
    except (InvalidGitRepositoryError, NoSuchPathError) as exc:
        logger.error("Not a git repository: {} — {}", project_root, exc)
        raise typer.Exit(code=1) from exc

    return await write_git_signals(graph, project_name, result)


# ---------------------------------------------------------------------------
# Dream-mode async helper
# ---------------------------------------------------------------------------


def _only_backend(graph: str, queue: str) -> dict[str, object]:
    """A ``backend`` override that selects exactly these two, whatever the project's config declares.

    Overrides merge per key over ``atlas.toml``, so naming one backend leaves a configured other
    one declared beside it, and two is an error. ``False`` un-declares. Read off the models rather
    than listed, so a backend added later is turned off here too.
    """
    from code_atlas.settings import GraphBackendSettings, QueueBackendSettings

    return {
        "graph": {**dict.fromkeys(GraphBackendSettings.model_fields, False), graph: {}},
        "queue": {**dict.fromkeys(QueueBackendSettings.model_fields, False), queue: {}},
    }


def _bench_corpus(*, path: str, repo: str, ref: str, backend: str) -> tuple[Any, Any, Any, dict[str, object]]:
    """Resolve the corpus and build the settings overrides for one bench run.

    Returns ``(corpus, root, scratch_dir, overrides)``.
    """
    import tempfile
    from pathlib import Path

    from code_atlas.bench import resolve_corpus

    if repo:
        target = resolve_corpus(repo, ref=ref)
        root = target.path
        _echo(f"corpus {target.label()} ({'cached' if target.reused_cache else 'cloned'}) at {root}")
    else:
        root, _ = _resolve_project_root(path)
        target = resolve_corpus(str(root))

    scratch = Path(tempfile.mkdtemp(prefix="atlas-bench-"))
    overrides: dict[str, object] = {"project_root": root}
    if backend == "sqlite":
        # Both halves pinned to a throwaway directory, and pinned *explicitly* rather
        # than left on "auto": auto probes Memgraph first and falls back only if it is
        # unreachable, so on a machine where it is up a benchmark would quietly write
        # into the index someone actually queries.
        overrides["backend"] = {**_only_backend("sqlite", "sqlite"), "sqlite_data_dir": str(scratch)}
    elif backend == "memgraph":
        # The same guarantee, which this branch did not have: it took no overrides at
        # all, so `atlas bench --backend memgraph` wrote a bench project straight into
        # whichever Memgraph the config named -- in the normal case the index the user
        # actually queries. Pinned explicitly here for the same reason the SQLite branch
        # is, rather than left to whatever "auto" probes.
        #
        # There is no throwaway Memgraph to point at, so the isolation is a distinct
        # project name, for the graph and for the queue. `_bench_announce_memgraph` says
        # where it writes; `ATLAS_BACKEND__GRAPH__MEMGRAPH__PORT` aims it at a test instance.
        overrides["backend"] = _only_backend("memgraph", "valkey")
    else:
        raise typer.BadParameter("--backend must be 'sqlite' or 'memgraph'")
    return target, root, scratch, overrides


def _bench_notes(cap: Any, provider: Any, transport: Any, transport_cfg: Any) -> tuple[str, ...]:
    """The lines under the table that say what the numbers do and do not include."""
    if transport is not None:
        seam = f"embedding transport: loopback endpoint, {transport.summary()}, config {transport_cfg.summary()}"
    else:
        seam = (
            f"embedding provider stubbed in-process: {provider.calls} calls, "
            f"{provider.texts} texts, {provider.tokenizer_calls} tokenizer calls, no network"
        )
    return (
        "pacing constants are at production values and are reported, not lowered",
        "work counters reproduce exactly between runs; times do not",
        seam,
        f"vector provenance (ADR-0036): {cap.embedding_provenance() or 'none recorded'}",
        (
            "the external line is embed_batch, which also holds the concurrency gate "
            "and the rate limiter - it is not provider latency alone"
        ),
    )


def _bench_payload(report: Any, profile: Any, corpus: Any) -> dict[str, Any]:
    """Machine-readable form of a bench run.

    Carries the corpus commit alongside the numbers because results measured against
    different bytes must never be compared, and a payload that omits the commit invites
    exactly that.
    """
    return {
        "corpus": report.corpus,
        "corpus_commit": corpus.commit,
        "corpus_source": corpus.source,
        "backend": report.backend,
        "total_s": round(report.total_s, 3),
        "accounted_s": round(report.accounted_s, 3),
        "unaccounted_s": round(report.unaccounted_s, 3),
        "phases": [
            {
                "stage": p.stage,
                "phase": p.phase,
                "class": p.kind,
                "seconds": round(p.seconds, 4),
                "calls": p.calls,
                "units": p.units,
                "unit": p.unit_name,
            }
            for c in report.consumers
            for p in c.phases
        ],
        "round_trips": {f"{op}:{kind}": n for (op, kind), n in report.round_trips.items()},
        "work_counters": report.work_counters(),
        "corpus_profile": profile.summary(),
    }


def _emit_bench(report: Any, profile: Any, corpus: Any, require: tuple[str, ...] = ("DocSection",)) -> None:
    """Print a bench run, then fail if the corpus was missing a shape it needed.

    The failure is not a warning. A corpus with no DocSection leaves the whole doc-link
    path unexercised, and a run that skipped it is indistinguishable from a fast one --
    which is exactly how a whole-graph scan per doc file reached production.
    """
    from code_atlas.bench import render

    if _output.json:
        _json_output(_bench_payload(report, profile, corpus))
    else:
        print(render(report))
        _echo("")
        _echo(f"corpus profile: {profile.summary()}")

    missing = profile.missing(require=require)
    if missing:
        logger.error(
            "Corpus produced no {} — the paths that depend on them never ran, so these numbers understate the work.",
            ", ".join(missing),
        )
        raise typer.Exit(code=1)


def _handle_baseline(baseline_dir: str, *, backend: str, corpus: str, report: Any, commit: str, record: bool) -> None:
    """Record or compare, never both. Recording is only ever explicit."""
    from code_atlas.bench import baseline_path, compare_baseline, save_baseline

    path = baseline_path(baseline_dir, backend=backend, corpus=corpus)
    if record:
        save_baseline(path, report=report, corpus_commit=commit)
        _echo(f"baseline written to {path}")
        return
    _echo("")
    _echo(compare_baseline(path, report=report, corpus_commit=commit).render())


async def _bench_announce_memgraph(settings: Any, *, backend: str, project_name: str) -> None:
    """Say which Memgraph a bench run is about to write into.

    There is no throwaway Memgraph the way there is a throwaway SQLite file, so this
    branch writes into the instance the config names -- on a normal machine, the index
    the user queries. `_bench_release_memgraph` removes the project again, but a run that
    dies in between leaves it behind, and the user should be told where to look.
    """
    if backend != "memgraph":
        return
    _echo(
        f"bench project '{project_name}' -> Memgraph at {settings.memgraph.host}:{settings.memgraph.port}, "
        f"Valkey at {settings.redis.host}:{settings.redis.port} (removed when the run ends; set "
        "ATLAS_BACKEND__GRAPH__MEMGRAPH__PORT and ATLAS_BACKEND__QUEUE__VALKEY__PORT to aim at a test instance)"
    )


async def _bench_refuse_shared_data(graph: Any, *, backend: str, dimension: int, project_name: str) -> None:
    """Stop before a run that would damage what a shared Memgraph already holds.

    Every project in the database shares the vector indices, and ``ensure_schema`` rebuilds
    them at the running process's size whenever it migrates. The run also deletes its own
    project when it ends, so that must not be one it did not create.
    """
    if backend != "memgraph":
        return
    stored = await graph.get_embedding_config()
    if stored is not None and stored[1] != dimension:
        logger.error(
            "This Memgraph holds {}-dimension vectors and the benchmark would use {}. Set "
            "ATLAS_EMBEDDINGS__DIMENSION={} or aim the benchmark at a test instance.",
            stored[1],
            dimension,
            stored[1],
        )
        raise typer.Exit(code=1)
    if any(row["nodes"] for row in await graph.count_project_data(project_name)):
        logger.error(
            "This Memgraph already has a project '{}', and the benchmark deletes its own when it ends. Pass another "
            "--label, or if an interrupted benchmark left it behind, run 'atlas project rm {}'.",
            project_name,
            project_name,
        )
        raise typer.Exit(code=1)


async def _bench_release_memgraph(settings: Any, *, backend: str, project_name: str, owned: bool) -> None:
    """Put a shared Memgraph back the way it was found. *owned* is False for a run refused before it wrote.

    The SQLite branch throws its whole database away; this one has to clean up after
    itself. Failures are swallowed: a benchmark that already produced its report must not
    exit non-zero because cleanup could not reach the graph.
    """
    if backend != "memgraph" or not owned:
        return
    from code_atlas.backends import connected

    try:
        async with connected(settings, with_bus=True, project_name=project_name) as cleanup:
            await cleanup.graph.delete_project_data(project_name)
            assert cleanup.bus is not None  # with_bus=True
            await cleanup.bus.delete_project_queue()
    except Exception:
        logger.opt(exception=True).warning(
            "Could not remove bench project '{}' — delete it with `atlas project rm`", project_name
        )


async def _run_bench(
    *,
    path: str,
    backend: str,
    label: str,
    repo: str = "",
    ref: str = "",
    require: list[str] | None = None,
    embed_transport: bool = False,
    record_baseline: bool = False,
    baseline_dir: str = "tests/bench/baselines",
) -> None:
    """Async implementation of the ``atlas bench`` command.

    Order matters in one place: the capture is installed *before* any client is built.
    A lazy tracer caches its resolved handle once telemetry is enabled, so a graph
    client constructed first would hold a handle to a provider this never sees, and the
    run would report an empty table rather than an error.
    """
    import shutil
    import time
    from contextlib import ExitStack

    from code_atlas.bench import (
        StubStats,
        TransportConfig,
        capture,
        count_tokenizer,
        profile_corpus,
        stub_provider,
    )
    from code_atlas.bench import embed_transport as embed_transport_ctx

    try:
        cap = capture()
    except ModuleNotFoundError:
        logger.error(
            "atlas bench needs the OTel SDK, which is an optional extra. Install it with: uv sync --extra otel"
        )
        raise typer.Exit(code=1) from None

    from code_atlas.backends import connected
    from code_atlas.indexing.orchestrator import index_project

    target, _root, scratch, overrides = _bench_corpus(path=path, repo=repo, ref=ref, backend=backend)
    corpus = label or target.label()

    dimension = _load_settings(**overrides).embeddings.dimension or 768

    with ExitStack() as outer:
        transport_stats = None
        transport_cfg = TransportConfig()
        if embed_transport:
            # A real socket, not another in-process patch. The in-process stub answers
            # "what does our own code cost"; this answers what the stub structurally
            # cannot — whether batching, the concurrency gate, the rate limiter and
            # tenacity's retry behave when the far end is slow or refuses a batch.
            base_url, transport_stats = outer.enter_context(embed_transport_ctx(dimension, transport_cfg))
            # provider="tei" is what makes litellm POST to {base_url}/embeddings with an
            # `openai/` prefixed model, so this exercises the real client path.
            overrides["embeddings"] = {
                "provider": "tei",
                "base_url": base_url,
                "model": "bench-stub",
                "dimension": dimension,
            }
            provider = outer.enter_context(count_tokenizer(StubStats()))
        else:
            # Nothing inside may reach a provider. Everything above
            # `litellm.aembedding` stays real, so chunking, batching, the rate limiter
            # and the dedup lookup are still measured.
            provider = outer.enter_context(stub_provider(dimension))

        settings = _load_settings(**overrides)
        project_name = f"bench-{corpus}"
        await _bench_announce_memgraph(settings, backend=backend, project_name=project_name)

        owned = False
        try:
            # Named, or the bus is the real project's: its consumers would take that project's
            # events, and a live daemon would take the benchmark's.
            async with connected(
                settings, with_bus=True, project_name=project_name, on_unreachable=_unreachable_backend
            ) as backends:
                bus = backends.bus
                await _bench_refuse_shared_data(
                    backends.graph, backend=backend, dimension=dimension, project_name=project_name
                )
                owned = True
                # `index_project` does not create the schema — only `_run_index` did, so
                # a bench run had no text or vector indices and every FTS/vec write was
                # skipped as "no such index". That understates write cost and leaves both
                # search arms measuring an empty engine. Inside the timed region because
                # it is work a real first index pays too; on a warm database it is a
                # version check.
                await backends.graph.ensure_schema()
                started = time.perf_counter()
                result = await index_project(
                    settings,
                    backends.graph,  # ty: ignore[invalid-argument-type]
                    bus,  # ty: ignore[invalid-argument-type]
                    full_reindex=True,
                    project_name=project_name,
                    limiter=backends.limiter,
                )
                total_s = time.perf_counter() - started
                # Profiled inside the scope, while the graph is still open. A corpus
                # that stopped producing a shape reads exactly like a benchmark that got
                # faster, so it is asserted rather than assumed.
                profile = await profile_corpus(backends.graph, project_name)

            report = cap.report(
                total_s=total_s,
                corpus=f"{corpus} ({result.files_scanned} files, {result.entities_total} entities)",
                backend=backend,
                notes=_bench_notes(cap, provider, transport_stats, transport_cfg),
            )
            # Fail closed. If embeddings were enabled and the stub saw no traffic, either the
            # stage did not run or something reached past the seam — both make the numbers a
            # lie, and a silent zero here is exactly the shape of a benchmark that quietly
            # measures nothing.
            seam_calls = transport_stats.requests if transport_stats is not None else provider.calls
            if settings.embeddings.enabled and seam_calls == 0 and result.entities_total > 0:
                logger.error(
                    "The embedding seam saw no traffic on a run with {} entities — the embed stage "
                    "either did not run or bypassed it.",
                    result.entities_total,
                )
                raise typer.Exit(code=1)

            _handle_baseline(
                baseline_dir,
                backend=backend,
                corpus=corpus,
                report=report,
                commit=target.commit,
                record=record_baseline,
            )

            _emit_bench(report, profile, target, tuple(require) if require else ("DocSection",))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            await _bench_release_memgraph(settings, backend=backend, project_name=project_name, owned=owned)


async def _run_dream() -> None:
    """Async implementation of the ``atlas dream`` command."""
    from code_atlas.backends import connected
    from code_atlas.dream import VaultRoot, build_dream_report, render_home_md, report_to_dict
    from code_atlas.search.engine import resolve_view
    from code_atlas.settings import derive_project_name

    settings = _load_settings()
    async with connected(settings, with_bus=False, on_unreachable=_unreachable_backend) as backends:
        graph = backends.graph
        project_name = derive_project_name(settings.project_root)
        vault_roots = [VaultRoot(path=settings.project_root / settings.knowledge.vault_path, project_name=project_name)]
        vault_roots.extend(
            VaultRoot(path=Path(v.path).expanduser().resolve(), project_name=v.project_name)
            for v in settings.knowledge.extra_vaults
        )
        # The cwd checkout's view (ADR-0057): another worktree's notes are not this vault's.
        view = await resolve_view(graph, project_name, vaults=[v.project_name for v in settings.knowledge.extra_vaults])

        report = await build_dream_report(graph, vault_roots, view=view)

        home_path = settings.project_root / settings.knowledge.vault_path / "HOME.md"
        home_path.parent.mkdir(parents=True, exist_ok=True)
        home_path.write_text(render_home_md(report), encoding="utf-8")

        if _output.json:
            _json_output(report_to_dict(report))
        else:
            _print_dream_report(report)
            _echo(f"Wrote {home_path}")


def _print_dream_report(report: Any) -> None:
    _echo(f"Inbox: {report.inbox_count} draft(s)")
    _echo(f"Orphan notes: {len(report.orphan_notes)}")
    _echo(f"Dangling links: {len(report.dangling_links)}")
    _echo(f"Duplicate ids: {len(report.duplicate_ids)}")
    _echo(f"Similar pairs: {len(report.similar_pairs)}")
    _echo(f"Promotion candidates: {len(report.promotion_candidates)}")
    for issue in report.memory_index_issues:
        _echo(f"MEMORY.md: {issue}")


# ---------------------------------------------------------------------------
# Health / Doctor async helpers
# ---------------------------------------------------------------------------


async def _run_health() -> None:
    from code_atlas.backends import use_backends
    from code_atlas.server.health import run_health_checks

    settings = _load_settings()
    async with use_backends(settings) as backends:
        assert backends.bus is not None
        report = await run_health_checks(settings, graph=backends.graph, bus=backends.bus)
    _print_report(report, detailed=False)
    raise typer.Exit(code=0 if report.ok else 1)


async def _run_doctor() -> None:
    from code_atlas.backends import use_backends
    from code_atlas.server.health import run_health_checks

    settings = _load_settings()
    async with use_backends(settings) as backends:
        assert backends.bus is not None
        report = await run_health_checks(settings, graph=backends.graph, bus=backends.bus)
    _print_report(report, detailed=True)
    raise typer.Exit(code=0 if report.ok else 1)


def _print_report(report: object, *, detailed: bool) -> None:
    from code_atlas.server.health import CheckStatus, HealthReport

    rpt: HealthReport = report  # ty: ignore[invalid-assignment]

    if _output.json:
        _json_output(
            {
                "ok": rpt.ok,
                "checks": [
                    {
                        "name": c.name,
                        "status": c.status.value,
                        "message": c.message,
                        "detail": c.detail,
                        "suggestion": c.suggestion,
                    }
                    for c in rpt.checks
                ],
                "elapsed_ms": round(rpt.elapsed_ms, 1),
            }
        )
        return

    if _output.quiet:
        return

    status_icon = {
        CheckStatus.OK: "[green]\u2713[/green]",
        CheckStatus.WARN: "[yellow]![/yellow]",
        CheckStatus.FAIL: "[red]\u2717[/red]",
    }

    console = _console
    for c in rpt.checks:
        icon = status_icon.get(c.status, "?")
        console.print(f"{icon} {c.name:<20} {c.message}")
        if detailed:
            if c.detail:
                console.print(f"    {c.detail}")
            if c.suggestion:
                console.print(f"    [dim]Suggestion: {c.suggestion}[/dim]")

    _echo(f"Completed in {rpt.elapsed_ms:.0f}ms")


# ---------------------------------------------------------------------------
# Watch async helper
# ---------------------------------------------------------------------------


async def _run_watch(path: str, *, debounce: float | None, max_wait: float | None, no_git_check: bool = False) -> None:
    """Async implementation of the ``atlas watch`` command."""
    from code_atlas.backends import graph_backend_label, use_backends
    from code_atlas.graph.client import EmbeddingsPresentError
    from code_atlas.indexing.daemon import DaemonManager
    from code_atlas.indexing.orchestrator import (
        EmbeddingDimensionMismatchError,
        assert_embedding_dimension_matches,
    )
    from code_atlas.settings import AtlasSettings, derive_project_name
    from code_atlas.telemetry import init_telemetry, shutdown_telemetry

    project_root, _auto_scope = _resolve_project_root(path, no_git_check=no_git_check)
    settings = AtlasSettings(project_root=project_root)
    async with AsyncExitStack() as stack:
        init_telemetry(
            settings.observability,
            role="watch",
            project=derive_project_name(settings.project_root),
            root=str(settings.project_root),
            indexing=True,
        )
        # Above the connect, not inside the finally below: init_telemetry used to sit
        # above the `try` with use_backends() in between, so an unreachable backend --
        # the failure most worth exporting -- initialised telemetry and never flushed it.
        stack.callback(shutdown_telemetry)
        if debounce is not None:
            settings.watcher.debounce_s = debounce
        if max_wait is not None:
            settings.watcher.max_wait_s = max_wait

        async with use_backends(settings) as backends:
            graph, bus = backends.graph, backends.bus
            assert bus is not None
            try:
                await graph.ping()
            except Exception as exc:
                logger.error("Cannot reach {} — {}", graph_backend_label(graph, settings), exc)
                raise typer.Exit(code=1) from exc
            logger.info("Connected to {}", graph_backend_label(graph, settings))
            # ATL-150 — before ensure_schema, not after. This path has no --reset-embeddings
            # to opt in with, and the daemon swallows the later _check_model_lock error and
            # keeps running, so without this it corrupts the indices and logs one traceback.
            try:
                await assert_embedding_dimension_matches(graph, settings)
                await graph.ensure_schema()
            except (EmbeddingDimensionMismatchError, EmbeddingsPresentError) as exc:
                logger.error(str(exc))
                raise typer.Exit(code=1) from exc

            daemon = DaemonManager()
            started = await daemon.start(settings, graph, bus, limiter=backends.limiter)  # ty: ignore[invalid-argument-type]
            if not started:
                logger.error("A reachable queue backend is required for watch mode")
                raise typer.Exit(code=1)

            try:
                await daemon.wait()
            except asyncio.CancelledError:
                pass
            finally:
                await daemon.stop()
                logger.info("Watch stopped")


# ---------------------------------------------------------------------------
# Daemon subcommands
# ---------------------------------------------------------------------------


async def _run_daemon(*, no_embed: bool = False) -> None:
    """Start the EventBus, file watcher, and all tier consumers, run until interrupted."""
    from code_atlas.backends import graph_backend_label, use_backends
    from code_atlas.graph.client import EmbeddingsPresentError
    from code_atlas.indexing.daemon import DaemonManager
    from code_atlas.indexing.orchestrator import (
        EmbeddingDimensionMismatchError,
        assert_embedding_dimension_matches,
    )
    from code_atlas.settings import derive_project_name
    from code_atlas.telemetry import init_telemetry, shutdown_telemetry

    settings = _load_settings()
    if no_embed:
        settings.embeddings.enabled = False
    async with AsyncExitStack() as stack:
        init_telemetry(
            settings.observability,
            role="daemon",
            project=derive_project_name(settings.project_root),
            root=str(settings.project_root),
            indexing=True,
        )
        # Above the connect for the same reason as _run_watch: an unreachable backend
        # used to initialise telemetry and never flush it.
        stack.callback(shutdown_telemetry)

        async with use_backends(settings) as backends:
            graph, bus = backends.graph, backends.bus
            assert bus is not None
            try:
                await graph.ping()
            except Exception as exc:
                logger.error("Cannot reach {} — {}", graph_backend_label(graph, settings), exc)
                raise typer.Exit(code=1) from exc
            logger.info("Connected to {}", graph_backend_label(graph, settings))
            # ATL-150 — before ensure_schema, not after. This path has no --reset-embeddings
            # to opt in with, and the daemon swallows the later _check_model_lock error and
            # keeps running, so without this it corrupts the indices and logs one traceback.
            try:
                await assert_embedding_dimension_matches(graph, settings)
                await graph.ensure_schema()
            except (EmbeddingDimensionMismatchError, EmbeddingsPresentError) as exc:
                logger.error(str(exc))
                raise typer.Exit(code=1) from exc

            daemon = DaemonManager()
            started = await daemon.start(
                settings,
                graph,  # ty: ignore[invalid-argument-type]
                bus,  # ty: ignore[invalid-argument-type]
                limiter=backends.limiter,
                include_watcher=True,
            )
            if not started:
                logger.error("A reachable queue backend is required for daemon mode")
                raise typer.Exit(code=1)

            try:
                await daemon.wait()
            except asyncio.CancelledError:
                pass
            finally:
                await daemon.stop()
                logger.info("Daemon stopped")


def _hooks_settings_path(scope: str) -> Path:
    if scope == "user":
        return Path.home() / ".claude" / "settings.json"
    if scope == "local":
        from code_atlas.settings import find_git_root

        root = find_git_root()
        if root is None:
            logger.error("--scope local needs a git repository")
            raise typer.Exit(code=1)
        return root / ".claude" / "settings.local.json"
    logger.error("Unknown scope {!r}: use 'user' or 'local'", scope)
    raise typer.Exit(code=1)


_HOOKS_SCOPE_HELP = (
    "'user' (~/.claude/settings.json, every project) or 'local' (.claude/settings.local.json in this repo). "
    "There is no committed 'project' scope: the command pins a path on this machine."
)


@hooks_app.command("install")
def hooks_install(
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Also deny the first graph-answerable symbol search, and the first exploration subagent or "
        "workflow, per agent that has not used code-atlas yet. Each fires once, then allows.",
    ),
    scope: str = typer.Option("user", "--scope", help=_HOOKS_SCOPE_HELP),
    python: str | None = typer.Option(
        None,
        "--python",
        help="Run the hooks as `<python> -m code_atlas.hooks` under this interpreter. Default: the code-atlas "
        "uv tool install's `atlas-hook` when there is one, else the interpreter running this command.",
    ),
) -> None:
    """Install (or replace) the code-atlas hooks in a Claude Code settings file."""
    from code_atlas import hooks

    path = _hooks_settings_path(scope)
    launcher, why = hooks.hook_launcher(python)
    config = hooks.hook_config(strict=strict, launcher=launcher)
    try:
        hooks.write_settings(path, config)
    except ValueError as exc:
        logger.error("{}", exc)
        raise typer.Exit(code=1) from None
    typer.echo(f"Installed code-atlas hooks ({', '.join(config)}) in {path}{' -- strict' if strict else ''}.")
    typer.echo(f"They run as {launcher} ({why}).")
    if why.endswith("development venv"):
        typer.echo(
            "Warning: every Claude Code session will now depend on this venv, which `uv sync` rewrites. "
            "Install the tool (`uv tool install code-atlas-mcp`) and re-run, or pass --python."
        )
    typer.echo("They take effect in new Claude Code sessions.")


@hooks_app.command("uninstall")
def hooks_uninstall(scope: str = typer.Option("user", "--scope", help=_HOOKS_SCOPE_HELP)) -> None:
    """Remove every code-atlas hook from a Claude Code settings file, leaving other hooks alone."""
    from code_atlas import hooks

    path = _hooks_settings_path(scope)
    if not path.exists():
        typer.echo(f"{path} does not exist; nothing to remove.")
        return
    try:
        hooks.write_settings(path, None)
    except ValueError as exc:
        logger.error("{}", exc)
        raise typer.Exit(code=1) from None
    typer.echo(f"Removed code-atlas hooks from {path}.")


@daemon_app.command("start")
def daemon_start(
    foreground: bool = typer.Option(True, "--foreground/--background", help="Run in foreground (Ctrl+C to stop)."),
    no_embed: bool = typer.Option(False, "--no-embed", help="Disable embeddings (lightweight mode)."),
) -> None:
    """Start the indexing daemon (file watcher + tier consumers)."""
    if not foreground:
        logger.error("Background mode not yet implemented — use --foreground")
        raise typer.Exit(code=1)

    logger.info("Starting Code Atlas daemon (foreground)")
    try:
        asyncio.run(_run_daemon(no_embed=no_embed))
    except KeyboardInterrupt:
        logger.info("Interrupted — shutting down")


if __name__ == "__main__":
    app()
