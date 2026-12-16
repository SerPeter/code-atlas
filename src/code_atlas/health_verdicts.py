"""What a health probe's result means, and what to do about it.

Shared by ``atlas health`` (:mod:`code_atlas.server.health`) and the Claude Code session-start
hook (:mod:`code_atlas.hooks`), so the two can differ in how they reach a backend -- a client
ping against a bare TCP connect -- but never in what they conclude or which fix they name.

Standard library only, on purpose: the hook imports this on every session start, and the
modules ``atlas health`` probes with cost seconds to import.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from code_atlas.settings import EmbeddingSettings

MEMGRAPH_FIX = "docker compose up -d memgraph"
VALKEY_FIX = "docker compose up -d valkey"


class CheckStatus(StrEnum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class CheckResult:
    """Result of a single health check."""

    name: str
    status: CheckStatus
    message: str
    detail: str = ""
    suggestion: str = ""


def memgraph_verdict(
    addr: str, *, reachable: bool, embedded: bool = False, chosen: bool = False, detail: str = ""
) -> CheckResult:
    """The graph backend, honestly naming which engine answered.

    *embedded* means the SQLite graph is the one in use; *chosen* that the config declared it.
    Only an embedded graph nobody chose warns: an undeclared backend falls back to SQLite
    whenever Memgraph is unreachable, so on a machine without Docker running that is the
    *default* outcome, and ADR-0015 calls SQLite explicitly not a parity replacement (ATL-112).
    A repository that declares SQLite asked for exactly what it got.
    """
    name = "memgraph"
    backend = "SQLite (embedded)" if embedded else f"Memgraph ({addr})"
    if not reachable:
        return CheckResult(name, CheckStatus.FAIL, f"Unreachable — {backend}", detail=detail, suggestion=MEMGRAPH_FIX)
    if embedded and not chosen:
        return CheckResult(
            name,
            CheckStatus.WARN,
            f"Connected — {backend}, NOT Memgraph",
            detail=(
                "The embedded fallback is active. Community detection is unavailable and "
                "some analyses differ from Memgraph; see the README."
            ),
            suggestion=f"Start Memgraph ({addr}) with: {MEMGRAPH_FIX}",
        )
    return CheckResult(name, CheckStatus.OK, f"Connected — {backend}")


def valkey_verdict(
    addr: str,
    *,
    reachable: bool,
    embedded: bool = False,
    chosen: bool = False,
    postgres: str | None = None,
    detail: str = "",
) -> CheckResult:
    """The event queue, on the same terms as :func:`memgraph_verdict`.

    A queue that is down is a WARN, not a FAIL: every query still answers, but the index stops
    following edits -- which is the part worth saying. *postgres* is the address of a
    ``[backend.queue.postgres]`` queue (ADR-0056); Postgres is only ever declared, never a fallback.
    """
    name = "valkey"
    if postgres is not None:
        backend, waits_for, fix = (
            f"Postgres ({postgres})",
            "Postgres is reachable",
            "Check [backend.queue.postgres] and that the Postgres server is running.",
        )
    elif embedded:
        backend, waits_for, fix = "SQLite (embedded)", "the embedded queue is available", VALKEY_FIX
    else:
        backend, waits_for, fix = f"Valkey ({addr})", "Valkey is reachable", VALKEY_FIX
    if not reachable:
        stalled = f"auto-indexing disabled — file changes will NOT be indexed until {waits_for}"
        return CheckResult(
            name, CheckStatus.WARN, f"Unreachable — {backend} — {stalled}", detail=detail, suggestion=fix
        )
    if embedded and not chosen:
        return CheckResult(
            name,
            CheckStatus.WARN,
            f"Connected — {backend}, NOT Valkey",
            detail="Blocking reads are emulated by polling; throughput is lower than the Valkey path.",
            suggestion=f"Start Valkey ({addr}) with: {VALKEY_FIX}",
        )
    return CheckResult(name, CheckStatus.OK, f"Connected — {backend}")


VALKEY_MEMORY_WARN = 0.80
VALKEY_MEMORY_FAIL = 0.95


def valkey_memory_verdict(addr: str, *, used: int, maxmemory: int, policy: str = "") -> CheckResult | None:
    """Valkey's memory against its ``maxmemory``; None when there is no limit to measure against.

    Worth its own check because a full Valkey is silent everywhere else: it still answers
    PING, so the queue reads as connected, while under ``noeviction`` it refuses every write.
    That took the indexer lease, every catch-up and every consumer down with it for 8 days,
    for every project sharing the instance, before anyone noticed.
    """
    if maxmemory <= 0:
        return None
    name = "valkey_memory"
    share = used / maxmemory
    message = f"{share:.0%} of maxmemory ({used / 2**20:.0f} of {maxmemory / 2**20:.0f} MiB) — Valkey ({addr})"
    if share < VALKEY_MEMORY_WARN:
        return CheckResult(name, CheckStatus.OK, message)
    detail = (
        f"maxmemory-policy {policy or 'unknown'}. Once full, Valkey refuses writes: the indexer lease "
        "cannot be taken or renewed, catch-up cannot publish and consumers cannot ack -- indexing stops "
        "for every project on this instance, while queries keep answering."
    )
    suggestion = (
        "Free it: run 'atlas project rm <name>' for projects nobody uses (an indexer restart also sweeps "
        "queues of projects no longer in the graph), find large keys with 'valkey-cli --bigkeys', "
        "or raise maxmemory."
    )
    status = CheckStatus.FAIL if share >= VALKEY_MEMORY_FAIL else CheckStatus.WARN
    return CheckResult(name, status, message, detail=detail, suggestion=suggestion)


MEMGRAPH_MEMORY_WARN = 0.80
MEMGRAPH_MEMORY_FAIL = 0.90


def memgraph_memory_verdict(
    addr: str, *, tracked: int, limit: int | None, vector_index: int | None = None
) -> CheckResult | None:
    """Memgraph's tracked memory against its ``--memory-limit``; None when there is no limit.

    Like :func:`valkey_memory_verdict`, worth its own check because a nearly full Memgraph is
    silent everywhere else: it still answers a ping, so the graph reads as connected. Production
    sat at 91% of its limit reporting healthy, then crashed at it -- which is why FAIL starts at
    90% here rather than Valkey's 95%. *tracked* is Memgraph's ``memory_tracked``, the figure the
    limit is enforced against; *vector_index* is the part of it held by vector indices.
    """
    if limit is None or limit <= 0:
        return None
    name = "memgraph_memory"
    share = tracked / limit
    # Rounded down: 89.95% must not print as 90% under a WARN, when FAIL starts at 90%.
    message = (
        f"{int(share * 100)}% of memory limit ({tracked / 2**20:.0f} of {limit / 2**20:.0f} MiB) — Memgraph ({addr})"
    )
    vectors = (
        f"Vector indices hold {vector_index / 2**20:.0f} MiB of that; Memgraph only gives vector memory back "
        "after a restart or an index rebuild."
        if vector_index is not None
        else ""
    )
    if share < MEMGRAPH_MEMORY_WARN:
        return CheckResult(name, CheckStatus.OK, message, detail=vectors)
    detail = (
        "At the limit Memgraph refuses allocations: queries and writes abort, so indexing stops for every "
        "project on this instance. " + vectors
    ).strip()
    # Prune deletes in small batches, so it needs no headroom of its own; at FAIL the indexers'
    # writes are what can still cross the limit while it runs.
    prune = "'atlas project prune' lists stale worktree and leftover projects; '--yes' removes them in small batches."
    restart = "Removing a project does not lower vector index memory; only a Memgraph restart gives that back."
    if share >= MEMGRAPH_MEMORY_FAIL:
        status = CheckStatus.FAIL
        suggestion = f"Pause the indexers, then free memory: {prune} {restart}"
    else:
        status = CheckStatus.WARN
        suggestion = f"Free it while there is headroom: {prune} {restart}"
    return CheckResult(name, status, message, detail=detail, suggestion=suggestion)


def schema_verdict(stored: int | None, current: int, *, error: str = "") -> CheckResult:
    """The graph's schema version against the one this install writes."""
    name = "schema"
    if error:
        return CheckResult(name, CheckStatus.FAIL, "Cannot read schema version", detail=error)
    if stored is None:
        return CheckResult(
            name,
            CheckStatus.WARN,
            "No schema version found",
            detail="Database may be empty.",
            suggestion="Run 'atlas index' to initialize the schema.",
        )
    if stored == current:
        return CheckResult(name, CheckStatus.OK, f"Version {stored} (current)")
    if stored < current:
        return CheckResult(
            name,
            CheckStatus.WARN,
            f"Version {stored} (expected {current})",
            detail="Schema is outdated.",
            suggestion="Run 'atlas index' to migrate the schema.",
        )
    return CheckResult(
        name,
        CheckStatus.FAIL,
        f"Version {stored} > code {current}",
        detail="Database schema is newer than the installed code.",
        suggestion="Update your Code Atlas installation.",
    )


def embeddings_verdict(
    settings: EmbeddingSettings, *, ok: bool | None, detail: str = "", timed_out: bool = False
) -> CheckResult:
    """The embedding provider: config, model and credentials, proven by one real embedding call.

    *ok* is None when there is no client to ask. A provider that does not answer is a WARN:
    graph and keyword search still work, vector search and new embeddings do not. *timed_out*
    is kept apart from a refusal: a first call in a fresh process can outlast the check while the
    key is fine, and telling someone to check a working key sends them the wrong way.
    """
    name = "embeddings"
    if not settings.enabled:
        return CheckResult(name, CheckStatus.OK, "Disabled (lightweight mode)")
    if settings.provider == "tei":
        info, fix = f"tei @ {settings.base_url}", "docker compose --profile tei up -d"
    elif settings.provider == "ollama":
        info, fix = f"ollama @ {settings.base_url}", f"Start Ollama and pull the model: ollama pull {settings.model}"
    else:
        info = f"{settings.provider} ({settings.model})"
        fix = "Check the provider API key (e.g. OPENAI_API_KEY) is set where atlas runs, and network connectivity."
    if ok is None:
        return CheckResult(name, CheckStatus.WARN, f"No client ({info})", suggestion="Check embedding settings.")
    if ok:
        return CheckResult(name, CheckStatus.OK, f"Responding ({info})")
    if timed_out:
        return CheckResult(
            name,
            CheckStatus.WARN,
            f"No answer within the check timeout ({info})",
            detail="Slow, not proven broken: config and credentials were not rejected.",
            suggestion="Raise [health] check_timeout_s if the provider is merely slow; otherwise check connectivity.",
        )
    return CheckResult(name, CheckStatus.WARN, f"Unreachable ({info})", detail=detail, suggestion=fix)
