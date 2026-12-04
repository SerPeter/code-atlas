"""The MCP server behind a real SDK client, on both protocol generations.

`test_mcp.py` calls tool functions directly and mocks `list_roots`, so it stays green when the
protocol underneath changes: on 2026-07-28 a server cannot ask a client anything, and a mocked
session still answers. These go through the handshake, on the embedded backend.
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Any

import pytest
from mcp import Client, MCPDeprecationWarning
from mcp_types import ListRootsResult, Root, TextContent

from code_atlas import __version__
from code_atlas.server import mcp as mcp_module
from code_atlas.settings import AtlasSettings, BackendSettings, EmbeddingSettings

if TYPE_CHECKING:
    from pathlib import Path

    from code_atlas.server.mcp import AppContext

MODERN, LEGACY = "2026-07-28", "legacy"


def _repo(path: Path) -> Path:
    (path / ".git").mkdir(parents=True)
    return path.resolve()


@pytest.fixture
def launch(tmp_path) -> Path:
    return _repo(tmp_path / "launch")


@pytest.fixture
def other(tmp_path) -> Path:
    return _repo(tmp_path / "other")


@pytest.fixture
def make_server(launch, monkeypatch):
    for key in [k for k in os.environ if k.startswith("ATLAS_")]:
        monkeypatch.delenv(key)
    # Run from inside Claude Code, the hooks' record of that session would be found and followed.
    monkeypatch.setattr(mcp_module, "read_session_cwd", lambda **_: None)
    settings = AtlasSettings(
        project_root=launch,
        backend=BackendSettings.model_validate({"graph": {"sqlite": {}}, "queue": {"sqlite": {}}}),
        embeddings=EmbeddingSettings(enabled=False),
    )
    return lambda **options: mcp_module.create_mcp_server(settings, catchup=False, auto_index=False, **options)


@pytest.fixture
def server(make_server):
    return make_server()


@pytest.fixture
def served(monkeypatch) -> list[AppContext]:
    """Every AppContext a tool call resolved, newest last."""
    seen: list[AppContext] = []
    ensure_root = mcp_module._ensure_root

    async def spy(ctx, **kwargs):
        seen.append(await ensure_root(ctx, **kwargs))
        return seen[-1]

    monkeypatch.setattr(mcp_module, "_ensure_root", spy)
    return seen


def _advertise(*roots: Path):
    """A roots callback answering with *roots*."""

    async def callback(_ctx) -> ListRootsResult:
        return ListRootsResult(roots=[Root(uri=r.as_uri()) for r in roots])

    return callback


@pytest.mark.parametrize("mode", [MODERN, LEGACY])
async def test_tools_list_and_call(server, mode):
    async with Client(server, mode=mode) as client:
        assert (client.protocol_version == MODERN) is (mode == MODERN)
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert "name" in tools["get_node"].input_schema["properties"]
        assert "ctx" not in tools["get_node"].input_schema["properties"]
        assert "find_communities" not in tools  # removed in the lifespan, before any request

        result = await client.call_tool("index_status", {})
        assert not result.is_error
        assert result.structured_content is not None
        assert "schema_version" in result.structured_content


async def test_the_server_reports_its_own_version(server):
    async with Client(server, mode=LEGACY) as client:
        assert client.server_info is not None
        assert client.server_info.version == __version__


async def test_an_older_client_s_root_is_followed(server, served, other):
    async with Client(server, mode=LEGACY, list_roots_callback=_advertise(other)) as client:
        await client.call_tool("index_status", {})
        assert served[-1].settings.project_root.resolve() == other


async def test_the_new_protocol_stays_on_the_launch_root(server, served, launch, other):
    async with Client(server, mode="auto", list_roots_callback=_advertise(other)) as client:
        assert client.protocol_version == MODERN
        result = await client.call_tool("index_status", {})
        assert not result.is_error
        assert served[-1].settings.project_root.resolve() == launch


async def test_roots_list_changed_is_followed(server, served, launch, other):
    roots = [launch]

    async def callback(context) -> ListRootsResult:
        return ListRootsResult(roots=[Root(uri=roots[0].as_uri())])

    async with Client(server, mode=LEGACY, list_roots_callback=callback) as client:
        await client.call_tool("index_status", {})
        assert served[-1].settings.project_root.resolve() == launch

        roots[0] = other
        with pytest.warns(MCPDeprecationWarning):
            await client.send_roots_list_changed()  # ty: ignore[deprecated]
        await client.call_tool("index_status", {})
        assert served[-1].settings.project_root.resolve() == other


async def test_the_hooks_record_outranks_roots(server, served, launch, other, monkeypatch):
    monkeypatch.setattr(mcp_module, "read_session_cwd", lambda **_: launch)
    async with Client(server, mode=LEGACY, list_roots_callback=_advertise(other)) as client:
        await client.call_tool("index_status", {})
        assert served[-1].settings.project_root.resolve() == launch


@pytest.mark.parametrize("mode", [MODERN, LEGACY])
async def test_a_crash_tells_the_agent_what_went_wrong(server, mode, monkeypatch):
    """The SDK masks any exception but ToolError down to "Error executing tool X"."""

    async def broken(*_args, **_kwargs):
        msg = "cannot reach the graph at localhost:7687"
        raise ConnectionError(msg)

    monkeypatch.setattr(mcp_module, "_ensure_root", broken)
    async with Client(server, mode=mode) as client:
        result = await client.call_tool("index_status", {})
    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert "localhost:7687" in result.content[0].text


@pytest.mark.parametrize("mode", [MODERN, LEGACY])
async def test_an_answer_that_is_not_json_says_so(server, mode):
    """The SDK converts the answer after the tool returns, and masks a failure there too."""

    @server.tool()
    async def odd() -> dict[str, Any]:
        return {"value": bytes([0xFF])}

    async with Client(server, mode=mode) as client:
        result = await client.call_tool("odd", {})
    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert "utf-8" in result.content[0].text


async def test_a_shared_server_follows_nobody(make_server, served, launch, other, monkeypatch):
    """Over HTTP one client's session or roots would move the project under the others."""
    monkeypatch.setattr(mcp_module, "read_session_cwd", lambda **_: other)
    monkeypatch.setattr(mcp_module, "_same_repository", lambda *_: True)
    monkeypatch.setattr(mcp_module, "_FOLLOW_POLL_S", 0.01)
    async with Client(make_server(shared=True), mode=LEGACY, list_roots_callback=_advertise(other)) as client:
        await client.call_tool("index_status", {})
        await asyncio.sleep(0.1)  # several polls, had there been a poller
        assert served[-1].settings.project_root.resolve() == launch
