"""Integration tests for monorepo indexing (require Memgraph + Valkey)."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from code_atlas.search.ratelimit import unpaced
from tests.conftest import NO_EMBED, TEST_DRAIN_TIMEOUT_S

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write(root: Path, rel_path: str, content: str = "") -> Path:
    """Write a file at root/rel_path, creating parent dirs."""
    p = root / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def _git(cwd, *args):
    """Run a git command in cwd."""
    subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestIndexMonorepoIntegration:
    @pytest.fixture
    def monorepo_dir(self, tmp_path):
        """Create a minimal monorepo with two sub-projects that import each other."""
        # services/auth
        _write(tmp_path, "services/auth/pyproject.toml", '[project]\nname = "auth"\n')
        _write(tmp_path, "services/auth/auth/__init__.py", "")
        _write(
            tmp_path,
            "services/auth/auth/service.py",
            "from shared import utils\n\ndef authenticate():\n    return utils.validate()\n",
        )

        # libs/shared
        _write(tmp_path, "libs/shared/pyproject.toml", '[project]\nname = "shared"\n')
        _write(tmp_path, "libs/shared/shared/__init__.py", "")
        _write(
            tmp_path,
            "libs/shared/shared/utils.py",
            "def validate():\n    return True\n",
        )

        # Root-level file (not in any sub-project)
        _write(tmp_path, "README.md", "# Monorepo\n")

        return tmp_path

    async def test_detect_and_index_monorepo(self, monorepo_dir, graph_client, event_bus):
        """Full monorepo index: detects sub-projects, creates Project nodes, indexes entities."""
        from code_atlas.indexing.orchestrator import index_monorepo
        from code_atlas.schema import NodeLabel
        from code_atlas.settings import AtlasSettings

        settings = AtlasSettings(project_root=monorepo_dir, embeddings=NO_EMBED)
        await graph_client.ensure_schema()

        results = await index_monorepo(
            settings, graph_client, event_bus, drain_timeout_s=TEST_DRAIN_TIMEOUT_S, limiter=unpaced()
        )

        # Should have indexed at least the two sub-projects
        assert len(results) >= 2

        # Check Project nodes exist with prefixed names
        root_name = monorepo_dir.resolve().name
        projects = await graph_client.execute(f"MATCH (p:{NodeLabel.PROJECT}) RETURN p.name AS name")
        project_names = {p["name"] for p in projects}
        assert f"{root_name}/auth" in project_names
        assert f"{root_name}/shared" in project_names

    async def test_scoped_monorepo_index(self, monorepo_dir, graph_client, event_bus):
        """Scoping to specific sub-projects only indexes those."""
        from code_atlas.indexing.orchestrator import index_monorepo
        from code_atlas.schema import NodeLabel
        from code_atlas.settings import AtlasSettings

        settings = AtlasSettings(project_root=monorepo_dir, embeddings=NO_EMBED)
        await graph_client.ensure_schema()

        await index_monorepo(
            settings,
            graph_client,
            event_bus,
            scope_projects=["auth"],
            drain_timeout_s=TEST_DRAIN_TIMEOUT_S,
            limiter=unpaced(),
        )

        # Should only have indexed auth (prefixed) + possibly root
        root_name = monorepo_dir.resolve().name
        projects = await graph_client.execute(f"MATCH (p:{NodeLabel.PROJECT}) RETURN p.name AS name")
        project_names = {p["name"] for p in projects}
        assert f"{root_name}/auth" in project_names

    async def test_delta_reindex_picks_up_modified_sub_project_file(self, monorepo_dir, graph_client, event_bus):
        """S4: a sub-project's delta run must see git-diff paths relative to ITS root.

        Before the ``git diff --relative`` fix, git printed monorepo-root-relative
        paths that never intersected the sub-project's file set: the delta run
        published 0 events (delta_files_modified == 0), git_hash still advanced,
        and the modified entity never reached the graph.
        """
        from code_atlas.indexing.orchestrator import index_monorepo
        from code_atlas.schema import NodeLabel
        from code_atlas.settings import AtlasSettings

        # Pad libs/shared so 1 modified file / 6 files stays under delta_threshold=0.3
        for i in range(4):
            _write(monorepo_dir, f"libs/shared/shared/pad_{i}.py", f"PAD_{i} = {i}\n")

        _git(monorepo_dir, "init")
        _git(monorepo_dir, "config", "user.email", "test@test.com")
        _git(monorepo_dir, "config", "user.name", "Test")
        _git(monorepo_dir, "add", ".")
        _git(monorepo_dir, "commit", "-m", "initial")

        settings = AtlasSettings(project_root=monorepo_dir, embeddings=NO_EMBED)
        await graph_client.ensure_schema()
        await index_monorepo(settings, graph_client, event_bus, drain_timeout_s=TEST_DRAIN_TIMEOUT_S, limiter=unpaced())

        # Modify one file in the shared sub-project and commit
        _write(monorepo_dir, "libs/shared/shared/utils.py", "def validate_v2():\n    return False\n")
        _git(monorepo_dir, "add", ".")
        _git(monorepo_dir, "commit", "-m", "modify shared utils")

        await index_monorepo(settings, graph_client, event_bus, drain_timeout_s=TEST_DRAIN_TIMEOUT_S, limiter=unpaced())

        root_name = monorepo_dir.resolve().name
        shared = f"{root_name}/shared"
        projects = await graph_client.execute(
            f"MATCH (p:{NodeLabel.PROJECT} {{name: $n}}) RETURN p.index_mode AS mode, p.delta_files_modified AS dfm",
            {"n": shared},
        )
        assert len(projects) == 1
        assert projects[0]["mode"] == "delta"
        assert projects[0]["dfm"] == 1

        callables = await graph_client.execute(
            f"MATCH (c:{NodeLabel.CALLABLE} {{project_name: $p, name: 'validate_v2'}}) RETURN c.uid AS uid",
            {"p": shared},
        )
        assert len(callables) == 1
        assert callables[0]["uid"].startswith(f"{shared}:")


# ---------------------------------------------------------------------------
# Analyses cover a directory (ADR-0057, PR #58)
# ---------------------------------------------------------------------------

# One `lonely` per project at the same relative path: the root's src/x.py and auth's
# services/auth/src/x.py share the qualified name ``x`` (``src/`` is a source root), and each
# has a caller module so both sit in a community. Every function here but ``issue``,
# ``root_x`` and ``sub_x`` is uncalled, so each is a dead-code candidate.
_ANALYSED_MONOREPO = {
    "services/auth/pyproject.toml": '[project]\nname = "auth"\n',
    "services/auth/auth/__init__.py": "",
    "services/auth/auth/service.py": (
        "from auth.tokens import issue\n\n\ndef authenticate():\n    return issue()\n\n\n"
        "def auth_unused():\n    return 0\n"
    ),
    "services/auth/auth/tokens.py": "def issue():\n    return 1\n",
    "services/auth/src/__init__.py": "",
    "services/auth/src/x.py": "def sub_x():\n    return 2\n\n\ndef lonely():\n    return 2\n",
    "services/auth/src/z.py": "from src.x import sub_x\n\n\ndef sub_z():\n    return sub_x()\n",
    "src/__init__.py": "",
    "src/x.py": "def root_x():\n    return 3\n\n\ndef lonely():\n    return 4\n",
    "src/y.py": "from src.x import root_x\n\n\ndef root_y():\n    return root_x()\n",
}


class TestAnalysisCoversADirectory:
    """An analysis covers the named project's directory, narrowed by ``path``: a monorepo root
    reads its sub-projects too, shown under their directory, and ``path`` into a sub-project's
    directory reads what naming the sub-project reads."""

    @pytest.fixture
    async def mono(self, tmp_path, graph_client, event_bus, settings, monkeypatch):
        from code_atlas.indexing.orchestrator import index_monorepo
        from code_atlas.search.embeddings import EmbedClient
        from code_atlas.server import mcp
        from code_atlas.settings import AtlasSettings

        root = tmp_path / "mono"
        for rel, content in _ANALYSED_MONOREPO.items():
            _write(root, rel, content)
        await graph_client.ensure_schema()
        await index_monorepo(
            AtlasSettings(project_root=root, embeddings=NO_EMBED),
            graph_client,
            event_bus,
            drain_timeout_s=TEST_DRAIN_TIMEOUT_S,
            limiter=unpaced(),
        )
        name = root.resolve().name

        async def served(_app):
            return name

        monkeypatch.setattr(mcp, "_served_project", served)
        embed = EmbedClient(settings.embeddings, limiter=unpaced())
        app = mcp.AppContext(graph=graph_client, bus=event_bus, settings=settings, embed=embed, limiter=unpaced())
        return name, app

    @staticmethod
    async def _dead(app, **kwargs) -> set[tuple[str, str]]:
        from tests.unit.server.test_mcp import _invoke_tool

        result = await _invoke_tool(app, "find_dead_code", exclude_tests=False, limit=200, **kwargs)
        assert "error" not in result, result
        return {(r["qualified_name"], r["file_path"]) for r in result["dead_code"]}

    async def test_the_root_reads_its_sub_projects_under_their_directory(self, mono, graph_client):
        from tests.unit.server.test_mcp import _invoke_tool

        name, app = mono
        dead = await self._dead(app)
        assert ("auth.service.auth_unused", "services/auth/auth/service.py") in dead
        assert ("y.root_y", "src/y.py") in dead
        # Naming the root is the same as the session default.
        assert await self._dead(app, project=name) == dead
        structure = await _invoke_tool(app, "analyze_repo", analysis="structure")
        (count,) = await graph_client.execute(
            "MATCH (c:Callable) WHERE c.project_name IN $ps RETURN count(c) AS n", {"ps": [name, f"{name}/auth"]}
        )
        (root_only,) = await graph_client.execute(
            "MATCH (c:Callable {project_name: $p}) RETURN count(c) AS n", {"p": name}
        )
        assert count["n"] > root_only["n"] > 0
        assert structure["label_counts"]["Callable"] == count["n"]

    async def test_a_path_into_a_sub_project_reads_what_naming_it_reads(self, mono):
        name, app = mono
        prefix = "services/auth/"
        named = await self._dead(app, project=f"{name}/auth")
        assert ("auth.service.auth_unused", "auth/service.py") in named
        under = await self._dead(app, path="services/auth")
        assert under == {(qn, prefix + path) for qn, path in named}
        # Deeper: a path inside the sub-project, and its form relative to the sub-project.
        deeper = await self._dead(app, path="services/auth/auth")
        assert deeper == {
            (qn, prefix + path) for qn, path in await self._dead(app, project=f"{name}/auth", path="auth")
        }
        assert {qn for qn, _path in deeper} == {"auth.service.auth_unused", "auth.service.authenticate"}
        # A raw prefix, as everywhere else: services/au reaches the sub-project's files.
        assert await self._dead(app, path="services/au") == under
        # Windows separators and a leading ./ name the same directory.
        assert await self._dead(app, path=".\\services\\auth") == under

    async def test_same_named_modules_of_root_and_sub_project_stay_apart(self, mono, graph_client):
        from code_atlas.server.web.services import MapViewService
        from tests.unit.server.test_mcp import _invoke_tool

        name, app = mono
        both = {("x.lonely", "src/x.py"), ("x.lonely", "services/auth/src/x.py")}
        assert both <= await self._dead(app)
        uids = {
            r["uid"]
            for r in await graph_client.execute(
                "MATCH (m:Module {qualified_name: 'x'}) WHERE m.project_name IN $ps RETURN m.uid AS uid",
                {"ps": [name, f"{name}/auth"]},
            )
        }
        assert len(uids) == 2
        communities = await _invoke_tool(app, "find_communities")
        assert "error" not in communities, communities
        members = [m for c in communities["communities"] for m in c["members"]]
        shown = {(m["uid"], m["file_path"]) for m in members if m["qualified_name"] == "x"}
        assert {path for _uid, path in shown} == {"src/x.py", "services/auth/src/x.py"}
        assert {uid for uid, _path in shown} == uids
        payload = await MapViewService(graph_client, name).map(show_noncode=True)
        assert not payload.unavailable, payload.unavailable
        mapped = [n for n in payload.nodes if n.path.endswith("src/x.py")]
        assert sorted(n.path for n in mapped) == ["services/auth/src/x.py", "src/x.py"]
        assert len({n.id for n in mapped}) == 2
