"""Shared helpers for the ADR-0057 overlay tests.

``overlay_enabled`` opens the rollout gate (``orchestrator._OVERLAY_ENABLED``) for one test.
It is the only way a test reaches an ``overlay`` or ``wait`` verdict, and it goes when the
gate does (plan §1: PR12 deletes the constant, the conjunct and this fixture). A
module-scoped world cannot take a function-scoped fixture: apply the same ``setattr``
inside its own ``pytest.MonkeyPatch.context()``.

Import the fixture into the test module that uses it: ``from tests.support.overlay_world
import overlay_enabled``.
"""

from __future__ import annotations

import pytest

from code_atlas.indexing import orchestrator


@pytest.fixture
def overlay_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orchestrator, "_OVERLAY_ENABLED", True)
