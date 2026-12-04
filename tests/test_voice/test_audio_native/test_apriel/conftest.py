"""Keep Apriel's offline tests independent of local endpoint credentials."""

import os

import pytest


@pytest.fixture(autouse=True)
def clear_apriel_environment(monkeypatch: pytest.MonkeyPatch):
    """Each test must explicitly supply its own dummy Apriel settings."""
    for name in list(os.environ):
        if name.startswith("APRIEL_"):
            monkeypatch.delenv(name)
