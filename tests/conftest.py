import pytest


@pytest.fixture(autouse=True)
def fresh_renders(monkeypatch):
    """Exercise projection on every test run. Cache tests enable their own scope."""
    monkeypatch.setenv("SVG_CACHE_DIR", "off")
