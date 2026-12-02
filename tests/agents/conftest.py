import pytest
from config import settings


@pytest.fixture(autouse=True)
def _fixed_repo(monkeypatch):
    """The tests use a fake repo, whatever the developer has in .env."""
    monkeypatch.setattr(settings, "AGENT_PR_REPO", "acme/demo")
