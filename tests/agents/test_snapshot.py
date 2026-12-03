"""Snapshot download: safe extraction, caching by commit, and graceful fallback."""

import io
import zipfile

import pytest
from langraph import repo_snapshot
from langraph.github_api import GitHubClient
from langraph.repo_snapshot import extract_zip, prepare_workspace


def make_zip(files: dict[str, str], top="owner-repo-abc1234/") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(top + name, text)
    return buf.getvalue()


def test_extract_drops_the_top_level_folder(tmp_path):
    n = extract_zip(make_zip({"a.py": "1", "frontend/src/index.css": "css"}), tmp_path / "snap")
    assert n == 2
    assert (tmp_path / "snap" / "a.py").read_text() == "1"
    assert (tmp_path / "snap" / "frontend/src/index.css").read_text() == "css"
    assert not (tmp_path / "snap.tmp").exists()


def test_extract_rejects_path_traversal(tmp_path):
    evil = make_zip({"../../escaped.txt": "x"})
    with pytest.raises(ValueError, match="unsafe"):
        extract_zip(evil, tmp_path / "snap")
    assert not (tmp_path / "escaped.txt").exists() and not (tmp_path / "snap").exists()


def test_extract_skips_symlinks(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        info = zipfile.ZipInfo("owner-repo-abc/link")
        info.external_attr = 0o120777 << 16
        z.writestr(info, "/etc/passwd")
        z.writestr("owner-repo-abc/real.txt", "ok")
    assert extract_zip(buf.getvalue(), tmp_path / "snap") == 1
    assert not (tmp_path / "snap" / "link").exists()


def test_extract_enforces_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(repo_snapshot, "MAX_FILES", 1)
    with pytest.raises(ValueError, match="too large"):
        extract_zip(make_zip({"a": "1", "b": "2"}), tmp_path / "snap")


@pytest.mark.asyncio
async def test_falls_back_to_local_without_a_token(tmp_path, monkeypatch):
    monkeypatch.setattr(repo_snapshot.settings, "GITHUB_PERSONAL_ACCESS_TOKEN", "")
    monkeypatch.setattr(repo_snapshot.settings, "AGENT_WORKSPACE", tmp_path)
    assert await prepare_workspace() == (tmp_path, "local checkout")


@pytest.mark.asyncio
async def test_falls_back_to_local_when_github_fails(tmp_path, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(repo_snapshot.settings, "GITHUB_PERSONAL_ACCESS_TOKEN", "t")
    monkeypatch.setattr(repo_snapshot.settings, "AGENT_SNAPSHOT_DIR", tmp_path / "cache")
    monkeypatch.setattr(repo_snapshot.settings, "AGENT_WORKSPACE", tmp_path)
    monkeypatch.setattr(GitHubClient, "head_sha", boom)
    assert await prepare_workspace() == (tmp_path, "local checkout")


@pytest.mark.asyncio
async def test_a_cached_snapshot_is_reused_without_downloading(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    dest = cache / "acme__demo__abcdef123456"
    dest.mkdir(parents=True)
    repo_snapshot._marker(dest).touch()

    async def sha(*a, **k):
        return "abcdef1234567890"

    monkeypatch.setattr(repo_snapshot.settings, "GITHUB_PERSONAL_ACCESS_TOKEN", "t")
    monkeypatch.setattr(repo_snapshot.settings, "AGENT_SNAPSHOT_DIR", cache)
    monkeypatch.setattr(GitHubClient, "head_sha", sha)
    path, label = await prepare_workspace()  # would raise on any real download: no network mock is installed
    assert path == dest and label == "github:acme/demo@abcdef1"


def test_the_marker_is_outside_the_snapshot(tmp_path):
    dest = tmp_path / "snap"
    assert repo_snapshot._marker(dest).parent == tmp_path and repo_snapshot._marker(dest) != dest / ".complete"
