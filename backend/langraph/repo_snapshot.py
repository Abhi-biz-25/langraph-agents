"""Download a snapshot of the target GitHub repo so the agents read exactly the code they will edit.

The snapshot is the repo at AGENT_PR_BASE, cached on disk by commit SHA: the first run after `main` moves
downloads it, later runs reuse it. Uses the same GitHub token as the MCP connection, read-only.
"""

import io
import shutil
import zipfile
from pathlib import Path

import httpx
from config import settings
from helpers.log import get_logger

logger = get_logger(__name__)

API = "https://api.github.com"
MAX_FILES = 20_000
MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 80 * 1024 * 1024
KEEP_SNAPSHOTS = 3


def extract_zip(data: bytes, dest: Path) -> int:
    """Extract a GitHub zipball into `dest`, dropping its top-level folder. Returns the file count.

    Refuses path traversal, skips symlinks, and enforces size limits. The data is untrusted.
    """
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    root = tmp.resolve()
    count = 0
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            if len(infos) > MAX_FILES or sum(i.file_size for i in infos) > MAX_UNCOMPRESSED_BYTES:
                raise ValueError("snapshot is too large")
            for info in infos:
                parts = Path(info.filename).parts[1:]  # drop "<owner>-<repo>-<sha>/"
                if not parts or info.is_dir():
                    continue
                if (info.external_attr >> 16) & 0o170000 == 0o120000:  # symlink
                    continue
                target = root.joinpath(*parts).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("unsafe path in archive")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
                count += 1
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return count


def _marker(dest: Path) -> Path:
    return dest.with_name(dest.name + ".complete")  # outside the snapshot, so agents never see it


def _prune(cache: Path, keep: Path) -> None:
    snaps = sorted(
        (p for p in cache.iterdir() if p.is_dir() and not p.name.endswith(".tmp")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in [p for p in snaps if p != keep][KEEP_SNAPSHOTS - 1 :]:
        shutil.rmtree(old, ignore_errors=True)
        _marker(old).unlink(missing_ok=True)


async def _head_sha(client: httpx.AsyncClient, owner: str, repo: str, ref: str) -> str:
    r = await client.get(f"{API}/repos/{owner}/{repo}/commits/{ref}", headers={"Accept": "application/vnd.github.sha"})
    r.raise_for_status()
    return r.text.strip()


async def prepare_workspace() -> tuple[Path, str]:
    """Return (folder the agents read from, human-readable source label).

    Falls back to the local checkout (AGENT_WORKSPACE) if the snapshot is disabled or cannot be fetched.
    """
    local = (settings.AGENT_WORKSPACE, "local checkout")
    token = settings.GITHUB_PERSONAL_ACCESS_TOKEN
    if not (settings.AGENT_SNAPSHOT_ENABLED and token):
        return local
    owner, _, repo = settings.AGENT_PR_REPO.partition("/")
    try:
        async with httpx.AsyncClient(
            timeout=60,
            follow_redirects=True,
            headers={"Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2022-11-28"},
        ) as client:
            sha = await _head_sha(client, owner, repo, settings.AGENT_PR_BASE)
            cache = settings.AGENT_SNAPSHOT_DIR
            cache.mkdir(parents=True, exist_ok=True)
            dest = cache / f"{owner}__{repo}__{sha[:12]}"
            label = f"github:{owner}/{repo}@{sha[:7]}"
            if dest.is_dir() and _marker(dest).exists():
                return dest, label
            logger.info("downloading snapshot of %s/%s@%s", owner, repo, sha[:7])
            resp = await client.get(f"{API}/repos/{owner}/{repo}/zipball/{sha}")
            resp.raise_for_status()
            if len(resp.content) > MAX_DOWNLOAD_BYTES:
                raise ValueError("snapshot download is too large")
            n = extract_zip(resp.content, dest)
            _marker(dest).touch()
            _prune(cache, dest)
            logger.info("snapshot ready: %d files at %s", n, dest.name)
            return dest, label
    except Exception as e:  # noqa: BLE001 - never block a run because the snapshot failed
        logger.warning("snapshot unavailable, using the local checkout instead: %s", type(e).__name__)
        return local
