"""Read-only tools exposed to the agents. All paths are sandboxed to the run's workspace.

The workspace is a per-run folder (a snapshot of the target GitHub repo, see repo_snapshot.py) held in a
ContextVar; when none is set it falls back to AGENT_WORKSPACE.
"""

import json
import re
from contextvars import ContextVar
from pathlib import Path

from config import settings
from helpers.log import get_logger
from langchain_core.tools import BaseTool, tool

from langraph.github_api import GitHubClient, GitHubError, get_client

logger = get_logger(__name__)

DENIED_PARTS = {".git", ".venv", "node_modules", "__pycache__", "models", "vector_store"}
DENIED_NAMES = {".env"}
MAX_FILE_CHARS = 12_000
MAX_RESULTS = 50

workspace_var: ContextVar[Path | None] = ContextVar("agent_workspace", default=None)


def workspace_root() -> Path:
    return (workspace_var.get() or settings.AGENT_WORKSPACE).resolve()


def _resolve(rel_path: str) -> Path:
    root = workspace_root()
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path is outside the workspace")
    rel = path.relative_to(root)
    if DENIED_PARTS & set(rel.parts) or path.name in DENIED_NAMES:
        raise ValueError("Access to this path is not allowed")
    return path


def _iter_files(base: Path):
    root = workspace_root()
    for p in sorted(base.rglob("*")):
        if p.is_file() and not (DENIED_PARTS & set(p.relative_to(root).parts)) and p.name not in DENIED_NAMES:
            yield p


@tool
def list_files(directory: str = ".") -> str:
    """List files under a directory of the workspace (relative path)."""
    try:
        base = _resolve(directory)
    except ValueError as e:
        return f"Error: {e}"
    root = workspace_root()
    files = [str(p.relative_to(root)) for p in _iter_files(base)][:MAX_RESULTS]
    return "\n".join(files) or "No files found"


@tool
def read_file(path: str) -> str:
    """Read a text file from the workspace (relative path). Each line is prefixed with its line
    number as `N| ` (the prefix is not part of the file). Output is truncated."""
    try:
        p = _resolve(path)
        text = p.read_text(errors="replace")
    except (ValueError, OSError) as e:
        return f"Error: {e}"
    suffix = "\n...[truncated]" if len(text) > MAX_FILE_CHARS else ""
    numbered = "\n".join(f"{i}| {line}" for i, line in enumerate(text[:MAX_FILE_CHARS].splitlines(), 1))
    return numbered + suffix


@tool
def grep_code(pattern: str, directory: str = ".") -> str:
    """Search files under a directory for a regex pattern. Returns 'path:line: text' matches."""
    try:
        base = _resolve(directory)
        regex = re.compile(pattern)
    except (ValueError, re.error) as e:
        return f"Error: {e}"
    root = workspace_root()
    hits: list[str] = []
    for p in _iter_files(base):
        try:
            for i, line in enumerate(p.read_text(errors="strict").splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{p.relative_to(root)}:{i}: {line.strip()[:200]}")
                    if len(hits) >= MAX_RESULTS:
                        return "\n".join(hits)
        except (UnicodeDecodeError, OSError):
            continue
    return "\n".join(hits) or "No matches"


READ_ONLY_TOOLS = [list_files, read_file, grep_code]


def _compact(item: dict, keys: tuple[str, ...]) -> dict:
    """Keep only the fields a model needs: raw GitHub JSON is huge and wastes a small model's context."""
    return {k: item.get(k) for k in keys if k in item}


def build_github_tools(gh: GitHubClient) -> list[BaseTool]:
    """Read-only GitHub tools (history, issues, pull requests) for the investigator and planner."""

    async def call(fn, *args, **kwargs) -> str:
        try:
            return json.dumps(await fn(*args, **kwargs), indent=1, default=str)
        except GitHubError as e:
            return f"Error: {e}"

    def commit(c: dict) -> dict:
        info = c.get("commit", {})
        return {
            "sha": c.get("sha", "")[:10],
            "message": info.get("message", "")[:200],
            "author": info.get("author", {}).get("name"),
            "date": info.get("author", {}).get("date"),
        }

    def issue(i: dict) -> dict:
        return {**_compact(i, ("number", "title", "state", "html_url")), "body": (i.get("body") or "")[:500]}

    @tool
    async def list_commits(path: str = "", limit: int = 10) -> str:
        """List recent commits on the main branch, optionally only those touching `path`."""
        return await call(lambda: _map(gh.list_commits(path, min(limit, 20)), commit))

    @tool
    async def get_commit(sha: str) -> str:
        """Show one commit: its message and the files it changed."""

        async def run():
            c = await gh.get_commit(sha)
            return {
                **commit(c),
                "files": [
                    _compact(f, ("filename", "status", "additions", "deletions")) for f in c.get("files", [])[:30]
                ],
            }

        return await call(run)

    @tool
    async def list_issues(state: str = "open", limit: int = 10) -> str:
        """List issues of the repository (state: open, closed or all)."""
        return await call(lambda: _map(gh.list_issues(state, min(limit, 20)), issue))

    @tool
    async def get_issue(number: int) -> str:
        """Show one issue by number."""
        return await call(lambda: _one(gh.get_issue(number), issue))

    @tool
    async def list_pull_requests(state: str = "open", limit: int = 10) -> str:
        """List pull requests of the repository (state: open, closed or all)."""
        return await call(lambda: _map(gh.list_pull_requests(state, min(limit, 20)), issue))

    @tool
    async def get_pull_request(number: int) -> str:
        """Show one pull request by number."""
        return await call(lambda: _one(gh.get_pull_request(number), issue))

    tools = [list_commits, get_commit, list_issues, get_issue, list_pull_requests, get_pull_request]
    return [t for t in tools if t.name in settings.GITHUB_READ_TOOLS]


async def _map(awaitable, fn) -> list:
    return [fn(x) for x in await awaitable]


async def _one(awaitable, fn) -> dict:
    return fn(await awaitable)


async def load_github_tools() -> list[BaseTool]:
    """The read-only GitHub tools, or [] when no token is configured (the agents then use the local file tools only)."""
    gh = get_client()
    if gh is None:
        return []
    tools = build_github_tools(gh)
    logger.info("Loaded %d GitHub tools", len(tools))
    return tools
