"""The one place that talks to GitHub (REST API). Everything else calls this module, never `httpx` directly.

Designed so a change of environment touches only this file or `.env`:
- GitHub Enterprise Server instead of github.com  -> set GITHUB_API_URL (https://<host>/api/v3)
- Company proxy or internal certificate authority  -> GITHUB_PROXY / GITHUB_CA_BUNDLE
- A GitHub App or another auth scheme              -> change `GitHubClient.auth_headers` (only place the token is used)
- An internal gateway in front of GitHub           -> point GITHUB_API_URL at it, or implement the same methods

Callers (PRSession, the read tools, the repo snapshot) only use the methods of `GitHubClient`, so tests can pass a
fake object with the same methods instead of the network.
"""

import asyncio
import base64
import ssl
import urllib.parse

import httpx
from config import settings
from helpers.log import get_logger

logger = get_logger(__name__)

API_VERSION = "2022-11-28"
RETRY_STATUSES = {429, 502, 503, 504}
MAX_RETRIES = 2
MAX_RETRY_WAIT_SECONDS = 30


class GitHubError(RuntimeError):
    """A GitHub call failed. `status` is the HTTP status (0 for a network error)."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


class GitHubPermissionError(GitHubError, PermissionError):
    """401/403: the token lacks access. Retrying cannot help, so callers stop writing."""


def _quote(path: str) -> str:
    return urllib.parse.quote(path.strip("/"), safe="/")


class GitHubClient:
    """Async client for the handful of GitHub calls the agents need, fixed to one repository."""

    def __init__(
        self,
        owner: str,
        repo: str,
        token: str,
        base_url: str = "https://api.github.com",
        timeout: float = 60,
        proxy: str = "",
        ca_bundle: str = "",
        transport: httpx.AsyncBaseTransport | None = None,  # tests pass httpx.MockTransport here
    ):
        self.owner, self.repo, self.token = owner, repo, token
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.proxy = proxy or None
        self.ca_bundle = ca_bundle
        self.transport = transport

    # ---- the swap points -------------------------------------------------------------------------------

    def auth_headers(self) -> dict[str, str]:
        """How requests are authenticated. A GitHub App would mint a short-lived installation token here."""
        return {"Authorization": f"Bearer {self.token}"}

    def _http(self) -> httpx.AsyncClient:
        verify: ssl.SSLContext | bool = ssl.create_default_context(cafile=self.ca_bundle) if self.ca_bundle else True
        kwargs: dict = {"timeout": self.timeout, "follow_redirects": True}
        if self.transport is not None:
            kwargs["transport"] = self.transport
        else:
            kwargs.update(verify=verify, proxy=self.proxy)
        return httpx.AsyncClient(**kwargs)

    # ---- plumbing --------------------------------------------------------------------------------------

    def _repo_path(self, suffix: str) -> str:
        return f"/repos/{self.owner}/{self.repo}{suffix}"

    async def request(
        self, method: str, path: str, *, params: dict | None = None, json: dict | None = None, accept: str = ""
    ) -> httpx.Response:
        headers = {
            "Accept": accept or "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
            **self.auth_headers(),
        }
        for attempt in range(MAX_RETRIES + 1):
            try:
                async with self._http() as http:
                    resp = await http.request(method, self.base_url + path, params=params, json=json, headers=headers)
            except httpx.HTTPError as e:
                raise GitHubError(f"{method} {path} failed: {type(e).__name__}: {e}") from e
            if resp.status_code in RETRY_STATUSES and attempt < MAX_RETRIES:
                wait = min(float(resp.headers.get("retry-after", 2 * (attempt + 1))), MAX_RETRY_WAIT_SECONDS)
                logger.warning("GitHub %s %s -> %s, retrying in %.0fs", method, path, resp.status_code, wait)
                await asyncio.sleep(wait)
                continue
            break
        if resp.status_code >= 400:
            raise self._error(method, path, resp)
        return resp

    @staticmethod
    def _error(method: str, path: str, resp: httpx.Response) -> GitHubError:
        try:
            message = str(resp.json().get("message", ""))
        except ValueError:
            message = resp.text[:200]
        text = f"{method} {path} -> {resp.status_code}: {message}"
        rate_limited = resp.headers.get("x-ratelimit-remaining") == "0" or "rate limit" in message.lower()
        if resp.status_code in (401, 403) and not rate_limited:
            return GitHubPermissionError(text, resp.status_code)
        return GitHubError(text, resp.status_code)

    async def _json(self, method: str, path: str, **kw):
        return (await self.request(method, path, **kw)).json()

    # ---- snapshot --------------------------------------------------------------------------------------

    async def head_sha(self, ref: str) -> str:
        resp = await self.request(
            "GET", self._repo_path(f"/commits/{_quote(ref)}"), accept="application/vnd.github.sha"
        )
        return resp.text.strip()

    async def download_zip(self, sha: str) -> bytes:
        return (await self.request("GET", self._repo_path(f"/zipball/{sha}"))).content

    # ---- write path (used only by PRSession) -----------------------------------------------------------

    async def create_branch(self, branch: str, from_branch: str) -> None:
        base = await self._json("GET", self._repo_path(f"/git/ref/heads/{_quote(from_branch)}"))
        await self._json(
            "POST", self._repo_path("/git/refs"), json={"ref": f"refs/heads/{branch}", "sha": base["object"]["sha"]}
        )

    async def get_file(self, path: str, ref: str) -> tuple[str, str]:
        """Return (blob sha, text) of a file at a branch. Raises ValueError if it is not a readable text file."""
        data = await self._json("GET", self._repo_path(f"/contents/{_quote(path)}"), params={"ref": ref})
        if not isinstance(data, dict) or data.get("type") != "file":
            raise ValueError(f"{path} is not a file")
        if data.get("encoding") != "base64" or not data.get("content") and data.get("size"):
            raise ValueError(f"{path} is too large or not readable through the contents API")
        try:
            return data["sha"], base64.b64decode(data["content"]).decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"{path} is not a readable text file") from e

    async def put_file(self, path: str, content: str, message: str, branch: str, sha: str) -> None:
        await self._json(
            "PUT",
            self._repo_path(f"/contents/{_quote(path)}"),
            json={
                "message": message,
                "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
                "branch": branch,
                "sha": sha,
            },
        )

    async def create_pull_request(self, title: str, head: str, base: str, body: str) -> str:
        data = await self._json(
            "POST", self._repo_path("/pulls"), json={"title": title, "head": head, "base": base, "body": body}
        )
        return str(data.get("html_url", ""))

    # ---- read-only queries (used by the agents' GitHub tools) ------------------------------------------

    async def list_commits(self, path: str = "", per_page: int = 10) -> list[dict]:
        params: dict = {"per_page": per_page, "sha": settings.AGENT_PR_BASE}
        if path:
            params["path"] = path
        return await self._json("GET", self._repo_path("/commits"), params=params)

    async def get_commit(self, sha: str) -> dict:
        return await self._json("GET", self._repo_path(f"/commits/{_quote(sha)}"))

    async def list_issues(self, state: str = "open", per_page: int = 10) -> list[dict]:
        return await self._json("GET", self._repo_path("/issues"), params={"state": state, "per_page": per_page})

    async def get_issue(self, number: int) -> dict:
        return await self._json("GET", self._repo_path(f"/issues/{int(number)}"))

    async def list_pull_requests(self, state: str = "open", per_page: int = 10) -> list[dict]:
        return await self._json("GET", self._repo_path("/pulls"), params={"state": state, "per_page": per_page})

    async def get_pull_request(self, number: int) -> dict:
        return await self._json("GET", self._repo_path(f"/pulls/{int(number)}"))


def get_client() -> GitHubClient | None:
    """The client for the configured repository, or None when no token is set (GitHub access is then off)."""
    if not settings.GITHUB_PERSONAL_ACCESS_TOKEN:
        return None
    owner, _, repo = settings.AGENT_PR_REPO.partition("/")
    return GitHubClient(
        owner=owner,
        repo=repo,
        token=settings.GITHUB_PERSONAL_ACCESS_TOKEN,
        base_url=settings.GITHUB_API_URL,
        timeout=settings.GITHUB_API_TIMEOUT,
        proxy=settings.GITHUB_PROXY,
        ca_bundle=settings.GITHUB_CA_BUNDLE,
    )
