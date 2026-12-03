"""GitHubClient against a fake HTTP server (httpx.MockTransport): URLs, auth, encoding and error mapping."""

import base64
import json

import httpx
import pytest
from langraph import github_api
from langraph.github_api import GitHubClient, GitHubError, GitHubPermissionError, get_client


def client(handler, **kw):
    return GitHubClient(owner="acme", repo="demo", token="tok", transport=httpx.MockTransport(handler), **kw)


def b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


@pytest.mark.asyncio
async def test_branch_is_created_from_the_base_sha():
    seen = []

    def handler(req: httpx.Request):
        seen.append((req.method, req.url.path, json.loads(req.content) if req.content else None))
        if req.method == "GET":
            return httpx.Response(200, json={"object": {"sha": "b" * 40}})
        return httpx.Response(201, json={})

    await client(handler).create_branch("agent/x", "main")
    assert seen[0][:2] == ("GET", "/repos/acme/demo/git/ref/heads/main")
    assert seen[1] == ("POST", "/repos/acme/demo/git/refs", {"ref": "refs/heads/agent/x", "sha": "b" * 40})


@pytest.mark.asyncio
async def test_requests_carry_the_token_and_api_version():
    headers = {}

    def handler(req: httpx.Request):
        headers.update(req.headers)
        return httpx.Response(200, text="a" * 40)

    assert await client(handler).head_sha("main") == "a" * 40
    assert headers["authorization"] == "Bearer tok" and headers["x-github-api-version"]


@pytest.mark.asyncio
async def test_get_file_decodes_content_and_returns_the_blob_sha():
    def handler(req: httpx.Request):
        assert req.url.params["ref"] == "agent/x" and "/contents/dir/my%20file.txt" in str(req.url)
        return httpx.Response(
            200, json={"type": "file", "encoding": "base64", "sha": "s" * 40, "content": b64("hi\r\n")}
        )

    assert await client(handler).get_file("dir/my file.txt", "agent/x") == ("s" * 40, "hi\r\n")  # CRLF preserved


@pytest.mark.asyncio
async def test_get_file_rejects_directories_and_binary():
    with pytest.raises(ValueError):
        await client(lambda r: httpx.Response(200, json=[{"type": "file"}])).get_file("dir", "main")
    binary = {"type": "file", "encoding": "base64", "sha": "s" * 40, "content": base64.b64encode(b"\xff\xfe").decode()}
    with pytest.raises(ValueError):
        await client(lambda r: httpx.Response(200, json=binary)).get_file("x.bin", "main")


@pytest.mark.asyncio
async def test_put_file_sends_base64_branch_and_sha():
    body = {}

    def handler(req: httpx.Request):
        body.update(json.loads(req.content))
        assert req.method == "PUT"
        return httpx.Response(200, json={})

    await client(handler).put_file("a.py", "print(2)\n", "msg", "agent/x", "s" * 40)
    assert base64.b64decode(body["content"]).decode() == "print(2)\n"
    assert (body["branch"], body["sha"], body["message"]) == ("agent/x", "s" * 40, "msg")


@pytest.mark.asyncio
async def test_create_pull_request_returns_the_url():
    out = await client(lambda r: httpx.Response(201, json={"html_url": "https://gh/pull/3"})).create_pull_request(
        "t", "agent/x", "main", "b"
    )
    assert out == "https://gh/pull/3"


@pytest.mark.asyncio
async def test_403_is_a_permission_error_and_404_a_plain_error():
    forbidden = httpx.Response(403, json={"message": "Resource not accessible by personal access token"})
    with pytest.raises(GitHubPermissionError, match="not accessible"):
        await client(lambda r: forbidden).create_branch("b", "main")
    with pytest.raises(GitHubError) as e:
        await client(lambda r: httpx.Response(404, json={"message": "Not Found"})).get_commit("abc")
    assert e.value.status == 404 and not isinstance(e.value, GitHubPermissionError)


@pytest.mark.asyncio
async def test_a_rate_limited_403_is_not_a_permission_error():
    limited = httpx.Response(403, json={"message": "API rate limit exceeded"}, headers={"x-ratelimit-remaining": "0"})
    with pytest.raises(GitHubError) as e:
        await client(lambda r: limited).get_commit("abc")
    assert not isinstance(e.value, GitHubPermissionError)


@pytest.mark.asyncio
async def test_transient_errors_are_retried(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(github_api.asyncio, "sleep", no_sleep)
    answers = [httpx.Response(503), httpx.Response(200, text="c" * 40)]
    assert await client(lambda r: answers.pop(0)).head_sha("main") == "c" * 40


@pytest.mark.asyncio
async def test_network_errors_become_github_errors():
    def handler(req):
        raise httpx.ConnectError("boom")

    with pytest.raises(GitHubError, match="ConnectError"):
        await client(handler).head_sha("main")


@pytest.mark.asyncio
async def test_enterprise_base_url_is_used():
    urls = []

    def handler(req: httpx.Request):
        urls.append(str(req.url))
        return httpx.Response(200, text="d" * 40)

    await client(handler, base_url="https://git.corp.example/api/v3/").head_sha("main")
    assert urls[0].startswith("https://git.corp.example/api/v3/repos/acme/demo/commits/main")


def test_get_client_reads_settings(monkeypatch):
    monkeypatch.setattr(github_api.settings, "GITHUB_PERSONAL_ACCESS_TOKEN", "")
    assert get_client() is None
    monkeypatch.setattr(github_api.settings, "GITHUB_PERSONAL_ACCESS_TOKEN", "t")
    monkeypatch.setattr(github_api.settings, "GITHUB_API_URL", "https://git.corp.example/api/v3")
    monkeypatch.setattr(github_api.settings, "GITHUB_PROXY", "http://proxy:8080")
    c = get_client()
    assert (c.owner, c.repo, c.base_url, c.proxy) == (
        "acme",
        "demo",
        "https://git.corp.example/api/v3",
        "http://proxy:8080",
    )


@pytest.mark.asyncio
async def test_read_tools_return_compact_text_and_errors_as_text(monkeypatch):
    from langraph.tools import build_github_tools

    commits = [
        {"sha": "f" * 40, "commit": {"message": "fix x", "author": {"name": "A", "date": "d"}}, "extra": "x" * 999}
    ]

    def handler(req: httpx.Request):
        if req.url.path.endswith("/commits"):
            return httpx.Response(200, json=commits)
        return httpx.Response(404, json={"message": "Not Found"})

    tools = {t.name: t for t in build_github_tools(client(handler))}
    assert set(tools) == set(github_api.settings.GITHUB_READ_TOOLS)
    out = await tools["list_commits"].ainvoke({})
    assert "fix x" in out and "xxxx" not in out
    assert (await tools["get_issue"].ainvoke({"number": 5})).startswith("Error:")
