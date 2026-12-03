"""The agent loop must survive recoverable model errors instead of discarding its work."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langraph import nodes


class FakeLLM:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.seen: list[list] = []
        self.contents: list[list[str]] = []  # message texts as they were at call time (messages are edited later)

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        self.contents.append([str(m.content) for m in messages])
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def run(monkeypatch):
    async def go(outcomes):
        llm = FakeLLM(outcomes)
        monkeypatch.setattr(nodes, "_llm", lambda: llm)
        monkeypatch.setattr(nodes, "RATE_LIMIT_WAIT_SECONDS", 0)
        return await nodes._run_with_tools("sys", "user"), llm

    return go


@pytest.mark.asyncio
async def test_unknown_tool_is_fed_back_and_the_run_continues(run):
    bad = Exception(
        "Error code: 400 - Tool call validation failed: attempted to call tool "
        "'repo_browser.search' which was not in request.tools (tool_use_failed)"
    )
    result, llm = await run([bad, AIMessage(content="final answer")])
    assert result == "final answer"
    hint = llm.seen[1][-1]
    assert isinstance(hint, HumanMessage) and "read_file" in hint.content


@pytest.mark.asyncio
async def test_rate_limit_is_retried(run):
    limited = Exception("Error code: 429 - rate_limit_exceeded: tokens per minute")
    result, llm = await run([limited, limited, AIMessage(content="ok")])
    assert result == "ok" and len(llm.seen) == 3


@pytest.mark.asyncio
async def test_rate_limit_gives_up_eventually(run):
    limited = Exception("429 rate_limit_exceeded")
    result, _ = await run([limited] * (nodes.MAX_RATE_LIMIT_RETRIES + 1))
    assert result.startswith("Stopped: model call failed")


@pytest.mark.asyncio
async def test_other_errors_are_still_fatal(run):
    result, llm = await run([Exception("500 server exploded")])
    assert result.startswith("Stopped: model call failed") and len(llm.seen) == 1


def test_classifier():
    assert nodes._classify_llm_error(Exception("HTTP 429 Too Many Requests")) == "rate_limit"
    assert nodes._classify_llm_error(Exception("code: tool_use_failed")) == "bad_tool"
    assert nodes._classify_llm_error(Exception("context size exceeded")) == "fatal"
    assert nodes._classify_llm_error(Exception("Error code: 413 - Request too large ... rate_limit")) == "too_large"


@pytest.mark.asyncio
async def test_request_too_large_is_retried_once_then_gives_up(run):
    """A 413 is not a rate limit (waiting is pointless), but one retry with a squeezed history is worth it."""
    too_big = Exception("Error code: 413 - Request too large for model on tokens per minute (TPM)")
    result, llm = await run([too_big, too_big])
    assert result.startswith("Stopped: model call failed") and len(llm.seen) == 2
    recovered, llm2 = await run([too_big, AIMessage(content="ok")])
    assert recovered == "ok" and len(llm2.seen) == 2


@pytest.mark.asyncio
async def test_too_large_retry_drops_old_tool_output(monkeypatch):
    @tool
    def big() -> str:
        """Return a lot of text."""
        return "x" * 3500

    call = AIMessage(content="", tool_calls=[{"name": "big", "args": {}, "id": "1"}])
    too_big = Exception("413 Request too large")
    llm = FakeLLM([call, too_big, AIMessage(content="final")])
    monkeypatch.setattr(nodes, "_llm", lambda: llm)
    monkeypatch.setattr(nodes, "SQUEEZED_HISTORY_CHARS", 200)
    assert await nodes._run_with_tools("sys", "user", [big]) == "final"
    assert "x" * 3500 in llm.contents[1]  # the full tool output was still there for the call that got a 413
    assert "x" * 3500 not in llm.contents[2]  # ...and was dropped for the retry
    assert "[earlier tool output omitted]" in llm.contents[2]


@pytest.mark.asyncio
async def test_bad_parameters_hint_explains_what_was_wrong(run):
    bad = Exception(
        "400 tool call validation failed: parameters for tool read_file did not match schema: "
        "missing properties: path (tool_use_failed)"
    )
    result, llm = await run([bad, AIMessage(content="ok")])
    hint = llm.seen[1][-1].content
    assert "read_file" in hint and "missing properties" in hint and "required parameter" in hint


@pytest.mark.asyncio
async def test_unparsable_model_output_is_fed_back_and_the_run_continues(run):
    bad = Exception(
        "Error code: 400 - {'error': {'message': 'Parsing failed. The model generated output that could not be "
        "parsed.', 'type': 'invalid_request_error', 'code': 'output_parse_failed'}}"
    )
    result, llm = await run([bad, AIMessage(content="final answer")])
    assert result == "final answer"
    assert "could not be parsed" in llm.seen[1][-1].content


@pytest.mark.asyncio
async def test_step_limit_without_wrap_up_is_a_failure(monkeypatch):
    call = {"name": "t", "args": {"a": 1}, "id": "1"}
    llm = FakeLLM([AIMessage(content="", tool_calls=[{**call, "args": {"a": i}, "id": str(i)}]) for i in range(8)])
    monkeypatch.setattr(nodes, "_llm", lambda: llm)
    monkeypatch.setattr(nodes.settings, "AGENT_MAX_STEPS", 3)

    @tool
    def t(a: int) -> str:
        """test tool"""
        return "nothing"

    result = await nodes._run_with_tools("sys", "user", [t])
    assert result.startswith("Stopped: step limit")


@pytest.mark.asyncio
async def test_step_limit_with_wrap_up_keeps_the_agents_answer(monkeypatch):
    calls = [AIMessage(content="", tool_calls=[{"name": "t", "args": {"a": i}, "id": str(i)}]) for i in range(3)]
    llm = FakeLLM([*calls, AIMessage(content="Add the column in the customer table.")])
    monkeypatch.setattr(nodes, "_llm", lambda: llm)
    monkeypatch.setattr(nodes.settings, "AGENT_MAX_STEPS", 3)

    @tool
    def t(a: int) -> str:
        """test tool"""
        return "nothing"

    result = await nodes._run_with_tools("sys", "user", [t], wrap_up=True)
    assert result == "Add the column in the customer table."
    assert "no tool calls left" in llm.contents[-1][-1]
