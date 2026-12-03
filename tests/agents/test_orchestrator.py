"""The rule-based orchestrator: questions never reach the planner/coder, failed steps are retried, loops are capped."""

import pytest
from langraph import graph as graph_mod
from langraph import orchestrator as orch
from langraph.orchestrator import END, MAX_ATTEMPTS, QUESTION_MESSAGE, classify_intent, decide


@pytest.mark.parametrize(
    "issue",
    [
        "Where is the rate limit retry handled and how many times does it retry?",
        "Which SQL question finds the city with the highest invoice total, and which tables does it use?",
        "Explain how the locator ranks files",
        "What does Q3 return?",
        "Is the background color defined in index.css?",
        "list all the tables",
    ],
)
def test_questions_are_classified_as_questions(issue):
    assert classify_intent(issue) == "question"


@pytest.mark.parametrize(
    "issue",
    [
        "Change the app background color to red.",
        "Add a Requirements section to README.md",
        "Q3 returns every invoice. Fix it so it returns only the top 3.",
        "Can you add a loyalty_points column to the customer table?",
        "Rename the health endpoint",
        "customer table me ek naya column jodo",
    ],
)
def test_change_requests_are_classified_as_changes(issue):
    assert classify_intent(issue) == "change"


def _state(**kw):
    return {"issue": "Change the color", **kw}


def test_after_locator_the_investigator_runs():
    out = decide(_state())
    assert out["next"] == "investigator" and out["intent"] == "change"


def test_question_ends_after_the_investigator_without_pr():
    out = decide({"issue": "Where is X?", "next": "investigator", "diagnosis": "X is in a.py:3", "intent": "question"})
    assert out["next"] == END
    assert out["pr_error"] == QUESTION_MESSAGE and out["proposed_patch"] == ""


def test_change_goes_on_to_the_planner_then_coder():
    assert decide(_state(next="investigator", diagnosis="cause", intent="change"))["next"] == "planner"
    assert decide(_state(next="planner", plan="1. File: src/a.css edit", intent="change"))["next"] == "coder"


def test_failed_investigator_is_retried_once_then_gives_up():
    state = _state(next="investigator", diagnosis="Stopped: model call failed (RateLimitError).", intent="change")
    first = decide({**state, "attempts": {"investigator": 1}})
    assert first["next"] == "investigator" and first["feedback"]
    last = decide({**state, "attempts": {"investigator": MAX_ATTEMPTS}})
    assert last["next"] == END and "failed" in last["pr_error"]


def test_plan_without_a_file_goes_back_to_the_planner_once():
    state = _state(next="planner", plan="Make the background red somewhere", intent="change")
    again = decide({**state, "attempts": {"planner": 1}})
    assert again["next"] == "planner" and "file" in again["feedback"]
    gave_up = decide({**state, "attempts": {"planner": MAX_ATTEMPTS}})
    assert gave_up["next"] == END and "no file" in gave_up["pr_error"]


def test_coder_with_a_pr_ends():
    out = decide(_state(next="coder", plan="x.css", intent="change", branch="agent/x", pr_url="https://gh/pr/1"))
    assert out["next"] == END


def test_coder_without_edit_is_retried_once():
    state = _state(next="coder", plan="x.css", intent="change", pr_error="Error: old_text not found")
    assert decide({**state, "attempts": {"coder": 1}})["next"] == "coder"
    assert decide({**state, "attempts": {"coder": MAX_ATTEMPTS}})["next"] == END


def test_coder_without_write_access_is_not_retried():
    state = _state(
        next="coder", plan="x.css", intent="change", pr_error="Resource not accessible by personal access token"
    )
    assert decide({**state, "attempts": {"coder": 1}})["next"] == END


def test_total_step_limit_stops_everything():
    out = decide(_state(next="investigator", diagnosis="ok", intent="change", steps=orch.MAX_TOTAL_STEPS))
    assert out["next"] == END


# --- the whole graph, with fake agents -------------------------------------------------------------


@pytest.fixture
def fake_agents(monkeypatch):
    calls: list[str] = []

    async def locator(state):
        calls.append("locator")
        return {"candidates": "", "candidate_files": []}

    async def investigator(state):
        calls.append("investigator")
        return {"diagnosis": "found it in a.css"}

    async def planner(state):
        calls.append("planner")
        return {"plan": "1. File: a.css, change the color"}

    async def coder(state):
        calls.append("coder")
        return {"proposed_patch": "DONE: changed", "branch": "agent/x", "pr_url": "https://gh/pr/1"}

    for name, fn in [("locator", locator), ("investigator", investigator), ("planner", planner), ("coder", coder)]:
        monkeypatch.setattr(graph_mod, name, fn)
    return calls


@pytest.mark.asyncio
async def test_graph_question_runs_only_locator_and_investigator(fake_agents):
    result = await graph_mod.build_graph().ainvoke({"issue": "Where is the color defined?"})
    assert fake_agents == ["locator", "investigator"]
    assert not result.get("pr_url") and result["pr_error"] == QUESTION_MESSAGE
    assert result["intent"] == "question"


@pytest.mark.asyncio
async def test_graph_change_runs_all_agents_and_opens_a_pr(fake_agents):
    result = await graph_mod.build_graph().ainvoke({"issue": "Change the color to red"})
    assert fake_agents == ["locator", "investigator", "planner", "coder"]
    assert result["pr_url"] == "https://gh/pr/1" and result["intent"] == "change"
    assert result["trace"][-1].endswith("(done)")
