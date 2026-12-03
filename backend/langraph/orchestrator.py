"""Rule-based orchestrator: decides, after every step, which agent runs next (no LLM, no tokens).

The graph is  locator -> orchestrator -> agent -> orchestrator -> ...  until the orchestrator says "end".

Rules (all in plain Python, so they are predictable and unit-testable):
- A *question* (nothing to change) ends after the investigator: its diagnosis is the answer, no plan, no code, no PR.
- A *change request* goes investigator -> planner -> coder, and the coder opens the pull request.
- An agent that returns "Stopped: ..." (rate limit, step limit) is retried, up to MAX_ATTEMPTS runs in total.
- A plan that names no file goes back to the planner once; a coder that made no edit is retried once.
- MAX_TOTAL_STEPS stops any loop.
"""

import re

from helpers.log import get_logger

from langraph.state import AgentState

logger = get_logger(__name__)

END = "end"
MAX_ATTEMPTS = 2  # runs per agent: the first try plus one retry
MAX_TOTAL_STEPS = 8  # agent runs per request, a hard stop against loops

QUESTION_MESSAGE = "Question only: no change was requested, so no plan was made and no pull request was opened."

# Words that ask for a modification. Any of them makes the request a change request.
_CHANGE_WORDS = (
    "add|append|insert|create|make|change|modify|update|edit|fix|repair|correct|replace|rename|remove|delete|drop|"
    "set|increase|decrease|reduce|raise|lower|enable|disable|implement|write|refactor|rewrite|move|swap|switch|"
    "convert|upgrade|bump|patch|badal|badlo|jod|jodo|hata|hatao|bana|banao|sudhar|theek"
)
_CHANGE_RE = re.compile(rf"\b({_CHANGE_WORDS})\b", re.IGNORECASE)
# Wording that makes an "set"-type word part of a question rather than an order ("what does X set?").
_QUESTION_START_RE = re.compile(
    r"^\s*(where|what|which|who|whom|whose|when|why|how|is|are|was|were|does|do|did|can|could|should|"
    r"explain|describe|show|list|find|tell|summari[sz]e|give me|kya|kaun|kahan|kaise|kyun|kitne|kitna)\b",
    re.IGNORECASE,
)
_PATH_RE = re.compile(r"[\w.\-]+/[\w.\-/]+|[\w\-]+\.[A-Za-z]\w{0,5}\b")

# Coder errors that a second attempt cannot fix.
_FATAL_CODER_ERRORS = ("unavailable", "not accessible", "STOP:", "permission")


def classify_intent(issue: str) -> str:
    """'change' when the request asks for a modification, otherwise 'question' (the safe default: no PR)."""
    if _CHANGE_RE.search(issue):
        return "change"
    return "question"


def _failed(text: str | None) -> bool:
    return not text or text.startswith("Stopped:")


def _names_a_file(plan: str) -> bool:
    return bool(_PATH_RE.search(plan))


def decide(state: AgentState) -> dict:  # noqa: C901 - one flat rule table; splitting it would hide the flow
    """Look at what the last agent produced and return the state update that picks the next step."""
    last = state.get("next") or "locator"
    attempts = dict(state.get("attempts") or {})
    steps = int(state.get("steps") or 0) + 1
    trace = list(state.get("trace") or [])
    intent = state.get("intent") or classify_intent(state["issue"])

    def go(agent: str, feedback: str = "", note: str = "") -> dict:
        attempts[agent] = attempts.get(agent, 0) + 1
        trace.append(f"{last} -> {agent}" + (f" ({note})" if note else ""))
        return {
            "intent": intent,
            "next": agent,
            "attempts": attempts,
            "steps": steps,
            "feedback": feedback,
            "trace": trace,
        }

    def finish(reason: str, **extra) -> dict:
        trace.append(f"{last} -> end ({reason})")
        return {
            "intent": intent,
            "next": END,
            "attempts": attempts,
            "steps": steps,
            "feedback": "",
            "trace": trace,
            **extra,
        }

    def can_retry(agent: str) -> bool:
        return attempts.get(agent, 0) < MAX_ATTEMPTS

    if steps > MAX_TOTAL_STEPS:
        return finish(
            "step limit", pr_error=f"Orchestrator stopped after {MAX_TOTAL_STEPS} steps; no pull request was opened."
        )

    if last == "locator":
        return go("investigator", note=f"intent={intent}")

    if last == "investigator":
        if _failed(state.get("diagnosis")):
            if can_retry("investigator"):
                return go("investigator", "Your previous attempt failed. Try again and give a final answer.", "retry")
            return finish("investigator failed", pr_error="The investigator failed, so no pull request was opened.")
        if intent == "question":
            return finish("question", pr_error=QUESTION_MESSAGE, proposed_patch="")
        return go("planner")

    if last == "planner":
        if _failed(state.get("plan")):
            if can_retry("planner"):
                return go("planner", "Your previous attempt failed. Try again and give a final answer.", "retry")
            return finish("planner failed", pr_error="The planner failed, so no pull request was opened.")
        if not _names_a_file(state["plan"]):
            if can_retry("planner"):
                return go(
                    "planner",
                    "Your plan did not name any file. Name each file by its exact path from the repository root.",
                    "plan names no file",
                )
            return finish("plan names no file", pr_error="The plan named no file, so no pull request was opened.")
        return go("coder")

    if last == "coder":
        error = state.get("pr_error") or ""
        if state.get("pr_url") or state.get("branch"):
            return finish("done")  # edits are committed (and the PR opened, or its failure is in pr_error)
        if any(marker in error for marker in _FATAL_CODER_ERRORS):
            return finish("coder cannot write")
        if can_retry("coder"):
            return go(
                "coder",
                f"Your previous attempt made no edit. Reason: {error or 'unknown'}. Read the file again, fix the call.",
                "no edit, retry",
            )
        return finish("coder made no edit")

    return finish(f"unknown step {last}")


async def orchestrator(state: AgentState) -> dict:
    update = decide(state)
    logger.info("orchestrator: %s", update["trace"][-1])
    return update


def route(state: AgentState) -> str:
    """Conditional-edge function: the node the orchestrator picked."""
    return state["next"]
