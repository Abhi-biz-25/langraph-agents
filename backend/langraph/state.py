from typing import TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between the investigator, planner and coder agents."""

    issue: str  # user-provided problem description
    source: str  # where the code was read from, e.g. "github:owner/repo@abc1234" or "local checkout"
    candidates: str  # locator output: the repo code most relevant to the issue (ranked chunks)
    candidate_files: list[str]  # the files those chunks come from
    diagnosis: str  # investigator output: root cause, evidence, suspected files
    plan: str  # planner output: which files/functions to change and how
    proposed_patch: str  # coder output: summary of what it changed (or why nothing changed)
    branch: str  # branch the coder pushed its edits to (empty if no edits)
    pr_url: str  # pull request opened for human review (empty if no edits)
    pr_error: str  # why a branch/PR could not be created, if it failed

    # Written by the orchestrator (see orchestrator.py)
    intent: str  # "question" (answer only, no PR) or "change" (investigator -> planner -> coder -> PR)
    next: str  # the agent the orchestrator dispatched last, or "end"
    attempts: dict[str, int]  # how many times each agent has run
    steps: int  # agent runs so far in this request
    feedback: str  # a hint for the agent about to be re-run (why its last attempt was not good enough)
    trace: list[str]  # the orchestrator's decisions, in order
