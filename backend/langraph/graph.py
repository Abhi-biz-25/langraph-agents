from langgraph.graph import END, START, StateGraph

from langraph.nodes import coder, investigator, locator, planner
from langraph.orchestrator import END as ORCHESTRATOR_END
from langraph.orchestrator import orchestrator, route
from langraph.repo_snapshot import prepare_workspace
from langraph.state import AgentState
from langraph.tools import workspace_var


def build_graph():
    """locator -> orchestrator -> (investigator | planner | coder) -> orchestrator -> ... -> END.

    The orchestrator (rule-based, see orchestrator.py) picks the next agent after every step: a question ends after
    the investigator, a change request continues to the planner and coder, and failed steps are retried.
    """
    g = StateGraph(AgentState)
    g.add_node("locator", locator)
    g.add_node("orchestrator", orchestrator)
    g.add_node("investigator", investigator)
    g.add_node("planner", planner)
    g.add_node("coder", coder)
    g.add_edge(START, "locator")
    g.add_edge("locator", "orchestrator")
    for agent in ("investigator", "planner", "coder"):
        g.add_edge(agent, "orchestrator")
    g.add_conditional_edges(
        "orchestrator",
        route,
        {"investigator": "investigator", "planner": "planner", "coder": "coder", ORCHESTRATOR_END: END},
    )
    return g.compile()


async def run_agents(issue: str) -> AgentState:
    """Run the graph with the repo snapshot as the agents' workspace (so they read what they will edit)."""
    root, source = await prepare_workspace()
    token = workspace_var.set(root)
    try:
        return await build_graph().ainvoke({"issue": issue, "source": source})
    finally:
        workspace_var.reset(token)
