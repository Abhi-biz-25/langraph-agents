from langgraph.graph import END, START, StateGraph

from langraph.nodes import coder, investigator, locator, planner
from langraph.repo_snapshot import prepare_workspace
from langraph.state import AgentState
from langraph.tools import workspace_var


def build_graph():
    """locator -> investigator -> planner -> coder. Add a verify node + conditional edge here later."""
    g = StateGraph(AgentState)
    g.add_node("locator", locator)
    g.add_node("investigator", investigator)
    g.add_node("planner", planner)
    g.add_node("coder", coder)
    g.add_edge(START, "locator")
    g.add_edge("locator", "investigator")
    g.add_edge("investigator", "planner")
    g.add_edge("planner", "coder")
    g.add_edge("coder", END)
    return g.compile()


async def run_agents(issue: str) -> AgentState:
    """Run the graph with the repo snapshot as the agents' workspace (so they read what they will edit)."""
    root, source = await prepare_workspace()
    token = workspace_var.set(root)
    try:
        return await build_graph().ainvoke({"issue": issue, "source": source})
    finally:
        workspace_var.reset(token)
