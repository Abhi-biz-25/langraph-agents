"""The file tools read from the run's workspace (the repo snapshot), not from a global setting."""

import asyncio

from langraph import graph, tools


def test_tools_use_the_run_workspace_and_keep_the_sandbox(tmp_path, monkeypatch):
    snap = tmp_path / "snap"
    (snap / "frontend").mkdir(parents=True)
    (snap / "frontend/a.css").write_text("--background: x;\n")
    (snap / ".env").write_text("SECRET=1")
    other = tmp_path / "other"
    other.mkdir()
    (other / "local_only.txt").write_text("hi")
    monkeypatch.setattr(tools.settings, "AGENT_WORKSPACE", other)

    token = tools.workspace_var.set(snap)
    try:
        assert "frontend/a.css" in tools.list_files.invoke({"directory": "."})
        assert "local_only.txt" not in tools.list_files.invoke({"directory": "."})
        assert tools.read_file.invoke({"path": "frontend/a.css"}) == "1| --background: x;"
        assert tools.read_file.invoke({"path": ".env"}).startswith("Error")
        assert tools.read_file.invoke({"path": "../other/local_only.txt"}).startswith("Error")
        assert "frontend/a.css:1" in tools.grep_code.invoke({"pattern": "background"})
    finally:
        tools.workspace_var.reset(token)
    assert "local_only.txt" in tools.list_files.invoke({"directory": "."})  # back to the default


def test_graph_runs_the_locator_first():
    g = graph.build_graph().get_graph()
    edges = {(e.source, e.target) for e in g.edges}
    assert {("__start__", "locator"), ("locator", "orchestrator")} <= edges
    # every agent reports back to the orchestrator, which decides the next step (or the end)
    assert {("investigator", "orchestrator"), ("planner", "orchestrator"), ("coder", "orchestrator")} <= edges
    assert {("orchestrator", "investigator"), ("orchestrator", "planner"), ("orchestrator", "coder")} <= edges
    assert ("orchestrator", "__end__") in edges


def test_run_agents_sets_and_clears_the_workspace(tmp_path, monkeypatch):
    seen = {}

    async def fake_prepare():
        return tmp_path, "github:o/r@abc1234"

    class FakeGraph:
        async def ainvoke(self, state):
            seen["root"] = tools.workspace_var.get()
            seen["state"] = state
            return state

    monkeypatch.setattr(graph, "prepare_workspace", fake_prepare)
    monkeypatch.setattr(graph, "build_graph", lambda: FakeGraph())
    result = asyncio.run(graph.run_agents("make it red"))
    assert seen["root"] == tmp_path and result["source"] == "github:o/r@abc1234" and result["issue"] == "make it red"
    assert tools.workspace_var.get() is None  # reset afterwards
