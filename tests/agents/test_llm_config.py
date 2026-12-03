from langraph import nodes


def test_defaults_to_local_llama(monkeypatch):
    for k in ("AGENT_LLM_BASE_URL", "AGENT_LLM_API_KEY", "AGENT_LLM_MODEL"):
        monkeypatch.setattr(nodes.settings, k, "")
    llm = nodes._llm()
    assert llm.openai_api_base.endswith("/v1") and "8080" in llm.openai_api_base
    assert llm.model_name == nodes.settings.MODEL


def test_hosted_endpoint_overrides_local(monkeypatch):
    monkeypatch.setattr(nodes.settings, "AGENT_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(nodes.settings, "AGENT_LLM_API_KEY", "k")
    monkeypatch.setattr(nodes.settings, "AGENT_LLM_MODEL", "some-model")
    llm = nodes._llm()
    assert llm.openai_api_base == "https://api.groq.com/openai/v1"
    assert llm.model_name == "some-model"
    assert llm.max_retries == 4


def test_github_tools_that_duplicate_the_snapshot_are_not_given_to_the_model():
    names = set(nodes.settings.GITHUB_READ_TOOLS)
    assert {"get_file_contents", "search_code"}.isdisjoint(names)  # the agents read code from the snapshot
    assert {"list_commits", "get_commit", "list_issues", "get_issue"} <= names
