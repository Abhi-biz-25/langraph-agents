from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_PATH = Path(__file__).parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_PATH / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    PROJECT_NAME: str = "LangGraph Agents"
    VERSION: str = "0.1.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    # Only used when AGENT_LLM_BASE_URL is empty (agents then talk to a local llama.cpp server)
    LLAMA_SERVER_BASE_URL: str = "http://localhost:8080"
    LLAMA_SERVER_TIMEOUT: int = 300
    MODEL: str = "local-model"  # model name sent to the local llama.cpp server
    MAX_NEW_TOKENS: int = 512

    # Agents (LangGraph) Configuration
    AGENT_WORKSPACE: Path = ROOT_PATH  # fallback folder if the GitHub snapshot cannot be fetched
    AGENT_MAX_STEPS: int = 8
    AGENT_MAX_NEW_TOKENS: int = 2048

    # Where the agents read code from: a snapshot of AGENT_PR_REPO@AGENT_PR_BASE downloaded from GitHub
    AGENT_SNAPSHOT_ENABLED: bool = True
    AGENT_SNAPSHOT_DIR: Path = ROOT_PATH / ".agent_cache"
    # The locator step: how much repo code is handed to the investigator as a starting point
    AGENT_CANDIDATE_CHUNKS: int = 6
    AGENT_CANDIDATE_CHARS: int = 4500

    # GitHub MCP (hosted server). Disabled unless a token is set.
    GITHUB_PERSONAL_ACCESS_TOKEN: str = ""
    GITHUB_MCP_URL: str = "https://api.githubcopilot.com/mcp/"
    GITHUB_MCP_TOOLSETS: str = "repos,issues,pull_requests"
    # Only these (read-only) tools are given to the agents
    GITHUB_MCP_TOOLS: list[str] = [
        "list_commits",
        "get_commit",
        "list_issues",
        "issue_read",
        "list_pull_requests",
        "pull_request_read",
    ]

    # LLM used by the agents. Empty = the local llama.cpp server above.
    # For Groq: AGENT_LLM_BASE_URL=https://api.groq.com/openai/v1, AGENT_LLM_API_KEY=<key>, AGENT_LLM_MODEL=<model id>
    AGENT_LLM_BASE_URL: str = ""
    AGENT_LLM_API_KEY: str = ""
    AGENT_LLM_MODEL: str = ""

    # Agent pull requests: the coder edits files on a new branch and opens a PR (never merges)
    AGENT_PR_ENABLED: bool = True
    AGENT_PR_REPO: str = "OWNER/REPO"  # set this in .env; fixed, the model cannot choose it
    AGENT_PR_BASE: str = "main"
    AGENT_PR_BRANCH_PREFIX: str = "agent/"
    AGENT_PR_MAX_FILES: int = 5


settings = Settings()
