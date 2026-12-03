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

    # GitHub REST API (see langraph/github_api.py: every GitHub call goes through that one module)
    GITHUB_PERSONAL_ACCESS_TOKEN: str = ""  # empty disables all GitHub access
    # github.com: https://api.github.com   |   GitHub Enterprise Server: https://<host>/api/v3
    GITHUB_API_URL: str = "https://api.github.com"
    GITHUB_API_TIMEOUT: int = 60  # seconds per request
    GITHUB_CA_BUNDLE: str = ""  # path to a PEM file, for an internal certificate authority
    GITHUB_PROXY: str = ""  # e.g. http://proxy.company.com:8080
    # Read-only GitHub tools given to the agents (history, issues, PRs). File reading and code search are left out:
    # the repo snapshot already covers them. Remove names here to give the model fewer tools.
    GITHUB_READ_TOOLS: list[str] = [
        "list_commits",
        "get_commit",
        "list_issues",
        "get_issue",
        "list_pull_requests",
        "get_pull_request",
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
