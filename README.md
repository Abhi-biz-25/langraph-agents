# LangGraph Agents

Multi-agent service (FastAPI + LangGraph). A plain-language request becomes a GitHub Pull Request that a human reviews and merges; the agents never merge.

Flow: locator (BM25 code search) -> investigator -> planner -> coder (edits through the GitHub REST API, opens the PR).
Full architecture: [backend/langraph/README.md](backend/langraph/README.md) and `backend/langraph/LangGraph-Architecture.docx`.

## Setup
```bash
export PATH="$HOME/.local/bin:$PATH"
POETRY_VIRTUALENVS_IN_PROJECT=true poetry install
cp .env.example .env      # then fill in the GitHub token, the target repo and the Groq key
```

## Run
```bash
.venv/bin/uvicorn main:app --app-dir backend --port 8000
# Swagger: http://localhost:8000/docs  ->  POST /agents/run  {"issue": "..."}
```

## Test
```bash
.venv/bin/python -m pytest tests/agents -v
```
