# LangGraph Agents

Multi-agent service (FastAPI + LangGraph). A plain-language request becomes a GitHub Pull Request that a human reviews and merges; the agents never merge.

Flow: locator (BM25 code search) -> investigator -> planner -> coder (edits via GitHub MCP, opens the PR).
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

## Troubleshooting

**Port 8000 already in use**

The default FastAPI server runs on port 8000. If you see an error like:

```
OSError: [Errno 98] Address already in use
```

then another process is already bound to that port.

* **Option 1 – Use a different port**  
  Run the server on another free port, e.g.:

  ```bash
  .venv/bin/uvicorn main:app --app-dir backend --port 8001
  ```

  Update any client URLs accordingly (e.g., `http://localhost:8001/docs`).

* **Option 2 – Free the existing port**  
  Find the PID using the port and terminate it:

  ```bash
  # Linux / macOS
  lsof -i :8000
  kill -9 <PID>
  
  # Windows (PowerShell)
  netstat -a -n -o | findstr :8000
  taskkill /PID <PID> /F
  ```

After freeing the port, rerun the original command from the **Run** section.

## Test
```bash
.venv/bin/python -m pytest tests/agents -v
```
