# LangGraph agents: architecture

What happens, step by step, when someone sends a request to `POST /agents/run`.

- [1. The big picture](#1-the-big-picture)
- [2. Lifecycle of one request](#2-lifecycle-of-one-request)
- [3. The graph and its shared state](#3-the-graph-and-its-shared-state)
- [4. The locator and the three agents](#4-the-locator-and-the-three-agents)
- [5. The tool loop (how every agent thinks)](#5-the-tool-loop-how-every-agent-thinks)
- [6. Tools and the GitHub API](#6-tools-and-the-github-api)
- [7. The write path: from edit to pull request](#7-the-write-path-from-edit-to-pull-request)
- [8. Safety rules](#8-safety-rules)
- [9. What comes back (response and `pr_error`)](#9-what-comes-back-response-and-pr_error)
- [10. Failure handling](#10-failure-handling)
- [11. Configuration](#11-configuration)
- [12. Known limitations](#12-known-limitations)
- [13. Where things live, and how to test](#13-where-things-live-and-how-to-test)

---

## 1. The big picture

You describe a code change in plain language, **without naming any file**. A locator first pulls the relevant code out of the GitHub repository, then three agents work on it in order, and the result is a **pull request that a human reviews and merges**. Nothing is ever merged automatically.

```mermaid
flowchart LR
    U[You: POST /agents/run<br/>plain words, no file path] --> L[1. Locator<br/>finds the relevant code]
    L --> I[2. Investigator<br/>finds the cause]
    I --> P[3. Planner<br/>decides what to change]
    P --> C[4. Coder<br/>edits files on a new branch]
    C --> PR[(Pull request<br/>on GitHub)]
    PR --> H{{You review<br/>and merge}}
```

Three external systems are involved (the snapshot and the GitHub API both come from GitHub):

| System | Used for | Configured by |
|---|---|---|
| **LLM** (Groq-hosted open model, or local llama.cpp) | Every agent's reasoning | `AGENT_LLM_*` |
| **Repo snapshot** (the target GitHub repo at `main`, downloaded per run and cached by commit) | Finding and reading code | `AGENT_SNAPSHOT_*`, `AGENT_PR_REPO` |
| **GitHub REST API** ([github_api.py](github_api.py)) | Reading commits/issues/PRs, and writing the branch + PR | `GITHUB_*`, `AGENT_PR_*` |

---

## 2. Lifecycle of one request

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI endpoint
    participant G as LangGraph
    participant LLM as LLM (Groq or llama.cpp)
    participant FS as Local file tools
    participant API as GitHub API
    participant GH as GitHub

    User->>API: POST /agents/run {issue}
    API->>G: run_agents(issue): build + invoke graph
    G->>GH: download the repo at main (cached by commit)
    Note over G: state = {issue, source}

    rect rgb(245, 245, 245)
    Note over G,FS: Node 0: locator (no LLM)
    G->>FS: rank the repo's code against the request (BM25)
    Note over G: state.candidates and candidate_files written
    end

    rect rgb(235, 245, 255)
    Note over G,API: Node 1: investigator (read-only, starts from the candidates)
    loop up to 8 steps
        G->>LLM: messages + tool list
        LLM-->>G: tool call or final answer
        G->>FS: list_files / read_file / grep_code
        G->>API: read tools (commits, issues, PRs)
    end
    Note over G: state.diagnosis written
    end

    rect rgb(235, 255, 240)
    Note over G,API: Node 2: planner (read-only)
    G->>LLM: same loop, input = issue + diagnosis
    Note over G: state.plan written
    end

    rect rgb(255, 245, 230)
    Note over G,GH: Node 3: coder (the only node that writes)
    G->>API: open write session (fixed repo)
    loop up to 8 steps
        G->>LLM: messages + coder tools
        LLM-->>G: replace_in_file(path, old_text, new_text)
        G->>API: create_branch (first edit only)
        G->>API: get file, then update file
        API->>GH: commit on agent/... branch
    end
    G->>API: create_pull_request (called by code, not by the model)
    API->>GH: open PR into main
    Note over G: state.branch, pr_url, pr_error, proposed_patch written
    end

    G-->>API: final state
    API-->>User: JSON {diagnosis, plan, proposed_patch, branch, pr_url, pr_error}
    User->>GH: reviews the PR and merges, or closes it
```

Key facts about the request:

- **One request is one graph run.** Before it starts, the repo snapshot is prepared (3 to 5 seconds the first time `main` changes, instant when cached). The graph is built fresh each time (`build_graph()` in [graph.py](graph.py)). No state is kept between requests, and there is no checkpointer.
- **The HTTP call blocks** until all three agents finish. Typical runs take 1 to 6 minutes, because each agent makes several model calls.
- **Errors rarely raise.** Most failures (model errors, GitHub errors) become *text* inside the state and the pipeline carries on. Only an unexpected exception returns HTTP 500 `{"error": ...}`.

---

## 3. The graph and its shared state

The graph is a straight line with no branches ([graph.py](graph.py)). The first step is code, not an LLM:

```mermaid
flowchart LR
    S((START)) --> locator --> investigator --> planner --> coder --> E((END))
```

All nodes read from and write to one shared dictionary, `AgentState` ([state.py](state.py)). Each node returns only the keys it owns, and LangGraph merges them in.

| Key | Written by | Meaning |
|---|---|---|
| `issue` | the request | Your text, exactly as sent |
| `source` | `run_agents` | Where the code was read from, e.g. `github:your-user/your-repo@a94a1d2` |
| `candidates` | locator | The repo code most relevant to the request: ranked chunks with line numbers |
| `candidate_files` | locator | The files those chunks come from |
| `diagnosis` | investigator | Root cause, evidence (file:line), suspected files |
| `plan` | planner | Numbered change list: file, location, edit |
| `proposed_patch` | coder | Short "DONE: ..." summary, or the reason nothing changed (or a diff, in fallback mode) |
| `branch` | coder | The `agent/...` branch holding the edits (empty if no edits) |
| `pr_url` | coder | URL of the pull request (empty if none) |
| `pr_error` | coder | Why there is no PR, if there is none |

Because the investigator's output feeds the planner and the planner's feeds the coder, **a wrong early answer can carry forward**. The coder additionally re-reads the file itself before editing, which limits the damage.

---

## 4. The locator and the three agents

**The locator is not an agent.** It uses no LLM, so it costs no model tokens and takes about 50 ms. It finds the code a plain-language request is about, so the user never has to give a file path. See [How the locator finds code](#how-the-locator-finds-code) below.

The three agents are the same loop (section 5) with a different system prompt and tool set. Prompts are in [nodes.py](nodes.py).

| Agent | Input | Tools | Output | Can write? |
|---|---|---|---|---|
| **Investigator** | `issue` + the locator's `candidates` | `list_files`, `read_file`, `grep_code` + 6 read-only GitHub tools | `diagnosis` | No |
| **Planner** | `issue` + `diagnosis` | same as investigator | `plan` | No |
| **Coder** | `issue` + `plan` | `list_files`, `read_file`, `grep_code`, **`replace_in_file`** | `proposed_patch`, `branch`, `pr_url`, `pr_error` | **Yes, but only via `replace_in_file`** |

**Investigator** starts from the locator's candidate code, verifies it with the tools, and is told *not* to propose fixes.
**Planner** confirms file contents and is told *not* to write code. It must name every file by its **exact path relative to the repository root**, which matters later: the coder may only edit files the plan names (section 8). It also receives the locator's file list.
**Coder** is told to read the exact current text, copy `old_text` exactly, change only what the plan says, make no edits if the request is only a question, and finish with `DONE: ...`.

**Fallback.** If GitHub write access is unavailable (no token, invalid token, or `AGENT_PR_ENABLED=false`), the coder makes one plain model call and returns **proposed diffs as text**. No file or branch is touched, and `pr_error` explains why.

### How the locator finds code

Implemented in [retrieval.py](retrieval.py) and [repo_snapshot.py](repo_snapshot.py).

1. **Snapshot.** `run_agents` downloads the target repo at `AGENT_PR_BASE` (`main`) from GitHub as a zip, using the same token, and unpacks it into `.agent_cache/`, keyed by the commit SHA. A later run on the same commit reuses it; when `main` moves, the next run downloads the new one. Extraction refuses path traversal and symlinks, and enforces size limits. If the download fails (no token, no network), the run falls back to your local checkout and says so in `source`.
2. **Chunks.** Text and source files are cut into overlapping 40-line windows. `node_modules`, `.git`, lock files, models, binaries and files over 500 KB are skipped.
3. **Ranking (BM25).** The request is split into words, with filler words removed ("change", "make", "the", "app"...). Identifiers are split too, so `--background`, `bgBackground` and `background_color` all match the word "background". British spellings are normalised ("colour" becomes "color").
4. **Adjustments.** A query word that appears in a file's *name* ("readme", "health") counts for much more than a text match. Notes, docs, CI files and Markdown rank lower than source code, unless the request is about them.
5. **Selection.** The best chunks, at most 2 per file, within `AGENT_CANDIDATE_CHARS` (4,500 characters), become the investigator's starting point.

The same snapshot is the workspace for `list_files`, `read_file` and `grep_code`, so the agents read exactly the code the coder will edit.

---

## 5. The tool loop (how every agent thinks)

Each agent runs `_run_with_tools()` in [nodes.py](nodes.py): a small ReAct loop written by hand (not LangGraph's prebuilt agent).

```mermaid
flowchart TD
    A([start: system prompt + user message]) --> B[shrink old tool outputs<br/>if history over 24,000 chars]
    B --> C[call the LLM]
    C -->|rate limit 429| W[wait 15s, retry up to 3 times] --> C
    C -->|rejected tool call 400| H[add a hint message:<br/>what was wrong + allowed tool names] --> D
    C -->|too large 413 / other error| X([return 'Stopped: model call failed'])
    C -->|answer, no tool calls| Z([return the answer])
    C -->|tool calls| T[run each tool call]
    T -->|same call as before| R[reply: 'already made this exact call']
    T -->|new call| O[run tool, cap output at 4,000 chars]
    R --> D{steps left?<br/>max 8}
    O --> D
    D -->|yes| B
    D -->|no| Y([return 'Stopped: step limit reached'])
```

What each guard is for:

| Guard | Why it exists |
|---|---|
| History shrinking (24,000 chars) | Old tool outputs are replaced with `[earlier tool output omitted]` so the conversation fits small context windows |
| Output cap (4,000 chars per tool result) | Large GitHub JSON or files can't blow up the context |
| Duplicate-call block | Small models loop and re-read the same file |
| Rate-limit retry | Hosted free tiers limit tokens per minute; waiting 15s usually clears it |
| Rejected-tool-call hint | Some models invent tool names or omit parameters; telling them what was wrong lets the run continue instead of losing the work |
| 413 not retried | "Request too large" can never succeed on retry |
| Step limit (`AGENT_MAX_STEPS`, 8) | Prevents endless loops |

The loop **returns a string, never raises**. A failure comes back as a text such as `Stopped: model call failed (RateLimitError)`, and that text lands in `diagnosis`, `plan` or `proposed_patch`. The next agent simply receives it as input.

---

## 6. Tools and the GitHub API

### Local file tools ([tools.py](tools.py))

Sandboxed to the run's workspace: the repo snapshot (or `AGENT_WORKSPACE`, the local checkout, if the snapshot is unavailable). Paths outside it are refused, and so are `.env`, `.git`, `.venv`, `node_modules`, `__pycache__`, `models` and `vector_store`.

| Tool | Returns |
|---|---|
| `list_files(directory)` | Up to 50 file paths |
| `read_file(path)` | File text with each line prefixed `N\| ` (the prefix is not part of the file), truncated at 12,000 chars |
| `grep_code(pattern, directory)` | Up to 50 matches as `path:line: text` |

### GitHub REST API: one module, two uses

Every GitHub call goes through one class, `GitHubClient` in [github_api.py](github_api.py) (plain REST over `httpx`, authenticated with your token). Nothing stays connected: each call is one HTTP request. The model and the code use it very differently.

```mermaid
flowchart TB
    subgraph model [What the MODEL can use]
        direction TB
        L[Local file tools]
        R["Read-only GitHub tools (6)<br/>list_commits, get_commit, list_issues,<br/>get_issue, list_pull_requests,<br/>get_pull_request"]
        W["replace_in_file (1 tool)<br/>coder only"]
    end
    subgraph code [What only the CODE can use]
        direction TB
        M["Write calls (4)<br/>create_branch, get_file,<br/>put_file, create_pull_request"]
    end
    W -->|calls, with a fixed repo, branch and base| M
    R --> GH[(GitHub)]
    M --> GH
```

- **Read tools** ([tools.py](tools.py), `build_github_tools`): history, issues and PRs, trimmed to the fields a model needs and limited to the allow-list `GITHUB_READ_TOOLS`. File reading and code search are deliberately left out: the repo snapshot covers them, and each extra tool definition uses up a small model's limited context. `load_github_tools` returns `[]` if there is no token.
- **Write calls** ([pr_tools.py](pr_tools.py), `PRSession`): **the model never sees these.** `GitHubClient` has no merge, delete or push method, so those can never be called.
- **Changing environment** touches only `.env` or `github_api.py`: GitHub Enterprise Server (`GITHUB_API_URL=https://<host>/api/v3`), a proxy (`GITHUB_PROXY`), an internal certificate authority (`GITHUB_CA_BUNDLE`), or another auth scheme such as a GitHub App (`GitHubClient.auth_headers`). Callers only use the client's methods, so tests pass a fake object instead of the network.

---

## 7. The write path: from edit to pull request

Implemented by `PRSession` in [pr_tools.py](pr_tools.py). One session lives for one coder run.

```mermaid
flowchart TD
    A[model calls replace_in_file<br/>path, old_text, new_text, replace_all] --> B{session already failed<br/>with a permission error?}
    B -->|yes| STOP[reply 'STOP: writing is not possible']
    B -->|no| C{path allowed?<br/>not .env/.git/models..., no ..}
    C -->|no| E1[reply 'Error: path not allowed']
    C -->|yes| D{path named in the<br/>request or the plan?}
    D -->|no| E2[reply 'Error: not mentioned in request or plan']
    D -->|yes| F{old_text non-empty, differs from new_text,<br/>new_text under 20,000 chars,<br/>under 5 files changed?}
    F -->|no| E3[reply 'Error: ...']
    F -->|yes| H[read the file<br/>from the branch, or from main<br/>if there is no branch yet]
    H --> I{old_text found?<br/>exact first, then<br/>ignoring indentation}
    I -->|0 times| E4[reply 'Error: not found' + closest line]
    I -->|more than once and not replace_all| E5[reply 'Error: appears N times']
    I -->|exactly once, or replace_all| G[create branch agent/slug-id from main<br/>first valid edit only]
    G --> J[replace the text, keep the file's indentation,<br/>commit the file to the branch with its SHA]
    J --> K[reply 'OK: replaced ...']
```

After the loop ends, the **code** (not the model) decides what happens next:

1. **No edits were made** → no branch, no PR. `pr_error` says so. This is the right outcome for a question such as "where is X defined?".
2. **Edits were made** → `create_pull_request` into `AGENT_PR_BASE` (`main`) from the agent branch. The PR title is `[agent] <first line of your request>`, and the body contains your request, the diagnosis, the plan, the coder's summary and the list of changed files.
3. **PR creation fails** but the branch has the edits → `pr_error` names the branch so nothing is lost.

The branch is created lazily: the first edit is validated against the file read from `main`, and only then is the branch created, so a run whose edits never apply leaves nothing on GitHub. The branch name is generated in code: `agent/<first 5 words of the request>-<6 random hex chars>`.

---

## 8. Safety rules

These are enforced in code, not left to the prompt.

| Rule | Where | What it prevents |
|---|---|---|
| Repo, base branch and branch name are fixed | `PRSession`, `AGENT_PR_*` | The model writing to another repo, or to `main` |
| The model gets only `replace_in_file` | `build_edit_tool` | Direct branch, commit or PR calls from the model |
| No merge, delete or push method exists | `GitHubClient` (github_api.py) | Anything that could change `main` without review |
| **Plan must name the file** | `replace_in_file` check | Edits to unrelated files. (Found in testing: the model once tried to edit `README.md` on an unrelated request.) |
| Path deny-list | `_check_path` | Touching `.env`, `.git`, `models`, `vector_store`, `..` paths |
| At most 5 files per run | `AGENT_PR_MAX_FILES` | Runaway changes |
| Exact-text matching | `replace_in_file` | Silent wrong edits: no match means an error, not a guess. If nothing matches exactly, it retries ignoring indentation (small models often get leading spaces wrong), and the file's own indentation is kept |
| The branch is created only after an edit is known to apply | `replace_in_file` | Empty `agent/...` branches left on GitHub by failed runs |
| Permission errors stop the run | `raise_if_error`, `session.fatal` | Hammering GitHub with writes the token can't make |
| Human review | GitHub | Everything above is just the first line; **the PR is the real control** |

Remember that a PR can still contain a wrong or incomplete change, and nothing runs tests on it automatically.

---

## 9. What comes back (response and `pr_error`)

```json
{
  "source": "github:your-user/your-repo@a94a1d2",
  "candidate_files": ["frontend/src/index.css", "frontend/index.html"],
  "diagnosis": "...",
  "plan": "...",
  "proposed_patch": "DONE: Updated the --background variable ...",
  "branch": "agent/in-frontend-src-index-css-e90198",
  "pr_url": "https://github.com/your-user/your-repo/pull/4",
  "pr_error": null
}
```

| `pr_url` | `pr_error` | Meaning |
|---|---|---|
| set | empty | Success: review the PR |
| empty | `No edits were made, so no pull request was opened.` | Normal for questions, or the model made no edit |
| empty | `...Resource not accessible by personal access token...` | The token lacks Contents / Pull requests write access on the repo |
| empty | `GitHub write access unavailable ...; diff only.` | No token, bad token, or `AGENT_PR_ENABLED=false`; `proposed_patch` holds a text diff |
| empty | `Edits are on branch X but opening the PR failed: ...` | The branch has the commits, so open the PR by hand |

`source` says which commit of the repo the agents read, and `candidate_files` lists what the locator found, which is the first thing to check when the agents pick the wrong file.

Watch the text of `diagnosis`, `plan` and `proposed_patch`: if one starts with **`Stopped:`** the agent hit an error or the step limit, which is a failure message rather than analysis. A run can still succeed overall (the planner and coder often recover from a failed investigator), but that text will also appear inside the PR description.

---

## 10. Failure handling

| Situation | What the code does | What you'll see |
|---|---|---|
| Model rate limit (HTTP 429) | Waits 15s, retries up to 3 times | `WARNING ... (rate_limit)` in the log; if still failing, `Stopped: model call failed (RateLimitError)` |
| Daily token quota used up | Same retries, then gives up | Same as above; nothing is written. Wait for the quota to refill |
| Request too large (HTTP 413), e.g. a per-minute token limit | Drops old tool output and retries once; not retried further (waiting never helps) | `WARNING ... (too_large)`; if it still fails, `Stopped: model call failed ...` |
| Model calls a tool that doesn't exist, or omits a parameter | Feeds the error back to the model and continues | `WARNING ... (bad_tool)` in the log |
| Model repeats an identical tool call | Replies "already made this exact call" | No effect except a skipped step |
| Step limit (8) reached | Returns `Stopped: step limit reached ...` | Often still fine for the coder if it already edited |
| GitHub returns 403 on a write | Marks the session fatal, stops writing | `pr_error` mentions "not accessible" |
| GitHub unreachable or token missing | Read tools are skipped; the agents continue with the local file tools | no GitHub tools in the log |
| Anything unexpected | HTTP 500 with `{"error": ...}` | Stack trace in the log |

---

## 11. Configuration

All settings live in [`backend/config.py`](../config.py) and are read from `.env` **once, at startup**. Restart the backend after changing `.env`.

| Setting | Default | Effect |
|---|---|---|
| `AGENT_LLM_BASE_URL` | empty | Empty = local llama.cpp. For Groq: `https://api.groq.com/openai/v1` |
| `AGENT_LLM_API_KEY` | empty | Key for the hosted LLM |
| `AGENT_LLM_MODEL` | empty | Model id for the agents (empty = the local `MODEL`) |
| `AGENT_MAX_STEPS` | 8 | Model calls per agent |
| `AGENT_MAX_NEW_TOKENS` | 2048 | Output limit per model call |
| `AGENT_SNAPSHOT_ENABLED` | true | Read from a GitHub snapshot (false = use `AGENT_WORKSPACE`) |
| `AGENT_SNAPSHOT_DIR` | `.agent_cache/` | Where snapshots are cached (gitignored) |
| `AGENT_CANDIDATE_CHUNKS` | 6 | Max chunks the locator hands to the investigator |
| `AGENT_CANDIDATE_CHARS` | 4500 | Max characters of candidate code |
| `AGENT_WORKSPACE` | repo root | Fallback folder when the snapshot is unavailable |
| `GITHUB_PERSONAL_ACCESS_TOKEN` | empty | Empty disables all GitHub access |
| `GITHUB_API_URL` | `https://api.github.com` | GitHub Enterprise Server: `https://<host>/api/v3` |
| `GITHUB_API_TIMEOUT` | 60 | Seconds per request |
| `GITHUB_CA_BUNDLE` | empty | PEM file of an internal certificate authority |
| `GITHUB_PROXY` | empty | e.g. `http://proxy.company.com:8080` |
| `GITHUB_READ_TOOLS` | 6 read tools | Allow-list given to the model |
| `AGENT_PR_ENABLED` | true | `false` forces diff-only mode |
| `AGENT_PR_REPO` | `your-user/your-repo` | The repo PRs are opened in |
| `AGENT_PR_BASE` | `main` | The branch PRs target |
| `AGENT_PR_BRANCH_PREFIX` | `agent/` | Prefix of generated branches |
| `AGENT_PR_MAX_FILES` | 5 | Max files changed per run |

**GitHub token permissions** (fine-grained token, repository access limited to the target repo): **Contents: Read and write** and **Pull requests: Read and write**. Reading works on public repos even with no permissions, but writing does not.

**Constants in code** ([nodes.py](nodes.py)): 24,000-char history budget, 4,000-char tool-output cap, 3 rate-limit retries of 15s.

---

## 12. Known limitations

- **The agents see `main` on GitHub, not your local files.** They read a snapshot of `AGENT_PR_REPO` at `AGENT_PR_BASE`, which is what they edit and what the PR targets. Changes you have not pushed, or committed on another branch, are invisible to them.
- **The locator is keyword-based.** It needs words that appear in the code or file names. "Change the background colour" works because the code says `background` and `color`; a request that uses different vocabulary than the code ("make it feel calmer") may not find the right file. Mention a distinctive word, or a file or variable name, if the first try picks the wrong one. Check `candidate_files` in the response.
- **Slow.** Runs take minutes, and the HTTP request stays open the whole time (Swagger shows "LOADING"). There is no streaming or progress endpoint.
- **No verification.** Nothing runs the tests, builds, or lints the change before the PR opens.
- **Edits only.** The coder can change existing files, not create or delete them.
- **Linear flow.** There is no loop back from the coder to the investigator, and no retry of a failed agent.
- **Free-tier model limits.** Hosted free tiers cap tokens per minute and per day, and some models can't handle the request size or format tool calls reliably (observed with a 27B model on Groq: it exceeded the per-minute input limit and sent malformed tool calls).
- **Garbled PR text on early failure.** If the investigator fails, the PR description shows a `Stopped: ...` message in the Diagnosis section.
- **One run at a time on a local model.** When llama.cpp is started with `--parallel 1` (as it was for local testing), concurrent runs queue behind each other. A hosted LLM does not have this limit, but it has its own rate limits.

Reasonable next steps: a **verify node** with a conditional edge (run tests, loop back to the coder on failure), per-agent model settings, a streaming progress endpoint, and omitting a failed diagnosis from the PR body.

---

## 13. Where things live, and how to test

```
backend/langraph/
├── README.md      this document
├── __init__.py    exports build_graph, run_agents
├── graph.py       the StateGraph: locator -> investigator -> planner -> coder
├── nodes.py       the three agents, prompts, LLM setup, the tool loop and its guards
├── state.py       AgentState (the shared dictionary)
├── tools.py       file tools (read the run's workspace) + read-only GitHub tools
├── retrieval.py   the locator: BM25 ranking of the repo's code against the request
├── repo_snapshot.py  downloads and caches the target repo (zip) for the agents to read
├── github_api.py  GitHubClient: the only module that talks to GitHub (REST)
├── pr_tools.py    PRSession: branch, edit, pull request; the safety checks
└── endpoint.py    POST /agents/run (registered in backend/api/routes.py)
```

**Tests** are in [`tests/agents/`](../../tests/agents/) and use fakes, so they need no network, no token and no model:

```bash
poetry run pytest tests/agents -q
```

They cover the locator (finding the right file from a request with no path, on a realistic repo layout), the snapshot (safe extraction, caching, fallback), the write path (branch creation, duplicate-match handling, blocked paths, the file limit, the plan-must-name-the-file rule, a 403 returned as text, PR targeting), the tool loop's recovery from rate limits and rejected tool calls, `read_file` line numbers, and the LLM configuration switch.

**Try it:** open http://localhost:8000/docs, choose `POST /agents/run`, and send, for example (no file path needed):

```json
{ "issue": "Change the app background color to red." }
```

**Watch it work:** the backend log prints every tool call (`tool call: ...`), branch creation (`created branch agent/...`), and every recovered model error (`WARNING ... (rate_limit)` or `(bad_tool)`).
