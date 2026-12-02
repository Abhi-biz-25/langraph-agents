"""The locator must find the right code from a plain-language request that names no file."""

import pytest
from langraph import retrieval


@pytest.fixture
def repo(tmp_path):
    def w(rel, text):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    css = (
        "@import 'tailwindcss';\n:root {\n  --background: oklch(0.11 0.005 260);\n  --foreground: oklch(0.95 0 0);\n"
        "  --primary: oklch(0.65 0.2 250);\n  --accent: oklch(0.65 0.2 250);\n}\n"
        ".dark {\n  --background: oklch(0.11 0.005 260);\n}\n"
    )
    w("frontend/src/index.css", css)
    w(
        "frontend/src/components/chat/mode-toggle.tsx",
        "export const ModeToggle = () => <button className='bg-primary'>Mode</button>\n",
    )
    w(
        "backend/api/endpoints/health.py",
        "@router.get('/health')\nasync def health_check():\n    return {'status': 'ok'}\n",
    )
    w("backend/services/chat_service/handler.py", "def generate_answer(question):\n    return llm.answer(question)\n")
    w("README.md", "# Project\nA chatbot.\n")
    # things that must never be searched
    w("node_modules/lib/index.css", "--background: red; background background background\n")
    w(".git/config", "background background\n")
    w("poetry.lock", "background background background\n")
    w("models/readme.md", "background background\n")
    return tmp_path


def top_files(repo, query, **kw):
    return retrieval.candidate_files(retrieval.search(repo, query, **kw))


def test_request_without_a_path_finds_the_css_file(repo):
    assert top_files(repo, "change the app background color to red")[0] == "frontend/src/index.css"


def test_other_requests_find_other_files(repo):
    assert top_files(repo, "the health endpoint should also return the version")[0] == "backend/api/endpoints/health.py"
    assert (
        top_files(repo, "improve how the chat service generates an answer")[0]
        == "backend/services/chat_service/handler.py"
    )


def test_british_spelling_and_filler_words_do_not_matter(repo):
    assert top_files(repo, "please make the page background colour yellow")[0] == "frontend/src/index.css"


def test_ignored_folders_and_lockfiles_are_never_returned(repo):
    files = top_files(repo, "background", max_chunks=20)
    assert files and all(not f.startswith(("node_modules", ".git", "models")) and f != "poetry.lock" for f in files)


def test_hits_have_numbered_lines_matching_the_file(repo):
    hit = retrieval.search(repo, "background color")[0]
    assert hit.path == "frontend/src/index.css"
    assert "3|   --background: oklch(0.11 0.005 260);" in hit.text


def test_budget_and_per_file_limits(repo):
    hits = retrieval.search(repo, "background", max_chars=400)
    assert sum(len(h.text) for h in hits) <= 400 + 120
    many = retrieval.search(repo, "oklch", max_chunks=10, max_per_file=1)
    assert len({h.path for h in many}) == len(many)


def test_empty_or_meaningless_query_returns_nothing(repo):
    assert retrieval.search(repo, "") == []
    assert retrieval.search(repo, "please make the change to the app") == []  # only filler words
    assert retrieval.search(repo, "zzzxqy") == []


def test_tokenizer_splits_identifiers():
    assert retrieval.tokenize("--background") == ["background"]
    assert retrieval.tokenize("bgBackgroundColor") == ["bg", "background", "color"]
    assert retrieval.tokenize("get_user_name") == ["get", "user", "name"] or "user" in retrieval.tokenize(
        "get_user_name"
    )
    assert "the" not in retrieval.tokenize("the background")


def test_large_files_and_binary_files_are_skipped(tmp_path):
    (tmp_path / "big.py").write_text("background\n" * 60_000)
    (tmp_path / "bin.py").write_bytes(b"\xff\xfe\x00background")
    (tmp_path / "ok.py").write_text("background = 1\n")
    assert retrieval.candidate_files(retrieval.search(tmp_path, "background")) == ["ok.py"]


def test_notes_and_docs_rank_below_source_code_unless_asked_for(tmp_path):
    (tmp_path / "notes").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "notes/plan.md").write_text("primary button color primary button color\n")
    (tmp_path / "src/theme.css").write_text("primary button color primary button color\n")
    assert (
        retrieval.candidate_files(retrieval.search(tmp_path, "make the primary button color green"))[0]
        == "src/theme.css"
    )
    # but when the request is about the notes/readme, they are not demoted
    (tmp_path / "README.md").write_text("install steps install steps install steps\n")
    (tmp_path / "src/setup.py").write_text("install\n")
    assert retrieval.candidate_files(retrieval.search(tmp_path, "update the readme install steps"))[0] == "README.md"


def test_a_word_in_the_file_name_counts_for_more_than_a_text_match(tmp_path):
    (tmp_path / "health.py").write_text("def check():\n    return 1\n")
    (tmp_path / "other.py").write_text("health health health health\n")
    assert (
        retrieval.candidate_files(retrieval.search(tmp_path, "the health endpoint should return the version"))[0]
        == "health.py"
    )


def test_csv_files_are_searched(tmp_path):
    (tmp_path / "customer.csv").write_text("customer_id,first_name,country\n1,Luis,Brazil\n2,Leonie,Germany\n")
    (tmp_path / "other.py").write_text("x = 1\n")
    assert retrieval.candidate_files(retrieval.search(tmp_path, "which customer is from Germany"))[0] == "customer.csv"
