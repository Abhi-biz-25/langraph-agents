"""The locator: find the code in the repository that a plain-language request is about.

No LLM and no embeddings: the repo's text files are cut into overlapping line windows and ranked against the
request with BM25. Identifiers are split so `--background`, `bgBackground` and `background_color` all match
the word "background". The best chunks are handed to the investigator as a starting point.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TEXT_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".css",
    ".scss",
    ".html",
    ".md",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".ini",
    ".cfg",
    ".sh",
    ".sql",
    ".csv",
    ".txt",
    ".env.example",
    ".mdx",
    ".vue",
    ".svelte",
}
SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".cache",
    ".agent_cache",
    "models",
    "vector_store",
    ".idea",
    ".vscode",
    "coverage",
}
SKIP_NAMES = {"poetry.lock", "yarn.lock", "package-lock.json", "pnpm-lock.yaml", "uv.lock"}
MAX_FILE_BYTES = 500_000
CHUNK_LINES = 40
CHUNK_STEP = 30

STOPWORDS = set(
    """a an and are as at be but by can change changes changing code could do does file files fix for from get give
    have how i if in into is it its just let like make makes me more my need new not now of on one only or other our
    out please set should so some than that the their them then there these this those to up us use want was we what
    when where which while will with would you your app application update updates updating add adding remove
    edit modify modifying turn""".split()
)
SYNONYMS = {"colour": "color", "colours": "colors"}
# Notes, docs and CI files rarely hold the code a request is about, so they rank lower unless asked for.
LOW_PRIORITY_DIRS = ("notes/", "docs/", ".github/", "experiments/", "images/")
LOW_PRIORITY_FACTOR = 0.6
DOC_WORDS = {"readme", "docs", "doc", "documentation", "note", "notes", "markdown", "workflow", "ci", "github"}


def _prior(path: str, terms: list[str]) -> float:
    """Score multiplier for a file.

    Source code scores 1.0; notes/docs score lower unless the query is about them. A query word that is part of
    the file's own name ("readme", "health", "index") counts for much more than a match in its text.
    """
    boost = 1.0 + 0.8 * len(set(tokenize(path.rsplit("/", 1)[-1])) & set(terms))
    if DOC_WORDS & set(terms):
        return boost
    if path.startswith(LOW_PRIORITY_DIRS) or path.lower().endswith(".md"):
        return LOW_PRIORITY_FACTOR * boost
    return boost


@dataclass
class Hit:
    path: str
    start: int
    end: int
    score: float
    text: str


def tokenize(text: str) -> list[str]:
    """Lower-case words, splitting camelCase, snake_case, kebab-case and punctuation."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*|\d+", text)
    out = []
    for w in words:
        w = SYNONYMS.get(w.lower(), w.lower())
        if len(w) >= 2 and not w.isdigit() and w not in STOPWORDS:
            out.append(w)
    return out


def _iter_files(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in SKIP_NAMES:
            continue
        rel = p.relative_to(root)
        if SKIP_DIRS & set(rel.parts):
            continue
        suffix = p.suffix.lower()
        if suffix not in TEXT_EXTENSIONS and p.name not in {"Dockerfile", "Makefile", ".env.example"}:
            continue
        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        yield p, rel


def _chunks(root: Path):
    for p, rel in _iter_files(root):
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        if not lines:
            continue
        for start in range(0, len(lines), CHUNK_STEP):
            window = lines[start : start + CHUNK_LINES]
            yield str(rel), start + 1, start + len(window), window
            if start + CHUNK_LINES >= len(lines):
                break


def _rank(root: Path, terms: list[str]) -> list[Hit]:
    """BM25 score every chunk of the repo against the query terms; best first."""
    docs: list[tuple[str, int, int, list[str], Counter, int]] = []
    df: Counter = Counter()
    for path, start, end, window in _chunks(root):
        # the file path counts too, so "frontend css" can pull in files by name
        tokens = tokenize("\n".join(window)) + tokenize(path)
        tf = Counter(tokens)
        docs.append((path, start, end, window, tf, len(tokens)))
        for t in set(tf) & set(terms):
            df[t] += 1
    if not docs:
        return []
    n = len(docs)
    avg_len = sum(d[5] for d in docs) / n or 1.0
    k1, b = 1.5, 0.75
    scored = []
    for path, start, end, window, tf, length in docs:
        score = 0.0
        for t in terms:
            f = tf.get(t, 0)
            if f:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg_len))
        score *= _prior(path, terms)
        if score > 0:
            text = "\n".join(f"{start + i}| {ln}" for i, ln in enumerate(window))
            scored.append(Hit(path, start, end, score, text))
    scored.sort(key=lambda h: h.score, reverse=True)
    return scored


def _select(scored: list[Hit], max_chunks: int, max_chars: int, max_per_file: int) -> list[Hit]:
    """Take the best chunks within the budget, at most `max_per_file` from any one file."""
    hits: list[Hit] = []
    per_file: Counter = Counter()
    used = 0
    for h in scored:
        if per_file[h.path] >= max_per_file:
            continue
        cost = len(h.text) + len(h.path) + 30
        if hits and used + cost > max_chars:
            continue
        if not hits and cost > max_chars:  # always return at least one, trimmed
            h = Hit(h.path, h.start, h.end, h.score, h.text[: max_chars - len(h.path) - 60] + "\n...[truncated]")
            cost = max_chars
        hits.append(h)
        per_file[h.path] += 1
        used += cost
        if len(hits) >= max_chunks:
            break
    return hits


def search(root: Path, query: str, max_chunks: int = 6, max_chars: int = 4500, max_per_file: int = 2) -> list[Hit]:
    """Rank the repo's chunks against the query (BM25) and return the best ones."""
    terms = list(dict.fromkeys(tokenize(query)))
    if not terms:
        return []
    return _select(_rank(root, terms), max_chunks, max_chars, max_per_file)


def format_hits(hits: list[Hit]) -> str:
    return "\n\n".join(f"### {h.path} (lines {h.start}-{h.end})\n{h.text}" for h in hits)


def candidate_files(hits: list[Hit]) -> list[str]:
    return list(dict.fromkeys(h.path for h in hits))
