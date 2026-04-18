"""Multi-source retrieval: unify mnemonic memory, filesystem, and git history
into a single ranked stream of context hits.

The self-correction loop depends on retrieving the right ground-truth context
for a user query. Mnemonic's MCP recall is one source, but the Phase 1 smoke
test showed most ground truth lives elsewhere: experiment registries, CLAUDE.md
rules, study result JSONs, git commit messages. This module provides a thin
federation layer.

Design choices for the minimal version:
  - Filesystem source: keyword-based grep over configured roots. Returns the
    matching lines plus a small window of context. A future upgrade swaps
    this for a sentence-embedding index.
  - Git source: ``git log --all --grep`` over keyword-expanded query terms.
  - Memory source: mnemonic ``recall``.
  - Each source emits ``SourceHit`` records with a common schema so the
    caller can rank/display uniformly.

No hidden state; each call is a fresh query. Callers are responsible for any
caching or deduplication that makes sense for their workflow.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from crispr_lm.self_correct.daemon_tools import recall

DEFAULT_FS_ROOTS = [
    Path.home() / "Projects" / "crispr-lm" / "experiments",
    Path.home() / "Projects" / "crispr-lm" / "CLAUDE.md",
    Path.home() / ".claude" / "CLAUDE.md",
    Path.home() / ".claude" / "projects" / "-home-hubcaps-Projects-crispr-lm" / "memory",
    Path.home() / "Projects" / "crispr-lm" / "studies",
]
FS_EXTENSIONS = {".md", ".txt", ".json"}
FS_MAX_FILE_BYTES = 2_000_000
FS_CONTEXT_LINES = 2
FS_HITS_PER_FILE = 3


@dataclass
class SourceHit:
    source: str  # "memory" | "filesystem" | "git"
    title: str
    snippet: str
    score: float
    location: str = ""  # path:line, memory_id, commit sha
    metadata: dict = field(default_factory=dict)


def _tokenize(q: str) -> list[str]:
    """Extract meaningful keywords for coarse matching. Drops stopwords and
    tokens under 3 chars, lowercases. Good enough for grep-level relevance
    on a corpus this small — replace with embeddings when scale warrants."""
    stop = {
        "what", "the", "and", "for", "with", "that", "this", "have",
        "are", "was", "how", "which", "when", "where", "why", "who",
        "should", "would", "could", "can", "will", "has", "had", "been",
        "from", "into", "onto", "about", "there", "here", "these", "those",
        "any", "all", "some", "just", "now", "over", "under",
    }
    toks = re.findall(r"[A-Za-z0-9_\-]+", q.lower())
    return [t for t in toks if len(t) >= 3 and t not in stop]


def _score_line(line: str, keywords: list[str]) -> int:
    ll = line.lower()
    return sum(1 for k in keywords if k in ll)


def _iter_files(roots: list[Path]) -> list[Path]:
    out: list[Path] = []
    for r in roots:
        if not r.exists():
            continue
        if r.is_file():
            out.append(r)
            continue
        for p in r.rglob("*"):
            if p.is_file() and p.suffix in FS_EXTENSIONS:
                try:
                    if p.stat().st_size <= FS_MAX_FILE_BYTES:
                        out.append(p)
                except OSError:
                    continue
    return out


def search_filesystem(
    query: str,
    *,
    roots: list[Path] | None = None,
    limit: int = 5,
) -> list[SourceHit]:
    """Grep-with-context over configured roots. Ranked by keyword density."""
    keywords = _tokenize(query)
    if not keywords:
        return []
    roots = roots or DEFAULT_FS_ROOTS
    hits: list[SourceHit] = []
    for fp in _iter_files(roots):
        try:
            text = fp.read_text(errors="ignore")
        except OSError:
            continue
        lines = text.splitlines()
        scored = []
        for i, line in enumerate(lines):
            s = _score_line(line, keywords)
            if s >= 2:  # need at least 2 keyword hits on a line
                scored.append((s, i))
        scored.sort(reverse=True)
        for s, i in scored[:FS_HITS_PER_FILE]:
            lo = max(0, i - FS_CONTEXT_LINES)
            hi = min(len(lines), i + FS_CONTEXT_LINES + 1)
            snippet = "\n".join(lines[lo:hi])
            hits.append(
                SourceHit(
                    source="filesystem",
                    title=fp.name,
                    snippet=snippet,
                    score=float(s),
                    location=f"{fp}:{i + 1}",
                    metadata={"path": str(fp), "line": i + 1},
                )
            )
    hits.sort(key=lambda h: -h.score)
    return hits[:limit]


def search_git(
    query: str,
    *,
    repo_dir: Path | None = None,
    limit: int = 5,
) -> list[SourceHit]:
    """Keyword-expanded ``git log --grep`` over the repo's full history."""
    keywords = _tokenize(query)
    if not keywords:
        return []
    repo_dir = repo_dir or Path.cwd()
    pattern = "|".join(re.escape(k) for k in keywords[:8])
    try:
        out = subprocess.run(
            [
                "git", "-C", str(repo_dir),
                "log", "--all", "-i", "-E",
                f"--grep={pattern}", "--pretty=format:%H\t%s",
                "-n", str(limit * 3),
            ],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []
    hits: list[SourceHit] = []
    for line in out.stdout.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        sha, subject = parts
        score = _score_line(subject, keywords)
        if score == 0:
            continue
        hits.append(
            SourceHit(
                source="git",
                title=subject[:120],
                snippet=subject,
                score=float(score),
                location=sha[:10],
                metadata={"sha": sha},
            )
        )
    hits.sort(key=lambda h: -h.score)
    return hits[:limit]


def search_memory(
    query: str,
    *,
    limit: int = 5,
    project: str | None = None,
) -> list[SourceHit]:
    """Wrap mnemonic recall into the common SourceHit schema."""
    payload = recall(query, limit=limit, project=project)
    mems = payload.get("memories") if isinstance(payload, dict) else None
    if not mems:
        return []
    hits: list[SourceHit] = []
    for m in mems:
        summary = m.get("summary") or m.get("content") or ""
        hits.append(
            SourceHit(
                source="memory",
                title=(m.get("summary") or "memory")[:120],
                snippet=summary[:600],
                score=float(m.get("score", 0.0) or 0.0),
                location=m.get("id", ""),
                metadata={
                    "project": m.get("project"),
                    "type": m.get("type"),
                    "created": m.get("created"),
                },
            )
        )
    return hits


def unified_retrieve(
    query: str,
    *,
    limit_per_source: int = 5,
    project: str | None = None,
    repo_dir: Path | None = None,
    fs_roots: list[Path] | None = None,
) -> dict[str, list[SourceHit]]:
    """Fan out to all sources. Returns a dict keyed by source name."""
    return {
        "memory": search_memory(query, limit=limit_per_source, project=project),
        "filesystem": search_filesystem(query, limit=limit_per_source, roots=fs_roots),
        "git": search_git(query, limit=limit_per_source, repo_dir=repo_dir),
    }
