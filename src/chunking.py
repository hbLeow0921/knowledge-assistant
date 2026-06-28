"""Markdown-aware smart chunking.

Rather than blindly slicing notes every N characters (which routinely cuts
sentences and ideas in half), this segments along the document's own structure:

1. Strip YAML frontmatter (kept as note-level metadata).
2. Parse the note into a tree of sections defined by ATX headings (``#``..``######``).
   Fenced code blocks are protected so ``#`` inside them is never read as a heading.
3. Emit one chunk per leaf section, carrying its full heading breadcrumb
   (e.g. "Attention Is All You Need > Method > Multi-Head Attention") so each
   chunk is self-describing and citations are meaningful.
4. Sections larger than ``max_chars`` are soft-split on paragraph boundaries
   with a small overlap; tiny fragments are merged into their neighbour.

Each emitted :class:`Chunk` knows its source file, heading path, and ordinal,
which is what makes downstream answers citation-aware.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ChunkingConfig

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^(\s*)(```+|~~~+)")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass
class Chunk:
    text: str
    source: str            # relative path of the note
    title: str             # note title (frontmatter title, H1, or filename)
    heading_path: list[str]  # breadcrumb of headings to this section
    chunk_index: int       # ordinal within the note
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Human-readable source label used in answers and the UI."""
        path = self.heading_path
        # Drop a leading H1 that just repeats the note title.
        if path and path[0].strip().lower() == self.title.strip().lower():
            path = path[1:]
        if path:
            return f"{self.title} › {' › '.join(path)}"
        return self.title

    @property
    def embed_text(self) -> str:
        """Text actually embedded — prepends the breadcrumb for context."""
        prefix = self.citation
        return f"{prefix}\n\n{self.text}" if prefix else self.text


@dataclass
class _Section:
    level: int
    heading: str
    lines: list[str] = field(default_factory=list)
    path: list[str] = field(default_factory=list)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML frontmatter from the body. Best-effort, no yaml dep."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta: dict[str, Any] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            val = val.strip().strip("'\"")
            key = key.strip()
            if val.startswith("[") and val.endswith("]"):
                items = [v.strip().strip("'\"") for v in val[1:-1].split(",")]
                meta[key] = [v for v in items if v]
            elif val:
                meta[key] = val
    return meta, text[m.end():]


def _split_sections(body: str) -> list[_Section]:
    """Walk the note line by line, tracking heading nesting and code fences."""
    root = _Section(level=0, heading="", path=[])
    sections = [root]
    stack = [root]
    in_fence = False
    fence_marker = ""

    for line in body.splitlines():
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(2)[:3]
            if not in_fence:
                in_fence, fence_marker = True, marker
            elif marker == fence_marker:
                in_fence = False
            stack[-1].lines.append(line)
            continue

        if not in_fence:
            h = _HEADING_RE.match(line)
            if h:
                level = len(h.group(1))
                heading = h.group(2).strip()
                while stack and stack[-1].level >= level:
                    stack.pop()
                parent = stack[-1] if stack else root
                path = parent.path + [heading]
                sec = _Section(level=level, heading=heading, path=path)
                sections.append(sec)
                stack.append(sec)
                continue

        stack[-1].lines.append(line)

    return sections


def _soft_split(text: str, cfg: ChunkingConfig) -> list[str]:
    """Split an over-long section on blank-line (paragraph) boundaries."""
    if len(text) <= cfg.max_chars:
        return [text]

    paragraphs = re.split(r"\n\s*\n", text)
    pieces: list[str] = []
    buf = ""
    for para in paragraphs:
        candidate = f"{buf}\n\n{para}".strip() if buf else para
        if len(candidate) <= cfg.target_chars:
            buf = candidate
        else:
            if buf:
                pieces.append(buf)
            # A single paragraph bigger than max_chars: hard-wrap it.
            if len(para) > cfg.max_chars:
                pieces.extend(_hard_wrap(para, cfg))
                buf = ""
            else:
                buf = para
    if buf:
        pieces.append(buf)

    return _apply_overlap(pieces, cfg.overlap_chars)


def _hard_wrap(text: str, cfg: ChunkingConfig) -> list[str]:
    """Last resort: wrap a giant paragraph on sentence then char boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces, buf = [], ""
    for s in sentences:
        candidate = f"{buf} {s}".strip() if buf else s
        if len(candidate) <= cfg.max_chars:
            buf = candidate
        else:
            if buf:
                pieces.append(buf)
            if len(s) > cfg.max_chars:
                for i in range(0, len(s), cfg.max_chars):
                    pieces.append(s[i:i + cfg.max_chars])
                buf = ""
            else:
                buf = s
    if buf:
        pieces.append(buf)
    return pieces


def _apply_overlap(pieces: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(pieces) <= 1:
        return pieces
    out = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:]):
        tail = prev[-overlap:]
        out.append(f"{tail}\n\n{cur}")
    return out


def chunk_note(text: str, source: str, cfg: ChunkingConfig) -> list[Chunk]:
    """Chunk a single markdown note into structurally-coherent pieces."""
    meta, body = parse_frontmatter(text)

    title = meta.get("title") or _first_h1(body) or Path(source).stem

    chunks: list[Chunk] = []
    idx = 0
    pending: str | None = None        # tiny section awaiting a merge target
    pending_path: list[str] = []

    for sec in _split_sections(body):
        section_text = "\n".join(sec.lines).strip()
        if sec.heading:
            # Keep the heading text inside the chunk body too.
            section_text = (f"{'#' * sec.level} {sec.heading}\n{section_text}").strip()
        if not section_text:
            continue

        # Merge a too-small fragment forward into the next real section.
        # The combined chunk takes the *current* (deeper) section's breadcrumb.
        if pending is not None:
            section_text = f"{pending}\n\n{section_text}"
            pending = None
            pending_path = []
        sec_path = sec.path

        if len(section_text) < cfg.min_chars:
            pending = section_text
            pending_path = sec_path
            continue

        for piece in _soft_split(section_text, cfg):
            chunks.append(Chunk(
                text=piece.strip(),
                source=source,
                title=title,
                heading_path=sec_path,
                chunk_index=idx,
                metadata=meta,
            ))
            idx += 1

    # Flush a trailing small fragment (merge into last chunk if possible).
    if pending:
        if chunks:
            chunks[-1].text = f"{chunks[-1].text}\n\n{pending}".strip()
        else:
            chunks.append(Chunk(
                text=pending.strip(), source=source, title=title,
                heading_path=pending_path, chunk_index=idx, metadata=meta,
            ))

    return chunks


def _first_h1(body: str) -> str | None:
    for line in body.splitlines():
        m = _HEADING_RE.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2).strip()
    return None


def chunk_vault(vault_path: Path, glob: str, cfg: ChunkingConfig) -> list[Chunk]:
    """Chunk every markdown note under ``vault_path``."""
    all_chunks: list[Chunk] = []
    for md in sorted(vault_path.glob(glob)):
        if not md.is_file():
            continue
        rel = str(md.relative_to(vault_path))
        text = md.read_text(encoding="utf-8")
        all_chunks.extend(chunk_note(text, rel, cfg))
    return all_chunks
