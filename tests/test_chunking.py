"""Tests for the markdown-aware chunker (no heavy deps required)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import chunk_note, parse_frontmatter  # noqa: E402
from src.config import ChunkingConfig  # noqa: E402

CFG = ChunkingConfig(target_chars=400, max_chars=600, overlap_chars=40, min_chars=80)


def test_frontmatter_parsing():
    text = "---\ntitle: Foo\ntags: [a, b]\n---\n# Body\nhello"
    meta, body = parse_frontmatter(text)
    assert meta["title"] == "Foo"
    assert meta["tags"] == ["a", "b"]
    assert body.startswith("# Body")


def test_heading_breadcrumb():
    text = (
        "# Paper\n## Method\n### Attention\n"
        + ("Self attention computes weighted sums of values. " * 6)
    )
    chunks = chunk_note(text, "paper.md", CFG)
    assert chunks, "expected at least one chunk"
    leaf = [c for c in chunks if c.heading_path and c.heading_path[-1] == "Attention"]
    assert leaf, "Attention section should produce a chunk"
    assert leaf[0].heading_path == ["Paper", "Method", "Attention"]
    assert "Attention" in leaf[0].citation


def test_code_fence_not_parsed_as_heading():
    text = (
        "# Title\n"
        "Intro text that is reasonably long so it forms its own chunk. " * 4
        + "\n\n```python\n# this is a comment, not a heading\nx = 1\n```\n"
    )
    chunks = chunk_note(text, "code.md", CFG)
    # The '# this is a comment' line must not create a new heading section.
    assert all("comment, not a heading" not in (c.heading_path[-1] if c.heading_path else "")
               for c in chunks)


def test_large_section_is_split():
    big = "This sentence repeats to build a large section. " * 60  # ~2800 chars
    text = f"# Big\n## Section\n{big}"
    chunks = chunk_note(text, "big.md", CFG)
    assert len(chunks) >= 2, "large section should split into multiple chunks"
    assert all(len(c.text) <= CFG.max_chars + CFG.overlap_chars + 50 for c in chunks)


def test_tiny_section_merged():
    text = "# T\n## A\nshort.\n## B\n" + ("Longer content here to exceed minimum. " * 6)
    chunks = chunk_note(text, "merge.md", CFG)
    # 'short.' is below min_chars and should be merged, not dropped.
    assert any("short." in c.text for c in chunks)


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
