from pathlib import Path

import pytest
from pydantic import ValidationError

from src.chunking.base import Chunk, Chunker
from src.chunking.factory import PlainTextChunker, get_chunker
from src.chunking.markdown_chunker import MarkdownChunker
from src.chunking.python_chunker import PythonChunker
from src.chunking.split import line_starts, split_region

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "raw" / "vllm-0.10.1"


def assert_valid_chunks(chunks: list[Chunk], text: str, max_size: int) -> None:
    """Every chunk matches the source text and respects the size limit."""
    for c in chunks:
        assert text[c.start:c.end] == c.text
        assert 0 < c.end - c.start <= max_size
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev.end <= nxt.start


# --- split helpers ---------------------------------------------------------

def test_line_starts() -> None:
    assert line_starts("a\nbc\n\nd") == [0, 2, 5, 6]
    assert line_starts("") == [0]


def test_split_region_is_contiguous_and_bounded() -> None:
    text = "word " * 1000
    pieces = split_region(text, 0, len(text), 100)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(text)
    for (_, b), (a, _) in zip(pieces, pieces[1:]):
        assert b == a
    assert all(b - a <= 100 for a, b in pieces)


def test_split_region_without_separators() -> None:
    text = "x" * 250
    assert split_region(text, 0, 250, 100) == [(0, 100), (100, 200),
                                               (200, 250)]


# --- Chunk / Chunker -------------------------------------------------------

def test_chunk_rejects_wrong_length() -> None:
    with pytest.raises(ValidationError):
        Chunk(file_path="f", start=0, end=5, text="abc")


@pytest.mark.parametrize("size", [0, -1, 2001])
def test_chunker_rejects_bad_size(size: int) -> None:
    with pytest.raises(ValueError):
        PlainTextChunker(size)


def test_blank_text_gives_no_chunks() -> None:
    assert PlainTextChunker(100).chunk("f", "   \n\n  ") == []
    assert PythonChunker(100).chunk("f", "") == []


# --- Python ----------------------------------------------------------------

PY_SOURCE = '''import os


@decorator
def first() -> None:
    pass


class Foo:
    def method(self) -> None:
        def nested() -> None:
            pass
'''


def test_python_boundaries() -> None:
    starts = line_starts(PY_SOURCE)
    # decorator line, class line, method line; nested is not a boundary
    assert PythonChunker().boundaries(PY_SOURCE) == [
        starts[3], starts[8], starts[9]
    ]


def test_python_syntax_error_falls_back() -> None:
    text = "def broken(:\n" * 300
    chunks = PythonChunker(200).chunk("f.py", text)
    assert PythonChunker().boundaries(text) == []
    assert_valid_chunks(chunks, text, 200)


# --- Markdown --------------------------------------------------------------

MD_SOURCE = """# Title
intro
```bash
# not a heading
```
## Section
text
"""


def test_markdown_ignores_headings_in_fences() -> None:
    starts = line_starts(MD_SOURCE)
    assert MarkdownChunker().boundaries(MD_SOURCE) == [starts[0], starts[5]]


def test_markdown_small_sections_are_merged() -> None:
    chunks = MarkdownChunker(2000).chunk("f.md", MD_SOURCE)
    assert len(chunks) == 1


# --- factory ---------------------------------------------------------------

@pytest.mark.parametrize("name, cls", [
    ("a.py", PythonChunker),
    ("a.MD", MarkdownChunker),
    ("a.txt", PlainTextChunker),
])
def test_get_chunker(name: str, cls: type[Chunker]) -> None:
    assert isinstance(get_chunker(Path(name), 500), cls)


def test_get_chunker_skips_unknown() -> None:
    assert get_chunker(Path("a.png"), 500) is None


# --- real corpus -----------------------------------------------------------

@pytest.mark.skipif(not CORPUS.exists(), reason="corpus not available")
@pytest.mark.parametrize("rel", [
    "vllm/engine/arg_utils.py",
    "docs/features/lora.md",
])
@pytest.mark.parametrize("size", [2000, 500])
def test_real_files(rel: str, size: int) -> None:
    path = CORPUS / rel
    if not path.exists():
        pytest.skip(f"{rel} not in corpus")
    text = path.read_text(encoding="utf-8")
    chunker = get_chunker(path, size)
    assert chunker is not None
    chunks = chunker.chunk(str(path), text)
    assert chunks
    assert_valid_chunks(chunks, text, size)
