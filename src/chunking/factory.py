from pathlib import Path

from src.chunking.base import Chunker
from src.chunking.markdown_chunker import MarkdownChunker
from src.chunking.python_chunker import PythonChunker


class PlainTextChunker(Chunker):
    """Fallback chunker for plain text files (no structural boundaries)."""

    def boundaries(self, text: str) -> list[int]:
        """Return no boundaries: only split_region cuts the text."""
        return []


SUPPORTED_SUFFIXES = frozenset({".py", ".md", ".txt"})


def is_supported(path: Path) -> bool:
    """Tell whether a file has an extension we know how to chunk."""
    return path.suffix.lower() in SUPPORTED_SUFFIXES


def get_chunker(path: Path, max_chunk_size: int) -> Chunker | None:
    """Pick a chunker from the file extension (None = skip file)."""
    suffix = path.suffix.lower()

    if suffix == ".py":
        return PythonChunker(max_chunk_size)
    elif suffix == ".md":
        return MarkdownChunker(max_chunk_size)
    elif suffix == ".txt":
        return PlainTextChunker(max_chunk_size)

    return None
