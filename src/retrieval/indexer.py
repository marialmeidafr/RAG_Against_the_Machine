import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.chunking.base import Chunk
from src.chunking.factory import get_chunker
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.corpus import (DEFAULT_EXCLUDE_DIRS, list_corpus_files,
                                  read_file)
from src.retrieval.store import ChunkStore, IndexLoadError

MANIFEST_NAME = "manifest.json"


class IndexBuildError(Exception):
    """Raised when the index cannot be built (e.g. empty corpus)."""


def bm25_text(chunk: Chunk) -> str:
    """Return the text BM25 indexes for a chunk.

    The file path is prepended so a question naming a module
    ("scheduler", "lora") also matches through the path. Offsets are
    untouched: only the BM25 tokens change.
    """
    return f"{chunk.file_path}\n{chunk.text}"


def _relative_to_cwd(path: Path) -> Path:
    """Make an absolute path relative to the working directory if possible.

    The grader compares file_path verbatim with "data/raw/...", so an
    absolute raw_dir would make every result miss.
    """
    if path.is_absolute():
        try:
            return path.relative_to(Path.cwd())
        except ValueError:
            return path
    return path


def _write_manifest(processed_dir: Path, data: dict[str, Any]) -> None:
    """Atomically write the manifest, the last file of a successful build."""
    path = processed_dir / MANIFEST_NAME
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    temp_path.replace(path)


def _save_index(
    store: ChunkStore,
    bm25: BM25Retriever,
    processed_dir: Path,
    raw_dir: Path,
    exclude_dirs: frozenset[str],
    skipped: list[str],
) -> None:
    """Save the store, the BM25 index and, last, the manifest."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    bm25.save(processed_dir)
    store.save(processed_dir)
    _write_manifest(processed_dir, {
        "max_chunk_size": store.max_chunk_size,
        "raw_dir": raw_dir.as_posix(),
        "exclude_dirs": sorted(exclude_dirs),
        "num_files": len(store.files),
        "num_chunks": len(store.chunks),
        "skipped_files": skipped,
        "store_format_version": ChunkStore.FORMAT_VERSION,
        "bm25_format_version": BM25Retriever.FORMAT_VERSION,
    })


def build_index(
    raw_dir: Path,
    processed_dir: Path,
    max_chunk_size: int,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDE_DIRS,
) -> tuple[ChunkStore, BM25Retriever]:
    """Chunk every corpus file, index the chunks and save everything.

    Args:
        raw_dir: Corpus root (e.g. data/raw).
        processed_dir: Where store.pkl, bm25.pkl and manifest.json go.
        max_chunk_size: Maximum chunk length in characters.
        exclude_dirs: Directory names skipped while walking raw_dir.

    Returns:
        The freshly built store and BM25 retriever.

    Raises:
        IndexBuildError: If raw_dir holds no supported file.
        ValueError: If max_chunk_size is out of range.
        OSError: If processed_dir cannot be written.
    """
    raw_dir = _relative_to_cwd(raw_dir)
    files = list_corpus_files(raw_dir, exclude_dirs)
    if not files:
        raise IndexBuildError(f"no supported files under {raw_dir}")

    store = ChunkStore(max_chunk_size)
    bm25 = BM25Retriever()
    skipped: list[str] = []

    for path in tqdm(files, desc="Chunking", unit="file"):
        text = read_file(path)
        chunker = get_chunker(path, max_chunk_size)
        if text is None or chunker is None:
            skipped.append(path.as_posix())
            continue
        store.add_file(path.as_posix(), text, chunker)

    for chunk_id, chunk in tqdm(store.chunks.items(), desc="Tokenizing",
                                unit="chunk", total=len(store.chunks)):
        bm25.add(chunk_id, bm25_text(chunk))

    _save_index(store, bm25, processed_dir, raw_dir, exclude_dirs, skipped)
    return store, bm25


def load_index(processed_dir: Path) -> tuple[ChunkStore, BM25Retriever]:
    """Load the store and BM25 index and check they belong together.

    Raises:
        IndexLoadError: If a file is missing, corrupted, outdated or the
            two parts index different chunks (interrupted save).
    """
    store = ChunkStore.load(processed_dir)
    bm25 = BM25Retriever.load(processed_dir)
    if store.chunks.keys() != bm25.doc_len.keys():
        raise IndexLoadError(
            f"index under {processed_dir} is inconsistent, "
            "run `index` again"
        )
    return store, bm25
