import pickle
from pathlib import Path

import pytest

from src.chunking.factory import PlainTextChunker
from src.chunking.markdown_chunker import MarkdownChunker
from src.retrieval.store import ChunkStore, IndexLoadError

TEXT = "# A\n" + "alpha " * 50 + "\n# B\n" + "beta " * 50 + "\n"


@pytest.fixture
def store() -> ChunkStore:
    s = ChunkStore(max_chunk_size=200)
    s.add_file("a.md", TEXT, MarkdownChunker(200))
    return s


# --- add -----------------------------------------------------------------

def test_add_file_registers_chunks(store: ChunkStore) -> None:
    entry = store.files["a.md"]
    assert entry.chunk_ids == sorted(store.chunks)
    for cid in entry.chunk_ids:
        chunk = store.chunks[cid]
        assert TEXT[chunk.start:chunk.end] == chunk.text


def test_adding_a_file_twice_is_refused(store: ChunkStore) -> None:
    with pytest.raises(ValueError, match="already indexed"):
        store.add_file("a.md", TEXT, MarkdownChunker(200))


def test_blank_file_has_no_chunks() -> None:
    s = ChunkStore(200)
    assert s.add_file("b.txt", "   \n", PlainTextChunker(200)) == []
    assert s.files["b.txt"].chunk_ids == []


def test_chunker_size_mismatch() -> None:
    s = ChunkStore(2000)
    with pytest.raises(ValueError):
        s.add_file("a.md", TEXT, MarkdownChunker(500))


# --- save / load -----------------------------------------------------------

def test_save_load_roundtrip(store: ChunkStore, tmp_path: Path) -> None:
    out = tmp_path / "processed"
    store.save(out)
    loaded = ChunkStore.load(out)
    assert loaded.chunks == store.chunks
    assert loaded.files == store.files
    assert loaded.next_id == store.next_id
    assert loaded.max_chunk_size == store.max_chunk_size
    assert not list(out.glob("*.tmp"))


def test_load_missing(tmp_path: Path) -> None:
    with pytest.raises(IndexLoadError, match="run `index` first"):
        ChunkStore.load(tmp_path)


@pytest.mark.parametrize("content", [b"", b"garbage", b"\x80\x04trunc"])
def test_load_corrupted(tmp_path: Path, content: bytes) -> None:
    (tmp_path / ChunkStore.FILE_NAME).write_bytes(content)
    with pytest.raises(IndexLoadError):
        ChunkStore.load(tmp_path)


def test_load_wrong_object(tmp_path: Path) -> None:
    with open(tmp_path / ChunkStore.FILE_NAME, "wb") as f:
        pickle.dump({"not": "a store"}, f)
    with pytest.raises(IndexLoadError):
        ChunkStore.load(tmp_path)


def test_load_outdated_version(store: ChunkStore, tmp_path: Path) -> None:
    store.format_version = ChunkStore.FORMAT_VERSION - 1
    store.save(tmp_path)
    with pytest.raises(IndexLoadError, match="outdated"):
        ChunkStore.load(tmp_path)
