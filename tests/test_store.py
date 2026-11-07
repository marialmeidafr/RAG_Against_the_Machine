import pickle
from pathlib import Path

import pytest

from src.chunking.factory import PlainTextChunker
from src.chunking.markdown_chunker import MarkdownChunker
from src.retrieval.store import ChunkStore, IndexLoadError

TEXT = "# A\n" + "alpha " * 50 + "\n# B\n" + "beta " * 50 + "\n"


def make_file(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


@pytest.fixture
def store(tmp_path: Path) -> ChunkStore:
    s = ChunkStore(max_chunk_size=200)
    path = make_file(tmp_path, "a.md", TEXT)
    s.add_file("a.md", TEXT, MarkdownChunker(200), path.stat())
    return s


# --- add / remove ----------------------------------------------------------

def test_add_file_registers_chunks(store: ChunkStore) -> None:
    entry = store.files["a.md"]
    assert entry.chunk_ids == sorted(store.chunks)
    assert entry.size == len(TEXT)
    for cid in entry.chunk_ids:
        chunk = store.chunks[cid]
        assert TEXT[chunk.start:chunk.end] == chunk.text


def test_ids_are_never_reused(store: ChunkStore, tmp_path: Path) -> None:
    old_ids = store.files["a.md"].chunk_ids
    path = tmp_path / "a.md"
    new_ids = store.add_file("a.md", TEXT, MarkdownChunker(200),
                             path.stat())
    assert not set(old_ids) & set(new_ids)
    assert min(new_ids) > max(old_ids)


def test_re_adding_replaces_old_chunks(
    store: ChunkStore, tmp_path: Path
) -> None:
    path = make_file(tmp_path, "a.md", "short text")
    new_ids = store.add_file("a.md", "short text", MarkdownChunker(200),
                             path.stat())
    assert list(store.chunks) == new_ids
    assert store.files["a.md"].chunk_ids == new_ids


def test_remove_file(store: ChunkStore) -> None:
    ids = store.files["a.md"].chunk_ids
    assert store.remove_file("a.md") == ids
    assert store.chunks == {}
    assert store.files == {}


def test_remove_unknown_file(store: ChunkStore) -> None:
    assert store.remove_file("nope.md") == []


def test_blank_file_has_no_chunks(tmp_path: Path) -> None:
    s = ChunkStore(200)
    path = make_file(tmp_path, "b.txt", "   \n")
    assert s.add_file("b.txt", "   \n", PlainTextChunker(200),
                      path.stat()) == []
    assert s.files["b.txt"].chunk_ids == []


def test_chunker_size_mismatch(tmp_path: Path) -> None:
    s = ChunkStore(2000)
    path = make_file(tmp_path, "a.md", TEXT)
    with pytest.raises(ValueError):
        s.add_file("a.md", TEXT, MarkdownChunker(500), path.stat())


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
