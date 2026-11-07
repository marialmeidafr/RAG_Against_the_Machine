import json
from pathlib import Path

import pytest

from src.chunking.base import Chunk
from src.cli import RagCLI
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.indexer import (MANIFEST_NAME, IndexBuildError,
                                   bm25_text, build_index, load_index)
from src.retrieval.store import IndexLoadError

PY = "def load_lora_adapter():\n    return 1\n\n\nclass Scheduler:\n    pass\n"
MD = "# Quickstart\nInstall vllm.\n\n# Serving\nRun the server.\n"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake project root with a tiny corpus under data/raw."""
    raw = tmp_path / "data" / "raw" / "repo"
    (raw / "vllm").mkdir(parents=True)
    (raw / "docs").mkdir()
    (raw / "tests").mkdir()
    (raw / "vllm" / "lora.py").write_text(PY)
    (raw / "docs" / "start.md").write_text(MD)
    (raw / "tests" / "test_a.py").write_text("def test(): pass\n")
    (raw / "logo.png").write_bytes(b"\x89PNG")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def build(max_size: int = 2000) -> None:
    build_index(Path("data/raw"), Path("data/processed"), max_size)


def test_bm25_text_contains_path_and_text() -> None:
    chunk = Chunk(file_path="data/raw/x.py", start=0, end=3, text="abc")
    text = bm25_text(chunk)
    assert text.startswith("data/raw/x.py")
    assert text.endswith("abc")


def test_build_creates_files(project: Path) -> None:
    build()
    out = project / "data" / "processed"
    assert {p.name for p in out.iterdir()} == {
        "store.pkl", "bm25.pkl", MANIFEST_NAME
    }


def test_build_indexes_supported_files_only(project: Path) -> None:
    store, bm25 = build_index(Path("data/raw"), Path("data/processed"), 2000)
    assert sorted(store.files) == [
        "data/raw/repo/docs/start.md",
        "data/raw/repo/vllm/lora.py",
    ]
    assert store.chunks.keys() == bm25.doc_len.keys()


def test_offsets_point_into_original_files(project: Path) -> None:
    store, _ = build_index(Path("data/raw"), Path("data/processed"), 20)
    for chunk in store.chunks.values():
        text = Path(chunk.file_path).read_text()
        assert text[chunk.start:chunk.end] == chunk.text
        assert chunk.end - chunk.start <= 20


def test_path_tokens_are_searchable(project: Path) -> None:
    store, bm25 = build_index(Path("data/raw"), Path("data/processed"), 2000)
    # "docs" only appears in the path, never in the file content
    [(cid, _)] = bm25.search("docs", k=5)
    assert store.chunks[cid].file_path.endswith("start.md")


def test_absolute_raw_dir_gives_relative_paths(project: Path) -> None:
    store, _ = build_index(project / "data" / "raw",
                           Path("data/processed"), 2000)
    assert all(p.startswith("data/raw/") for p in store.files)


def test_manifest_content(project: Path) -> None:
    build(500)
    manifest = json.loads(
        (project / "data" / "processed" / MANIFEST_NAME).read_text()
    )
    assert manifest["max_chunk_size"] == 500
    assert manifest["num_files"] == 2
    assert manifest["skipped_files"] == []
    assert manifest["exclude_dirs"] == sorted(manifest["exclude_dirs"])


def test_unreadable_file_is_skipped(project: Path) -> None:
    bad = project / "data" / "raw" / "repo" / "bad.md"
    bad.write_bytes(b"\xff\xfe\x00")
    store, _ = build_index(Path("data/raw"), Path("data/processed"), 2000)
    assert "data/raw/repo/bad.md" not in store.files


def test_empty_corpus(tmp_path: Path) -> None:
    with pytest.raises(IndexBuildError):
        build_index(tmp_path / "nope", tmp_path / "out", 2000)


def test_rebuild_overwrites(project: Path) -> None:
    build(2000)
    build(20)
    store, _ = load_index(Path("data/processed"))
    assert store.max_chunk_size == 20


# --- load_index ------------------------------------------------------------

def test_load_roundtrip(project: Path) -> None:
    built_store, built_bm25 = build_index(Path("data/raw"),
                                          Path("data/processed"), 2000)
    store, bm25 = load_index(Path("data/processed"))
    assert store.chunks == built_store.chunks
    assert bm25.search("lora", 5) == built_bm25.search("lora", 5)


def test_load_missing(tmp_path: Path) -> None:
    with pytest.raises(IndexLoadError):
        load_index(tmp_path)


def test_load_inconsistent(project: Path) -> None:
    build()
    out = Path("data/processed")
    # simulate a save interrupted between the two files
    BM25Retriever().save(out)
    with pytest.raises(IndexLoadError, match="inconsistent"):
        load_index(out)


# --- CLI -------------------------------------------------------------------

def test_cli_index(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    RagCLI().index(max_chunk_size=2000)
    assert "Ingestion complete" in capsys.readouterr().out
    load_index(Path("data/processed"))


@pytest.mark.parametrize("kwargs", [
    {"raw_dir": "does/not/exist"},
    {"raw_dir": ""},
    {"processed_dir": 42},
    {"max_chunk_size": 0},
])
def test_cli_index_errors(
    project: Path, capsys: pytest.CaptureFixture[str], kwargs: dict[str, str]
) -> None:
    RagCLI().index(**kwargs)  # type: ignore[arg-type]
    assert "Error" in capsys.readouterr().err


def test_cli_index_unwritable(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / "blocker").write_text("a file, not a directory")
    RagCLI().index(processed_dir="blocker/processed")
    assert "cannot write" in capsys.readouterr().err
