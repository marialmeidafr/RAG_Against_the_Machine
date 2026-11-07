import json
from pathlib import Path

import pytest

from src.chunking.factory import is_supported
from src.retrieval.corpus import list_corpus_files, read_file

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "data" / "datasets" / "AnsweredQuestions"


@pytest.fixture
def fake_corpus(tmp_path: Path) -> Path:
    """A tiny corpus with files to keep and files to skip."""
    files = [
        "repo/vllm/engine.py",
        "repo/docs/guide.md",
        "repo/CMakeLists.txt",
        "repo/.gitignore",
        "repo/image.png",
        "repo/tests/test_x.py",
        "repo/.github/workflow.py",
        "repo/vllm/__pycache__/engine.py",
    ]
    for rel in files:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n")
    return tmp_path


def test_is_supported() -> None:
    assert is_supported(Path("a.py"))
    assert is_supported(Path("A.MD"))
    assert is_supported(Path("CMakeLists.txt"))
    assert not is_supported(Path("a.png"))
    assert not is_supported(Path("Makefile"))


def test_list_keeps_supported_files(fake_corpus: Path) -> None:
    names = [p.relative_to(fake_corpus).as_posix()
             for p in list_corpus_files(fake_corpus)]
    assert names == [
        "repo/CMakeLists.txt",
        "repo/docs/guide.md",
        "repo/vllm/engine.py",
    ]


def test_list_is_sorted(fake_corpus: Path) -> None:
    files = list_corpus_files(fake_corpus)
    assert files == sorted(files)


def test_exclude_dirs_is_configurable(fake_corpus: Path) -> None:
    names = {p.name for p in list_corpus_files(fake_corpus, frozenset())}
    assert "test_x.py" in names
    # hidden directories stay excluded
    assert "workflow.py" not in names


def test_folders_above_raw_dir_are_ignored(tmp_path: Path) -> None:
    # A project cloned inside a folder called "tests" must still work.
    raw = tmp_path / "tests" / "raw"
    raw.mkdir(parents=True)
    (raw / "a.py").write_text("x = 1\n")
    assert list_corpus_files(raw) == [raw / "a.py"]


def test_missing_dir_gives_empty_list(tmp_path: Path) -> None:
    assert list_corpus_files(tmp_path / "nope") == []


def test_read_file_keeps_crlf(tmp_path: Path) -> None:
    path = tmp_path / "win.md"
    path.write_bytes(b"line1\r\nline2\r\n")
    text = read_file(path)
    assert text == "line1\r\nline2\r\n"


def test_read_file_bad_encoding(tmp_path: Path) -> None:
    path = tmp_path / "bin.txt"
    path.write_bytes(b"\xff\xfe\x00bad")
    assert read_file(path) is None


def test_read_file_missing(tmp_path: Path) -> None:
    assert read_file(tmp_path / "nope.py") is None


# --- real corpus -----------------------------------------------------------

@pytest.mark.skipif(not (ROOT / "data" / "raw").exists(),
                    reason="corpus not available")
def test_ground_truth_files_are_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every file referenced by the public datasets must be indexed."""
    monkeypatch.chdir(ROOT)
    listed = {p.as_posix() for p in list_corpus_files(Path("data/raw"))}
    for name in ("dataset_code_public.json", "dataset_docs_public.json"):
        data = json.loads((DATASETS / name).read_text(encoding="utf-8"))
        for question in data["rag_questions"]:
            for source in question["sources"]:
                assert source["file_path"] in listed
