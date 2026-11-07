import os
from pathlib import Path

import pytest

from src.cli import RagCLI
from src.retrieval.indexer import build_index, load_index, update_index
from src.service import RagService

PY = "def load_lora_adapter():\n    return 1\n\n\nclass Scheduler:\n    pass\n"
MD = "# Quickstart\nInstall vllm.\n\n# Serving\nRun the server.\n"
RAW = Path("data/raw")
OUT = Path("data/processed")


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake project root with a tiny corpus under data/raw."""
    raw = tmp_path / "data" / "raw" / "repo"
    raw.mkdir(parents=True)
    (raw / "lora.py").write_text(PY)
    (raw / "start.md").write_text(MD)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def touch_later(path: Path) -> None:
    """Move a file's mtime forward, as an edit a second later would."""
    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 1))


def search_all(query: str) -> list[tuple[str, int, int]]:
    """Search the saved index and return plain (path, start, end)."""
    return [(s.file_path, s.first_character_index, s.last_character_index)
            for s in RagService(OUT, use_cache=False).search(query, 10)]


def test_first_run_builds_everything(project: Path) -> None:
    _, _, update = update_index(RAW, OUT, 2000)
    assert update.rebuilt and update.added == 2


def test_nothing_changed(project: Path) -> None:
    update_index(RAW, OUT, 2000)
    build_id = (OUT / "manifest.json").read_text()
    _, _, update = update_index(RAW, OUT, 2000)
    assert not update.rebuilt
    assert (update.added, update.changed, update.removed,
            update.unchanged) == (0, 0, 0, 2)
    # nothing to save: the index (and the caches tied to it) stay valid
    assert (OUT / "manifest.json").read_text() == build_id


def test_changed_added_and_removed_files(project: Path) -> None:
    update_index(RAW, OUT, 2000)
    repo = project / "data" / "raw" / "repo"
    (repo / "lora.py").write_text(PY + "\n\ndef unload_adapter():\n    pass\n")
    touch_later(repo / "lora.py")
    (repo / "new.md").write_text("# Speculative decoding\nDraft model.\n")
    (repo / "start.md").unlink()

    _, _, update = update_index(RAW, OUT, 2000)
    assert (update.added, update.changed, update.removed,
            update.unchanged) == (1, 1, 1, 0)
    assert search_all("unload_adapter")
    assert search_all("speculative decoding")
    assert search_all("quickstart") == []


def test_update_matches_a_full_rebuild(project: Path) -> None:
    update_index(RAW, OUT, 2000)
    repo = project / "data" / "raw" / "repo"
    (repo / "start.md").write_text(MD + "\n# Deploy\nUse Kubernetes.\n")
    touch_later(repo / "start.md")
    update_index(RAW, OUT, 2000)
    store, bm25 = load_index(OUT)
    queries = ["lora adapter", "kubernetes deploy", "scheduler", "serving"]
    incremental = {q: search_all(q) for q in queries}

    build_index(RAW, OUT, 2000)
    assert {q: search_all(q) for q in queries} == incremental
    assert store.chunks.keys() == bm25.doc_len.keys()


def test_other_settings_trigger_a_rebuild(project: Path) -> None:
    update_index(RAW, OUT, 2000)
    store, _, update = update_index(RAW, OUT, 20)
    assert update.rebuilt
    assert store.max_chunk_size == 20


def test_cli_index_reports_the_update(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = RagCLI()
    cli.index()
    assert "Full build" in capsys.readouterr().out
    cli.index()
    assert "1 changed" not in capsys.readouterr().out
    touch_later(project / "data" / "raw" / "repo" / "lora.py")
    cli.index()
    assert "1 changed" in capsys.readouterr().out
    cli.index(full=True)
    assert "Full build" in capsys.readouterr().out
    cli.index(full="yes")  # type: ignore[arg-type]
    assert "Error" in capsys.readouterr().err
