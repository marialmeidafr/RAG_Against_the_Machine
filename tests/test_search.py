import json
from pathlib import Path

import pytest

from src.cli import RagCLI
from src.models import RagDataset, StudentSearchResults, UnansweredQuestion
from src.retrieval.indexer import build_index
from src.retrieval.store import IndexLoadError
from src.service import RagService

PY = "def load_lora_adapter():\n    return 1\n\n\nclass Scheduler:\n    pass\n"
MD = "# Quickstart\nInstall vllm.\n\n# Serving\nRun the server.\n"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake project with a built index and a small dataset."""
    raw = tmp_path / "data" / "raw" / "repo"
    (raw / "vllm").mkdir(parents=True)
    (raw / "docs").mkdir()
    (raw / "vllm" / "lora.py").write_text(PY)
    (raw / "docs" / "start.md").write_text(MD)
    monkeypatch.chdir(tmp_path)
    build_index(Path("data/raw"), Path("data/processed"), 2000)

    dataset = RagDataset(rag_questions=[
        UnansweredQuestion(question_id="q1", question="load lora adapter"),
        UnansweredQuestion(question_id="q2", question="install quickstart"),
        UnansweredQuestion(question_id="q3", question="zzzqqq"),
    ])
    path = tmp_path / "data" / "datasets" / "UnansweredQuestions"
    path.mkdir(parents=True)
    (path / "ds.json").write_text(dataset.model_dump_json())
    return tmp_path


DATASET = "data/datasets/UnansweredQuestions/ds.json"


# --- RagService ------------------------------------------------------------

def test_service_search(project: Path) -> None:
    sources = RagService().search("load lora adapter", k=5)
    assert sources[0].file_path == "data/raw/repo/vllm/lora.py"
    text = Path(sources[0].file_path).read_text()
    assert sources[0].last_character_index <= len(text)
    assert all(s.last_character_index - s.first_character_index <= 2000
               for s in sources)


def test_service_respects_k(project: Path) -> None:
    assert len(RagService().search("lora quickstart server", k=1)) == 1


def test_service_no_match(project: Path) -> None:
    assert RagService().search("zzzqqq", k=5) == []


def test_service_loads_index_once(project: Path) -> None:
    service = RagService()
    service.search("lora", 1)
    store = service._store
    service.search("vllm", 1)
    assert service._store is store


def test_service_missing_index(tmp_path: Path) -> None:
    with pytest.raises(IndexLoadError):
        RagService(tmp_path).search("lora", 5)


def test_service_search_dataset(project: Path) -> None:
    dataset = RagDataset.model_validate_json(Path(DATASET).read_text())
    results = RagService().search_dataset(dataset, k=3)
    assert results.k == 3
    assert [r.question_id for r in results.search_results] == [
        "q1", "q2", "q3"
    ]
    assert results.search_results[2].retrieved_sources == []


# --- CLI search ------------------------------------------------------------

def test_cli_search_prints_sources(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    RagCLI().search("load lora adapter", k=2)
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("data/raw/repo/vllm/lora.py [0:")


def test_cli_search_no_match(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    RagCLI().search("zzzqqq")
    assert "No matching source" in capsys.readouterr().out


def test_cli_search_without_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    RagCLI().search("lora", processed_dir=str(tmp_path))
    assert "run `index` first" in capsys.readouterr().err


# --- CLI search_dataset ----------------------------------------------------

def test_cli_search_dataset_writes_output(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = "data/output/search_results/UnansweredQuestions"
    RagCLI().search_dataset(DATASET, k=5, save_directory=out_dir)
    out_file = Path(out_dir) / "ds.json"
    assert f"Saved student_search_results to {out_file}" in (
        capsys.readouterr().out
    )
    results = StudentSearchResults.model_validate_json(out_file.read_text())
    assert results.k == 5
    assert len(results.search_results) == 3
    assert set(json.loads(out_file.read_text())) == {"search_results", "k"}


def test_cli_search_dataset_without_index(
    project: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    RagCLI().search_dataset(DATASET, save_directory=str(tmp_path / "o"),
                            processed_dir=str(tmp_path / "none"))
    assert "Error" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_search_dataset_unwritable(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    Path("blocker").write_text("a file")
    RagCLI().search_dataset(DATASET, save_directory="blocker/out")
    assert "Error" in capsys.readouterr().err


@pytest.mark.parametrize("k", [0, -1, "x"])
def test_cli_search_dataset_bad_k(
    project: Path, capsys: pytest.CaptureFixture[str], k: int
) -> None:
    RagCLI().search_dataset(DATASET, k=k)
    assert "Error" in capsys.readouterr().err
