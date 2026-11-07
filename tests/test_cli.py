from pathlib import Path

import pytest

from src.cli import RagCLI


@pytest.fixture
def cli() -> RagCLI:
    return RagCLI()


def test_index_rejects_bad_size(
    cli: RagCLI, capsys: pytest.CaptureFixture[str]
) -> None:
    for bad in (0, 2001, "abc", True):
        cli.index(max_chunk_size=bad)  # type: ignore[arg-type]
        assert "Error" in capsys.readouterr().err


@pytest.mark.parametrize("query, k", [
    ("", 5), ("   ", 5), ("ok", 0), ("ok", -3), ("ok", "x"),
])
def test_search_and_answer_degenerate(
    cli: RagCLI, capsys: pytest.CaptureFixture[str], query: str, k: int
) -> None:
    cli.search(query, k=k)
    assert "Error" in capsys.readouterr().err
    cli.answer(query, k=k)
    assert "Error" in capsys.readouterr().err


def test_search_dataset_missing_file(
    cli: RagCLI, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cli.search_dataset(str(tmp_path / "nope.json"),
                       save_directory=str(tmp_path))
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["{not json", '{"foo": 1}', ""])
def test_search_dataset_malformed_json(
    cli: RagCLI, capsys: pytest.CaptureFixture[str],
    tmp_path: Path, content: str
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(content)
    cli.search_dataset(str(bad), save_directory=str(tmp_path))
    assert "not a valid" in capsys.readouterr().err


def test_answer_dataset_directory_as_input(
    cli: RagCLI, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cli.answer_dataset(str(tmp_path), save_directory=str(tmp_path))
    assert "Error" in capsys.readouterr().err
