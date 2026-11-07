from pathlib import Path

import pytest

from src.cli import RagCLI
from src.generation.context import SourceReader, SourceText
from src.generation.prompt import build_messages, fit_contexts
from src.models import MinimalSource


def make_context(text: str, path: str = "f.md") -> SourceText:
    source = MinimalSource(file_path=path, first_character_index=0,
                           last_character_index=len(text))
    return SourceText(source=source, text=text)


def count_chars(text: str) -> int:
    return len(text)


def test_fit_contexts_keeps_rank_order_within_budget() -> None:
    contexts = [make_context("a" * 50), make_context("b" * 50),
                make_context("c" * 5)]
    snippets = fit_contexts(contexts, count_chars, 170)
    assert len(snippets) == 2
    assert "[1]" in snippets[0] and "[2]" in snippets[1]


def test_fit_contexts_cuts_an_oversized_top_snippet() -> None:
    snippets = fit_contexts([make_context("a" * 500)], count_chars, 100)
    assert len(snippets) == 1
    assert len(snippets[0]) <= 100


def test_build_messages_handles_no_context() -> None:
    messages = build_messages("  Why?  ", [])
    assert messages[0]["role"] == "system"
    assert "no snippet" in messages[1]["content"]
    assert "Question: Why?" in messages[1]["content"]


def test_source_reader(tmp_path: Path) -> None:
    file = tmp_path / "doc.md"
    file.write_text("hello world")
    reader = SourceReader()
    found = reader.read(MinimalSource(file_path=str(file),
                                      first_character_index=6,
                                      last_character_index=11))
    assert found is not None and found.text == "world"
    missing = MinimalSource(file_path=str(tmp_path / "nope.md"),
                            first_character_index=0,
                            last_character_index=5)
    assert reader.read_all([missing]) == []


@pytest.mark.parametrize("option", [
    {"max_context_tokens": 0}, {"max_new_tokens": "x"},
    {"model_name": ""},
])
def test_answer_dataset_rejects_bad_options(
    capsys: pytest.CaptureFixture[str], tmp_path: Path,
    option: dict[str, object],
) -> None:
    results = tmp_path / "results.json"
    results.write_text('{"search_results": [], "k": 5}')
    RagCLI().answer_dataset(str(results), save_directory=str(tmp_path),
                            **option)  # type: ignore[arg-type]
    assert "Error" in capsys.readouterr().err


def test_evaluate_missing_file(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    RagCLI().evaluate(str(tmp_path / "a.json"), str(tmp_path / "b.json"))
    assert "not found" in capsys.readouterr().err
