from pathlib import Path

import pytest

from src.cache import JsonCache, make_key
from src.generation.context import SourceText
from src.generation.generator import AnswerGenerator
from src.models import MinimalSource
from src.retrieval.indexer import build_index
from src.service import SEARCH_CACHE_NAME, RagService

OUT = Path("data/processed")


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake project with a built index."""
    raw = tmp_path / "data" / "raw" / "repo"
    raw.mkdir(parents=True)
    (raw / "lora.py").write_text("def load_lora_adapter():\n    pass\n")
    (raw / "start.md").write_text("# Quickstart\nInstall vllm.\n")
    monkeypatch.chdir(tmp_path)
    build_index(Path("data/raw"), OUT, 2000)
    return tmp_path


def test_make_key_is_stable() -> None:
    assert make_key("a", 1) == make_key("a", 1)
    assert make_key("a", 1) != make_key("a", 2)


def test_json_cache_roundtrip(tmp_path: Path) -> None:
    cache = JsonCache(tmp_path / "c.json", "v1")
    assert cache.get("k") is None
    cache.set("k", [1, 2])
    cache.save()
    reloaded = JsonCache(tmp_path / "c.json", "v1")
    assert reloaded.get("k") == [1, 2]
    assert (reloaded.hits, reloaded.misses) == (1, 0)


def test_json_cache_other_scope_is_empty(tmp_path: Path) -> None:
    cache = JsonCache(tmp_path / "c.json", "v1")
    cache.set("k", 1)
    cache.save()
    assert JsonCache(tmp_path / "c.json", "v2").get("k") is None


@pytest.mark.parametrize("content", ["{oops", "[1]", '{"scope": "v1"}'])
def test_json_cache_ignores_a_bad_file(tmp_path: Path, content: str) -> None:
    (tmp_path / "c.json").write_text(content)
    cache = JsonCache(tmp_path / "c.json", "v1")
    assert cache.get("k") is None
    cache.set("k", 1)
    cache.save()
    assert JsonCache(tmp_path / "c.json", "v1").get("k") == 1


def test_json_cache_unwritable_only_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "blocker").write_text("a file, not a directory")
    cache = JsonCache(tmp_path / "blocker" / "c.json", "v1")
    cache.set("k", 1)
    cache.save()
    assert "Warning" in capsys.readouterr().err


def test_search_cache_skips_loading_the_index(project: Path) -> None:
    first = RagService(OUT)
    expected = first.search("load lora adapter", 5)
    first.save_cache()

    second = RagService(OUT)
    assert second.search("  load   lora adapter ", 5) == expected
    assert second._store is None  # answered from the cache only
    assert second.cache_hits() == (1, 1)


def test_search_cache_is_invalidated_by_a_new_index(project: Path) -> None:
    service = RagService(OUT)
    service.search("quickstart", 5)
    service.save_cache()
    assert (OUT / SEARCH_CACHE_NAME).exists()

    build_index(Path("data/raw"), OUT, 2000)  # new build_id
    fresh = RagService(OUT)
    fresh.search("quickstart", 5)
    assert fresh.cache_hits() == (0, 1)


def test_search_without_cache_writes_nothing(project: Path) -> None:
    service = RagService(OUT, use_cache=False)
    service.search("quickstart", 5)
    service.save_cache()
    assert not (OUT / SEARCH_CACHE_NAME).exists()


class CountingGenerator(AnswerGenerator):
    """An AnswerGenerator whose model is replaced by a counter."""

    calls = 0

    def _generate(self, question: str, contexts: list[SourceText]) -> str:
        self.calls += 1
        return f"answer to {question}"


def test_answer_cache(tmp_path: Path) -> None:
    source = MinimalSource(file_path="f.md", first_character_index=0,
                           last_character_index=5)
    contexts = [SourceText(source=source, text="hello")]
    cache = JsonCache(tmp_path / "answers.json", "answers")
    generator = CountingGenerator(cache=cache)
    assert generator.generate("Why?", contexts) == "answer to Why?"
    assert generator.generate("Why?", contexts) == "answer to Why?"
    assert generator.calls == 1
    # other snippets or settings: a new answer
    generator.generate("Why?", [SourceText(source=source, text="other")])
    assert generator.calls == 2
    # saved after each answer, so a new run reuses it
    again = CountingGenerator(cache=JsonCache(tmp_path / "answers.json",
                                              "answers"))
    again.generate("Why?", contexts)
    assert again.calls == 0
