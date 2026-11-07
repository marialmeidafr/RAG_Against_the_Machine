import math
import pickle
from pathlib import Path

import pytest

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.store import IndexLoadError

DOCS = {
    0: "lora adapter loading lora",
    1: "scheduler config",
    2: "lora scheduler",
    3: "tensor parallel config",
}


@pytest.fixture
def bm25() -> BM25Retriever:
    r = BM25Retriever()
    for cid, text in DOCS.items():
        r.add(cid, text)
    return r


# --- the formula -----------------------------------------------------------

def test_score_matches_hand_computation(bm25: BM25Retriever) -> None:
    # Query "adapter": only chunk 0 has it, tf=1.
    # N=4, df=1, |D0|=4 tokens, avgdl=(4+2+2+3)/4=2.75
    k1, b = 1.5, 0.75
    idf = math.log(1 + (4 - 1 + 0.5) / (1 + 0.5))
    norm = 1 - b + b * 4 / 2.75
    expected = idf * (1 * (k1 + 1)) / (1 + k1 * norm)

    [(cid, score)] = bm25.search("adapter", k=5)
    assert cid == 0
    assert score == pytest.approx(expected)


def test_rare_term_beats_common_term(bm25: BM25Retriever) -> None:
    # "adapter" is in 1 chunk, "config" in 2: adapter must weigh more.
    adapter = bm25.search("adapter", k=1)[0][1]
    config = bm25.search("config", k=1)[0][1]
    assert adapter > config


def test_tf_saturates() -> None:
    r = BM25Retriever()
    r.add(0, "cache")
    r.add(1, "cache " * 50)
    r.add(2, "other words here")
    scores = dict(r.search("cache", k=5))
    # 50x the occurrences is far from 50x the score
    assert scores[1] < 3 * scores[0]


def test_ranking_and_k(bm25: BM25Retriever) -> None:
    results = bm25.search("lora scheduler", k=2)
    assert [cid for cid, _ in results] == [2, 0]
    assert results[0][1] >= results[1][1]
    assert len(bm25.search("lora scheduler config", k=10)) == 4


def test_repeated_query_terms_count_once(bm25: BM25Retriever) -> None:
    assert bm25.search("lora", k=5) == bm25.search("lora lora lora", k=5)


# --- degenerate inputs -----------------------------------------------------

@pytest.mark.parametrize("query", ["", "   ", "the how does", "zzzqqq"])
def test_no_match_gives_empty(bm25: BM25Retriever, query: str) -> None:
    assert bm25.search(query, k=5) == []


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k(bm25: BM25Retriever, k: int) -> None:
    assert bm25.search("lora", k=k) == []


def test_empty_index() -> None:
    assert BM25Retriever().search("lora", k=5) == []


def test_ties_prefer_lowest_id() -> None:
    r = BM25Retriever()
    for cid in (7, 3, 5):
        r.add(cid, "same text")
    assert [cid for cid, _ in r.search("same", k=3)] == [3, 5, 7]


def test_retriever_is_abstract() -> None:
    from src.retrieval.base import Retriever
    with pytest.raises(TypeError):
        Retriever()  # type: ignore[abstract]


# --- remove (incremental) --------------------------------------------------

def test_remove_restores_previous_state(bm25: BM25Retriever) -> None:
    before = bm25.search("lora config", k=10)
    bm25.add(99, "lora lora config extra")
    bm25.remove(99, "lora lora config extra")
    assert bm25.search("lora config", k=10) == before
    assert 99 not in bm25.doc_len
    assert "extra" not in bm25.postings


def test_add_twice_is_refused(bm25: BM25Retriever) -> None:
    with pytest.raises(ValueError):
        bm25.add(0, "anything")


def test_remove_unknown_is_noop(bm25: BM25Retriever) -> None:
    before = bm25.search("lora", k=10)
    bm25.remove(1234, "lora")
    assert bm25.search("lora", k=10) == before


def test_remove_everything(bm25: BM25Retriever) -> None:
    for cid, text in DOCS.items():
        bm25.remove(cid, text)
    assert bm25.postings == {}
    assert bm25.doc_len == {}
    assert bm25.total_len == 0


# --- save / load -----------------------------------------------------------

def test_save_load_roundtrip(bm25: BM25Retriever, tmp_path: Path) -> None:
    bm25.save(tmp_path)
    loaded = BM25Retriever.load(tmp_path)
    assert loaded.search("lora config", k=10) == bm25.search(
        "lora config", k=10
    )


def test_load_missing(tmp_path: Path) -> None:
    with pytest.raises(IndexLoadError):
        BM25Retriever.load(tmp_path)


@pytest.mark.parametrize("content", [
    b"",
    b"garbage",
    pickle.dumps([1, 2]),
    pickle.dumps({"wrong": "keys"}),
    pickle.dumps({"format_version": BM25Retriever.FORMAT_VERSION}),
])
def test_load_corrupted(tmp_path: Path, content: bytes) -> None:
    (tmp_path / BM25Retriever.FILE_NAME).write_bytes(content)
    with pytest.raises(IndexLoadError):
        BM25Retriever.load(tmp_path)


def test_load_outdated(bm25: BM25Retriever, tmp_path: Path,
                       monkeypatch: pytest.MonkeyPatch) -> None:
    bm25.save(tmp_path)
    monkeypatch.setattr(BM25Retriever, "FORMAT_VERSION", 999)
    with pytest.raises(IndexLoadError, match="outdated"):
        BM25Retriever.load(tmp_path)
