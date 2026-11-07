import pytest

from src.evaluation import iou, question_recall, recall_at_k
from src.models import (AnsweredQuestion, MinimalSearchResults,
                        MinimalSource, RagDataset, StudentSearchResults)


def src(path: str, start: int, end: int) -> MinimalSource:
    return MinimalSource(file_path=path, first_character_index=start,
                         last_character_index=end)


def test_iou() -> None:
    assert iou(src("a", 0, 10), src("a", 0, 10)) == 1.0
    assert iou(src("a", 0, 10), src("a", 5, 15)) == pytest.approx(5 / 15)
    assert iou(src("a", 0, 10), src("a", 10, 20)) == 0.0
    assert iou(src("a", 0, 10), src("b", 0, 10)) == 0.0


def test_question_recall_respects_k_and_min_iou() -> None:
    truth = [src("a", 0, 100), src("b", 0, 100)]
    retrieved = [src("x", 0, 100), src("a", 90, 200), src("b", 0, 50)]
    # a: IoU 10/200 = 0.05 counts; b: only in the top 3.
    assert question_recall(truth, retrieved, 1) == 0.0
    assert question_recall(truth, retrieved, 2) == 0.5
    assert question_recall(truth, retrieved, 3) == 1.0
    assert question_recall(truth, [src("a", 99, 200)], 1) == 0.0


def test_recall_at_k_counts_missing_questions_as_zero() -> None:
    dataset = RagDataset(rag_questions=[
        AnsweredQuestion(question_id="q1", question="?", answer="",
                         sources=[src("a", 0, 10)]),
        AnsweredQuestion(question_id="q2", question="?", answer="",
                         sources=[src("b", 0, 10)]),
    ])
    results = StudentSearchResults(k=5, search_results=[
        MinimalSearchResults(question_id="q1", question="?",
                             retrieved_sources=[src("a", 0, 10)]),
    ])
    scores, evaluated = recall_at_k(results, dataset)
    assert evaluated == 2
    assert scores == {1: 0.5, 3: 0.5, 5: 0.5}
