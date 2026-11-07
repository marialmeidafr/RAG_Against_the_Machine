"""Recall@k, computed like the moulinette for our own iteration."""

from src.models import (AnsweredQuestion, MinimalSource, RagDataset,
                        StudentSearchResults)

DEFAULT_KS = (1, 3, 5, 10)
MIN_IOU = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Intersection over union of two character ranges (0 if files differ).
    """
    if a.file_path != b.file_path:
        return 0.0
    inter = (min(a.last_character_index, b.last_character_index)
             - max(a.first_character_index, b.first_character_index))
    if inter <= 0:
        return 0.0
    union = (max(a.last_character_index, b.last_character_index)
             - min(a.first_character_index, b.first_character_index))
    return inter / union


def question_recall(truth: list[MinimalSource],
                    retrieved: list[MinimalSource], k: int) -> float:
    """Share of the correct sources overlapped by one of the top-k results.
    """
    top = retrieved[:k]
    found = sum(
        1 for expected in truth
        if any(iou(expected, got) >= MIN_IOU for got in top)
    )
    return found / len(truth)


def recall_at_k(
    results: StudentSearchResults,
    dataset: RagDataset,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> tuple[dict[int, float], int]:
    """Average recall@k over the questions that have reference sources.

    A question missing from the results counts as 0, so skipping hard
    questions cannot inflate the score. k values above results.k are left
    out since they would only repeat recall@results.k.

    Returns:
        ({k: recall}, number of questions evaluated).
    """
    retrieved = {r.question_id: r.retrieved_sources
                 for r in results.search_results}
    questions = [q for q in dataset.rag_questions
                 if isinstance(q, AnsweredQuestion) and q.sources]
    valid_ks = [k for k in ks if k <= results.k] or [results.k]
    if not questions:
        return {k: 0.0 for k in valid_ks}, 0
    scores = {
        k: sum(question_recall(q.sources, retrieved.get(q.question_id, []),
                               k) for q in questions) / len(questions)
        for k in valid_ks
    }
    return scores, len(questions)
