import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "data" / "datasets"
ANSWERED = DATASETS / "AnsweredQuestions" / "dataset_docs_public.json"
UNANSWERED = DATASETS / "UnansweredQuestions" / "dataset_docs_public.json"


@pytest.fixture
def answered_dataset() -> RagDataset:
    text = ANSWERED.read_text(encoding="utf-8")
    return RagDataset.model_validate_json(text)


@pytest.fixture
def unanswered_dataset() -> RagDataset:
    text = UNANSWERED.read_text(encoding="utf-8")
    return RagDataset.model_validate_json(text)


# --- MinimalSource ---------------------------------------------------------

def test_minimal_source_valid() -> None:
    src = MinimalSource(
        file_path="data/raw/vllm-0.10.1/docs/features/lora.md",
        first_character_index=0,
        last_character_index=100,
    )
    assert src.file_path.endswith("lora.md")
    assert src.last_character_index == 100


def test_minimal_source_missing_field() -> None:
    with pytest.raises(ValidationError):
        MinimalSource(file_path="x")  # type: ignore[call-arg]


# --- Question models -------------------------------------------------------

def test_unanswered_question_generates_id() -> None:
    first = UnansweredQuestion(question="What is LoRA?")
    second = UnansweredQuestion(question="What is LoRA?")
    assert first.question_id
    assert first.question_id != second.question_id


def test_answered_question_requires_sources_and_answer() -> None:
    with pytest.raises(ValidationError):
        AnsweredQuestion(question="q")  # type: ignore[call-arg]


# --- Reading the real datasets ---------------------------------------------

def test_answered_dataset_loads(answered_dataset: RagDataset) -> None:
    assert len(answered_dataset.rag_questions) == 100


def test_unanswered_dataset_loads(unanswered_dataset: RagDataset) -> None:
    assert len(unanswered_dataset.rag_questions) == 100


def test_answered_items_are_answered_question(
    answered_dataset: RagDataset,
) -> None:
    # type() is used on purpose: AnsweredQuestion is a subclass of
    # UnansweredQuestion, so isinstance() would hide a wrong Union match.
    for item in answered_dataset.rag_questions:
        assert type(item) is AnsweredQuestion


def test_unanswered_items_are_unanswered_question(
    unanswered_dataset: RagDataset,
) -> None:
    for item in unanswered_dataset.rag_questions:
        assert type(item) is UnansweredQuestion


@pytest.mark.parametrize("path", [ANSWERED, UNANSWERED])
def test_question_ids_are_preserved(path: Path) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_ids = [q["question_id"] for q in raw["rag_questions"]]

    dataset = RagDataset.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    model_ids = [q.question_id for q in dataset.rag_questions]

    assert model_ids == raw_ids


# --- Output format ---------------------------------------------------------

def test_student_search_results_roundtrip() -> None:
    source = MinimalSource(
        file_path="data/raw/vllm-0.10.1/docs/features/lora.md",
        first_character_index=0,
        last_character_index=100,
    )
    result = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="What is LoRA?",
                retrieved_sources=[source],
            )
        ],
        k=10,
    )

    dumped = result.model_dump_json()

    assert StudentSearchResults.model_validate_json(dumped) == result
    assert set(json.loads(dumped)) == {"search_results", "k"}
