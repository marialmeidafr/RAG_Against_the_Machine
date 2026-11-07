import uuid
from typing import List
from pydantic import BaseModel, Field, field_validator


class MinimalSource(BaseModel):
    """A character range inside one corpus file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question to be answered by the RAG pipeline."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its ground-truth sources and answer."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions, answered or not."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The top-k sources retrieved for one question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of search_dataset."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of answer_dataset."""

    search_results: List[MinimalAnswer]
    k: int


class SearchRequest(BaseModel):
    """Body (or query string) of a /search or /answer API request."""

    query: str
    k: int = Field(default=10, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        """Reject an empty or whitespace-only query."""
        if not value.strip():
            raise ValueError("query must not be empty")
        return value


class SearchResponse(BaseModel):
    """Reply of the /search API endpoint."""

    query: str
    k: int
    retrieved_sources: List[MinimalSource]


class AnswerResponse(SearchResponse):
    """Reply of the /answer API endpoint."""

    answer: str
