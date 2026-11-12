from pathlib import Path

from tqdm import tqdm

from src.generation.context import SourceReader
from src.generation.generator import AnswerGenerator
from src.models import (MinimalSearchResults, MinimalSource, RagDataset,
                        StudentSearchResults)
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.indexer import load_index
from src.retrieval.store import ChunkStore


class RagService:
    """Load the index once and answer search requests against it.

    The index is loaded lazily on first use, so building the service is
    free and commands that do not need the index never touch the disk.
    """

    def __init__(self, processed_dir: Path | str = "data/processed") -> None:
        self.processed_dir = Path(processed_dir)
        self._store: ChunkStore | None = None
        self._retriever: BM25Retriever | None = None
        self._reader = SourceReader()

    def _load(self) -> tuple[ChunkStore, BM25Retriever]:
        """Return the index, loading it on first call.

        Raises:
            IndexLoadError: If the index is missing or unusable.
        """
        if self._store is None or self._retriever is None:
            self._store, self._retriever = load_index(self.processed_dir)
        return self._store, self._retriever

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return the top-k source locations for a query, best first.

        Raises:
            IndexLoadError: If the index is missing or unusable.
        """
        store, retriever = self._load()
        sources: list[MinimalSource] = []
        for chunk_id, _ in retriever.search(query, k):
            chunk = store.chunks[chunk_id]
            sources.append(MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.start,
                last_character_index=chunk.end,
            ))
        return sources

    def search_dataset(self, dataset: RagDataset,
                       k: int) -> StudentSearchResults:
        """Run search over every question of a dataset."""
        self._load()
        results = [
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=self.search(question.question, k),
            )
            for question in tqdm(dataset.rag_questions, desc="Searching",
                                 unit="question")
        ]
        return StudentSearchResults(search_results=results, k=k)

    def answer(self, query: str, k: int, generator: AnswerGenerator
               ) -> tuple[list[MinimalSource], str]:
        """Retrieve the top-k sources for a query and answer from them.

        Raises:
            IndexLoadError: If the index is missing or unusable.
            GenerationError: If the model cannot be loaded or fails.
        """
        sources = self.search(query, k)
        contexts = self._reader.read_all(sources)
        return sources, generator.generate(query, contexts)
