"""Pipeline operations shared by every front end (CLI, HTTP API)."""

from pathlib import Path

from tqdm import tqdm

from src.cache import JsonCache, make_key
from src.generation.context import SourceReader
from src.generation.generator import AnswerGenerator
from src.models import (MinimalSearchResults, MinimalSource, RagDataset,
                        StudentSearchResults)
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.indexer import load_index, read_manifest
from src.retrieval.store import ChunkStore

SEARCH_CACHE_NAME = "search_cache.json"


class RagService:
    """Load the index once and answer search requests against it.

    The index is loaded lazily on first use, so building the service is
    free and commands that do not need the index never touch the disk.

    Search results are cached in processed_dir/search_cache.json, tied
    to the build_id of the index: a repeated query is answered without
    loading the index at all, and re-indexing invalidates the cache.
    """

    def __init__(self, processed_dir: Path | str = "data/processed",
                 use_cache: bool = True) -> None:
        self.processed_dir = Path(processed_dir)
        self.use_cache = use_cache
        self._store: ChunkStore | None = None
        self._retriever: BM25Retriever | None = None
        self._cache: JsonCache | None = None
        self._reader = SourceReader()

    def _load(self) -> tuple[ChunkStore, BM25Retriever]:
        """Return the index, loading it on first call.

        Raises:
            IndexLoadError: If the index is missing or unusable.
        """
        if self._store is None or self._retriever is None:
            self._store, self._retriever = load_index(self.processed_dir)
        return self._store, self._retriever

    def _search_cache(self) -> JsonCache | None:
        """Return the search cache, or None when caching is off.

        Raises:
            IndexLoadError: If there is no index (no manifest).
        """
        if not self.use_cache:
            return None
        if self._cache is None:
            build_id = read_manifest(self.processed_dir).get("build_id")
            if not isinstance(build_id, str):
                # Index from before caching existed: nothing to tie to.
                self.use_cache = False
                return None
            self._cache = JsonCache(self.processed_dir / SEARCH_CACHE_NAME,
                                    build_id)
        return self._cache

    def _rank(self, query: str, k: int) -> list[MinimalSource]:
        """Run BM25 and turn the best chunks into source locations."""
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

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return the top-k source locations for a query, best first.

        Call save_cache() afterwards to keep new results for later runs.
        """
        cache = self._search_cache()
        if cache is None:
            return self._rank(query, k)
        # Extra spaces do not change the BM25 tokens, so not the key.
        key = make_key(" ".join(query.split()), k)
        cached = cache.get(key)
        if cached is not None:
            return [MinimalSource.model_validate(s) for s in cached]
        sources = self._rank(query, k)
        cache.set(key, [source.model_dump() for source in sources])
        return sources

    def check_index(self) -> None:
        """Fail early if there is no usable index.

        With the cache on, only the manifest is read, so a run served
        from the cache does not pay for loading the index.

        Raises:
            IndexLoadError: If the index is missing or unusable.
        """
        if self._search_cache() is None:
            self._load()

    def search_dataset(self, dataset: RagDataset,
                       k: int) -> StudentSearchResults:
        """Run search over every question of a dataset."""
        self.check_index()  # fail before the progress bar
        results = [
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=self.search(question.question, k),
            )
            for question in tqdm(dataset.rag_questions, desc="Searching",
                                 unit="question")
        ]
        self.save_cache()
        return StudentSearchResults(search_results=results, k=k)

    def answer(self, query: str, k: int, generator: AnswerGenerator
               ) -> tuple[list[MinimalSource], str]:
        """Retrieve the top-k sources for a query and answer from them.

        Raises:
            IndexLoadError: If the index is missing or unusable.
            GenerationError: If the model cannot be loaded or fails.
        """
        sources = self.search(query, k)
        self.save_cache()
        contexts = self._reader.read_all(sources)
        return sources, generator.generate(query, contexts)

    def cache_hits(self) -> tuple[int, int]:
        """Return (hits, lookups) of the search cache so far."""
        if self._cache is None:
            return 0, 0
        return self._cache.hits, self._cache.hits + self._cache.misses

    def save_cache(self) -> None:
        """Write new search results to disk (no-op without cache)."""
        if self._cache is not None:
            self._cache.save()
