"""Okapi BM25 retriever implementation supporting incremental updates."""

import heapq
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

from src.retrieval.base import Retriever
from src.retrieval.store import IndexLoadError
from src.retrieval.tokenizer import tokenize


class BM25Retriever(Retriever):
    """BM25 ranking retriever using an inverted index.

    Only raw statistics are stored (postings, lengths); IDF and avgdl
    are computed at query time, so adding or removing chunks never
    leaves stale precomputed values behind.
    """

    # Bump when the saved state or the tokenizer changes.
    FORMAT_VERSION = 2
    FILE_NAME = "bm25.pkl"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.postings: dict[str, dict[int, int]] = {}  # term -> {id: tf}
        self.doc_len: dict[int, int] = {}  # chunk_id -> number of tokens
        self.total_len: int = 0

    def add(self, chunk_id: int, text: str) -> None:
        """Add a chunk's tokens to the index.

        Raises:
            ValueError: If chunk_id is already indexed (remove it first,
                otherwise its old terms would stay in the postings).
        """
        if chunk_id in self.doc_len:
            raise ValueError(f"chunk {chunk_id} is already indexed")
        tokens = tokenize(text)
        self.doc_len[chunk_id] = len(tokens)
        self.total_len += len(tokens)

        postings = self.postings
        for term, tf in Counter(tokens).items():
            postings.setdefault(term, {})[chunk_id] = tf

    def remove(self, chunk_id: int, text: str) -> None:
        """Remove a chunk from the index (for incremental updates).

        text must be the one given to add(): re-tokenizing it tells
        which postings hold the chunk.
        """
        if chunk_id not in self.doc_len:
            return
        self.total_len -= self.doc_len.pop(chunk_id)

        postings = self.postings
        for term in set(tokenize(text)):
            posting = postings.get(term)
            if posting is None:
                continue
            posting.pop(chunk_id, None)
            if not posting:
                del postings[term]

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return up to k (chunk_id, score) pairs for a query, best first.

        Ties are broken by the lowest chunk_id, so results are fully
        deterministic.
        """
        n_docs = len(self.doc_len)
        if k <= 0 or n_docs == 0:
            return []
        query_tokens = dict.fromkeys(tokenize(query))
        if not query_tokens:
            return []

        # denom = tf + k1 * (1 - b + b * dl / avgdl) = tf + base + slope*dl
        k1, b = self.k1, self.b
        avgdl = self.total_len / n_docs
        base = k1 * (1.0 - b)
        slope = k1 * b / avgdl if avgdl else 0.0
        doc_len = self.doc_len
        scores: dict[int, float] = {}

        for term in query_tokens:
            posting = self.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            idf_k1 = idf * (k1 + 1.0)
            for chunk_id, tf in posting.items():
                contrib = idf_k1 * tf / (tf + base + slope * doc_len[chunk_id])
                scores[chunk_id] = scores.get(chunk_id, 0.0) + contrib

        return heapq.nlargest(k, scores.items(),
                              key=lambda item: (item[1], -item[0]))

    def save(self, directory: Path | str) -> None:
        """Atomically save the retriever state under directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / self.FILE_NAME
        temp_path = path.with_suffix(path.suffix + ".tmp")

        state: dict[str, Any] = {
            "format_version": self.FORMAT_VERSION,
            "k1": self.k1,
            "b": self.b,
            "postings": self.postings,
            "doc_len": self.doc_len,
            "total_len": self.total_len,
        }

        with open(temp_path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

        temp_path.replace(path)

    @classmethod
    def load(cls, directory: Path | str) -> "BM25Retriever":
        """Load a BM25Retriever saved under directory.

        Raises:
            IndexLoadError: If the file is missing, corrupted or was
                saved with another FORMAT_VERSION.
        """
        path = Path(directory) / cls.FILE_NAME
        try:
            with open(path, "rb") as f:
                state = pickle.load(f)
        except FileNotFoundError:
            raise IndexLoadError(
                f"no index found at {path}, run `index` first"
            ) from None
        except (OSError, pickle.UnpicklingError, EOFError,
                AttributeError, ImportError, IndexError) as e:
            raise IndexLoadError(
                f"index at {path} is corrupted ({e}), run `index` again"
            ) from None

        if not isinstance(state, dict):
            raise IndexLoadError(f"{path} does not contain a BM25 index")
        if state.get("format_version") != cls.FORMAT_VERSION:
            raise IndexLoadError(
                f"index at {path} is outdated, run `index` again"
            )
        try:
            instance = cls(k1=state["k1"], b=state["b"])
            instance.postings = state["postings"]
            instance.doc_len = state["doc_len"]
            instance.total_len = state["total_len"]
        except KeyError as e:
            raise IndexLoadError(
                f"index at {path} is missing {e}, run `index` again"
            ) from None
        return instance
