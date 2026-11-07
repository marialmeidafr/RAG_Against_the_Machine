from abc import ABC, abstractmethod


class Retriever(ABC):
    """Common interface of every ranking method (BM25, semantic, hybrid)."""

    @abstractmethod
    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Rank the indexed chunks against a query.

        Args:
            query: Free-text question.
            k: Maximum number of results.

        Returns:
            At most k (chunk_id, score) pairs, best first. Empty when
            nothing matches or k <= 0.
        """
    pass
