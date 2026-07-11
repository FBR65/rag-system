"""Qdrant VectorStore adapter — stub for swap demonstration.
Full implementation requires pip install rag-system[qdrant]."""

from rag.store.base import SearchResult


class QdrantStore:
    """Qdrant implementation of VectorStore protocol."""

    def __init__(self, config):
        try:
            from qdrant_client import QdrantClient
        except ImportError:
            raise ImportError(
                "Qdrant backend requires qdrant-client. Install with: pip install rag-system[qdrant]"
            )
        self._client = QdrantClient(
            url=config.qdrant_url or "http://localhost:6333",
            api_key=config.qdrant_api_key,
        )

    def create_collection(self, name: str, dimension: int) -> None:
        raise NotImplementedError("QdrantStore.create_collection — implement when needed")

    def add(self, collection: str, ids: list[str], vectors: list[list[float]],
            texts: list[str], metadata: list[dict]) -> None:
        raise NotImplementedError("QdrantStore.add — implement when needed")

    def search(self, collection: str, query_vector: list[float], top_k: int = 10,
               filter: dict | None = None) -> list[SearchResult]:
        raise NotImplementedError("QdrantStore.search — implement when needed")

    def search_by_metadata(self, collection: str, filter: dict,
                           top_k: int = 10) -> list[SearchResult]:
        raise NotImplementedError("QdrantStore.search_by_metadata — implement when needed")

    def delete(self, collection: str, ids: list[str]) -> None:
        raise NotImplementedError("QdrantStore.delete — implement when needed")

    def drop_collection(self, name: str) -> None:
        raise NotImplementedError("QdrantStore.drop_collection — implement when needed")