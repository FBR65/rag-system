"""Milvus VectorStore adapter — stub for swap demonstration.
Full implementation requires pip install rag-system[milvus]."""

from rag.store.base import SearchResult


class MilvusStore:
    """Milvus implementation of VectorStore protocol."""

    def __init__(self, config):
        try:
            from pymilvus import MilvusClient
        except ImportError:
            raise ImportError(
                "Milvus backend requires pymilvus. Install with: pip install rag-system[milvus]"
            )
        self._client = MilvusClient(uri=config.milvus_uri or "http://localhost:19530")

    def create_collection(self, name: str, dimension: int) -> None:
        raise NotImplementedError("MilvusStore.create_collection — implement when needed")

    def add(self, collection: str, ids: list[str], vectors: list[list[float]],
            texts: list[str], metadata: list[dict]) -> None:
        raise NotImplementedError("MilvusStore.add — implement when needed")

    def search(self, collection: str, query_vector: list[float], top_k: int = 10,
               filter: dict | None = None) -> list[SearchResult]:
        raise NotImplementedError("MilvusStore.search — implement when needed")

    def search_by_metadata(self, collection: str, filter: dict,
                           top_k: int = 10) -> list[SearchResult]:
        raise NotImplementedError("MilvusStore.search_by_metadata — implement when needed")

    def delete(self, collection: str, ids: list[str]) -> None:
        raise NotImplementedError("MilvusStore.delete — implement when needed")

    def drop_collection(self, name: str) -> None:
        raise NotImplementedError("MilvusStore.drop_collection — implement when needed")