from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class SearchResult:
    id: str
    score: float
    text: str
    metadata: dict


@runtime_checkable
class VectorStore(Protocol):
    """Abstract VectorDB interface. Implementations: LanceDBStore, MilvusStore, QdrantStore."""

    def create_collection(self, name: str, dimension: int) -> None:
        """Create a collection/table with the given vector dimension."""
        ...

    def add(self, collection: str, ids: list[str], vectors: list[list[float]],
            texts: list[str], metadata: list[dict]) -> None:
        """Add documents (batch) to a collection.

        metadata dicts should contain these structured fields where applicable:
        source_type, type, file_path, file_name, title, tags (list[str]),
        links (list[str]), timestamp.
        """
        ...

    def search(self, collection: str, query_vector: list[float], top_k: int = 10,
               filter: dict | None = None) -> list[SearchResult]:
        """Vector search a collection. Optional metadata filter."""
        ...

    def search_by_metadata(self, collection: str, filter: dict,
                           top_k: int = 10) -> list[SearchResult]:
        """Metadata-only search (no vector). Used for graph expansion.

        filter keys match structured metadata columns (file_path, type, tags, etc.).
        """
        ...

    def delete(self, collection: str, ids: list[str]) -> None:
        """Delete documents by ID."""
        ...

    def drop_collection(self, name: str) -> None:
        """Drop/delete an entire collection."""
        ...


def get_vector_store(config) -> VectorStore:
    """Factory: returns the configured VectorStore implementation."""
    backend = config.vector_store.backend
    if backend == "lancedb":
        from rag.store.lancedb_store import LanceDBStore
        return LanceDBStore(config.vector_store)
    elif backend == "milvus":
        from rag.store.milvus_store import MilvusStore
        return MilvusStore(config.vector_store)
    elif backend == "qdrant":
        from rag.store.qdrant_store import QdrantStore
        return QdrantStore(config.vector_store)
    else:
        raise ValueError(f"Unknown vector store backend: {backend}")