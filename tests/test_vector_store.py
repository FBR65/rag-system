import pytest
from rag.store.base import VectorStore, SearchResult

def test_search_result_is_dataclass():
    r = SearchResult(id="abc", score=0.95, text="hello", metadata={"type": "concept"})
    assert r.id == "abc"
    assert r.score == 0.95
    assert r.text == "hello"
    assert r.metadata["type"] == "concept"

def test_vector_store_is_protocol():
    assert hasattr(VectorStore, "create_collection")
    assert hasattr(VectorStore, "add")
    assert hasattr(VectorStore, "search")
    assert hasattr(VectorStore, "search_by_metadata")
    assert hasattr(VectorStore, "delete")
    assert hasattr(VectorStore, "drop_collection")