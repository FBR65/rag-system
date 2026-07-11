import pytest
from rag.store.lancedb_store import LanceDBStore
from rag.config import VectorStoreConfig

@pytest.fixture
def store(tmp_path):
    cfg = VectorStoreConfig(backend="lancedb", path=str(tmp_path / "test_lancedb"))
    return LanceDBStore(cfg)

TEST_META_1 = {"source_type": "okf", "type": "concept", "file_path": "concepts/test.md",
               "file_name": "test.md", "title": "Test", "tags": ["a", "b"],
               "links": ["concepts/other.md"], "timestamp": "2026-07-11T10:00:00Z"}
TEST_META_2 = {"source_type": "okf", "type": "policy", "file_path": "concepts/policy.md",
                "file_name": "policy.md", "title": "Policy", "tags": ["c"],
                "links": [], "timestamp": "2026-07-11T11:00:00Z"}
EMPTY_META = {"source_type": "test", "type": "", "file_path": "", "file_name": "",
              "title": "", "tags": [], "links": [], "timestamp": ""}

def test_create_and_search(store):
    store.create_collection("test_col", dimension=3)
    store.add("test_col", ["d1", "d2"], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
              ["hello world", "foo bar"], [TEST_META_1, TEST_META_2])
    results = store.search("test_col", query_vector=[1.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0].text == "hello world"
    assert results[0].metadata["type"] == "concept"

def test_search_by_metadata(store):
    store.create_collection("test_col", dimension=3)
    store.add("test_col", ["d1", "d2"], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
              ["hello world", "foo bar"], [TEST_META_1, TEST_META_2])
    results = store.search_by_metadata("test_col", filter={"file_path": "concepts/policy.md"}, top_k=5)
    assert len(results) == 1
    assert results[0].text == "foo bar"
    assert results[0].metadata["type"] == "policy"

def test_search_with_metadata_filter(store):
    store.create_collection("test_col", dimension=3)
    meta1 = {**TEST_META_1, "file_path": "a.md", "file_name": "a.md"}
    meta2 = {**TEST_META_2, "file_path": "b.md", "file_name": "b.md"}
    store.add("test_col", ["d1", "d2"], [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
              ["hello world", "foo bar"], [meta1, meta2])
    results = store.search("test_col", query_vector=[1.0, 0.0, 0.0], top_k=5,
                           filter={"type": "policy"})
    assert len(results) == 1
    assert results[0].metadata["type"] == "policy"

def test_delete(store):
    store.create_collection("test_col", dimension=3)
    store.add("test_col", ["d1"], [[1.0, 0.0, 0.0]], ["text"], [EMPTY_META])
    store.delete("test_col", ["d1"])
    results = store.search("test_col", [1.0, 0.0, 0.0], top_k=5)
    assert len(results) == 0

def test_drop_collection(store):
    store.create_collection("test_col", dimension=3)
    store.add("test_col", ["d1"], [[1.0, 0.0, 0.0]], ["text"], [EMPTY_META])
    store.drop_collection("test_col")
    store.create_collection("test_col", dimension=3)

def test_persistent_store(tmp_path):
    db_path = str(tmp_path / "persistent_lancedb")
    cfg = VectorStoreConfig(backend="lancedb", path=db_path, persistent=True)
    store1 = LanceDBStore(cfg)
    store1.create_collection("test_col", dimension=3)
    store1.add("test_col", ["d1"], [[1.0, 0.0, 0.0]], ["hello"], [EMPTY_META])
    store2 = LanceDBStore(cfg)
    results = store2.search("test_col", [1.0, 0.0, 0.0], top_k=5)
    assert len(results) == 1
    assert results[0].text == "hello"