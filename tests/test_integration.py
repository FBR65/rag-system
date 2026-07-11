"""Integration test: full RAG pipeline with real LanceDB + mocked LLM/Embedder.
Tests vector search + graph expansion end-to-end."""
import pytest
from unittest.mock import MagicMock
from pathlib import Path

from rag.config import CollectionConfig, GraphExpansionConfig, VectorStoreConfig
from rag.store.lancedb_store import LanceDBStore
from rag.router.query_router import QueryRouter
from rag.retrieval.retriever import Retriever
from rag.retrieval.graph_expander import GraphExpander
from rag.pipeline import RAGPipeline
from rag.ingest.pipeline import ingest_okf


@pytest.fixture
def okf_bundle_with_links(tmp_path):
    """Create an OKF bundle with cross-links between documents."""
    concepts = tmp_path / "concepts"
    concepts.mkdir()

    (concepts / "vacation.md").write_text(
        "---\n"
        "type: policy\n"
        "title: Vacation Policy\n"
        "description: Company vacation policy\n"
        "tags: [hr, vacation]\n"
        "timestamp: 2026-07-11T10:00:00Z\n"
        "---\n"
        "# Vacation Policy\n\n"
        "Every employee has 30 vacation days per year.\n"
        "Vacation must be requested at least 2 weeks in advance.\n"
        "See [approval process](/concepts/approval_process.md) for details.\n"
    )

    (concepts / "approval_process.md").write_text(
        "---\n"
        "type: how-to\n"
        "title: Vacation Approval Process\n"
        "tags: [hr, process]\n"
        "timestamp: 2026-07-11T09:00:00Z\n"
        "---\n"
        "# Vacation Approval Process\n\n"
        "1. Submit request in HR portal.\n"
        "2. Manager approves within 3 business days.\n"
        "3. HR records the vacation.\n"
    )

    return tmp_path


def test_full_pipeline_with_graph_expansion(okf_bundle_with_links, tmp_path):
    """End-to-end: ingest OKF -> query -> router -> vector search -> graph expansion -> LLM."""
    # 1. Setup real LanceDB (persistent)
    store_cfg = VectorStoreConfig(backend="lancedb", path=str(tmp_path / "lancedb_test"))
    store = LanceDBStore(store_cfg)
    store.create_collection("okf_knowledge", dimension=3)

    # 2. Mock embedder
    mock_embedder = MagicMock()
    mock_embedder.embed_batch.return_value = [
        [1.0, 0.0, 0.0],
        [0.8, 0.2, 0.0],
    ]
    mock_embedder.embed.return_value = [1.0, 0.0, 0.0]

    # 3. Ingest OKF
    count = ingest_okf(
        store=store, embedder=mock_embedder,
        bundle_path=str(okf_bundle_with_links), collection_name="okf_knowledge",
        chunk_size=500, overlap=0,
    )
    assert count == 2

    # 4. Mock LLM for router + generation
    mock_llm = MagicMock()
    mock_llm.chat.side_effect = [
        '{"collections": ["okf_knowledge"], "metadata_filter": {}, "graph_expansion": true, "reasoning": "policy question with related context"}',
        "You have 30 vacation days. The approval process requires manager approval within 3 business days.",
    ]

    # 5. Build pipeline with graph expander
    collections = CollectionConfig()
    graph_cfg = GraphExpansionConfig(enabled=True, max_hops=1, max_nodes=20)
    router = QueryRouter(mock_llm, collections, graph_cfg)
    expander = GraphExpander(store=store, max_hops=1, max_nodes=20)
    retriever = Retriever(store=store, embedder=mock_embedder, top_k=5,
                          graph_expander=expander)
    pipeline = RAGPipeline(
        llm=mock_llm, embedder=mock_embedder,
        store=store, router=router, retriever=retriever,
    )

    # 6. Query
    result = pipeline.query_with_sources("How many vacation days do I have and how does approval work?")

    assert "30" in result.answer
    assert len(result.sources) >= 2
    assert result.routing.graph_expansion is True

    # Verify graph expansion found the linked approval_process.md
    file_paths = [s.metadata.get("file_path") for s in result.sources]
    assert "concepts/vacation.md" in file_paths
    assert "concepts/approval_process.md" in file_paths


def test_persistence_across_instances(tmp_path):
    """Verify LanceDB persists data across store instances."""
    db_path = str(tmp_path / "persistent_test")
    cfg = VectorStoreConfig(backend="lancedb", path=db_path, persistent=True)

    store1 = LanceDBStore(cfg)
    store1.create_collection("test_col", dimension=3)
    store1.add("test_col", ["d1"], [[1.0, 0.0, 0.0]], ["hello"],
               [{"source_type": "test", "type": "", "file_path": "", "file_name": "",
                 "title": "", "tags": [], "links": [], "timestamp": ""}])

    store2 = LanceDBStore(cfg)
    results = store2.search("test_col", [1.0, 0.0, 0.0], top_k=5)
    assert len(results) == 1
    assert results[0].text == "hello"