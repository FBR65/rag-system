from unittest.mock import MagicMock
from rag.retrieval.retriever import Retriever
from rag.store.base import SearchResult

def test_retriever_searches_multiple_collections():
    mock_store = MagicMock()
    mock_store.search.side_effect = [
        [SearchResult(id="okf1", score=0.9, text="OKF result", metadata={"source_type": "okf"})],
        [SearchResult(id="email1", score=0.85, text="Email result", metadata={"source_type": "email"})],
    ]
    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [0.1, 0.2, 0.3]
    retriever = Retriever(store=mock_store, embedder=mock_embedder, top_k=5)
    results = retriever.retrieve(query="test query", collections=["okf_knowledge", "emails"])
    assert len(results) == 2
    assert mock_store.search.call_count == 2

def test_retriever_applies_metadata_filter():
    mock_store = MagicMock()
    mock_store.search.return_value = [
        SearchResult(id="d1", score=0.5, text="policy", metadata={"type": "policy"}),
    ]
    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [0.1, 0.2]
    retriever = Retriever(store=mock_store, embedder=mock_embedder, top_k=5)
    retriever.retrieve(query="vacation policy", collections=["okf_knowledge"],
                      metadata_filter={"type": "policy"})
    call_args = mock_store.search.call_args
    assert call_args.kwargs.get("filter") == {"type": "policy"}

def test_retriever_with_graph_expansion():
    mock_store = MagicMock()
    mock_store.search.return_value = [
        SearchResult(id="d1", score=0.1, text="Policy",
                     metadata={"source_type": "okf", "file_path": "concepts/p.md",
                               "links": ["concepts/related.md"]}),
    ]
    mock_store.search_by_metadata.return_value = [
        SearchResult(id="d2", score=0.0, text="Related",
                     metadata={"source_type": "okf", "file_path": "concepts/related.md",
                               "links": []}),
    ]
    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [0.1, 0.2]
    from rag.retrieval.graph_expander import GraphExpander
    expander = GraphExpander(store=mock_store, max_hops=1, max_nodes=20)
    retriever = Retriever(store=mock_store, embedder=mock_embedder, top_k=5,
                          graph_expander=expander)
    results = retriever.retrieve(query="policy with related context",
                                 collections=["okf_knowledge"],
                                 graph_expansion=True)
    ids = {r.id for r in results}
    assert "d1" in ids
    assert "d2" in ids
    mock_store.search_by_metadata.assert_called_once()

def test_retriever_assembles_context():
    mock_store = MagicMock()
    mock_store.search.return_value = [
        SearchResult(id="d1", score=0.9, text="Content A", metadata={"source_type": "okf", "title": "Policy"}),
        SearchResult(id="d2", score=0.8, text="Content B", metadata={"source_type": "email", "subject": "Re: Policy"}),
    ]
    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [0.1, 0.2]
    retriever = Retriever(store=mock_store, embedder=mock_embedder, top_k=5)
    context = retriever.retrieve_and_assemble(query="test", collections=["okf_knowledge"])
    assert "Content A" in context
    assert "Content B" in context