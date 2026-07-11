from unittest.mock import MagicMock, patch
from rag.pipeline import RAGPipeline
from rag.store.base import SearchResult

def test_pipeline_end_to_end():
    mock_llm = MagicMock()
    mock_embedder = MagicMock()
    mock_store = MagicMock()
    mock_router = MagicMock()
    mock_retriever = MagicMock()

    from rag.router.query_router import RouterResult
    mock_router.route.return_value = RouterResult(
        collections=["okf_knowledge"],
        metadata_filter={},
        graph_expansion=False,
        reasoning="company question",
    )
    mock_retriever.retrieve_and_assemble.return_value = "[okf] Policy Document\nUse 25 days vacation."
    mock_retriever.retrieve.return_value = [
        SearchResult(id="d1", score=0.9, text="Policy", metadata={"source_type": "okf"}),
    ]
    mock_llm.chat.return_value = "According to policy, you have 25 vacation days."

    pipeline = RAGPipeline(llm=mock_llm, embedder=mock_embedder, store=mock_store,
                           router=mock_router, retriever=mock_retriever)
    answer = pipeline.query("How many vacation days do I have?")
    assert "25" in answer
    mock_router.route.assert_called_once_with("How many vacation days do I have?")
    mock_retriever.retrieve_and_assemble.assert_called_once()
    mock_llm.chat.assert_called_once()

def test_pipeline_passes_metadata_filter_and_graph():
    mock_llm = MagicMock()
    mock_llm.chat.return_value = "Answer"
    mock_router = MagicMock()
    from rag.router.query_router import RouterResult
    mock_router.route.return_value = RouterResult(
        collections=["okf_knowledge"],
        metadata_filter={"type": "policy"},
        graph_expansion=True,
        reasoning="policy with related context",
    )
    mock_retriever = MagicMock()
    mock_retriever.retrieve_and_assemble.return_value = "context"
    mock_retriever.retrieve.return_value = [
        SearchResult(id="d1", score=0.9, text="text",
                     metadata={"source_type": "okf", "title": "Policy"}),
    ]
    pipeline = RAGPipeline(llm=mock_llm, embedder=MagicMock(), store=MagicMock(),
                           router=mock_router, retriever=mock_retriever)
    result = pipeline.query_with_sources("question")
    call_kwargs = mock_retriever.retrieve_and_assemble.call_args.kwargs
    assert call_kwargs.get("metadata_filter") == {"type": "policy"}
    assert call_kwargs.get("graph_expansion") is True
    assert result.answer == "Answer"
    assert len(result.sources) == 1

def test_pipeline_includes_sources():
    mock_llm = MagicMock()
    mock_llm.chat.return_value = "Answer"
    mock_router = MagicMock()
    from rag.router.query_router import RouterResult
    mock_router.route.return_value = RouterResult(
        collections=["okf_knowledge"], metadata_filter={}, graph_expansion=False, reasoning="",
    )
    mock_retriever = MagicMock()
    mock_retriever.retrieve_and_assemble.return_value = "context"
    mock_retriever.retrieve.return_value = [
        SearchResult(id="d1", score=0.9, text="text",
                     metadata={"source_type": "okf", "title": "Policy"}),
    ]
    pipeline = RAGPipeline(llm=mock_llm, embedder=MagicMock(), store=MagicMock(),
                           router=mock_router, retriever=mock_retriever)
    result = pipeline.query_with_sources("question")
    assert result.answer == "Answer"
    assert len(result.sources) == 1
    assert result.sources[0].metadata["title"] == "Policy"