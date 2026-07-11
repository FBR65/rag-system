import pytest
from unittest.mock import MagicMock
from rag.retrieval.graph_expander import GraphExpander
from rag.store.base import SearchResult

def test_graph_expander_single_hop():
    mock_store = MagicMock()
    initial = [
        SearchResult(id="d1", score=0.1, text="Policy content",
                     metadata={"source_type": "okf", "type": "policy",
                               "file_path": "concepts/policy.md",
                               "links": ["concepts/other.md"]}),
    ]
    mock_store.search_by_metadata.return_value = [
        SearchResult(id="d2", score=0.0, text="Other concept content",
                     metadata={"source_type": "okf", "type": "concept",
                               "file_path": "concepts/other.md", "links": []}),
    ]
    expander = GraphExpander(store=mock_store, max_hops=1, max_nodes=20)
    expanded = expander.expand(initial, collection="okf_knowledge")
    assert len(expanded) == 1
    assert expanded[0].id == "d2"
    mock_store.search_by_metadata.assert_called_once()

def test_graph_expander_deduplicates():
    mock_store = MagicMock()
    initial = [
        SearchResult(id="d1", score=0.1, text="Content A",
                     metadata={"file_path": "concepts/a.md", "links": ["concepts/b.md"]}),
        SearchResult(id="d2", score=0.2, text="Content B",
                     metadata={"file_path": "concepts/b.md", "links": []}),
    ]
    mock_store.search_by_metadata.return_value = [
        SearchResult(id="d2", score=0.0, text="Content B",
                     metadata={"file_path": "concepts/b.md", "links": []}),
    ]
    expander = GraphExpander(store=mock_store, max_hops=1, max_nodes=20)
    expanded = expander.expand(initial, collection="okf_knowledge")
    assert len(expanded) == 0

def test_graph_expander_multi_hop():
    mock_store = MagicMock()
    initial = [
        SearchResult(id="d1", score=0.1, text="A",
                     metadata={"file_path": "a.md", "links": ["b.md"]}),
    ]
    hop1_result = [
        SearchResult(id="d2", score=0.0, text="B",
                     metadata={"file_path": "b.md", "links": ["c.md"]}),
    ]
    hop2_result = [
        SearchResult(id="d3", score=0.0, text="C",
                     metadata={"file_path": "c.md", "links": []}),
    ]
    mock_store.search_by_metadata.side_effect = [hop1_result, hop2_result]
    expander = GraphExpander(store=mock_store, max_hops=2, max_nodes=20)
    expanded = expander.expand(initial, collection="okf_knowledge")
    assert len(expanded) == 2
    ids = {r.id for r in expanded}
    assert ids == {"d2", "d3"}

def test_graph_expander_respects_max_nodes():
    mock_store = MagicMock()
    initial = [
        SearchResult(id="d1", score=0.1, text="A",
                     metadata={"file_path": "a.md", "links": ["b.md", "c.md", "d.md"]}),
    ]
    mock_store.search_by_metadata.side_effect = [
        [SearchResult(id="d2", score=0.0, text="B", metadata={"file_path": "b.md", "links": []})],
        [SearchResult(id="d3", score=0.0, text="C", metadata={"file_path": "c.md", "links": []})],
    ]
    expander = GraphExpander(store=mock_store, max_hops=1, max_nodes=2)
    expanded = expander.expand(initial, collection="okf_knowledge")
    assert len(expanded) <= 2

def test_graph_expander_no_links():
    mock_store = MagicMock()
    initial = [
        SearchResult(id="d1", score=0.1, text="A",
                     metadata={"file_path": "a.md", "links": []}),
    ]
    expander = GraphExpander(store=mock_store, max_hops=1, max_nodes=20)
    expanded = expander.expand(initial, collection="okf_knowledge")
    assert len(expanded) == 0
    mock_store.search_by_metadata.assert_not_called()