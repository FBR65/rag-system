from unittest.mock import patch
from rag.router.query_router import QueryRouter, RouterResult
from rag.llm.client import LLMClient
from rag.config import LLMConfig, CollectionConfig, GraphExpansionConfig

def test_router_routes_to_okf():
    cfg = LLMConfig(model="test-model")
    client = LLMClient(cfg)
    collections = CollectionConfig()
    graph_cfg = GraphExpansionConfig()
    router = QueryRouter(client, collections, graph_cfg)

    mock_response = '{"collections": ["okf_knowledge"], "metadata_filter": {}, "graph_expansion": true, "reasoning": "Company policy question"}'
    with patch.object(client, "chat", return_value=mock_response):
        result = router.route("Was ist unsere Richtlinie zu Urlaubsantraegen?")

    assert "okf_knowledge" in result.collections
    assert result.reasoning == "Company policy question"
    assert result.graph_expansion is True
    assert result.metadata_filter == {}

def test_router_routes_to_multiple_with_filter():
    cfg = LLMConfig(model="test-model")
    client = LLMClient(cfg)
    collections = CollectionConfig()
    graph_cfg = GraphExpansionConfig()
    router = QueryRouter(client, collections, graph_cfg)

    mock_response = '{"collections": ["okf_knowledge", "emails"], "metadata_filter": {"type": "policy"}, "graph_expansion": false, "reasoning": "Policy + related emails"}'
    with patch.object(client, "chat", return_value=mock_response):
        result = router.route("Was sagt die Policy und welche Emails wurden dazu verschickt?")

    assert "okf_knowledge" in result.collections
    assert "emails" in result.collections
    assert result.metadata_filter == {"type": "policy"}
    assert result.graph_expansion is False

def test_router_graph_expansion_only_for_okf():
    cfg = LLMConfig(model="test-model")
    client = LLMClient(cfg)
    collections = CollectionConfig()
    graph_cfg = GraphExpansionConfig()
    router = QueryRouter(client, collections, graph_cfg)

    mock_response = '{"collections": ["emails"], "metadata_filter": {}, "graph_expansion": true, "reasoning": "Email-only query"}'
    with patch.object(client, "chat", return_value=mock_response):
        result = router.route("Zeige mir die letzte Email von Alice")

    assert result.graph_expansion is False