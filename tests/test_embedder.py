from unittest.mock import patch, MagicMock
from rag.llm.embedder import EmbedderClient
from rag.config import EmbedderConfig

def test_embedder_embed_single():
    cfg = EmbedderConfig(base_url="http://localhost:11434/v1", api_key="key", model="test-embed")
    embedder = EmbedderClient(cfg)

    mock_response = MagicMock()
    mock_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]

    with patch.object(embedder._client.embeddings, "create", return_value=mock_response):
        result = embedder.embed("hello world")

    assert result == [0.1, 0.2, 0.3]

def test_embedder_embed_batch():
    cfg = EmbedderConfig(base_url="http://localhost:11434/v1", api_key="key", model="test-embed")
    embedder = EmbedderClient(cfg)

    mock_response = MagicMock()
    mock_response.data = [
        MagicMock(embedding=[0.1, 0.2]),
        MagicMock(embedding=[0.3, 0.4]),
    ]

    with patch.object(embedder._client.embeddings, "create", return_value=mock_response):
        result = embedder.embed_batch(["hello", "world"])

    assert len(result) == 2
    assert result[0] == [0.1, 0.2]
    assert result[1] == [0.3, 0.4]