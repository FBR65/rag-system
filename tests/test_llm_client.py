from unittest.mock import patch, MagicMock
from rag.llm.client import LLMClient
from rag.config import LLMConfig

def test_llm_client_chat():
    cfg = LLMConfig(base_url="http://localhost:11434/v1", api_key="key", model="test-model")
    client = LLMClient(cfg)

    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="Test answer"))]

    with patch.object(client._client.chat.completions, "create", return_value=mock_response):
        result = client.chat(messages=[{"role": "user", "content": "Hello"}])

    assert result == "Test answer"