from openai import OpenAI
from rag.config import LLMConfig


class LLMClient:
    """OpenAI-compatible LLM-Client."""

    def __init__(self, config: LLMConfig):
        self._config = config
        self._client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
        )

    def chat(self, messages: list[dict], **kwargs) -> str:
        """Synchronous chat completion. Returns the assistant message content."""
        resp = self._client.chat.completions.create(
            model=self._config.model,
            messages=messages,
            temperature=kwargs.get("temperature", self._config.temperature),
            max_tokens=kwargs.get("max_tokens", self._config.max_tokens),
        )
        return resp.choices[0].message.content

    def chat_with_response(self, messages: list[dict], **kwargs):
        """Returns the full response object (for accessing usage, etc.)."""
        return self._client.chat.completions.create(
            model=self._config.model,
            messages=messages,
            temperature=kwargs.get("temperature", self._config.temperature),
            max_tokens=kwargs.get("max_tokens", self._config.max_tokens),
        )