from openai import OpenAI
from rag.config import EmbedderConfig


class EmbedderClient:
    """OpenAI-compatible Embedder-Client."""

    def __init__(self, config: EmbedderConfig):
        self._config = config
        self._client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
        )

    def embed(self, text: str) -> list[float]:
        """Embed a single text string."""
        resp = self._client.embeddings.create(
            model=self._config.model,
            input=text,
        )
        return resp.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts. Returns list of embeddings."""
        resp = self._client.embeddings.create(
            model=self._config.model,
            input=texts,
        )
        return [d.embedding for d in resp.data]