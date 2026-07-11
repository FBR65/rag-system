from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseModel):
    """OpenAI-compatible LLM endpoint. Works with OpenAI, OpenRouter, Ollama, vLLM."""
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "dummy"
    model: str = "deepseek-v4-pro"
    temperature: float = 0.0
    max_tokens: int = 2048


class EmbedderConfig(BaseModel):
    """OpenAI-compatible embedding endpoint."""
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "dummy"
    model: str = "nomic-embed-text"
    dimensions: int = 768


class VectorStoreConfig(BaseModel):
    backend: str = "lancedb"
    path: str = "./data/lancedb"
    persistent: bool = True
    milvus_uri: str | None = None
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None


class CollectionConfig(BaseModel):
    okf: str = "okf_knowledge"
    emails: str = "emails"
    blogs: str = "blogs"


class GraphExpansionConfig(BaseModel):
    """Graph-Retrieval via OKF cross-links."""
    enabled: bool = True
    max_hops: int = 1
    max_nodes: int = 20


class RagConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_nested_delimiter="__")

    llm: LLMConfig = LLMConfig()
    embedder: EmbedderConfig = EmbedderConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    collections: CollectionConfig = CollectionConfig()
    graph_expansion: GraphExpansionConfig = GraphExpansionConfig()

    okf_bundle_path: str | None = None
    email_source_path: str | None = None
    blog_source_path: str | None = None

    router_top_k: int = 5
    retrieval_top_k: int = 10