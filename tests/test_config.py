from rag.config import RagConfig

def test_config_loads_from_env(monkeypatch):
    monkeypatch.setenv("RAG_LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("RAG_LLM_API_KEY", "test-key")
    monkeypatch.setenv("RAG_LLM_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("RAG_EMBEDDER_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("RAG_EMBEDDER_API_KEY", "test-key")
    monkeypatch.setenv("RAG_EMBEDDER_MODEL", "nomic-embed-text")
    monkeypatch.setenv("RAG_VECTOR_STORE_BACKEND", "lancedb")
    monkeypatch.setenv("RAG_VECTOR_STORE_PATH", "/tmp/lancedb")

    cfg = RagConfig()
    assert cfg.llm.base_url == "http://localhost:11434/v1"
    assert cfg.llm.model == "deepseek-v4-pro"
    assert cfg.embedder.model == "nomic-embed-text"
    assert cfg.vector_store.backend == "lancedb"
    assert cfg.okf_bundle_path is None

def test_config_graph_expansion_defaults(monkeypatch):
    monkeypatch.setenv("RAG_GRAPH_EXPANSION__ENABLED", "true")
    monkeypatch.setenv("RAG_GRAPH_EXPANSION__MAX_HOPS", "2")
    monkeypatch.setenv("RAG_GRAPH_EXPANSION__MAX_NODES", "30")
    cfg = RagConfig()
    assert cfg.graph_expansion.enabled is True
    assert cfg.graph_expansion.max_hops == 2
    assert cfg.graph_expansion.max_nodes == 30

def test_config_blog_source_path():
    cfg = RagConfig()
    assert cfg.blog_source_path is None

def test_config_persistent_default():
    cfg = RagConfig()
    assert cfg.vector_store.persistent is True