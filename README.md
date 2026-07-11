# RAG System with OKF Knowledge and Graph Retrieval

A modular Retrieval-Augmented Generation (RAG) system designed for company knowledge stored in the Open Knowledge Format (OKF), with support for ingesting emails and blog posts. Features cross-link-based graph retrieval, pluggable vector database backends, and OpenAI-compatible LLM/embedding endpoints.

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Key Features](#key-features)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Configuration](#configuration)
7. [Usage](#usage)
8. [Graph Retrieval](#graph-retrieval)
9. [Vector Database Backends](#vector-database-backends)
10. [Ingest Sources](#ingest-sources)
11. [Testing](#testing)
12. [License](#license)

---

## Overview

This system provides a three-layer RAG pipeline:

1. **Ingest Layer** -- Loads OKF bundles, email directories, and blog file directories. Chunks and embeds documents into separate VectorDB collections with structured metadata columns.
2. **Router Layer** -- An LLM-based query router classifies incoming queries, selects relevant collections, sets metadata filters, and decides whether graph expansion via cross-links should be activated.
3. **Retrieval Layer** -- Performs vector search across selected collections, optionally expands results by following OKF cross-links (graph traversal), assembles context, and generates an answer via an LLM.

The vector database is encapsulated behind a `VectorStore` protocol interface. Swapping LanceDB for Milvus or Qdrant requires only a new adapter implementation and a configuration change. No other code modifications are needed.

---

## Architecture

```
Query --> Router (LLM) --> Collection selection
                           + Metadata filter
                           + Graph expansion flag
                                |
                +---------------+---------------+
                v               v               v
          okf_knowledge      emails          blogs
          (VectorDB)      (VectorDB)     (VectorDB)
                |
                v
        Phase 1: Vector Search (top-k)
                |
                v
        Phase 2: Graph Expansion (optional)
        - Extract cross-links from Phase 1 results
        - Fetch linked chunks via search_by_metadata
        - Multi-hop traversal (configurable: max_hops)
        - Deduplicate and merge
                |
                v
        Phase 3: Context Assembly
                |
                v
        LLM Generation
                |
                v
           Answer + Sources
```

### Ingest Pipeline

```
OKF Bundle  --> OKF Loader  --> Chunker --> Embedder
               (frontmatter -> structured columns)
               (cross-links -> links column)

Emails      --> Email Loader --> Chunker --> Embedder
(.eml / .md)  (headers -> structured columns)

Blogs       --> Blog Loader  --> Chunker --> Embedder
(PDF/TXT/MD)  (frontmatter -> structured columns)

All embeddings --> VectorStore.add(collection, ...)
                  (with structured metadata columns)
```

---

## Key Features

| Feature | Description |
|---------|-------------|
| OKF-aware ingestion | Parses OKF frontmatter (`type`, `tags`, `title`, `timestamp`) into structured VectorDB columns. Extracts cross-links as normalized relative paths. |
| Graph retrieval | After vector search, follows OKF cross-links to find related chunks via `search_by_metadata`. Configurable multi-hop traversal. |
| Metadata filtering | The query router can set metadata filters (e.g., `{"type": "policy"}`) that are applied during vector search. |
| Swappable VectorDB | LanceDB (default), Milvus (stub), Qdrant (stub). Exchange requires only a config change and a new adapter. |
| OpenAI-compatible endpoints | LLM and embedder clients work with any OpenAI-compatible API (OpenAI, OpenRouter, Ollama, vLLM). |
| Persistent index | LanceDB stores data on disk. The index survives process restarts and is rebuildable from source files at any time. |
| Incremental indexing | OKF loader supports `since_timestamp` parameter to re-index only files with newer timestamps. |
| File-based blog ingestion | Supports PDF, TXT, and MD files from a directory. No RSS/Atom feed dependency. |
| Email ingestion | Supports both `.eml` (RFC 822) and `.md` (YAML frontmatter) email formats. |

---

## Project Structure

```
rag-system/
├── pyproject.toml
├── config.example.yaml          # Template config (no secrets)
├── config.yaml                  # Actual config (gitignored)
├── src/
│   └── rag/
│       ├── __init__.py
│       ├── config.py            # Pydantic Settings (LLM, Embedder, VectorDB, Graph)
│       ├── pipeline.py          # End-to-end RAG pipeline
│       ├── llm/
│       │   ├── client.py        # OpenAI-compatible LLM client
│       │   └── embedder.py      # OpenAI-compatible embedder
│       ├── store/
│       │   ├── base.py          # VectorStore protocol + factory
│       │   ├── lancedb_store.py # LanceDB adapter (structured metadata)
│       │   ├── milvus_store.py  # Milvus adapter (stub)
│       │   └── qdrant_store.py  # Qdrant adapter (stub)
│       ├── ingest/
│       │   ├── chunker.py       # Generic text chunker (sliding window)
│       │   ├── okf_loader.py    # OKF loader (frontmatter + cross-links)
│       │   ├── email_loader.py  # Email loader (.eml + .md)
│       │   ├── blog_loader.py   # Blog loader (PDF/TXT/MD)
│       │   └── pipeline.py      # Ingest factory functions
│       ├── router/
│       │   └── query_router.py  # LLM-based query router
│       └── retrieval/
│           ├── retriever.py     # Vector search + graph expansion + context assembly
│           └── graph_expander.py # Cross-link traversal engine
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_llm_client.py
    ├── test_embedder.py
    ├── test_vector_store.py
    ├── test_lancedb_store.py
    ├── test_chunker.py
    ├── test_okf_loader.py
    ├── test_email_loader.py
    ├── test_blog_loader.py
    ├── test_query_router.py
    ├── test_graph_expander.py
    ├── test_retriever.py
    ├── test_pipeline.py
    ├── test_ingest_pipeline.py
    └── test_integration.py
```

---

## Installation

### Prerequisites

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/) package manager

### Steps

```bash
# Clone the repository
git clone https://github.com/FBR65/rag-system.git
cd rag-system

# Create virtual environment and install dependencies
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Optional: install Milvus or Qdrant support
uv pip install -e ".[milvus]"   # for Milvus backend
uv pip install -e ".[qdrant]"   # for Qdrant backend
```

---

## Configuration

Copy the example config and fill in your values. The actual `config.yaml` is gitignored and will never be committed.

```bash
cp config.example.yaml config.yaml
```

### Configuration Reference

```yaml
# LLM endpoint (OpenAI-compatible)
llm:
  base_url: "http://localhost:11434/v1"
  api_key: "your-api-key"
  model: "deepseek-v4-pro"
  temperature: 0.0
  max_tokens: 2048

# Embedder endpoint (OpenAI-compatible)
embedder:
  base_url: "http://localhost:11434/v1"
  api_key: "your-api-key"
  model: "nomic-embed-text"
  dimensions: 768

# Vector database
vector_store:
  backend: "lancedb"            # "lancedb" | "milvus" | "qdrant"
  path: "./data/lancedb"
  persistent: true              # persist to disk
  # milvus_uri: "http://localhost:19530"
  # qdrant_url: "http://localhost:6333"

# Collection names
collections:
  okf: "okf_knowledge"
  emails: "emails"
  blogs: "blogs"

# Graph retrieval via OKF cross-links
graph_expansion:
  enabled: true
  max_hops: 1                   # 1 = direct links, 2 = links of links
  max_nodes: 20                 # max additional chunks from graph traversal

# Source paths
okf_bundle_path: "/path/to/okf/bundle"
email_source_path: "/path/to/emails"
blog_source_path: "/path/to/blogs"

# Retrieval tuning
router_top_k: 5
retrieval_top_k: 10
```

### Environment Variable Overrides

All configuration values can be overridden via environment variables with the `RAG_` prefix and `__` as the nesting delimiter:

```bash
export RAG_LLM__BASE_URL="https://openrouter.ai/api/v1"
export RAG_LLM__API_KEY="sk-or-..."
export RAG_LLM__MODEL="deepseek/deepseek-chat"
export RAG_EMBEDDER__MODEL="nomic-embed-text"
export RAG_VECTOR_STORE__BACKEND="lancedb"
export RAG_GRAPH_EXPANSION__MAX_HOPS=2
```

---

## Usage

### Ingesting Documents

```python
from rag.config import RagConfig
from rag.store.base import get_vector_store
from rag.llm.embedder import EmbedderClient
from rag.ingest.pipeline import ingest_okf, ingest_emails, ingest_blogs

config = RagConfig()
store = get_vector_store(config)
embedder = EmbedderClient(config.embedder)

# Create collections
store.create_collection("okf_knowledge", dimension=config.embedder.dimensions)
store.create_collection("emails", dimension=config.embedder.dimensions)
store.create_collection("blogs", dimension=config.embedder.dimensions)

# Ingest OKF bundle (with incremental indexing)
count = ingest_okf(
    store=store,
    embedder=embedder,
    bundle_path=config.okf_bundle_path,
    collection_name="okf_knowledge",
)
print(f"Ingested {count} OKF chunks")

# Ingest emails
count = ingest_emails(
    store=store,
    embedder=embedder,
    source_path=config.email_source_path,
    collection_name="emails",
)

# Ingest blogs
count = ingest_blogs(
    store=store,
    embedder=embedder,
    source_path=config.blog_source_path,
    collection_name="blogs",
)

# Incremental OKF re-indexing (only files newer than last_ts)
count = ingest_okf(
    store=store,
    embedder=embedder,
    bundle_path=config.okf_bundle_path,
    collection_name="okf_knowledge",
    since_timestamp="2026-07-11T10:00:00Z",
)
```

### Querying the Pipeline

```python
from rag.config import RagConfig
from rag.store.base import get_vector_store
from rag.llm.client import LLMClient
from rag.llm.embedder import EmbedderClient
from rag.router.query_router import QueryRouter
from rag.retrieval.retriever import Retriever
from rag.retrieval.graph_expander import GraphExpander
from rag.pipeline import RAGPipeline

config = RagConfig()

llm = LLMClient(config.llm)
embedder = EmbedderClient(config.embedder)
store = get_vector_store(config)

router = QueryRouter(llm, config.collections, config.graph_expansion)
expander = GraphExpander(
    store=store,
    max_hops=config.graph_expansion.max_hops,
    max_nodes=config.graph_expansion.max_nodes,
)
retriever = Retriever(
    store=store,
    embedder=embedder,
    top_k=config.retrieval_top_k,
    graph_expander=expander,
)

pipeline = RAGPipeline(
    llm=llm,
    embedder=embedder,
    store=store,
    router=router,
    retriever=retriever,
)

# Simple query
answer = pipeline.query("How many vacation days do I have?")
print(answer)

# Full query with sources and routing info
result = pipeline.query_with_sources("What is the vacation approval process?")
print(f"Answer: {result.answer}")
print(f"Sources: {len(result.sources)} chunks")
print(f"Routing: {result.routing.collections}")
print(f"Graph expansion: {result.routing.graph_expansion}")
for source in result.sources:
    print(f"  [{source.metadata.get('source_type')}] "
          f"{source.metadata.get('title', '')} "
          f"(score: {source.score:.4f})")
```

---

## Graph Retrieval

The graph retrieval feature leverages cross-links between OKF documents to expand the context beyond what vector similarity search alone can find.

### How It Works

1. **Ingest phase:** The OKF loader extracts cross-links from Markdown body text. A link like `[approval process](/concepts/approval_process.md)` is normalized to `concepts/approval_process.md` and stored in the `links` metadata column of every chunk from that file.

2. **Routing phase:** The query router uses an LLM to decide whether graph expansion is appropriate for a given query. It sets the `graph_expansion` flag to `true` only when:
   - The `okf_knowledge` collection is in the selected collections.
   - The query would benefit from related/linked context.
   - The global `graph_expansion.enabled` config is `true`.

3. **Expansion phase:** After vector search, the `GraphExpander` component:
   - Extracts `links` from the metadata of the initial search results.
   - Calls `store.search_by_metadata(collection, {"file_path": link})` for each linked path.
   - Deduplicates results against the initial set.
   - Repeats for `max_hops` iterations (multi-hop traversal), following links from expanded results.
   - Stops when `max_nodes` additional chunks have been found or no more links remain.

### Example Traversal

```
Vector search result: concepts/vacation.md
  links: ["concepts/approval_process.md"]
    |
    v  search_by_metadata(file_path="concepts/approval_process.md")
    |
    v  concepts/approval_process.md chunks
         links: ["concepts/hr_portal.md"]
           |
           v  Hop 2: search_by_metadata(file_path="concepts/hr_portal.md")
           |
           v  concepts/hr_portal.md chunks
```

### Configuration

```yaml
graph_expansion:
  enabled: true       # global on/off
  max_hops: 1         # 1 = direct links, 2 = links of links
  max_nodes: 20       # max additional chunks from graph traversal
```

### Requirements

- OKF source files must have YAML frontmatter with at least a `type` field.
- Cross-links must be Markdown links in the format `[text](/relative/path.md)`.
- The VectorDB adapter must implement `search_by_metadata` with support for `file_path` filtering.

---

## Vector Database Backends

### LanceDB (Default)

LanceDB is the default backend. It stores data on disk as Arrow files and requires no separate server process.

**Structured metadata columns** are stored as top-level Arrow fields for queryability:

| Column | Type | Description |
|--------|------|-------------|
| `id` | string | Unique document ID |
| `vector` | list[float32] | Embedding vector |
| `text` | string | Chunk text content |
| `source_type` | string | `okf`, `email`, or `blog` |
| `type` | string | OKF frontmatter type (`concept`, `policy`, `how-to`, etc.) |
| `file_path` | string | Relative path within source bundle |
| `file_name` | string | File name |
| `title` | string | Document title |
| `timestamp` | string | OKF frontmatter timestamp (ISO 8601) |
| `tags` | list[string] | OKF frontmatter tags |
| `links` | list[string] | Normalized cross-link paths |
| `metadata` | string | JSON catch-all for remaining metadata fields |

### Milvus (Stub)

A protocol-compliant stub is provided. Full implementation requires `pip install rag-system[milvus]` and a running Milvus instance. To activate:

```yaml
vector_store:
  backend: "milvus"
  milvus_uri: "http://localhost:19530"
```

### Qdrant (Stub)

A protocol-compliant stub is provided. Full implementation requires `pip install rag-system[qdrant]` and a running Qdrant instance. To activate:

```yaml
vector_store:
  backend: "qdrant"
  qdrant_url: "http://localhost:6333"
  qdrant_api_key: "your-qdrant-key"
```

### Implementing a New Backend

Create a class that fulfills the `VectorStore` protocol defined in `src/rag/store/base.py`. The protocol requires six methods:

| Method | Signature | Purpose |
|--------|-----------|---------|
| `create_collection` | `(name: str, dimension: int) -> None` | Create a collection/table |
| `add` | `(collection, ids, vectors, texts, metadata) -> None` | Batch add documents |
| `search` | `(collection, query_vector, top_k, filter) -> list[SearchResult]` | Vector similarity search |
| `search_by_metadata` | `(collection, filter, top_k) -> list[SearchResult]` | Metadata-only search (no vector) |
| `delete` | `(collection, ids) -> None` | Delete documents by ID |
| `drop_collection` | `(name: str) -> None` | Drop an entire collection |

Register the new backend in the `get_vector_store()` factory function in `base.py`. No other code changes are required -- the router, retriever, graph expander, and pipeline all operate against the protocol interface.

---

## Ingest Sources

### OKF Bundles

OKF (Open Knowledge Format) bundles are directories of Markdown files with YAML frontmatter. The loader expects:

- **Required frontmatter fields:** `type` (concept, policy, how-to, etc.)
- **Optional frontmatter fields:** `title`, `description`, `tags` (list), `timestamp` (ISO 8601)
- **Body:** Markdown content. Cross-links in the format `[text](/concepts/other.md)` are extracted and normalized.
- **Reserved files (skipped):** `index.md`, `log.md`, `SCHEMA.md`

Incremental indexing is supported via the `since_timestamp` parameter. Only files with a `timestamp` newer than the given value are loaded.

### Emails

The email loader supports two formats from a single directory:

| Format | Description |
|--------|-------------|
| `.eml` | Standard RFC 822 email files. Parsed with Python's `email` module. Headers (`From`, `To`, `Subject`, `Date`) are extracted as metadata. |
| `.md` | Markdown files with YAML frontmatter containing `from`, `to`, `subject`, `date` fields. Body is the email content. |

All email chunks have `source_type=email`, `type=email`, `links=[]` (no cross-links), and `timestamp` set to the email date.

### Blogs

The blog loader supports three file formats from a single directory:

| Format | Description |
|--------|-------------|
| `.pdf` | PDF files. Text extracted via PyMuPDF (`fitz`). Title is set to the filename stem. |
| `.txt` | Plain text files. Title is set to the filename stem. |
| `.md` | Markdown files with optional YAML frontmatter (`title`, `tags`, `date`). Body is the blog content. |

All blog chunks have `source_type=blog`, `type=blog`, `links=[]` (no cross-links).

---

## Testing

The project includes 50 tests covering all components, from unit tests for individual modules to an integration test that exercises the full pipeline with a real LanceDB instance.

### Running Tests

```bash
# Run all tests
source .venv/bin/activate
python -m pytest tests/ -v

# Run a specific test file
python -m pytest tests/test_graph_expander.py -v

# Run the integration test only
python -m pytest tests/test_integration.py -v
```

### Test Coverage

| Test File | Tests | What It Covers |
|-----------|-------|----------------|
| `test_config.py` | 4 | Configuration loading from env, graph expansion defaults, persistence flag |
| `test_llm_client.py` | 1 | LLM client chat completion with mocked OpenAI response |
| `test_embedder.py` | 2 | Single and batch embedding with mocked OpenAI response |
| `test_vector_store.py` | 2 | SearchResult dataclass, VectorStore protocol interface |
| `test_lancedb_store.py` | 6 | CRUD operations, metadata search, metadata filter, persistence |
| `test_chunker.py` | 3 | Basic chunking, short text, metadata propagation |
| `test_okf_loader.py` | 6 | Concept loading, frontmatter preservation, link normalization, file paths, reserved file skipping, incremental indexing |
| `test_email_loader.py` | 3 | `.eml` loading, `.md` loading, structured metadata |
| `test_blog_loader.py` | 3 | `.txt` loading, `.md` with frontmatter, structured metadata |
| `test_query_router.py` | 3 | OKF routing, multi-collection with filter, graph expansion guard |
| `test_graph_expander.py` | 5 | Single-hop, deduplication, multi-hop, max_nodes limit, no-links case |
| `test_retriever.py` | 4 | Multi-collection search, metadata filter, graph expansion, context assembly |
| `test_pipeline.py` | 3 | End-to-end, filter + graph passthrough, source inclusion |
| `test_ingest_pipeline.py` | 3 | OKF ingest, email ingest (.eml + .md), blog ingest (TXT + MD) |
| `test_integration.py` | 2 | Full pipeline with real LanceDB + graph expansion, persistence across instances |

### Integration Test

The integration test (`test_full_pipeline_with_graph_expansion`) creates an OKF bundle with cross-linked documents, ingests them into a real LanceDB instance, and runs a full query through the pipeline. It verifies that:

- The router correctly identifies the query as a policy question with graph expansion.
- Vector search finds the primary document (`vacation.md`).
- Graph expansion follows the cross-link to `approval_process.md`.
- Both documents appear in the final sources.
- The LLM answer references content from both documents.

---

## License

Private repository. All rights reserved.