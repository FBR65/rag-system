import uuid
from rag.store.base import VectorStore
from rag.llm.embedder import EmbedderClient
from rag.ingest.okf_loader import OKFLoader
from rag.ingest.email_loader import EmailLoader
from rag.ingest.blog_loader import BlogLoader


def ingest_okf(store: VectorStore, embedder: EmbedderClient,
               bundle_path: str, collection_name: str = "okf_knowledge",
               chunk_size: int = 512, overlap: int = 64,
               since_timestamp: str | None = None) -> int:
    """Load OKF bundle, embed chunks, add to vector store. Returns chunk count."""
    loader = OKFLoader(chunk_size=chunk_size, overlap=overlap)
    chunks = loader.load(bundle_path, since_timestamp=since_timestamp)

    if not chunks:
        return 0

    texts = [c.text for c in chunks]
    vectors = embedder.embed_batch(texts)
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL,
             f"okf:{c.metadata.get('file_path','')}:{c.metadata.get('chunk_index',0)}"))
           for c in chunks]
    metadatas = [c.metadata for c in chunks]

    store.add(collection=collection_name, ids=ids, vectors=vectors,
               texts=texts, metadata=metadatas)
    return len(chunks)


def ingest_emails(store: VectorStore, embedder: EmbedderClient,
                  source_path: str, collection_name: str = "emails",
                  chunk_size: int = 512, overlap: int = 64) -> int:
    """Load emails (.eml + .md), embed chunks, add to vector store."""
    loader = EmailLoader(chunk_size=chunk_size, overlap=overlap)
    chunks = loader.load(source_path)

    if not chunks:
        return 0

    texts = [c.text for c in chunks]
    vectors = embedder.embed_batch(texts)
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL,
             f"email:{c.metadata.get('file_path','')}:{c.metadata.get('chunk_index',0)}"))
           for c in chunks]
    metadatas = [c.metadata for c in chunks]

    store.add(collection=collection_name, ids=ids, vectors=vectors,
               texts=texts, metadata=metadatas)
    return len(chunks)


def ingest_blogs(store: VectorStore, embedder: EmbedderClient,
                 source_path: str, collection_name: str = "blogs",
                 chunk_size: int = 512, overlap: int = 64) -> int:
    """Load blog posts (PDF/TXT/MD), embed chunks, add to vector store."""
    loader = BlogLoader(chunk_size=chunk_size, overlap=overlap)
    chunks = loader.load(source_path)

    if not chunks:
        return 0

    texts = [c.text for c in chunks]
    vectors = embedder.embed_batch(texts)
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL,
             f"blog:{c.metadata.get('file_path','')}:{c.metadata.get('chunk_index',0)}"))
           for c in chunks]
    metadatas = [c.metadata for c in chunks]

    store.add(collection=collection_name, ids=ids, vectors=vectors,
               texts=texts, metadata=metadatas)
    return len(chunks)