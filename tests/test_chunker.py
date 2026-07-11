from rag.ingest.chunker import TextChunker

def test_chunker_basic():
    chunker = TextChunker(chunk_size=100, overlap=20)
    text = "A" * 250
    chunks = chunker.chunk(text)
    assert len(chunks) >= 3
    assert len(chunks[0].text) <= 100

def test_chunker_short_text():
    chunker = TextChunker(chunk_size=100, overlap=20)
    chunks = chunker.chunk("short text")
    assert len(chunks) == 1
    assert chunks[0].text == "short text"

def test_chunker_with_metadata():
    chunker = TextChunker(chunk_size=50, overlap=10)
    chunks = chunker.chunk("hello world " * 20, base_metadata={"source": "test"})
    assert all(c.metadata["source"] == "test" for c in chunks)
    assert all("chunk_index" in c.metadata for c in chunks)