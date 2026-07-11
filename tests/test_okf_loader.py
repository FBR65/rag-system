import pytest
from pathlib import Path
from rag.ingest.okf_loader import OKFLoader

@pytest.fixture
def okf_bundle(tmp_path):
    (tmp_path / "index.md").write_text(
        "---\nokf_version: \"0.1\"\n---\n# Wiki Index\n\n- [Test](/concepts/test.md) — desc\n"
    )
    concepts_dir = tmp_path / "concepts"
    concepts_dir.mkdir()
    (concepts_dir / "test.md").write_text(
        "---\n"
        "type: concept\n"
        "title: Test Concept\n"
        "description: A test concept\n"
        "tags: [test, demo]\n"
        "timestamp: 2026-07-11T10:00:00Z\n"
        "---\n"
        "# Test Concept\n\n"
        "This is a test concept with a [link](/concepts/other.md).\n\n"
        "## Section A\n\n"
        "Content of section A.\n"
    )
    (concepts_dir / "other.md").write_text(
        "---\n"
        "type: concept\n"
        "title: Other Concept\n"
        "tags: [linked]\n"
        "timestamp: 2026-07-11T09:00:00Z\n"
        "---\n"
        "# Other Concept\n\nContent.\n"
    )
    return tmp_path

def test_okf_loader_loads_concepts(okf_bundle):
    loader = OKFLoader(chunk_size=200, overlap=20)
    chunks = loader.load(str(okf_bundle))
    assert all(c.metadata.get("source_type") == "okf" for c in chunks)
    assert any(c.metadata.get("type") == "concept" for c in chunks)
    assert any(c.metadata.get("title") == "Test Concept" for c in chunks)

def test_okf_loader_preserves_frontmatter(okf_bundle):
    loader = OKFLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(okf_bundle))
    test_chunks = [c for c in chunks if c.metadata.get("type") == "concept"
                   and c.metadata.get("title") == "Test Concept"]
    assert len(test_chunks) >= 1
    meta = test_chunks[0].metadata
    assert meta["type"] == "concept"
    assert meta["tags"] == ["test", "demo"]
    assert meta["title"] == "Test Concept"
    assert meta["timestamp"] == "2026-07-11T10:00:00Z"

def test_okf_loader_links_as_normalized_paths(okf_bundle):
    loader = OKFLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(okf_bundle))
    test_chunks = [c for c in chunks if c.metadata.get("title") == "Test Concept"]
    assert len(test_chunks) >= 1
    links = test_chunks[0].metadata.get("links", [])
    assert "concepts/other.md" in links
    assert not any("[link]" in l for l in links)
    assert not any("(" in l for l in links)

def test_okf_loader_file_path_is_relative(okf_bundle):
    loader = OKFLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(okf_bundle))
    test_chunks = [c for c in chunks if c.metadata.get("title") == "Test Concept"]
    assert len(test_chunks) >= 1
    assert test_chunks[0].metadata["file_path"] == "concepts/test.md"

def test_okf_loader_skips_index_and_log(okf_bundle):
    loader = OKFLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(okf_bundle))
    assert all(c.metadata.get("file_name") != "index.md" for c in chunks)
    assert all(c.metadata.get("file_name") != "log.md" for c in chunks)

def test_okf_loader_incremental(okf_bundle):
    loader = OKFLoader(chunk_size=500, overlap=0)
    all_chunks = loader.load(str(okf_bundle))
    assert len(all_chunks) >= 1
    last_ts = "2026-07-11T10:00:00Z"
    inc_chunks = loader.load(str(okf_bundle), since_timestamp=last_ts)
    assert len(inc_chunks) == 0