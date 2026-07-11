import pytest
from pathlib import Path
from rag.ingest.blog_loader import BlogLoader

@pytest.fixture
def blog_dir(tmp_path):
    (tmp_path / "post1.txt").write_text(
        "This is a blog post about Python performance.\n" * 10
    )
    (tmp_path / "post2.md").write_text(
        "---\n"
        "title: Rust vs Go\n"
        "tags: [rust, go, performance]\n"
        "date: 2026-07-10\n"
        "---\n"
        "# Rust vs Go\n\n"
        "A comparison of Rust and Go for backend services.\n" * 5
    )
    return tmp_path

def test_blog_loader_loads_txt(blog_dir):
    loader = BlogLoader(chunk_size=200, overlap=0)
    chunks = loader.load(str(blog_dir))
    txt_chunks = [c for c in chunks if c.metadata.get("file_name") == "post1.txt"]
    assert len(txt_chunks) >= 1
    assert txt_chunks[0].metadata["source_type"] == "blog"

def test_blog_loader_loads_md_with_frontmatter(blog_dir):
    loader = BlogLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(blog_dir))
    md_chunks = [c for c in chunks if c.metadata.get("file_name") == "post2.md"]
    assert len(md_chunks) >= 1
    assert md_chunks[0].metadata["source_type"] == "blog"
    assert md_chunks[0].metadata["title"] == "Rust vs Go"
    assert md_chunks[0].metadata["tags"] == ["rust", "go", "performance"]
    assert md_chunks[0].metadata["timestamp"] == "2026-07-10"

def test_blog_loader_structured_metadata(blog_dir):
    loader = BlogLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(blog_dir))
    for c in chunks:
        assert c.metadata["source_type"] == "blog"
        assert "file_path" in c.metadata
        assert "title" in c.metadata
        assert "type" in c.metadata
        assert "links" in c.metadata
        assert "timestamp" in c.metadata