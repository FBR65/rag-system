import pytest
from pathlib import Path
from rag.ingest.email_loader import EmailLoader

@pytest.fixture
def email_dir(tmp_path):
    (tmp_path / "test.eml").write_text(
        "From: alice@example.com\n"
        "To: bob@example.com\n"
        "Subject: Test Email\n"
        "Date: 2026-07-11\n"
        "\n"
        "This is the email body content.\n"
    )
    (tmp_path / "meeting.md").write_text(
        "---\n"
        "from: charlie@example.com\n"
        "to: team@example.com\n"
        "subject: Meeting Notes\n"
        "date: 2026-07-10\n"
        "---\n"
        "# Meeting Notes\n\n"
        "Discussed project timeline and milestones.\n"
    )
    return tmp_path

def test_email_loader_loads_eml(email_dir):
    loader = EmailLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(email_dir))
    eml_chunks = [c for c in chunks if c.metadata.get("file_name") == "test.eml"]
    assert len(eml_chunks) >= 1
    assert eml_chunks[0].metadata["source_type"] == "email"
    assert eml_chunks[0].metadata["subject"] == "Test Email"
    assert eml_chunks[0].metadata["from"] == "alice@example.com"

def test_email_loader_loads_md(email_dir):
    loader = EmailLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(email_dir))
    md_chunks = [c for c in chunks if c.metadata.get("file_name") == "meeting.md"]
    assert len(md_chunks) >= 1
    assert md_chunks[0].metadata["source_type"] == "email"
    assert md_chunks[0].metadata["subject"] == "Meeting Notes"
    assert md_chunks[0].metadata["from"] == "charlie@example.com"

def test_email_loader_structured_metadata(email_dir):
    loader = EmailLoader(chunk_size=500, overlap=0)
    chunks = loader.load(str(email_dir))
    for c in chunks:
        assert c.metadata["source_type"] == "email"
        assert "file_path" in c.metadata
        assert "title" in c.metadata
        assert "type" in c.metadata
        assert "links" in c.metadata
        assert "timestamp" in c.metadata