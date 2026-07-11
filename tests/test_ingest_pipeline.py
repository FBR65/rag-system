from unittest.mock import MagicMock
from rag.ingest.pipeline import ingest_okf, ingest_emails, ingest_blogs

def test_ingest_okf_calls_store(tmp_path):
    concepts = tmp_path / "concepts"
    concepts.mkdir()
    (concepts / "test.md").write_text(
        "---\ntype: concept\ntitle: Test\ntimestamp: 2026-07-11T10:00:00Z\n---\nBody text here.\n"
    )
    mock_store = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.embed_batch.return_value = [[0.1, 0.2, 0.3]]
    count = ingest_okf(store=mock_store, embedder=mock_embedder,
                       bundle_path=str(tmp_path), collection_name="okf_knowledge")
    assert count == 1
    mock_store.add.assert_called_once()

def test_ingest_emails_eml_and_md(tmp_path):
    (tmp_path / "test.eml").write_text(
        "From: a@b.com\nTo: c@d.com\nSubject: Test\nDate: 2026-07-11\n\nBody.\n"
    )
    (tmp_path / "note.md").write_text(
        "---\nfrom: x@y.com\nsubject: MD Email\ndate: 2026-07-10\n---\nBody.\n"
    )
    mock_store = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.embed_batch.return_value = [[0.1, 0.2], [0.3, 0.4]]
    count = ingest_emails(store=mock_store, embedder=mock_embedder,
                          source_path=str(tmp_path), collection_name="emails")
    assert count == 2

def test_ingest_blogs_txt_and_md(tmp_path):
    (tmp_path / "post.txt").write_text("Blog post content.\n" * 10)
    (tmp_path / "article.md").write_text(
        "---\ntitle: Article\ntags: [tech]\ndate: 2026-07-10\n---\n# Article\n\nContent.\n"
    )
    mock_store = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.embed_batch.return_value = [[0.1, 0.2], [0.3, 0.4]]
    count = ingest_blogs(store=mock_store, embedder=mock_embedder,
                         source_path=str(tmp_path), collection_name="blogs")
    assert count >= 2