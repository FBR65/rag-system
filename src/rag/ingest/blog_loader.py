import re
import yaml
from pathlib import Path
from rag.ingest.chunker import TextChunker, Chunk

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


class BlogLoader:
    """Loads blog posts from files (PDF, TXT, MD).

    PDF: extracted via pymupdf (fitz).
    TXT: raw text, title = filename.
    MD: frontmatter parsed (title, tags, date) + body.

    All formats produce chunks with structured metadata:
    source_type=blog, type=blog, file_path, file_name, title, tags, links=[], timestamp.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self._chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)

    def load(self, source_path: str) -> list[Chunk]:
        root = Path(source_path)
        if not root.is_dir():
            raise FileNotFoundError(f"Blog source not found: {source_path}")

        all_chunks: list[Chunk] = []

        for f in sorted(root.rglob("*")):
            if not f.is_file():
                continue
            suffix = f.suffix.lower()

            if suffix == ".pdf":
                chunks = self._load_pdf(f, root)
            elif suffix in (".txt",):
                chunks = self._load_txt(f, root)
            elif suffix == ".md":
                chunks = self._load_md(f, root)
            else:
                continue

            all_chunks.extend(chunks)

        return all_chunks

    def _extract_pdf(self, path: Path) -> str:
        """Extract text from PDF using pymupdf."""
        import fitz
        doc = fitz.open(str(path))
        text = "\n\n".join(page.get_text() for page in doc)
        doc.close()
        return text

    def _load_pdf(self, path: Path, root: Path) -> list[Chunk]:
        text = self._extract_pdf(path)
        if not text.strip():
            return []

        base_meta = {
            "source_type": "blog",
            "type": "blog",
            "file_name": path.name,
            "file_path": str(path.relative_to(root)),
            "title": path.stem,
            "tags": [],
            "links": [],
            "timestamp": "",
        }
        return self._chunker.chunk(text.strip(), base_metadata=base_meta)

    def _load_txt(self, path: Path, root: Path) -> list[Chunk]:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return []

        base_meta = {
            "source_type": "blog",
            "type": "blog",
            "file_name": path.name,
            "file_path": str(path.relative_to(root)),
            "title": path.stem,
            "tags": [],
            "links": [],
            "timestamp": "",
        }
        return self._chunker.chunk(text.strip(), base_metadata=base_meta)

    def _load_md(self, path: Path, root: Path) -> list[Chunk]:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return []

        match = FRONTMATTER_RE.match(text)
        if match:
            fm_raw, body = match.group(1), match.group(2)
            try:
                frontmatter = yaml.safe_load(fm_raw) or {}
            except yaml.YAMLError:
                frontmatter = {}
                body = text
        else:
            frontmatter = {}
            body = text

        title = frontmatter.get("title", path.stem)
        tags = frontmatter.get("tags", [])
        date = frontmatter.get("date", "")

        base_meta = {
            "source_type": "blog",
            "type": "blog",
            "file_name": path.name,
            "file_path": str(path.relative_to(root)),
            "title": title,
            "tags": list(tags) if tags else [],
            "links": [],
            "timestamp": str(date) if date else "",
        }
        return self._chunker.chunk(body.strip(), base_metadata=base_meta)