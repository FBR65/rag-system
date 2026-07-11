import re
import yaml
from pathlib import Path
from rag.ingest.chunker import TextChunker, Chunk

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)
OKF_LINK_RE = re.compile(r'\[([^\]]*)\]\((?!https?://)([^)]+\.md)\)')
RESERVED_FILES = {"index.md", "log.md", "SCHEMA.md"}
METADATA_FILES = {"SCHEMA.md"}


def normalize_link_path(url: str) -> str:
    """Normalize an OKF link URL to a bundle-relative path."""
    return url.lstrip("/")


class OKFLoader:
    """Loads OKF bundle, extracts frontmatter as metadata, chunks content.

    Cross-links are stored as normalized relative paths in the `links` field.
    This enables GraphExpander to traverse the OKF knowledge graph.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self._chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)

    def load(self, bundle_path: str, since_timestamp: str | None = None) -> list[Chunk]:
        """Load all OKF concept files from bundle_path.
        If since_timestamp is given, only load files with newer timestamp.
        """
        root = Path(bundle_path)
        if not root.is_dir():
            raise FileNotFoundError(f"OKF bundle not found: {bundle_path}")

        all_chunks: list[Chunk] = []

        for md_file in sorted(root.rglob("*.md")):
            name = md_file.name

            if name in RESERVED_FILES or name in METADATA_FILES:
                continue

            text = md_file.read_text(encoding="utf-8")
            if not text.strip():
                continue

            match = FRONTMATTER_RE.match(text)
            if not match:
                continue

            fm_raw, body = match.group(1), match.group(2)
            try:
                frontmatter = yaml.safe_load(fm_raw) or {}
            except yaml.YAMLError:
                continue

            if not frontmatter.get("type"):
                continue

            # Normalize timestamp to ISO string (YAML may parse as datetime)
            file_ts = frontmatter.get("timestamp")
            if file_ts is not None and not isinstance(file_ts, str):
                # Normalize datetime to ISO string with Z suffix
                ts_str = file_ts.isoformat()
                if ts_str.endswith("+00:00"):
                    ts_str = ts_str.replace("+00:00", "Z")
                frontmatter["timestamp"] = ts_str
                file_ts = ts_str

            if since_timestamp and file_ts and file_ts <= since_timestamp:
                continue

            links = []
            for m in OKF_LINK_RE.finditer(body):
                url = m.group(2)
                links.append(normalize_link_path(url))

            base_meta = {
                **frontmatter,
                "source_type": "okf",
                "file_name": name,
                "file_path": str(md_file.relative_to(root)),
                "links": links,
            }

            chunks = self._chunker.chunk(body.strip(), base_metadata=base_meta)
            all_chunks.extend(chunks)

        return all_chunks