import email
import re
import yaml
from pathlib import Path
from rag.ingest.chunker import TextChunker, Chunk

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


class EmailLoader:
    """Loads emails from .eml and .md files.

    .eml: parsed via Python email module, headers extracted.
    .md: parsed with YAML frontmatter (from, to, subject, date) + markdown body.

    Both formats produce chunks with structured metadata:
    source_type=email, type=email, file_path, file_name, title (=subject),
    from, to, date, links=[], timestamp (=date).
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self._chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)

    def load(self, source_path: str) -> list[Chunk]:
        root = Path(source_path)
        if not root.is_dir():
            raise FileNotFoundError(f"Email source not found: {source_path}")

        all_chunks: list[Chunk] = []

        for f in sorted(root.rglob("*")):
            if not f.is_file():
                continue
            suffix = f.suffix.lower()

            if suffix == ".eml":
                chunks = self._load_eml(f, root)
            elif suffix == ".md":
                chunks = self._load_md(f, root)
            else:
                continue

            all_chunks.extend(chunks)

        return all_chunks

    def _load_eml(self, path: Path, root: Path) -> list[Chunk]:
        with open(path, "rb") as f:
            msg = email.message_from_binary_file(f)

        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    body = part.get_payload(decode=True).decode("utf-8", errors="replace")
                    break
        else:
            payload = msg.get_payload(decode=True)
            body = payload.decode("utf-8", errors="replace") if payload else ""

        subject = msg.get("Subject", "")
        sender = msg.get("From", "")
        recipient = msg.get("To", "")
        date = msg.get("Date", "")

        base_meta = {
            "source_type": "email",
            "type": "email",
            "file_name": path.name,
            "file_path": str(path.relative_to(root)),
            "title": subject,
            "subject": subject,
            "from": sender,
            "to": recipient,
            "date": date,
            "timestamp": date,
            "tags": [],
            "links": [],
        }

        full_text = f"Subject: {subject}\nFrom: {sender}\n\n{body}"
        return self._chunker.chunk(full_text, base_metadata=base_meta)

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

        subject = frontmatter.get("subject", path.stem)
        sender = frontmatter.get("from", "")
        recipient = frontmatter.get("to", "")
        date = frontmatter.get("date", "")

        base_meta = {
            "source_type": "email",
            "type": "email",
            "file_name": path.name,
            "file_path": str(path.relative_to(root)),
            "title": subject,
            "subject": subject,
            "from": sender,
            "to": recipient,
            "date": date,
            "timestamp": date,
            "tags": [],
            "links": [],
        }

        full_text = f"Subject: {subject}\nFrom: {sender}\n\n{body.strip()}"
        return self._chunker.chunk(full_text, base_metadata=base_meta)