from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    metadata: dict


class TextChunker:
    """Sliding-window text chunker with overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self._chunk_size = chunk_size
        self._overlap = overlap

    def chunk(self, text: str, base_metadata: dict | None = None) -> list[Chunk]:
        base = base_metadata or {}
        if len(text) <= self._chunk_size:
            return [Chunk(text=text, metadata={**base, "chunk_index": 0})]

        chunks = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self._chunk_size, len(text))
            chunk_text = text[start:end]
            chunks.append(Chunk(
                text=chunk_text,
                metadata={**base, "chunk_index": idx},
            ))
            start += self._chunk_size - self._overlap
            idx += 1
        return chunks