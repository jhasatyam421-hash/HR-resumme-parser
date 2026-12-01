"""Split policy pages into overlapping text chunks with citation metadata."""

from dataclasses import dataclass

from .config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS
from .pdf_loader import PDFPage


@dataclass
class TextChunk:
    """Keep a chunk's text connected to its source document and PDF page."""

    text: str
    source_document: str
    page_number: int


def chunk_pages(
    pages: list[PDFPage],
    source_document: str,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[TextChunk]:
    """Split each non-empty page into word windows while preserving citation metadata."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")
    if not source_document.strip():
        raise ValueError("Source document cannot be empty.")

    chunks: list[TextChunk] = []
    for page in pages:
        words = page.text.split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            # Move the next window backward to retain context between adjacent chunks.
            chunk_text = " ".join(words[start:end])
            chunks.append(
                TextChunk(
                    text=chunk_text,
                    source_document=source_document,
                    page_number=page.page_number,
                )
            )
            if end == len(words):
                break
            start = end - overlap

    return chunks
