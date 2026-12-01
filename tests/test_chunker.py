"""Tests for policy text chunking and source metadata."""

import pytest

from src.chunker import chunk_pages
from src.pdf_loader import PDFPage


def test_chunk_pages_overlaps_chunks_and_preserves_page_metadata() -> None:
    """Keep configured overlap, source name, and page number on every chunk."""
    pages = [
        PDFPage(page_number=1, text="one two three four five"),
        PDFPage(page_number=2, text="alpha beta"),
    ]

    chunks = chunk_pages(
        pages,
        source_document="employee-policy.pdf",
        chunk_size=3,
        overlap=1,
    )

    assert [chunk.text for chunk in chunks] == [
        "one two three",
        "three four five",
        "alpha beta",
    ]
    assert [chunk.page_number for chunk in chunks] == [1, 1, 2]
    assert all(chunk.source_document == "employee-policy.pdf" for chunk in chunks)


def test_chunk_pages_skips_empty_pages() -> None:
    """Return no chunks for an empty PDF or pages without extractable text."""
    assert chunk_pages([], source_document="empty.pdf") == []
    assert chunk_pages(
        [PDFPage(page_number=1, text=" \n\t ")],
        source_document="scanned.pdf",
    ) == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (3, -1), (3, 3)],
)
def test_chunk_pages_rejects_invalid_chunk_settings(
    chunk_size: int,
    overlap: int,
) -> None:
    """Reject chunk settings that could cause invalid windows or infinite loops."""
    with pytest.raises(ValueError):
        chunk_pages(
            [PDFPage(page_number=1, text="some policy text")],
            source_document="policy.pdf",
            chunk_size=chunk_size,
            overlap=overlap,
        )
