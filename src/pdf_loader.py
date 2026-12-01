"""Load text from PDF files one page at a time."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pdfplumber


@dataclass
class PDFPage:
    """Store extracted text with its original, one-based page number."""

    page_number: int
    text: str


def extract_pages(pdf_source: str | Path | BinaryIO) -> list[PDFPage]:
    """Extract each page from a PDF path or binary stream for text and citations."""
    pages: list[PDFPage] = []

    with pdfplumber.open(pdf_source) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            # Scanned or blank pages may have no extractable text.
            text = page.extract_text() or ""
            pages.append(PDFPage(page_number=page_number, text=text))

    return pages
