"""Tests for extracting text from PDF pages."""

from io import BytesIO
from unittest.mock import MagicMock

import pytest

from src import pdf_loader


def test_extract_pages_keeps_page_numbers_and_empty_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep page order and represent blank or scanned pages with empty text."""
    first_page = MagicMock()
    first_page.extract_text.return_value = "Policy details"
    blank_page = MagicMock()
    blank_page.extract_text.return_value = None

    pdf = MagicMock()
    pdf.__enter__.return_value.pages = [first_page, blank_page]
    monkeypatch.setattr(pdf_loader.pdfplumber, "open", lambda _: pdf)

    pages = pdf_loader.extract_pages("example.pdf")

    assert [(page.page_number, page.text) for page in pages] == [
        (1, "Policy details"),
        (2, ""),
    ]


def test_extract_pages_returns_empty_list_for_pdf_without_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return no page records when the input PDF contains no pages."""
    pdf = MagicMock()
    pdf.__enter__.return_value.pages = []
    monkeypatch.setattr(pdf_loader.pdfplumber, "open", lambda _: pdf)

    assert pdf_loader.extract_pages("empty.pdf") == []


def test_extract_pages_accepts_binary_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Support in-memory uploads so the UI does not need to save resumes to disk."""
    pdf_stream = BytesIO(b"pdf content")
    pdf = MagicMock()
    pdf.__enter__.return_value.pages = []
    open_pdf = MagicMock(return_value=pdf)
    monkeypatch.setattr(pdf_loader.pdfplumber, "open", open_pdf)

    assert pdf_loader.extract_pages(pdf_stream) == []
    open_pdf.assert_called_once_with(pdf_stream)
