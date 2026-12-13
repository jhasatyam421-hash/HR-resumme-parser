"""Tests for the Qt desktop shell and background task lifecycle."""

import os
import threading
from io import BytesIO
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QListWidgetItem, QToolButton
import pytest

import app
from app import MainWindow
from src.matcher import CandidateScore
from src.pdf_loader import PDFPage
from src.rag_pipeline import RAGResponse, RAGSource
from src.resume_parser import ResumeInfo


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    """Create one Qt application for headless widget tests."""
    return QApplication.instance() or QApplication([])


def test_main_window_has_two_tabs_and_workflow_actions_are_enabled(
    qapp: QApplication,
) -> None:
    """Show both workflows with their connected actions enabled."""
    window = MainWindow()

    assert [window.tabs.tabText(index) for index in range(window.tabs.count())] == [
        "Resume Matcher",
        "Policy Q&A",
    ]
    assert window.rank_button.isEnabled()
    assert window.index_button.isEnabled()
    assert window.ask_button.isEnabled()
    window.close()


def test_resume_matcher_reads_in_memory_and_renders_candidate_details(
    monkeypatch: pytest.MonkeyPatch,
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """Read selected PDF bytes in memory and render candidate fields and details."""
    pdf_path = tmp_path / "resume.pdf"
    pdf_path.write_bytes(b"resume bytes")
    item = QListWidgetItem("resume.pdf")
    item.setData(Qt.ItemDataRole.UserRole, str(pdf_path))
    window = MainWindow()
    window.resume_files.addItem(item)
    window.job_description.setPlainText("Python developer")
    resume = ResumeInfo(
        name="Jane Doe",
        email="jane@example.com",
        phone="555-123-4567",
        skills=["Python"],
        education=["BSc Computer Science"],
        experience=["Software Engineer"],
    )
    candidate = CandidateScore(
        candidate_id="1:resume.pdf",
        score=0.875,
        matched_skills=["Python"],
        missing_skills=["SQL"],
    )

    def fake_extract_pages(pdf_source: BytesIO) -> list[PDFPage]:
        """Verify the task passes PDF bytes through an in-memory stream."""
        assert pdf_source.read() == b"resume bytes"
        return [PDFPage(page_number=1, text="resume text")]

    monkeypatch.setattr(app, "extract_pages", fake_extract_pages)
    monkeypatch.setattr(app, "parse_resume_text", lambda text: resume)
    monkeypatch.setattr(app, "rank_candidates", lambda description, texts: [candidate])
    monkeypatch.setattr(
        window,
        "run_background_task",
        lambda task, on_success, status: on_success(task()),
    )

    window._rank_resumes()

    card = window.resume_results_layout.itemAt(0).widget()
    assert card is not None
    assert card.title() == "1. Jane Doe"
    rendered_text = [label.text() for label in card.findChildren(QLabel)]
    assert "Email: jane@example.com" in rendered_text
    assert "Phone: 555-123-4567" in rendered_text
    assert "Matched skills: Python" in rendered_text
    assert "Missing skills: SQL" in rendered_text
    assert "Cosine similarity: 0.875" in rendered_text[0]

    details_button = card.findChild(QToolButton)
    education_label = next(label for label in card.findChildren(QLabel) if label.text() == "Education")
    details_panel = education_label.parentWidget()
    assert details_panel.isHidden()
    details_button.click()
    assert not details_panel.isHidden()
    assert details_button.arrowType() == Qt.ArrowType.DownArrow
    window.close()


def test_policy_indexing_and_answers_use_existing_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """Index policy bytes through the core pipeline and render the cited response."""
    pdf_path = tmp_path / "leave-policy.pdf"
    pdf_path.write_bytes(b"policy bytes")
    item = QListWidgetItem("leave-policy.pdf")
    item.setData(Qt.ItemDataRole.UserRole, str(pdf_path))
    window = MainWindow()
    window.policy_files.addItem(item)
    window.question_input.setText("How much leave do employees receive?")
    saved_indexes: list[tuple[object, Path]] = []
    answer = RAGResponse(
        answer="Employees receive 15 days of annual leave.",
        sources=[
            RAGSource(
                source_document="leave-policy.pdf",
                page_number=2,
                score=0.82,
            )
        ],
    )

    def fake_extract_pages(pdf_source: BytesIO) -> list[PDFPage]:
        """Verify policy PDF content is passed through memory."""
        assert pdf_source.read() == b"policy bytes"
        return [
            PDFPage(
                page_number=2,
                text="Employees receive 15 days of annual leave.",
            )
        ]

    monkeypatch.setattr(app, "extract_pages", fake_extract_pages)
    monkeypatch.setattr(app, "build_vector_store", lambda chunks: "built-index")
    monkeypatch.setattr(
        app,
        "save_vector_store",
        lambda store, directory: saved_indexes.append((store, directory)),
    )
    monkeypatch.setattr(app, "load_vector_store", lambda directory: "loaded-index")
    monkeypatch.setattr(
        app,
        "answer_question",
        lambda question, store: answer,
    )
    monkeypatch.setattr(
        window,
        "run_background_task",
        lambda task, on_success, status: on_success(task()),
    )
    monkeypatch.setattr(app.QMessageBox, "information", lambda *args: None)

    window._index_policy_documents()

    assert saved_indexes == [("built-index", app.VECTOR_STORE_DIR)]
    window._answer_policy_question()

    assert "Employees receive 15 days" in window.policy_answer.toPlainText()
    assert window.policy_sources.count() == 1
    assert window.policy_sources.item(0).text() == (
        "leave-policy.pdf, page 2 (similarity: 0.820)"
    )
    window.close()


def test_background_task_runs_off_ui_thread_and_restores_controls(
    qapp: QApplication,
) -> None:
    """Run work on another thread and restore the prior button state afterward."""
    window = MainWindow()
    result: list[object] = []
    task_thread_ids: list[int] = []
    event_loop = QEventLoop()
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(event_loop.quit)

    def task() -> str:
        """Record the worker thread and return a small test result."""
        task_thread_ids.append(threading.get_ident())
        threading.Event().wait(0.05)
        return "complete"

    window.run_background_task(task, result.append, "Working...")
    thread = window._thread
    assert thread is not None
    assert not window.rank_button.isEnabled()
    assert not window.index_button.isEnabled()
    assert not window.ask_button.isEnabled()
    thread.finished.connect(event_loop.quit)
    timeout.start(5000)
    event_loop.exec()

    assert result == ["complete"]
    assert task_thread_ids[0] != threading.get_ident()
    assert window.rank_button.isEnabled()
    assert window.index_button.isEnabled()
    assert window.ask_button.isEnabled()
    assert not window.progress_bar.isVisible()
    assert window.status_label.text() == "Ready."
    window.close()
