"""PySide6 desktop interface for HR resume matching and policy Q&A."""

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
import logging
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QToolButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.pdfparser import PDFSyntaxError
import requests

from src.config import (
    LLM_BACKEND,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    VECTOR_STORE_DIR,
)
from src.matcher import CandidateScore, rank_candidates
from src.pdf_loader import extract_pages
from src.chunker import TextChunk, chunk_pages
from src.rag_pipeline import RAGResponse, answer_question
from src.resume_parser import ResumeInfo, parse_resume_text
from src.startup import check_first_run_dependencies, configure_logging
from src.vector_store import (
    build_vector_store,
    load_vector_store,
    save_vector_store,
)

logger = logging.getLogger("hr_assistant")


@dataclass
class ResumeMatchOutcome:
    """Keep ranked candidates, parsed resumes, and recoverable PDF errors together."""

    ranked_candidates: list[CandidateScore]
    candidate_names: dict[str, str]
    parsed_resumes: dict[str, ResumeInfo]
    file_errors: list[str]
    warning: str | None


@dataclass
class PolicyIndexOutcome:
    """Report indexing totals and recoverable PDF or extraction issues."""

    indexed_chunks: int
    file_errors: list[str]
    warnings: list[str]


class BackgroundWorker(QObject):
    """Run one long task outside the GUI thread and emit its outcome."""

    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, task: Callable[[], object]) -> None:
        """Store the callable that the worker will execute."""
        super().__init__()
        self._task = task

    @Slot()
    def run(self) -> None:
        """Execute the task and emit either its result or a readable error."""
        try:
            self.completed.emit(self._task())
        except Exception as error:
            message = str(error).strip() or error.__class__.__name__
            logger.exception("Background task failed.")
            self.failed.emit(message)
        finally:
            self.finished.emit()


class MainWindow(QMainWindow):
    """Provide the two-tab desktop shell and shared background-task handling."""

    def __init__(self) -> None:
        """Create the resume and policy workflows and their shared status controls."""
        super().__init__()
        self.setWindowTitle("HR Policy RAG & Resume Parser")
        self.setMinimumSize(820, 680)
        self._thread: QThread | None = None
        self._worker: BackgroundWorker | None = None
        self._enabled_before_task: dict[QPushButton, bool] = {}
        self._task_buttons: list[QPushButton] = []

        central_widget = QWidget()
        main_layout = QVBoxLayout(central_widget)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_resume_tab(), "Resume Matcher")
        self.tabs.addTab(self._build_policy_tab(), "Policy Q&A")
        main_layout.addWidget(self.tabs)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready.")
        main_layout.addWidget(self.status_label)
        self.setCentralWidget(central_widget)

    def _build_resume_tab(self) -> QWidget:
        """Create the resume selection, job-description, and results controls."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(QLabel("Choose resume PDFs and enter the job description."))

        self.choose_resumes_button = QPushButton("Choose resume PDFs")
        self.choose_resumes_button.clicked.connect(
            lambda: self._choose_pdfs(self.resume_files, "Choose resume PDFs")
        )
        layout.addWidget(self.choose_resumes_button)

        self.resume_files = QListWidget()
        self.resume_files.setMinimumHeight(90)
        layout.addWidget(self.resume_files)

        layout.addWidget(QLabel("Job description"))
        self.job_description = QPlainTextEdit()
        self.job_description.setPlaceholderText(
            "Paste the role responsibilities and required qualifications..."
        )
        self.job_description.setMinimumHeight(120)
        layout.addWidget(self.job_description)

        self.rank_button = QPushButton("Rank candidates")
        self.rank_button.setEnabled(True)
        self.rank_button.clicked.connect(self._rank_resumes)
        layout.addWidget(self.rank_button)
        self._task_buttons.append(self.rank_button)

        self.resume_results_content = QWidget()
        self.resume_results_layout = QVBoxLayout(self.resume_results_content)
        self.resume_results_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.resume_results_empty = QLabel("Ranked candidate results will appear here.")
        self.resume_results_layout.addWidget(self.resume_results_empty)
        results_scroll_area = QScrollArea()
        results_scroll_area.setWidgetResizable(True)
        results_scroll_area.setWidget(self.resume_results_content)
        layout.addWidget(results_scroll_area)
        return tab

    def _build_policy_tab(self) -> QWidget:
        """Create the policy selection, indexing, question, and answer controls."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(QLabel("Choose HR policy PDFs to build or replace the local index."))

        self.choose_policies_button = QPushButton("Choose policy PDFs")
        self.choose_policies_button.clicked.connect(
            lambda: self._choose_pdfs(self.policy_files, "Choose HR policy PDFs")
        )
        layout.addWidget(self.choose_policies_button)

        self.policy_files = QListWidget()
        self.policy_files.setMinimumHeight(90)
        layout.addWidget(self.policy_files)

        self.index_button = QPushButton("Index policy documents")
        self.index_button.setEnabled(True)
        self.index_button.clicked.connect(self._index_policy_documents)
        layout.addWidget(self.index_button)
        self._task_buttons.append(self.index_button)

        layout.addWidget(QLabel("Ask a question about HR policy"))
        self.question_input = QLineEdit()
        self.question_input.setPlaceholderText("Type your question...")
        layout.addWidget(self.question_input)

        self.ask_button = QPushButton("Ask")
        self.ask_button.setEnabled(True)
        self.ask_button.clicked.connect(self._answer_policy_question)
        layout.addWidget(self.ask_button)
        self._task_buttons.append(self.ask_button)

        layout.addWidget(QLabel("Answer"))
        self.policy_answer = QTextBrowser()
        self.policy_answer.setPlaceholderText("The answer and its sources will appear here.")
        layout.addWidget(self.policy_answer)
        layout.addWidget(QLabel("Sources"))
        self.policy_sources = QListWidget()
        self.policy_sources.setMaximumHeight(120)
        layout.addWidget(self.policy_sources)
        return tab

    def _selected_paths(self, file_list: QListWidget) -> list[Path]:
        """Return the PDF paths stored in a file-selection list."""
        selected_paths: list[Path] = []
        for index in range(file_list.count()):
            stored_path = file_list.item(index).data(Qt.ItemDataRole.UserRole)
            if isinstance(stored_path, str):
                selected_paths.append(Path(stored_path))
        return selected_paths

    def _rank_resumes(self) -> None:
        """Validate resume inputs and run parsing and ranking in the worker thread."""
        resume_paths = self._selected_paths(self.resume_files)
        if not resume_paths:
            QMessageBox.warning(self, "Resume Matcher", "Choose at least one resume PDF.")
            return

        job_description = self.job_description.toPlainText().strip()
        if not job_description:
            QMessageBox.warning(
                self,
                "Resume Matcher",
                "Enter a job description before ranking candidates.",
            )
            return

        self.run_background_task(
            lambda: self._rank_resumes_task(resume_paths, job_description),
            self._display_resume_results,
            "Extracting resumes and ranking candidates...",
        )

    def _rank_resumes_task(
        self,
        resume_paths: list[Path],
        job_description: str,
    ) -> ResumeMatchOutcome:
        """Read selected PDFs into memory, parse resumes, and rank readable candidates."""
        resume_texts: dict[str, str] = {}
        candidate_names: dict[str, str] = {}
        parsed_resumes: dict[str, ResumeInfo] = {}
        file_errors: list[str] = []

        for file_number, resume_path in enumerate(resume_paths, start=1):
            candidate_id = f"{file_number}:{resume_path.name}"
            try:
                pdf_bytes = resume_path.read_bytes()
                pages = extract_pages(BytesIO(pdf_bytes))
            except (PDFPasswordIncorrect, PDFSyntaxError, OSError, ValueError) as error:
                file_errors.append(f"Could not read '{resume_path.name}': {error}")
                continue

            resume_text = "\n".join(page.text for page in pages)
            parsed_resume = parse_resume_text(resume_text)
            resume_texts[candidate_id] = resume_text
            candidate_names[candidate_id] = resume_path.name
            parsed_resumes[candidate_id] = parsed_resume

        if not resume_texts:
            return ResumeMatchOutcome(
                ranked_candidates=[],
                candidate_names=candidate_names,
                parsed_resumes=parsed_resumes,
                file_errors=file_errors,
                warning="No readable resume PDFs were provided.",
            )

        try:
            ranked_candidates = rank_candidates(job_description, resume_texts)
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"Could not rank candidates: {error}") from error

        warning = None
        if all(not text.strip() for text in resume_texts.values()):
            warning = "No extractable PDF text was found. Scanned PDFs need OCR."

        return ResumeMatchOutcome(
            ranked_candidates=ranked_candidates,
            candidate_names=candidate_names,
            parsed_resumes=parsed_resumes,
            file_errors=file_errors,
            warning=warning,
        )

    def _display_resume_results(self, outcome: object) -> None:
        """Render candidate cards and report unreadable files or empty extraction."""
        if not isinstance(outcome, ResumeMatchOutcome):
            QMessageBox.critical(
                self,
                "Resume Matcher",
                "The resume matching task returned an unexpected result.",
            )
            return

        while self.resume_results_layout.count():
            item = self.resume_results_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for rank, candidate in enumerate(outcome.ranked_candidates, start=1):
            resume = outcome.parsed_resumes[candidate.candidate_id]
            file_name = outcome.candidate_names[candidate.candidate_id]
            self.resume_results_layout.addWidget(
                self._build_candidate_card(rank, candidate, file_name, resume)
            )

        if not outcome.ranked_candidates:
            self.resume_results_layout.addWidget(
                QLabel("No ranked candidates are available.")
            )

        messages = list(outcome.file_errors)
        if outcome.warning:
            messages.append(outcome.warning)
        if messages:
            QMessageBox.warning(self, "Resume Matcher", "\n".join(messages))

    def _build_candidate_card(
        self,
        rank: int,
        candidate: CandidateScore,
        file_name: str,
        resume: ResumeInfo,
    ) -> QGroupBox:
        """Build a ranked candidate card with expandable education and experience."""
        card = QGroupBox(f"{rank}. {resume.name or file_name}")
        layout = QVBoxLayout(card)
        layout.addWidget(
            QLabel(f"File: {file_name} | Cosine similarity: {candidate.score:.3f}")
        )
        layout.addWidget(QLabel(f"Email: {resume.email or 'Not found'}"))
        layout.addWidget(QLabel(f"Phone: {resume.phone or 'Not found'}"))
        layout.addWidget(
            QLabel(f"Matched skills: {', '.join(candidate.matched_skills) or 'None found'}")
        )
        layout.addWidget(
            QLabel(f"Missing skills: {', '.join(candidate.missing_skills) or 'None'}")
        )

        details_button = QToolButton()
        details_button.setText("Education and experience")
        details_button.setCheckable(True)
        details_button.setArrowType(Qt.ArrowType.RightArrow)
        layout.addWidget(details_button)

        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.addWidget(QLabel("Education"))
        details_layout.addWidget(QLabel("\n".join(resume.education) or "Not found"))
        details_layout.addWidget(QLabel("Experience"))
        details_layout.addWidget(QLabel("\n".join(resume.experience) or "Not found"))
        details.setVisible(False)
        layout.addWidget(details)
        details_button.toggled.connect(
            lambda expanded, panel=details, button=details_button: (
                self._toggle_candidate_details(expanded, panel, button)
            )
        )
        return card

    def _toggle_candidate_details(
        self,
        expanded: bool,
        details: QWidget,
        button: QToolButton,
    ) -> None:
        """Show or hide candidate details and update the disclosure arrow."""
        details.setVisible(expanded)
        arrow = Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        button.setArrowType(arrow)

    def _index_policy_documents(self) -> None:
        """Validate selected policy PDFs and start indexing in the worker thread."""
        policy_paths = self._selected_paths(self.policy_files)
        if not policy_paths:
            QMessageBox.warning(self, "Policy Q&A", "Choose at least one policy PDF.")
            return

        self.run_background_task(
            lambda: self._index_policy_task(policy_paths),
            self._display_index_result,
            "Extracting and indexing policy documents...",
        )

    def _index_policy_task(self, policy_paths: list[Path]) -> PolicyIndexOutcome:
        """Extract policy PDFs in memory, chunk pages, and replace the saved index."""
        chunks: list[TextChunk] = []
        file_errors: list[str] = []
        warnings: list[str] = []

        for policy_path in policy_paths:
            try:
                pdf_bytes = policy_path.read_bytes()
                pages = extract_pages(BytesIO(pdf_bytes))
            except (PDFPasswordIncorrect, PDFSyntaxError, OSError, ValueError) as error:
                file_errors.append(f"Could not read '{policy_path.name}': {error}")
                continue

            document_chunks = chunk_pages(pages, source_document=policy_path.name)
            if not document_chunks:
                warnings.append(f"No extractable text found in '{policy_path.name}'.")
            chunks.extend(document_chunks)

        if not chunks:
            warnings.append("No policy text could be indexed. Scanned PDFs need OCR.")
            return PolicyIndexOutcome(
                indexed_chunks=0,
                file_errors=file_errors,
                warnings=warnings,
            )

        try:
            store = build_vector_store(chunks)
            save_vector_store(store, VECTOR_STORE_DIR)
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"Could not create the policy index: {error}") from error

        return PolicyIndexOutcome(
            indexed_chunks=len(chunks),
            file_errors=file_errors,
            warnings=warnings,
        )

    def _display_index_result(self, outcome: object) -> None:
        """Report indexing totals and any files that could not be included."""
        if not isinstance(outcome, PolicyIndexOutcome):
            QMessageBox.critical(
                self,
                "Policy Q&A",
                "The policy indexing task returned an unexpected result.",
            )
            return

        messages = list(outcome.file_errors)
        messages.extend(outcome.warnings)
        if outcome.indexed_chunks:
            message = f"Indexed {outcome.indexed_chunks} policy chunks."
            if messages:
                message = f"{message}\n\n" + "\n".join(messages)
                QMessageBox.warning(self, "Policy Q&A", message)
            else:
                QMessageBox.information(self, "Policy Q&A", message)
        elif messages:
            QMessageBox.warning(self, "Policy Q&A", "\n".join(messages))

    def _answer_policy_question(self) -> None:
        """Validate a policy question and start retrieval and generation in the worker."""
        question = self.question_input.text().strip()
        if not question:
            QMessageBox.warning(self, "Policy Q&A", "Enter a question.")
            return

        self.policy_answer.clear()
        self.policy_sources.clear()
        self.run_background_task(
            lambda: self._answer_policy_task(question),
            self._display_policy_answer,
            "Searching policies and generating an answer...",
        )

    def _answer_policy_task(self, question: str) -> RAGResponse:
        """Load the saved index and return a cited answer for the question."""
        try:
            store = load_vector_store(VECTOR_STORE_DIR)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                "Index policy documents before asking a question."
            ) from error

        try:
            return answer_question(question, store)
        except requests.RequestException as error:
            if LLM_BACKEND == "ollama":
                raise RuntimeError(
                    f"Could not reach Ollama at '{OLLAMA_BASE_URL}'. Start Ollama "
                    f"and ensure model '{OLLAMA_MODEL}' is installed."
                ) from error
            raise RuntimeError(f"Could not contact the configured LLM backend: {error}") from error
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"Could not answer the question: {error}") from error

    def _display_policy_answer(self, result: object) -> None:
        """Display a policy answer and each cited document, page, and similarity."""
        if not isinstance(result, RAGResponse):
            QMessageBox.critical(
                self,
                "Policy Q&A",
                "The policy question task returned an unexpected result.",
            )
            return

        self.policy_answer.setMarkdown(result.answer)
        if result.sources:
            for source in result.sources:
                self.policy_sources.addItem(
                    f"{source.source_document}, page {source.page_number} "
                    f"(similarity: {source.score:.3f})"
                )
        else:
            self.policy_sources.addItem("No relevant sources found.")

    def _choose_pdfs(self, target: QListWidget, title: str) -> None:
        """Add selected PDF paths to a list without copying or saving their contents."""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            title,
            "",
            "PDF files (*.pdf)",
        )
        existing_paths = {
            target.item(index).data(Qt.ItemDataRole.UserRole)
            for index in range(target.count())
        }
        for file_path in file_paths:
            if file_path in existing_paths:
                continue
            item = QListWidgetItem(Path(file_path).name)
            item.setData(Qt.ItemDataRole.UserRole, file_path)
            target.addItem(item)
            existing_paths.add(file_path)

    def run_background_task(
        self,
        task: Callable[[], object],
        on_success: Callable[[object], None],
        status_message: str,
    ) -> None:
        """Run work on a QThread while showing progress and disabling action buttons."""
        if self._thread is not None and self._thread.isRunning():
            return

        self._enabled_before_task = {
            button: button.isEnabled() for button in self._task_buttons
        }
        for button in self._task_buttons:
            button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_label.setText(status_message)

        thread = QThread(self)
        worker = BackgroundWorker(task)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(on_success)
        worker.failed.connect(self._show_task_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_task_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._worker = worker
        thread.start()

    @Slot(str)
    def _show_task_error(self, message: str) -> None:
        """Show task failures in a dialog rather than exposing a traceback."""
        QMessageBox.critical(self, "Task failed", message)

    def start_first_run_check(self) -> None:
        """Check model and LLM availability asynchronously when the app opens."""
        self.run_background_task(
            check_first_run_dependencies,
            self._display_startup_check_result,
            "Checking local models and LLM backend...",
        )

    def _display_startup_check_result(self, result: object) -> None:
        """Show actionable startup issues and record the check outcome in the log."""
        if not isinstance(result, list) or not all(
            isinstance(issue, str) for issue in result
        ):
            logger.error("Startup dependency check returned an unexpected result.")
            QMessageBox.critical(
                self,
                "Startup check failed",
                "The local model availability check returned an unexpected result.",
            )
            return

        if result:
            logger.warning("Startup dependency issues: %s", "; ".join(result))
            QMessageBox.warning(
                self,
                "Local dependencies unavailable",
                "\n\n".join(result),
            )
        else:
            logger.info("Startup dependency checks passed.")

    @Slot()
    def _on_task_finished(self) -> None:
        """Restore action controls and clear worker references after the thread exits."""
        self.progress_bar.setVisible(False)
        self.status_label.setText("Ready.")
        for button, was_enabled in self._enabled_before_task.items():
            button.setEnabled(was_enabled)
        self._enabled_before_task.clear()
        self._worker = None
        self._thread = None

    def closeEvent(self, event: QCloseEvent) -> None:
        """Prevent closing the window while its background thread is still running."""
        if self._thread is not None and self._thread.isRunning():
            event.ignore()
            QMessageBox.information(
                self,
                "Work in progress",
                "Please wait for the current task to finish before closing.",
            )
            return
        event.accept()


def main() -> int:
    """Create the application window and run the Qt event loop."""
    application = QApplication.instance() or QApplication(sys.argv)
    try:
        configure_logging()
    except OSError as error:
        QMessageBox.critical(
            None,
            "Logging unavailable",
            f"Could not open the application log file: {error}",
        )
        return 1

    window = MainWindow()
    window.show()
    QTimer.singleShot(0, window.start_first_run_check)
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
