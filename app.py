"""Streamlit interface for resume matching and the upcoming policy Q&A workflow."""

from io import BytesIO

import streamlit as st
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.pdfparser import PDFSyntaxError
import requests
from streamlit.runtime.uploaded_file_manager import UploadedFile

from src.chunker import TextChunk, chunk_pages
from src.config import OLLAMA_MODEL, VECTOR_STORE_DIR
from src.matcher import CandidateScore, rank_candidates
from src.pdf_loader import extract_pages
from src.rag_pipeline import answer_question
from src.resume_parser import ResumeInfo, parse_resume_text
from src.vector_store import (
    build_vector_store,
    load_vector_store,
    save_vector_store,
)


def _extract_resume_text(pdf_stream: BytesIO) -> str:
    """Read an uploaded PDF from memory without writing personal data to disk."""
    pages = extract_pages(pdf_stream)
    return "\n".join(page.text for page in pages)


def _render_resume_matcher() -> None:
    """Collect resumes and a job description, then show ranked candidate explanations."""
    st.header("Resume Matcher")
    st.write("Upload resume PDFs and paste the job description to rank candidates.")

    with st.form("resume_matcher_form"):
        uploaded_files = st.file_uploader(
            "Resume PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )
        job_description = st.text_area(
            "Job description",
            height=220,
            placeholder="Paste the role responsibilities and required qualifications...",
        )
        submitted = st.form_submit_button("Rank candidates")

    if not submitted:
        return
    if not uploaded_files:
        st.error("Upload at least one resume PDF.")
        return
    if not job_description.strip():
        st.error("Enter a job description before ranking candidates.")
        return

    resume_texts: dict[str, str] = {}
    candidate_names: dict[str, str] = {}
    parsed_resumes: dict[str, ResumeInfo] = {}

    for file_number, uploaded_file in enumerate(uploaded_files, start=1):
        candidate_id = f"{file_number}:{uploaded_file.name}"
        try:
            resume_text = _extract_resume_text(BytesIO(uploaded_file.getvalue()))
        except (PDFPasswordIncorrect, PDFSyntaxError, OSError, ValueError) as error:
            st.error(f"Could not read '{uploaded_file.name}': {error}")
            continue

        try:
            parsed_resume = parse_resume_text(resume_text)
        except RuntimeError as error:
            st.error(str(error))
            return

        resume_texts[candidate_id] = resume_text
        candidate_names[candidate_id] = uploaded_file.name
        parsed_resumes[candidate_id] = parsed_resume

    if not resume_texts:
        st.warning("No readable resume PDFs were provided.")
        return

    try:
        ranked_candidates = rank_candidates(job_description, resume_texts)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not rank candidates: {error}")
        return

    if all(not text.strip() for text in resume_texts.values()):
        st.warning("No extractable PDF text was found. Scanned PDFs need OCR.")

    _display_ranked_candidates(ranked_candidates, candidate_names, parsed_resumes)


def _display_ranked_candidates(
    ranked_candidates: list[CandidateScore],
    candidate_names: dict[str, str],
    parsed_resumes: dict[str, ResumeInfo],
) -> None:
    """Show each candidate's similarity score, parsed fields, and skill explanation."""
    st.subheader("Ranked candidates")
    for rank, candidate in enumerate(ranked_candidates, start=1):
        resume = parsed_resumes[candidate.candidate_id]
        with st.container(border=True):
            st.markdown(f"### {rank}. {resume.name or candidate_names[candidate.candidate_id]}")
            st.caption(
                f"File: {candidate_names[candidate.candidate_id]} | "
                f"Cosine similarity: {candidate.score:.3f}"
            )
            st.write(f"Email: {resume.email or 'Not found'}")
            st.write(f"Phone: {resume.phone or 'Not found'}")
            matched_column, missing_column = st.columns(2)
            with matched_column:
                st.markdown("**Matched skills**")
                st.write(", ".join(candidate.matched_skills) or "None found")
            with missing_column:
                st.markdown("**Missing skills**")
                st.write(", ".join(candidate.missing_skills) or "None")
            with st.expander("Education and experience"):
                st.write("**Education**")
                st.write("\n".join(resume.education) or "Not found")
                st.write("**Experience**")
                st.write("\n".join(resume.experience) or "Not found")


def _render_policy_qa() -> None:
    """Ingest HR policy PDFs and answer questions with retrieved policy evidence."""
    st.header("Policy Q&A")
    st.write("Upload policy PDFs to build or replace the local search index.")

    with st.form("policy_ingestion_form"):
        policy_files = st.file_uploader(
            "HR policy PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )
        ingest_submitted = st.form_submit_button("Index policy documents")

    if ingest_submitted:
        if not policy_files:
            st.error("Upload at least one policy PDF.")
        else:
            _index_policy_files(policy_files)

    st.divider()
    st.write(f"Answer generation uses the local Ollama model `{OLLAMA_MODEL}`.")
    with st.form("policy_question_form"):
        question = st.text_input("Ask a question about HR policy")
        question_submitted = st.form_submit_button("Ask")

    if question_submitted:
        if not question.strip():
            st.error("Enter a question.")
        else:
            _answer_policy_question(question)


def _index_policy_files(policy_files: list[UploadedFile]) -> None:
    """Extract, chunk, and persist uploaded policies without saving the original PDFs."""
    chunks: list[TextChunk] = []
    for uploaded_file in policy_files:
        try:
            pages = extract_pages(BytesIO(uploaded_file.getvalue()))
        except (PDFPasswordIncorrect, PDFSyntaxError, OSError, ValueError) as error:
            st.error(f"Could not read '{uploaded_file.name}': {error}")
            continue

        document_chunks = chunk_pages(pages, source_document=uploaded_file.name)
        if not document_chunks:
            st.warning(f"No extractable text found in '{uploaded_file.name}'.")
        chunks.extend(document_chunks)

    if not chunks:
        st.error("No policy text could be indexed. Scanned PDFs need OCR.")
        return

    try:
        with st.spinner("Embedding policy chunks and saving the FAISS index..."):
            store = build_vector_store(chunks)
            save_vector_store(store, VECTOR_STORE_DIR)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not create the policy index: {error}")
        return

    st.success(f"Indexed {len(chunks)} chunks from the uploaded policy PDFs.")


def _answer_policy_question(question: str) -> None:
    """Load the saved index, generate a policy answer, and display its citations."""
    try:
        store = load_vector_store(VECTOR_STORE_DIR)
    except FileNotFoundError:
        st.error("Index policy documents before asking a question.")
        return
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not load the policy index: {error}")
        return

    try:
        with st.spinner("Searching policies and asking Ollama..."):
            result = answer_question(question, store)
    except requests.RequestException as error:
        st.error(
            f"Could not reach Ollama: {error}. Confirm Ollama is running and "
            f"the `{OLLAMA_MODEL}` model is installed."
        )
        return
    except (RuntimeError, ValueError) as error:
        st.error(f"Could not answer the question: {error}")
        return

    st.markdown(result.answer)
    if result.sources:
        st.subheader("Sources")
        for source in result.sources:
            st.write(
                f"{source.source_document}, page {source.page_number} "
                f"(similarity: {source.score:.3f})"
            )


def main() -> None:
    """Build the two-tab app and show the currently available project workflow."""
    st.set_page_config(page_title="HR Policy RAG & Resume Parser", layout="wide")
    st.title("HR Policy RAG & Resume Parser")
    resume_tab, policy_tab = st.tabs(["Resume Matcher", "Policy Q&A"])

    with resume_tab:
        _render_resume_matcher()
    with policy_tab:
        _render_policy_qa()


if __name__ == "__main__":
    main()
