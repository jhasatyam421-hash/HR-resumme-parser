"""Build and search a FAISS index while keeping chunk citation metadata."""

from dataclasses import dataclass
import json
from pathlib import Path

import faiss
import numpy as np

from .chunker import TextChunk
from .config import VECTOR_STORE_DIR
from .embedder import embed_texts


@dataclass
class VectorStore:
    """Keep the FAISS index aligned with the chunks stored in it."""

    index: faiss.Index
    chunks: list[TextChunk]


@dataclass
class ScoredChunk:
    """Pair a retrieved policy chunk with its similarity score."""

    chunk: TextChunk
    score: float


def build_vector_store(chunks: list[TextChunk]) -> VectorStore:
    """Embed policy chunks and add their normalized vectors to a FAISS index."""
    if not chunks:
        raise ValueError("Cannot build a vector store without policy chunks.")

    embeddings = np.ascontiguousarray(
        embed_texts([chunk.text for chunk in chunks]),
        dtype=np.float32,
    )
    if embeddings.ndim != 2 or embeddings.shape[1] == 0:
        raise ValueError("Chunk embeddings must be a non-empty matrix.")
    if embeddings.shape[0] != len(chunks):
        raise ValueError("The number of embeddings must match the number of chunks.")

    # Inner product on normalized embeddings ranks by cosine similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return VectorStore(index=index, chunks=chunks)


def save_vector_store(
    store: VectorStore,
    store_dir: str | Path = VECTOR_STORE_DIR,
) -> None:
    """Save the FAISS index and its source/page metadata in the same folder."""
    if store.index.ntotal != len(store.chunks):
        raise ValueError("FAISS index size must match the number of stored chunks.")

    directory = Path(store_dir)
    directory.mkdir(parents=True, exist_ok=True)
    faiss.write_index(store.index, str(directory / "index.faiss"))

    chunk_metadata = [
        {
            "text": chunk.text,
            "source_document": chunk.source_document,
            "page_number": chunk.page_number,
        }
        for chunk in store.chunks
    ]
    with (directory / "chunks.json").open("w", encoding="utf-8") as metadata_file:
        json.dump(chunk_metadata, metadata_file, ensure_ascii=False, indent=2)


def load_vector_store(
    store_dir: str | Path = VECTOR_STORE_DIR,
) -> VectorStore:
    """Load a saved FAISS index and verify its chunk metadata stays aligned."""
    directory = Path(store_dir)
    index_path = directory / "index.faiss"
    metadata_path = directory / "chunks.json"
    if not index_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Vector store files were not found in '{directory}'. "
            "Build and save the vector store first."
        )

    index = faiss.read_index(str(index_path))
    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        raw_metadata = json.load(metadata_file)
    if not isinstance(raw_metadata, list):
        raise ValueError("Chunk metadata must be a JSON list.")

    chunks = [
        TextChunk(
            text=item["text"],
            source_document=item["source_document"],
            page_number=item["page_number"],
        )
        for item in raw_metadata
    ]
    if index.ntotal != len(chunks):
        raise ValueError("FAISS index size does not match the saved chunk metadata.")

    return VectorStore(index=index, chunks=chunks)


def search_vector_store(
    store: VectorStore,
    query: str,
    top_k: int,
) -> list[ScoredChunk]:
    """Retrieve the most similar chunks and retain their original citations."""
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if store.index.ntotal == 0:
        return []

    query_embedding = np.ascontiguousarray(embed_texts([query]), dtype=np.float32)
    result_scores, result_indices = store.index.search(
        query_embedding,
        min(top_k, store.index.ntotal),
    )

    results: list[ScoredChunk] = []
    for score, index in zip(result_scores[0], result_indices[0]):
        if index >= 0:
            results.append(ScoredChunk(chunk=store.chunks[index], score=float(score)))
    return results
