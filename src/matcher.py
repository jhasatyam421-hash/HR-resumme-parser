"""Rank resume text against a job description using cosine similarity."""

from dataclasses import dataclass

import numpy as np

from .embedder import embed_texts
from .resume_parser import extract_skills


@dataclass
class CandidateScore:
    """Pair a similarity score with the skills that explain the candidate's fit."""

    candidate_id: str
    score: float
    matched_skills: list[str]
    missing_skills: list[str]


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Measure vector direction similarity, returning zero for zero-length vectors."""
    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("Cosine similarity requires one-dimensional vectors.")
    if vector_a.shape != vector_b.shape:
        raise ValueError("Cosine similarity requires vectors of equal length.")

    norm_a = float(np.linalg.norm(vector_a))
    norm_b = float(np.linalg.norm(vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    # The normalized dot product is cosine similarity, ranging from -1 to 1.
    return float(np.dot(vector_a, vector_b) / (norm_a * norm_b))


def rank_candidates(
    job_description: str,
    resumes: dict[str, str],
) -> list[CandidateScore]:
    """Rank resumes by semantic similarity, assigning empty resumes a score of zero."""
    if not job_description.strip():
        raise ValueError("Job description cannot be empty.")
    if not resumes:
        return []

    candidate_ids = list(resumes)
    usable_ids = [candidate_id for candidate_id in candidate_ids if resumes[candidate_id].strip()]
    scores = {candidate_id: 0.0 for candidate_id in candidate_ids}
    job_skills = extract_skills(job_description)
    candidate_skills = {
        candidate_id: extract_skills(resumes[candidate_id])
        for candidate_id in candidate_ids
    }

    if usable_ids:
        job_vector = embed_texts([job_description])[0]
        resume_vectors = embed_texts([resumes[candidate_id] for candidate_id in usable_ids])
        for candidate_id, resume_vector in zip(usable_ids, resume_vectors):
            scores[candidate_id] = cosine_similarity(job_vector, resume_vector)

    ranked = [
        CandidateScore(
            candidate_id=candidate_id,
            score=scores[candidate_id],
            matched_skills=[
                skill for skill in job_skills if skill in candidate_skills[candidate_id]
            ],
            missing_skills=[
                skill for skill in job_skills if skill not in candidate_skills[candidate_id]
            ],
        )
        for candidate_id in candidate_ids
    ]
    return sorted(ranked, key=lambda candidate: candidate.score, reverse=True)
