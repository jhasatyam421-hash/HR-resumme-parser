"""Extract useful contact and qualification fields from resume text."""

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Callable

import spacy
from spacy.language import Language
from spacy.tokens import Doc

from .config import SKILL_KEYWORDS, SPACY_MODEL


@dataclass
class ResumeInfo:
    """Hold parsed resume fields, using None or empty lists when absent."""

    name: str | None
    email: str | None
    phone: str | None
    skills: list[str]
    education: list[str]
    experience: list[str]


SECTION_NAMES = {
    "education": "education",
    "academic background": "education",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment history": "experience",
}


@lru_cache(maxsize=1)
def _load_nlp() -> Language:
    """Load spaCy's configured English model once for reliable name detection."""
    try:
        return spacy.load(SPACY_MODEL)
    except OSError as error:
        raise RuntimeError(
            f"spaCy model '{SPACY_MODEL}' is missing. Install it with: "
            f"python -m spacy download {SPACY_MODEL}"
        ) from error


def _find_section_lines(text: str) -> dict[str, list[str]]:
    """Return education and experience lines without including section headings."""
    sections: dict[str, list[str]] = {"education": [], "experience": []}
    active_section: str | None = None
    other_headings = {
        "contact",
        "summary",
        "profile",
        "skills",
        "technical skills",
        "projects",
        "certifications",
        "languages",
        "references",
    }

    for line in text.splitlines():
        heading = line.strip().rstrip(":").lower()
        if heading in SECTION_NAMES:
            active_section = SECTION_NAMES[heading]
            continue
        if heading in other_headings:
            active_section = None
            continue
        if active_section and line.strip():
            sections[active_section].append(line.strip())

    return sections


def extract_skills(text: str) -> list[str]:
    """Find configured skill terms using whole-term matches, avoiding partial words."""
    found: list[str] = []
    for skill in SKILL_KEYWORDS:
        pattern = rf"(?<!\w){re.escape(skill)}(?!\w)"
        if re.search(pattern, text, flags=re.IGNORECASE):
            found.append(skill)
    return found


def _find_name(document: Doc) -> str | None:
    """Clean the first spaCy person entity so nearby contact text is not part of the name."""
    for entity in document.ents:
        if entity.label_ != "PERSON":
            continue
        candidate = re.sub(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            "",
            entity.text,
            flags=re.IGNORECASE,
        )
        candidate = re.sub(r"(?<!\w)\+?\d[\d \t().-]{7,}\d(?!\w)", "", candidate)
        name_line = next(
            (line.strip(" \t,;|-") for line in candidate.splitlines() if line.strip()),
            "",
        )
        if name_line:
            return name_line
    return None


def parse_resume_text(
    text: str,
    nlp: Callable[[str], Doc] | None = None,
) -> ResumeInfo:
    """Extract contact details and qualifications, leaving unavailable fields empty."""
    if not text.strip():
        return ResumeInfo(None, None, None, [], [], [])

    email_match = re.search(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        text,
        flags=re.IGNORECASE,
    )
    phone_match = re.search(r"(?<!\w)\+?\d[\d \t().-]{7,}\d(?!\w)", text)
    phone = None
    if phone_match:
        digits = re.sub(r"\D", "", phone_match.group())
        if 10 <= len(digits) <= 15:
            phone = phone_match.group().strip()

    # spaCy's PERSON entities provide a better name signal than guessing from line order.
    pipeline = nlp if nlp is not None else _load_nlp()
    document = pipeline(text)
    sections = _find_section_lines(text)

    return ResumeInfo(
        name=_find_name(document),
        email=email_match.group() if email_match else None,
        phone=phone,
        skills=extract_skills(text),
        education=sections["education"],
        experience=sections["experience"],
    )
