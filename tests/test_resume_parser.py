"""Tests for parsing key fields from resume text."""

from unittest.mock import MagicMock

from src.resume_parser import parse_resume_text


def test_parse_resume_text_extracts_contact_skills_and_sections() -> None:
    """Extract expected fields while ignoring partial skill-word matches."""
    text = (
        "Alex Morgan\n"
        "Email: alex@example.com\n"
        "Phone: +1 (415) 555-2671\n"
        "\nSkills\n"
        "Python, SQL, machine learning, Pythonista\n"
        "\nEducation\n"
        "BSc Computer Science, Example University (2022)\n"
        "\nProfessional Experience\n"
        "Data Analyst at Example Co (2022-2025)\n"
        "Built data dashboards.\n"
    )
    person = MagicMock()
    person.text = "Alex Morgan\nalex@example.com"
    person.label_ = "PERSON"
    document = MagicMock()
    document.ents = [person]
    nlp = MagicMock(return_value=document)

    result = parse_resume_text(text, nlp=nlp)

    assert result.name == "Alex Morgan"
    assert result.email == "alex@example.com"
    assert result.phone == "+1 (415) 555-2671"
    assert result.skills == ["Python", "SQL", "machine learning"]
    assert result.education == ["BSc Computer Science, Example University (2022)"]
    assert result.experience == [
        "Data Analyst at Example Co (2022-2025)",
        "Built data dashboards.",
    ]


def test_parse_resume_text_handles_empty_and_missing_fields() -> None:
    """Return empty values for absent fields without needing to load spaCy."""
    empty_result = parse_resume_text("")

    assert empty_result.name is None
    assert empty_result.email is None
    assert empty_result.phone is None
    assert empty_result.skills == []
    assert empty_result.education == []
    assert empty_result.experience == []

    document = MagicMock()
    document.ents = []
    result = parse_resume_text("A resume without contact details.", nlp=lambda _: document)

    assert result.name is None
    assert result.email is None
    assert result.phone is None
    assert result.skills == []
