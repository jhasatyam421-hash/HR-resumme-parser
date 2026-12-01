"""Store shared project settings so they can be changed in one place."""

SPACY_MODEL = "en_core_web_sm"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 40
VECTOR_STORE_DIR = "data/vector_store"
TOP_K = 4
MIN_RELEVANCE_SCORE = 0.2
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT_SECONDS = 120

SKILL_KEYWORDS = (
    "Python",
    "Java",
    "JavaScript",
    "C++",
    "C#",
    "SQL",
    "Excel",
    "AWS",
    "Azure",
    "Docker",
    "Git",
    "machine learning",
    "data analysis",
    "communication",
)
