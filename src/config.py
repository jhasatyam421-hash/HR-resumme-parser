"""Store shared project settings so they can be changed in one place."""

from .paths import get_user_data_dir, resource_path

SPACY_MODEL = "en_core_web_sm"
_BUNDLED_EMBEDDING_MODEL_DIR = resource_path("models/all-MiniLM-L6-v2")
EMBEDDING_MODEL = (
    str(_BUNDLED_EMBEDDING_MODEL_DIR)
    if _BUNDLED_EMBEDDING_MODEL_DIR.is_dir()
    else "all-MiniLM-L6-v2"
)
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 40
USER_DATA_DIR = get_user_data_dir()
VECTOR_STORE_DIR = USER_DATA_DIR / "vector_store"
LOG_FILE = USER_DATA_DIR / "app.log"
SETTINGS_FILE = USER_DATA_DIR / "settings.json"
TOP_K = 4
MIN_RELEVANCE_SCORE = 0.2
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT_SECONDS = 120
LLM_BACKEND = "ollama"
LLAMA_CPP_MODEL_PATH = resource_path("models/model.gguf")
LLAMA_CPP_CONTEXT_SIZE = 4096
LLAMA_CPP_MAX_TOKENS = 512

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
