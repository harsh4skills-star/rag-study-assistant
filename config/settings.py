"""Application configuration and settings for the RAG Study Assistant."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def get_env_or_secret(key: str, default: str = "") -> str:
    """Read a config value from environment variables, falling back to Streamlit secrets."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass
    return default


def _detect_tesseract() -> str:
    """Locate Tesseract binary from env, PATH, or standard Windows install paths."""
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).exists():
        return env_cmd
    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return ""


@dataclass
class Settings:
    """Central configuration dataclass."""

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    vector_store_dir: Path = BASE_DIR / "data" / "vector_store"
    output_dir: Path = BASE_DIR / "outputs"
    documentation_dir: Path = BASE_DIR / "documentation"
    db_path: Path = BASE_DIR / "data" / "study_assistant.db"

    # File upload limits & validation
    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    allowed_extensions: tuple[str, ...] = (
        ".pdf",
        ".docx",
        ".txt",
        ".pptx",
        ".csv",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tiff",
    )

    # Embeddings & Vector Store
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_backend: str = os.getenv("VECTOR_BACKEND", "faiss")

    # Chunking & Retrieval
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "700"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.22"))
    use_hybrid_search: bool = os.getenv("USE_HYBRID_SEARCH", "true").lower() == "true"
    hybrid_semantic_weight: float = float(os.getenv("HYBRID_SEMANTIC_WEIGHT", "0.72"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "5500"))

    # LLM Provider Routing ("auto", "groq", or "ollama")
    llm_provider: str = get_env_or_secret("LLM_PROVIDER", "auto").lower()

    # Groq Cloud LLM (OpenAI-compatible REST API)
    groq_api_key: str = get_env_or_secret("GROQ_API_KEY", "")
    groq_base_url: str = get_env_or_secret("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    groq_model: str = get_env_or_secret("GROQ_MODEL", "llama-3.1-8b-instant")
    groq_temperature: float = float(get_env_or_secret("GROQ_TEMPERATURE", "0.2"))
    groq_timeout_sec: int = int(get_env_or_secret("GROQ_TIMEOUT_SEC", "60"))
    groq_recommended_models: list[str] = field(
        default_factory=lambda: [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "gemma2-9b-it",
        ]
    )

    # Ollama LLM
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llmgpu:latest")
    ollama_temperature: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
    ollama_keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "15m")
    ollama_timeout_sec: int = int(os.getenv("OLLAMA_TIMEOUT_SEC", "180"))
    recommended_models: list[str] = field(
        default_factory=lambda: [
            "llmgpu:latest",
            "qwen2.5:3b",
            "qwen2.5:1.5b",
            "llama3.2:3b",
            "llama3.2:1b",
            "qwen2.5-coder:3b",
        ]
    )

    # OCR
    tesseract_cmd: str = field(default_factory=_detect_tesseract)
    ocr_min_text_chars: int = int(os.getenv("OCR_MIN_TEXT_CHARS", "40"))
    ocr_dpi: int = int(os.getenv("OCR_DPI", "200"))

    # Security & Privacy
    store_raw_uploads: bool = os.getenv("STORE_RAW_UPLOADS", "false").lower() == "true"
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "6"))

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for folder in (
            self.data_dir,
            self.upload_dir,
            self.vector_store_dir,
            self.output_dir,
            self.documentation_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
