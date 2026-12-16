"""Central configuration. Every value can be overridden with an environment
variable or a `.env` file in the project root (see `.env.example`)."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(PROJECT_DIR / ".env")
except Exception:  # pragma: no cover
    pass


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --- Storage ---------------------------------------------------------------
DATA_DIR = Path(os.getenv("KA_DATA_DIR", BASE_DIR / "data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "knowledge_assistant.db"

# --- Knowledge hub limits ---------------------------------------------------
MAX_DOCUMENTS = _int("KA_MAX_DOCUMENTS", 40)
MAX_UPLOAD_MB = _int("KA_MAX_UPLOAD_MB", 25)
MAX_XLSX_ROWS_PER_SHEET = _int("KA_MAX_XLSX_ROWS", 5000)
SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".csv": "csv",
    ".txt": "txt",
    ".md": "md",
}

# --- Chunking ----------------------------------------------------------------
CHUNK_SIZE = _int("KA_CHUNK_SIZE", 900)  # characters
CHUNK_OVERLAP = _int("KA_CHUNK_OVERLAP", 150)  # characters (sentence aligned)

# --- Retrieval -----------------------------------------------------------------
EMBED_MODEL = os.getenv("KA_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = _int("KA_TOP_K", 6)  # chunks handed to the LLM
CANDIDATE_POOL = _int("KA_CANDIDATE_POOL", 30)  # fused candidates before MMR
RELATIVE_CUTOFF = _float("KA_RELATIVE_CUTOFF", 0.3)  # drop chunks >30% less similar than the best hit
MMR_LAMBDA = _float("KA_MMR_LAMBDA", 0.7)  # 1.0 = pure relevance, 0.0 = pure diversity
MIN_DENSE_SCORE = _float("KA_MIN_DENSE_SCORE", 0.28)  # cosine gate for "not found"
MIN_KEYWORD_COVERAGE = _float("KA_MIN_KEYWORD_COVERAGE", 0.5)  # share of query terms matched

# --- LLM (Ollama) ---------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
# Tiered models: a stronger model writes answers, a smaller one does cheap
# helper tasks (rewriting follow-up questions, naming chats).
ANSWER_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
FAST_MODEL = os.getenv("OLLAMA_FAST_MODEL", "llama3.2")
# Ollama vision model for scanned PDFs when RapidOCR is not installed.
# Empty = auto-pick an OCR-capable model (qwen2.5vl, minicpm-v, llama3.2-vision...).
OCR_MODEL = os.getenv("KA_OCR_MODEL", "")
OLLAMA_TIMEOUT_SECONDS = _int("OLLAMA_TIMEOUT_SECONDS", 300)
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.1)
LLM_NUM_CTX = _int("LLM_NUM_CTX", 4096)  # small KV cache -> more of the model stays on the GPU
LLM_MAX_OUTPUT_TOKENS = _int("LLM_MAX_OUTPUT_TOKENS", 1024)
HISTORY_TURNS = _int("KA_HISTORY_TURNS", 3)  # previous Q/A pairs sent for follow-ups


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


ensure_dirs()
