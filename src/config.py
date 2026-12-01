"""Central configuration for the MedlinePlus Grounded Medical-Knowledge Assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root (assumes this file lives at src/config.py)
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env in the project root
load_dotenv(BASE_DIR / ".env")

# Data paths
DATA_DIR = BASE_DIR / "data"
RAW_XML_PATH = DATA_DIR / "raw" / "mplus_topics_2026-11-28.xml"
CLEAN_TOPICS_PATH = DATA_DIR / "processed" / "clean_topics.jsonl"
CHUNKS_PATH = DATA_DIR / "processed" / "chunks.jsonl"
CHROMA_DIR = DATA_DIR / "index"
CHROMA_COLLECTION = "medlineplus_topics"

# Corpus & chunking settings
TARGET_LANGUAGE = "English"
CHUNK_SIZE = 700          # Target characters per passage (~140-180 tokens)
CHUNK_OVERLAP = 100       # Character overlap between consecutive chunks
MIN_CHUNK_CHARS = 80      # Skip tiny trailing fragments

# Embedding & LLM settings (override via .env if needed)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
LLM_TEMPERATURE = 0.0     # Deterministic output for groundedness and reproducibility

# Retrieval & relevance gating
TOP_K = 5
MIN_SIMILARITY_SCORE = 0.45  # Cosine similarity floor (0-1); tune with eval/run_eval.py

# Fixed, testable refusal strings (asserted in tests/ and eval/)
REFUSAL_UNCOVERED = (
    "I cannot answer this question because the retrieved MedlinePlus corpus "
    "does not contain sufficient information to support an answer."
)
REFUSAL_MEDICAL_ADVICE = (
    "I cannot provide personal medical diagnosis or treatment advice. "
    "I can only share general medical knowledge from the MedlinePlus corpus. "
    "Please consult a qualified healthcare professional."
)