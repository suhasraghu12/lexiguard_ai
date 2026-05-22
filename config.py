"""
config.py
---------
Central configuration for the Legal RAG pipeline.
All tuneable constants live here so no magic numbers exist in the codebase.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Root of the project (directory containing this file)
PROJECT_ROOT: Path = Path(__file__).parent.resolve()

# Folder where raw legal documents (PDF / TXT) are stored
DATA_DIR: Path = PROJECT_ROOT / "sample_data"

# Persistent ChromaDB storage directory
CHROMA_PERSIST_DIR: Path = PROJECT_ROOT / "chroma_db"

# ---------------------------------------------------------------------------
# Embedding model (sentence-transformers, runs fully locally)
# ---------------------------------------------------------------------------

# HuggingFace model id for dense embeddings
EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"

# Dimensionality produced by bge-small-en-v1.5
EMBEDDING_DIM: int = 384

# ---------------------------------------------------------------------------
# ChromaDB collection
# ---------------------------------------------------------------------------

CHROMA_COLLECTION_NAME: str = "legal_corpus"

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

# Minimum character length for a paragraph chunk to be indexed
MIN_CHUNK_CHARS: int = 80

# Maximum character length before a paragraph is forcibly split
MAX_CHUNK_CHARS: int = 1200

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

# Number of chunks returned to the generator
TOP_K: int = 6

# Weight for dense (vector) retrieval in RRF (kept symmetric → both = 1)
RRF_DENSE_WEIGHT: float = 1.0

# Weight for sparse (BM25) retrieval in RRF
RRF_SPARSE_WEIGHT: float = 1.0

# RRF smoothing constant (k = 60 is the standard default)
RRF_K: int = 60

# How many candidates to fetch from each retriever before fusion
RETRIEVAL_CANDIDATE_K: int = 20

# ---------------------------------------------------------------------------
# LLM — Gemini
# ---------------------------------------------------------------------------

# Gemini model used for answer generation
GENERATION_MODEL: str = "gemini-2.5-flash"

# Gemini model used for the faithfulness judge (can be the same or lighter)
JUDGE_MODEL: str = "gemini-2.5-flash"

# Generation temperature (low = more faithful, deterministic)
GENERATION_TEMPERATURE: float = 0.1

# Judge temperature (0 = fully deterministic verdicts)
JUDGE_TEMPERATURE: float = 0.0

# Maximum output tokens for the generator
MAX_OUTPUT_TOKENS: int = 1024

# Google API key — read from environment variable (never hardcoded)
GOOGLE_API_KEY: str = os.environ.get("GOOGLE_API_KEY", "")

# ---------------------------------------------------------------------------
# Faithfulness evaluation thresholds
# ---------------------------------------------------------------------------

# Score at or above this → green badge ("High Faithfulness")
FAITHFULNESS_GREEN_THRESHOLD: float = 0.8

# Score at or above this (but below green) → yellow badge ("Moderate Faithfulness")
FAITHFULNESS_YELLOW_THRESHOLD: float = 0.6

# Below yellow threshold → red badge ("Low Faithfulness — Review Carefully")

# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

APP_TITLE: str = "⚖️ Legal RAG — Indian Penal Code Assistant"
APP_ICON: str = "⚖️"
