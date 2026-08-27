"""
Central configuration for the RAG pipeline.
All values can be overridden via environment variables or by editing this file.
"""

import os
from dotenv import load_dotenv

load_dotenv()   # reads .env if present

# ── Groq ────────────────────────────────────────────────────────────────────
GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL    = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TEMPERATURE   = float(os.getenv("TEMPERATURE", "0.2"))
MAX_TOKENS    = int(os.getenv("MAX_TOKENS", "1024"))

# ── Embedding ────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ── Vector store ─────────────────────────────────────────────────────────────
PERSIST_DIR      = os.getenv("PERSIST_DIR", "chroma_db")
COLLECTION_NAME  = os.getenv("COLLECTION_NAME", "rag_collection")

# ── Retrieval ────────────────────────────────────────────────────────────────
RETRIEVAL_K   = int(os.getenv("RETRIEVAL_K", "5"))
SEARCH_TYPE   = os.getenv("SEARCH_TYPE", "similarity")   # "similarity" | "mmr"
