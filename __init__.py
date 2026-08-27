"""RAG package — public API."""

from rag.pipeline import RAGPipeline
from rag.llm import get_llm, list_models, GROQ_MODELS
from rag.document_loader import load_documents, load_single_document
from rag.chunker import chunk_documents, get_embedding_model
from rag.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever,
    get_collection_stats,
    clear_vector_store,
)

__all__ = [
    "RAGPipeline",
    "get_llm",
    "list_models",
    "GROQ_MODELS",
    "load_documents",
    "load_single_document",
    "chunk_documents",
    "get_embedding_model",
    "build_vector_store",
    "load_vector_store",
    "get_retriever",
    "get_collection_stats",
    "clear_vector_store",
]
