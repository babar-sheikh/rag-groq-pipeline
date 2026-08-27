"""
Vector Store Module — ChromaDB
- Persist embeddings to disk
- Add, search, and delete document collections
"""

import os
from typing import List, Optional, Tuple

from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rich.console import Console

console = Console()

DEFAULT_PERSIST_DIR = "chroma_db"
DEFAULT_COLLECTION   = "rag_collection"


# ---------------------------------------------------------------------------
# Build / load vector store
# ---------------------------------------------------------------------------

def build_vector_store(
    chunks: List[Document],
    embeddings: HuggingFaceEmbeddings,
    persist_directory: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION,
) -> Chroma:
    """
    Create a new ChromaDB collection from document chunks and persist it.

    If the collection already exists the new chunks are ADDED to it
    (no duplicates check — call clear_vector_store first if you want a clean rebuild).

    Args:
        chunks:            Chunked Document objects with embeddings.
        embeddings:        Embedding model instance.
        persist_directory: Directory where ChromaDB stores its files.
        collection_name:   Name of the ChromaDB collection.

    Returns:
        Chroma vector store instance.
    """
    console.print(
        f"[cyan]Building vector store:[/cyan] {len(chunks)} chunk(s) → "
        f"[bold]{persist_directory}/{collection_name}[/bold]"
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    console.print(
        f"[green]✓ Vector store built and persisted to '{persist_directory}'[/green]"
    )
    return vectordb


def load_vector_store(
    embeddings: HuggingFaceEmbeddings,
    persist_directory: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION,
) -> Chroma:
    """
    Load an existing persisted ChromaDB collection.

    Args:
        embeddings:        Embedding model instance (must match the one used during build).
        persist_directory: Directory where ChromaDB stores its files.
        collection_name:   Name of the ChromaDB collection.

    Returns:
        Chroma vector store instance.

    Raises:
        FileNotFoundError: If the persist directory does not exist.
    """
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(
            f"No vector store found at '{persist_directory}'. "
            "Run the ingestion pipeline first."
        )

    console.print(
        f"[cyan]Loading vector store from:[/cyan] [bold]{persist_directory}[/bold]"
    )

    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name=collection_name,
    )

    count = vectordb._collection.count()
    console.print(
        f"[green]✓ Vector store loaded — {count} chunk(s) in collection[/green]"
    )
    return vectordb


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def get_retriever(
    vectordb: Chroma,
    k: int = 5,
    search_type: str = "similarity",
) :
    """
    Return a LangChain retriever backed by the vector store.

    Args:
        vectordb:    Chroma instance.
        k:           Number of chunks to retrieve per query.
        search_type: "similarity" | "mmr"  (MMR increases diversity of results).

    Returns:
        LangChain BaseRetriever instance.
    """
    retriever = vectordb.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )
    return retriever


def similarity_search(
    vectordb: Chroma,
    query: str,
    k: int = 5,
) -> List[Tuple[Document, float]]:
    """
    Run a raw similarity search and return (Document, score) tuples.

    Args:
        vectordb: Chroma instance.
        query:    Query string.
        k:        Number of results.

    Returns:
        List of (Document, relevance_score) pairs, highest score first.
    """
    results = vectordb.similarity_search_with_relevance_scores(query, k=k)
    return results


# ---------------------------------------------------------------------------
# Management helpers
# ---------------------------------------------------------------------------

def clear_vector_store(
    persist_directory: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embeddings: Optional[HuggingFaceEmbeddings] = None,
) -> None:
    """
    Delete all documents from a ChromaDB collection (keeps the collection itself).

    Args:
        persist_directory: ChromaDB persist directory.
        collection_name:   Collection to clear.
        embeddings:        Embedding model (required to open the store).
    """
    if embeddings is None:
        from rag.chunker import get_embedding_model
        embeddings = get_embedding_model()

    vectordb = load_vector_store(embeddings, persist_directory, collection_name)
    ids = vectordb._collection.get()["ids"]

    if ids:
        vectordb._collection.delete(ids=ids)
        console.print(
            f"[yellow]Cleared {len(ids)} chunk(s) from collection "
            f"'{collection_name}'[/yellow]"
        )
    else:
        console.print("[yellow]Collection is already empty.[/yellow]")


def get_collection_stats(
    persist_directory: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embeddings: Optional[HuggingFaceEmbeddings] = None,
) -> dict:
    """
    Return basic statistics about the vector store collection.
    """
    if embeddings is None:
        from rag.chunker import get_embedding_model
        embeddings = get_embedding_model()

    vectordb = load_vector_store(embeddings, persist_directory, collection_name)
    data  = vectordb._collection.get()
    count = len(data["ids"])

    # Unique source files
    sources = set()
    for meta in data.get("metadatas", []):
        if meta and "file_name" in meta:
            sources.add(meta["file_name"])

    stats = {
        "total_chunks": count,
        "unique_sources": len(sources),
        "source_files": sorted(sources),
    }
    return stats
