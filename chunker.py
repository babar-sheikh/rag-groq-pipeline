"""
Text Chunking & Embedding Module
- Splits documents into overlapping chunks
- Generates embeddings using sentence-transformers (runs locally, free)
"""

from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from rich.console import Console

console = Console()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split a list of Document objects into smaller overlapping chunks.

    Args:
        documents:     Raw documents returned by the loader.
        chunk_size:    Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared between adjacent chunks
                       (helps preserve context across boundaries).

    Returns:
        List of chunked Document objects, each carrying the original metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try to split on sensible boundaries first
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    console.print(
        f"[bold blue]Chunking:[/bold blue] {len(documents)} doc(s) → "
        f"[bold]{len(chunks)}[/bold] chunk(s) "
        f"[dim](size={chunk_size}, overlap={chunk_overlap})[/dim]"
    )
    return chunks


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

# Default model — small, fast, good quality.  Change in config.py if needed.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """
    Load a HuggingFace sentence-transformer embedding model.

    The model is downloaded once and cached locally by HuggingFace.
    No API key required.

    Args:
        model_name: HuggingFace model ID.

    Returns:
        LangChain-compatible HuggingFaceEmbeddings instance.
    """
    console.print(
        f"[cyan]Loading embedding model:[/cyan] [bold]{model_name}[/bold]"
    )

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},   # switch to "cuda" if GPU is available
        encode_kwargs={"normalize_embeddings": True},
    )

    console.print("[green]✓ Embedding model ready[/green]")
    return embeddings
