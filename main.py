"""
RAG Pipeline — CLI Entry Point

Commands
--------
  ingest   — Load documents into the vector store
  query    — Ask a question against the loaded documents
  chat     — Interactive multi-turn chat loop
  stats    — Show vector store statistics
  models   — List available Groq models
  clear    — Wipe the vector store collection

Examples
--------
  python main.py ingest docs/manual.pdf docs/faq.txt
  python main.py ingest docs/                         # entire folder
  python main.py query "What is the refund policy?"
  python main.py chat
  python main.py stats
  python main.py models
  python main.py clear
"""

import sys
import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import config
from rag import RAGPipeline, list_models

console = Console()


# ---------------------------------------------------------------------------
# Shared pipeline factory
# ---------------------------------------------------------------------------

def make_pipeline(**overrides) -> RAGPipeline:
    """Create a RAGPipeline pre-loaded with values from config.py / .env."""
    return RAGPipeline(
        chunk_size        = overrides.get("chunk_size",        config.CHUNK_SIZE),
        chunk_overlap     = overrides.get("chunk_overlap",     config.CHUNK_OVERLAP),
        embedding_model   = overrides.get("embedding_model",   config.EMBEDDING_MODEL),
        persist_directory = overrides.get("persist_directory", config.PERSIST_DIR),
        collection_name   = overrides.get("collection_name",   config.COLLECTION_NAME),
        groq_model        = overrides.get("groq_model",        config.GROQ_MODEL),
        temperature       = overrides.get("temperature",       config.TEMPERATURE),
        max_tokens        = overrides.get("max_tokens",        config.MAX_TOKENS),
        retrieval_k       = overrides.get("retrieval_k",       config.RETRIEVAL_K),
        search_type       = overrides.get("search_type",       config.SEARCH_TYPE),
    )


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
def cli():
    """Complete RAG pipeline powered by Groq LLM and ChromaDB."""
    pass


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("sources", nargs=-1, required=True)
@click.option("--clear",         is_flag=True, default=False,
              help="Clear existing collection before ingesting.")
@click.option("--chunk-size",    default=None, type=int,
              help=f"Chunk size in characters (default: {config.CHUNK_SIZE}).")
@click.option("--chunk-overlap", default=None, type=int,
              help=f"Chunk overlap in characters (default: {config.CHUNK_OVERLAP}).")
@click.option("--model",         default=None,
              help=f"Groq model ID (default: {config.GROQ_MODEL}).")
def ingest(sources, clear, chunk_size, chunk_overlap, model):
    """
    Ingest one or more documents / directories into the vector store.

    SOURCES can be file paths (PDF, DOCX, TXT, CSV, XLSX, PPTX, MD, HTML)
    or directory paths.
    """
    kwargs = {}
    if chunk_size:    kwargs["chunk_size"]    = chunk_size
    if chunk_overlap: kwargs["chunk_overlap"] = chunk_overlap
    if model:         kwargs["groq_model"]    = model

    rag = make_pipeline(**kwargs)
    rag.ingest(list(sources), clear_existing=clear)


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("question")
@click.option("--model", default=None,
              help=f"Groq model ID (default: {config.GROQ_MODEL}).")
@click.option("--k",     default=None, type=int,
              help=f"Number of chunks to retrieve (default: {config.RETRIEVAL_K}).")
@click.option("--no-sources", is_flag=True, default=False,
              help="Hide source document references.")
def query(question, model, k, no_sources):
    """Ask a single question against the loaded documents."""
    kwargs = {}
    if model: kwargs["groq_model"]  = model
    if k:     kwargs["retrieval_k"] = k

    rag = make_pipeline(**kwargs)
    try:
        rag.load_existing_store()
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    rag.query(question, show_sources=not no_sources)


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--model", default=None,
              help=f"Groq model ID (default: {config.GROQ_MODEL}).")
@click.option("--k",     default=None, type=int,
              help=f"Number of chunks to retrieve (default: {config.RETRIEVAL_K}).")
def chat(model, k):
    """
    Start an interactive multi-turn chat session.
    Type 'exit', 'quit', or press Ctrl+C to stop.
    Type '/model <name>' to switch the Groq model on the fly.
    """
    kwargs = {}
    if model: kwargs["groq_model"]  = model
    if k:     kwargs["retrieval_k"] = k

    rag = make_pipeline(**kwargs)
    try:
        rag.load_existing_store()
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    console.print(
        Panel(
            "[bold]RAG Chat[/bold]  •  Type [cyan]/model <id>[/cyan] to switch model  "
            "•  [dim]exit / quit / Ctrl+C[/dim] to stop",
            style="blue",
        )
    )

    while True:
        try:
            user_input = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            console.print("[dim]Goodbye![/dim]")
            break

        # Hot-swap model command
        if user_input.startswith("/model "):
            new_model = user_input.split(" ", 1)[1].strip()
            rag.update_model(groq_model=new_model)
            continue

        rag.query(user_input, show_sources=True)


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

@cli.command()
def stats():
    """Show statistics about the current vector store collection."""
    from rag.chunker import get_embedding_model
    from rag.vector_store import get_collection_stats

    embeddings = get_embedding_model(config.EMBEDDING_MODEL)
    try:
        data = get_collection_stats(
            config.PERSIST_DIR, config.COLLECTION_NAME, embeddings
        )
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    table = Table(title="Vector Store Stats", show_header=True, header_style="bold blue")
    table.add_column("Metric",  style="cyan")
    table.add_column("Value",   style="green")

    table.add_row("Total chunks",    str(data["total_chunks"]))
    table.add_row("Unique sources",  str(data["unique_sources"]))
    table.add_row("Collection",      config.COLLECTION_NAME)
    table.add_row("Persist dir",     config.PERSIST_DIR)

    console.print(table)

    if data["source_files"]:
        console.print("\n[bold]Indexed files:[/bold]")
        for fname in data["source_files"]:
            console.print(f"  [dim]•[/dim] {fname}")


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

@cli.command()
def models():
    """List all available Groq models."""
    list_models()


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------

@cli.command()
@click.confirmation_option(prompt="This will delete all vectors. Are you sure?")
def clear():
    """Wipe the entire vector store collection."""
    from rag.chunker import get_embedding_model
    from rag.vector_store import clear_vector_store

    embeddings = get_embedding_model(config.EMBEDDING_MODEL)
    try:
        clear_vector_store(config.PERSIST_DIR, config.COLLECTION_NAME, embeddings)
        console.print("[green]✓ Vector store cleared.[/green]")
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli()
