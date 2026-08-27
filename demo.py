"""
Demo Script — Auto-ingest downloaded documents and run sample queries.

Runs the full RAG pipeline end-to-end:
  1. Downloads sample documents (if not already present)
  2. Ingests them into ChromaDB
  3. Runs a set of pre-written queries across different document types
  4. Drops into interactive chat

Usage:
    python demo.py
    python demo.py --skip-download   # skip download, use existing docs/
    python demo.py --skip-ingest     # skip ingestion, use existing vector store
    python demo.py --no-chat         # run queries only, no interactive chat
"""

import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule

console = Console()

# ---------------------------------------------------------------------------
# Sample queries — one per document/topic so the demo feels varied
# ---------------------------------------------------------------------------
DEMO_QUERIES = [
    # Alice in Wonderland
    {
        "question": "Who is the Queen of Hearts and what does she like to say?",
        "topic": "Alice in Wonderland",
    },
    {
        "question": "What does Alice find at the bottom of the rabbit hole?",
        "topic": "Alice in Wonderland",
    },
    # Sherlock Holmes
    {
        "question": "How does Sherlock Holmes describe his methods of deduction?",
        "topic": "Sherlock Holmes",
    },
    # Frankenstein
    {
        "question": "What is Victor Frankenstein's motivation for creating the creature?",
        "topic": "Frankenstein",
    },
    # RAG paper
    {
        "question": "What is Retrieval-Augmented Generation and what problem does it solve?",
        "topic": "RAG Paper",
    },
    {
        "question": "What datasets were used to evaluate the RAG model?",
        "topic": "RAG Paper",
    },
    # Transformer paper
    {
        "question": "What is the main innovation of the Transformer architecture?",
        "topic": "Attention Is All You Need",
    },
    {
        "question": "What is multi-head attention and why is it useful?",
        "topic": "Attention Is All You Need",
    },
    # Little Book of Deep Learning
    {
        "question": "What is gradient descent and how is it used in deep learning?",
        "topic": "Little Book of Deep Learning",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def print_banner():
    console.print(
        Panel.fit(
            "[bold cyan]RAG Pipeline Demo[/bold cyan]\n"
            "[dim]Groq LLM  •  ChromaDB  •  sentence-transformers[/dim]",
            border_style="blue",
            padding=(1, 4),
        )
    )


def print_query_result(idx: int, question: str, topic: str, result: dict):
    """Pretty-print a single query result."""
    console.print(f"\n[bold yellow]Query {idx}[/bold yellow]  [dim]({topic})[/dim]")
    console.print(f"[bold cyan]Q:[/bold cyan] {question}")
    console.print(f"[bold green]A:[/bold green] {result['result']}")

    sources = result.get("source_documents", [])
    if sources:
        seen = set()
        refs = []
        for doc in sources:
            fname = doc.metadata.get("file_name", "unknown")
            page  = doc.metadata.get("page", "")
            key   = f"{fname}:{page}"
            if key not in seen:
                seen.add(key)
                refs.append(f"{fname}" + (f" p.{page}" if page != "" else ""))
        console.print(f"[dim]   Sources: {', '.join(refs)}[/dim]")

    console.print()


# ---------------------------------------------------------------------------
# Main demo flow
# ---------------------------------------------------------------------------

def run_demo(
    skip_download: bool = False,
    skip_ingest:   bool = False,
    no_chat:       bool = False,
):
    print_banner()

    # ── Step 1: Download ────────────────────────────────────────────────────
    if not skip_download:
        console.rule("[bold blue]Step 1 — Downloading Sample Documents[/bold blue]")
        from download_samples import download_all
        paths = download_all()
        if not paths:
            console.print("[red]No documents downloaded. Exiting.[/red]")
            sys.exit(1)
    else:
        console.print("[dim]Skipping download — using existing docs/[/dim]\n")
        paths = [str(p) for p in Path("docs").glob("*") if p.is_file()]
        if not paths:
            console.print(
                "[red]No files found in docs/. "
                "Run without --skip-download first.[/red]"
            )
            sys.exit(1)

    # ── Step 2: Build pipeline ──────────────────────────────────────────────
    console.rule("[bold blue]Step 2 — Initialising RAG Pipeline[/bold blue]")

    import config
    from rag import RAGPipeline

    rag = RAGPipeline(
        groq_model        = config.GROQ_MODEL,
        chunk_size        = config.CHUNK_SIZE,
        chunk_overlap     = config.CHUNK_OVERLAP,
        embedding_model   = config.EMBEDDING_MODEL,
        persist_directory = config.PERSIST_DIR,
        collection_name   = config.COLLECTION_NAME,
        retrieval_k       = config.RETRIEVAL_K,
        search_type       = config.SEARCH_TYPE,
        temperature       = config.TEMPERATURE,
        max_tokens        = config.MAX_TOKENS,
    )

    # ── Step 3: Ingest ──────────────────────────────────────────────────────
    if not skip_ingest:
        console.rule("[bold blue]Step 3 — Ingesting Documents[/bold blue]")
        rag.ingest(["docs/"], clear_existing=True)
    else:
        console.print("[dim]Skipping ingestion — loading existing vector store[/dim]\n")
        try:
            rag.load_existing_store()
        except FileNotFoundError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)

    # ── Step 4: Stats ───────────────────────────────────────────────────────
    console.rule("[bold blue]Step 4 — Vector Store Stats[/bold blue]")
    stats = rag.stats()

    table = Table(show_header=True, header_style="bold blue")
    table.add_column("Metric",  style="cyan")
    table.add_column("Value",   style="green")
    table.add_row("Total chunks",   str(stats["total_chunks"]))
    table.add_row("Unique sources", str(stats["unique_sources"]))
    table.add_row("Groq model",     config.GROQ_MODEL)
    table.add_row("Embedding model",config.EMBEDDING_MODEL)
    console.print(table)

    if stats["source_files"]:
        console.print("\n[bold]Indexed files:[/bold]")
        for fname in stats["source_files"]:
            console.print(f"  [dim]•[/dim] {fname}")

    # ── Step 5: Demo queries ────────────────────────────────────────────────
    console.rule("[bold blue]Step 5 — Running Demo Queries[/bold blue]")
    console.print(
        f"Running [bold]{len(DEMO_QUERIES)}[/bold] sample queries "
        f"using [bold]{config.GROQ_MODEL}[/bold]...\n"
    )

    for idx, item in enumerate(DEMO_QUERIES, start=1):
        try:
            result = rag.query(item["question"], show_sources=False)
            print_query_result(idx, item["question"], item["topic"], result)
            time.sleep(0.5)   # small pause to respect rate limits
        except Exception as e:
            console.print(f"[red]Query {idx} failed:[/red] {e}\n")

    # ── Step 6: Interactive chat ────────────────────────────────────────────
    if not no_chat:
        console.rule("[bold blue]Step 6 — Interactive Chat[/bold blue]")
        console.print(
            Panel(
                "[bold]Your turn![/bold]  Ask anything about the loaded documents.\n"
                "Type [cyan]/model <id>[/cyan] to switch Groq model  •  "
                "[dim]exit / quit / Ctrl+C[/dim] to stop",
                style="green",
                padding=(1, 2),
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

            if user_input.startswith("/model "):
                new_model = user_input.split(" ", 1)[1].strip()
                rag.update_model(groq_model=new_model)
                continue

            try:
                rag.query(user_input, show_sources=True)
            except Exception as e:
                console.print(f"[red]Error:[/red] {e}")
    else:
        console.print("\n[dim]--no-chat flag set. Demo complete.[/dim]")

    console.print(
        Panel(
            "[bold green]Demo complete![/bold green]\n\n"
            "Run [cyan]python main.py chat[/cyan] any time to start a new session.\n"
            "Run [cyan]python main.py ingest <file>[/cyan] to add more documents.",
            border_style="green",
            padding=(1, 2),
        )
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = sys.argv[1:]
    run_demo(
        skip_download = "--skip-download" in args,
        skip_ingest   = "--skip-ingest"   in args,
        no_chat       = "--no-chat"       in args,
    )
