"""
Auto-download free sample books and PDFs for testing the RAG pipeline.
All sources are public domain or freely available.

Usage:
    python download_samples.py
"""

import os
import sys
import urllib.request
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, DownloadColumn

console = Console()

# Output directory
DOCS_DIR = Path("docs")

# ---------------------------------------------------------------------------
# Sample documents — all free & legal
# ---------------------------------------------------------------------------
SAMPLES = [
    {
        "name": "Alice in Wonderland",
        "filename": "alice_in_wonderland.txt",
        "url": "https://www.gutenberg.org/files/11/11-0.txt",
        "description": "Classic novel — good for character & story Q&A",
    },
    {
        "name": "Frankenstein",
        "filename": "frankenstein.txt",
        "url": "https://www.gutenberg.org/files/84/84-0.txt",
        "description": "Mary Shelley — thematic questions work well",
    },
    {
        "name": "The Great Gatsby",
        "filename": "the_great_gatsby.txt",
        "url": "https://www.gutenberg.org/files/64317/64317-0.txt",
        "description": "F. Scott Fitzgerald — narrative & character Q&A",
    },
    {
        "name": "Sherlock Holmes — A Study in Scarlet",
        "filename": "sherlock_holmes.txt",
        "url": "https://www.gutenberg.org/files/244/244-0.txt",
        "description": "Arthur Conan Doyle — great for factual Q&A",
    },
    {
        "name": "RAG Original Paper (arxiv)",
        "filename": "rag_paper.pdf",
        "url": "https://arxiv.org/pdf/2005.11401",
        "description": "The original Retrieval-Augmented Generation paper",
    },
    {
        "name": "Attention Is All You Need (arxiv)",
        "filename": "attention_is_all_you_need.pdf",
        "url": "https://arxiv.org/pdf/1706.03762",
        "description": "The original Transformer architecture paper",
    },
    {
        "name": "The Little Book of Deep Learning (PDF)",
        "filename": "little_book_deep_learning.pdf",
        "url": "https://fleuret.org/public/lbdl.pdf",
        "description": "Compact deep learning reference by François Fleuret",
    },
]


# ---------------------------------------------------------------------------
# Downloader
# ---------------------------------------------------------------------------

def download_file(url: str, dest: Path) -> bool:
    """Download a file from url to dest. Returns True on success."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as response:
            content = response.read()
        dest.write_bytes(content)
        return True
    except Exception as e:
        console.print(f"    [red]✗ Failed:[/red] {e}")
        return False


def download_all(force: bool = False) -> list:
    """
    Download all sample documents into the docs/ folder.

    Args:
        force: Re-download even if file already exists.

    Returns:
        List of paths that were successfully downloaded or already existed.
    """
    DOCS_DIR.mkdir(exist_ok=True)
    successful = []

    console.rule("[bold blue]Downloading Sample Documents[/bold blue]")
    console.print(f"Saving to: [cyan]{DOCS_DIR.resolve()}[/cyan]\n")

    for item in SAMPLES:
        dest = DOCS_DIR / item["filename"]

        if dest.exists() and not force:
            size_kb = dest.stat().st_size // 1024
            console.print(
                f"[green]✓ Already exists:[/green] {item['filename']} "
                f"[dim]({size_kb} KB)[/dim]"
            )
            successful.append(str(dest))
            continue

        console.print(
            f"[cyan]↓ Downloading:[/cyan] [bold]{item['name']}[/bold]  "
            f"[dim]{item['description']}[/dim]"
        )

        ok = download_file(item["url"], dest)

        if ok:
            size_kb = dest.stat().st_size // 1024
            console.print(
                f"  [green]✓ Saved:[/green] {item['filename']} [dim]({size_kb} KB)[/dim]"
            )
            successful.append(str(dest))
        else:
            console.print(f"  [yellow]Skipping {item['filename']}[/yellow]")

    console.print(
        f"\n[bold green]Done — {len(successful)}/{len(SAMPLES)} "
        f"documents ready in '{DOCS_DIR}'[/bold green]\n"
    )
    return successful


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    force = "--force" in sys.argv
    paths = download_all(force=force)

    console.print("[dim]Next step:[/dim]")
    console.print("  [bold]python demo.py[/bold]       ← ingest & run sample queries")
    console.print("  [bold]python main.py chat[/bold]  ← interactive chat\n")
