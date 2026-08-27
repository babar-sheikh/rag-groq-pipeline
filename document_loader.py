"""
Document Loader Module
Supports: PDF, DOCX, TXT, CSV, XLSX, PPTX, MD, HTML
"""

import os
from pathlib import Path
from typing import List, Optional

from langchain.schema import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    UnstructuredExcelLoader,
    UnstructuredPowerPointLoader,
    UnstructuredHTMLLoader,
    UnstructuredMarkdownLoader,
    DirectoryLoader,
)
from rich.console import Console

console = Console()

# Map file extensions to their loader classes
LOADER_MAP = {
    ".pdf":  PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".doc":  Docx2txtLoader,
    ".txt":  TextLoader,
    ".csv":  CSVLoader,
    ".xlsx": UnstructuredExcelLoader,
    ".xls":  UnstructuredExcelLoader,
    ".pptx": UnstructuredPowerPointLoader,
    ".ppt":  UnstructuredPowerPointLoader,
    ".html": UnstructuredHTMLLoader,
    ".htm":  UnstructuredHTMLLoader,
    ".md":   UnstructuredMarkdownLoader,
}


def load_single_document(file_path: str) -> List[Document]:
    """
    Load a single document from a file path.
    Automatically detects the file type and uses the appropriate loader.

    Args:
        file_path: Path to the document file.

    Returns:
        List of LangChain Document objects.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()
    loader_cls = LOADER_MAP.get(ext)

    if loader_cls is None:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported types: {', '.join(LOADER_MAP.keys())}"
        )

    console.print(f"[cyan]Loading:[/cyan] {path.name} [dim]({ext})[/dim]")

    try:
        # TextLoader needs explicit encoding
        if loader_cls is TextLoader:
            loader = loader_cls(str(path), encoding="utf-8")
        else:
            loader = loader_cls(str(path))

        docs = loader.load()

        # Attach source metadata to every page/chunk
        for doc in docs:
            doc.metadata["source"] = str(path)
            doc.metadata["file_name"] = path.name
            doc.metadata["file_type"] = ext

        console.print(
            f"[green]✓[/green] Loaded {len(docs)} page(s) from [bold]{path.name}[/bold]"
        )
        return docs

    except Exception as e:
        console.print(f"[red]✗ Error loading {path.name}:[/red] {e}")
        raise


def load_documents_from_directory(
    directory: str,
    recursive: bool = True,
    allowed_extensions: Optional[List[str]] = None,
) -> List[Document]:
    """
    Load all supported documents from a directory.

    Args:
        directory: Path to the directory.
        recursive: If True, search sub-directories as well.
        allowed_extensions: Restrict loading to these extensions (e.g. ['.pdf', '.txt']).

    Returns:
        Combined list of LangChain Document objects from all files.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    extensions = allowed_extensions or list(LOADER_MAP.keys())
    all_docs: List[Document] = []

    # Collect matching files
    pattern = "**/*" if recursive else "*"
    files = [
        f for f in dir_path.glob(pattern)
        if f.is_file() and f.suffix.lower() in extensions
    ]

    if not files:
        console.print(f"[yellow]No supported documents found in {directory}[/yellow]")
        return all_docs

    console.print(
        f"[bold blue]Found {len(files)} document(s) in '{directory}'[/bold blue]"
    )

    for file_path in files:
        try:
            docs = load_single_document(str(file_path))
            all_docs.extend(docs)
        except Exception as e:
            console.print(f"[yellow]Skipping {file_path.name}: {e}[/yellow]")

    console.print(
        f"\n[bold green]Total pages/chunks loaded: {len(all_docs)}[/bold green]"
    )
    return all_docs


def load_documents(sources: List[str]) -> List[Document]:
    """
    Load documents from a mixed list of file paths and/or directory paths.

    Args:
        sources: List of file or directory paths.

    Returns:
        Combined list of LangChain Document objects.
    """
    all_docs: List[Document] = []

    for source in sources:
        path = Path(source)
        if path.is_dir():
            docs = load_documents_from_directory(str(path))
        elif path.is_file():
            docs = load_single_document(str(path))
        else:
            console.print(f"[red]Source not found:[/red] {source}")
            continue

        all_docs.extend(docs)

    return all_docs
