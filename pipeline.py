"""
RAG Pipeline Core Module
Ties together: document loading → chunking → embedding → vector store → Groq LLM
"""

from typing import Any, Dict, List, Optional

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from rich.console import Console

from rag.chunker import chunk_documents, get_embedding_model
from rag.document_loader import load_documents
from rag.llm import get_llm
from rag.vector_store import (
    build_vector_store,
    get_collection_stats,
    get_retriever,
    load_vector_store,
)

console = Console()

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

RAG_PROMPT_TEMPLATE = """You are a helpful assistant. Use ONLY the context below to answer
the question. If the answer is not found in the context, say:
"I don't have enough information in the provided documents to answer this question."

Context:
{context}

Question: {question}

Answer:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


# ---------------------------------------------------------------------------
# RAGPipeline class
# ---------------------------------------------------------------------------

class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Typical usage
    -------------
    # First time — ingest documents
    rag = RAGPipeline()
    rag.ingest(["docs/manual.pdf", "docs/faq.txt"])

    # Query
    answer = rag.query("What is the return policy?")
    print(answer["result"])

    # Later sessions — skip ingestion, load existing store
    rag = RAGPipeline()
    rag.load_existing_store()
    answer = rag.query("Summarise chapter 3")
    """

    def __init__(
        self,
        # Chunking
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        # Embedding
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        # Vector store
        persist_directory: str = "chroma_db",
        collection_name: str = "rag_collection",
        # LLM
        groq_model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        groq_api_key: Optional[str] = None,
        # Retrieval
        retrieval_k: int = 5,
        search_type: str = "similarity",   # "similarity" | "mmr"
    ):
        self.chunk_size        = chunk_size
        self.chunk_overlap     = chunk_overlap
        self.persist_directory = persist_directory
        self.collection_name   = collection_name
        self.retrieval_k       = retrieval_k
        self.search_type       = search_type

        # These are created lazily
        self._embeddings  = None
        self._vectordb    = None
        self._llm         = None
        self._qa_chain    = None

        # Store init params for lazy init
        self._embedding_model = embedding_model
        self._groq_model      = groq_model
        self._temperature     = temperature
        self._max_tokens      = max_tokens
        self._groq_api_key    = groq_api_key

    # ------------------------------------------------------------------
    # Lazy initializers
    # ------------------------------------------------------------------

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = get_embedding_model(self._embedding_model)
        return self._embeddings

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm(
                model_name=self._groq_model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                api_key=self._groq_api_key,
            )
        return self._llm

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(
        self,
        sources: List[str],
        clear_existing: bool = False,
    ) -> None:
        """
        Load documents → chunk → embed → store in ChromaDB.

        Args:
            sources:        List of file or directory paths.
            clear_existing: If True, wipe the existing collection before ingesting.
        """
        console.rule("[bold blue]RAG Ingestion Pipeline[/bold blue]")

        # 1. Load
        console.print("\n[bold]Step 1/3 — Loading documents[/bold]")
        raw_docs = load_documents(sources)
        if not raw_docs:
            console.print("[red]No documents loaded. Aborting ingestion.[/red]")
            return

        # 2. Chunk
        console.print("\n[bold]Step 2/3 — Chunking[/bold]")
        chunks = chunk_documents(raw_docs, self.chunk_size, self.chunk_overlap)

        # 3. Embed & store
        console.print("\n[bold]Step 3/3 — Embedding & storing[/bold]")
        if clear_existing:
            from rag.vector_store import clear_vector_store
            try:
                clear_vector_store(
                    self.persist_directory,
                    self.collection_name,
                    self.embeddings,
                )
            except FileNotFoundError:
                pass  # Nothing to clear yet

        self._vectordb = build_vector_store(
            chunks,
            self.embeddings,
            self.persist_directory,
            self.collection_name,
        )
        self._qa_chain = None  # reset so it rebuilds with new store
        console.print("\n[bold green]✓ Ingestion complete![/bold green]")

    # ------------------------------------------------------------------
    # Load existing store
    # ------------------------------------------------------------------

    def load_existing_store(self) -> None:
        """Load a previously persisted ChromaDB collection (skip ingestion)."""
        self._vectordb = load_vector_store(
            self.embeddings,
            self.persist_directory,
            self.collection_name,
        )
        self._qa_chain = None

    # ------------------------------------------------------------------
    # QA chain
    # ------------------------------------------------------------------

    def _build_qa_chain(self) -> RetrievalQA:
        if self._vectordb is None:
            raise RuntimeError(
                "Vector store is not initialised. "
                "Call ingest() or load_existing_store() first."
            )

        retriever = get_retriever(
            self._vectordb,
            k=self.retrieval_k,
            search_type=self.search_type,
        )

        chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": RAG_PROMPT},
        )
        return chain

    @property
    def qa_chain(self) -> RetrievalQA:
        if self._qa_chain is None:
            self._qa_chain = self._build_qa_chain()
        return self._qa_chain

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        show_sources: bool = True,
    ) -> Dict[str, Any]:
        """
        Ask a question and get an answer grounded in the loaded documents.

        Args:
            question:     Natural language question.
            show_sources: Print source document snippets to the console.

        Returns:
            Dict with keys:
              - "result"           : answer string
              - "source_documents" : list of Document objects used as context
        """
        console.print(f"\n[bold cyan]Q:[/bold cyan] {question}")

        response = self.qa_chain.invoke({"query": question})
        answer   = response["result"]
        sources  = response.get("source_documents", [])

        console.print(f"\n[bold green]A:[/bold green] {answer}")

        if show_sources and sources:
            console.print("\n[dim]─── Sources ───[/dim]")
            seen = set()
            for doc in sources:
                fname = doc.metadata.get("file_name", "unknown")
                page  = doc.metadata.get("page", "")
                key   = f"{fname}:{page}"
                if key not in seen:
                    seen.add(key)
                    loc = f"  page {page}" if page != "" else ""
                    console.print(f"  [dim]• {fname}{loc}[/dim]")

        return response

    # ------------------------------------------------------------------
    # Stats / info
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Return collection statistics."""
        return get_collection_stats(
            self.persist_directory,
            self.collection_name,
            self.embeddings,
        )

    def update_model(
        self,
        groq_model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        """
        Hot-swap the Groq model without re-ingesting documents.

        Args:
            groq_model:  New Groq model ID.
            temperature: New temperature value.
            max_tokens:  New max tokens value.
        """
        if groq_model:
            self._groq_model = groq_model
        if temperature is not None:
            self._temperature = temperature
        if max_tokens is not None:
            self._max_tokens = max_tokens

        # Force recreation on next access
        self._llm      = None
        self._qa_chain = None

        console.print(
            f"[yellow]Model updated:[/yellow] {self._groq_model}  "
            f"temperature={self._temperature}  max_tokens={self._max_tokens}"
        )
