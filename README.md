# 🔍 RAG Pipeline with Groq LLM

A complete, production-ready **Retrieval-Augmented Generation (RAG)** pipeline that lets you chat with your documents using **Groq's ultra-fast LLM inference**. Ingest any combination of PDFs, Word documents, CSVs, PowerPoints, and more — then query them in natural language via a simple CLI or Python API.

---

## ✨ Features

- 📄 **Multi-format document support** — PDF, DOCX, TXT, CSV, XLSX, PPTX, MD, HTML
- ⚡ **Groq LLM** — blazing fast inference with Llama 3, Mixtral, and Gemma models
- 🔄 **Hot-swap models** — switch Groq models on the fly without re-ingesting documents
- 🧠 **Local embeddings** — uses `sentence-transformers` (no OpenAI key needed)
- 🗄️ **Persistent vector store** — ChromaDB stores embeddings on disk across sessions
- 💬 **Interactive chat** — multi-turn conversation loop with source citations
- 🛠️ **Fully configurable** — chunk size, overlap, retrieval count, model, temperature via `.env`
- 🐍 **Clean Python API** — use it as a library in your own projects

---

## 🏗️ Architecture

```
Documents (PDF/DOCX/TXT/CSV/...)
        │
        ▼
 Document Loader          ← detects file type automatically
        │
        ▼
  Text Chunker            ← RecursiveCharacterTextSplitter
        │
        ▼
HuggingFace Embeddings    ← sentence-transformers/all-MiniLM-L6-v2 (local)
        │
        ▼
   ChromaDB               ← persistent vector store on disk
        │
   User Query
        │
        ▼
  Similarity Search       ← top-k relevant chunks retrieved
        │
        ▼
   Groq LLM               ← Llama 3 / Mixtral / Gemma via Groq API
        │
        ▼
    Answer + Sources
```

---

## 📁 Project Structure

```
RAG/
├── .env.example            ← copy to .env and add your Groq API key
├── config.py               ← all settings in one place
├── requirements.txt
├── main.py                 ← CLI entry point
└── rag/
    ├── __init__.py
    ├── document_loader.py  ← multi-format document loading
    ├── chunker.py          ← text splitting + embedding model
    ├── vector_store.py     ← ChromaDB operations
    ├── llm.py              ← Groq LLM wrapper
    └── pipeline.py         ← RAGPipeline class (core logic)
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/your-username/rag-groq-pipeline.git
cd rag-groq-pipeline
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up your API key

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> Get a free API key at [console.groq.com](https://console.groq.com)

### 4. Ingest documents

```bash
python main.py ingest docs/manual.pdf
python main.py ingest docs/                  # entire folder
python main.py ingest book.pdf notes.txt     # multiple files
```

### 5. Ask questions

```bash
python main.py query "What is the main topic of this document?"
```

### 6. Start a chat session

```bash
python main.py chat
```

---

## 🖥️ CLI Reference

| Command | Description |
|---|---|
| `python main.py ingest <sources>` | Ingest files or folders into the vector store |
| `python main.py query "<question>"` | Ask a single question |
| `python main.py chat` | Start an interactive chat session |
| `python main.py stats` | Show vector store statistics |
| `python main.py models` | List all available Groq models |
| `python main.py clear` | Wipe the vector store collection |

### Useful flags

```bash
# Use a specific Groq model
python main.py query "Summarise chapter 1" --model mixtral-8x7b-32768

# Retrieve more context chunks
python main.py query "Explain the theory" --k 8

# Re-ingest and clear old data
python main.py ingest docs/ --clear

# Adjust chunk size
python main.py ingest docs/ --chunk-size 800 --chunk-overlap 100
```

---

## 🤖 Available Groq Models

| Model ID | Description |
|---|---|
| `llama-3.3-70b-versatile` | Best quality — default |
| `llama-3.1-8b-instant` | Fastest / lowest latency |
| `mixtral-8x7b-32768` | 32k context — best for long documents |
| `llama3-70b-8192` | Llama 3 70B with 8k context |
| `llama3-8b-8192` | Llama 3 8B with 8k context |
| `gemma2-9b-it` | Google Gemma 2 9B |
| `gemma-7b-it` | Google Gemma 7B |

Switch models without re-ingesting:

```bash
# CLI flag
python main.py chat --model mixtral-8x7b-32768

# Inside chat session
/model llama-3.1-8b-instant
```

---

## 📄 Supported Document Types

| Extension | Format |
|---|---|
| `.pdf` | PDF documents |
| `.docx` / `.doc` | Microsoft Word |
| `.txt` | Plain text |
| `.csv` | Comma-separated values |
| `.xlsx` / `.xls` | Microsoft Excel |
| `.pptx` / `.ppt` | Microsoft PowerPoint |
| `.md` | Markdown |
| `.html` / `.htm` | HTML pages |

---

## 🐍 Python API

Use the pipeline directly in your own code:

```python
from rag import RAGPipeline

# Create pipeline (all settings are optional)
rag = RAGPipeline(
    groq_model    = "mixtral-8x7b-32768",
    chunk_size    = 800,
    chunk_overlap = 150,
    retrieval_k   = 6,
    temperature   = 0.1,
)

# Ingest documents once
rag.ingest(["research_paper.pdf", "notes/", "data.csv"])

# Query
response = rag.query("What are the key findings?")
print(response["result"])

# Access source documents
for doc in response["source_documents"]:
    print(doc.metadata["file_name"], doc.page_content[:200])

# Hot-swap the model — no re-ingestion needed
rag.update_model(groq_model="llama-3.1-8b-instant")

# Later sessions — skip ingestion, load existing store
rag.load_existing_store()
rag.query("Give me a summary")
```

---

## ⚙️ Configuration

All settings live in `.env` (copy from `.env.example`):

```env
# Groq
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama-3.3-70b-versatile
TEMPERATURE=0.2
MAX_TOKENS=1024

# Embeddings (local, no API key needed)
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Chunking
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Vector store
PERSIST_DIR=chroma_db
COLLECTION_NAME=rag_collection

# Retrieval
RETRIEVAL_K=5
SEARCH_TYPE=similarity   # or "mmr" for more diverse results
```

---

## 📚 Test Documents

Free, legal documents to get started quickly:

| Source | What to download |
|---|---|
| [gutenberg.org](https://www.gutenberg.org) | Classic books as `.txt` |
| [arxiv.org](https://arxiv.org) | Research papers as `.pdf` |
| [deeplearningbook.org](https://www.deeplearningbook.org) | Deep Learning book |
| [fleuret.org/public/lbdl.pdf](https://fleuret.org/public/lbdl.pdf) | The Little Book of Deep Learning |

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| LLM | [Groq](https://groq.com) via `langchain-groq` |
| Orchestration | [LangChain](https://langchain.com) |
| Embeddings | [sentence-transformers](https://sbert.net) (local) |
| Vector Store | [ChromaDB](https://trychroma.com) |
| Document Loading | LangChain Community + Unstructured |
| CLI | [Click](https://click.palletsprojects.com) + [Rich](https://rich.readthedocs.io) |

---

## 🔒 Security

- Your `.env` file (containing the API key) is excluded from git via `.gitignore`
- Only `.env.example` (with no real secrets) is committed
- The vector store (`chroma_db/`) is also excluded — regenerate it locally with `ingest`

---

## 📜 License

MIT License — free to use, modify, and distribute.

---

## 🙌 Contributing

Pull requests are welcome. For major changes, open an issue first to discuss what you'd like to change.
