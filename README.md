# PrivateDocs AI

A **local-first, privacy-preserving** document Q&A system built with Streamlit, Ollama, and ChromaDB.
Upload PDFs, ask questions in natural language — all inference runs **entirely on your Mac**. No cloud APIs. No data leaves your machine.

---

## Features

| Feature              | Details                                                            |
| -------------------- | ------------------------------------------------------------------ |
| Multi-PDF upload     | Upload one or more PDFs via the browser UI                         |
| Semantic search      | ChromaDB + nomic-embed-text finds the most relevant passages       |
| Local LLM            | llama3.1:8b answers strictly from document context                 |
| Streaming            | Token-by-token streaming answer — no waiting for the full response |
| Source citations     | Every answer links back to the source filename and page number     |
| Persistent storage   | Indexed documents survive app restarts (ChromaDB on disk)          |
| Deduplication        | Re-uploading the same PDF is silently ignored                      |
| Reset                | One-click database wipe to start fresh                             |

---

## Project Structure

```
private-docs-ai/
│
├── app.py              # Streamlit UI — chat interface, file uploader, sidebar
├── rag.py              # RAG pipeline — retrieval + streaming generation
├── ingest.py           # PDF extraction, chunking, embedding, DB storage
├── db.py               # ChromaDB client + collection management
├── prompts.py          # System prompt + context/prompt formatters
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── data/               # ChromaDB persisted storage (auto-created on first run)
```

---

## Prerequisites

| Requirement              | Version       | Notes                                         |
| ------------------------ | ------------- | --------------------------------------------- |
| macOS with Apple Silicon | M1 / M2 / M3  | Tested on M1 Pro                              |
| Python                   | 3.10+         | Use `python3 --version` to check              |
| Ollama                   | Latest        | Install from [ollama.com](https://ollama.com) |

---

## Setup and Installation

### Step 1 — Install Ollama

Download and install Ollama from **[https://ollama.com/download](https://ollama.com/download)**.

Verify the installation:

```bash
ollama --version
```

### Step 2 — Pull the required models

These are one-time downloads (~5 GB total):

```bash
# Large language model for answer generation (~4.7 GB)
ollama pull llama3.1:8b

# Embedding model for semantic search (~274 MB)
ollama pull nomic-embed-text
```

Verify models are available:

```bash
ollama list
```

You should see both `llama3.1:8b` and `nomic-embed-text` listed.

### Step 3 — Create a Python virtual environment

```bash
# Navigate to the project folder
cd private-docs-ai

# Create a virtual environment named privatedocenv
python3 -m venv privatedocenv

# Activate it (macOS / Linux)
source privatedocenv/bin/activate

# Activate it (Windows)
privatedocenv\Scripts\activate
```

### Step 4 — Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note for M1/M2/M3 Macs:** All packages in `requirements.txt` publish native ARM64 wheels, so installation should be fast with no Rosetta translation needed.

---

## Running the App

### Step 1 — Start Ollama (if not already running)

Ollama runs as a background service. If you installed it via the macOS app, it starts automatically. Otherwise:

```bash
ollama serve
```

Leave this terminal running (or it runs silently in the system tray if you used the `.dmg` installer).

### Step 2 — Activate the virtual environment

```bash
source privatedocenv/bin/activate
```

### Step 3 — Launch the Streamlit app

```bash
streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`).
Open it in your browser — the app loads instantly.

---

## How to Use

1. **Upload PDFs** — Click "Browse files" in the sidebar and select one or more PDFs.req
   Each file is automatically extracted, chunked, embedded, and stored locally.

2. **Wait for indexing** — A spinner shows progress. Larger PDFs take longer because each chunk must be embedded by the local model.

3. **Ask questions** — Type a question in the chat input at the bottom of the page.

4. **Read the answer** — The answer streams in token-by-token. Click **"View Sources"** below the answer to see which document pages were used.

5. **Upload more PDFs** — Add additional documents at any time; they are merged into the same index.

6. **Clear chat** — Click **Clear Chat** in the sidebar to reset the conversation without deleting the document index.

7. **Reset everything** — Click **Reset DB** to wipe the entire vector database so you can start fresh with new documents.

---

## Architecture Overview

```
User -> Streamlit UI (app.py)
           |
           |-- Upload PDF -> ingest.py
           |                  |-- pypdf extracts text page-by-page
           |                  |-- Text split into 500-char overlapping chunks
           |                  |-- Each chunk embedded via Ollama (nomic-embed-text)
           |                  `-- Chunks + vectors stored in ChromaDB (./data/)
           |
           `-- Ask question -> rag.py
                               |-- Query embedded via Ollama (nomic-embed-text)
                               |-- ChromaDB returns top-5 similar chunks
                               |-- Chunks formatted as context (prompts.py)
                               |-- Context + question sent to llama3.1:8b via Ollama
                               `-- Answer streamed token-by-token back to UI
```

---

## Performance Tips (M1 Pro)

| Setting         | Value            | File                   | Why                                        |
| --------------- | ---------------- | ---------------------- | ------------------------------------------ |
| Chunk size      | 500 chars        | `ingest.py`            | Keeps embeddings fast; focused context     |
| Chunk overlap   | 50 chars         | `ingest.py`            | Preserves sentence continuity              |
| Top-k retrieval | 5 chunks         | `rag.py`               | Enough context without bloating the prompt |
| Embedding model | nomic-embed-text | `ingest.py` / `rag.py` | Small (274 MB), fast, high quality         |
| LLM             | llama3.1:8b (Q4) | `rag.py`               | Runs well within 8 GB unified memory       |

If you have less than 8 GB of RAM, consider switching to `llama3.2:3b` in `rag.py`:

```python
# rag.py — line ~40
LLM_MODEL = "llama3.2:3b"   # Lighter model for <8 GB RAM
```

And pull it first:

```bash
ollama pull llama3.2:3b
```

---

## Configuration Reference

All tuneable constants are at the top of each file:

| Constant          | File        | Default            | Description                  |
| ----------------- | ----------- | ------------------ | ---------------------------- |
| `CHUNK_SIZE`      | `ingest.py` | `500`              | Max characters per chunk     |
| `CHUNK_OVERLAP`   | `ingest.py` | `50`               | Overlap between chunks       |
| `EMBEDDING_MODEL` | `ingest.py` | `nomic-embed-text` | Ollama embedding model       |
| `LLM_MODEL`       | `rag.py`    | `llama3.1:8b`      | Ollama chat model            |
| `TOP_K`           | `rag.py`    | `5`                | Number of chunks to retrieve |
| `DATA_DIR`        | `db.py`     | `./data`           | ChromaDB storage path        |
| `COLLECTION_NAME` | `db.py`     | `private_docs`     | ChromaDB collection name     |

---

## Troubleshooting

### "Import ollama / chromadb could not be resolved"

Your virtual environment is not activated. Run:

```bash
source privatedocenv/bin/activate
pip install -r requirements.txt
```

### "Connection refused" or Ollama errors

Ollama is not running. Start it:

```bash
ollama serve
```

### "model not found" error

The model has not been pulled yet:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

### Slow embedding / indexing

This is normal for the first upload. Subsequent queries are fast because embeddings are cached in ChromaDB. Larger PDFs (100+ pages) can take a few minutes to index.

### PDF shows "0 chunks indexed"

The PDF may be image-based (scanned). pypdf can only extract selectable text. Use a PDF with an embedded text layer, or pre-process with OCR (e.g., `ocrmypdf`).

### Streamlit port already in use

```bash
streamlit run app.py --server.port 8502
```

---

## Tech Stack

| Component        | Library                               | Purpose               |
| ---------------- | ------------------------------------- | --------------------- |
| UI               | [Streamlit](https://streamlit.io)     | Web interface         |
| PDF Parsing      | [pypdf](https://pypdf.readthedocs.io) | Text extraction       |
| LLM & Embeddings | [Ollama](https://ollama.com)          | Local model inference |
| Vector DB        | [ChromaDB](https://www.trychroma.com) | Semantic search       |

---

## What This App Does NOT Do

- Send any data to external servers
- Use any paid API (OpenAI, Anthropic, Cohere, etc.)
- Store data in the cloud
- Require Docker or any containerisation
- Answer questions from outside the uploaded documents

---

## License

MIT — free to use, modify, and distribute.
