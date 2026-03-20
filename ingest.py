# =============================================================================
# ingest.py
#
# Handles the complete document ingestion pipeline:
#
#   PDF file
#     │
#     ▼
#   extract_text_from_pdf()   ← pypdf reads text page-by-page
#     │
#     ▼
#   split_into_chunks()       ← sliding-window chunking (~500 chars, 50 overlap)
#     │
#     ▼
#   get_embedding()           ← Ollama nomic-embed-text produces a dense vector
#     │
#     ▼
#   ChromaDB collection       ← vectors + text + metadata stored on disk
#
# Performance notes for M1:
#   - Small chunk size (500 chars) reduces embedding compute per call
#   - Batch inserts minimise round-trips to ChromaDB
#   - Singleton DB connection (via db.py) avoids repeated initialisation
# =============================================================================

from __future__ import annotations

import uuid

import ollama
import pypdf

from db import get_collection, is_already_ingested


# ── Configuration ──────────────────────────────────────────────────────────────

# Maximum number of characters in a single chunk.
# Smaller → more focused context, faster embeddings.
# Larger → more context per chunk but noisier retrieval.
CHUNK_SIZE = 500

# Characters shared between consecutive chunks.
# Overlap preserves sentences that straddle a chunk boundary.
CHUNK_OVERLAP = 50

# Ollama model used to generate embedding vectors.
# nomic-embed-text is small, fast, and high-quality for English text.
EMBEDDING_MODEL = "nomic-embed-text"


# ── PDF Text Extraction ────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_file) -> list[dict]:
    """
    Read a PDF and extract raw text from every page that contains readable text.

    Each returned item pairs the page's text with its 1-based page number so
    downstream metadata is accurate when presenting sources to the user.

    Args:
        pdf_file: A file-like object (e.g., io.BytesIO) pointing to a PDF.
                  Must be seekable — wrap bytes in BytesIO before passing in.

    Returns:
        List of dicts: [{"text": "...", "page": 1}, {"text": "...", "page": 2}, …]
        Pages that yield no text (e.g., scanned images without OCR) are skipped.
    """
    reader = pypdf.PdfReader(pdf_file)
    pages: list[dict] = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()

        # pypdf returns None or empty strings for non-text pages — skip them
        if not text or not text.strip():
            continue

        pages.append({
            "text": text.strip(),
            "page": page_num + 1,   # Convert 0-based index → 1-based page number
        })

    return pages


# ── Text Chunking ─────────────────────────────────────────────────────────────

def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split a long string into smaller overlapping windows.

    Uses a simple character-level sliding window:
      - Step size = chunk_size - overlap  (e.g. 500 - 50 = 450 chars/step)
      - Each chunk starts `step` characters after the previous one started
      - The last `overlap` characters of one chunk appear at the start of next

    This ensures that a sentence cut in half at a chunk boundary will still
    appear complete in the *next* chunk.

    Args:
        text:       Full text to split.
        chunk_size: Maximum characters per chunk.
        overlap:    Characters repeated between consecutive chunks.

    Returns:
        List of non-empty text strings, each at most `chunk_size` characters.

    Example (chunk_size=10, overlap=2):
        "Hello World!" → ["Hello Worl", "orld!"]
    """
    chunks: list[str] = []
    step = chunk_size - overlap   # How far to advance each iteration
    start = 0

    while start < len(text):
        chunk = text[start : start + chunk_size].strip()

        # Ignore chunks that are purely whitespace
        if chunk:
            chunks.append(chunk)

        start += step   # Slide the window forward

    return chunks


# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    """
    Generate a dense embedding vector for a text string via Ollama.

    Handles two generations of the Ollama Python client:
      - ollama >= 0.2.0 : uses ollama.embed(model, input)
                          returns EmbedResponse with .embeddings (list of lists)
      - ollama <  0.2.0 : uses ollama.embeddings(model, prompt)
                          returns dict with "embedding" key

    Both paths return a single flat list[float] representing the vector.

    Args:
        text: The text to embed. Can be a document chunk or a user query —
              both must use the same model so their vector spaces align.

    Returns:
        A list of floats (the embedding vector).

    Raises:
        RuntimeError: If both API variants fail (e.g., Ollama isn't running).
    """
    try:
        # ── Newer Ollama Python library (>= 0.2.0) ─────────────────────────
        # ollama.embed() accepts a single string or a list of strings.
        response = ollama.embed(model=EMBEDDING_MODEL, input=text)

        # The response may be a Pydantic model or a dict depending on version.
        if isinstance(response, dict):
            return response["embeddings"][0]   # dict-style access
        return response.embeddings[0]          # Pydantic attribute access

    except (AttributeError, KeyError, TypeError):
        # ── Older Ollama Python library (< 0.2.0) ──────────────────────────
        # ollama.embeddings() uses "prompt" instead of "input".
        response = ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)
        return response["embedding"]


# ── Ingestion Pipeline ─────────────────────────────────────────────────────────

def ingest_pdf(pdf_file, filename: str) -> int:
    """
    Run the full ingestion pipeline for a single uploaded PDF.

    Steps:
        1. Deduplication — skip if file was already indexed (checks DB metadata)
        2. Extract   — pull text from each page via pypdf
        3. Chunk     — split each page's text into overlapping windows
        4. Embed     — generate a vector for each chunk via Ollama
        5. Store     — batch-insert all chunks into ChromaDB

    Args:
        pdf_file: Seekable file-like object (e.g., io.BytesIO from Streamlit).
        filename: Original filename of the PDF used as metadata for citation.

    Returns:
        Number of chunks successfully stored in ChromaDB.
        Returns 0 if the file was already ingested (deduplication skip).
    """

    # ── 1. Deduplication ───────────────────────────────────────────────────
    # Prevents the same PDF from adding duplicate chunks if re-uploaded.
    if is_already_ingested(filename):
        return 0

    collection = get_collection()

    # ── 2. Extract text page by page ───────────────────────────────────────
    pages = extract_text_from_pdf(pdf_file)

    # Accumulators for a single batch insert (minimises DB round-trips)
    all_documents:  list[str]         = []
    all_embeddings: list[list[float]] = []
    all_metadatas:  list[dict]        = []
    all_ids:        list[str]         = []

    # ── 3 & 4. Chunk each page and embed each chunk ─────────────────────────
    for page_data in pages:
        chunks = split_into_chunks(page_data["text"])

        for chunk_text in chunks:
            if not chunk_text:
                continue  # Should not happen after strip(), but guard anyway

            # Embed via local Ollama — this is the most time-consuming step
            embedding = get_embedding(chunk_text)

            all_documents.append(chunk_text)
            all_embeddings.append(embedding)
            all_metadatas.append({
                "source": filename,         # Original PDF filename for citation
                "page":   page_data["page"],  # 1-based page number for citation
            })
            # ChromaDB requires a unique string ID for every document
            all_ids.append(str(uuid.uuid4()))

    # ── 5. Batch insert into ChromaDB ──────────────────────────────────────
    if all_documents:
        collection.add(
            documents=all_documents,
            embeddings=all_embeddings,
            metadatas=all_metadatas,
            ids=all_ids,
        )

    return len(all_documents)
