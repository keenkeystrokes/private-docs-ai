# =============================================================================
# rag.py
#
# Implements the Retrieval-Augmented Generation (RAG) pipeline:
#
#   User question
#        │
#        ▼
#   get_embedding()               ← embed query with nomic-embed-text
#        │
#        ▼
#   ChromaDB.query()              ← cosine similarity search → top-k chunks
#        │
#        ▼
#   format_context() + format_prompt()   ← build structured LLM prompt
#        │
#        ▼
#   ollama.chat(stream=True)      ← stream answer tokens from llama3.1:8b
#        │
#        ▼
#   Streamlit UI                  ← renders tokens live via st.write_stream()
#
# The strict system prompt (prompts.py) prevents the model from using
# knowledge outside the retrieved document chunks — no hallucinations.
# =============================================================================

from __future__ import annotations

from typing import Generator

import ollama

from db import get_collection
from ingest import get_embedding
from prompts import SYSTEM_PROMPT, format_context, format_prompt


# ── Configuration ──────────────────────────────────────────────────────────────

# Local Ollama model used for answer generation.
# llama3.1:8b is a good balance of quality and speed on M1 (8 GB parameter model).
LLM_MODEL = "llama3.1:8b"

# Number of document chunks to retrieve per query.
# 3–5 gives enough context without bloating the prompt or slowing down the LLM.
TOP_K = 5


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve_relevant_chunks(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Find the most semantically similar document chunks for a user query.

    Process:
      1. Embed the query using the same model used during document ingestion.
         (Query and document vectors must live in the same embedding space.)
      2. Ask ChromaDB to return the nearest `top_k` vectors by cosine distance.
      3. Package results into a consistent dict structure for downstream use.

    Args:
        query:  The user's natural-language question.
        top_k:  Maximum number of chunks to retrieve (default: TOP_K = 5).

    Returns:
        List of dicts, one per retrieved chunk:
          {
            "text":     str,   ← the raw chunk text
            "metadata": dict,  ← {"source": filename, "page": page_number}
            "score":    float, ← similarity score in [0, 1]; 1 = perfect match
          }
        Returns an empty list if the database is empty.
    """
    collection = get_collection()

    # Guard: ChromaDB raises an error if you request more results than exist
    doc_count = collection.count()
    if doc_count == 0:
        return []

    # ── Embed the query ───────────────────────────────────────────────────
    # Must use the same embedding model as during ingestion (nomic-embed-text)
    query_embedding = get_embedding(query)

    # ── Query ChromaDB ────────────────────────────────────────────────────
    # n_results is capped at the number of stored chunks to avoid errors
    n_results = min(top_k, doc_count)

    results = collection.query(
        query_embeddings=[query_embedding],  # Wrapped in a list (batch API)
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    # Empty or malformed response — bail out gracefully
    if not results or not results.get("documents"):
        return []

    # ── Package results ───────────────────────────────────────────────────
    # ChromaDB returns lists-of-lists (one inner list per query in the batch).
    # We only send one query at a time, so we always take index [0].
    chunks: list[dict] = []

    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # ChromaDB's cosine distance is in [0, 2]:
        #   0 → vectors are identical (perfect match)
        #   2 → vectors point in opposite directions (completely unrelated)
        # Convert to a similarity score in [0, 1] for human-readable display.
        similarity = round(1.0 - distance / 2.0, 4)

        chunks.append({
            "text":     doc,
            "metadata": meta,
            "score":    similarity,
        })

    return chunks


# ── Generation ─────────────────────────────────────────────────────────────────

def generate_answer_stream(
    question: str,
    chunks: list[dict],
) -> Generator[str, None, None]:
    """
    Stream an LLM-generated answer grounded in the retrieved document chunks.

    Uses Ollama's streaming API so tokens are yielded one at a time as the
    model produces them.  Streamlit's st.write_stream() renders these live,
    giving a responsive typewriter-style experience even for long answers.

    The strict system prompt (SYSTEM_PROMPT) prevents the model from using
    knowledge that isn't in the retrieved chunks.

    Args:
        question: The user's natural-language question.
        chunks:   List of retrieved chunk dicts from retrieve_relevant_chunks().

    Yields:
        Individual string tokens from the LLM (word pieces or punctuation).
        The caller concatenates them to build the full answer.
    """
    # ── Edge case: no relevant chunks found ───────────────────────────────
    # This happens when the DB is empty or the query has zero similarity with
    # any stored chunk.  Return a safe fallback immediately.
    if not chunks:
        yield (
            "I don't know based on the provided documents. "
            "No relevant context was found for your question."
        )
        return

    # ── Build the prompt ──────────────────────────────────────────────────
    context = format_context(chunks)        # Label and join all retrieved excerpts
    prompt  = format_prompt(context, question)  # Wrap context + question

    # ── Call Ollama with streaming ────────────────────────────────────────
    stream = ollama.chat(
        model=LLM_MODEL,
        messages=[
            # System role enforces the "only use context" constraint
            {"role": "system", "content": SYSTEM_PROMPT},
            # User role contains the formatted context + question
            {"role": "user",   "content": prompt},
        ],
        stream=True,    # Enable token-by-token streaming
    )

    # ── Yield tokens as they arrive ───────────────────────────────────────
    for chunk in stream:
        try:
            # Handle both Pydantic-model (ollama >= 0.3) and dict (older) responses
            if isinstance(chunk, dict):
                token = chunk.get("message", {}).get("content", "")
            else:
                token = chunk.message.content   # Pydantic attribute access
        except (AttributeError, KeyError):
            token = ""  # Skip malformed chunks rather than crashing

        if token:
            yield token  # Send the token to the Streamlit UI


# ── Public Interface ───────────────────────────────────────────────────────────

def answer_question(question: str) -> tuple[Generator[str, None, None], list[dict]]:
    """
    Top-level entry point for the RAG pipeline.

    Retrieves relevant document chunks then returns a streaming generator
    for the answer *and* the raw chunks for source attribution display.

    We return both together so the caller (app.py) can:
      - Display the streaming answer in the chat bubble
      - Show source references (filename + page) in an expander below

    Args:
        question: The user's natural-language question.

    Returns:
        A tuple of:
          - Generator[str] — yields answer tokens one at a time (for st.write_stream)
          - list[dict]     — retrieved chunks with metadata (for source display)
    """
    # Step 1: Semantic retrieval from ChromaDB
    chunks = retrieve_relevant_chunks(question)

    # Step 2: Return the streaming generator alongside the raw chunks.
    # NOTE: The generator is lazy — it won't call Ollama until iterated.
    return generate_answer_stream(question, chunks), chunks
