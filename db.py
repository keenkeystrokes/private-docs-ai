# =============================================================================
# db.py
#
# Manages the ChromaDB persistent vector database.
#
# ChromaDB stores document chunk embeddings on disk so they survive app
# restarts — no need to re-ingest PDFs every time you launch the app.
#
# Design decisions:
#   - Module-level singletons for the client and collection avoid re-creating
#     expensive objects on every function call (critical for M1 performance).
#   - Cosine similarity is used because it works best for semantic text search.
#   - The data directory is created automatically if it doesn't exist.
# =============================================================================

from __future__ import annotations

import os
import chromadb


# ── Configuration ──────────────────────────────────────────────────────────────

# Where ChromaDB will persist its data files (SQLite + HNSW index)
DATA_DIR = "./data"

# Name of the collection inside ChromaDB that holds our document chunks
COLLECTION_NAME = "private_docs"


# ── Singletons ─────────────────────────────────────────────────────────────────
# Initialised once at first use and reused for the entire app lifetime.
# Using None as the "uninitialised" sentinel keeps the module importable
# without immediately connecting to the DB.

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None


# ── Client ─────────────────────────────────────────────────────────────────────

def get_client() -> chromadb.ClientAPI:
    """
    Return a singleton ChromaDB PersistentClient.

    PersistentClient writes all data to DATA_DIR so embeddings survive
    between app restarts. The directory is created if it doesn't exist.

    Returns:
        A ChromaDB client instance (reused after first call).
    """
    global _client

    if _client is None:
        # Ensure the storage directory exists before ChromaDB tries to use it
        os.makedirs(DATA_DIR, exist_ok=True)

        # PersistentClient is the recommended way to get on-disk storage in
        # chromadb >= 0.4.x (replaces the old Settings-based approach)
        _client = chromadb.PersistentClient(path=DATA_DIR)

    return _client


# ── Collection ─────────────────────────────────────────────────────────────────

def get_collection() -> chromadb.Collection:
    """
    Return a singleton ChromaDB collection for document chunks.

    Creates the collection on first call if it doesn't already exist.

    The collection is configured with cosine distance (hnsw:space = "cosine")
    which is the standard metric for comparing semantic text embeddings.
    Distance of 0 means identical, 2 means completely opposite.

    Returns:
        A ChromaDB Collection object (reused after first call).
    """
    global _collection

    if _collection is None:
        client = get_client()

        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                # Use cosine distance for semantic similarity search
                "hnsw:space": "cosine"
            },
        )

    return _collection


# ── Reset ──────────────────────────────────────────────────────────────────────

def reset_collection() -> chromadb.Collection:
    """
    Delete the existing collection and create a fresh empty one.

    Called when the user clicks "Reset DB" in the UI — wipes all stored
    embeddings so documents can be re-ingested from scratch.

    Returns:
        The newly created (empty) ChromaDB Collection.
    """
    global _collection

    client = get_client()

    # Attempt to delete — silently ignore if it doesn't exist yet
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass  # Collection may not have been created yet — that's fine

    # Clear the cached singleton so get_collection() re-creates it
    _collection = None

    return get_collection()


# ── Helpers ────────────────────────────────────────────────────────────────────

def is_already_ingested(filename: str) -> bool:
    """
    Check whether a PDF has already been indexed in the vector store.

    Uses ChromaDB's metadata filtering to look for any chunk whose
    "source" metadata field matches the given filename.  This prevents
    duplicate chunks if the user uploads the same file more than once.

    Args:
        filename: The original filename of the PDF (e.g. "report.pdf").

    Returns:
        True  — if at least one chunk from this file exists in the DB.
        False — if the file has not been ingested yet.
    """
    collection = get_collection()

    # collection.get() with a where-filter retrieves matching documents.
    # limit=1 means we stop as soon as we find a single match — fast.
    results = collection.get(
        where={"source": filename},
        limit=1,
    )

    return len(results["ids"]) > 0
