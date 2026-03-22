# PrivateDocs AI — Detailed Architecture & Concepts

> A 100% local Retrieval-Augmented Generation (RAG) system.
> All inference, embedding, and storage runs on your Mac — no cloud, no data leakage.

---

## Table of Contents

1. [High-Level System Architecture](#1-high-level-system-architecture)
2. [Ingestion Pipeline (Document → Vector Store)](#2-ingestion-pipeline)
3. [RAG Query Pipeline (Question → Answer)](#3-rag-query-pipeline)
4. [Module Dependency Map](#4-module-dependency-map)
5. [Core AI Concepts Explained](#5-core-ai-concepts-explained)
   - 5.1 [What Is an Embedding / Vector?](#51-what-is-an-embedding--vector)
   - 5.2 [What Is a Vector Database?](#52-what-is-a-vector-database)
   - 5.3 [ChromaDB In Depth](#53-chromadb-in-depth)
   - 5.4 [Cosine Similarity](#54-cosine-similarity)
   - 5.5 [HNSW — The Index That Makes Search Fast](#55-hnsw--the-index-that-makes-search-fast)
   - 5.6 [What Is RAG?](#56-what-is-rag)
   - 5.7 [Why RAG Instead of Fine-Tuning?](#57-why-rag-instead-of-fine-tuning)
   - 5.8 [Chunking Strategy](#58-chunking-strategy)
   - 5.9 [The Role of the LLM](#59-the-role-of-the-llm)
   - 5.10 [Prompt Engineering & Hallucination Prevention](#510-prompt-engineering--hallucination-prevention)
6. [Data Flow — Numbers and Dimensions](#6-data-flow--numbers-and-dimensions)
7. [Storage Layout on Disk](#7-storage-layout-on-disk)

---

## 1. High-Level System Architecture

```
===================================================================================
                     PRIVATEDOCS AI — SYSTEM ARCHITECTURE
===================================================================================

  ┌─ USER (Browser) ──────────────────────────────────────────────────────────┐
  │  Streamlit UI  (app.py)                                                    │
  └─────────────┬────────────────────────────────────┬─────────────────────────┘
                │ upload PDF bytes                    │ question str
                ▼                                    ▼
  ╔═ INGESTION PIPELINE (ingest.py) ═══╗    ╔═ RAG QUERY PIPELINE (rag.py) ══╗
  ║                                     ║    ║                                 ║
  ║  extract_text_from_pdf()            ║    ║  get_embedding(question)        ║
  ║  pypdf · page-by-page               ║    ║  768-dim query vector           ║
  ║  list[{text, page}]                 ║    ║          │                      ║
  ║          │                          ║    ║          ▼                      ║
  ║          ▼                          ║    ║  ChromaDB.query()               ║
  ║  split_into_chunks()                ║    ║  cosine similarity · top-5      ║
  ║  500 chars · 50 char overlap        ║    ║          │                      ║
  ║  list[str]                          ║    ║          ▼                      ║
  ║          │                          ║    ║  format_context()               ║
  ║          ▼                          ║    ║  format_prompt()  (prompts.py)  ║
  ║  get_embedding()  ◄──REST /api/embed║    ║          │                      ║
  ║  nomic-embed-text                   ║    ║          ▼                      ║
  ║  list[float] × 768                  ║    ║  ollama.chat(stream=True)       ║
  ║          │                          ║    ║  llama3.1:8b                    ║
  ╚══════════╪══════════════════════════╝    ╚══════════╪══════════════════════╝
             │ ids+vectors+docs+metadata                │ token stream
             ▼                                          │
  ╔═ VECTOR STORE (db.py + ChromaDB) · ./data/ ════════╪═══════════════════════╗
  ║                                                     │                       ║
  ║   ┌─────────────────────────────┐  ┌───────────────┴──────────────────┐   ║
  ║   │  chroma.sqlite3  (SQLite)   │  │  HNSW Index  (cadab69a-.../  )   │   ║
  ║   │  chunk text + metadata      │  │  768-dim float vectors            │   ║
  ║   │  (source, page)             │  │  cosine distance · ANN search     │   ║
  ║   └─────────────────────────────┘  └──────────────────────────────────┘   ║
  ╚════════════════════════════════════════════════════════════════════════════╝
             ▲ REST /api/embed                          ▲ REST /api/embed
  ╔═ OLLAMA (local binary) ══════════════════════════════════════════════════╗
  ║   nomic-embed-text  (embedding · 768-dim)   llama3.1:8b  (8B params)    ║
  ╚═════════════════════════════════════════════════════════════════════════ ╝
                                                         │
                                               token stream ▼
                                         [User reads answer live]
```

---

## 2. Ingestion Pipeline

This pipeline runs **once per PDF** and transforms raw document bytes into searchable vectors stored permanently on disk.

```
  PDF bytes          Raw Pages           Chunks              Vectors
  (io.BytesIO)       list of             list[str]           list[float]
                     {text, page}                            768-dim each
  ┌───────────┐      ┌────────────┐      ┌──────────────┐   ┌────────────┐
  │ PDF bytes │─────►│  pypdf     │─────►│ sliding      │──►│nomic-embed │
  │ io.BytesIO│      │ PdfReader  │      │ window       │   │-text via   │
  └───────────┘      │ page-by-   │      │ 500 chars    │   │ Ollama     │
                     │ page       │      │ 50 overlap   │   │            │
                     └────────────┘      └──────────────┘   └─────┬──────┘
                                                                   │
                                                     chunks + vectors
                                                                   ▼
                                                    ┌─────────────────────┐
                                                    │  ChromaDB           │
                                                    │  collection         │
                                                    │  'private_docs'     │
                                                    │  (persisted to      │
                                                    │   ./data/ on disk)  │
                                                    └─────────────────────┘
```

### Step-by-step breakdown

| Step           | Function                            | What Happens                                                                                                          | Output                             |
| -------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| **1. Extract** | `extract_text_from_pdf()`           | `pypdf.PdfReader` visits every page. Pages without text (e.g. scanned images) are skipped.                            | `list[{"text": str, "page": int}]` |
| **2. Chunk**   | `split_into_chunks()`               | Sliding-window splits each page's text into 500-char windows with 50-char overlap. Step size = 450 chars.             | `list[str]` of chunks              |
| **3. Embed**   | `get_embedding()`                   | Each chunk string is sent to `nomic-embed-text` via the Ollama REST API. It returns a 768-dimensional float vector.   | `list[float]` of length 768        |
| **4. Store**   | `ingest_pdf()` → `collection.add()` | Vectors, raw text, and metadata (`source`, `page`) are batch-inserted into ChromaDB.                                  | Persisted to `./data/` on disk     |
| **5. Dedup**   | `is_already_ingested()`             | Before step 1, ChromaDB metadata is filtered by `source == filename`. If any chunk exists, the whole file is skipped. | `True`/`False`                     |

---

## 3. RAG Query Pipeline

This pipeline runs **on every user question** and produces a grounded answer from retrieved document chunks.

```
   User        app.py        rag.py     Ollama/embed  ChromaDB   prompts.py  Ollama/LLM
    │            │              │             │            │           │           │
    │─question──►│              │             │            │           │           │
    │            │─answer_q()──►│             │            │           │           │
    │            │              │─embed(q)───►│            │           │           │
    │            │              │◄─768-vec────┤            │           │           │
    │            │              │─query(vec, n=5)─────────►│           │           │
    │            │              │◄─top-5 chunks────────────┤           │           │
    │            │              │  (text+metadata+distance)│           │           │
    │            │              │─format_context(chunks)──────────────►│           │
    │            │              │◄─formatted excerpt block─────────────┤           │
    │            │              │─format_prompt(ctx, q)───────────────►│           │
    │            │              │◄─full user-turn message──────────────┤           │
    │            │              │─chat(sys+user, stream=True)──────────────────────►│
    │            │              │◄─token ─────────────────────────────────────────┤│
    │◄─token─────┤◄─yield token─┤  (repeats until answer complete)                ││
    │            │              │◄─token ─────────────────────────────────────────┤│
    │◄─token─────┤◄─yield token─┤                                                  │
    │            │              │                                                   │
    │            │─store msg + sources in session_state                             │
    │            │  (chat history persists across Streamlit re-runs)                │
```

---

## 4. Module Dependency Map

```
             ┌──────────────────────────────────────────────────┐
             │                   app.py                         │
             │               (Streamlit UI)                     │
             └────────┬─────────────────┬──────────┬───────────┘
                      │                 │          │
            ingest_pdf()    answer_question()    get_collection()
                      │                 │        reset_collection()
                      ▼                 ▼          │
           ┌─────────────────┐  ┌─────────────────┤
           │   ingest.py     │  │    rag.py        │
           │  PDF ingestion  │  │  RAG pipeline    │
           └────────┬────────┘  └──────┬────┬──────┘
                    │                  │    │
   get_collection() │    get_collection()   │  get_embedding()      format_context()
   is_already_      │                  │   └────────────────────►  format_prompt()
   ingested()       │                  │       (from ingest.py)    SYSTEM_PROMPT
                    └──────────────────┤                         ┌──────────────────┐
                                       ▼                         │   prompts.py     │
             ┌─────────────────────────────────────────┐         │  Prompt templates│
             │                db.py                    │         └──────────────────┘
             │           ChromaDB manager              │
             │  PersistentClient · get_collection()    │
             │  get_or_create · reset · is_ingested    │
             └─────────────────────┬───────────────────┘
                                   │ PersistentClient(path="./data")
                                   ▼
                        ┌────────────────────┐
                        │      ./data/        │
                        │  chroma.sqlite3     │
                        │  (text + metadata)  │
                        │  HNSW index files   │
                        │  (vectors)          │
                        └────────────────────┘
```

---

## 5. Core AI Concepts Explained

### 5.1 What Is an Embedding / Vector?

An **embedding** is the process of converting any piece of content (text, image, audio) into a list of numbers — a **vector** — that lives in a high-dimensional geometric space. Items that are _semantically similar_ end up **geometrically close** to each other in that space.

**Intuition:**

Imagine a 2D map where words are placed by meaning:

- "cat", "dog", "pet" → clustered near each other
- "car", "vehicle", "truck" → clustered together, far from the animal cluster
- "king" − "man" + "woman" ≈ "queen" → arithmetic works in embedding space

In this project, `nomic-embed-text` maps every chunk of text to a vector in **768 dimensions** (768 numbers). The model was trained so that sentences with similar meaning get similar vectors.

```
"What is the refund policy?"  → [0.023, -0.445, 0.881, ..., 0.112]  (768 floats)
"How do I return a product?"  → [0.031, -0.441, 0.874, ..., 0.108]  ← very close!
"The cat sat on the mat."     → [-0.71,  0.203, -0.54, ..., 0.334]  ← far away
```

**Why 768 dimensions?**
`nomic-embed-text` uses a transformer model (like BERT) that was trained with a specific hidden dimension of 768. More dimensions = finer-grained meaning discrimination, but also more storage and compute.

**The critical rule:**
Document chunks and user queries **must** be embedded with the **same model**. If you mix models, vectors live in different geometric spaces and similarity scores become meaningless.

---

### 5.2 What Is a Vector Database?

A traditional relational database stores structured rows. A vector database stores **high-dimensional vectors** and its primary native query is:

> "Find me the N stored vectors that are most similar to this query vector."

This is called **Approximate Nearest Neighbour (ANN) search**. Doing exact nearest-neighbour search over millions of 768-dim vectors by brute force would require comparing billions of floating-point numbers — too slow for interactive use. ANN trades a tiny bit of recall accuracy for orders-of-magnitude speedup.

**ChromaDB** is such a vector database. It combines:

- A **vector index** (HNSW) for fast similarity search
- A **document store** (SQLite) for the raw text and metadata
- A Python-first API that handles both together

---

### 5.3 ChromaDB In Depth

```
ChromaDB PersistentClient
│
└── Collection: "private_docs"
    │   metadata: {hnsw:space: "cosine"}
    │
    ├── id: "uuid-1"
    │   ├── embedding: [0.023, -0.445, ..., 0.112]   ← 768 floats
    │   ├── document:  "The refund policy states..."  ← raw chunk text
    │   └── metadata:  {source: "policy.pdf", page: 3}
    │
    ├── id: "uuid-2"
    │   ├── embedding: [...]
    │   ├── document:  "Returns must be initiated within..."
    │   └── metadata:  {source: "policy.pdf", page: 3}
    │
    └── ... (one entry per chunk)
```

**Key ChromaDB design decisions in this project:**

| Decision                                              | Explanation                                                                                 |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `PersistentClient(path="./data")`                     | Writes to disk so embeddings survive app restarts. No re-ingestion needed.                  |
| `hnsw:space = "cosine"`                               | Tells the HNSW index to use cosine distance, correct for text embeddings.                   |
| `get_or_create_collection()`                          | Idempotent — safe to call on every app startup.                                             |
| Module-level singletons (`_client`, `_collection`)    | Prevents creating a new DB connection on every Streamlit re-run (critical for performance). |
| `collection.get(where={"source": filename}, limit=1)` | Metadata filter for deduplication — only fetches 1 match, very fast.                        |

**On disk, ChromaDB stores two things in `./data/`:**

1. `chroma.sqlite3` — SQLite database containing chunk text, metadata, and collection configuration.
2. `cadab69a-.../` — A binary directory containing the serialised HNSW graph (the actual vector index).

---

### 5.4 Cosine Similarity

Cosine similarity measures the **angle** between two vectors, ignoring their magnitude (length). It answers: _"Do these two vectors point in the same direction?"_

$$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \cdot \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum A_i^2} \cdot \sqrt{\sum B_i^2}}$$

**Output range:**

- `1.0` → vectors point in exactly the same direction → **identical meaning**
- `0.0` → vectors are orthogonal → **unrelated**
- `-1.0` → vectors point in opposite directions → **opposite meaning**

**ChromaDB reports cosine _distance_**, which is `1 - cosine_similarity`, so:

- `distance = 0` → perfect match
- `distance = 2` → worst possible match

The code in `rag.py` converts back to a friendlier score:

```python
# distance ∈ [0, 2]  →  similarity ∈ [0, 1]
similarity = round(1.0 - distance / 2.0, 4)
```

**Why cosine and not Euclidean distance?**
Euclidean distance is sensitive to vector magnitude. Two chunks could have nearly identical meaning but produce vectors of very different lengths (e.g. a short vs. long passage). Cosine similarity ignores magnitude and compares _direction_ only — exactly what we need for semantic comparison.

---

### 5.5 HNSW — The Index That Makes Search Fast

**HNSW (Hierarchical Navigable Small World)** is the state-of-the-art approximate nearest-neighbour (ANN) algorithm. It builds a multi-layer graph where:

- **Layer 0** (bottom) contains all vectors, densely connected to nearby neighbours.
- **Layer 1** contains a random subset of vectors with longer-range connections.
- **Layer 2** (top) contains even fewer vectors with very long-range connections.

```
Layer 2 (few, long hops):     A ─────────────────── G
Layer 1 (medium):             A ──── C ──── E ─── G
Layer 0 (all, short hops):    A─B─C─D─E─F─G─H─I
```

**Search process:**

1. Start at the entry point in the top layer.
2. Greedily hop to the neighbour that is closest to the query.
3. Drop down one layer and repeat.
4. In Layer 0, explore the neighbourhood exhaustively.

This gives **O(log N) average search time** instead of O(N) for brute force, while maintaining high recall (>95% accuracy on typical workloads). For 10,000 stored chunks, HNSW finds the top-5 in milliseconds.

ChromaDB bundles `hnswlib` — a C++ implementation — so HNSW operations are extremely fast even on Apple Silicon without a GPU.

---

### 5.6 What Is RAG?

**Retrieval-Augmented Generation (RAG)** is an architecture pattern that combines:

1. **Retrieval**: Search a knowledge base (your documents) for passages relevant to a question.
2. **Augmented**: Feed those retrieved passages as extra context to an LLM.
3. **Generation**: The LLM generates an answer _grounded in that retrieved context_.

```
Without RAG:
  User: "What is our refund policy?"
  LLM (from training): "I don't know / makes something up"

With RAG:
  1. Retrieve: Find "Refunds are processed within 14 days..." from your PDF
  2. Augment:  Include that excerpt in the LLM's prompt
  3. Generate: LLM answers: "According to your policy document, refunds take 14 days..."
```

**Why RAG solves the problem of private/recent knowledge:**

LLMs are trained on public internet data up to a cutoff date. They have no knowledge of:

- Your internal company documents
- Recent events after their training cutoff
- Proprietary or confidential information

RAG "injects" this knowledge at query time without ever retraining the model.

---

### 5.7 Why RAG Instead of Fine-Tuning?

| Approach               | Cost                  | Data Privacy               | Updateable               | Accuracy                  |
| ---------------------- | --------------------- | -------------------------- | ------------------------ | ------------------------- |
| **Fine-tuning**        | Very high (GPU hours) | Risk (data leaves machine) | Must retrain             | Good for style            |
| **RAG** (this project) | Low (just embedding)  | Excellent (all local)      | Instant (just re-ingest) | Excellent for facts       |
| **Prompt stuffing**    | Medium                | Good                       | Instant                  | Limited by context window |

RAG is the practical choice for document Q&A because:

- Documents can be updated without retraining
- The LLM can cite exact source passages
- No GPU needed for the indexing step (only embedding, which is fast)
- Works with arbitrarily large document sets

---

### 5.8 Chunking Strategy

LLMs have a **context window limit** (max tokens they can process at once). Even if they didn't, passing an entire 200-page PDF to the LLM for every question would be extremely slow and expensive.

Chunking solves this by breaking documents into **small, focused passages** that can be individually retrieved and assembled.

**Sliding-window chunking (this project):**

```
Original text (20 chars):   "Hello World This Is A Test"
chunk_size = 10, overlap = 2

Chunk 1: "Hello Worl"   (chars 0–9)
Chunk 2: "orld This "   (chars 8–17)   ← starts 2 chars back from end of chunk 1
Chunk 3: "s Is A Tes"   (chars 16–25)
Chunk 4: "est"          (chars 24–26)
```

**Why overlap?**
A sentence can straddle a chunk boundary. Without overlap, that sentence gets split between two chunks and appears incomplete in both. The 50-char overlap ensures every sentence appears complete in at least one chunk.

**Configuration in this project:**

```python
CHUNK_SIZE = 500    # ~3–5 sentences
CHUNK_OVERLAP = 50  # ~one short sentence preserved across boundary
```

500 characters is a good balance:

- Small enough that each chunk is focused on a specific topic → better retrieval precision
- Large enough to contain complete thoughts → the LLM gets useful context

---

### 5.9 The Role of the LLM

The LLM (`llama3.1:8b`) in this project does **not** search documents. It is purely the **reasoning and language generation** component. Its job is:

1. Read the retrieved document excerpts (provided in the prompt)
2. Read the user's question
3. Synthesize a coherent, accurate answer from those excerpts
4. Express it in natural, clear language

The 8B (8 billion) parameter version of Llama 3.1 is specifically chosen because:

- It runs well on Apple M1 with 8–16 GB RAM (via Ollama's 4-bit quantisation)
- It has strong instruction-following capability (respects the system prompt)
- It produces fluent, coherent answers
- It's fast enough for interactive use (~15–30 tokens/sec on M1)

**Token streaming** (`stream=True`) is used so the UI can render tokens as they are generated — this creates the familiar "typewriter" effect and feels much more responsive than waiting for the full answer.

---

### 5.10 Prompt Engineering & Hallucination Prevention

**Hallucination** is when an LLM generates confident-sounding but false information from its training data rather than from the provided context.

This project prevents hallucination through **strict prompt engineering**:

**System Prompt (the "contract" with the LLM):**

```
You are a helpful, precise assistant that answers questions strictly
based on the document excerpts provided to you.

- Only use information from the provided context.
- If the context does not contain enough information, respond with:
  "I don't know based on the provided documents."
- Never make up facts or use knowledge outside the given context.
```

**User Prompt (the actual query):**

```
Use the following document excerpts to answer the question below.

Context:
[Excerpt 1 — Source: policy.pdf, Page: 3]
The refund policy states that...

---

[Excerpt 2 — Source: policy.pdf, Page: 5]
Processing times typically...

Question: What is the refund timeline?

Answer:
```

By separating `system` and `user` roles and explicitly labelling each excerpt with its source and page, the LLM:

- Knows exactly what it is allowed to reference
- Can cite specific sources in its answer
- Is constrained from reaching into its parametric (training) memory

---

## 6. Data Flow — Numbers and Dimensions

```
PDF (e.g. 10 pages, ~50,000 characters)
  │
  │ pypdf extraction
  ▼
~50,000 characters of text across 10 pages
  │
  │ sliding window (500 chars, 50 overlap, step=450)
  ▼
~111 chunks  (50000 / 450 ≈ 111)
  │
  │ nomic-embed-text  (one API call per chunk)
  ▼
111 × [768 floats]  =  ~342 KB of vector data (float32)
  │
  │ ChromaDB batch insert
  ▼
Stored in HNSW index + SQLite

At query time:
  User question (~10 words)
    │ embed
    ▼
  [768 floats]  ←  single vector
    │ HNSW ANN search
    ▼
  Top 5 chunks  (~2,500 characters of context)
    │ format + LLM
    ▼
  ~150–300 word answer (streamed token by token)
```

---

## 7. Storage Layout on Disk

```
./data/
│
├── chroma.sqlite3
│   ├── Table: collections        ← collection name, config, distance metric
│   ├── Table: embeddings         ← chunk text, metadata JSON
│   └── Table: embedding_fulltext ← full-text search fallback
│
└── cadab69a-ec2f-476b-89a0-2b14621ee7cd/
    ├── header.bin     ← HNSW graph metadata (dimension, distance, max_elements)
    ├── data_level0.bin ← Layer 0 of the HNSW graph (all vectors + neighbour lists)
    ├── length.bin     ← per-vector metadata lengths
    └── link_lists.bin ← upper-layer HNSW graph (long-range connections)
```

The UUID directory name (`cadab69a-...`) is ChromaDB's internal identifier for the `private_docs` collection. All four binary files together form the **HNSW index** that enables fast similarity search without loading all vectors into memory.

---

## Summary

```
PrivateDocs AI
│
├── Ingestion
│   ├── pypdf text extraction
│   ├── Sliding-window chunking
│   │   ├── 500 chars per chunk
│   │   └── 50 char overlap
│   ├── nomic-embed-text
│   │   ├── 768-dim vectors
│   │   └── Ollama REST API
│   └── ChromaDB insert
│       ├── SQLite for text
│       └── HNSW for vectors
│
├── Query / RAG
│   ├── Embed user question
│   │   └── Same model = same vector space
│   ├── Cosine similarity search
│   │   ├── HNSW ANN algorithm
│   │   └── Top-5 chunks returned
│   ├── Prompt engineering
│   │   ├── System prompt = guardrails
│   │   └── Context + question injected
│   └── llama3.1:8b generation
│       ├── Token-by-token streaming
│       └── Source citations in answer
│
└── Key Concepts
    ├── RAG
    │   ├── No fine-tuning needed
    │   ├── Factual grounding in docs
    │   └── Hallucination prevention
    ├── Vectors (Embeddings)
    │   ├── Semantic meaning as numbers
    │   ├── 768 dimensions per chunk
    │   └── Geometric similarity search
    └── ChromaDB
        ├── Persistent on-disk storage
        ├── HNSW index (fast ANN)
        └── Cosine distance metric
```
