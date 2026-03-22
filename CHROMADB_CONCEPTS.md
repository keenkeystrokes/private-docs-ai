# ChromaDB Concepts for This Project

This guide explains the core ChromaDB ideas used in this repository, especially the ones you see in [db.py](/Users/vijay/Documents/code/private-docs-ai/db.py) and [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py).

The goal is to make ChromaDB feel less like a black box and more like a normal storage system for semantic search.

---

## 1. What ChromaDB Is

ChromaDB is a **vector database**.

A normal database is good at queries like:

- "Find the row where `id = 42`"
- "Find all PDFs uploaded on March 1"
- "Find all records where `source = report.pdf`"

A vector database is designed for a different kind of question:

- "Find the chunks whose meaning is most similar to this question"

Instead of searching only with exact text matches, ChromaDB compares **embeddings**, which are lists of numbers that represent semantic meaning.

In this project:

- a PDF is split into chunks
- each chunk is converted into an embedding vector
- the chunk text, embedding, metadata, and ID are stored in ChromaDB
- when the user asks a question, the question is also embedded
- ChromaDB returns the most similar chunks

That is the retrieval part of RAG.

---

## 2. Why ChromaDB Exists in This App

This app is not trying to store full business data in ChromaDB.

It uses ChromaDB for one focused job:

- store document chunks
- store their embeddings
- retrieve the most relevant chunks for a question

That means ChromaDB is the memory layer for document search.

In this repo, that responsibility is centered in [db.py](/Users/vijay/Documents/code/private-docs-ai/db.py) and used by [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py) and `rag.py`.

---

## 3. The Core Building Blocks

ChromaDB becomes easy to understand if you think in terms of these pieces:

- `client`
- `collection`
- `documents`
- `embeddings`
- `metadatas`
- `ids`
- `query`

Each one maps to something concrete in your code.

---

## 4. Client

A **client** is the object that connects your Python app to ChromaDB.

In this project, the client is created in [db.py](/Users/vijay/Documents/code/private-docs-ai/db.py):

```python
_client = chromadb.PersistentClient(path=DATA_DIR)
```

### What the client does

The client is the top-level entry point. It lets you:

- create collections
- fetch collections
- delete collections
- talk to the stored database on disk

You can think of the client as roughly similar to:

- a connection to PostgreSQL
- a handle to SQLite
- the top-level interface to a database engine

### `PersistentClient` vs in-memory usage

`PersistentClient` means the database is stored on disk.

That matters because:

- your indexed PDFs survive app restarts
- you do not need to re-embed everything every time the app launches
- Chroma can reuse the stored vectors and search index

In this app, the data lives under:

- `./data`

The code creates that folder if needed.

---

## 5. Collection

A **collection** is one of the most important ChromaDB concepts.

You can think of a collection as:

- a table in a relational database
- a bucket of related vector records
- a named index for a specific type of searchable data

In this project, the collection name is defined in [db.py](/Users/vijay/Documents/code/private-docs-ai/db.py):

```python
COLLECTION_NAME = "private_docs"
```

And created like this:

```python
client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)
```

### What a collection contains

Each item inside a collection typically has:

- an `id`
- a `document`
- an `embedding`
- `metadata`

For this app, one item is basically:

- one text chunk from a PDF
- plus its vector
- plus information like filename and page number

### Why collections matter

Collections help you separate data by purpose.

Examples:

- one collection for product manuals
- one collection for HR policies
- one collection for support tickets

This project keeps everything in a single collection called `private_docs`, which is simple and works well for a small local RAG app.

### Why `get_or_create_collection` is useful

`get_or_create_collection(...)` means:

- if the collection already exists, reuse it
- if it does not exist, create it

That makes startup logic simple and safe.

### Collection metadata

The collection is configured with:

```python
{"hnsw:space": "cosine"}
```

This tells Chroma which distance metric to use for nearest-neighbor search.

In plain terms:

- it decides how "similarity" is measured
- cosine distance is a common choice for text embeddings

For semantic search, cosine is usually a very sensible default.

---

## 6. Documents

A **document** in ChromaDB is the original text you want to retrieve later.

In this app, a document is not a whole PDF.
It is a **chunk** of text from a PDF page.

That is important.

If you store an entire PDF as one massive document:

- embeddings become less focused
- retrieval becomes noisy
- the LLM gets bloated context

Instead, [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py) splits page text into overlapping chunks, and each chunk becomes one stored document.

Example stored document:

```text
"Refund requests must be submitted within 30 days of purchase..."
```

The document text is what Chroma returns later so the app can show context to the model and cite sources to the user.

---

## 7. Embeddings

An **embedding** is a numeric representation of meaning.

Example shape:

```python
[0.014, -0.222, 0.981, ...]
```

In this project, embeddings are generated with the Ollama model:

- `nomic-embed-text`

The embedding model is defined in [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py).

### Why embeddings matter

ChromaDB does not understand human meaning directly.
It compares vectors.

So the real semantic search flow is:

1. convert chunk text to vectors
2. convert user question to a vector
3. compare the question vector to chunk vectors
4. return the nearest matches

### Important rule

Document chunks and user questions must use the **same embedding model**.

If you embed documents with one model and questions with another:

- the vectors may live in different spaces
- similarity scores become unreliable
- retrieval quality drops

---

## 8. Metadata

**Metadata** is structured information attached to each stored item.

Metadata is not the main text itself.
It is supporting information about the text.

In this project, metadata includes values like:

- `source`
- `page`

Example:

```python
{"source": "employee_handbook.pdf", "page": 7}
```

### Why metadata is useful

Metadata lets you:

- show citations to the user
- filter results
- prevent duplicate ingestion
- organize records without changing the document text

In [db.py](/Users/vijay/Documents/code/private-docs-ai/db.py), metadata is used here:

```python
collection.get(
    where={"source": filename},
    limit=1,
)
```

That query checks whether any chunk from the same file already exists.

So metadata is doing a practical job, not just documentation.

---

## 9. IDs

Each stored item in a collection needs a unique **ID**.

An ID is how ChromaDB distinguishes one record from another even if two chunks have very similar text.

In practice, IDs are often:

- UUIDs
- stable application-generated keys
- strings that encode document and chunk position

This project uses UUIDs during ingestion so every chunk gets a unique identity.

### Why IDs matter

IDs help with:

- insertion
- updates
- deletion
- avoiding accidental collisions

Even if the document text is identical, the ID still uniquely identifies the record.

---

## 10. Adding Data to a Collection

The main write operation is `collection.add(...)`.

When you add data, Chroma expects aligned lists.
That means the item at index `0` in each list belongs together.

Conceptually:

```python
collection.add(
    ids=["id1", "id2"],
    documents=["chunk text 1", "chunk text 2"],
    embeddings=[[...], [...]],
    metadatas=[
        {"source": "a.pdf", "page": 1},
        {"source": "a.pdf", "page": 2},
    ],
)
```

This means:

- `id1` belongs to `chunk text 1`
- its embedding is the first vector
- its metadata is the first metadata object

All list lengths must match.

In this project, ingestion builds four parallel arrays:

- `all_ids`
- `all_documents`
- `all_embeddings`
- `all_metadatas`

Then stores them in one batch.

### Why batch insertion is helpful

Batch insertion is generally better than inserting one chunk at a time because:

- fewer round-trips
- simpler logic
- better performance

---

## 11. Querying a Collection

The most important read operation in RAG is `query(...)`.

This usually looks like:

```python
collection.query(
    query_embeddings=[question_embedding],
    n_results=5,
)
```

### What `query` does

`query` takes one or more query vectors and returns the nearest items in the collection.

For this project, that means:

- take the user question
- turn it into an embedding
- ask ChromaDB for the top matching chunks

### Typical returned fields

Chroma can return things like:

- matched documents
- matched IDs
- matched metadata
- distance scores

Those results are then formatted into context for the LLM.

### Distance vs similarity

Chroma often returns **distance**, not a direct "higher is better" similarity score.

That means:

- smaller distance usually means closer match
- larger distance usually means weaker match

With cosine distance:

- `0` means extremely close or identical direction
- larger values mean less semantic similarity

---

## 12. Filtering with `where`

ChromaDB supports metadata-based filtering using `where`.

Example:

```python
where={"source": "policy.pdf"}
```

This is useful when you want semantic search only within a subset of the collection.

Possible use cases:

- search only one PDF
- search only documents from one department
- search only records tagged with a certain category

This project already uses `where` for deduplication checks, but the same concept can be extended to more advanced retrieval behavior later.

---

## 13. Persistence

One of the most practical ChromaDB concepts is **persistence**.

Persistence means data remains available after the Python process ends.

Because this app uses:

```python
chromadb.PersistentClient(path="./data")
```

the collection is stored on disk.

That means:

- close the app, data stays
- reopen the app, data is still there
- previously indexed PDFs do not need re-ingestion

This is a big part of why the app feels usable in practice.

---

## 14. Similarity Metric and `hnsw:space`

The collection metadata includes:

```python
{"hnsw:space": "cosine"}
```

There are two important ideas here.

### Similarity metric

A similarity metric defines how closeness is measured between vectors.

For text embeddings, cosine is common because it focuses on vector direction, which often maps well to semantic meaning.

### HNSW

HNSW stands for **Hierarchical Navigable Small World**.

You do not need to know the deep math to use it well.
The practical version is:

- it is an approximate nearest-neighbor index
- it makes vector search fast
- it avoids brute-force comparison against every vector

So when Chroma searches for the nearest chunks, HNSW is part of what makes that efficient.

---

## 15. The Lifecycle of One PDF in This App

Here is the full ChromaDB-related flow for one uploaded file:

1. The PDF is read with `pypdf`.
2. Each page's text is extracted.
3. The text is split into overlapping chunks.
4. Each chunk is embedded with `nomic-embed-text`.
5. Each chunk gets metadata like filename and page.
6. Each chunk gets a unique ID.
7. All chunks are added to the `private_docs` collection.
8. The data is persisted under `./data`.

Later, during question answering:

1. The question is embedded with the same model.
2. ChromaDB queries the collection.
3. The closest chunks are returned.
4. Those chunks become context for the LLM answer.

---

## 16. A Simple Mental Model

If you want a compact mental model, think of ChromaDB in this project like this:

- `client` = database connection
- `collection` = one searchable bucket of chunk records
- `document` = the chunk text
- `embedding` = the semantic fingerprint of that chunk
- `metadata` = source info like filename and page
- `id` = unique handle for each chunk
- `query` = "find chunks whose meaning is closest to this question"

That is the whole system in a nutshell.

---

## 17. Common Beginner Confusions

### "Is a collection the same as a folder of PDFs?"

Not exactly.

A collection is a logical database container, not a raw file folder.
It stores processed records, not original PDFs.

### "Is a document in ChromaDB a full document file?"

Not necessarily.

In RAG apps, a "document" is often just a chunk of text.
That is exactly how this project uses it.

### "Why store both document text and embedding?"

Because the embedding is for search, but the raw text is what you actually want to send to the LLM and show in citations.

### "Why not just search the PDF text directly?"

Keyword search is literal.
Vector search is semantic.

So a query like "How do I get my money back?" can still match a chunk that says "refund policy" even if the exact words differ.

---

## 18. How This Maps to the Repo

Use these files when you want to see the concepts in code:

- [db.py](/Users/vijay/Documents/code/private-docs-ai/db.py): creates the persistent client, creates or resets the collection, checks metadata filters
- [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py): extracts text, chunks it, builds embeddings, prepares IDs and metadata, writes to ChromaDB
- [ARCHITECTURE.md](/Users/vijay/Documents/code/private-docs-ai/ARCHITECTURE.md): broader system explanation for how Chroma fits into the end-to-end RAG pipeline

---

## 19. Summary

ChromaDB is the semantic retrieval layer of this project.

The most important concept to understand is the **collection**:

- it is the named container that holds all chunk records
- each record includes text, embedding, metadata, and ID
- queries search that collection by vector similarity

Once that clicks, the rest of the ChromaDB flow becomes much easier to follow.
