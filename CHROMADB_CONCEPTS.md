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

## 14. Why Chunking Matters

One of the most important design decisions in a RAG system is that we usually do **not** store an entire PDF as one giant record.

Instead, we split the text into smaller chunks first.

In this project, chunking happens in [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py).

### Is chunking just splitting a string into smaller strings?

At the lowest level, yes, chunking does involve splitting text into smaller pieces.

But in RAG, chunking is more than a basic string operation.

It is really a **retrieval design strategy**.

The goal is not merely:

- "break one long string into many short strings"

The real goal is:

- "create pieces of text that are small enough to embed and retrieve well"

So chunking is partly a text-splitting operation, but the reason we do it is semantic retrieval quality.

### A simple string-splitting example

If you take a string like:

```text
"The refund policy allows returns within 30 days with proof of purchase."
```

and split it every 20 characters, you might get something like:

```text
"The refund policy "
"allows returns with"
"in 30 days with pr"
"oof of purchase."
```

That is technically splitting a string, but it is not very good chunking for RAG because:

- words may be cut in awkward places
- meaning may be broken apart
- embeddings become less clean
- retrieval quality may suffer

So useful chunking is not just "split anywhere."

### What chunking means in RAG

In a RAG system, a chunk should usually be:

- small enough to be semantically focused
- large enough to contain a coherent idea
- stable enough that retrieving it helps answer a question

That means good chunking tries to preserve meaning, not just character counts.

### Why not store the whole document as one embedding?

Because a full document often mixes many topics together.

For example, one PDF might contain:

- introduction
- pricing
- refund rules
- legal disclaimers
- contact information

If you turn that whole PDF into one embedding, the vector becomes a blended summary of everything.
Then a question like "What is the refund policy?" may retrieve the entire document instead of the precise passage that matters.

### Why chunks work better

Chunking creates smaller meaning units.

That helps because:

- retrieval is more precise
- embeddings are more focused
- the prompt sent to the LLM stays smaller
- answers can cite the source more accurately

So instead of retrieving a 20-page PDF, the system can retrieve just the few chunk passages that are closest to the user's question.

### Different ways chunking can be done

There is no single universal chunking method.

Common approaches include:

- fixed-size character chunks
- fixed-size token chunks
- sentence-based chunks
- paragraph-based chunks
- section-based chunks using headings
- semantic chunking based on meaning shifts

### What this project does

This repo uses a simple **character-window chunking** approach in [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py):

- chunk size: about `500` characters
- overlap: `50` characters

So yes, in this app it really is close to splitting a string into smaller strings.

But it is not arbitrary splitting.

It is a **sliding window** approach chosen because it is:

- simple
- fast
- easy to reason about
- good enough for many small local RAG systems

### The exact strategy used in this repo

The chunking logic is implemented in [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py) inside `split_into_chunks(...)`.

The strategy works like this:

1. read one page of extracted PDF text
2. take the first `500` characters as a chunk
3. move forward by `450` characters
4. take the next `500` characters
5. repeat until the page text is exhausted

The reason it moves by `450` instead of `500` is because the overlap is `50`.

So:

- `step = chunk_size - overlap`
- `step = 500 - 50`
- `step = 450`

That means neighboring chunks share some repeated text.

Conceptually:

```text
Chunk 1: chars 0-499
Chunk 2: chars 450-949
Chunk 3: chars 900-1399
```

This is why the strategy is called a **sliding window**.
The window has width `500`, but each new chunk starts `450` characters after the previous start position.

### Page-by-page chunking

Another detail is that the app chunks text **page by page**, not across the entire PDF in one continuous string.

That means:

- text is first extracted per page
- each page is chunked separately
- each resulting chunk keeps page metadata

This is helpful for source attribution because the app can later tell the user which page a retrieved chunk came from.

### What this strategy does well

This approach works well because it is:

- easy to implement
- deterministic
- lightweight
- effective enough for many PDFs

It also pairs nicely with a local app, where simple and predictable behavior is often more valuable than a very complex chunking pipeline.

### What this strategy does not do

This chunker does **not**:

- detect sentence boundaries
- detect paragraph boundaries
- respect section headings
- use token counts
- use semantic similarity to decide split points

So it may cut text in the middle of:

- a sentence
- a paragraph
- a table row
- a heading and its following explanation

The `50`-character overlap helps reduce that problem, but it does not eliminate it completely.

### Why this is still a valid strategy

Even though it is simple, it is still a very common baseline strategy in RAG systems.

That is because the system does not need perfect chunk boundaries to work reasonably well.
It just needs chunks that are:

- small enough to retrieve precisely
- large enough to preserve useful meaning
- consistent enough to embed and store efficiently

This repo's chunking strategy is a practical tradeoff between simplicity and retrieval quality.

### What a sliding window means

Instead of cutting text once into non-overlapping blocks, we move a window across the text.

If:

- `chunk_size = 500`
- `overlap = 50`

then the next chunk starts `450` characters after the previous one starts.

So the windows overlap.

Conceptually:

```text
Chunk 1: characters   0 to 499
Chunk 2: characters 450 to 949
Chunk 3: characters 900 to 1399
```

That repeated region helps keep neighboring chunks connected.

### Why overlap matters

This project uses overlapping chunks, not hard disconnected splits.

That is useful because a sentence or idea may cross a chunk boundary.

Without overlap:

- the first chunk may contain the start of an idea
- the next chunk may contain the end
- neither chunk may be fully clear on its own

With overlap, some text is repeated between neighboring chunks, which helps preserve continuity.

### Why chunk size matters

Chunk size is a tradeoff.

If chunks are too small:

- you may lose important context
- a chunk may contain only half of an idea
- retrieval may become too fragmented

If chunks are too large:

- each embedding becomes less focused
- unrelated topics get mixed together
- prompts become larger and noisier

So chunk size is not just a formatting choice.
It changes retrieval behavior.

### Why chunking affects embeddings

Remember that each chunk gets its own embedding.

That means the chunk is the actual unit of meaning being stored in the vector database.

So if chunking is poor:

- embeddings become muddy
- retrieval becomes less precise
- the LLM gets weaker context

If chunking is good:

- embeddings are sharper
- retrieval is more targeted
- answers are more grounded

### A helpful mental model

Think of chunking as deciding the size of the cards in a searchable note box.

If each card is too big, each card contains too many topics.
If each card is too tiny, each card loses context.

The goal is to make each card represent one useful piece of meaning.

### So is chunking the same as splitting a string?

The short answer is:

- **mechanically**, yes, chunking produces smaller strings from a larger string
- **conceptually**, no, because in RAG the split is chosen to optimize retrieval, embedding quality, and prompt usefulness

That is the important distinction.

### In simple terms

Think of chunking like turning a big textbook into many small flashcards.

- the whole book is too broad for precise retrieval
- a flashcard-sized passage is much easier to match to a question

That is why chunking is one of the foundations of effective RAG.

---

## 15. Similarity Metric and `hnsw:space`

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

## 16. The Lifecycle of One PDF in This App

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

## 17. A Simple Mental Model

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

## 18. Common Beginner Confusions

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

## 19. How This Maps to the Repo

Use these files when you want to see the concepts in code:

- [db.py](/Users/vijay/Documents/code/private-docs-ai/db.py): creates the persistent client, creates or resets the collection, checks metadata filters
- [ingest.py](/Users/vijay/Documents/code/private-docs-ai/ingest.py): extracts text, chunks it, builds embeddings, prepares IDs and metadata, writes to ChromaDB
- [ARCHITECTURE.md](/Users/vijay/Documents/code/private-docs-ai/ARCHITECTURE.md): broader system explanation for how Chroma fits into the end-to-end RAG pipeline

---

## 20. RAG vs AI Memory

People often use the word "memory" loosely in AI products, which can make it sound like everything is the same system.

They are related, but not identical.

### RAG

RAG usually means:

1. store external knowledge
2. retrieve the most relevant pieces at question time
3. place that retrieved context into the model input

In this project, ChromaDB is doing exactly that.

So here, ChromaDB acts like a **retrieval memory layer**.

### AI memory in products

When startups say they are building a "memory layer" for AI, they often mean something broader than classic RAG.

That broader memory layer may include:

- retrieved document chunks
- saved user preferences
- facts about the user or company
- long-term chat summaries
- tasks, goals, and prior actions
- rules for when to save, update, retrieve, or forget data

So:

- **RAG** is usually about retrieving relevant knowledge
- **product memory** is often about remembering useful things over time

RAG can be part of a memory system, but memory systems often include more than RAG.

### ChatGPT-style memory

When a chat product says something was "saved to memory," that usually means:

- the system stored a durable fact, preference, or summary
- that information may be reused in future conversations

That is not always the same as document RAG.

It may use retrieval internally, but conceptually it is closer to:

- profile memory
- preference memory
- long-term assistant memory

than to "search over uploaded chunks."

---

## 21. How Uploaded Files and Images Are Used in AI Chat Tools

When you upload files or images to an AI tool, the internal flow is often similar to RAG, but the exact implementation can vary.

### For text-heavy files

For PDFs, docs, notes, and similar files, a common pipeline is:

1. store the raw file
2. extract text from the file
3. split the text into chunks
4. create embeddings for the chunks
5. store those chunks and embeddings in an index
6. retrieve the relevant chunks when the user asks a question

That is very close to the same pattern used in this project.

### For images

Images often use a similar but more multimodal flow:

1. store the original image
2. run OCR or a vision model to understand the image
3. save extracted text, captions, labels, or image embeddings
4. retrieve the relevant image information later

So the shape of the system is often still "store, process, index, retrieve," even if the extracted signal is not plain text.

### Within one chat vs across time

A very important distinction is whether the upload is only for the current conversation or stored for later reuse.

Inside one active chat, a tool might simply:

- keep the file attached to the current session
- read from it directly during that conversation

For longer-term use, a tool might instead:

- persist the file or its extracted contents
- index it for retrieval later
- make it searchable across future prompts or chats

So "uploaded" does not automatically mean "saved forever" or "stored as memory."

### In relation to this repo

This app uses a straightforward text RAG flow:

- PDFs are uploaded
- text is extracted
- chunks are embedded
- chunks are stored in ChromaDB
- relevant chunks are retrieved later

If this project later added image support, it would likely need:

- image storage
- OCR or vision processing
- embeddings or structured extraction
- a retrieval step similar to the current document flow

---

## 22. Summary

ChromaDB is the semantic retrieval layer of this project.

The most important concept to understand is the **collection**:

- it is the named container that holds all chunk records
- each record includes text, embedding, metadata, and ID
- queries search that collection by vector similarity

Once that clicks, the rest of the ChromaDB flow becomes much easier to follow.
