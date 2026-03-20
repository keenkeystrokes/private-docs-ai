# =============================================================================
# app.py
#
# Streamlit web application for PrivateDocs AI.
#
# Layout:
#   ┌──────────────────┬─────────────────────────────────────────────────────┐
#   │     SIDEBAR      │                    MAIN AREA                        │
#   │ ──────────────── │ ─────────────────────────────────────────────────── │
#   │ File uploader    │  Title + document chunk count                       │
#   │ Indexed files    │                                                     │
#   │                  │  Chat history (user + assistant bubbles)            │
#   │ Clear Chat       │    └─ Sources expander per assistant message        │
#   │ Reset DB         │                                                     │
#   │                  │  Chat input (disabled until docs are indexed)       │
#   └──────────────────┴─────────────────────────────────────────────────────┘
#
# All processing is local — no data leaves your Mac.
# Ollama must be running in the background before launching this app.
#
# Run with:
#   streamlit run app.py
# =============================================================================

import io  # To wrap Streamlit's UploadedFile bytes into a seekable BytesIO

import streamlit as st

from db import get_collection, reset_collection
from ingest import ingest_pdf
from rag import answer_question


# ── Page Configuration ────────────────────────────────────────────────────────
# Must be the very first Streamlit call in the script.

st.set_page_config(
    page_title="PrivateDocs AI",
    page_icon="PD",
    layout="wide",                   # Use the full browser width
    initial_sidebar_state="expanded",
)


# ── Session State Initialisation ──────────────────────────────────────────────
# Streamlit re-executes the entire script on every user interaction.
# st.session_state persists values across re-runs within the same browser session.

if "messages" not in st.session_state:
    # Chat history: list of role-keyed dicts
    # Each assistant message also carries a "sources" list for citation display.
    # Format: {"role": "user"|"assistant", "content": str, "sources": list[dict]}
    st.session_state.messages = []

if "ingested_files" not in st.session_state:
    # Track which filenames have been processed in this session so we don't
    # show the spinner and re-attempt ingestion on every Streamlit re-run.
    st.session_state.ingested_files = []


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("PrivateDocs AI")
    st.caption("100% local · No cloud APIs · Your data stays on your Mac")
    st.divider()

    # ── File Uploader ─────────────────────────────────────────────────────
    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        label="Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=(
            "Upload one or more PDF files. Text is extracted, chunked, "
            "embedded locally, and stored in ChromaDB. "
            "Re-uploading the same file is safely ignored."
        ),
    )

    # Process each file that hasn't been ingested in this session yet.
    # Streamlit re-runs this block on every interaction, so the
    # `ingested_files` guard prevents duplicate work.
    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.ingested_files:
                with st.spinner(f"Indexing **{uploaded_file.name}** …"):
                    try:
                        # Streamlit's UploadedFile is not always seekable.
                        # Wrap its bytes in BytesIO to guarantee seekability
                        # (pypdf needs to seek backward during parsing).
                        pdf_bytes = io.BytesIO(uploaded_file.read())

                        num_chunks = ingest_pdf(pdf_bytes, uploaded_file.name)

                        if num_chunks == 0:
                            # Deduplication hit — already in the DB
                            st.info(f"**{uploaded_file.name}** was already indexed.")
                        else:
                            st.success(
                                f"**{uploaded_file.name}** — {num_chunks} chunks indexed"
                            )

                        # Mark as "seen this session" regardless of dedup outcome
                        st.session_state.ingested_files.append(uploaded_file.name)

                    except Exception as exc:
                        st.error(
                            f"Failed to index **{uploaded_file.name}**: {exc}\n\n"
                            "Make sure Ollama is running: `ollama serve`"
                        )

    # ── Indexed Documents List ────────────────────────────────────────────
    # Show which files are currently indexed in this session.
    if st.session_state.ingested_files:
        st.divider()
        st.subheader("Indexed This Session")
        for fname in st.session_state.ingested_files:
            st.markdown(f"- {fname}")

    st.divider()

    # ── Action Buttons ────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        # Clear only the in-memory chat history; DB is untouched
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with col_b:
        # Wipe the ChromaDB collection so documents can be re-ingested fresh
        if st.button("Reset DB", use_container_width=True, type="secondary"):
            reset_collection()
            st.session_state.ingested_files = []
            st.session_state.messages = []
            st.toast("Vector database cleared!")
            st.rerun()

    st.divider()
    st.caption("**LLM:** `llama3.1:8b`")
    st.caption("**Embeddings:** `nomic-embed-text`")


# ── Main Area ─────────────────────────────────────────────────────────────────

st.title("Ask Your Documents")

# ── Document Status ───────────────────────────────────────────────────────────
# Fetch the number of chunks currently in ChromaDB.
# We do this once per re-run so the count is always fresh after uploads/resets.
try:
    collection  = get_collection()
    doc_count   = collection.count()
except Exception as exc:
    doc_count = 0
    st.error(
        f"Could not connect to ChromaDB: {exc}\n\n"
        "Ensure the `./data` directory is writable."
    )

if doc_count == 0:
    # Friendly onboarding message — shown before any documents are uploaded
    st.info(
        "**Upload PDF documents** using the sidebar to get started.  \n"
        "Your documents are indexed locally — no data leaves your Mac."
    )
else:
    # Subtle indicator of how much content is available for retrieval
    st.caption(f"**{doc_count}** document chunks indexed and ready for queries.")


# ── Chat History ──────────────────────────────────────────────────────────────
# Replay every message from session history so the chat persists across
# Streamlit re-runs (which happen on every input or button click).

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # For assistant messages, show collapsible source references
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("View Sources", expanded=False):
                for src in message["sources"]:
                    st.markdown(
                        f"- **{src['source']}** — Page {src['page']} "
                        f"*(relevance: {src.get('score', 0):.2f})*"
                    )


# ── Chat Input ────────────────────────────────────────────────────────────────
# st.chat_input() sticks to the bottom of the page.
# Disable it until at least one document has been indexed.

if prompt := st.chat_input(
    placeholder="Ask a question about your documents…",
    disabled=(doc_count == 0),
):
    # ── Render the user's message ─────────────────────────────────────────
    with st.chat_message("user"):
        st.markdown(prompt)

    # Append to history immediately so it's visible even if generation fails
    st.session_state.messages.append({"role": "user", "content": prompt})

    # ── Generate and stream the assistant's answer ────────────────────────
    with st.chat_message("assistant"):
        try:
            # answer_question() returns:
            #   - A lazy generator that yields string tokens (the answer)
            #   - The list of retrieved document chunks (for source display)
            answer_stream, retrieved_chunks = answer_question(prompt)

            # st.write_stream() consumes the generator and renders each token
            # live as it arrives — giving a typewriter / streaming effect.
            # It also returns the complete concatenated string when done.
            full_answer: str = st.write_stream(answer_stream)

        except Exception as exc:
            # Surface errors clearly rather than silently failing
            full_answer = (
                f"An error occurred while generating the answer:\n\n`{exc}`\n\n"
                "**Checklist:**\n"
                "- Is Ollama running? (`ollama serve`)\n"
                "- Is `llama3.1:8b` pulled? (`ollama pull llama3.1:8b`)\n"
                "- Is `nomic-embed-text` pulled? (`ollama pull nomic-embed-text`)"
            )
            st.error(full_answer)
            retrieved_chunks = []

        # ── Source Attribution ─────────────────────────────────────────────
        # Deduplicate by (filename, page) before displaying — multiple chunks
        # from the same page should only be listed once.
        unique_sources: list[dict] = []
        seen_keys: set[tuple] = set()

        for chunk in retrieved_chunks:
            key = (chunk["metadata"]["source"], chunk["metadata"]["page"])
            if key not in seen_keys:
                unique_sources.append({
                    "source": chunk["metadata"]["source"],
                    "page":   chunk["metadata"]["page"],
                    "score":  chunk.get("score", 0.0),
                })
                seen_keys.add(key)

        if unique_sources:
            with st.expander("View Sources", expanded=False):
                for src in unique_sources:
                    st.markdown(
                        f"- **{src['source']}** — Page {src['page']} "
                        f"*(relevance: {src['score']:.2f})*"
                    )

    # ── Persist answer to session history ─────────────────────────────────
    # Store the full concatenated answer and deduplicated sources so they
    # are correctly replayed when Streamlit re-renders the chat history.
    st.session_state.messages.append({
        "role":    "assistant",
        "content": full_answer,
        "sources": unique_sources,
    })
