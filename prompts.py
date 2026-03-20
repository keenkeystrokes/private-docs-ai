# =============================================================================
# prompts.py
#
# Defines the system prompt used to guide the LLM's behaviour and helper
# functions that format the retrieved context + user question into a single
# prompt string that gets sent to Ollama.
#
# Keeping prompts isolated in their own module makes them easy to iterate on
# without touching retrieval or generation logic.
# =============================================================================

from __future__ import annotations  # Enables PEP 563 deferred annotations (Python 3.8 compatible)


# ── System Prompt ──────────────────────────────────────────────────────────────
# This prompt is sent as the "system" role in every chat request.
# It instructs the model to stay strictly within the provided document context
# and to admit when it doesn't know the answer rather than hallucinating.
SYSTEM_PROMPT = """You are a helpful, precise assistant that answers questions \
strictly based on the document excerpts provided to you.

Guidelines:
- Only use information from the provided context to formulate your answer.
- If the context does not contain enough information to answer the question, \
respond with: "I don't know based on the provided documents."
- Never make up facts or use knowledge outside of the given context.
- Be concise, clear, and accurate.
- When relevant, mention which source document or page number supports your answer.
- If the user asks something unrelated to the uploaded documents, politely \
redirect them to ask document-specific questions."""


# ── Context Formatter ─────────────────────────────────────────────────────────

def format_context(chunks: list[dict]) -> str:
    """
    Format a list of retrieved document chunks into a readable context block
    that the LLM can reference when generating its answer.

    Each chunk is labelled with:
      - An excerpt number (1-based) for easy reference
      - The source filename (so the model can cite it)
      - The page number within that file

    Args:
        chunks: List of chunk dicts from the retrieval step, each with:
                  - "text"     : The raw text of this chunk
                  - "metadata" : Dict containing "source" (filename) and "page"

    Returns:
        A single formatted string ready to be embedded in the LLM prompt.

    Example output:
        [Excerpt 1 — Source: report.pdf, Page: 3]
        The annual revenue grew by 12% ...

        ---

        [Excerpt 2 — Source: report.pdf, Page: 7]
        Operating costs decreased by ...
    """
    context_parts = []

    for i, chunk in enumerate(chunks, start=1):
        source = chunk["metadata"].get("source", "Unknown")
        page   = chunk["metadata"].get("page", "?")

        # Label each excerpt clearly so the model can reference it
        header = f"[Excerpt {i} — Source: {source}, Page: {page}]"
        context_parts.append(f"{header}\n{chunk['text']}")

    # Separate excerpts with a clear visual divider
    return "\n\n---\n\n".join(context_parts)


# ── Prompt Formatter ──────────────────────────────────────────────────────────

def format_prompt(context: str, question: str) -> str:
    """
    Build the final user-turn message that combines the formatted context
    with the user's question.

    This is the "user" role message; the SYSTEM_PROMPT is sent separately as
    the "system" role so the model always sees both.

    Args:
        context:  Pre-formatted string of document excerpts (from format_context).
        question: The user's natural-language question.

    Returns:
        The complete prompt string to send as the user message.
    """
    return (
        "Use the following document excerpts to answer the question below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
