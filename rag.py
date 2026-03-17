"""
rag.py – Retrieval-Augmented Generation pipeline.

Combines Endee vector retrieval with OpenAI chat completion to
answer questions grounded in the user's uploaded documents.
"""

import logging
from typing import List, Dict, Any, Optional

from openai import OpenAI

from backend.config import OPENAI_API_KEY, OPENAI_MODEL, TOP_K
from backend.retrieval import retrieve_chunks

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are DocMind, an intelligent document assistant.
Your job is to answer the user's question **strictly based on the provided context** extracted from their uploaded documents.

Rules:
- Base your answer ONLY on the context below. Do not use outside knowledge.
- If the context does not contain enough information, say: "I couldn't find a clear answer in the provided documents."
- Quote or reference specific parts of the context when helpful.
- Be concise, clear, and helpful.
- If asked something unrelated to the documents, politely redirect the user.
"""

CONTEXT_TEMPLATE = """
---DOCUMENT CONTEXT---
{context_blocks}
----------------------
"""

# ---------------------------------------------------------------------------
# Core RAG function
# ---------------------------------------------------------------------------


def answer_question(
    question: str,
    document_id: Optional[str] = None,
    top_k: int = TOP_K,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Full RAG pipeline: retrieve relevant chunks → build prompt → generate answer.

    Args:
        question:     The user's question.
        document_id:  Scope retrieval to a specific document (optional).
        top_k:        Number of context chunks to retrieve.
        chat_history: Previous turns as [{"role": "user"/"assistant", "content": ...}]

    Returns:
        Dict with keys:
            answer      – The generated answer string.
            sources     – List of source chunk metadata used.
            chunks_used – Number of chunks included in context.
    """
    if not OPENAI_API_KEY:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Please add it to your .env file."
        )

    # 1. Retrieve relevant chunks from Endee
    chunks = retrieve_chunks(question, top_k=top_k, document_id=document_id)

    if not chunks:
        return {
            "answer": "No documents have been ingested yet, or no relevant content was found. Please upload a document first.",
            "sources": [],
            "chunks_used": 0,
        }

    # 2. Build context string
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        context_blocks.append(
            f"[Source {i} – {chunk['filename']}, chunk #{chunk['chunk_index']}]\n"
            f"{chunk['text']}"
        )
    context_str = CONTEXT_TEMPLATE.format(context_blocks="\n\n".join(context_blocks))

    # 3. Build message list for OpenAI
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Include prior turns (last 6 for token efficiency)
    if chat_history:
        messages.extend(chat_history[-6:])

    # Inject retrieved context + current question
    messages.append(
        {
            "role": "user",
            "content": f"{context_str}\n\nQuestion: {question}",
        }
    )

    # 4. Call OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=1024,
    )

    answer = response.choices[0].message.content.strip()

    # 5. Deduplicate sources by filename
    seen = set()
    unique_sources = []
    for chunk in chunks:
        key = (chunk["filename"], chunk["document_id"])
        if key not in seen:
            seen.add(key)
            unique_sources.append(
                {
                    "filename": chunk["filename"],
                    "document_id": chunk["document_id"],
                    "score": round(chunk["score"], 4),
                }
            )

    logger.info(f"Answer generated using {len(chunks)} chunks from {len(unique_sources)} source(s).")

    return {
        "answer": answer,
        "sources": unique_sources,
        "chunks_used": len(chunks),
    }
