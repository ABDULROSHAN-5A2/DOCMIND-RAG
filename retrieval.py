"""
retrieval.py – Query Endee for the most relevant document chunks.
"""

import logging
from typing import List, Optional, Dict, Any

from backend.config import ENDEE_INDEX_NAME, TOP_K
from backend.ingestion import embed_texts
from backend.vector_store import get_endee_client

logger = logging.getLogger(__name__)


def retrieve_chunks(
    query: str,
    top_k: int = TOP_K,
    document_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Embed the query and search Endee for the most relevant chunks.

    Args:
        query:       The user's natural-language question.
        top_k:       How many chunks to return.
        document_id: If provided, restrict retrieval to a single document.

    Returns:
        List of dicts with keys: id, score, text, filename, document_id, chunk_index.
    """
    # Embed the query
    query_vector = embed_texts([query])[0]

    client = get_endee_client()
    index = client.get_index(name=ENDEE_INDEX_NAME)

    # Build optional metadata filter
    query_filter = None
    if document_id:
        query_filter = {"document_id": {"$eq": document_id}}

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        filter=query_filter,
    )

    chunks = []
    for result in results:
        meta = result.meta or {}
        chunks.append(
            {
                "id": result.id,
                "score": result.similarity,
                "text": meta.get("text", ""),
                "filename": meta.get("filename", "unknown"),
                "document_id": meta.get("document_id", ""),
                "chunk_index": meta.get("chunk_index", 0),
            }
        )

    logger.info(f"Retrieved {len(chunks)} chunks for query: '{query[:60]}...'")
    return chunks


def list_documents() -> List[Dict[str, Any]]:
    """
    Return a deduplicated list of ingested documents by querying Endee metadata.
    Uses a neutral zero-vector search to sample chunk metadata.
    """
    from backend.config import EMBEDDING_DIM

    client = get_endee_client()
    try:
        index = client.get_index(name=ENDEE_INDEX_NAME)
    except Exception:
        return []

    zero_vector = [0.0] * EMBEDDING_DIM
    results = index.query(vector=zero_vector, top_k=500)

    seen_docs: Dict[str, Dict[str, Any]] = {}
    for r in results:
        meta = r.meta or {}
        doc_id = meta.get("document_id")
        if doc_id and doc_id not in seen_docs:
            seen_docs[doc_id] = {
                "document_id": doc_id,
                "filename": meta.get("filename", "unknown"),
            }

    return list(seen_docs.values())
