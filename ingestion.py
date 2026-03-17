"""
ingestion.py – Parse, chunk, embed, and upsert documents into Endee.
"""

import hashlib
import io
import logging
import re
import uuid
from typing import List, Dict, Any

import pdfplumber
from sentence_transformers import SentenceTransformer

from backend.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_DIM,
    ENDEE_INDEX_NAME,
)
from backend.vector_store import get_endee_client, ensure_index_exists

logger = logging.getLogger(__name__)

# Load embedding model once at module level
_embedder = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        logger.info("Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
        _embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _embedder


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract full text from a PDF file given as raw bytes."""
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text.strip())
    return "\n\n".join(text_parts)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Decode a plain-text file."""
    return file_bytes.decode("utf-8", errors="replace")


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Dispatch to the correct extractor based on file extension."""
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return extract_text_from_pdf(file_bytes)
    if ext in ("txt", "md"):
        return extract_text_from_txt(file_bytes)
    raise ValueError(f"Unsupported file type: .{ext}")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Collapse excessive whitespace while preserving paragraph breaks."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping word-level chunks.

    Args:
        text:       Full document text.
        chunk_size: Approximate number of *words* per chunk.
        overlap:    Number of words shared between consecutive chunks.

    Returns:
        List of text chunk strings.
    """
    text = _clean_text(text)
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Return a list of embedding vectors (as plain Python lists)."""
    embedder = get_embedder()
    embeddings = embedder.encode(texts, batch_size=32, show_progress_bar=False)
    return embeddings.tolist()


# ---------------------------------------------------------------------------
# Public ingestion entry-point
# ---------------------------------------------------------------------------

def ingest_document(filename: str, file_bytes: bytes) -> Dict[str, Any]:
    """
    Full pipeline: extract → chunk → embed → upsert into Endee.

    Returns a summary dict with chunk count and document_id.
    """
    # Stable document ID based on file content hash
    doc_hash = hashlib.sha256(file_bytes).hexdigest()[:12]
    document_id = f"doc_{doc_hash}"

    logger.info(f"Ingesting '{filename}' (id={document_id})")

    # 1. Extract text
    raw_text = extract_text(filename, file_bytes)
    if not raw_text.strip():
        raise ValueError("No text could be extracted from this file.")

    # 2. Chunk
    chunks = chunk_text(raw_text)
    logger.info(f"  → {len(chunks)} chunks produced")

    # 3. Embed
    vectors = embed_texts(chunks)

    # 4. Prepare upsert payload
    items = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        chunk_id = f"{document_id}_chunk_{i}"
        items.append(
            {
                "id": chunk_id,
                "vector": vector,
                "meta": {
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": i,
                    "text": chunk,
                },
            }
        )

    # 5. Upsert into Endee
    client = get_endee_client()
    ensure_index_exists(client)
    index = client.get_index(name=ENDEE_INDEX_NAME)
    index.upsert(items)
    logger.info(f"  → Upserted {len(items)} vectors into Endee index '{ENDEE_INDEX_NAME}'")

    return {
        "document_id": document_id,
        "filename": filename,
        "chunks_ingested": len(chunks),
    }


def delete_document(document_id: str) -> int:
    """Delete all vectors associated with a document_id. Returns deleted count."""
    client = get_endee_client()
    index = client.get_index(name=ENDEE_INDEX_NAME)

    # Endee supports filter-based delete; we search to find all chunk IDs first,
    # then delete them by ID.
    # We do a broad search using a zero vector to find all chunks with matching meta.
    zero_vector = [0.0] * EMBEDDING_DIM
    results = index.query(
        vector=zero_vector,
        top_k=1000,
        filter={"document_id": {"$eq": document_id}},
    )

    chunk_ids = [r.id for r in results]
    if chunk_ids:
        index.delete(ids=chunk_ids)
    logger.info(f"Deleted {len(chunk_ids)} chunks for document '{document_id}'")
    return len(chunk_ids)
