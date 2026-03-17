"""
main.py – FastAPI application for DocMind RAG system.
"""

import logging
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.ingestion import ingest_document, delete_document
from backend.rag import answer_question
from backend.retrieval import list_documents
from backend.vector_store import get_endee_client, ensure_index_exists

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="DocMind – RAG API",
    description="Chat with your documents using Endee Vector DB + OpenAI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Startup: ensure Endee index exists
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    try:
        client = get_endee_client()
        ensure_index_exists(client)
        logger.info("Endee index ready.")
    except Exception as e:
        logger.warning(f"Could not connect to Endee on startup: {e}. Ensure Docker is running.")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str
    document_id: Optional[str] = None
    top_k: int = 5
    chat_history: Optional[List[Dict[str, str]]] = None


class AskResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    chunks_used: int


class DeleteResponse(BaseModel):
    document_id: str
    chunks_deleted: int
    message: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "app": "DocMind RAG", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


@app.post("/upload", tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF or TXT file. The file is chunked, embedded, and
    stored in Endee for later retrieval.
    """
    allowed_types = {"application/pdf", "text/plain", "text/markdown"}
    allowed_exts = {".pdf", ".txt", ".md"}

    filename = file.filename or "upload"
    ext = "." + filename.rsplit(".", 1)[-1].lower()

    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed_exts}",
        )

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > 20 * 1024 * 1024:  # 20 MB limit
        raise HTTPException(status_code=400, detail="File too large (max 20 MB).")

    try:
        result = ingest_document(filename, file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion error: {e}")

    return {
        "message": f"'{filename}' ingested successfully.",
        **result,
    }


@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask(request: AskRequest):
    """
    Ask a question. DocMind retrieves relevant chunks from Endee
    and generates a grounded answer using OpenAI.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = answer_question(
            question=request.question,
            document_id=request.document_id,
            top_k=request.top_k,
            chat_history=request.chat_history,
        )
    except EnvironmentError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("RAG pipeline error")
        raise HTTPException(status_code=500, detail=f"RAG error: {e}")

    return result


@app.get("/documents", tags=["Documents"])
def get_documents():
    """List all ingested documents."""
    try:
        docs = list_documents()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"documents": docs, "count": len(docs)}


@app.delete("/documents/{document_id}", response_model=DeleteResponse, tags=["Documents"])
def remove_document(document_id: str):
    """Delete all vectors for a given document from Endee."""
    try:
        deleted = delete_document(document_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return DeleteResponse(
        document_id=document_id,
        chunks_deleted=deleted,
        message=f"Deleted {deleted} chunks for document '{document_id}'.",
    )
