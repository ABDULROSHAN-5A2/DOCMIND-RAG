# 🧠 DocMind – RAG-Powered Document Chat

> **Chat with your PDF and text documents** using **Endee** as the vector database,
> `sentence-transformers` for local embeddings, and **OpenAI** for answer generation.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41-red?logo=streamlit)
![Endee](https://img.shields.io/badge/Endee-Vector%20DB-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Overview

**DocMind** is a full-stack Retrieval-Augmented Generation (RAG) application that lets
you upload documents and ask natural-language questions about them.

Instead of hallucinating answers from training data, the system **retrieves the most
relevant chunks from your actual documents** using Endee's high-performance vector search,
then passes those chunks as context to OpenAI to generate a grounded, accurate answer.

### ✨ Key Features

| Feature | Details |
|---|---|
| 📄 **Document ingestion** | Upload PDF, TXT, or Markdown files |
| ✂️ **Smart chunking** | Overlapping word-level chunks for coherent context |
| 🔢 **Local embeddings** | `all-MiniLM-L6-v2` via `sentence-transformers` — no extra API key |
| ⚡ **Vector storage** | Endee high-performance vector DB (HNSW index, cosine similarity) |
| 🤖 **LLM generation** | OpenAI `gpt-4o-mini` with grounded, citation-aware prompting |
| 💬 **Chat interface** | Multi-turn conversation with chat history |
| 🔍 **Document scoping** | Restrict questions to a specific uploaded document |
| 🗑️ **Document deletion** | Remove document vectors from Endee at any time |
| 🐳 **One-command deploy** | Full Docker Compose stack |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User (Browser)                          │
└───────────────────────────────┬─────────────────────────────────┘
                                │  HTTP
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Streamlit Frontend  :8501                     │
│  - File upload UI                                               │
│  - Chat interface with source citations                         │
│  - Document list + delete                                       │
└───────────────────────────────┬─────────────────────────────────┘
                                │  REST API (JSON)
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend  :8000                       │
│                                                                 │
│  POST /upload ──► ingestion.py                                  │
│   1. Extract text (pdfplumber / plain text)                     │
│   2. Split into overlapping word chunks                         │
│   3. Embed chunks (sentence-transformers, 384-dim)              │
│   4. Upsert vectors + metadata into Endee                       │
│                                                                 │
│  POST /ask ─────► rag.py                                        │
│   1. Embed question (same model)                                │
│   2. Query Endee → top-k similar chunks                         │
│   3. Build prompt with retrieved context                        │
│   4. Call OpenAI → grounded answer                              │
│                                                                 │
│  GET  /documents                                                │
│  DELETE /documents/{id}                                         │
└───────────────┬────────────────────────┬────────────────────────┘
                │  Endee Python SDK      │  OpenAI API
                ▼                        ▼
┌──────────────────────────┐   ┌─────────────────────┐
│   Endee Vector DB  :8080 │   │   OpenAI  (cloud)   │
│                          │   │   gpt-4o-mini        │
│  - HNSW index            │   └─────────────────────┘
│  - Cosine similarity     │
│  - INT8 precision        │
│  - Metadata filtering    │
│  - Docker volume persist │
└──────────────────────────┘
```

### Data Flow – Question Answering

```
User Question
     │
     ▼
[sentence-transformers]  →  384-dim query vector
     │
     ▼
[Endee /query]  →  top-5 most similar chunks (HNSW cosine search)
     │
     ▼
[Prompt builder]  →  System prompt + context blocks + question
     │
     ▼
[OpenAI gpt-4o-mini]  →  Grounded answer
     │
     ▼
User sees answer + source citations
```

---

## 🗂️ Project Structure

```
docmind-rag/
├── backend/
│   ├── __init__.py
│   ├── main.py          # FastAPI app + all API routes
│   ├── config.py        # Environment variable management
│   ├── vector_store.py  # Endee client initialisation
│   ├── ingestion.py     # Extract → chunk → embed → upsert
│   ├── retrieval.py     # Query Endee, list documents
│   └── rag.py           # Retrieve + generate (full RAG pipeline)
│
├── frontend/
│   └── app.py           # Streamlit UI (upload, chat, manage docs)
│
├── infra/
│   ├── Dockerfile.backend
│   └── Dockerfile.frontend
│
├── sample_docs/         # Drop test PDFs/TXTs here
├── docker-compose.yml   # Full stack: Endee + Backend + Frontend
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🚀 How Endee is Used

DocMind uses **Endee** as its sole vector database for all embedding storage and similarity search operations.

### Index Creation
```python
from endee import Endee, Precision

client = Endee()
client.set_base_url("http://localhost:8080/api/v1")

client.create_index(
    name="docmind_index",
    dimension=384,           # all-MiniLM-L6-v2 output size
    space_type="cosine",     # cosine similarity for semantic search
    precision=Precision.INT8 # compressed storage for speed + efficiency
)
```

### Upserting Vectors (Document Ingestion)
```python
index = client.get_index("docmind_index")

index.upsert([
    {
        "id": "doc_abc123_chunk_0",
        "vector": [0.12, -0.07, ...],   # 384-dim embedding
        "meta": {
            "document_id": "doc_abc123",
            "filename": "annual_report.pdf",
            "chunk_index": 0,
            "text": "Revenue for Q3 increased by 14%..."
        }
    }
])
```

### Querying (Retrieval)
```python
query_vector = embedder.encode(["What was the Q3 revenue?"])[0].tolist()

results = index.query(
    vector=query_vector,
    top_k=5,
    filter={"document_id": {"$eq": "doc_abc123"}}  # optional scoping
)

for r in results:
    print(r.id, r.similarity, r.meta["text"])
```

### Deletion (by metadata filter)
```python
results = index.query(vector=zero_vector, top_k=1000,
                      filter={"document_id": {"$eq": "doc_abc123"}})
index.delete(ids=[r.id for r in results])
```

---

## ⚙️ Setup Instructions

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) & Docker Compose v2
- An [OpenAI API key](https://platform.openai.com/api-keys)
- Git

---

### Option A – Docker Compose (Recommended)

**1. Fork & clone the repository**
```bash
# After forking on GitHub:
git clone https://github.com/<your-username>/docmind-rag.git
cd docmind-rag
```

**2. Configure environment**
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

**3. Start the full stack**
```bash
docker compose up --build
```

**4. Open the app**
| Service | URL |
|---|---|
| 🎨 Streamlit UI | http://localhost:8501 |
| 🔌 FastAPI Docs | http://localhost:8000/docs |
| 🗄️ Endee Dashboard | http://localhost:8080 |

---

### Option B – Local Development (no Docker)

**1. Start Endee via Docker**
```bash
docker run -d \
  --name endee-server \
  -p 8080:8080 \
  -v endee-data:/data \
  endeeio/endee-server:latest
```

**2. Install Python dependencies**
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**3. Configure environment**
```bash
cp .env.example .env
# Set OPENAI_API_KEY and ensure ENDEE_BASE_URL=http://localhost:8080/api/v1
```

**4. Start the backend**
```bash
uvicorn backend.main:app --reload --port 8000
```

**5. Start the frontend** (new terminal)
```bash
streamlit run frontend/app.py
```

---

## 🖥️ Usage

1. **Open** http://localhost:8501 in your browser
2. **Upload** a PDF or TXT document using the sidebar
3. **Wait** for ingestion to complete (embedding happens locally)
4. **Ask** questions in the chat box
5. **View sources** — each answer shows which document chunks were used
6. **Scope** your questions to a specific document using the dropdown

---

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/upload` | Upload and ingest a document |
| `POST` | `/ask` | Ask a question, get a RAG answer |
| `GET` | `/documents` | List all ingested documents |
| `DELETE` | `/documents/{id}` | Delete a document's vectors |
| `GET` | `/health` | Health check |

Full interactive API docs: http://localhost:8000/docs

---

## 🛠️ Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model to use |
| `ENDEE_BASE_URL` | `http://localhost:8080/api/v1` | Endee server URL |
| `ENDEE_AUTH_TOKEN` | *(empty)* | Endee auth token (optional) |
| `ENDEE_INDEX_NAME` | `docmind_index` | Name of the Endee vector index |
| `CHUNK_SIZE` | `512` | Words per chunk |
| `CHUNK_OVERLAP` | `64` | Overlapping words between chunks |
| `TOP_K` | `5` | Chunks retrieved per query |

---

## 📦 Tech Stack

| Component | Technology |
|---|---|
| Vector Database | [Endee](https://endee.io) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| LLM | OpenAI `gpt-4o-mini` |
| Backend API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| PDF Parsing | pdfplumber |
| Containerisation | Docker + Docker Compose |

---

## 📄 License

MIT License – see [LICENSE](LICENSE) for details.

---

## 🙌 Acknowledgements

- [Endee](https://github.com/endee-io/endee) – High-performance open-source vector database
- [sentence-transformers](https://www.sbert.net/) – Local embedding model
- [OpenAI](https://openai.com/) – Language model API
- [Streamlit](https://streamlit.io/) – Rapid UI framework
