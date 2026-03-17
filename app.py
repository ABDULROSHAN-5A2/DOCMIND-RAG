"""
app.py – Streamlit frontend for DocMind RAG.
"""

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="DocMind – Chat with your Documents",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # [{role, content}]
if "messages" not in st.session_state:
    st.session_state.messages = []      # display messages
if "selected_doc" not in st.session_state:
    st.session_state.selected_doc = None
if "documents" not in st.session_state:
    st.session_state.documents = []


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def fetch_documents():
    try:
        r = requests.get(f"{API_BASE}/documents", timeout=10)
        if r.ok:
            return r.json().get("documents", [])
    except Exception:
        pass
    return []


def upload_file(file):
    try:
        r = requests.post(
            f"{API_BASE}/upload",
            files={"file": (file.name, file.getvalue(), file.type)},
            timeout=120,
        )
        return r.json(), r.ok
    except Exception as e:
        return {"detail": str(e)}, False


def ask_question(question: str, document_id, top_k: int):
    payload = {
        "question": question,
        "document_id": document_id,
        "top_k": top_k,
        "chat_history": st.session_state.chat_history[-6:],
    }
    try:
        r = requests.post(f"{API_BASE}/ask", json=payload, timeout=60)
        return r.json(), r.ok
    except Exception as e:
        return {"detail": str(e)}, False


def delete_document(doc_id: str):
    try:
        r = requests.delete(f"{API_BASE}/documents/{doc_id}", timeout=10)
        return r.json(), r.ok
    except Exception as e:
        return {"detail": str(e)}, False


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image("https://raw.githubusercontent.com/endee-io/endee/master/infra/logo.png", width=40, use_column_width=False)
    st.title("🧠 DocMind")
    st.caption("RAG-powered document chat using **Endee** vector DB")
    st.divider()

    # --- Upload section ---
    st.subheader("📄 Upload Document")
    uploaded = st.file_uploader(
        "PDF or TXT file (max 20 MB)",
        type=["pdf", "txt", "md"],
        label_visibility="collapsed",
    )

    if uploaded:
        if st.button("⬆️  Ingest Document", use_container_width=True, type="primary"):
            with st.spinner(f"Ingesting **{uploaded.name}**…"):
                result, ok = upload_file(uploaded)
            if ok:
                st.success(
                    f"✅ **{result.get('filename')}** ingested!\n\n"
                    f"Chunks: **{result.get('chunks_ingested')}**"
                )
                st.session_state.documents = fetch_documents()
            else:
                st.error(f"❌ {result.get('detail', 'Upload failed')}")

    st.divider()

    # --- Document list ---
    st.subheader("📚 Ingested Documents")
    st.session_state.documents = fetch_documents()

    if not st.session_state.documents:
        st.info("No documents ingested yet.")
    else:
        doc_options = {"🌐 All documents": None}
        for doc in st.session_state.documents:
            label = f"📄 {doc['filename']}"
            doc_options[label] = doc["document_id"]

        selected_label = st.selectbox(
            "Scope questions to:",
            options=list(doc_options.keys()),
            index=0,
        )
        st.session_state.selected_doc = doc_options[selected_label]

        # Delete button
        if st.session_state.selected_doc:
            if st.button("🗑️ Delete selected document", use_container_width=True):
                with st.spinner("Deleting…"):
                    res, ok = delete_document(st.session_state.selected_doc)
                if ok:
                    st.success(f"Deleted {res.get('chunks_deleted')} chunks.")
                    st.session_state.selected_doc = None
                    st.session_state.documents = fetch_documents()
                    st.rerun()
                else:
                    st.error(res.get("detail", "Delete failed"))

    st.divider()

    # --- Settings ---
    st.subheader("⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", min_value=1, max_value=10, value=5)

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.markdown(
    "<h1 style='text-align:center; margin-bottom:0'>🧠 DocMind</h1>"
    "<p style='text-align:center; color:gray; margin-top:4px'>"
    "Chat with your documents — powered by <b>Endee</b> vector search + OpenAI</p>",
    unsafe_allow_html=True,
)
st.divider()

# Scope indicator
if st.session_state.selected_doc:
    scoped_name = next(
        (d["filename"] for d in st.session_state.documents
         if d["document_id"] == st.session_state.selected_doc),
        st.session_state.selected_doc,
    )
    st.info(f"🔍 Scoped to **{scoped_name}**", icon="📄")
else:
    if st.session_state.documents:
        st.info(f"🌐 Searching across **all {len(st.session_state.documents)} document(s)**", icon="📚")
    else:
        st.warning("⚠️ No documents ingested yet. Upload a PDF or TXT file in the sidebar.", icon="👈")

# Render existing chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 Sources used"):
                for s in msg["sources"]:
                    st.markdown(
                        f"- **{s['filename']}** — similarity score: `{s['score']}`"
                    )
        if msg.get("chunks_used") is not None:
            st.caption(f"Context: {msg['chunks_used']} chunk(s) retrieved from Endee")

# Chat input
if prompt := st.chat_input("Ask a question about your documents…"):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Query the RAG API
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result, ok = ask_question(prompt, st.session_state.selected_doc, top_k)

        if ok:
            answer = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])
            chunks_used = result.get("chunks_used", 0)

            st.markdown(answer)

            if sources:
                with st.expander("📎 Sources used"):
                    for s in sources:
                        st.markdown(
                            f"- **{s['filename']}** — similarity score: `{s['score']}`"
                        )
            st.caption(f"Context: {chunks_used} chunk(s) retrieved from Endee")

            # Save to session
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "chunks_used": chunks_used,
                }
            )
            # Update OpenAI-format history
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

        else:
            err = result.get("detail", "Unknown error")
            st.error(f"❌ {err}")
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {err}"}
            )
