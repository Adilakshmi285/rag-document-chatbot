"""Chat with Your Documents - RAG assistant with page-level citations."""
import os
import uuid

import chromadb
import streamlit as st
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
NOT_FOUND = "I could not find this in the uploaded documents."

st.set_page_config(page_title="Chat with Your Documents", page_icon="📄")


@st.cache_resource
def get_clients():
    llm = Groq(api_key=os.getenv("GROQ_API_KEY"))
    chroma = chromadb.EphemeralClient()
    embed_fn = embedding_functions.DefaultEmbeddingFunction()
    return llm, chroma, embed_fn


llm, chroma, embed_fn = get_clients()


def ingest(files, chunk_size, overlap):
    """Read PDFs -> split into chunks -> embed -> store in ChromaDB."""
    try:
        chroma.delete_collection("docs")
    except Exception:
        pass
    col = chroma.create_collection(
        "docs", embedding_function=embed_fn, metadata={"hnsw:space": "cosine"}
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    ids, texts, metas = [], [], []
    for f in files:
        reader = PdfReader(f)
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for chunk in splitter.split_text(text):
                ids.append(str(uuid.uuid4()))
                texts.append(chunk)
                metas.append({"source": f.name, "page": page_no})
    for i in range(0, len(texts), 500):
        col.add(ids=ids[i:i + 500], documents=texts[i:i + 500], metadatas=metas[i:i + 500])
    return len(texts)


def answer(question, history, top_k, max_dist):
    col = chroma.get_collection("docs", embedding_function=embed_fn)
    # use the previous user question too, so follow-ups like "and its cost?" still retrieve well
    prev = [m["content"] for m in history if m["role"] == "user"]
    query = (prev[-1] + " " + question) if prev else question
    res = col.query(query_texts=[query], n_results=top_k)
    hits = [
        (d, m, dist)
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        if dist <= max_dist
    ]
    if not hits:  # fallback to reduce hallucination
        return NOT_FOUND, []
    context = "\n\n".join(f"[{m['source']} p.{m['page']}]\n{d}" for d, m, _ in hits)
    system = (
        "You answer ONLY from the provided context. If the answer is not in the context, "
        f"reply exactly: '{NOT_FOUND}'. Mention sources like (file p.N)."
    )
    messages = [{"role": "system", "content": system}]
    for m in history[-6:]:  # conversation memory
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    r = llm.chat.completions.create(model=MODEL, messages=messages, temperature=0.1)
    sources = sorted({f"{m['source']} - page {m['page']}" for _, m, _ in hits})
    return r.choices[0].message.content, sources


st.title("📄 Chat with Your Documents")
with st.sidebar:
    st.header("Settings")
    chunk_size = st.slider("Chunk size", 300, 1500, 800, 100)
    overlap = st.slider("Chunk overlap", 0, 300, 100, 50)
    top_k = st.slider("Chunks retrieved (top-k)", 1, 8, 4)
    max_dist = st.slider("Max distance (lower = stricter)", 0.2, 1.0, 0.65, 0.05)
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Process documents") and files:
        with st.spinner("Indexing..."):
            n = ingest(files, chunk_size, overlap)
        st.session_state.ready = True
        st.session_state.messages = []
        st.success(f"Indexed {n} chunks")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.caption("Sources: " + " | ".join(m["sources"]))

if q := st.chat_input("Ask a question about your documents"):
    if not st.session_state.get("ready"):
        st.warning("Upload PDFs and click 'Process documents' first.")
    else:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                text, srcs = answer(q, st.session_state.messages, top_k, max_dist)
            st.markdown(text)
            if srcs:
                st.caption("Sources: " + " | ".join(srcs))
        st.session_state.messages.append({"role": "user", "content": q})
        st.session_state.messages.append({"role": "assistant", "content": text, "sources": srcs})

