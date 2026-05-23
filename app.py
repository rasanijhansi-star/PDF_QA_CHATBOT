import streamlit as st
from src.loading_data import load_pdf
from src.chunking_data import chunk_documents
from src.embedding_data import create_vector_store
from src.retriever import get_answer
import time

def stream_text(text):
    placeholder = st.empty()
    streamed = ""

    for word in text.split():
        streamed += word + " "
        placeholder.markdown(streamed)
        time.sleep(0.05)  # speed of typing

    return streamed

# ===== Chat Memory =====
if "messages" not in st.session_state:
    st.session_state.messages = []

st.set_page_config(
    page_title="PDF QA Chatbot",
    page_icon="📄",
    layout="centered"
)

st.markdown(
    "<h1 style='text-align: center;'>📄 PDF Question Answering Chatbot</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Upload a PDF and ask questions from it using AI</p>",
    unsafe_allow_html=True
)

st.sidebar.title("🔑 Gemini API Key")

gemini_key = st.sidebar.text_input(
    "Enter your Google Gemini API Key",
    type="password"
)

if not gemini_key:
    st.warning("Please enter Gemini API key in sidebar 🔑")
    st.stop()

st.sidebar.markdown(
    "Don't have a key? Get it here 👇"
)

st.sidebar.markdown(
    "[Get Google Gemini API Key](https://aistudio.google.com/?project=gen-lang-client-0683175867)",
    unsafe_allow_html=True
)


# Upload PDF
uploaded_files = st.file_uploader(
    "📤 Upload PDFs",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    st.write("📚 Uploaded files:")
    for file in uploaded_files:
        st.write("•", file.name)

# -------- MULTI PDF PROCESSING --------
if uploaded_files and "vector_store" not in st.session_state:

    with st.spinner("Processing PDFs..."):

        all_docs = []

        # 1️⃣ Load all PDFs
        for pdf in uploaded_files:
            docs = load_pdf(pdf)
            all_docs.extend(docs)

        # 2️⃣ Chunk all documents together
        chunks = chunk_documents(all_docs)

        # 3️⃣ Embeddings + FAISS
        vector_store = create_vector_store(chunks, gemini_key)

        # Save in session
        st.session_state.vector_store = vector_store

    st.success("All PDFs processed successfully ✅")

# -------- PHASE 2: QUESTION --------
# Upload PDF processing code above...

# -------- PHASE 2: CHAT INTERFACE --------
if "vector_store" in st.session_state:

    vector_store = st.session_state.vector_store

    # ===== Display previous messages =====
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ===== Chat Input =====
    user_input = st.chat_input("Ask about your PDF")

    if user_input:

    # ---- Show user message ----
        st.session_state.messages.append(
            {"role": "user", "content": user_input}
        )

        with st.chat_message("user"):
            st.markdown(user_input)

        # ---- Get RAG answer ----
        with st.spinner("Searching answer..."):

            answer, sources, docs = get_answer(
            question=user_input,
            vector_store=st.session_state.vector_store,
            gemini_key=gemini_key,
            chat_history=st.session_state.messages   # ⭐ ADD THIS
        )

        # ---- Show assistant response ----
        with st.chat_message("assistant"):

            streamed_answer = stream_text(answer)

            if sources:
                st.info("📚 Sources: " + ", ".join(set(sources)))

            st.markdown("### 📌 Relevant Context from PDF")

            for i, doc in enumerate(docs):
                page = doc.metadata.get("page", 0) + 1

                st.markdown(f"**Chunk {i+1} — Page {page}**")
                st.write(doc.page_content)
                st.divider()

            if sources:
                st.info("📚 Sources: " + ", ".join(set(sources)))

            # ⭐ FEATURE 4 — Highlight Context
            st.markdown("### 📌 Relevant Context from PDF")

            for i, doc in enumerate(docs):
                page = doc.metadata.get("page", 0) + 1

                st.markdown(f"**Chunk {i+1} — Page {page}**")
                st.write(doc.page_content)
                st.divider()