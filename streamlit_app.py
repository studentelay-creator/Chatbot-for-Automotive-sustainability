import streamlit as st
import os, time
from Auto_rag_engine import (
    load_and_chunk,
    build_or_load_vectorstore,
    get_embedding_model,
    get_llm,
    build_rag_chain
)

st.set_page_config(page_title="Ollama-powered RAG Chatbot", layout="wide")
st.title(" Automotive Sustainability Chatbot")

# Upload and process PDF
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file and "vectorstore" not in st.session_state:
    with open("uploaded.pdf", "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner(" Loading and chunking..."):
        docs, chunks = load_and_chunk("uploaded.pdf")
        st.success(f"Loaded {len(docs)} pages, split into {len(chunks)} chunks.")

    with st.expander(" Preview Chunks"):
        for i, chunk in enumerate(chunks[:5]):
            st.markdown(f"**Chunk {i+1}:**\n{chunk.page_content[:500]}...")

    embedding_model = get_embedding_model()
    vectorstore = build_or_load_vectorstore(chunks, embedding_model, trusted=True)
    st.session_state.vectorstore = vectorstore
    st.session_state.retriever = vectorstore.as_retriever(search_type="similarity", k=5)
    st.session_state.llm = get_llm()
    st.session_state.rag_chain = build_rag_chain(st.session_state.retriever, st.session_state.llm)
    st.session_state.chat_history = []

# Chat interface
if "rag_chain" in st.session_state:
    st.subheader(" Chat with your document")

    # Display chat history
    for i, (q, a, t) in enumerate(st.session_state.chat_history):
        st.markdown(f"** You:** {q}")
        st.markdown(f"** Answer:** {a}")
        st.caption(f"⏱ Response time: {t:.2f}s")

    # Clear chat history button
    if st.button(" Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

    # Input box for next question
    query = st.text_input("Type your next question here:", key=f"query_{len(st.session_state.chat_history)}")

    if query:
        if query.lower().strip() == "exit":
            st.warning(" Session ended. Refresh to start over.")
            st.stop()

        with st.spinner(" Thinking..."):
            start = time.time()
            answer = st.session_state.rag_chain.invoke(query)
            duration = time.time() - start
            st.session_state.chat_history.append((query, answer, duration))
            st.rerun()