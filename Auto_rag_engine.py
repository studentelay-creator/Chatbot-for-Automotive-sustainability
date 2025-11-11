import os, time, hashlib
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

# Step 1: Load and Chunk PDF
def load_and_chunk(pdf_path, chunk_size=1500, chunk_overlap=100):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    return docs, chunks

# Step 2: Clean Chunks
def clean_chunks(chunks):
    cleaned_chunks = []
    for chunk in chunks:
        if isinstance(chunk, Document):
            text = chunk.page_content
        elif isinstance(chunk, dict) and "page_content" in chunk:
            text = str(chunk["page_content"])
        else:
            text = str(chunk)
        cleaned_text = text.replace("\n", " ").strip()
        cleaned_chunks.append(Document(page_content=cleaned_text))
    return cleaned_chunks

# Step 3: Verify FAISS Index Integrity
def verify_index_integrity(index_path):
    required_files = ["index.faiss", "index.pkl"]
    for fname in required_files:
        if not os.path.exists(os.path.join(index_path, fname)):
            print(f" Missing {fname} in {index_path}")
            return False
    try:
        with open(os.path.join(index_path, "index.pkl"), "rb") as f:
            data = f.read()
            checksum = hashlib.sha256(data).hexdigest()
            print(f" index.pkl checksum: {checksum[:12]}...")
            return True
    except Exception as e:
        print(" Error reading index.pkl:", e)
        return False

# Step 4: Build or Load FAISS Index
def build_or_load_vectorstore(chunks, embedding_model, index_path="faiss_index", trusted=True):
    if trusted and verify_index_integrity(index_path):
        print(" Trusted index found. Loading with deserialization enabled.")
        return FAISS.load_local(index_path, embedding_model, allow_dangerous_deserialization=True)
    else:
        print(" Rebuilding index from scratch...")
        chunks = clean_chunks(chunks)
        vectorstore = FAISS.from_documents(chunks, embedding_model)
        vectorstore.save_local(index_path)
        return vectorstore

# Step 5: Load Embedding Model
def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="intfloat/e5-small-v2",
        model_kwargs={"device": "cpu"}
    )

#  Step 6: Use Ollama for Local LLM
def get_llm():
    return ChatOllama(model="llama3")  # You can also try "mistral", "gemma", etc.

# Step 7: Build RAG Chain
def build_rag_chain(retriever, llm):
    prompt = ChatPromptTemplate.from_template(
        "Use the following context to answer the question.\n\n{context}\n\nQuestion: {question}"
    )

    def retrieve_context(question):
        return retriever.invoke(question)

    return (
        {"context": RunnablePassthrough() | retrieve_context, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )