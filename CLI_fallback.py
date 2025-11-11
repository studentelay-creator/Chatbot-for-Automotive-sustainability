from Auto_rag_engine import (
    load_and_chunk,
    build_or_load_vectorstore,
    get_embedding_model,
    get_llm,
    build_rag_chain
)
import time

def chat():
    docs, chunks = load_and_chunk("Automotive_Sustainability.pdf")
    embedding_model = get_embedding_model()
    vectorstore = build_or_load_vectorstore(chunks, embedding_model, trusted=True)
    retriever = vectorstore.as_retriever(search_type="similarity", k=5)
    llm = get_llm()
    rag_chain = build_rag_chain(retriever, llm)

    print("\n Ollama-powered Automotive Chatbot (type 'exit' to quit)\n")
    while True:
        query = input(" Ask a question: ")
        if query.lower() in ["exit", "quit"]:
            print(" Goodbye!")
            break
        start = time.time()
        response = rag_chain.invoke(query)
        print(f"\n {response}\n Response time: {time.time() - start:.2f}s\n")

if __name__ == "__main__":
    chat()