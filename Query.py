import chromadb
import requests
from Embeddings import LocalEmbeddings

def query_rag(query_text, collection_name="simple_rag_docs"):
    # 1. Initialize components
    embedder = LocalEmbeddings()
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name=collection_name)

    # 2. Embed the query
    print(f"Querying: {query_text}")
    query_embedding = embedder.embed_query(query_text)

    # 3. Retrieve relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    # Extract documents and format context
    retrieved_docs = results.get("documents", [[]])[0]
    context = "\n\n".join(retrieved_docs)

    # 4. Prompt Engineering
    prompt = f"""
You are a knowledgeable assistant. Use the provided context to answer the question accurately.

Instructions:
- Answer ONLY based on the context.
- If the answer is not in the context, say "I'm sorry, but I don't have enough information in the provided context to answer that."
- Be concise and professional.

Context:
{context}

Question:
{query_text}

Answer:
"""

    # 5. Call LLM (Ollama)
    print("Generating answer...")
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi3:mini",
                "prompt": prompt,
                "stream": False
            }
        )
        response.raise_for_status()
        return response.json().get("response", "No response received.")
    except Exception as e:
        return f"Error connecting to Ollama: {e}"

if __name__ == "__main__":
    user_query = input("Enter your question: ")
    answer = query_rag(user_query)
    print("\n" + "="*50)
    print("RESPONSE:")
    print(answer)
    print("="*50)
