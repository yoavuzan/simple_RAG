import chromadb
import requests
from Embeddings import LocalEmbeddings


def search_docs(query_text, collection_name="simple_rag_docs", n_results=3):
    # 1. Initialize components
    embedder = LocalEmbeddings()
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name=collection_name)

    # 2. Embed the query
    query_embedding = embedder.embed_query(query_text)

    # 3. Retrieve relevant chunks
    results = collection.query(query_embeddings=[query_embedding], n_results=n_results)

    # Format results for return
    formatted_results = []
    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metadatas, distances):
        formatted_results.append(
            {
                "content": doc,
                "source": meta.get("source", "Unknown"),
                "score": 1 - dist,  # Simple similarity score
            }
        )

    return formatted_results


def query_rag(query_text, collection_name="simple_rag_docs"):
    # 1. Initialize components
    embedder = LocalEmbeddings()
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name=collection_name, )

    # 2. Embed the query
    query_embedding = embedder.embed_query(query_text)

    # 3. Retrieve relevant chunks
    results = collection.query(query_embeddings=[query_embedding], n_results=3)

    # Extract documents and metadata to format enriched context
    retrieved_docs = results.get("documents", [[]])[0]
    retrieved_metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    context_parts = []
    for doc, meta, dist in zip(retrieved_docs, retrieved_metadatas, distances):
        source = meta.get("source", "Unknown Source")
        chunk_index = meta.get("chunk_index", "N/A")
        score = 1 - dist
        context_parts.append(f"--- DOCUMENT: {source} (Chunk: {chunk_index}, Relevance: {score:.2f}) ---\n{doc}")

    context = "\n\n".join(context_parts)

    # 4. Prompt Engineering
    prompt = f"""
You are a strict retrieval-based assistant.

INSTRUCTIONS:
1. Use ONLY the provided context to answer the question.
2. Do NOT use prior knowledge.
3. If the answer is not in the context, say: "I'm sorry, but I don't have enough information in the provided context to answer that."
4. CITATIONS: You MUST cite the source filename for every fact you state using the format [filename.pdf]. Use the EXACT filename given in the "DOCUMENT:" header.
5. Do NOT invent source names like "Source1" or "Document A".
6. Be concise and professional.

Context:
{context}

Question:
{query_text}

Answer (citing sources as [filename.pdf]):
"""
    print(f"Generated prompt for LLM:\n{prompt}\n{'='*50}")
    # 5. Call LLM (Ollama)
    try:
        # response = requests.post(
        #     "http://localhost:11434/api/generate",
        #     json={"model": "phi3:mini", "prompt": prompt, "stream": False},
        # )
        # response.raise_for_status()
        # return response.json().get("response", "No response received.")
        #RUN WITH GEMINI INSTEAD
        from GeminiClient import GeminiClient
        client = GeminiClient()
        return client.generate(prompt)

    except Exception as e:
        return f"Error connecting to Gemini: {e}"


if __name__ == "__main__":
    user_query = input("Enter your question: ")
    answer = query_rag(user_query)
    print("\n" + "=" * 50)
    print("RESPONSE:")
    print(answer)
    print("=" * 50)
