import chromadb
import requests

# conect to ChromaDB and create a collection
client = chromadb.Client()
collection = client.get_or_create_collection("docs")


collection.add(
    documents=["LangChain is a framework for LLM apps"],
    ids=["1"]
)

query = "What is LangChain?"

results = collection.query(
    query_texts=[query],
    n_results=2
)

context = "\n".join(results["documents"][0])


prompt = f"""
You are a strict assistant.

Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".
Do not use outside knowledge.

Context:
{context}

Question:
{query}
"""

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "phi3:mini",
        "prompt": prompt,
        "stream": False
    }
)

print(response.json()["response"])