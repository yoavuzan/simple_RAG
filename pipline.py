import chromadb
from chunking import process_documents
from Embeddings import LocalEmbeddings

def run_pipeline(docs_directory="document", collection_name="simple_rag_docs"):
    # 1. Initialize Embeddings and ChromaDB
    print("Initializing components...")
    embedder = LocalEmbeddings()
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name=collection_name)

    # 2. Process documents (Extract and Chunk)
    print(f"Processing documents in '{docs_directory}'...")
    all_chunks_data = process_documents(docs_directory)

    # 3. Prepare data for ChromaDB
    documents = []
    embeddings = []
    metadatas = []
    ids = []

    chunk_count = 0
    for filename, chunks in all_chunks_data.items():
        print(f"Embedding chunks for {filename}...")
        # Embed chunks in batch
        chunk_embeddings = embedder.embed_documents(chunks)
        
        for i, (chunk, embedding) in enumerate(zip(chunks, chunk_embeddings)):
            documents.append(chunk)
            embeddings.append(embedding)
            metadatas.append({"source": filename, "chunk_index": i})
            ids.append(f"{filename}_{i}")
            chunk_count += 1

    # 4. Add to ChromaDB
    if documents:
        print(f"Adding {chunk_count} chunks to ChromaDB...")
        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        print("Pipeline execution completed successfully.")
    else:
        print("No documents found to process.")

if __name__ == "__main__":
    run_pipeline()
