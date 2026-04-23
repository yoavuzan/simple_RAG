from sentence_transformers import SentenceTransformer

class LocalEmbeddings:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        # returns a list of embeddings (lists of floats)
        embeddings = self.model.encode(texts)
        return embeddings.tolist()

    def embed_query(self, text):
        # returns a single embedding (list of floats)
        embedding = self.model.encode(text)
        return embedding.tolist()

if __name__ == "__main__":
    # Test the embedding function
    try:
        embedder = LocalEmbeddings()
        sample_text = "What is LangChain?"
        embedding = embedder.embed_query(sample_text)
        print(f"Embedding successful! Vector length: {len(embedding)}")
        print(f"Sample values: {embedding[:5]}")
    except Exception as e:
        print(f"Error initializing sentence-transformers: {e}")
