from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        # We use a lightweight, fast model suitable for CPU execution
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encodes a list of strings into a list of vectors."""
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()
