from sentence_transformers import SentenceTransformer

# Load model once (CPU-friendly)
model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embedding(text: str) -> list:
    embedding = model.encode(text)
    return embedding.tolist()
