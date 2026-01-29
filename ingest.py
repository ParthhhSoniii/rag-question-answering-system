# ingest.py

import os
from typing import List
from PyPDF2 import PdfReader

from vector_store import VectorStore


# -------------------------
# Text Extraction
# -------------------------

def load_document(file_path: str) -> str:
    print(f"[DEBUG] Loading document: {file_path}")

    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

    elif file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""

    else:
        raise ValueError("Unsupported file format")

    print(f"[DEBUG] Extracted text length: {len(text)} characters")
    return text


# -------------------------
# Chunking Logic
# -------------------------

def chunk_text(text: str, chunk_size: int = 300) -> List[str]:
    print("[DEBUG] Chunking text")

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    print(f"[DEBUG] Total chunks created: {len(chunks)}")
    return chunks


# -------------------------
# Embedding Generation
# -------------------------

def generate_embeddings(chunks: List[str]) -> List[List[float]]:
    print("[DEBUG] Generating embeddings")

    embeddings = []

    for chunk in chunks:
        # Replace this with your actual embedding API call
        embedding = fake_embedding_api(chunk) # -> List[float]
        embeddings.append(embedding)

    print("[DEBUG] Embeddings generated")
    return embeddings


def fake_embedding_api(text: str) -> List[float]:
    """
    TEMPORARY placeholder.
    Replace with real embedding API later.
    """
    return [0.0] * 768  # example embedding size


# -------------------------
# Main Ingestion Function
# -------------------------

def ingest_document(
    file_path: str,
    vector_store: VectorStore,
    document_id: str
):
    print(f"[DEBUG] Ingesting document: {document_id}")

    text = load_document(file_path)
    chunks = chunk_text(text)

    embeddings = generate_embeddings(chunks)

    metadatas = []
    for idx, chunk in enumerate(chunks):
        metadatas.append({
            "document_id": document_id,
            "chunk_id": idx,
            "text": chunk
        })

    vector_store.add_embeddings(embeddings, metadatas)

    print("[DEBUG] Document ingestion completed")
