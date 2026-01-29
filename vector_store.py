# vector_store.py

import faiss
import numpy as np
from typing import List, Dict


class VectorStore:
    def __init__(self, embedding_dim: int):
        print("[DEBUG] Initializing FAISS vector store")

        self.embedding_dim = embedding_dim

        # Using L2 distance (simple and sufficient)
        self.index = faiss.IndexFlatL2(embedding_dim) # just creates space in memory of length embedding_dim

        # Metadata storage (parallel to FAISS index)
        self.metadata: List[Dict] = []

        print("[DEBUG] FAISS index created")

    def add_embeddings(self, embeddings: List[List[float]], metadatas: List[Dict]):
        print("[DEBUG] Adding embeddings to vector store")

        print("[DEBUG] FAISS index expects dim:", self.index.d)
        # Convert embeddings to numpy array
        embedding_array = np.array(embeddings).astype("float32") # embeddings is list of list of floats
        print("[DEBUG] Embedding array shape:", embedding_array.shape)

        # Add embeddings to FAISS index
        self.index.add(embedding_array)

        # Store metadata
        self.metadata.extend(metadatas)

        print(f"[DEBUG] Total vectors stored: {self.index.ntotal}")

    def search(self, query_embedding: List[float], top_k: int = 3) -> List[Dict]:
        print("[DEBUG] Searching vector store")

        # Convert query embedding to numpy array
        query_array = np.array([query_embedding]).astype("float32")

        # Perform similarity search
        distances, indices = self.index.search(query_array, top_k) # indices stores the index of best k matching embeddings Eg indices = [[3,1]]

        print(f"[DEBUG] Retrieved indices: {indices}")

        results = []

        for idx in indices[0]:
            if idx < len(self.metadata):
                results.append(self.metadata[idx])
            else:
                print(f"[WARNING] Index {idx} out of bounds for metadata storage")  

        print(f"[DEBUG] Retrieved {len(results)} chunks")

        return results
