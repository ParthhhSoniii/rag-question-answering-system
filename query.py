# query.py

import time
from typing import List
from transformers import pipeline

from vector_store import VectorStore
from embeddings import generate_embedding


# -------------------------
# Load LLM (CPU, local)
# -------------------------

llm = pipeline(
    "text-generation",
    model="google/flan-t5-small",
    max_new_tokens=150
)


# -------------------------
# Embedding for Query
# -------------------------

def generate_query_embedding(question: str) -> List[float]:
    print("[DEBUG] Generating query embedding")
    return generate_embedding(question)


# -------------------------
# LLM Call
# -------------------------

def call_llm(prompt: str) -> str:
    print("[DEBUG] Calling local LLM")
    output = llm(prompt,
                max_length=30, # keeps the answer Precise and short
                do_sample=False)
    return output[0]["generated_text"]


# -------------------------
# Main Query Function
# -------------------------

def answer_question(
    question: str,
    vector_store: VectorStore,
    top_k: int = 3
) -> dict:
    print("[DEBUG] Answering question")

    start_time = time.time()

    # Step 1: Embed question
    query_embedding = generate_query_embedding(question)

    # Step 2: Retrieve chunks
    results = vector_store.search(query_embedding, top_k=top_k)
    retrieved_texts = [item["text"] for item in results]

    print(f"[DEBUG] Retrieved {len(retrieved_texts)} chunks")

    # Step 3: Prompt
    context = "\n\n".join(retrieved_texts)
    prompt = (
        "Answer the question in ONE short sentence using only the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n"
    )

    # Step 4: Generate answer
    answer = call_llm(prompt)

    latency_ms = (time.time() - start_time) * 1000
    print(f"[DEBUG] Query latency: {latency_ms:.2f} ms")

    return {
        "answer": answer,
        "retrieved_chunks": retrieved_texts,
        "latency_ms": latency_ms
    }
