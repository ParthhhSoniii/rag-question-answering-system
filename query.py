# query.py

import time
import os
import requests
from typing import List
from dotenv import load_dotenv

from vector_store import VectorStore
from embeddings import generate_embedding


# -------------------------
# Load Environment Variables
# -------------------------

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
HF_LLM_URL = "https://router.huggingface.co/hf-inference/models/google/flan-t5-small"

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}"
}


# -------------------------
# Embedding for Query
# -------------------------

def generate_query_embedding(question: str) -> List[float]:
    print("[DEBUG] Generating query embedding")
    return generate_embedding(question)


# -------------------------
# LLM Call (REAL)
# -------------------------

def call_llm(prompt: str) -> str:
    print("[DEBUG] Calling Hugging Face LLM")

    response = requests.post(
        HF_LLM_URL,
        headers=HEADERS,
        json={"inputs": prompt}
    )

    if response.status_code != 200:
        print("[ERROR] LLM API failed:", response.text)
        return "Failed to generate answer."

    result = response.json()

    # Hugging Face text-generation response format
    if isinstance(result, list) and "generated_text" in result[0]:
        return result[0]["generated_text"]

    return "Answer could not be generated."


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

    # Step 1: Embed the question
    query_embedding = generate_query_embedding(question)

    # Step 2: Retrieve relevant chunks
    results = vector_store.search(query_embedding, top_k=top_k)
    retrieved_texts = [item["text"] for item in results]

    print(f"[DEBUG] Retrieved {len(retrieved_texts)} chunks")

    # Step 3: Build prompt
    context = "\n\n".join(retrieved_texts)
    prompt = f"""
    Answer the question based only on the context below.

    Context:
    {context}

    Question:
    {question}
    """

    # Step 4: Call LLM
    answer = call_llm(prompt)

    latency_ms = (time.time() - start_time) * 1000
    print(f"[DEBUG] Query latency: {latency_ms:.2f} ms")

    return {
        "answer": answer,
        "retrieved_chunks": retrieved_texts,
        "latency_ms": latency_ms
    }
