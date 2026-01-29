# RAG-Based Question Answering System

## 📌 Project Overview
This project implements a **Retrieval-Augmented Generation (RAG)** system that allows users to upload documents and ask questions based strictly on the uploaded content.

The system is built to demonstrate **applied AI system design**, combining embeddings, vector similarity search, background processing, and LLM-based answer generation through a clean API.

---

## 🎯 Objective
To build an end-to-end RAG pipeline that:
- Accepts documents (PDF, TXT)
- Chunks and embeds document text
- Stores embeddings in a vector store
- Retrieves relevant chunks for a user query
- Generates answers using an LLM
- Exposes everything via a FastAPI API

---

## 🧠 System Architecture

**High-level flow:**

1. User uploads a document
2. Text is extracted and chunked
3. Each chunk is converted into a vector embedding
4. Embeddings are stored in a FAISS vector index
5. User asks a question
6. Relevant chunks are retrieved using vector similarity search
7. A local LLM generates an answer using retrieved context

---

## 🔧 Key Design Decisions

### Chunking Strategy
- **Chunk size:** ~300 words
- Preserves semantic context
- Avoids overly large embeddings
- Balances retrieval accuracy and performance

### Embeddings
- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Type:** Local, CPU-only
- **Embedding size:** 384 dimensions
- Chosen for speed, stability, and reproducibility

### Vector Store
- **FAISS (IndexFlatL2)**
- In-memory vector storage
- Fast similarity search for small–medium document collections

### LLM
- **Model:** `google/flan-t5-small` (local, CPU)
- Lightweight and fast
- Used to prioritize **retrieval correctness** over fluent generation
- Output is post-processed to reduce verbosity

---

## 📊 Metrics Awareness

### Tracked Metric
- **Query Latency (ms)**  
  Measured from receiving a question to generating an answer.

### Observed Retrieval Failure Case
When a user asks a question not present in the uploaded document, the system retrieves semantically similar chunks, leading to vague or incomplete answers.  
This highlights a known limitation of retrieval-based systems when source data lacks relevant information.

---

## 🚀 API Endpoints

### Health Check

GET /health


---

### Upload Document


POST /upload
- Accepts PDF or TXT files
- Triggers background ingestion (non-blocking)

---

### Ask Question

POST /ask


**Request Body Example:**
```json
{
  "question": "What sensors are used in the prototype?",
  "top_k": 1
}

Response:

{
  "answer": "...",
  "retrieved_chunks": ["..."],
  "latency_ms": 540.2
}

⚙️ Tech Stack

    FastAPI – API framework

    FAISS – Vector similarity search

    Sentence-Transformers – Local embeddings

    Transformers (FLAN-T5) – Local LLM

    Pydantic – Request validation

    Uvicorn – ASGI server

🛠️ Setup Instructions

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the server
uvicorn main:app --reload

Swagger UI:

http://127.0.0.1:8000/docs

✅ Project Status

✔ Document ingestion working
✔ Embeddings generated correctly
✔ FAISS retrieval verified
✔ LLM answer generation functional
✔ End-to-end RAG pipeline tested
📌 Notes

    .env is excluded via .gitignore

    FAISS index is in-memory

    The system emphasizes clarity, correctness, and explainability

    External APIs were avoided to ensure reliability

🏁 Final Summary

This project demonstrates a complete, production-style RAG system using local embeddings and FAISS-based retrieval, exposed via a clean FastAPI interface with attention to chunking strategy, retrieval quality, latency tracking, and system design clarity.