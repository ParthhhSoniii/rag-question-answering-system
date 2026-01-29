RAG-Based Question Answering System

Objective
---------
To build an API-based Retrieval-Augmented Generation (RAG) system that allows users to upload documents and ask questions grounded strictly in the uploaded content.

This project evaluates applied AI skills including embeddings, vector search, background jobs, API design, and system explanation.

--------------------------------------------------

System Overview
---------------
The system follows a standard RAG pipeline:

1. Documents are uploaded and processed asynchronously
2. Text is split into chunks
3. Each chunk is converted into a vector embedding
4. Embeddings are stored in a vector database (FAISS)
5. User queries retrieve relevant chunks via similarity search
6. A language model generates answers using the retrieved context

The entire pipeline is exposed through a FastAPI-based REST API.

--------------------------------------------------

Architecture
------------
Client
 └──> FastAPI
        ├── /upload  → Background ingestion
        │              └── Text extraction → Chunking → Embeddings → FAISS
        └── /ask     → Query embedding → Vector search → LLM answer

--------------------------------------------------

Tech Stack
----------
- FastAPI – API framework
- FAISS – Local vector similarity search
- Hugging Face Inference API
  - Embeddings: sentence-transformers/all-MiniLM-L6-v2
  - LLM: google/flan-t5-small
- Pydantic – Request validation
- Uvicorn – ASGI server
- Python – Core language

--------------------------------------------------

Core Functionalities
-------------------

Document Upload
- Supports PDF and TXT formats
- Documents are processed using background tasks
- Text is chunked and embedded
- Embeddings and metadata are stored in FAISS

Question Answering
- User question is embedded
- Top-k relevant chunks are retrieved using vector similarity
- Retrieved chunks are passed as context to an LLM
- Final answer is generated based on document context

--------------------------------------------------

Chunking Strategy
-----------------
Chunk size: approximately 300 words

Reasoning:
- Large enough to preserve semantic context
- Small enough to avoid embedding noise
- Works well with sentence-level embedding models
- Balances retrieval accuracy and performance

--------------------------------------------------

Retrieval Quality
-----------------
Retrieval quality is assessed based on:
- Relevance of retrieved chunks to the query
- Correct semantic matching via vector similarity

Observed Retrieval Failure Case:
When a user asks a question that is not present in the uploaded document, the system retrieves loosely related chunks and the LLM generates a vague response. This behavior is expected and highlights the limitation of retrieval-based systems when information is missing.

--------------------------------------------------

Metrics Tracked
---------------
Query Latency (milliseconds)

Latency is measured from query receipt to answer generation. This metric helps evaluate system responsiveness and end-to-end performance.

--------------------------------------------------

API Endpoints
-------------

Health Check
GET /health

Upload Document
POST /upload
- Accepts multipart file upload (PDF or TXT)
- Triggers background ingestion

Ask Question
POST /ask

Request Body Example:
{
  "question": "Your question here",
  "top_k": 3
}

--------------------------------------------------

Setup Instructions
------------------

1. Clone the Repository
git clone <repository-url>
cd <repository-name>

2. Create Virtual Environment
python3 -m venv venv
source venv/bin/activate

3. Install Dependencies
pip install -r requirements.txt

4. Environment Variables
Create a .env file with:
HF_API_KEY=your_huggingface_api_key

5. Run the Server
uvicorn main:app --reload

Open Swagger UI:
http://127.0.0.1:8000/docs

--------------------------------------------------

Notes
-----
- .env is excluded using .gitignore
- FAISS is used as a local vector store
- A lightweight LLM is used to emphasize retrieval quality over generation fluency
- The system design allows easy replacement of models or vector stores

--------------------------------------------------

Future Improvements
-------------------
- Persistent FAISS index
- Improved prompt engineering
- Chunk overlap strategies
- Cloud deployment
- Authentication and advanced rate limiting
