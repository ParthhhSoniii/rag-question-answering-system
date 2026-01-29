# main.py

import os
import uuid ## used to generated unique ids
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException

from schemas import QuestionRequest, AnswerResponse
from vector_store import VectorStore
from ingest import ingest_document
from query import answer_question


# -------------------------
# App Initialization
# -------------------------

app = FastAPI(title="RAG-Based Question Answering API")

# Directory to store uploaded files
UPLOAD_DIR = "data"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize Vector Store (embedding dimension must match embedding model)
EMBEDDING_DIM = 384
vector_store = VectorStore(embedding_dim=EMBEDDING_DIM)


# -------------------------
# Health Check
# -------------------------

@app.get("/health")
def health_check():
    return {"status": "OK"}


# -------------------------
# Document Upload Endpoint
# -------------------------

'''
# UploadFile is a class provided by FastAPI --> The incoming data is a FILE, not text, not JSON  
  ... --> Ellipse ,it means this field is mandatory and if File is not uploaded FastAPI automatically throughs error
'''

@app.post("/upload")
def upload_document(
    background_tasks: BackgroundTasks, 
    file: UploadFile = File(...) 
):
    print("[DEBUG] Upload request received")

    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported")

    document_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{document_id}_{file.filename}")

    with open(file_path, "wb") as f:
        f.write(file.file.read()) #“Save the uploaded file to disk.”
        #      Variable_Name.file.read() --> reads the content of the uploaded file

    print(f"[DEBUG] File saved at {file_path}")

    # Background ingestion
    background_tasks.add_task( # does wait for it to get over, it runs in background and return statement is executed
        ingest_document,
        file_path,             #? path of the file saved on disk why to pass loc
        vector_store,
        document_id            #? unique id of the document
    )

    return {
        "message": "Document uploaded successfully. Ingestion started.",
        "document_id": document_id
    }


# -------------------------
# Question Answering Endpoint
# -------------------------

@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    print("[DEBUG] Question received")

    result = answer_question(
        question=request.question,
        vector_store=vector_store,
        top_k=request.top_k
    )

    return AnswerResponse(**result)
