# schemas.py

from pydantic import BaseModel, Field, validator
from typing import List, Optional


# -------------------------
# Request Schemas
# -------------------------
'''
... --> Ellipsis indicates that this Field Must be Executed
description --> Not physical significant, shows up in UI
top_k--> Shortlist top k chunks from the vector DB

optional --> Field in not mandatory, if skipped, default value is used

@validator --> Custom validation logic for fields(Contraints)
makes the def question_must_not_be_empty() (run automatically)/(a class method)



'''

class QuestionRequest(BaseModel):
    question: str = Field(..., description="User question for RAG system") 
    top_k: Optional[int] = Field(default=3, description="Number of chunks to retrieve")

    @validator("question")
    def question_must_not_be_empty(cls, value):
        print("[DEBUG] Validating question input")
        if not value or not value.strip():
            raise ValueError("Question cannot be empty")
        return value



# -------------------------
# Response Schemas
# -------------------------

class AnswerResponse(BaseModel):
    answer: str
    retrieved_chunks: Optional[List[str]] = None
    latency_ms: Optional[float] = None

    def debug_print(self):
        print("[DEBUG] AnswerResponse created")
        print(f"[DEBUG] Answer length: {len(self.answer)} characters")
        if self.retrieved_chunks:
            print(f"[DEBUG] Retrieved chunks count: {len(self.retrieved_chunks)}")
        if self.latency_ms:
            print(f"[DEBUG] Latency: {self.latency_ms} ms")
