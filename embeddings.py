import os
import requests
from dotenv import load_dotenv

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

HF_API_URL = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{HF_MODEL}" # this url only meant to be used progammtically with API Key and not in browser
            #    https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}"
}


def generate_embedding(text: str) -> list:
    print("[DEBUG] Generating embedding for text length:", len(text))
    """
    Converts text into a 384-dim embedding using Hugging Face Inference API
    """
    print("[DEBUG] Calling Hugging Face Embedding API")

    response = requests.post( # generates request to HF API
        HF_API_URL,
        headers=HEADERS,
        json={"inputs": text}
    )

    if response.status_code != 200:
        raise Exception(f"HF API Error: {response.text}")

    embedding = response.json()

    print("[DEBUG] Raw embedding type:", type(embedding))
    print("[DEBUG] Raw embedding length:", len(embedding))

    # HF returns nested list → flatten it
    if isinstance(embedding[0], list):
        print("[DEBUG] Detected nested embedding, flattening")
        embedding = embedding[0]
        print("[DEBUG] Flattened embedding length:", len(embedding))

    return embedding
