
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

def get_embedding_model():
    """
    Initialize the Hugging Face embedding model.
    """

    hf_token = os.getenv("HF_TOKEN")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            
            "device": "cpu",
            "token": hf_token
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    return embeddings
