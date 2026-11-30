
from pathlib import Path

from langchain_community.vectorstores import FAISS


def create_vector_store(chunks, embeddings):
    """
    Convert document chunks into embeddings
    and store them in FAISS.
    """

    if not chunks:
        raise ValueError("No document chunks provided.")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    print("FAISS vector database created successfully.")

    return vector_store


def save_vector_store(vector_store, folder_path="data/faiss_index"):
    """
    Save the FAISS database locally.
    """

    Path(folder_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(folder_path)

    print(f"Vector database saved at: {folder_path}")
