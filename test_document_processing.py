
from src.document_processor import load_pdf, split_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store, save_vector_store


def main():

    # STEP 1: Load PDF
    pdf_path = "data/sample.pdf"

    print("\n1. Loading PDF...")

    documents = load_pdf(pdf_path)

    # STEP 2: Split documents
    print("\n2. Splitting documents...")

    chunks = split_documents(documents)

    # STEP 3: Create embeddings
    print("\n3. Loading embedding model...")

    embeddings = get_embedding_model()

    # STEP 4: Create FAISS database
    print("\n4. Creating FAISS database...")

    vector_store = create_vector_store(
        chunks,
        embeddings
    )

    # STEP 5: Save database
    print("\n5. Saving vector database...")

    save_vector_store(vector_store)

    # STEP 6: Test similarity search
    print("\n6. Testing document search...")

    question = "What is the main topic of this document?"

    results = vector_store.similarity_search(
        question,
        k=3
    )

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}:")
        print("Page:", result.metadata.get("page", "Unknown"))
        print("Content:", result.page_content[:500])

    print("\nDocument processing completed successfully!")


if __name__ == "__main__":
    main()
