
import streamlit as st
import os
import tempfile

from src.document_processor import load_pdf, split_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store
from src.rag_pipeline import create_rag_chain


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# =====================================
# 2. SESSION STATE
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# =====================================
# 3. APPLICATION HEADER
# =====================================

st.title("📚 DocuMind AI")

st.caption(
    "Your intelligent AI assistant for document question answering."
)

st.divider()


# =====================================
# 4. SIDEBAR - DOCUMENT UPLOAD
# =====================================

with st.sidebar:

    st.header("📂 Document Manager")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if uploaded_file:

        st.success(f"Selected: {uploaded_file.name}")

        if st.button(
            "🚀 Process Document",
            use_container_width=True
        ):

            temp_path = None

            try:

                with st.spinner("Processing your document..."):

                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    # Load PDF
                    documents = load_pdf(temp_path)

                    # Split into chunks
                    chunks = split_documents(documents)

                    # Load embedding model
                    embeddings = get_embedding_model()

                    # Create FAISS database
                    vector_store = create_vector_store(
                        chunks,
                        embeddings
                    )

                    # Save in session state
                    st.session_state.vector_store = vector_store

                    st.session_state.processed_file = uploaded_file.name

                    # Reset old conversation
                    st.session_state.messages = []

                st.success("Document processed successfully!")

                st.rerun()

            except Exception as e:

                st.error(f"Processing error: {e}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    st.divider()

    st.subheader("⚙️ Application Settings")

    st.write("🤖 LLM: Groq")
    st.write("🗄️ Vector Database: FAISS")
    st.write("🔤 Embeddings: Hugging Face")

    if st.session_state.processed_file:

        st.divider()

        st.subheader("📄 Active Document")

        st.write(st.session_state.processed_file)

        if st.button("Clear Document", use_container_width=True):

            st.session_state.vector_store = None
            st.session_state.processed_file = None
            st.session_state.messages = []

            st.rerun()


# =====================================
# 5. MAIN CHAT INTERFACE
# =====================================

st.subheader("💬 Chat with your document")

if st.session_state.vector_store is None:

    st.info(
        "👈 Upload a PDF document and click "
        "'Process Document' to get started."
    )

else:

    st.success(
        f"Ready to answer questions about "
        f"{st.session_state.processed_file}"
    )


# =====================================
# 6. DISPLAY CHAT HISTORY
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📖 View Sources"):

                for source in message["sources"]:

                    st.markdown(
                        f"**Page {source['page']}**"
                    )

                    st.write(source["content"][:500])


# =====================================
# 7. CHAT INPUT AND RAG PIPELINE
# =====================================

prompt = st.chat_input(
    "Ask a question about your document..."
)

if prompt:

    if st.session_state.vector_store is None:

        st.warning("Please upload and process a PDF first.")

    else:

        # Display user question
        with st.chat_message("user"):
            st.markdown(prompt)

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("🤖 Finding your answer..."):

                try:

                    rag_chain = create_rag_chain(
                        st.session_state.vector_store
                    )

                    answer, sources = rag_chain(prompt)

                    st.markdown(answer)

                    with st.expander("📖 View Sources"):

                        for source in sources:

                            st.markdown(
                                f"**Page {source['page']}**"
                            )

                            st.write(source["content"][:500])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"Error generating answer: {e}")
