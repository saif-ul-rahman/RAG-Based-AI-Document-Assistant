# AI Document Assistant - RAG Based

## Project Overview

AI Document Assistant is a Python-based application designed to process documents and use AI techniques to retrieve and understand information from documents.

The project uses document processing, embeddings, Retrieval-Augmented Generation (RAG), and vector storage.

## Project Structure

```text
AI Document Assistant/
│
├── .vscode/
├── data/
├── screenshots/
│   └── UI.png
│
├── src/
│   ├── __pycache__/
│   ├── __init__.py
│   ├── document_processor.py
│   ├── embeddings.py
│   ├── rag_pipeline.py
│   └── vector_store.py
│
├── venv/
├── .env
├── requirements.txt
├── README.md
├── .gitignore
├── app.py
├── test_document_processing.py
└── test_groq.py
```

## Project Screenshot

This screenshot shows the project UI.

![AI Document Assistant Screenshot](screenshots/UI.png)

## Technologies Used

- Python
- Artificial Intelligence (AI)
- Large Language Models (LLMs)
- Embeddings
- Retrieval-Augmented Generation (RAG)
- Vector Store
- Groq

## Files and Folders Description

- `app.py` - Main application file.
- `document_processor.py` - Handles document processing.
- `embeddings.py` - Handles text embeddings.
- `rag_pipeline.py` - Implements the RAG pipeline.
- `vector_store.py` - Handles vector storage.
- `test_document_processing.py` - Tests document processing.
- `test_groq.py` - Tests Groq integration.
- `data/` - Stores project data.
- `screenshots/` - Contains project screenshots.
- `.env` - Stores environment variables and API keys.
- `.gitignore` - Specifies files ignored by Git.
- `venv/` - Python virtual environment.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/saif-ul-rahman/RAG-Based-AI-Document-Assistant
```

### 2. Navigate to the Project Folder

```bash
cd RAG-Based-AI-Document-Assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

For Linux and macOS:

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file and add the required API keys and environment variables.

**Important:** Never upload your secret API keys to GitHub.

## Run the Application

```bash
python app.py
```

## Run Tests

Run document processing tests:

```bash
python -m pytest test_document_processing.py
```

Run Groq tests:

```bash
python -m pytest test_groq.py
```

## Future Improvements

- Improve document processing.
- Enhance the RAG pipeline.
- Improve vector search functionality.
- Support additional document formats.
- Improve the user interface.

## Author

Developed as an AI Document Assistant project.
