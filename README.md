# Upgrade – Hybrid RAG Chatbot

## Project Overview
Upgrade is an AI-powered document chatbot that allows users to upload multiple PDF and Word documents and ask questions based on their content. It also supports website URLs for extracting information.

The project uses Retrieval-Augmented Generation (RAG) to retrieve relevant information and generate answers using Google Gemini.

## Features
- Upload multiple PDF files.
- Upload Word (DOCX) files.
- Extract content from website URLs.
- Ask questions about uploaded documents.
- Search across all documents or select a specific document.
- Hybrid search using BM25 and ChromaDB.
- Generate answers using Google Gemini.
- Display source names and page references.
- Split documents into chunks for better retrieval.

## Technologies Used
- Python
- Streamlit
- LangChain
- Google Gemini
- ChromaDB
- BM25
- PyPDF
- python-docx
- BeautifulSoup
- Requests

## Project Structure
```text
upgrade/
├── app.py
├── requirements.txt
├── .env
└── l1/
    ├── __init__.py
    ├── pdf_loader.py
    ├── docx_loader.py
    ├── web_loader.py
    ├── ingestion_pipeline.py
    ├── hybrid_engine.py
    └── hybrid_search.py
```

## Installation and Setup

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd upgrade
```

### 2. Create a virtual environment
```bash
python -m venv .venv
```

### 3. Activate the environment (Windows)
```bash
.venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure environment variables
Create a `.env` file in the project root and add your Google API key:
```env
GOOGLE_API_KEY=your_google_api_key
```

Do not commit your `.env` file or expose your API key.

### 6. Run the application
```bash
streamlit run app.py
```

## How It Works
1. The user uploads documents or provides website URLs.
2. The application extracts text and metadata.
3. Extracted text is split into smaller chunks.
4. Gemini creates embeddings for semantic search.
5. ChromaDB stores and searches vector embeddings.
6. BM25 performs keyword-based retrieval.
7. Hybrid retrieval combines relevant search results.
8. Gemini generates an answer using the retrieved context.
9. The application displays the answer with source references.

## Future Improvements
- User authentication.
- Private document storage for each user.
- Persistent chat history.
- Improved document management.
- Support for additional document formats.

