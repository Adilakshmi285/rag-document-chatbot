# RAG Document Chatbot

A chatbot that answers questions from your PDF documents and shows page-level citations.

## Features
- Upload one or more PDFs and ask questions in a chat
- Answers come only from your documents, with the file name and page number
- Says "not found in the documents" when the answer is missing, to reduce hallucination
- Remembers the conversation, so follow-up questions work
- Adjustable chunk size, overlap and top-k settings in the sidebar

## Tech Stack
Python, ChromaDB, LangChain text splitter, Groq LLM, Streamlit, Docker

## How it works
1. PDFs are split into chunks page by page
2. Each chunk is converted to an embedding and stored in ChromaDB
3. The question is embedded and the most similar chunks are retrieved
4. The LLM answers using only those chunks and cites the sources

## Run locally
1. Install packages:

    pip install -r requirements.txt

2. Create a file named .env with your Groq API key:

    GROQ_API_KEY=your_key_here
    GROQ_MODEL=llama-3.3-70b-versatile

3. Start the app:

    streamlit run app.py

## Run with Docker

    docker build -t rag-chatbot .
    docker run -p 8501:8501 --env-file .env rag-chatbot
