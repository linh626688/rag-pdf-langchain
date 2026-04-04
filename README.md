---
title: DocChat RAG PDF
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.38.0
app_file: app.py
pinned: false
---

# DocChat - PDF Question Answering

DocChat is a Streamlit RAG application that lets users upload a PDF and ask grounded questions with source citations.

## Features

- PDF upload and parsing with `PyPDFLoader`
- Chunking via `RecursiveCharacterTextSplitter`
- Embeddings with Gemini (`models/gemini-embedding-001`)
- Retrieval with Chroma (`k=4`)
- Conversational RAG chain with chat history
- Source citation rendering (page-level)
- LangSmith tracing support

## Local setup

1. Create and activate a Python 3.11 virtual environment.
2. Install dependencies:
   - `python -m pip install -r requirements.txt`
3. Create `.env` from `.env.example` and fill values.
4. Run app:
   - `python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501`

## Hugging Face Spaces deployment

1. Create a new Space:
   - SDK: `Streamlit`
   - Python: `3.11`
2. Push this project folder (`docchat`) as the repository root of the Space.
3. In Space `Settings -> Variables and secrets`, add:
   - `GOOGLE_API_KEY`
   - `LANGCHAIN_TRACING_V2` = `true`
   - `LANGCHAIN_ENDPOINT` = `https://api.smith.langchain.com`
   - `LANGCHAIN_API_KEY`
   - `LANGCHAIN_PROJECT` = `Rag PDF Tracing`
4. Trigger a rebuild or push a new commit.
5. Open the app, upload a PDF, ask at least one question.

## Verify LangSmith traces

- Open LangSmith and select project `Rag PDF Tracing`.
- Use `Tracing -> Runs` with time filter `Last 1 hour`.
- You should see runs after each question in the app.

## Notes

- `chroma_db/` is local persistent storage and is ignored by git.
- If build logs show telemetry warnings from Chroma/PostHog, keep `posthog==2.4.2` pinned in `requirements.txt`.
