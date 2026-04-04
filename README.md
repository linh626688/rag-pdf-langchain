DocChat — PDF Question-Answering Chatbot
========================================

## What this repo delivers

- A Streamlit UI that lets users upload a PDF, chunk/index it with LangChain/Chroma, and chat via a conversational retrieval chain backed by Gemini (via `langchain-google-genai`).
- A reusable RAG pipeline split across `rag/loader.py`, `rag/embedder.py`, `rag/chain.py`, `rag/prompts.py`, plus helpers/tests that reaffirm the PRD-backed user stories (upload, cite pages, avoid hallucinations, honor history).
- A deterministic dependency stack pinned in `requirements.txt` so that Python 3.11 environments can reproduce the workspace exactly.

## Local development

1. Install Python 3.11.x (recommended 3.11.9) and create a virtualenv inside the repo: `python -m venv .venv3119`.
2. Activate the venv (`.\\.venv3119\\Scripts\\activate`) and install dependencies: `.\\.venv3119\\Scripts\\python.exe -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env`, then fill in your Google/GenAI and LangSmith credentials.
4. Run the app: `.\\.venv3119\\Scripts\\python.exe -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501`.
5. Use `python -m pytest -q` to exercise the unit tests.

## Environment variables

- `GOOGLE_API_KEY` (Gemini + embeddings access).
- `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_ENDPOINT`, `LANGCHAIN_PROJECT` to toggle LangSmith tracing. All values go into `.env` before running locally.

## Deployment guidance

1. **Target**: Hugging Face Spaces (Python 3.11 stack) gives a public URL and free usage tiers. The devcontainer already points at the 3.11 Bookworm image, which matches the runtime you created locally.
2. **Config**: Push `app.py`, `requirements.txt`, `.env.example` (but not `.env`), and the `rag/` folder to the Space. Set `python --version` to `3.11` and `pip install -r requirements.txt` in the HF runtime.
3. **Secrets**: Configure the same `GOOGLE_API_KEY` and LangSmith variables in the HF Secrets section so the deployed bot can talk to Gemini and surface traces. Keep LangSmith tracing enabled (`LANGCHAIN_TRACING_V2=true`) if you want production traces.
4. **Vector store**: The Space should run `app.py` via Streamlit; the embedded Chroma persistence continues to live in the container, so uploads happen on cold starts unless you wire a shared cache. For demo purposes the built-in `chroma_db` directory is enough.
5. **Monitoring**: LangSmith traces (project `Rag PDF Chatbot` by default) and the Streamlit log output will surface query latency and Gemini usage.

## Next steps

- Polish the UI copy/suggestions (e.g., call out multi-file uploads or confidence scores) before sharing the public link.
- Capture latency and token-cost numbers from LangSmith/Space logs to add to your portfolio write-up.
