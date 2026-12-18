# DocQA RAG

Ask questions about your own documents. FastAPI backend, Streamlit UI, retrieval-augmented generation, Docker, and GitHub Actions CI.

## Architecture

Streamlit UI -> FastAPI (`/documents`, `/ask`) -> chunking + TF-IDF retrieval -> optional LLM answer (extractive fallback)

## Run locally

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload            # API on :8000 (docs at /docs)
pip install -r requirements-ui.txt
streamlit run ui/streamlit_app.py         # UI on :8501
pytest -q
```

## Run with Docker

```bash
docker compose up --build                 # UI :8501, API :8000
# optional: ANTHROPIC_API_KEY=sk-... docker compose up --build
```

## Responsible AI controls

- Input validation with Pydantic (length limits on questions and documents)
- Prompt-injection mitigation: retrieved text is passed as untrusted data in `<context>` tags
- Audit logging with hashed questions (no raw user text in logs)
- Graceful fallback to extractive answers if the LLM is unavailable
- Retrieval evaluation test in CI

## Ideas to extend (do these, then add them to your resume)

- Swap TF-IDF for embeddings + a vector DB (Chroma or pgvector)
- Store documents in PostgreSQL and query them with SQL
- Add a React or TypeScript front end
- Deploy to Render, Azure Container Apps or Hugging Face Spaces
- Add Kubernetes manifests
