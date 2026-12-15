# NanoGPT RAG Starter

A small, practical Retrieval-Augmented Generation (RAG) API using **NanoGPT** for chat completions, local Sentence Transformers embeddings, and ChromaDB for vector search.

## What it does

1. Upload PDF or TXT documents.
2. Extract text and split it into overlapping chunks.
3. Embed chunks locally with Sentence Transformers.
4. Store vectors and metadata in ChromaDB.
5. Retrieve relevant chunks for a question.
6. Send the retrieved context to NanoGPT and return an answer with source references.

## Stack

- Python 3.11+
- FastAPI + Uvicorn
- NanoGPT OpenAI-compatible chat completions API
- Sentence Transformers (local embeddings)
- ChromaDB (persistent local vector store)
- PyMuPDF (PDF text extraction)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Edit `.env` and set your NanoGPT API key, base URL, and model. Then start the API:

```bash
uvicorn app.main:app --reload
```

Open the interactive API docs at http://127.0.0.1:8000/docs.

## API

- `GET /health` — service status
- `POST /documents` — upload a PDF or TXT file (multipart field: `file`)
- `POST /query` — ask a question (JSON: `{"question":"...","top_k":4}`)

Example query:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the document say about deployment?","top_k":4}'
```

The query response includes the generated answer and the retrieved source chunks.

## Configuration

See `.env.example`. The NanoGPT endpoint is configurable because account-specific API base URLs and model names can vary. The app appends `/chat/completions` to `NANOGPT_BASE_URL` unless that URL already ends with it.

## Notes

- Embeddings run locally; no separate embedding API key is needed.
- ChromaDB persists data in `CHROMA_PERSIST_DIR`.
- Uploaded files are stored under `UPLOAD_DIR`; do not commit private documents.
- This starter is intentionally minimal. Add authentication, upload limits, malware scanning, tenant isolation, and production observability before exposing it publicly.
- Never commit your real `.env` file or API keys.

## Project layout

```
app/
  api/routes.py
  rag/
    chunking.py
    embeddings.py
    generator.py
    ingestion.py
    pipeline.py
    retriever.py
  config.py
  main.py
tests/
.env.example
.gitignore
Dockerfile
requirements.txt
```
