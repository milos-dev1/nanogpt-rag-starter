# NanoGPT RAG Starter

A small, practical Retrieval-Augmented Generation (RAG) application using **NanoGPT** for chat completions, local Sentence Transformers embeddings, and ChromaDB for vector search. It includes both a FastAPI backend and a browser-based interface.

## What it does

1. Upload PDF or TXT documents through the web interface or API.
2. Extract text and split it into overlapping chunks.
3. Embed chunks locally with Sentence Transformers.
4. Store vectors and metadata in ChromaDB.
5. Ask questions in the browser and retrieve relevant passages.
6. Send retrieved context and recent chat history to NanoGPT; stream answers with source references.\n7. Ask follow-up questions using the previous turns in the current browser session.

## Stack

- Python 3.11+
- FastAPI + Uvicorn
- HTML, CSS, and vanilla JavaScript web interface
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

Edit `.env` and set your NanoGPT API key, base URL, and model. Then start the application:

```bash
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** for the web interface.

- Upload PDF or TXT files from the Knowledge Base panel.
- Wait for indexing to finish.
- Ask questions in the chat panel; answers appear token by token and show the retrieved source filenames and page numbers.
- Remove documents from the indexed collection using the Remove control.

The interactive API documentation remains available at http://127.0.0.1:8000/docs.

## API

- `GET /` — browser-based document upload and chat interface
- `GET /health` — service status
- `POST /documents` — upload a PDF or TXT file (multipart field: `file`)
- `GET /documents` — list indexed source filenames
- `DELETE /documents/{filename}` — remove a source and its indexed chunks
- `POST /query` — ask a question and receive a complete JSON response (JSON: `{"question":"...","top_k":4}`)\n- `POST /query/stream` — stream answer tokens as server-sent events; the stream begins with a `sources` event and then emits `token`, `done`, or `error` events.\n\nBoth query endpoints accept an optional `history` array of `{\"role\":\"user\"|\"assistant\",\"content\":\"...\"}` messages. The API limits history to 12 messages and 12,000 total characters. The browser keeps the latest six exchanges in memory; clearing the chat or refreshing the page resets it. No conversation history is persisted on the server.

Example query:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the document say about deployment?","top_k":4}'
```

The query response includes the generated answer and retrieved source metadata.

## Configuration

See `.env.example`. The NanoGPT endpoint is configurable because account-specific API base URLs and model names can vary. The app appends `/chat/completions` to `NANOGPT_BASE_URL` unless that URL already ends with it.

## Notes

- Embeddings run locally; no separate embedding API key is needed.
- ChromaDB persists data in `CHROMA_PERSIST_DIR`.
- Uploaded files are stored under `UPLOAD_DIR`; do not commit private documents.
- The web interface is served by FastAPI from `app/static/index.html`; it requires no separate frontend build or Node.js installation.
- This starter is intended for local development. Add authentication, upload limits, malware scanning, tenant isolation, and production observability before exposing it publicly.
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
  static/index.html
  config.py
  main.py
tests/
.env.example
.gitignore
Dockerfile
requirements.txt
```
