# NanoGPT RAG Starter

A small, practical Retrieval-Augmented Generation (RAG) application using **NanoGPT** for chat completions, local Sentence Transformers embeddings, and ChromaDB for vector search. It includes both a FastAPI backend and a browser-based interface.

## What it does

1. Upload PDF or TXT documents through the web interface or API.
2. Extract text and split it into overlapping chunks.
3. Embed chunks locally with Sentence Transformers.
4. Store vectors and metadata in ChromaDB.
5. Ask questions in the browser and retrieve relevant passages.
6. Send retrieved context and recent chat history to NanoGPT; stream answers with source references.
7. Ask follow-up questions using conversation history.
8. Save and reopen conversations from the browser sidebar using SQLite.\n9. Register an account and keep uploaded documents, vector search, and conversations isolated by account.

## Stack

- Python 3.11+
- FastAPI + Uvicorn
- HTML, CSS, and vanilla JavaScript web interface
- NanoGPT OpenAI-compatible chat completions API
- Sentence Transformers (local embeddings)
- ChromaDB (persistent local vector store)
- PyMuPDF (PDF text extraction)\n- Argon2 password hashing and signed, HTTP-only session cookies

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

Open **http://127.0.0.1:8000** for the web interface. Create an account on the sign-in screen (passwords must be at least 10 characters).

- Upload PDF or TXT files from the Knowledge Base panel.
- Wait for indexing to finish.
- Ask questions in the chat panel; answers appear token by token and show the retrieved source filenames and page numbers.
- Remove documents from the indexed collection using the Remove control.

The interactive API documentation remains available at http://127.0.0.1:8000/docs.

## API

- `GET /` — browser-based document upload and chat interface
- `GET /health` — public service status\n- `POST /auth/register` — create an account and sign in\n- `POST /auth/login` — sign in\n- `POST /auth/logout` — end the current session\n- `GET /auth/me` — return the current account
- `GET /conversations` — list saved conversations
- `POST /conversations` — create a conversation (JSON: `{"title":"My chat"}`)
- `GET /conversations/{id}` — load a conversation and its messages
- `DELETE /conversations/{id}` — permanently delete a conversation
- `POST /documents` — upload a PDF or TXT file (multipart field: `file`)
- `GET /documents` — list indexed source filenames
- `DELETE /documents/{filename}` — remove a source and its indexed chunks
- `POST /query` — ask a question and receive a complete JSON response (JSON: `{"question":"...","top_k":4}`)
- `POST /query/stream` — stream answer tokens as server-sent events; the stream begins with a `sources` event and then emits `token`, `done`, or `error` events. Include `conversation_id` to load and save history automatically.

Both query endpoints accept an optional `history` array of `{"role":"user"|"assistant","content":"..."}` messages. When `conversation_id` is supplied, the server loads the recent stored messages and saves each completed user/assistant exchange. Requests without a conversation ID remain compatible with the optional client-supplied `history` array. Conversations and message sources are stored in `CONVERSATION_DB_PATH` (default: `./data/conversations.sqlite3`); the browser can list, reopen, start, and delete chats. Clearing the current chat starts a new conversation; it does not delete the saved one.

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
- Saved conversations are stored in SQLite at `CONVERSATION_DB_PATH`; the default `data/` directory is ignored by Git.
- The web interface is served by FastAPI from `app/static/index.html`; it requires no separate frontend build or Node.js installation.
- This starter is intended for local development. Add authentication, upload limits, malware scanning, tenant isolation, and production observability before exposing it publicly.
- Never commit your real `.env` file or API keys.

## Project layout

```
app/
  api/routes.py
  chat_store.py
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
