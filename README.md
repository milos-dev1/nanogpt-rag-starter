# NanoGPT RAG Starter

A small, practical Retrieval-Augmented Generation (RAG) application using **NanoGPT** for chat completions, local Sentence Transformers embeddings, and ChromaDB for vector search. It includes both a FastAPI backend and a browser-based interface.

**Learning resource:** see [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) for the step-by-step architecture, RAG lifecycle, evaluation concepts, design trade-offs, and suggested experiments.

## What it does

1. Upload PDF or TXT documents through the web interface or API.
2. Extract text and split it into overlapping chunks.
3. Embed chunks locally with Sentence Transformers.
4. Store vectors and metadata in ChromaDB.
5. Ask questions in the browser and retrieve relevant passages.
6. Send retrieved context and recent chat history to NanoGPT; stream answers with source references.
7. Ask follow-up questions using conversation history.
8. Save and reopen conversations from the browser sidebar using SQLite.
9. Register an account and keep uploaded documents, vector search, and conversations isolated by account.
10. Inspect extracted chunks from each indexed document.
11. Evaluate retrieval quality using a labelled question set and Hit Rate@k / MRR@k.
12. Combine vector similarity with BM25 keyword search using Reciprocal Rank Fusion (RRF).
13. Optionally rerank hybrid candidates with a local CrossEncoder model.

## How to study this repository

The codebase has grown beyond the first RAG demo. For a guided learning path, start with [the learning guide](docs/LEARNING_GUIDE.md), then trace one request through these files:

1. `app/api/routes.py` — upload and question API boundaries.
2. `app/rag/ingestion.py` and `app/rag/chunking.py` — file extraction and chunk creation.
3. `app/rag/embeddings.py` and `app/rag/retriever.py` — vector representation and account-scoped search.
4. `app/rag/hybrid.py` — lexical/vector rank fusion.
5. `app/rag/pipeline.py` and `app/rag/generator.py` — evidence assembly and NanoGPT generation.
6. `tests/` and `scripts/` — behavior checks and retrieval evaluation.

Change one setting at a time (chunk size, top-k, hybrid search, or reranking), run the same evaluation dataset, and compare the retrieved passages. This is a better learning exercise than changing several parts at once.

## Stack

- Python 3.11+
- FastAPI + Uvicorn
- HTML, CSS, and vanilla JavaScript web interface
- NanoGPT OpenAI-compatible chat completions API
- Sentence Transformers (local embeddings)
- ChromaDB (persistent local vector store)
- PyMuPDF (PDF text extraction)
- Argon2 password hashing and signed, HTTP-only session cookies

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
# CPU-only PyTorch avoids downloading CUDA libraries on CPU machines.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Edit `.env` and set your NanoGPT API key, base URL, and model. Replace `SESSION_SECRET_KEY` with a long random value even for a private deployment; keep `SESSION_COOKIE_SECURE=false` only for local HTTP development. Then start the application:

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
- `GET /health` — public liveness check
- `GET /health/ready` — readiness check for the persistent vector store
- `POST /auth/register` — create an account and sign in
- `POST /auth/login` — sign in
- `POST /auth/logout` — end the current session
- `GET /auth/me` — return the current account
- `GET /conversations` — list saved conversations
- `POST /conversations` — create a conversation (JSON: `{"title":"My chat"}`)
- `GET /conversations/{id}` — load a conversation and its messages
- `DELETE /conversations/{id}` — permanently delete a conversation
- `POST /documents` — upload a PDF or TXT file (multipart field: `file`)
- `GET /documents` — list indexed source filenames
- `GET /documents/{filename}/chunks?limit=30&offset=0` — inspect paginated extracted chunks and page metadata (account-scoped)
- `DELETE /documents/{filename}` — remove a source and its indexed chunks
- `POST /query` — ask a question and receive a complete JSON response (JSON: `{"question":"...","top_k":4}`)
- `POST /query/stream` — stream answer tokens as server-sent events; the stream begins with a `sources` event and then emits `token`, `done`, or `error` events. Include `conversation_id` to load and save history automatically.

Both query endpoints accept an optional `history` array of `{"role":"user"|"assistant","content":"..."}` messages. When `conversation_id` is supplied, the server loads the recent stored messages and saves each completed user/assistant exchange. Requests without a conversation ID remain compatible with the optional client-supplied `history` array. Conversations and message sources are stored in `CONVERSATION_DB_PATH` (default: `./data/conversations.sqlite3`); the browser can list, reopen, start, and delete chats. Clearing the current chat starts a new conversation; it does not delete the saved one.

Example query:

```bash
curl -c cookies.txt -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"you@example.com","password":"your-account-password"}'

curl -b cookies.txt -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the document say about deployment?","top_k":4}'
```

The query response includes the generated answer and retrieved source metadata.

## Inspecting document chunks

In the Knowledge Base panel, select **Chunks** beside a document to inspect the exact text stored in the vector index, including its page and chunk number. The preview is paginated (30 chunks by default; API limit 1–100) and is filtered by the signed-in account.

## Retrieval evaluation

Create a labelled dataset based on documents uploaded to your account. Copy `eval/questions.example.json` to `eval/questions.json`, replace the sample questions and filenames with facts from your own files, then find your account UUID from `GET /auth/me` while signed in. The evaluation script uses that UUID to run account-scoped hybrid searches; it does not call NanoGPT or score answer generation.

```bash
python scripts/evaluate_retrieval.py \
  --user-id YOUR_ACCOUNT_UUID \
  --dataset eval/questions.json \
  --top-k 4
```

Each dataset item must contain a question and one or more expected source filenames:

```json
[
  {"question": "What is the refund period?", "expected_sources": ["policy.pdf"]}
]
```

**Hit Rate@k** is the fraction of questions for which at least one expected source appears in the top-k results. **MRR@k** is the average reciprocal rank of the first expected source (zero when none is retrieved). Start with 10–20 questions that cover different sections and wording styles; use the scores to compare chunk sizes, overlap, embedding models, and top-k settings. Keep `eval/questions.json` private if it contains internal document details; only the example template is committed.

## Hybrid search and reranking

Question retrieval now combines two complementary methods:

- **Vector search** finds semantically related passages, even when the wording differs.
- **BM25 keyword search** finds exact terms, names, IDs, and phrases that embeddings can sometimes miss.
- **Reciprocal Rank Fusion (RRF)** combines both ranked lists without comparing their incompatible raw scores.

Both retrieval paths are filtered by the signed-in user's ID. The lexical index is calculated from that user's stored chunks; no account's text is included in another account's candidate set. The current lightweight BM25 implementation reads the signed-in account's chunk corpus for each query, which is simple and dependency-free but can become expensive for accounts with very large collections.

Hybrid retrieval is enabled by default and requires no additional package. To optionally add a second-stage neural reranker, set these values in `.env`:

    RERANKER_ENABLED=true
    RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

The CrossEncoder model is downloaded the first time a query uses it and runs on CPU. The first reranked query can therefore be slower, and model files require additional disk space and RAM. Keep `RERANKER_ENABLED=false` on smaller machines until you want to test the quality/latency trade-off. Changing retrieval settings does not require re-uploading documents.

## End-to-end RAG evaluation

Retrieval metrics alone do not tell you whether the generated answer is correct or grounded. The second benchmark runs the complete retrieval + NanoGPT generation pipeline and exports the generated answer beside a human-written reference answer.

Copy `eval/rag-questions.example.json` to `eval/rag-questions.json`, then replace the sample with questions whose expected answers and source filenames you have verified:

    cp eval/rag-questions.example.json eval/rag-questions.json

Run it using your account UUID:

    python scripts/evaluate_rag.py \
      --user-id YOUR_ACCOUNT_UUID \
      --dataset eval/rag-questions.json \
      --top-k 4 \
      --output eval/rag-report.json

The report includes generated answers, expected answers, retrieved sources, source Hit Rate@k / MRR@k, and empty human-review fields for correctness, faithfulness, and relevance (each rated 1–5). **Answer quality is deliberately not assigned an automatic score**: review those fields against the original documents. The script makes real NanoGPT generation calls and may incur API usage charges. Keep private datasets and generated reports out of Git.

## Docker deployment

For a persistent single-host Docker deployment:

1. Copy `.env.example` to `.env` and set the NanoGPT API key/model and a strong `SESSION_SECRET_KEY`.
2. Build and start the service:

       docker compose up --build -d

3. Check readiness and logs:

       curl http://127.0.0.1:8000/health/ready
       docker compose logs -f rag

4. Stop the service without deleting stored data:

       docker compose down

Docker Compose persists ChromaDB, uploads, and SQLite data in named volumes. The port is bound to localhost by default. Put a correctly configured HTTPS reverse proxy in front before allowing remote access, set `SESSION_COOKIE_SECURE=true`, and follow the security checklist below. Back up the three volumes regularly; `docker compose down -v` deletes them.

The container runs as an unprivileged user. The readiness endpoint checks that the vector store can be opened; `/health` is a lightweight liveness endpoint.

## Continuous integration

GitHub Actions runs the pytest suite on pushes to `main`, pull requests targeting `main`, and manual runs from the Actions tab (`CI` → `Run workflow`). The workflow installs CPU-only PyTorch followed by the dependencies in `requirements.txt`, then runs `python -m pytest -q`. A green CI run is the minimum regression gate; it does not replace testing the application with your own NanoGPT credentials, real PDFs, and persistent data.

## Authentication and account isolation

The browser uses a signed session cookie named `nanogpt_session`. Passwords are hashed with Argon2; plain-text passwords are never stored. Conversation records are owned by a user ID, uploaded files are stored in a user-specific directory, and every ChromaDB insert/search/list/delete operation applies the current user ID as a metadata filter. Protected APIs return HTTP 401 when no valid session is present.

Account registration is currently open to anyone who can reach the app. This starter does not yet include email verification, password reset, login throttling, administrator controls, or account deletion. Do not expose it publicly as a production service until those controls, HTTPS, backups, monitoring, and a production deployment review are in place.

For deployment, set `SESSION_SECRET_KEY` to a long random secret (for example, generate one with `openssl rand -hex 32`) and set `SESSION_COOKIE_SECURE=true` when serving over HTTPS. The default secret and non-secure cookie setting are for local development only.

Existing conversations and ChromaDB chunks created before account isolation have no owner ID and are intentionally not visible to newly registered accounts. Re-upload legacy documents after upgrading if you need them in an account. Back up `data/`, `uploads/`, and `vector_db/` before upgrading.

## Configuration

See `.env.example`. The NanoGPT endpoint is configurable because account-specific API base URLs and model names can vary. The app appends `/chat/completions` to `NANOGPT_BASE_URL` unless that URL already ends with it.

## Notes

- Embeddings run locally; no separate embedding API key is needed.
- ChromaDB persists data in `CHROMA_PERSIST_DIR`.
- Uploaded files are stored under `UPLOAD_DIR`; do not commit private documents.
- Saved conversations are stored in SQLite at `CONVERSATION_DB_PATH`; the default `data/` directory is ignored by Git.
- The web interface is served by FastAPI from `app/static/index.html`; it requires no separate frontend build or Node.js installation.
- This starter is intended for local development. Add email verification, password reset, login throttling, malware scanning, account lifecycle controls, and production observability before exposing it publicly.
- Never commit your real `.env` file or API keys.
- The current app is a single-instance starter: in-memory reranker caching and local SQLite/Chroma storage are not a distributed multi-replica architecture.
- Rate limiting, email verification, password reset, audit logging, malware scanning, and a production secrets manager remain deployment hardening tasks.

## Project layout

```
app/
  api/routes.py
  auth_store.py
  chat_store.py
  rag/
    chunking.py
    embeddings.py
    generator.py
    ingestion.py
    pipeline.py
    retriever.py
    hybrid.py
  static/index.html
  config.py
  main.py
docs/LEARNING_GUIDE.md
tests/
scripts/evaluate_retrieval.py
eval/questions.example.json
.env.example
.gitignore
Dockerfile
requirements.txt
pytest.ini
```
