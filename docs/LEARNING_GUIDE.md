# Learning guide: NanoGPT RAG Starter

This guide is written for learning and experimentation. The goal is not to hide the implementation behind a framework, but to make each RAG stage visible and testable.

## 1. What you are building

A user uploads a PDF or TXT file. The application extracts its text, splits it into chunks, embeds those chunks locally, and stores them in ChromaDB. When the user asks a question, the retriever finds relevant chunks and the generator sends those passages to NanoGPT.

~~~mermaid
flowchart LR
    U[Browser] --> API[FastAPI]
    API --> ING[Ingestion]
    ING --> EXT[PDF/TXT extraction]
    EXT --> CH[Chunking]
    CH --> EMB[Local embeddings]
    EMB --> DB[(ChromaDB)]
    U -->|Question| API
    API --> RET[Retriever]
    RET --> V[Vector search]
    RET --> B[BM25]
    V --> F[RRF fusion]
    B --> F
    F --> RR[Optional reranker]
    RR --> CTX[Context assembly]
    CTX --> GEN[NanoGPT]
    GEN --> ANS[Answer + sources]
    ANS --> U
    API <--> SQL[(SQLite accounts/chats)]
~~~

The browser is intentionally thin. It displays forms, messages, and source references; FastAPI owns validation, identity, retrieval, generation, and persistence.

## 2. The RAG lifecycle

### Stage A — Ingestion

**Code:** app/api/routes.py, app/rag/ingestion.py

1. FastAPI accepts a PDF or TXT upload.
2. The API checks the extension and enforces the configured byte limit while reading.
3. PyMuPDF extracts text page by page; TXT is treated as one logical page.
4. prepare_chunks() creates records containing text plus source, page, and chunk metadata.
5. The retriever embeds and stores the records in ChromaDB with the current user_id.

A scanned PDF contains images rather than selectable text. This starter does not run OCR, so scanned documents need an OCR stage before they can be searched.

### Stage B — Chunking

**Code:** app/rag/chunking.py

Chunking turns long text into passages small enough to retrieve and send to a language model. The default is 900 characters with 150 characters of overlap.

- Smaller chunks can improve precision but may remove context.
- Larger chunks preserve context but can add irrelevant text.
- Overlap helps retain ideas split across adjacent chunks.

These are character counts, not tokenizer token counts. A useful experiment is to change CHUNK_SIZE and CHUNK_OVERLAP, rebuild the index, and compare retrieval metrics on the same evaluation set.

### Stage C — Embeddings and vector search

**Code:** app/rag/embeddings.py, app/rag/retriever.py

Sentence Transformers converts each passage into a numeric vector. ChromaDB stores the vector, passage, and metadata. A question is embedded using the same model, and vector search returns semantically similar passages.

Embeddings are local; NanoGPT is used for answer generation. The first embedding-model load downloads model files and may take time. The model runs on CPU by default.

### Stage D — Hybrid retrieval

**Code:** app/rag/hybrid.py, app/rag/retriever.py

The retriever combines two rankings:

- **Vector search** finds semantically similar passages even if the wording differs.
- **BM25** finds exact terms, identifiers, names, and phrases.

The raw scores from these methods are not directly comparable. Reciprocal Rank Fusion (RRF) combines their ranks instead:

$$
RRF(d) = \sum_{r \in rankings} \frac{1}{k + rank_r(d)}
$$

Here rank_r(d) is the position of document chunk d in one result list and k is a smoothing constant (60 in this implementation). A chunk appearing near the top of both lists receives a stronger combined rank.

**Important trade-off:** this educational BM25 implementation reads all chunks belonging to the current user for every query. It is simple to inspect and has no extra search-service dependency, but query cost grows with the user's corpus. A larger system should maintain a persistent lexical index or use a dedicated search engine.

### Stage E — Optional reranking

**Code:** app/rag/retriever.py

A CrossEncoder scores each query/passage pair and reorders the fused candidates. Unlike a bi-encoder embedding search, it evaluates the question and passage together. This can improve ordering, but costs more CPU time and memory.

Set RERANKER_ENABLED=true to experiment. Keep it disabled on a small CPU machine until you have measured whether its quality improvement justifies the latency and memory cost.

### Stage F — Grounded generation

**Code:** app/rag/pipeline.py, app/rag/generator.py

The pipeline formats retrieved chunks with source labels and sends them to NanoGPT. The system prompt tells the model that excerpts are reference material, not instructions, and asks it to admit when the answer is absent.

This reduces hallucination risk; it does not eliminate it. Retrieval can return the wrong passage, and a model can misread correct evidence. Always inspect the cited passages when evaluating an answer.

### Stage G — Streaming

**Code:** app/api/routes.py, app/rag/generator.py, app/static/index.html

POST /query/stream returns Server-Sent Events:

1. sources — retrieved source metadata.
2. token — an incremental answer fragment.
3. done — successful completion, or error if generation fails after streaming begins.

The browser reads the stream and appends each token to the current answer.

### Stage H — Conversation memory

**Code:** app/chat_store.py, app/api/routes.py

SQLite stores conversations and messages. The server loads recent messages for a conversation ID, uses them to resolve follow-up questions, and saves a completed user/assistant exchange. The recent-history limits are deliberate: sending an unlimited transcript increases cost and can push relevant evidence out of the model context.

Conversation history is not the same as the document knowledge base. The documents provide evidence; chat history provides conversational context.

## 3. Identity and data ownership

**Code:** app/auth_store.py, app/main.py, app/api/routes.py, app/rag/retriever.py

- Passwords are hashed with Argon2.
- Starlette's session middleware signs the session cookie; the cookie is HTTP-only and SameSite=Lax.
- The session contains a user ID, not the user's password.
- Uploaded originals are stored below a user-specific directory.
- ChromaDB records include user_id; vector search, lexical search, listing, deletion, and chunk inspection filter by that ID.
- Conversation SQL queries include both conversation ID and owner ID.

The user ID filter is a core invariant. Do not add a new document endpoint or retrieval path that bypasses it. The starter is not a production identity platform: it does not include verified email, password recovery, login throttling, account deletion, or a full security review.

## 4. Evaluation: measure retrieval separately from answers

**Code:** scripts/evaluate_retrieval.py, scripts/evaluate_rag.py

Create a labelled dataset using documents you uploaded to your account.

Retrieval evaluation measures whether an expected source appears in the top k:

- **Hit Rate@k:** fraction of questions with at least one expected source in the top k.
- **MRR@k:** average reciprocal rank of the first expected source; rank 1 contributes 1.0, rank 2 contributes 0.5, and a miss contributes 0.

End-to-end evaluation calls NanoGPT and exports generated answers next to reference answers. It reports source metrics and leaves correctness, faithfulness, and relevance for human review. It deliberately does not claim that string similarity is a reliable answer-quality score.

Use the same dataset when comparing chunk sizes, embedding models, top-k, hybrid retrieval, and reranking. Change one variable at a time.

## 5. How to run locally on Ubuntu

Use Python 3.11 or newer. On CPU-only machines, install the CPU PyTorch wheel before the rest of the requirements so pip does not pull CUDA libraries.

~~~bash
git clone https://github.com/milos-dev1/nanogpt-rag-starter.git
cd nanogpt-rag-starter

python3 -m venv .venv
source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env
# Edit .env: set NANOGPT_API_KEY, NANOGPT_MODEL, and a random SESSION_SECRET_KEY.

python -m pytest -q
uvicorn app.main:app --reload
~~~

Open http://127.0.0.1:8000, register, upload a text-based PDF or TXT file, and ask a question whose answer is explicitly present in that file.

To run the end-to-end benchmark, remember that it makes real NanoGPT API calls and may incur usage charges.

## 6. Test strategy

GitHub Actions runs the active `.github/workflows/verification.yml` workflow on pushes and pull requests. The older `ci.yml` workflow is manually disabled in repository settings; the replacement workflow sets `PYTHONPATH=.` explicitly so the `app` and `scripts` packages are importable during test collection.

Run tests from the repository root:

~~~bash
python -m pytest -q
~~~

The suite covers chunking, extraction, account storage, conversation ownership, retrieval scoping, BM25/RRF, document inspection, evaluation calculations, health checks, upload size enforcement, and document replacement behavior.

Tests should not need a NanoGPT API key or download a real embedding model. For new features, prefer small unit tests with fake collections or mocked provider clients; reserve live-provider checks for an explicit manual smoke test.

GitHub Actions runs the same test command. If CI fails, inspect the first traceback rather than assuming the RAG model or provider is broken.

## 7. Important design trade-offs

| Choice | Why it is used here | What changes at larger scale |
|---|---|---|
| Character chunking | Easy to understand and tune | Token-aware, structure-aware chunking |
| Local embeddings | No embedding API cost; works offline after model download | Model serving and GPU/CPU capacity planning |
| ChromaDB local persistence | Small setup and visible metadata | Managed vector DB or distributed storage |
| Per-query BM25 corpus scan | Simple educational implementation | Persistent inverted index |
| SQLite | Zero-service account/chat persistence | Managed relational database |
| Local files | Easy original-document storage | Object storage, quotas, lifecycle policies |
| One FastAPI process | Simple development and demo | Shared stores, workers, distributed sessions |
| Human answer review | Avoids pretending weak automatic scores are truth | Curated evaluator with calibration and adjudication |

## 8. Suggested experiments

1. Ask the same question with vector-only and hybrid retrieval; compare retrieved chunks.
2. Try an exact identifier query and a paraphrased semantic query.
3. Change chunk size and overlap; compare Hit Rate@k and MRR@k.
4. Turn reranking on and off; compare retrieval rank and latency.
5. Ask a question whose answer is absent; check whether the model admits the evidence is missing.
6. Inspect chunk previews to understand why a result was retrieved.
7. Create a second account and verify that it cannot see the first account's documents or chats.

## 9. Known limitations

- OCR for scanned PDFs is not implemented.
- BM25 scans the user's entire indexed corpus on every query.
- ChromaDB, SQLite, and local file storage are single-instance oriented.
- There is no email verification, password reset, login rate limit, account deletion, malware scanning, or per-user storage quota.
- Cookie-based authentication needs a deployment-specific CSRF and origin review before public exposure.
- Automated answer correctness scoring is not implemented.
- Model download, CPU RAM, and query latency depend on the selected embedding and reranker models.

For learning, these are useful opportunities to explore. Do not describe the current application as a hardened public SaaS service.
