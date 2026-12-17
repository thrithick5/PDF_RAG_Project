# PDF_RAG_Project

This project turns a folder of PDFs into a searchable, chat-ready knowledge base using a free-tier friendly stack:

- Firecrawl for high-quality PDF parsing
- OpenRouter for answer generation and embeddings
- PostgreSQL + [pgvector](https://github.com/pgvector/pgvector) for vector storage (Neon compatible)
- FastAPI backend + React (Vite) frontend
- Streamlit chat UI (optional, local only)

It is intentionally implemented as a code-first pipeline instead of a partly manual LangFlow workflow. That keeps the same learning goals from the PDF guide while making the system easier to run, version, test, and deploy.

## What this build does

- Parses local PDFs into markdown with Firecrawl (falls back to local text extraction when not configured)
- Chunks documents and embeds them with OpenRouter's embedding API (`openai/text-embedding-3-small`, 1536 dims) or local sentence-transformers
- Stores vectors in PostgreSQL using the pgvector extension (Neon) — or a local ChromaDB fallback when no `DATABASE_URL` is set
- Supports incremental re-ingestion so unchanged files are skipped
- Answers questions with grounded citations from retrieved chunks
- Serves a React chat UI and a FastAPI API from a single service

## Project layout

```text
.
├── app.py                 # Streamlit chat UI (optional)
├── server.py              # FastAPI backend + serves the built React frontend
├── render.yaml            # Render blueprint (single web service)
├── Dockerfile             # Multi-stage build (React → FastAPI)
├── requirements.txt
├── pdf_rag/
│   ├── chunking.py
│   ├── cli.py
│   ├── config.py
│   ├── embeddings.py      # OpenRouter + local embedding clients
│   ├── firecrawl_client.py
│   ├── openrouter_client.py
│   ├── pipeline.py
│   ├── pg_vector_store.py # PostgreSQL/pgvector vector store
│   ├── types.py
│   ├── utils.py
│   └── vector_store.py    # Chroma fallback + store factory
├── frontend/              # React + Vite UI
├── tests/
└── data/
    ├── raw_pdfs/
    ├── markdown/
    ├── chroma/
    └── cache/
```

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .            # core deps (FastAPI, psycopg2, pgvector, ...)
pip install -e '.[local]'   # optional: local Chroma + sentence-transformers embeddings
cp .env.example .env
```

Required secrets:

- `OPENROUTER_API_KEY` — used for free-tier chat (`nvidia/nemotron-3-super-120b-a12b:free` with automatic fallbacks) and embeddings (`EMBEDDING_PROVIDER=openrouter`)
- `NVIDIA_API_KEY` (optional) — direct free developer access via NVIDIA NIM (`https://integrate.api.nvidia.com/v1`), used automatically as fallback when `LLM_PROVIDER=auto` or primary when `LLM_PROVIDER=nvidia`
- `FIRECRAWL_API_KEY` is strongly recommended for reliable OCR and layout-aware parsing

### Embeddings

- `EMBEDDING_PROVIDER=openrouter` (default) — lightweight, uses the OpenRouter API. No heavy ML deps, ideal for deployment.
- `EMBEDDING_PROVIDER=nvidia` — uses NVIDIA NIM embeddings (`NVIDIA_API_KEY` + `NVIDIA_EMBEDDING_MODEL`).
- `EMBEDDING_PROVIDER=local` — uses local `sentence-transformers`. Requires `pip install -e '.[local]'` and matches the dims of `LOCAL_EMBEDDING_MODEL`.

### Vector storage

- Set `DATABASE_URL` to a PostgreSQL URL (e.g. Neon) to use the **pgvector** store. The table and HNSW index are created automatically.
- Leave `DATABASE_URL` unset to fall back to a local ChromaDB store under `data/chroma/`.

> `EMBEDDING_DIMENSION` must match the embedding model's vector size (1536 for `openai/text-embedding-3-small`, 384 for `all-MiniLM-L6-v2`). Change it only with a fresh database.

## Quick start (local)

Put PDFs into `data/raw_pdfs/`, then run:

```bash
streamlit run app.py            # Streamlit UI (local)
cd frontend && npm install && npm run dev   # React UI (dev server proxies /api → :8000)
uvicorn server:app --port 8000  # FastAPI backend
```

Or ingest from the CLI:

```bash
pdf-rag ingest
pdf-rag ask "What is this document about?"
```

## Deploy to Render with Neon

### 1. Create the Neon database

1. Sign up at https://neon.tech and create a project (free tier includes 10 GB storage + pgvector).
2. Open the **SQL Editor** and enable pgvector:

   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```

3. Copy the **connection string** (Project Dashboard → Connect) — it looks like:

   ```
   postgresql://user:password@ep-xxxx.us-east-2.aws.neon.tech/neondb?sslmode=require
   ```

### 2. Push the repo to GitHub

```bash
git add .
git commit -m "Deployable: PostgreSQL/pgvector + FastAPI serving React UI"
git push origin main
```

### 3. Deploy on Render (single service)

1. Go to https://render.com → **New → Blueprint** and select your GitHub repo.
   Render reads `render.yaml` and creates the `pdf-rag` web service automatically.
2. In the **Environment** tab of the service, set the secret env vars that are marked `sync: false`:

   | Variable | Value |
   | --- | --- |
   | `DATABASE_URL` | Your Neon connection string from step 1 |
   | `OPENROUTER_API_KEY` | Your OpenRouter key |
   | `FIRECRAWL_API_KEY` | Your Firecrawl key (recommended) |
   | `NVIDIA_API_KEY` | Optional NVIDIA NIM key (`build.nvidia.com`) for fallback/direct use |

   (The rest — `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`, chunk sizes — are already set in `render.yaml`.)
3. Deploy. Render builds the Docker image (which builds the React frontend first), then runs `uvicorn server:app`.
4. Open your service URL (e.g. `https://pdf-rag.onrender.com`). The React UI is served at `/` and the API at `/api`.

### 4. Seed the knowledge base (optional)

You can upload PDFs from the UI. To ingest the PDFs already in `data/raw_pdfs/`, run it locally against Neon:

```bash
DATABASE_URL="postgresql://user:password@ep-xxxx.us-east-2.aws.neon.tech/neondb?sslmode=require" \
pdf-rag ingest
```

> Render's free tier web services sleep after ~15 minutes of inactivity and wake on the next request. For always-on behavior, upgrade the instance plan.

### Alternative: deploy frontend + backend separately

If you prefer two services instead of one, the frontend already supports it — build with `VITE_API_BASE=https://your-backend.onrender.com/api` (`npm run build`) and host `frontend/dist` as a static site, while the backend runs as a web service. CORS is already enabled in `server.py`.

## CLI

```bash
pdf-rag ingest
pdf-rag ingest --force
pdf-rag ask "What is this document about?"
pdf-rag parse-pdfs
```

## Notes

- If Firecrawl is missing, the parser falls back to local text extraction (`pypdf` with page markers). Firecrawl is better for scanned or complex table layouts.
- Retrieval uses hybrid search (semantic cosine similarity + keyword/full-text Reciprocal Rank Fusion + adjacent chunk expansion) for higher answer accuracy.
- The default chat model is `nvidia/nemotron-3-super-120b-a12b:free` with automatic fallback to `nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, and `google/gemma-4-31b-it:free` (configurable via `OPENROUTER_FALLBACK_MODELS`). If `NVIDIA_API_KEY` is also set, `LLM_PROVIDER=auto` falls back to NVIDIA NIM (`integrate.api.nvidia.com`) automatically. Avoid `openrouter/free` — that router can randomly pick non-chat models (e.g. `nvidia/nemotron-3.5-content-safety:free`) that reply "User safety: safe" instead of answering.

## Official references used for this implementation

- [Firecrawl Python quickstart](https://docs.firecrawl.dev/quickstarts/python)
- [OpenRouter quickstart](https://openrouter.ai/docs/quickstart)
- [OpenRouter embeddings](https://openrouter.ai/docs/api-reference/embeddings)
- [Sentence Transformers docs](https://www.sbert.net/)
- [pgvector](https://github.com/pgvector/pgvector)
- [Neon + pgvector](https://neon.com/docs/extensions/pgvector)
- [Render blueprints](https://render.com/docs/blueprint-spec)
- [Streamlit chat docs](https://docs.streamlit.io/develop/tutorials/llm-apps/build-conversational-apps)
